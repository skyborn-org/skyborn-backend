//! PyO3 bindings for `skyborn-interp::rcm` (`drcm2points`, `drcm2rgrid`, `drgrid2rcm`).

use std::borrow::Cow;

use numpy::{
    ndarray::{Ix2, Ix3},
    PyArray2, PyArray3, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use skyborn_core::PAR_WORK_THRESHOLD;
use skyborn_interp::rcm::{
    drcm2points_into as rs_drcm2points_into, drcm2rgrid_into as rs_drcm2rgrid_into,
    drgrid2rcm_into as rs_drgrid2rcm_into, RCM_PAR_POINTS_THRESHOLD,
};

use crate::maybe_detach;

fn to_f64_dyn<'py>(py: Python<'py>, obj: &Bound<'py, PyAny>) -> PyResult<PyReadonlyArrayDyn<'py, f64>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArrayDyn<'py, f64>>() {
        return Ok(arr);
    }
    let np = py.import("numpy")?;
    let f64_dtype = np.getattr("float64")?;
    let arr_obj = np.call_method1("asarray", (obj, f64_dtype))?;
    arr_obj.extract::<PyReadonlyArrayDyn<'py, f64>>()
}

fn to_contiguous_1d<'a>(arr: &'a PyReadonlyArrayDyn<'_, f64>) -> Cow<'a, [f64]> {
    if let Ok(sl) = arr.as_slice() {
        return Cow::Borrowed(sl);
    }
    Cow::Owned(arr.as_array().iter().copied().collect())
}

fn to_fortran_2d<'a>(arr: &'a PyReadonlyArrayDyn<'_, f64>) -> Cow<'a, [f64]> {
    if arr.is_fortran_contiguous() {
        if let Some(sl) = arr.as_array().reversed_axes().to_slice() {
            return Cow::Borrowed(sl);
        }
    }
    let v2 = arr
        .as_array()
        .into_dimensionality::<Ix2>()
        .expect("caller verified ndim == 2");
    let (nx, ny) = (v2.shape()[0], v2.shape()[1]);
    let mut out = Vec::with_capacity(nx * ny);
    for iy in 0..ny {
        for ix in 0..nx {
            out.push(v2[[ix, iy]]);
        }
    }
    Cow::Owned(out)
}

fn to_fortran_fi<'a>(
    arr: &'a PyReadonlyArrayDyn<'_, f64>,
    nxi: usize,
    nyi: usize,
    ngrd: usize,
) -> PyResult<Cow<'a, [f64]>> {
    let ndim = arr.ndim();
    if ndim <= 3 && arr.is_fortran_contiguous() {
        if let Some(sl) = arr.as_array().reversed_axes().to_slice() {
            return Ok(Cow::Borrowed(sl));
        }
    }
    let view = arr.as_array();
    if ndim == 2 {
        let v2 = view
            .into_dimensionality::<Ix2>()
            .expect("verified ndim == 2");
        let mut out = Vec::with_capacity(nxi * nyi);
        for iy in 0..nyi {
            for ix in 0..nxi {
                out.push(v2[[ix, iy]]);
            }
        }
        return Ok(Cow::Owned(out));
    }
    if ndim == 3 {
        let v3 = view
            .into_dimensionality::<Ix3>()
            .expect("verified ndim == 3");
        let mut out = Vec::with_capacity(nxi * nyi * ngrd);
        for ng in 0..ngrd {
            for iy in 0..nyi {
                for ix in 0..nxi {
                    out.push(v3[[ix, iy, ng]]);
                }
            }
        }
        return Ok(Cow::Owned(out));
    }

    if arr.shape()[3..].contains(&0) {
        return Err(PyValueError::new_err(
            "fi cannot have zero-length trailing dimensions when ndim > 3",
        ));
    }

    // ndim > 3: match C module behavior taking leading 3 dimensions `(nxi, nyi, ngrd)`.
    let mut out = Vec::with_capacity(nxi * nyi * ngrd);
    let mut idx = vec![0usize; ndim];
    for ng in 0..ngrd {
        idx[2] = ng;
        for iy in 0..nyi {
            idx[1] = iy;
            for ix in 0..nxi {
                idx[0] = ix;
                out.push(view[idx.as_slice()]);
            }
        }
    }
    Ok(Cow::Owned(out))
}

/// Interpolate curvilinear-grid data `(nxi, nyi, ...)` to unstructured point
/// targets `(lat1d, lon1d)`, returning a Fortran-order array of shape `(nxyo, ngrd)`.
#[pyfunction]
#[pyo3(signature = (lat2d, lon2d, fi, lat1d, lon1d, xmsg=-99.0, opt=0))]
#[allow(clippy::too_many_arguments)]
fn drcm2points<'py>(
    py: Python<'py>,
    lat2d: &Bound<'py, PyAny>,
    lon2d: &Bound<'py, PyAny>,
    fi: &Bound<'py, PyAny>,
    lat1d: &Bound<'py, PyAny>,
    lon1d: &Bound<'py, PyAny>,
    xmsg: f64,
    opt: i32,
) -> PyResult<Py<PyArray2<f64>>> {
    let lat2d_arr = to_f64_dyn(py, lat2d)?;
    let lon2d_arr = to_f64_dyn(py, lon2d)?;
    let fi_arr = to_f64_dyn(py, fi)?;
    let lat1d_arr = to_f64_dyn(py, lat1d)?;
    let lon1d_arr = to_f64_dyn(py, lon1d)?;

    if lat2d_arr.ndim() != 2
        || lon2d_arr.ndim() != 2
        || fi_arr.ndim() < 2
        || lat1d_arr.ndim() != 1
        || lon1d_arr.ndim() != 1
    {
        return Err(PyValueError::new_err(
            "rcm2points expects 2D lat/lon grids, 1D target coords, and fi with >=2 dims",
        ));
    }

    let nxi = lat2d_arr.shape()[0];
    let nyi = lat2d_arr.shape()[1];
    if lon2d_arr.shape()[0] != nxi || lon2d_arr.shape()[1] != nyi {
        return Err(PyValueError::new_err(
            "lat2d and lon2d must have the same shape",
        ));
    }
    if fi_arr.shape()[0] != nxi || fi_arr.shape()[1] != nyi {
        return Err(PyValueError::new_err(
            "fi leading dimensions must match lat2d/lon2d after transpose",
        ));
    }

    let nxyo = lat1d_arr.shape()[0];
    if lon1d_arr.shape()[0] != nxyo {
        return Err(PyValueError::new_err(
            "lat1d and lon1d must have the same length",
        ));
    }
    let ngrd = if fi_arr.ndim() > 2 {
        fi_arr.shape()[2]
    } else {
        1
    };

    let yi = to_fortran_2d(&lat2d_arr);
    let xi = to_fortran_2d(&lon2d_arr);
    let fi_f = to_fortran_fi(&fi_arr, nxi, nyi, ngrd)?;
    let yo = to_contiguous_1d(&lat1d_arr);
    let xo = to_contiguous_1d(&lon1d_arr);
    let (yi_sl, xi_sl, fi_sl, yo_sl, xo_sl): (&[f64], &[f64], &[f64], &[f64], &[f64]) =
        (&yi, &xi, &fi_f, &yo, &xo);

    let out_arr = PyArray2::<f64>::zeros(py, [nxyo, ngrd], true);
    let detach_work = if nxyo >= RCM_PAR_POINTS_THRESHOLD {
        PAR_WORK_THRESHOLD
    } else {
        nxyo.saturating_mul(nxi)
            .saturating_mul(nyi.max(1))
            .saturating_add(nxyo.saturating_mul(ngrd))
    };
    let ier = {
        let mut rw = out_arr.readwrite();
        let mut view = rw.as_array_mut();
        let fo_slice = view
            .view_mut()
            .reversed_axes()
            .into_slice()
            .expect("fresh F-order PyArray2 is contiguous");
        maybe_detach(py, detach_work, || {
            rs_drcm2points_into(
                ngrd, nyi, nxi, yi_sl, xi_sl, fi_sl, nxyo, yo_sl, xo_sl, xmsg, opt, 1, 1,
                fo_slice,
            )
        })
        .map_err(PyValueError::new_err)?
    };

    if ier != 0 {
        return Err(PyRuntimeError::new_err(format!(
            "drcm2points backend returned ier={ier}"
        )));
    }

    Ok(out_arr.unbind())
}

/// Interpolate curvilinear-grid data `(nxi, nyi, ...)` to a rectilinear grid
/// `(lon1d, lat1d)`, returning a Fortran-order array of shape `(nxo, nyo, ngrd)`.
#[pyfunction]
#[pyo3(signature = (lat2d, lon2d, fi, lat1d, lon1d, xmsg=-99.0, ncrit=1, opt=1))]
#[allow(clippy::too_many_arguments)]
fn drcm2rgrid<'py>(
    py: Python<'py>,
    lat2d: &Bound<'py, PyAny>,
    lon2d: &Bound<'py, PyAny>,
    fi: &Bound<'py, PyAny>,
    lat1d: &Bound<'py, PyAny>,
    lon1d: &Bound<'py, PyAny>,
    xmsg: f64,
    ncrit: i32,
    opt: i32,
) -> PyResult<Py<PyArray3<f64>>> {
    let lat2d_arr = to_f64_dyn(py, lat2d)?;
    let lon2d_arr = to_f64_dyn(py, lon2d)?;
    let fi_arr = to_f64_dyn(py, fi)?;
    let lat1d_arr = to_f64_dyn(py, lat1d)?;
    let lon1d_arr = to_f64_dyn(py, lon1d)?;

    if lat2d_arr.ndim() != 2
        || lon2d_arr.ndim() != 2
        || fi_arr.ndim() < 2
        || lat1d_arr.ndim() != 1
        || lon1d_arr.ndim() != 1
    {
        return Err(PyValueError::new_err(
            "rcm2rgrid expects 2D lat/lon grids, 1D target coords, and fi with >=2 dims",
        ));
    }

    let nxi = lat2d_arr.shape()[0];
    let nyi = lat2d_arr.shape()[1];
    if lon2d_arr.shape()[0] != nxi || lon2d_arr.shape()[1] != nyi {
        return Err(PyValueError::new_err(
            "lat2d and lon2d must have the same shape",
        ));
    }
    if fi_arr.shape()[0] != nxi || fi_arr.shape()[1] != nyi {
        return Err(PyValueError::new_err(
            "fi leading dimensions must match lat2d/lon2d after transpose",
        ));
    }

    let nyo = lat1d_arr.shape()[0];
    let nxo = lon1d_arr.shape()[0];
    if nyo == 0 || nxo == 0 {
        return Err(PyValueError::new_err(
            "target coordinate arrays must be non-empty",
        ));
    }
    let ngrd = if fi_arr.ndim() > 2 {
        fi_arr.shape()[2]
    } else {
        1
    };

    let yi = to_fortran_2d(&lat2d_arr);
    let xi = to_fortran_2d(&lon2d_arr);
    let fi_f = to_fortran_fi(&fi_arr, nxi, nyi, ngrd)?;
    let yo = to_contiguous_1d(&lat1d_arr);
    let xo = to_contiguous_1d(&lon1d_arr);
    let (yi_sl, xi_sl, fi_sl, yo_sl, xo_sl): (&[f64], &[f64], &[f64], &[f64], &[f64]) =
        (&yi, &xi, &fi_f, &yo, &xo);

    let out_arr = PyArray3::<f64>::zeros(py, [nxo, nyo, ngrd], true);
    let n_pts = nxo.saturating_mul(nyo);
    let detach_work = if n_pts >= RCM_PAR_POINTS_THRESHOLD {
        PAR_WORK_THRESHOLD
    } else {
        n_pts.saturating_mul(ngrd)
    };
    let ier = {
        let mut rw = out_arr.readwrite();
        let mut view = rw.as_array_mut();
        let fo_slice = view
            .view_mut()
            .reversed_axes()
            .into_slice()
            .expect("fresh F-order PyArray3 is contiguous");
        maybe_detach(py, detach_work, || {
            rs_drcm2rgrid_into(
                ngrd, nyi, nxi, yi_sl, xi_sl, fi_sl, nyo, yo_sl, nxo, xo_sl, xmsg, ncrit, opt,
                fo_slice,
            )
        })
        .map_err(PyValueError::new_err)?
    };

    if ier != 0 {
        return Err(PyRuntimeError::new_err(format!(
            "drcm2rgrid backend returned ier={ier}"
        )));
    }

    Ok(out_arr.unbind())
}

/// Interpolate rectilinear-grid data `(nxi, nyi, ...)` to a curvilinear grid
/// `(lat2d, lon2d)`, returning a Fortran-order array of shape `(nxo, nyo, ngrd)`.
#[pyfunction]
#[pyo3(signature = (lat1d, lon1d, fi, lat2d, lon2d, xmsg=-99.0, ncrit=1, opt=1))]
#[allow(clippy::too_many_arguments)]
fn drgrid2rcm<'py>(
    py: Python<'py>,
    lat1d: &Bound<'py, PyAny>,
    lon1d: &Bound<'py, PyAny>,
    fi: &Bound<'py, PyAny>,
    lat2d: &Bound<'py, PyAny>,
    lon2d: &Bound<'py, PyAny>,
    xmsg: f64,
    ncrit: i32,
    opt: i32,
) -> PyResult<Py<PyArray3<f64>>> {
    let lat1d_arr = to_f64_dyn(py, lat1d)?;
    let lon1d_arr = to_f64_dyn(py, lon1d)?;
    let fi_arr = to_f64_dyn(py, fi)?;
    let lat2d_arr = to_f64_dyn(py, lat2d)?;
    let lon2d_arr = to_f64_dyn(py, lon2d)?;

    if lat1d_arr.ndim() != 1
        || lon1d_arr.ndim() != 1
        || fi_arr.ndim() < 2
        || lat2d_arr.ndim() != 2
        || lon2d_arr.ndim() != 2
    {
        return Err(PyValueError::new_err(
            "drgrid2rcm expects 1D source coords, 2D target coords, and fi with >=2 dims",
        ));
    }

    let nyi = lat1d_arr.shape()[0];
    let nxi = lon1d_arr.shape()[0];
    let nxo = lat2d_arr.shape()[0];
    let nyo = lat2d_arr.shape()[1];
    if lon2d_arr.shape()[0] != nxo || lon2d_arr.shape()[1] != nyo {
        return Err(PyValueError::new_err(
            "lat2d and lon2d must have the same shape",
        ));
    }
    if fi_arr.shape()[0] != nxi || fi_arr.shape()[1] != nyi {
        return Err(PyValueError::new_err(
            "fi leading dimensions must match lon1d/lat1d after transpose",
        ));
    }

    let ngrd = if fi_arr.ndim() > 2 {
        fi_arr.shape()[2]
    } else {
        1
    };

    let yi = to_contiguous_1d(&lat1d_arr);
    let xi = to_contiguous_1d(&lon1d_arr);
    let fi_f = to_fortran_fi(&fi_arr, nxi, nyi, ngrd)?;
    let yo = to_fortran_2d(&lat2d_arr);
    let xo = to_fortran_2d(&lon2d_arr);
    let (yi_sl, xi_sl, fi_sl, yo_sl, xo_sl): (&[f64], &[f64], &[f64], &[f64], &[f64]) =
        (&yi, &xi, &fi_f, &yo, &xo);

    let out_arr = PyArray3::<f64>::zeros(py, [nxo, nyo, ngrd], true);
    let n_pts = nxo.saturating_mul(nyo);
    let detach_work = if n_pts >= RCM_PAR_POINTS_THRESHOLD {
        PAR_WORK_THRESHOLD
    } else {
        n_pts.saturating_mul(ngrd)
    };
    let ier = {
        let mut rw = out_arr.readwrite();
        let mut view = rw.as_array_mut();
        let fo_slice = view
            .view_mut()
            .reversed_axes()
            .into_slice()
            .expect("fresh F-order PyArray3 is contiguous");
        maybe_detach(py, detach_work, || {
            rs_drgrid2rcm_into(
                ngrd, nyi, nxi, yi_sl, xi_sl, fi_sl, nyo, nxo, yo_sl, xo_sl, xmsg, ncrit, opt,
                fo_slice,
            )
        })
        .map_err(PyValueError::new_err)?
    };

    if ier != 0 {
        return Err(PyRuntimeError::new_err(format!(
            "drgrid2rcm backend returned ier={ier}"
        )));
    }

    Ok(out_arr.unbind())
}

pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(parent.py(), "rcm")?;
    m.add_function(wrap_pyfunction!(drcm2points, &m)?)?;
    m.add_function(wrap_pyfunction!(drcm2rgrid, &m)?)?;
    m.add_function(wrap_pyfunction!(drgrid2rcm, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}
