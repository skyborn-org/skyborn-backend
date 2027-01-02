//! PyO3 bindings for `skyborn-interp::rcm` (`drcm2points`, `drcm2rgrid`, `drgrid2rcm`).

use std::borrow::Cow;
use std::mem::MaybeUninit;

use numpy::{
    ndarray::{Ix2, Ix3},
    PyArray2, PyArray3, PyArrayDyn, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use skyborn_core::PAR_WORK_THRESHOLD;
use skyborn_interp::rcm::{
    drcm2points_into_uninit as rs_drcm2points_into_uninit,
    drcm2rgrid_into_uninit as rs_drcm2rgrid_into_uninit,
    drgrid2rcm_into_uninit as rs_drgrid2rcm_into_uninit, RCM_PAR_POINTS_THRESHOLD,
};

use crate::maybe_detach;

fn to_f64_dyn<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
) -> PyResult<PyReadonlyArrayDyn<'py, f64>> {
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
    let Ok(v2) = arr.as_array().into_dimensionality::<Ix2>() else {
        return Cow::Owned(Vec::new());
    };
    let (nx, ny) = (v2.shape()[0], v2.shape()[1]);
    if let Some(src) = v2.as_slice() {
        let total = nx * ny;
        let mut out = vec![0.0_f64; total];
        const TILE: usize = 16;
        let mut ix0 = 0usize;
        while ix0 < nx {
            let ix1 = (ix0 + TILE).min(nx);
            let mut iy0 = 0usize;
            while iy0 < ny {
                let iy1 = (iy0 + TILE).min(ny);
                for ix in ix0..ix1 {
                    let src_row = &src[ix * ny..];
                    for iy in iy0..iy1 {
                        out[iy * nx + ix] = src_row[iy];
                    }
                }
                iy0 = iy1;
            }
            ix0 = ix1;
        }
        return Cow::Owned(out);
    }
    let mut out = Vec::with_capacity(nx * ny);
    for iy in 0..ny {
        for ix in 0..nx {
            out.push(v2[[ix, iy]]);
        }
    }
    Cow::Owned(out)
}

fn validate_legacy_fi_ndim(ndim: usize, fn_name: &str, corder_name: &str) -> PyResult<()> {
    if ndim > 3 {
        return Err(PyValueError::new_err(format!(
            "{fn_name} supports at most 3D fi arrays (got {ndim}D); \
             use {corder_name} for arbitrary N-D C-order arrays"
        )));
    }
    Ok(())
}

fn to_fortran_fi<'a>(
    arr: &'a PyReadonlyArrayDyn<'_, f64>,
    nxi: usize,
    nyi: usize,
    ngrd: usize,
    fn_name: &str,
    corder_name: &str,
) -> PyResult<Cow<'a, [f64]>> {
    let ndim = arr.ndim();
    validate_legacy_fi_ndim(ndim, fn_name, corder_name)?;
    if arr.is_fortran_contiguous() {
        if let Some(sl) = arr.as_array().reversed_axes().to_slice() {
            return Ok(Cow::Borrowed(sl));
        }
    }
    let view = arr.as_array();
    if ndim == 2 {
        return Ok(to_fortran_2d(arr));
    }
    if ndim == 3 {
        let Ok(v3) = view.into_dimensionality::<Ix3>() else {
            return Err(PyValueError::new_err("fi must be a 3D array"));
        };
        let plane = nxi * nyi;
        let mut out = vec![0.0_f64; plane * ngrd];
        if let Some(src) = v3.as_slice() {
            // C-order `(ix, iy, ng)` -> Fortran-order `(ng, iy, ix)`: sequential reads over `src`.
            for ix in 0..nxi {
                let ix_src = ix * nyi * ngrd;
                for iy in 0..nyi {
                    let src_cell = &src[ix_src + iy * ngrd..ix_src + (iy + 1) * ngrd];
                    let dst_base = iy * nxi + ix;
                    for ng in 0..ngrd {
                        out[ng * plane + dst_base] = src_cell[ng];
                    }
                }
            }
            return Ok(Cow::Owned(out));
        }
        for ng in 0..ngrd {
            let dst_plane = &mut out[ng * plane..(ng + 1) * plane];
            for iy in 0..nyi {
                for ix in 0..nxi {
                    dst_plane[iy * nxi + ix] = v3[[ix, iy, ng]];
                }
            }
        }
        return Ok(Cow::Owned(out));
    }

    Err(PyValueError::new_err(format!(
        "{fn_name} expects a 2D or 3D fi array (got {ndim}D)"
    )))
}

enum CContigF64<'py> {
    Borrowed(PyReadonlyArrayDyn<'py, f64>),
    Owned(Vec<usize>, Vec<f64>),
}

impl<'py> CContigF64<'py> {
    fn extract(py: Python<'py>, obj: &Bound<'py, PyAny>) -> PyResult<Self> {
        if let Ok(arr64) = obj.extract::<PyReadonlyArrayDyn<'py, f64>>() {
            if arr64.is_c_contiguous() && arr64.as_slice().is_ok() {
                return Ok(Self::Borrowed(arr64));
            }
            let shape = arr64.shape().to_vec();
            let data: Vec<f64> = arr64.as_array().iter().copied().collect();
            return Ok(Self::Owned(shape, data));
        }
        if let Ok(arr32) = obj.extract::<PyReadonlyArrayDyn<'py, f32>>() {
            let shape = arr32.shape().to_vec();
            let data: Vec<f64> = arr32.as_array().iter().map(|&v| v as f64).collect();
            return Ok(Self::Owned(shape, data));
        }
        let np = py.import("numpy")?;
        let f64_dtype = np.getattr("float64")?;
        let arr_obj = np.call_method1("asarray", (obj, f64_dtype))?;
        let arr64 = arr_obj.extract::<PyReadonlyArrayDyn<'py, f64>>()?;
        if arr64.is_c_contiguous() && arr64.as_slice().is_ok() {
            return Ok(Self::Borrowed(arr64));
        }
        let shape = arr64.shape().to_vec();
        let data: Vec<f64> = arr64.as_array().iter().copied().collect();
        Ok(Self::Owned(shape, data))
    }

    fn shape(&self) -> &[usize] {
        match self {
            Self::Borrowed(a) => a.shape(),
            Self::Owned(s, _) => s.as_slice(),
        }
    }

    fn as_slice(&self) -> &[f64] {
        match self {
            Self::Borrowed(a) => a.as_slice().unwrap_or(&[]),
            Self::Owned(_, v) => v.as_slice(),
        }
    }
}

/// C-order NaN-native `drcm2points`: accepts `(nyi, nxi)` `lat2d`/`lon2d` and `(..., nyi, nxi)` `fi`,
/// returning a C-order array of shape `fi.shape[:-2] + (nxyo,)` with zero transpose roundtrips.
#[pyfunction]
#[pyo3(signature = (lat2d, lon2d, fi, lat1d, lon1d, xmsg=None, opt=0))]
#[allow(clippy::too_many_arguments)]
fn drcm2points_corder<'py>(
    py: Python<'py>,
    lat2d: &Bound<'py, PyAny>,
    lon2d: &Bound<'py, PyAny>,
    fi: &Bound<'py, PyAny>,
    lat1d: &Bound<'py, PyAny>,
    lon1d: &Bound<'py, PyAny>,
    xmsg: Option<f64>,
    opt: i32,
) -> PyResult<Py<PyArrayDyn<f64>>> {
    let lat2d_c = CContigF64::extract(py, lat2d)?;
    let lon2d_c = CContigF64::extract(py, lon2d)?;
    let fi_c = CContigF64::extract(py, fi)?;
    let lat1d_c = CContigF64::extract(py, lat1d)?;
    let lon1d_c = CContigF64::extract(py, lon1d)?;

    if lat2d_c.shape().len() != 2
        || lon2d_c.shape().len() != 2
        || fi_c.shape().len() < 2
        || lat1d_c.shape().len() != 1
        || lon1d_c.shape().len() != 1
    {
        return Err(PyValueError::new_err(
            "drcm2points_corder expects 2D lat/lon grids, 1D target coords, and fi with >=2 dims",
        ));
    }

    let nyi = lat2d_c.shape()[0];
    let nxi = lat2d_c.shape()[1];
    if lon2d_c.shape()[0] != nyi || lon2d_c.shape()[1] != nxi {
        return Err(PyValueError::new_err(
            "lat2d and lon2d must have the same shape",
        ));
    }
    let fi_shape = fi_c.shape();
    let fi_ndim = fi_shape.len();
    if fi_shape[fi_ndim - 2] != nyi || fi_shape[fi_ndim - 1] != nxi {
        return Err(PyValueError::new_err(
            "fi trailing dimensions must match lat2d/lon2d",
        ));
    }
    let nxyo = lat1d_c.shape()[0];
    if lon1d_c.shape()[0] != nxyo {
        return Err(PyValueError::new_err(
            "lat1d and lon1d must have the same length",
        ));
    }

    let lead_shape = &fi_shape[..fi_ndim - 2];
    let mut ngrd = 1usize;
    for &d in lead_shape {
        ngrd = ngrd
            .checked_mul(d)
            .ok_or_else(|| PyValueError::new_err("fi size overflow"))?;
    }
    let mut out_shape = Vec::with_capacity(lead_shape.len() + 1);
    out_shape.extend_from_slice(lead_shape);
    out_shape.push(nxyo);
    let total_out = ngrd
        .checked_mul(nxyo)
        .ok_or_else(|| PyValueError::new_err("output size overflow"))?;

    // SAFETY: `out_arr` is uniquely owned with `total_out` elements initialized below when non-empty.
    let out_arr = unsafe { PyArrayDyn::<f64>::new(py, out_shape.as_slice(), false) };
    if total_out == 0 {
        return Ok(out_arr.unbind());
    }

    let xmsg_val = xmsg.unwrap_or(f64::NAN);
    let (yi_sl, xi_sl, fi_sl, yo_sl, xo_sl) = (
        lat2d_c.as_slice(),
        lon2d_c.as_slice(),
        fi_c.as_slice(),
        lat1d_c.as_slice(),
        lon1d_c.as_slice(),
    );
    let detach_work = if nxyo >= RCM_PAR_POINTS_THRESHOLD {
        PAR_WORK_THRESHOLD
    } else {
        nxyo.saturating_mul(nxi)
            .saturating_mul(nyi.max(1))
            .saturating_add(total_out)
    };
    // SAFETY: `out_arr` has `total_out` elements and `rs_drcm2points_into_uninit` initializes all of them.
    let fo_slice = unsafe {
        std::slice::from_raw_parts_mut(out_arr.data() as *mut MaybeUninit<f64>, total_out)
    };
    let ier = maybe_detach(py, detach_work, || {
        rs_drcm2points_into_uninit(
            ngrd, nyi, nxi, yi_sl, xi_sl, fi_sl, nxyo, yo_sl, xo_sl, xmsg_val, opt, 1, 1, fo_slice,
        )
    })
    .map_err(PyValueError::new_err)?;

    if ier != 0 {
        return Err(PyRuntimeError::new_err(format!(
            "drcm2points_corder backend returned ier={ier}"
        )));
    }
    Ok(out_arr.unbind())
}

/// C-order NaN-native `drcm2rgrid`: accepts `(nyi, nxi)` `lat2d`/`lon2d` and `(..., nyi, nxi)` `fi`,
/// returning a C-order array of shape `fi.shape[:-2] + (len(lat1d), len(lon1d))`.
#[pyfunction]
#[pyo3(signature = (lat2d, lon2d, fi, lat1d, lon1d, xmsg=None, ncrit=1, opt=1))]
#[allow(clippy::too_many_arguments)]
fn drcm2rgrid_corder<'py>(
    py: Python<'py>,
    lat2d: &Bound<'py, PyAny>,
    lon2d: &Bound<'py, PyAny>,
    fi: &Bound<'py, PyAny>,
    lat1d: &Bound<'py, PyAny>,
    lon1d: &Bound<'py, PyAny>,
    xmsg: Option<f64>,
    ncrit: i32,
    opt: i32,
) -> PyResult<Py<PyArrayDyn<f64>>> {
    let lat2d_c = CContigF64::extract(py, lat2d)?;
    let lon2d_c = CContigF64::extract(py, lon2d)?;
    let fi_c = CContigF64::extract(py, fi)?;
    let lat1d_c = CContigF64::extract(py, lat1d)?;
    let lon1d_c = CContigF64::extract(py, lon1d)?;

    if lat2d_c.shape().len() != 2
        || lon2d_c.shape().len() != 2
        || fi_c.shape().len() < 2
        || lat1d_c.shape().len() != 1
        || lon1d_c.shape().len() != 1
    {
        return Err(PyValueError::new_err(
            "drcm2rgrid_corder expects 2D lat/lon grids, 1D target coords, and fi with >=2 dims",
        ));
    }

    let nyi = lat2d_c.shape()[0];
    let nxi = lat2d_c.shape()[1];
    if lon2d_c.shape()[0] != nyi || lon2d_c.shape()[1] != nxi {
        return Err(PyValueError::new_err(
            "lat2d and lon2d must have the same shape",
        ));
    }
    let fi_shape = fi_c.shape();
    let fi_ndim = fi_shape.len();
    if fi_shape[fi_ndim - 2] != nyi || fi_shape[fi_ndim - 1] != nxi {
        return Err(PyValueError::new_err(
            "fi trailing dimensions must match lat2d/lon2d",
        ));
    }
    let nyo = lat1d_c.shape()[0];
    let nxo = lon1d_c.shape()[0];
    if nyo == 0 || nxo == 0 {
        return Err(PyValueError::new_err(
            "target coordinate arrays must be non-empty",
        ));
    }

    let lead_shape = &fi_shape[..fi_ndim - 2];
    let mut ngrd = 1usize;
    for &d in lead_shape {
        ngrd = ngrd
            .checked_mul(d)
            .ok_or_else(|| PyValueError::new_err("fi size overflow"))?;
    }
    let mut out_shape = Vec::with_capacity(lead_shape.len() + 2);
    out_shape.extend_from_slice(lead_shape);
    out_shape.push(nyo);
    out_shape.push(nxo);
    let n_pts = nxo
        .checked_mul(nyo)
        .ok_or_else(|| PyValueError::new_err("output grid overflow"))?;
    let total_out = ngrd
        .checked_mul(n_pts)
        .ok_or_else(|| PyValueError::new_err("output size overflow"))?;

    // SAFETY: `out_arr` is uniquely owned with `total_out` elements initialized below when non-empty.
    let out_arr = unsafe { PyArrayDyn::<f64>::new(py, out_shape.as_slice(), false) };
    if total_out == 0 {
        return Ok(out_arr.unbind());
    }

    let xmsg_val = xmsg.unwrap_or(f64::NAN);
    let (yi_sl, xi_sl, fi_sl, yo_sl, xo_sl) = (
        lat2d_c.as_slice(),
        lon2d_c.as_slice(),
        fi_c.as_slice(),
        lat1d_c.as_slice(),
        lon1d_c.as_slice(),
    );
    let detach_work = if n_pts >= RCM_PAR_POINTS_THRESHOLD {
        PAR_WORK_THRESHOLD
    } else {
        total_out
    };
    // SAFETY: `out_arr` has `total_out` elements and `rs_drcm2rgrid_into_uninit` initializes all of them.
    let fo_slice = unsafe {
        std::slice::from_raw_parts_mut(out_arr.data() as *mut MaybeUninit<f64>, total_out)
    };
    let ier = maybe_detach(py, detach_work, || {
        rs_drcm2rgrid_into_uninit(
            ngrd, nyi, nxi, yi_sl, xi_sl, fi_sl, nyo, yo_sl, nxo, xo_sl, xmsg_val, ncrit, opt,
            fo_slice,
        )
    })
    .map_err(PyValueError::new_err)?;

    if ier != 0 {
        return Err(PyRuntimeError::new_err(format!(
            "drcm2rgrid_corder backend returned ier={ier}"
        )));
    }
    Ok(out_arr.unbind())
}

/// C-order NaN-native `drgrid2rcm`: accepts 1D `lat1d`/`lon1d`, `(..., nyi, nxi)` `fi`, and
/// `(nyo, nxo)` `lat2d`/`lon2d`, returning a C-order array of shape `fi.shape[:-2] + (nyo, nxo)`.
#[pyfunction]
#[pyo3(signature = (lat1d, lon1d, fi, lat2d, lon2d, xmsg=None, ncrit=1, opt=1))]
#[allow(clippy::too_many_arguments)]
fn drgrid2rcm_corder<'py>(
    py: Python<'py>,
    lat1d: &Bound<'py, PyAny>,
    lon1d: &Bound<'py, PyAny>,
    fi: &Bound<'py, PyAny>,
    lat2d: &Bound<'py, PyAny>,
    lon2d: &Bound<'py, PyAny>,
    xmsg: Option<f64>,
    ncrit: i32,
    opt: i32,
) -> PyResult<Py<PyArrayDyn<f64>>> {
    let lat1d_c = CContigF64::extract(py, lat1d)?;
    let lon1d_c = CContigF64::extract(py, lon1d)?;
    let fi_c = CContigF64::extract(py, fi)?;
    let lat2d_c = CContigF64::extract(py, lat2d)?;
    let lon2d_c = CContigF64::extract(py, lon2d)?;

    if lat1d_c.shape().len() != 1
        || lon1d_c.shape().len() != 1
        || fi_c.shape().len() < 2
        || lat2d_c.shape().len() != 2
        || lon2d_c.shape().len() != 2
    {
        return Err(PyValueError::new_err(
            "drgrid2rcm_corder expects 1D source coords, 2D target coords, and fi with >=2 dims",
        ));
    }

    let nyi = lat1d_c.shape()[0];
    let nxi = lon1d_c.shape()[0];
    let nyo = lat2d_c.shape()[0];
    let nxo = lat2d_c.shape()[1];
    if lon2d_c.shape()[0] != nyo || lon2d_c.shape()[1] != nxo {
        return Err(PyValueError::new_err(
            "lat2d and lon2d must have the same shape",
        ));
    }
    let fi_shape = fi_c.shape();
    let fi_ndim = fi_shape.len();
    if fi_shape[fi_ndim - 2] != nyi || fi_shape[fi_ndim - 1] != nxi {
        return Err(PyValueError::new_err(
            "fi trailing dimensions must match lat1d/lon1d",
        ));
    }

    let lead_shape = &fi_shape[..fi_ndim - 2];
    let mut ngrd = 1usize;
    for &d in lead_shape {
        ngrd = ngrd
            .checked_mul(d)
            .ok_or_else(|| PyValueError::new_err("fi size overflow"))?;
    }
    let mut out_shape = Vec::with_capacity(lead_shape.len() + 2);
    out_shape.extend_from_slice(lead_shape);
    out_shape.push(nyo);
    out_shape.push(nxo);
    let n_pts = nxo
        .checked_mul(nyo)
        .ok_or_else(|| PyValueError::new_err("output grid overflow"))?;
    let total_out = ngrd
        .checked_mul(n_pts)
        .ok_or_else(|| PyValueError::new_err("output size overflow"))?;

    // SAFETY: `out_arr` is uniquely owned with `total_out` elements initialized below when non-empty.
    let out_arr = unsafe { PyArrayDyn::<f64>::new(py, out_shape.as_slice(), false) };
    if total_out == 0 {
        return Ok(out_arr.unbind());
    }

    let xmsg_val = xmsg.unwrap_or(f64::NAN);
    let (yi_sl, xi_sl, fi_sl, yo_sl, xo_sl) = (
        lat1d_c.as_slice(),
        lon1d_c.as_slice(),
        fi_c.as_slice(),
        lat2d_c.as_slice(),
        lon2d_c.as_slice(),
    );
    let detach_work = if n_pts >= RCM_PAR_POINTS_THRESHOLD {
        PAR_WORK_THRESHOLD
    } else {
        total_out
    };
    // SAFETY: `out_arr` has `total_out` elements and `rs_drgrid2rcm_into_uninit` initializes all of them.
    let fo_slice = unsafe {
        std::slice::from_raw_parts_mut(out_arr.data() as *mut MaybeUninit<f64>, total_out)
    };
    let ier = maybe_detach(py, detach_work, || {
        rs_drgrid2rcm_into_uninit(
            ngrd, nyi, nxi, yi_sl, xi_sl, fi_sl, nyo, nxo, yo_sl, xo_sl, xmsg_val, ncrit, opt,
            fo_slice,
        )
    })
    .map_err(PyValueError::new_err)?;

    if ier != 0 {
        return Err(PyRuntimeError::new_err(format!(
            "drgrid2rcm_corder backend returned ier={ier}"
        )));
    }
    Ok(out_arr.unbind())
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
    validate_legacy_fi_ndim(fi_arr.ndim(), "drcm2points", "drcm2points_corder")?;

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
    let fi_f = to_fortran_fi(&fi_arr, nxi, nyi, ngrd, "drcm2points", "drcm2points_corder")?;
    let yo = to_contiguous_1d(&lat1d_arr);
    let xo = to_contiguous_1d(&lon1d_arr);
    let (yi_sl, xi_sl, fi_sl, yo_sl, xo_sl) = (&*yi, &*xi, &*fi_f, &*yo, &*xo);

    // SAFETY: `out_arr` is uniquely owned, F-contiguous with `nxyo * ngrd` elements.
    let out_arr = unsafe { PyArray2::<f64>::new(py, [nxyo, ngrd], true) };
    let detach_work = if nxyo >= RCM_PAR_POINTS_THRESHOLD {
        PAR_WORK_THRESHOLD
    } else {
        nxyo.saturating_mul(nxi)
            .saturating_mul(nyi.max(1))
            .saturating_add(nxyo.saturating_mul(ngrd))
    };
    let ier = {
        // SAFETY: `out_arr` is uniquely owned, F-contiguous with `nxyo * ngrd` elements,
        // and `rs_drcm2points_into_uninit` writes every element before returning `Ok`.
        let fo_slice = unsafe {
            std::slice::from_raw_parts_mut(out_arr.data() as *mut MaybeUninit<f64>, nxyo * ngrd)
        };
        maybe_detach(py, detach_work, || {
            rs_drcm2points_into_uninit(
                ngrd, nyi, nxi, yi_sl, xi_sl, fi_sl, nxyo, yo_sl, xo_sl, xmsg, opt, 1, 1, fo_slice,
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
    validate_legacy_fi_ndim(fi_arr.ndim(), "drcm2rgrid", "drcm2rgrid_corder")?;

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
    let fi_f = to_fortran_fi(&fi_arr, nxi, nyi, ngrd, "drcm2rgrid", "drcm2rgrid_corder")?;
    let yo = to_contiguous_1d(&lat1d_arr);
    let xo = to_contiguous_1d(&lon1d_arr);
    let (yi_sl, xi_sl, fi_sl, yo_sl, xo_sl) = (&*yi, &*xi, &*fi_f, &*yo, &*xo);

    let n_pts = nxo.saturating_mul(nyo);
    // SAFETY: `out_arr` is uniquely owned, F-contiguous with `n_pts * ngrd` elements.
    let out_arr = unsafe { PyArray3::<f64>::new(py, [nxo, nyo, ngrd], true) };
    let detach_work = if n_pts >= RCM_PAR_POINTS_THRESHOLD {
        PAR_WORK_THRESHOLD
    } else {
        n_pts.saturating_mul(ngrd)
    };
    let ier = {
        // SAFETY: `out_arr` is uniquely owned, F-contiguous with `n_pts * ngrd` elements,
        // and `rs_drcm2rgrid_into_uninit` writes every element before returning `Ok`.
        let fo_slice = unsafe {
            std::slice::from_raw_parts_mut(out_arr.data() as *mut MaybeUninit<f64>, n_pts * ngrd)
        };
        maybe_detach(py, detach_work, || {
            rs_drcm2rgrid_into_uninit(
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
    validate_legacy_fi_ndim(fi_arr.ndim(), "drgrid2rcm", "drgrid2rcm_corder")?;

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
    let fi_f = to_fortran_fi(&fi_arr, nxi, nyi, ngrd, "drgrid2rcm", "drgrid2rcm_corder")?;
    let yo = to_fortran_2d(&lat2d_arr);
    let xo = to_fortran_2d(&lon2d_arr);
    let (yi_sl, xi_sl, fi_sl, yo_sl, xo_sl) = (&*yi, &*xi, &*fi_f, &*yo, &*xo);

    let n_pts = nxo.saturating_mul(nyo);
    // SAFETY: `out_arr` is uniquely owned, F-contiguous with `n_pts * ngrd` elements.
    let out_arr = unsafe { PyArray3::<f64>::new(py, [nxo, nyo, ngrd], true) };
    let detach_work = if n_pts >= RCM_PAR_POINTS_THRESHOLD {
        PAR_WORK_THRESHOLD
    } else {
        n_pts.saturating_mul(ngrd)
    };
    let ier = {
        // SAFETY: `out_arr` is uniquely owned, F-contiguous with `n_pts * ngrd` elements,
        // and `rs_drgrid2rcm_into_uninit` writes every element before returning `Ok`.
        let fo_slice = unsafe {
            std::slice::from_raw_parts_mut(out_arr.data() as *mut MaybeUninit<f64>, n_pts * ngrd)
        };
        maybe_detach(py, detach_work, || {
            rs_drgrid2rcm_into_uninit(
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
    m.add_function(wrap_pyfunction!(drcm2points_corder, &m)?)?;
    m.add_function(wrap_pyfunction!(drcm2rgrid_corder, &m)?)?;
    m.add_function(wrap_pyfunction!(drgrid2rcm_corder, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}
