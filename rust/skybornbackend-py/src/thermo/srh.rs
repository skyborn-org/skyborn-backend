//! PyO3 bindings for `skyborn-thermo::srh` (100% parity with `srh_core_module.c`).

use std::mem::MaybeUninit;

use numpy::ndarray::Ix3;
use numpy::{
    PyArray2, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use skyborn_thermo::srh::{
    srh_grid_into_uninit as rs_srh_grid_into_uninit, srh_profile as rs_srh_profile, GridInput3D,
};

use crate::maybe_detach;

enum F64Seq<'py> {
    Borrowed(PyReadonlyArrayDyn<'py, f64>),
    Owned(Vec<f64>),
}

impl<'py> F64Seq<'py> {
    #[inline]
    fn as_slice(&self) -> &[f64] {
        match self {
            Self::Borrowed(a) => a.as_slice().expect("validated 1D contiguous"),
            Self::Owned(v) => v.as_slice(),
        }
    }
}

fn extract_f64_1d<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    ndim_err: &str,
) -> PyResult<F64Seq<'py>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArrayDyn<'py, f64>>() {
        if arr.ndim() != 1 {
            return Err(PyValueError::new_err(ndim_err.to_string()));
        }
        if arr.as_slice().is_ok() {
            return Ok(F64Seq::Borrowed(arr));
        }
        return Ok(F64Seq::Owned(arr.as_array().iter().copied().collect()));
    }
    if let Ok(arr32) = obj.extract::<PyReadonlyArrayDyn<'py, f32>>() {
        if arr32.ndim() != 1 {
            return Err(PyValueError::new_err(ndim_err.to_string()));
        }
        return Ok(F64Seq::Owned(
            arr32.as_array().iter().map(|&v| v as f64).collect(),
        ));
    }
    if let Ok(untyped) = obj.cast::<PyUntypedArray>() {
        if untyped.ndim() != 1 {
            return Err(PyValueError::new_err(ndim_err.to_string()));
        }
    }
    let np = py.import("numpy")?;
    let arr_obj = np.call_method1("asarray", (obj, np.getattr("float64")?))?;
    let arr = arr_obj
        .extract::<PyReadonlyArrayDyn<'py, f64>>()
        .map_err(|_| PyValueError::new_err(ndim_err.to_string()))?;
    if arr.ndim() != 1 {
        return Err(PyValueError::new_err(ndim_err.to_string()));
    }
    if arr.as_slice().is_ok() {
        Ok(F64Seq::Borrowed(arr))
    } else {
        Ok(F64Seq::Owned(arr.as_array().iter().copied().collect()))
    }
}

enum F64Grid3D<'py> {
    BorrowedFortran {
        arr: PyReadonlyArrayDyn<'py, f64>,
        shape: [usize; 3],
    },
    BorrowedCOrder {
        arr: PyReadonlyArrayDyn<'py, f64>,
        shape: [usize; 3],
    },
    OwnedFortran {
        buf: Vec<f64>,
        shape: [usize; 3],
    },
}

impl<'py> F64Grid3D<'py> {
    #[inline]
    fn shape(&self) -> [usize; 3] {
        match self {
            Self::BorrowedFortran { shape, .. }
            | Self::BorrowedCOrder { shape, .. }
            | Self::OwnedFortran { shape, .. } => *shape,
        }
    }

    #[inline]
    fn as_grid_input(&self) -> GridInput3D<'_> {
        match self {
            Self::BorrowedFortran { arr, .. } => GridInput3D::Fortran(
                arr.as_array()
                    .reversed_axes()
                    .to_slice()
                    .expect("validated F-contiguous"),
            ),
            Self::BorrowedCOrder { arr, .. } => {
                GridInput3D::COrder(arr.as_slice().expect("validated C-contiguous"))
            }
            Self::OwnedFortran { buf, .. } => GridInput3D::Fortran(buf.as_slice()),
        }
    }
}

fn pack_3d_f_order<T: Copy + Into<f64>>(arr: &numpy::ndarray::ArrayViewD<'_, T>) -> Vec<f64> {
    let v3 = arr
        .view()
        .into_dimensionality::<Ix3>()
        .expect("caller verified ndim == 3");
    let (nlev, nlat, nlon) = (v3.shape()[0], v3.shape()[1], v3.shape()[2]);
    let mut out = Vec::with_capacity(nlev * nlat * nlon);
    for i in 0..nlon {
        for j in 0..nlat {
            for k in 0..nlev {
                out.push(v3[[k, j, i]].into());
            }
        }
    }
    out
}

fn extract_f64_3d<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    ndim_err: &str,
) -> PyResult<F64Grid3D<'py>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArrayDyn<'py, f64>>() {
        if arr.ndim() != 3 {
            return Err(PyValueError::new_err(ndim_err.to_string()));
        }
        let s = arr.shape();
        let shape = [s[0], s[1], s[2]];
        if arr.is_fortran_contiguous() && arr.as_array().reversed_axes().to_slice().is_some() {
            return Ok(F64Grid3D::BorrowedFortran { arr, shape });
        }
        if arr.is_c_contiguous() && arr.as_slice().is_ok() {
            return Ok(F64Grid3D::BorrowedCOrder { arr, shape });
        }
        let buf = pack_3d_f_order(&arr.as_array());
        return Ok(F64Grid3D::OwnedFortran { buf, shape });
    }
    if let Ok(arr32) = obj.extract::<PyReadonlyArrayDyn<'py, f32>>() {
        if arr32.ndim() != 3 {
            return Err(PyValueError::new_err(ndim_err.to_string()));
        }
        let s = arr32.shape();
        let shape = [s[0], s[1], s[2]];
        let buf = pack_3d_f_order(&arr32.as_array());
        return Ok(F64Grid3D::OwnedFortran { buf, shape });
    }
    if let Ok(untyped) = obj.cast::<PyUntypedArray>() {
        if untyped.ndim() != 3 {
            return Err(PyValueError::new_err(ndim_err.to_string()));
        }
    }
    let np = py.import("numpy")?;
    let arr_obj = np.call_method1("asarray", (obj, np.getattr("float64")?))?;
    let arr = arr_obj
        .extract::<PyReadonlyArrayDyn<'py, f64>>()
        .map_err(|_| PyValueError::new_err(ndim_err.to_string()))?;
    if arr.ndim() != 3 {
        return Err(PyValueError::new_err(ndim_err.to_string()));
    }
    let s = arr.shape();
    let shape = [s[0], s[1], s[2]];
    if arr.is_fortran_contiguous() && arr.as_array().reversed_axes().to_slice().is_some() {
        Ok(F64Grid3D::BorrowedFortran { arr, shape })
    } else if arr.is_c_contiguous() && arr.as_slice().is_ok() {
        Ok(F64Grid3D::BorrowedCOrder { arr, shape })
    } else {
        let buf = pack_3d_f_order(&arr.as_array());
        Ok(F64Grid3D::OwnedFortran { buf, shape })
    }
}

#[inline]
unsafe fn raw_uninit_mut<'a, T: numpy::Element, D: numpy::ndarray::Dimension>(
    arr: &'a Bound<'_, numpy::PyArray<T, D>>,
    len: usize,
) -> &'a mut [MaybeUninit<T>] {
    if len == 0 {
        &mut []
    } else {
        std::slice::from_raw_parts_mut(arr.data() as *mut MaybeUninit<T>, len)
    }
}

/// Compute `(positive, negative, total)` storm-relative helicity for one profile.
#[pyfunction]
#[pyo3(signature = (height, u, v, depth, bottom=0.0, storm_u=0.0, storm_v=0.0))]
#[allow(clippy::too_many_arguments)]
fn srh_profile<'py>(
    py: Python<'py>,
    height: &Bound<'py, PyAny>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    depth: f64,
    bottom: f64,
    storm_u: f64,
    storm_v: f64,
) -> PyResult<(f64, f64, f64)> {
    const NDIM_ERR: &str = "height, u, and v must be 1D arrays";
    let h = extract_f64_1d(py, height, NDIM_ERR)?;
    let ua = extract_f64_1d(py, u, NDIM_ERR)?;
    let va = extract_f64_1d(py, v, NDIM_ERR)?;

    let h_s = h.as_slice();
    let u_s = ua.as_slice();
    let v_s = va.as_slice();
    let nlev = h_s.len();
    if u_s.len() != nlev || v_s.len() != nlev {
        return Err(PyValueError::new_err(
            "height, u, and v must share a length",
        ));
    }

    let res = maybe_detach(py, nlev, || {
        rs_srh_profile(h_s, u_s, v_s, depth, bottom, storm_u, storm_v)
    })
    .map_err(PyValueError::new_err)?;
    Ok((res.pos, res.neg, res.total))
}

/// Compute storm-relative helicity for a 3D grid of profiles.
#[pyfunction]
#[pyo3(signature = (height, u, v, depth, bottom=0.0, storm_u=0.0, storm_v=0.0))]
#[allow(clippy::too_many_arguments)]
fn srh_grid<'py>(
    py: Python<'py>,
    height: &Bound<'py, PyAny>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    depth: f64,
    bottom: f64,
    storm_u: f64,
    storm_v: f64,
) -> PyResult<(Py<PyArray2<f64>>, Py<PyArray2<f64>>, Py<PyArray2<f64>>)> {
    const NDIM_ERR: &str = "height, u, and v must be 3D arrays";
    let h = extract_f64_3d(py, height, NDIM_ERR)?;
    let ua = extract_f64_3d(py, u, NDIM_ERR)?;
    let va = extract_f64_3d(py, v, NDIM_ERR)?;

    let hs = h.shape();
    if ua.shape() != hs || va.shape() != hs {
        return Err(PyValueError::new_err("height, u, and v must share a shape"));
    }
    let (nlev, nlat, nlon) = (hs[0], hs[1], hs[2]);
    let ncols = nlat
        .checked_mul(nlon)
        .ok_or_else(|| PyValueError::new_err("grid dimensions overflow"))?;
    let total = nlev
        .checked_mul(ncols)
        .ok_or_else(|| PyValueError::new_err("grid dimensions overflow"))?;

    let h_g = h.as_grid_input();
    let u_g = ua.as_grid_input();
    let v_g = va.as_grid_input();

    let pos_arr = unsafe { PyArray2::<f64>::new(py, [nlat, nlon], true) };
    let neg_arr = unsafe { PyArray2::<f64>::new(py, [nlat, nlon], true) };
    let tot_arr = unsafe { PyArray2::<f64>::new(py, [nlat, nlon], true) };

    unsafe {
        let pos_raw = raw_uninit_mut(&pos_arr, ncols);
        let neg_raw = raw_uninit_mut(&neg_arr, ncols);
        let tot_raw = raw_uninit_mut(&tot_arr, ncols);
        maybe_detach(py, total, || {
            rs_srh_grid_into_uninit(
                nlev, nlat, nlon, h_g, u_g, v_g, depth, bottom, storm_u, storm_v, pos_raw,
                neg_raw, tot_raw,
            )
        })
        .map_err(PyValueError::new_err)?;
    }

    Ok((pos_arr.unbind(), neg_arr.unbind(), tot_arr.unbind()))
}

/// Register the `srh` PyO3 submodule onto `_backend_rs`.
pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(parent.py(), "srh")?;
    m.add_function(wrap_pyfunction!(srh_profile, &m)?)?;
    m.add_function(wrap_pyfunction!(srh_grid, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}
