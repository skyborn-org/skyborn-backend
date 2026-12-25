//! PyO3 bindings for `skyborn-thermo::srh` (100% parity with `srh_core_module.c`).

use std::mem::MaybeUninit;

use numpy::ndarray::Ix3;
use numpy::{PyArray2, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use skyborn_thermo::srh::{
    srh_grid_with_order as rs_srh_grid_with_order, srh_profile as rs_srh_profile, GridInput3D,
};

use crate::maybe_detach;

type SrhGridOut = (Py<PyArray2<f64>>, Py<PyArray2<f64>>, Py<PyArray2<f64>>);

enum F64Seq<'py> {
    Borrowed(PyReadonlyArrayDyn<'py, f64>),
    Owned(Vec<f64>),
}

impl<'py> F64Seq<'py> {
    #[inline]
    fn as_slice(&self) -> &[f64] {
        match self {
            Self::Borrowed(a) => a.as_slice().unwrap_or(&[]),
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
    Broadcast1D {
        buf: Vec<f64>,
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
            | Self::Broadcast1D { shape, .. }
            | Self::OwnedFortran { shape, .. } => *shape,
        }
    }

    #[inline]
    fn is_c_order(&self) -> bool {
        matches!(self, Self::BorrowedCOrder { .. })
    }

    #[inline]
    fn as_height_1d(&self) -> Option<&[f64]> {
        match self {
            Self::Broadcast1D { buf, .. } => Some(buf.as_slice()),
            _ => None,
        }
    }

    #[inline]
    fn as_grid_input(&self) -> GridInput3D<'_> {
        match self {
            Self::BorrowedFortran { arr, .. } => {
                GridInput3D::Fortran(arr.as_array().reversed_axes().to_slice().unwrap_or(&[]))
            }
            Self::BorrowedCOrder { arr, .. } => GridInput3D::COrder(arr.as_slice().unwrap_or(&[])),
            Self::Broadcast1D { .. } => GridInput3D::Fortran(&[]),
            Self::OwnedFortran { buf, .. } => GridInput3D::Fortran(buf.as_slice()),
        }
    }
}

fn pack_3d_f_order<T: Copy + Into<f64>>(arr: &numpy::ndarray::ArrayViewD<'_, T>) -> Vec<f64> {
    let Ok(v3) = arr.view().into_dimensionality::<Ix3>() else {
        return Vec::new();
    };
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

fn try_extract_broadcast_1d<T: Copy + Into<f64>>(
    arr: &numpy::ndarray::ArrayViewD<'_, T>,
    strides: &[isize],
    shape: [usize; 3],
) -> Option<Vec<f64>> {
    if strides.len() == 3 && strides[1] == 0 && strides[2] == 0 && shape[1] > 0 && shape[2] > 0 {
        let v3 = arr.view().into_dimensionality::<Ix3>().ok()?;
        let mut buf = Vec::with_capacity(shape[0]);
        for k in 0..shape[0] {
            buf.push(v3[[k, 0, 0]].into());
        }
        Some(buf)
    } else {
        None
    }
}

fn extract_f64_3d<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    ndim_err: &str,
    allow_broadcast_1d: bool,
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
        if allow_broadcast_1d {
            if let Some(buf) = try_extract_broadcast_1d(&arr.as_array(), arr.strides(), shape) {
                return Ok(F64Grid3D::Broadcast1D { buf, shape });
            }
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
        if allow_broadcast_1d {
            if let Some(buf) = try_extract_broadcast_1d(&arr32.as_array(), arr32.strides(), shape) {
                return Ok(F64Grid3D::Broadcast1D { buf, shape });
            }
        }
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
    } else if allow_broadcast_1d {
        if let Some(buf) = try_extract_broadcast_1d(&arr.as_array(), arr.strides(), shape) {
            return Ok(F64Grid3D::Broadcast1D { buf, shape });
        }
        let buf = pack_3d_f_order(&arr.as_array());
        Ok(F64Grid3D::OwnedFortran { buf, shape })
    } else {
        let buf = pack_3d_f_order(&arr.as_array());
        Ok(F64Grid3D::OwnedFortran { buf, shape })
    }
}

/// # Safety
/// `ptr` must point to a uniquely owned uninitialized buffer of at least `len` elements.
#[inline]
unsafe fn ptr_uninit_mut<'a, T>(ptr: *mut T, len: usize) -> &'a mut [MaybeUninit<T>] {
    if len == 0 {
        &mut []
    } else {
        // SAFETY: Caller guarantees `ptr` points to a uniquely owned buffer of `len` elements.
        unsafe { std::slice::from_raw_parts_mut(ptr as *mut MaybeUninit<T>, len) }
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
) -> PyResult<SrhGridOut> {
    const NDIM_ERR: &str = "height, u, and v must be 3D arrays";
    let h = extract_f64_3d(py, height, NDIM_ERR, true)?;
    let ua = extract_f64_3d(py, u, NDIM_ERR, false)?;
    let va = extract_f64_3d(py, v, NDIM_ERR, false)?;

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

    let c_order_out = ua.is_c_order() && va.is_c_order();
    let h_1d = h.as_height_1d();
    let h_g = h.as_grid_input();
    let u_g = ua.as_grid_input();
    let v_g = va.as_grid_input();

    // SAFETY: All three arrays are uniquely owned `(nlat, nlon)` buffers initialized below.
    let (pos_arr, neg_arr, tot_arr) = unsafe {
        (
            PyArray2::<f64>::new(py, [nlat, nlon], !c_order_out),
            PyArray2::<f64>::new(py, [nlat, nlon], !c_order_out),
            PyArray2::<f64>::new(py, [nlat, nlon], !c_order_out),
        )
    };

    // SAFETY: `pos_raw`, `neg_raw`, `tot_raw` are disjoint `ncols` buffers initialized by `rs_srh_grid_with_order`.
    unsafe {
        let pos_raw = ptr_uninit_mut(pos_arr.data(), ncols);
        let neg_raw = ptr_uninit_mut(neg_arr.data(), ncols);
        let tot_raw = ptr_uninit_mut(tot_arr.data(), ncols);
        maybe_detach(py, total, || {
            rs_srh_grid_with_order(
                nlev,
                nlat,
                nlon,
                h_1d,
                h_g,
                u_g,
                v_g,
                depth,
                bottom,
                storm_u,
                storm_v,
                c_order_out,
                pos_raw,
                neg_raw,
                tot_raw,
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
