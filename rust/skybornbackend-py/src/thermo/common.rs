//! Shared 3D grid extraction helpers for `thermo` PyO3 bindings (`cape`, `dcape`, `srh`).

use numpy::ndarray::{ArrayViewD, Ix3};
use numpy::{PyReadonlyArrayDyn, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use skyborn_thermo::GridInput3D;

pub(super) enum F64Grid3D<'py> {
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
    pub(super) fn shape(&self) -> [usize; 3] {
        match self {
            Self::BorrowedFortran { shape, .. }
            | Self::BorrowedCOrder { shape, .. }
            | Self::Broadcast1D { shape, .. }
            | Self::OwnedFortran { shape, .. } => *shape,
        }
    }

    #[inline]
    pub(super) fn is_c_order(&self) -> bool {
        matches!(self, Self::BorrowedCOrder { .. })
    }

    #[inline]
    pub(super) fn as_broadcast_1d(&self) -> Option<&[f64]> {
        match self {
            Self::Broadcast1D { buf, .. } => Some(buf.as_slice()),
            _ => None,
        }
    }

    #[inline]
    pub(super) fn as_grid_input(&self) -> GridInput3D<'_> {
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

fn pack_3d_f_order<T: Copy + Into<f64>>(arr: &ArrayViewD<'_, T>) -> Vec<f64> {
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
    arr: &ArrayViewD<'_, T>,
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

pub(super) fn extract_f64_3d<'py>(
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
