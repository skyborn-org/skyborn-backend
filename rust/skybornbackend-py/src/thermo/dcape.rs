//! PyO3 bindings for `skyborn-thermo::dcape` (100% parity with `dcape_core_module.c`).

use std::mem::MaybeUninit;

use numpy::ndarray::Ix3;
use numpy::{PyArray2, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use skyborn_thermo::dcape::{
    dcape_grid_with_order as rs_dcape_grid_with_order, dcape_profile as rs_dcape_profile,
    GridInput3D,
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
    fn as_pressure_1d(&self) -> Option<&[f64]> {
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

/// Compute DCAPE for a single profile.
#[pyfunction]
#[pyo3(signature = (pressure, temperature, dewpoint))]
fn dcape_profile<'py>(
    py: Python<'py>,
    pressure: &Bound<'py, PyAny>,
    temperature: &Bound<'py, PyAny>,
    dewpoint: &Bound<'py, PyAny>,
) -> PyResult<f64> {
    const NDIM_ERR: &str = "pressure, temperature, and dewpoint must be 1D arrays";
    let p = extract_f64_1d(py, pressure, NDIM_ERR)?;
    let t = extract_f64_1d(py, temperature, NDIM_ERR)?;
    let td = extract_f64_1d(py, dewpoint, NDIM_ERR)?;

    let p_s = p.as_slice();
    let t_s = t.as_slice();
    let td_s = td.as_slice();
    let nlev = p_s.len();
    if t_s.len() != nlev || td_s.len() != nlev {
        return Err(PyValueError::new_err(
            "pressure, temperature, and dewpoint must share a length",
        ));
    }

    maybe_detach(py, nlev, || rs_dcape_profile(p_s, t_s, td_s)).map_err(PyValueError::new_err)
}

/// Compute DCAPE for a 3D grid of profiles.
#[pyfunction]
#[pyo3(signature = (pressure, temperature, dewpoint))]
fn dcape_grid<'py>(
    py: Python<'py>,
    pressure: &Bound<'py, PyAny>,
    temperature: &Bound<'py, PyAny>,
    dewpoint: &Bound<'py, PyAny>,
) -> PyResult<Py<PyArray2<f64>>> {
    const NDIM_ERR: &str = "pressure, temperature, and dewpoint must be 3D arrays";
    let p = extract_f64_3d(py, pressure, NDIM_ERR, true)?;
    let t = extract_f64_3d(py, temperature, NDIM_ERR, false)?;
    let td = extract_f64_3d(py, dewpoint, NDIM_ERR, false)?;

    let ps = p.shape();
    if t.shape() != ps || td.shape() != ps {
        return Err(PyValueError::new_err(
            "pressure, temperature, and dewpoint must share a shape",
        ));
    }
    let (nlev, nlat, nlon) = (ps[0], ps[1], ps[2]);
    let ncols = nlat
        .checked_mul(nlon)
        .ok_or_else(|| PyValueError::new_err("grid dimensions overflow"))?;
    let total = nlev
        .checked_mul(ncols)
        .ok_or_else(|| PyValueError::new_err("grid dimensions overflow"))?;

    let c_order_out = t.is_c_order() && td.is_c_order();
    let p_1d = p.as_pressure_1d();
    let p_g = p.as_grid_input();
    let t_g = t.as_grid_input();
    let td_g = td.as_grid_input();

    // SAFETY: `out_arr` is uniquely owned with `ncols` elements initialized by `rs_dcape_grid_with_order`.
    let out_arr = unsafe { PyArray2::<f64>::new(py, [nlat, nlon], !c_order_out) };
    // SAFETY: `out_raw` is a disjoint slice of `ncols` slots filled before returning.
    unsafe {
        let out_raw: &mut [MaybeUninit<f64>] = if ncols == 0 {
            &mut []
        } else {
            std::slice::from_raw_parts_mut(out_arr.data() as *mut MaybeUninit<f64>, ncols)
        };
        maybe_detach(py, total, || {
            rs_dcape_grid_with_order(nlev, nlat, nlon, p_1d, p_g, t_g, td_g, c_order_out, out_raw)
        })
        .map_err(PyValueError::new_err)?;
    }

    Ok(out_arr.unbind())
}

/// Register the `dcape` PyO3 submodule onto `_backend_rs`.
pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(parent.py(), "dcape")?;
    m.add_function(wrap_pyfunction!(dcape_profile, &m)?)?;
    m.add_function(wrap_pyfunction!(dcape_grid, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}
