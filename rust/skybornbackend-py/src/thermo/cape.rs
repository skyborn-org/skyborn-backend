//! PyO3 bindings for `skyborn-thermo::cape` (100% parity with `cape_core_module.c`).

use std::mem::MaybeUninit;

use numpy::ndarray::Ix3;
use numpy::{
    PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArray,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use skyborn_thermo::cape::{
    cape_grid_with_order as rs_cape_grid_with_order, cape_profile as rs_cape_profile,
    most_unstable_parcel as rs_most_unstable_parcel,
    most_unstable_parcel_grid_with_order as rs_most_unstable_parcel_grid_with_order,
    mucape_grid_with_order as rs_mucape_grid_with_order, mucape_profile as rs_mucape_profile,
    parcel_profile_grid_with_order as rs_parcel_profile_grid_with_order,
    parcel_profile_into_uninit as rs_parcel_profile_into_uninit, GridInput3D,
};

use crate::maybe_detach;

type CapeGridOut = (
    Py<PyArray2<f64>>,
    Py<PyArray2<f64>>,
    Py<PyArray2<f64>>,
    Py<PyArray2<f64>>,
);

type MupGridOut = (
    Py<PyArray3<f64>>,
    Py<PyArray3<f64>>,
    Py<PyArray3<f64>>,
    Py<PyArray3<i32>>,
);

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

fn validate_3d_shapes(
    p: &F64Grid3D<'_>,
    t: &F64Grid3D<'_>,
    td: &F64Grid3D<'_>,
) -> PyResult<(usize, usize, usize, usize, usize)> {
    let ps = p.shape();
    let ts = t.shape();
    let tds = td.shape();
    if ts != ps || tds != ps {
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
    Ok((nlev, nlat, nlon, ncols, total))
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

/// Compute CAPE, CIN, LFC pressure, and EL pressure for a single profile.
#[pyfunction]
#[pyo3(signature = (pressure, temperature, dewpoint))]
fn cape_profile<'py>(
    py: Python<'py>,
    pressure: &Bound<'py, PyAny>,
    temperature: &Bound<'py, PyAny>,
    dewpoint: &Bound<'py, PyAny>,
) -> PyResult<(f64, f64, f64, f64)> {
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

    let res = maybe_detach(py, nlev, || rs_cape_profile(p_s, t_s, td_s))
        .map_err(PyValueError::new_err)?;
    Ok((res.cape, res.cin, res.lfc_p, res.el_p))
}

/// Compute CAPE, CIN, LFC pressure, and EL pressure for a 3D grid of profiles.
#[pyfunction]
#[pyo3(signature = (pressure, temperature, dewpoint))]
fn cape_grid<'py>(
    py: Python<'py>,
    pressure: &Bound<'py, PyAny>,
    temperature: &Bound<'py, PyAny>,
    dewpoint: &Bound<'py, PyAny>,
) -> PyResult<CapeGridOut> {
    const NDIM_ERR: &str = "pressure, temperature, and dewpoint must be 3D arrays";
    let p = extract_f64_3d(py, pressure, NDIM_ERR, true)?;
    let t = extract_f64_3d(py, temperature, NDIM_ERR, false)?;
    let td = extract_f64_3d(py, dewpoint, NDIM_ERR, false)?;
    let (nlev, nlat, nlon, ncols, total) = validate_3d_shapes(&p, &t, &td)?;

    let c_order_out = t.is_c_order() && td.is_c_order();
    let p_1d = p.as_pressure_1d();
    let p_g = p.as_grid_input();
    let t_g = t.as_grid_input();
    let td_g = td.as_grid_input();

    // SAFETY: All four arrays are uniquely owned `(nlat, nlon)` buffers initialized below.
    let (cape_arr, cin_arr, lfc_arr, el_arr) = unsafe {
        (
            PyArray2::<f64>::new(py, [nlat, nlon], !c_order_out),
            PyArray2::<f64>::new(py, [nlat, nlon], !c_order_out),
            PyArray2::<f64>::new(py, [nlat, nlon], !c_order_out),
            PyArray2::<f64>::new(py, [nlat, nlon], !c_order_out),
        )
    };

    // SAFETY: Output slices are disjoint `ncols` buffers initialized by `rs_cape_grid_with_order`.
    unsafe {
        let cape_raw = ptr_uninit_mut(cape_arr.data(), ncols);
        let cin_raw = ptr_uninit_mut(cin_arr.data(), ncols);
        let lfc_raw = ptr_uninit_mut(lfc_arr.data(), ncols);
        let el_raw = ptr_uninit_mut(el_arr.data(), ncols);
        maybe_detach(py, total, || {
            rs_cape_grid_with_order(
                nlev,
                nlat,
                nlon,
                p_1d,
                p_g,
                t_g,
                td_g,
                c_order_out,
                cape_raw,
                cin_raw,
                lfc_raw,
                el_raw,
            )
        })
        .map_err(PyValueError::new_err)?;
    }

    Ok((
        cape_arr.unbind(),
        cin_arr.unbind(),
        lfc_arr.unbind(),
        el_arr.unbind(),
    ))
}

/// Compute the surface-based parcel temperature profile.
#[pyfunction]
#[pyo3(signature = (pressure, temperature, dewpoint))]
fn parcel_profile<'py>(
    py: Python<'py>,
    pressure: &Bound<'py, PyAny>,
    temperature: &Bound<'py, PyAny>,
    dewpoint: &Bound<'py, PyAny>,
) -> PyResult<Py<PyArray1<f64>>> {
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

    // SAFETY: `out_arr` is uniquely owned with `nlev` elements initialized by `rs_parcel_profile_into_uninit`.
    let out_arr = unsafe { PyArray1::<f64>::new(py, [nlev], false) };
    // SAFETY: `out_raw` is a disjoint slice of `nlev` slots filled before returning.
    unsafe {
        let out_raw = ptr_uninit_mut(out_arr.data(), nlev);
        maybe_detach(py, nlev, || {
            rs_parcel_profile_into_uninit(p_s, t_s, td_s, out_raw)
        })
        .map_err(PyValueError::new_err)?;
    }
    Ok(out_arr.unbind())
}

/// Compute parcel temperature profiles for a 3D grid.
#[pyfunction]
#[pyo3(signature = (pressure, temperature, dewpoint))]
fn parcel_profile_grid<'py>(
    py: Python<'py>,
    pressure: &Bound<'py, PyAny>,
    temperature: &Bound<'py, PyAny>,
    dewpoint: &Bound<'py, PyAny>,
) -> PyResult<Py<PyArray3<f64>>> {
    const NDIM_ERR: &str = "pressure, temperature, and dewpoint must be 3D arrays";
    let p = extract_f64_3d(py, pressure, NDIM_ERR, true)?;
    let t = extract_f64_3d(py, temperature, NDIM_ERR, false)?;
    let td = extract_f64_3d(py, dewpoint, NDIM_ERR, false)?;
    let (nlev, nlat, nlon, _, total) = validate_3d_shapes(&p, &t, &td)?;

    let c_order_out = t.is_c_order() && td.is_c_order();
    let p_1d = p.as_pressure_1d();
    let p_g = p.as_grid_input();
    let t_g = t.as_grid_input();
    let td_g = td.as_grid_input();

    // SAFETY: `out_arr` is uniquely owned with `total` elements initialized by `rs_parcel_profile_grid_with_order`.
    let out_arr = unsafe { PyArray3::<f64>::new(py, [nlev, nlat, nlon], !c_order_out) };
    // SAFETY: `out_raw` is a disjoint slice of `total` slots filled before returning.
    unsafe {
        let out_raw = ptr_uninit_mut(out_arr.data(), total);
        maybe_detach(py, total, || {
            rs_parcel_profile_grid_with_order(
                nlev,
                nlat,
                nlon,
                p_1d,
                p_g,
                t_g,
                td_g,
                c_order_out,
                out_raw,
            )
        })
        .map_err(PyValueError::new_err)?;
    }
    Ok(out_arr.unbind())
}

/// Find the most unstable parcel (max theta-e) within the bottom-depth layer.
#[pyfunction]
#[pyo3(signature = (pressure, temperature, dewpoint, depth=300.0))]
fn most_unstable_parcel<'py>(
    py: Python<'py>,
    pressure: &Bound<'py, PyAny>,
    temperature: &Bound<'py, PyAny>,
    dewpoint: &Bound<'py, PyAny>,
    depth: f64,
) -> PyResult<(f64, f64, f64, i32)> {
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

    let res = maybe_detach(py, nlev, || rs_most_unstable_parcel(p_s, t_s, td_s, depth))
        .map_err(PyValueError::new_err)?;
    Ok((res.pressure, res.temperature, res.dewpoint, res.index))
}

/// Find the most unstable parcel for every column of a 3D grid.
#[pyfunction]
#[pyo3(signature = (pressure, temperature, dewpoint, depth=300.0))]
fn most_unstable_parcel_grid<'py>(
    py: Python<'py>,
    pressure: &Bound<'py, PyAny>,
    temperature: &Bound<'py, PyAny>,
    dewpoint: &Bound<'py, PyAny>,
    depth: f64,
) -> PyResult<MupGridOut> {
    const NDIM_ERR: &str = "pressure, temperature, and dewpoint must be 3D arrays";
    let p = extract_f64_3d(py, pressure, NDIM_ERR, true)?;
    let t = extract_f64_3d(py, temperature, NDIM_ERR, false)?;
    let td = extract_f64_3d(py, dewpoint, NDIM_ERR, false)?;
    let (nlev, nlat, nlon, _, total) = validate_3d_shapes(&p, &t, &td)?;

    let c_order_out = t.is_c_order() && td.is_c_order();
    let p_1d = p.as_pressure_1d();
    let p_g = p.as_grid_input();
    let t_g = t.as_grid_input();
    let td_g = td.as_grid_input();

    // SAFETY: All four arrays are uniquely owned `(nlev, nlat, nlon)` buffers initialized below.
    let (p_arr, t_arr, td_arr, idx_arr) = unsafe {
        (
            PyArray3::<f64>::new(py, [nlev, nlat, nlon], !c_order_out),
            PyArray3::<f64>::new(py, [nlev, nlat, nlon], !c_order_out),
            PyArray3::<f64>::new(py, [nlev, nlat, nlon], !c_order_out),
            PyArray3::<i32>::new(py, [nlev, nlat, nlon], !c_order_out),
        )
    };

    // SAFETY: Output slices are disjoint `total`-element buffers filled by `rs_most_unstable_parcel_grid_with_order`.
    unsafe {
        let p_raw = ptr_uninit_mut(p_arr.data(), total);
        let t_raw = ptr_uninit_mut(t_arr.data(), total);
        let td_raw = ptr_uninit_mut(td_arr.data(), total);
        let idx_raw = ptr_uninit_mut(idx_arr.data(), total);
        maybe_detach(py, total, || {
            rs_most_unstable_parcel_grid_with_order(
                nlev,
                nlat,
                nlon,
                p_1d,
                p_g,
                t_g,
                td_g,
                depth,
                c_order_out,
                p_raw,
                t_raw,
                td_raw,
                idx_raw,
            )
        })
        .map_err(PyValueError::new_err)?;
    }

    Ok((
        p_arr.unbind(),
        t_arr.unbind(),
        td_arr.unbind(),
        idx_arr.unbind(),
    ))
}

/// Compute most unstable CAPE, CIN, LFC pressure, and EL pressure.
#[pyfunction]
#[pyo3(signature = (pressure, temperature, dewpoint, depth=300.0))]
fn mucape_profile<'py>(
    py: Python<'py>,
    pressure: &Bound<'py, PyAny>,
    temperature: &Bound<'py, PyAny>,
    dewpoint: &Bound<'py, PyAny>,
    depth: f64,
) -> PyResult<(f64, f64, f64, f64)> {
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

    let res = maybe_detach(py, nlev, || rs_mucape_profile(p_s, t_s, td_s, depth))
        .map_err(PyValueError::new_err)?;
    Ok((res.cape, res.cin, res.lfc_p, res.el_p))
}

/// Compute most unstable CAPE/CIN for a 3D grid of profiles.
#[pyfunction]
#[pyo3(signature = (pressure, temperature, dewpoint, depth=300.0))]
fn mucape_grid<'py>(
    py: Python<'py>,
    pressure: &Bound<'py, PyAny>,
    temperature: &Bound<'py, PyAny>,
    dewpoint: &Bound<'py, PyAny>,
    depth: f64,
) -> PyResult<CapeGridOut> {
    const NDIM_ERR: &str = "pressure, temperature, and dewpoint must be 3D arrays";
    let p = extract_f64_3d(py, pressure, NDIM_ERR, true)?;
    let t = extract_f64_3d(py, temperature, NDIM_ERR, false)?;
    let td = extract_f64_3d(py, dewpoint, NDIM_ERR, false)?;
    let (nlev, nlat, nlon, ncols, total) = validate_3d_shapes(&p, &t, &td)?;

    let c_order_out = t.is_c_order() && td.is_c_order();
    let p_1d = p.as_pressure_1d();
    let p_g = p.as_grid_input();
    let t_g = t.as_grid_input();
    let td_g = td.as_grid_input();

    // SAFETY: All four arrays are uniquely owned `(nlat, nlon)` buffers initialized below.
    let (cape_arr, cin_arr, lfc_arr, el_arr) = unsafe {
        (
            PyArray2::<f64>::new(py, [nlat, nlon], !c_order_out),
            PyArray2::<f64>::new(py, [nlat, nlon], !c_order_out),
            PyArray2::<f64>::new(py, [nlat, nlon], !c_order_out),
            PyArray2::<f64>::new(py, [nlat, nlon], !c_order_out),
        )
    };

    // SAFETY: Output slices are disjoint `ncols` buffers initialized by `rs_mucape_grid_with_order`.
    unsafe {
        let cape_raw = ptr_uninit_mut(cape_arr.data(), ncols);
        let cin_raw = ptr_uninit_mut(cin_arr.data(), ncols);
        let lfc_raw = ptr_uninit_mut(lfc_arr.data(), ncols);
        let el_raw = ptr_uninit_mut(el_arr.data(), ncols);
        maybe_detach(py, total, || {
            rs_mucape_grid_with_order(
                nlev,
                nlat,
                nlon,
                p_1d,
                p_g,
                t_g,
                td_g,
                depth,
                c_order_out,
                cape_raw,
                cin_raw,
                lfc_raw,
                el_raw,
            )
        })
        .map_err(PyValueError::new_err)?;
    }

    Ok((
        cape_arr.unbind(),
        cin_arr.unbind(),
        lfc_arr.unbind(),
        el_arr.unbind(),
    ))
}

/// Register the `cape` PyO3 submodule onto `_backend_rs`.
pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(parent.py(), "cape")?;
    m.add_function(wrap_pyfunction!(cape_profile, &m)?)?;
    m.add_function(wrap_pyfunction!(cape_grid, &m)?)?;
    m.add_function(wrap_pyfunction!(parcel_profile, &m)?)?;
    m.add_function(wrap_pyfunction!(parcel_profile_grid, &m)?)?;
    m.add_function(wrap_pyfunction!(most_unstable_parcel, &m)?)?;
    m.add_function(wrap_pyfunction!(most_unstable_parcel_grid, &m)?)?;
    m.add_function(wrap_pyfunction!(mucape_profile, &m)?)?;
    m.add_function(wrap_pyfunction!(mucape_grid, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}
