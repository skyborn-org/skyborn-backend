//! PyO3 bindings for `skyborn-thermo::gpi` (100% parity with `tropical_cyclone_potential_intensity_module.c`).

use std::ffi::CString;
use std::mem::MaybeUninit;

use numpy::ndarray::{ArrayView2, ArrayView3, ArrayView4};
use numpy::{
    PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3,
    PyReadonlyArray4, PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyUserWarning, PyValueError};
use pyo3::prelude::*;
use skyborn_thermo::gpi::{
    calculate_pi_4d_data_c_uninit as rs_pi_4d_data_c_uninit,
    calculate_pi_4d_data_uninit as rs_pi_4d_data_uninit,
    calculate_pi_4d_diagnostics_c_uninit as rs_pi_4d_diag_c_uninit,
    calculate_pi_4d_diagnostics_uninit as rs_pi_4d_diag_uninit,
    calculate_pi_4d_diagnostics_with_missing_c_uninit as rs_pi_4d_diag_missing_c_uninit,
    calculate_pi_4d_diagnostics_with_missing_uninit as rs_pi_4d_diag_missing_uninit,
    calculate_pi_4d_with_missing_c_uninit as rs_pi_4d_missing_c_uninit,
    calculate_pi_4d_with_missing_uninit as rs_pi_4d_missing_uninit,
    calculate_pi_gridded_data_c_uninit as rs_pi_3d_data_c_uninit,
    calculate_pi_gridded_data_uninit as rs_pi_3d_data_uninit,
    calculate_pi_gridded_diagnostics_c_uninit as rs_pi_3d_diag_c_uninit,
    calculate_pi_gridded_diagnostics_uninit as rs_pi_3d_diag_uninit,
    calculate_pi_gridded_diagnostics_with_missing_c_uninit as rs_pi_3d_diag_missing_c_uninit,
    calculate_pi_gridded_diagnostics_with_missing_uninit as rs_pi_3d_diag_missing_uninit,
    calculate_pi_gridded_with_missing_c_uninit as rs_pi_3d_missing_c_uninit,
    calculate_pi_gridded_with_missing_uninit as rs_pi_3d_missing_uninit,
    calculate_pi_profile_diagnostics as rs_pi_profile_diag,
    calculate_pi_single_profile as rs_pi_single_profile, cape as rs_cape, GPI_WORK_FACTOR,
};

use crate::maybe_detach;

// ============================================================================
// Input Extraction Helpers (zero-copy on all-F or all-C f32; F-order packing fallback)
// ============================================================================

enum F32Seq<'py> {
    Borrowed(PyReadonlyArray1<'py, f32>),
    Owned(Vec<f32>),
}

impl<'py> F32Seq<'py> {
    fn as_slice(&self) -> &[f32] {
        match self {
            Self::Borrowed(a) => a.as_slice().unwrap_or(&[]),
            Self::Owned(v) => v.as_slice(),
        }
    }
}

fn check_wider_numeric_dtype(arr_obj: &Bound<'_, PyAny>) -> Option<String> {
    let dtype = arr_obj.getattr("dtype").ok()?;
    let kind: String = dtype.getattr("kind").ok()?.extract().ok()?;
    let itemsize: usize = dtype.getattr("itemsize").ok()?.extract().ok()?;
    if matches!(kind.as_str(), "f" | "i" | "u") && itemsize > 4 {
        let name = dtype
            .str()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|_| "float64".to_string());
        return Some(name);
    }
    None
}

fn coerce_to_f32_array<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
    expected_ndim: usize,
    downcast: &mut Vec<String>,
) -> PyResult<Bound<'py, PyAny>> {
    if let Ok(untyped) = obj.cast::<PyUntypedArray>() {
        if untyped.ndim() != expected_ndim {
            return Err(PyValueError::new_err(format!(
                "{name} must be a {expected_ndim}D array"
            )));
        }
    }
    let np = py.import("numpy")?;
    let raw_arr = np.call_method1("asarray", (obj,))?;
    if let Ok(untyped) = raw_arr.cast::<PyUntypedArray>() {
        if untyped.ndim() != expected_ndim {
            return Err(PyValueError::new_err(format!(
                "{name} must be a {expected_ndim}D array"
            )));
        }
    }
    if let Some(dtype_name) = check_wider_numeric_dtype(&raw_arr) {
        downcast.push(format!("{name} ({dtype_name})"));
    }
    np.call_method1("asarray", (&raw_arr, np.getattr("float32")?))
}

fn warn_f32_downcast(py: Python<'_>, downcast_inputs: &[String]) -> PyResult<()> {
    if downcast_inputs.is_empty() {
        return Ok(());
    }
    let joined = downcast_inputs.join(", ");
    let msg = format!(
        "GPI compiled solver operates in float32 precision; downcasting {joined} to float32. \
         Cast inputs explicitly with np.asarray(..., dtype=np.float32) to silence this warning."
    );
    let c_msg = CString::new(msg).map_err(|e| PyValueError::new_err(e.to_string()))?;
    PyErr::warn(py, &py.get_type::<PyUserWarning>(), &c_msg, 1)
}

fn extract_f32_1d<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
    downcast: &mut Vec<String>,
) -> PyResult<F32Seq<'py>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'py, f32>>() {
        if arr.as_slice().is_ok() {
            return Ok(F32Seq::Borrowed(arr));
        }
        return Ok(F32Seq::Owned(arr.as_array().iter().copied().collect()));
    }
    if let Ok(arr64) = obj.extract::<PyReadonlyArray1<'py, f64>>() {
        downcast.push(format!("{name} (float64)"));
        return Ok(F32Seq::Owned(
            arr64.as_array().iter().map(|&v| v as f32).collect(),
        ));
    }
    let arr_obj = coerce_to_f32_array(py, obj, name, 1, downcast)?;
    let arr = arr_obj
        .extract::<PyReadonlyArray1<'py, f32>>()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a 1D array")))?;
    Ok(F32Seq::Owned(arr.as_array().iter().copied().collect()))
}

enum F32Grid2d<'py> {
    BorrowedF {
        arr: PyReadonlyArray2<'py, f32>,
        shape: (usize, usize),
    },
    BorrowedC {
        arr: PyReadonlyArray2<'py, f32>,
        shape: (usize, usize),
    },
    Owned {
        buf: Vec<f32>,
        shape: (usize, usize),
    },
}

impl<'py> F32Grid2d<'py> {
    fn shape(&self) -> (usize, usize) {
        match self {
            Self::BorrowedF { shape, .. }
            | Self::BorrowedC { shape, .. }
            | Self::Owned { shape, .. } => *shape,
        }
    }

    fn as_slice(&self) -> &[f32] {
        match self {
            Self::BorrowedF { arr, .. } => arr.as_array().reversed_axes().to_slice().unwrap_or(&[]),
            Self::BorrowedC { arr, .. } => arr.as_slice().unwrap_or(&[]),
            Self::Owned { buf, .. } => buf.as_slice(),
        }
    }
}

fn pack_2d_f_order<T: Copy>(arr: &ArrayView2<'_, T>, cast: impl Fn(T) -> f32) -> Vec<f32> {
    let (r, c) = (arr.shape()[0], arr.shape()[1]);
    let mut out = Vec::with_capacity(r * c);
    for j in 0..c {
        for i in 0..r {
            out.push(cast(arr[[i, j]]));
        }
    }
    out
}

fn extract_f32_2d_f<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
    downcast: &mut Vec<String>,
) -> PyResult<F32Grid2d<'py>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'py, f32>>() {
        let shape = (arr.shape()[0], arr.shape()[1]);
        if arr.is_fortran_contiguous() && arr.as_array().reversed_axes().to_slice().is_some() {
            return Ok(F32Grid2d::BorrowedF { arr, shape });
        }
        let view = arr.as_array();
        return Ok(F32Grid2d::Owned {
            buf: pack_2d_f_order(&view, |v| v),
            shape,
        });
    }
    if let Ok(arr64) = obj.extract::<PyReadonlyArray2<'py, f64>>() {
        downcast.push(format!("{name} (float64)"));
        let view = arr64.as_array();
        let shape = (view.shape()[0], view.shape()[1]);
        return Ok(F32Grid2d::Owned {
            buf: pack_2d_f_order(&view, |v| v as f32),
            shape,
        });
    }
    let arr_obj = coerce_to_f32_array(py, obj, name, 2, downcast)?;
    let arr = arr_obj
        .extract::<PyReadonlyArray2<'py, f32>>()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a 2D array")))?;
    let view = arr.as_array();
    let shape = (view.shape()[0], view.shape()[1]);
    Ok(F32Grid2d::Owned {
        buf: pack_2d_f_order(&view, |v| v),
        shape,
    })
}

enum F32Grid3d<'py> {
    BorrowedF {
        arr: PyReadonlyArray3<'py, f32>,
        shape: (usize, usize, usize),
    },
    BorrowedC {
        arr: PyReadonlyArray3<'py, f32>,
        shape: (usize, usize, usize),
    },
    Owned {
        buf: Vec<f32>,
        shape: (usize, usize, usize),
    },
}

impl<'py> F32Grid3d<'py> {
    fn shape(&self) -> (usize, usize, usize) {
        match self {
            Self::BorrowedF { shape, .. }
            | Self::BorrowedC { shape, .. }
            | Self::Owned { shape, .. } => *shape,
        }
    }

    fn as_slice(&self) -> &[f32] {
        match self {
            Self::BorrowedF { arr, .. } => arr.as_array().reversed_axes().to_slice().unwrap_or(&[]),
            Self::BorrowedC { arr, .. } => arr.as_slice().unwrap_or(&[]),
            Self::Owned { buf, .. } => buf.as_slice(),
        }
    }
}

fn pack_3d_f_order<T: Copy>(arr: &ArrayView3<'_, T>, cast: impl Fn(T) -> f32) -> Vec<f32> {
    let (d0, d1, d2) = (arr.shape()[0], arr.shape()[1], arr.shape()[2]);
    let mut out = Vec::with_capacity(d0 * d1 * d2);
    for k2 in 0..d2 {
        for k1 in 0..d1 {
            for k0 in 0..d0 {
                out.push(cast(arr[[k0, k1, k2]]));
            }
        }
    }
    out
}

fn extract_f32_3d_f<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
    downcast: &mut Vec<String>,
) -> PyResult<F32Grid3d<'py>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray3<'py, f32>>() {
        let shape = (arr.shape()[0], arr.shape()[1], arr.shape()[2]);
        if arr.is_fortran_contiguous() && arr.as_array().reversed_axes().to_slice().is_some() {
            return Ok(F32Grid3d::BorrowedF { arr, shape });
        }
        let view = arr.as_array();
        return Ok(F32Grid3d::Owned {
            buf: pack_3d_f_order(&view, |v| v),
            shape,
        });
    }
    if let Ok(arr64) = obj.extract::<PyReadonlyArray3<'py, f64>>() {
        downcast.push(format!("{name} (float64)"));
        let view = arr64.as_array();
        let shape = (view.shape()[0], view.shape()[1], view.shape()[2]);
        return Ok(F32Grid3d::Owned {
            buf: pack_3d_f_order(&view, |v| v as f32),
            shape,
        });
    }
    let arr_obj = coerce_to_f32_array(py, obj, name, 3, downcast)?;
    let arr = arr_obj
        .extract::<PyReadonlyArray3<'py, f32>>()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a 3D array")))?;
    let view = arr.as_array();
    let shape = (view.shape()[0], view.shape()[1], view.shape()[2]);
    Ok(F32Grid3d::Owned {
        buf: pack_3d_f_order(&view, |v| v),
        shape,
    })
}

enum F32Grid4d<'py> {
    BorrowedF {
        arr: PyReadonlyArray4<'py, f32>,
        shape: (usize, usize, usize, usize),
    },
    BorrowedC {
        arr: PyReadonlyArray4<'py, f32>,
        shape: (usize, usize, usize, usize),
    },
    Owned {
        buf: Vec<f32>,
        shape: (usize, usize, usize, usize),
    },
}

impl<'py> F32Grid4d<'py> {
    fn shape(&self) -> (usize, usize, usize, usize) {
        match self {
            Self::BorrowedF { shape, .. }
            | Self::BorrowedC { shape, .. }
            | Self::Owned { shape, .. } => *shape,
        }
    }

    fn as_slice(&self) -> &[f32] {
        match self {
            Self::BorrowedF { arr, .. } => arr.as_array().reversed_axes().to_slice().unwrap_or(&[]),
            Self::BorrowedC { arr, .. } => arr.as_slice().unwrap_or(&[]),
            Self::Owned { buf, .. } => buf.as_slice(),
        }
    }
}

fn pack_4d_f_order<T: Copy>(arr: &ArrayView4<'_, T>, cast: impl Fn(T) -> f32) -> Vec<f32> {
    let (d0, d1, d2, d3) = (
        arr.shape()[0],
        arr.shape()[1],
        arr.shape()[2],
        arr.shape()[3],
    );
    let mut out = Vec::with_capacity(d0 * d1 * d2 * d3);
    for k3 in 0..d3 {
        for k2 in 0..d2 {
            for k1 in 0..d1 {
                for k0 in 0..d0 {
                    out.push(cast(arr[[k0, k1, k2, k3]]));
                }
            }
        }
    }
    out
}

fn extract_f32_4d_f<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
    downcast: &mut Vec<String>,
) -> PyResult<F32Grid4d<'py>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray4<'py, f32>>() {
        let shape = (
            arr.shape()[0],
            arr.shape()[1],
            arr.shape()[2],
            arr.shape()[3],
        );
        if arr.is_fortran_contiguous() && arr.as_array().reversed_axes().to_slice().is_some() {
            return Ok(F32Grid4d::BorrowedF { arr, shape });
        }
        let view = arr.as_array();
        return Ok(F32Grid4d::Owned {
            buf: pack_4d_f_order(&view, |v| v),
            shape,
        });
    }
    if let Ok(arr64) = obj.extract::<PyReadonlyArray4<'py, f64>>() {
        downcast.push(format!("{name} (float64)"));
        let view = arr64.as_array();
        let shape = (
            view.shape()[0],
            view.shape()[1],
            view.shape()[2],
            view.shape()[3],
        );
        return Ok(F32Grid4d::Owned {
            buf: pack_4d_f_order(&view, |v| v as f32),
            shape,
        });
    }
    let arr_obj = coerce_to_f32_array(py, obj, name, 4, downcast)?;
    let arr = arr_obj
        .extract::<PyReadonlyArray4<'py, f32>>()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a 4D array")))?;
    let view = arr.as_array();
    let shape = (
        view.shape()[0],
        view.shape()[1],
        view.shape()[2],
        view.shape()[3],
    );
    Ok(F32Grid4d::Owned {
        buf: pack_4d_f_order(&view, |v| v),
        shape,
    })
}

// ============================================================================
// Direct Pre-allocated PyArray Output Allocation Helpers (Zero Double-Alloc)
// ============================================================================

type PyGrid2Pair = (Py<PyArray2<f32>>, Py<PyArray2<f32>>, i32);
type PyGrid2Diag = (
    Py<PyArray2<f32>>,
    Py<PyArray2<f32>>,
    i32,
    Py<PyArray2<f32>>,
    Py<PyArray2<f32>>,
    Py<PyArray2<f32>>,
    Py<PyArray2<f32>>,
    Py<PyArray2<f32>>,
    f32,
);

type PyGrid3Pair = (Py<PyArray3<f32>>, Py<PyArray3<f32>>, i32);
type PyGrid3Diag = (
    Py<PyArray3<f32>>,
    Py<PyArray3<f32>>,
    i32,
    Py<PyArray3<f32>>,
    Py<PyArray3<f32>>,
    Py<PyArray3<f32>>,
    Py<PyArray3<f32>>,
    Py<PyArray3<f32>>,
    f32,
);

macro_rules! raw_uninit {
    ($arr:expr, $len:expr) => {
        std::slice::from_raw_parts_mut($arr.data() as *mut MaybeUninit<f32>, $len)
    };
}

fn alloc_f32_pair_2d<'py, F>(
    py: Python<'py>,
    nlat: usize,
    nlon: usize,
    is_fortran: bool,
    f: F,
) -> PyResult<PyGrid2Pair>
where
    F: FnOnce(&mut [MaybeUninit<f32>], &mut [MaybeUninit<f32>]) -> Result<i32, String>,
{
    let len = nlat
        .checked_mul(nlon)
        .ok_or_else(|| PyValueError::new_err("output array size overflow"))?;
    // SAFETY: `f` initializes every element of both arrays before returning `Ok`.
    unsafe {
        let p_arr = PyArray2::<f32>::new(py, [nlat, nlon], is_fortran);
        let w_arr = PyArray2::<f32>::new(py, [nlat, nlon], is_fortran);
        let err = if len > 0 {
            f(raw_uninit!(p_arr, len), raw_uninit!(w_arr, len))
        } else {
            f(&mut [], &mut [])
        }
        .map_err(PyValueError::new_err)?;
        Ok((p_arr.unbind(), w_arr.unbind(), err))
    }
}

fn alloc_f32_diag_2d<'py, F>(
    py: Python<'py>,
    nlat: usize,
    nlon: usize,
    is_fortran: bool,
    f: F,
) -> PyResult<PyGrid2Diag>
where
    F: FnOnce(
        &mut [MaybeUninit<f32>],
        &mut [MaybeUninit<f32>],
        &mut [MaybeUninit<f32>],
        &mut [MaybeUninit<f32>],
        &mut [MaybeUninit<f32>],
        &mut [MaybeUninit<f32>],
        &mut [MaybeUninit<f32>],
    ) -> Result<(i32, f32), String>,
{
    let len = nlat
        .checked_mul(nlon)
        .ok_or_else(|| PyValueError::new_err("output array size overflow"))?;
    // SAFETY: `f` initializes every element of all seven arrays before returning `Ok`.
    unsafe {
        let p_arr = PyArray2::<f32>::new(py, [nlat, nlon], is_fortran);
        let w_arr = PyArray2::<f32>::new(py, [nlat, nlon], is_fortran);
        let t0_arr = PyArray2::<f32>::new(py, [nlat, nlon], is_fortran);
        let otl_arr = PyArray2::<f32>::new(py, [nlat, nlon], is_fortran);
        let lnpi_arr = PyArray2::<f32>::new(py, [nlat, nlon], is_fortran);
        let lneff_arr = PyArray2::<f32>::new(py, [nlat, nlon], is_fortran);
        let lndiseq_arr = PyArray2::<f32>::new(py, [nlat, nlon], is_fortran);
        let (err, lnckcd) = if len > 0 {
            f(
                raw_uninit!(p_arr, len),
                raw_uninit!(w_arr, len),
                raw_uninit!(t0_arr, len),
                raw_uninit!(otl_arr, len),
                raw_uninit!(lnpi_arr, len),
                raw_uninit!(lneff_arr, len),
                raw_uninit!(lndiseq_arr, len),
            )
        } else {
            f(
                &mut [],
                &mut [],
                &mut [],
                &mut [],
                &mut [],
                &mut [],
                &mut [],
            )
        }
        .map_err(PyValueError::new_err)?;
        Ok((
            p_arr.unbind(),
            w_arr.unbind(),
            err,
            t0_arr.unbind(),
            otl_arr.unbind(),
            lnpi_arr.unbind(),
            lneff_arr.unbind(),
            lndiseq_arr.unbind(),
            lnckcd,
        ))
    }
}

fn alloc_f32_pair_3d<'py, F>(
    py: Python<'py>,
    num_times: usize,
    nlat: usize,
    nlon: usize,
    is_fortran: bool,
    f: F,
) -> PyResult<PyGrid3Pair>
where
    F: FnOnce(&mut [MaybeUninit<f32>], &mut [MaybeUninit<f32>]) -> Result<i32, String>,
{
    let len = num_times
        .checked_mul(nlat)
        .and_then(|v| v.checked_mul(nlon))
        .ok_or_else(|| PyValueError::new_err("output array size overflow"))?;
    // SAFETY: `f` initializes every element of both arrays before returning `Ok`.
    unsafe {
        let p_arr = PyArray3::<f32>::new(py, [num_times, nlat, nlon], is_fortran);
        let w_arr = PyArray3::<f32>::new(py, [num_times, nlat, nlon], is_fortran);
        let err = if len > 0 {
            f(raw_uninit!(p_arr, len), raw_uninit!(w_arr, len))
        } else {
            f(&mut [], &mut [])
        }
        .map_err(PyValueError::new_err)?;
        Ok((p_arr.unbind(), w_arr.unbind(), err))
    }
}

fn alloc_f32_diag_3d<'py, F>(
    py: Python<'py>,
    num_times: usize,
    nlat: usize,
    nlon: usize,
    is_fortran: bool,
    f: F,
) -> PyResult<PyGrid3Diag>
where
    F: FnOnce(
        &mut [MaybeUninit<f32>],
        &mut [MaybeUninit<f32>],
        &mut [MaybeUninit<f32>],
        &mut [MaybeUninit<f32>],
        &mut [MaybeUninit<f32>],
        &mut [MaybeUninit<f32>],
        &mut [MaybeUninit<f32>],
    ) -> Result<(i32, f32), String>,
{
    let len = num_times
        .checked_mul(nlat)
        .and_then(|v| v.checked_mul(nlon))
        .ok_or_else(|| PyValueError::new_err("output array size overflow"))?;
    // SAFETY: `f` initializes every element of all seven arrays before returning `Ok`.
    unsafe {
        let p_arr = PyArray3::<f32>::new(py, [num_times, nlat, nlon], is_fortran);
        let w_arr = PyArray3::<f32>::new(py, [num_times, nlat, nlon], is_fortran);
        let t0_arr = PyArray3::<f32>::new(py, [num_times, nlat, nlon], is_fortran);
        let otl_arr = PyArray3::<f32>::new(py, [num_times, nlat, nlon], is_fortran);
        let lnpi_arr = PyArray3::<f32>::new(py, [num_times, nlat, nlon], is_fortran);
        let lneff_arr = PyArray3::<f32>::new(py, [num_times, nlat, nlon], is_fortran);
        let lndiseq_arr = PyArray3::<f32>::new(py, [num_times, nlat, nlon], is_fortran);
        let (err, lnckcd) = if len > 0 {
            f(
                raw_uninit!(p_arr, len),
                raw_uninit!(w_arr, len),
                raw_uninit!(t0_arr, len),
                raw_uninit!(otl_arr, len),
                raw_uninit!(lnpi_arr, len),
                raw_uninit!(lneff_arr, len),
                raw_uninit!(lndiseq_arr, len),
            )
        } else {
            f(
                &mut [],
                &mut [],
                &mut [],
                &mut [],
                &mut [],
                &mut [],
                &mut [],
            )
        }
        .map_err(PyValueError::new_err)?;
        Ok((
            p_arr.unbind(),
            w_arr.unbind(),
            err,
            t0_arr.unbind(),
            otl_arr.unbind(),
            lnpi_arr.unbind(),
            lneff_arr.unbind(),
            lndiseq_arr.unbind(),
            lnckcd,
        ))
    }
}

// ============================================================================
// Shape Validation & Layout Dispatch Helpers
// ============================================================================

struct Prepared3D<'py> {
    sst: F32Grid2d<'py>,
    psl: F32Grid2d<'py>,
    pressure: F32Seq<'py>,
    temp: F32Grid3d<'py>,
    mixing: F32Grid3d<'py>,
    nlat: usize,
    nlon: usize,
    num_levels: usize,
    is_c_order: bool,
}

fn try_borrow_3d_same_order<'py>(
    sst_obj: &Bound<'py, PyAny>,
    psl_obj: &Bound<'py, PyAny>,
    temp_obj: &Bound<'py, PyAny>,
    mixing_obj: &Bound<'py, PyAny>,
) -> Option<(
    F32Grid2d<'py>,
    F32Grid2d<'py>,
    F32Grid3d<'py>,
    F32Grid3d<'py>,
    bool,
)> {
    let sst = sst_obj.extract::<PyReadonlyArray2<'py, f32>>().ok()?;
    let psl = psl_obj.extract::<PyReadonlyArray2<'py, f32>>().ok()?;
    let temp = temp_obj.extract::<PyReadonlyArray3<'py, f32>>().ok()?;
    let mixing = mixing_obj.extract::<PyReadonlyArray3<'py, f32>>().ok()?;

    let s2 = (sst.shape()[0], sst.shape()[1]);
    let p2 = (psl.shape()[0], psl.shape()[1]);
    let t3 = (temp.shape()[0], temp.shape()[1], temp.shape()[2]);
    let q3 = (mixing.shape()[0], mixing.shape()[1], mixing.shape()[2]);

    let all_f = sst.is_fortran_contiguous()
        && psl.is_fortran_contiguous()
        && temp.is_fortran_contiguous()
        && mixing.is_fortran_contiguous()
        && sst.as_array().reversed_axes().to_slice().is_some()
        && psl.as_array().reversed_axes().to_slice().is_some()
        && temp.as_array().reversed_axes().to_slice().is_some()
        && mixing.as_array().reversed_axes().to_slice().is_some();

    if all_f {
        return Some((
            F32Grid2d::BorrowedF {
                arr: sst,
                shape: s2,
            },
            F32Grid2d::BorrowedF {
                arr: psl,
                shape: p2,
            },
            F32Grid3d::BorrowedF {
                arr: temp,
                shape: t3,
            },
            F32Grid3d::BorrowedF {
                arr: mixing,
                shape: q3,
            },
            false,
        ));
    }

    let all_c = sst.is_c_contiguous()
        && psl.is_c_contiguous()
        && temp.is_c_contiguous()
        && mixing.is_c_contiguous()
        && sst.as_slice().is_ok()
        && psl.as_slice().is_ok()
        && temp.as_slice().is_ok()
        && mixing.as_slice().is_ok();

    if all_c {
        return Some((
            F32Grid2d::BorrowedC {
                arr: sst,
                shape: s2,
            },
            F32Grid2d::BorrowedC {
                arr: psl,
                shape: p2,
            },
            F32Grid3d::BorrowedC {
                arr: temp,
                shape: t3,
            },
            F32Grid3d::BorrowedC {
                arr: mixing,
                shape: q3,
            },
            true,
        ));
    }

    None
}

fn prepare_3d<'py>(
    py: Python<'py>,
    sst_obj: &Bound<'py, PyAny>,
    psl_obj: &Bound<'py, PyAny>,
    pressure_obj: &Bound<'py, PyAny>,
    temp_obj: &Bound<'py, PyAny>,
    mixing_obj: &Bound<'py, PyAny>,
) -> PyResult<Prepared3D<'py>> {
    let mut downcast = Vec::new();
    let pressure = extract_f32_1d(py, pressure_obj, "pressure_levels", &mut downcast)?;
    let (sst, psl, temp, mixing, is_c_order) =
        if let Some(borrowed) = try_borrow_3d_same_order(sst_obj, psl_obj, temp_obj, mixing_obj) {
            borrowed
        } else {
            (
                extract_f32_2d_f(py, sst_obj, "sst_in", &mut downcast)?,
                extract_f32_2d_f(py, psl_obj, "psl_in", &mut downcast)?,
                extract_f32_3d_f(py, temp_obj, "temp_in", &mut downcast)?,
                extract_f32_3d_f(py, mixing_obj, "mixing_ratio_in", &mut downcast)?,
                false,
            )
        };
    warn_f32_downcast(py, &downcast)?;

    let (nlat, nlon) = sst.shape();
    let num_levels = pressure.as_slice().len();
    if num_levels == 0 {
        return Err(PyValueError::new_err("pressure_levels must not be empty"));
    }
    if psl.shape() != (nlat, nlon) {
        return Err(PyValueError::new_err("psl_in must match sst_in shape"));
    }
    if temp.shape() != (num_levels, nlat, nlon) {
        return Err(PyValueError::new_err(
            "temp_in must have shape (num_levels, nlat, nlon)",
        ));
    }
    if mixing.shape() != (num_levels, nlat, nlon) {
        return Err(PyValueError::new_err(
            "mixing_ratio_in must have shape (num_levels, nlat, nlon)",
        ));
    }

    Ok(Prepared3D {
        sst,
        psl,
        pressure,
        temp,
        mixing,
        nlat,
        nlon,
        num_levels,
        is_c_order,
    })
}

struct Prepared4D<'py> {
    sst: F32Grid3d<'py>,
    psl: F32Grid3d<'py>,
    pressure: F32Seq<'py>,
    temp: F32Grid4d<'py>,
    mixing: F32Grid4d<'py>,
    num_times: usize,
    nlat: usize,
    nlon: usize,
    num_levels: usize,
    is_c_order: bool,
}

fn try_borrow_4d_same_order<'py>(
    sst_obj: &Bound<'py, PyAny>,
    psl_obj: &Bound<'py, PyAny>,
    temp_obj: &Bound<'py, PyAny>,
    mixing_obj: &Bound<'py, PyAny>,
) -> Option<(
    F32Grid3d<'py>,
    F32Grid3d<'py>,
    F32Grid4d<'py>,
    F32Grid4d<'py>,
    bool,
)> {
    let sst = sst_obj.extract::<PyReadonlyArray3<'py, f32>>().ok()?;
    let psl = psl_obj.extract::<PyReadonlyArray3<'py, f32>>().ok()?;
    let temp = temp_obj.extract::<PyReadonlyArray4<'py, f32>>().ok()?;
    let mixing = mixing_obj.extract::<PyReadonlyArray4<'py, f32>>().ok()?;

    let s3 = (sst.shape()[0], sst.shape()[1], sst.shape()[2]);
    let p3 = (psl.shape()[0], psl.shape()[1], psl.shape()[2]);
    let t4 = (
        temp.shape()[0],
        temp.shape()[1],
        temp.shape()[2],
        temp.shape()[3],
    );
    let q4 = (
        mixing.shape()[0],
        mixing.shape()[1],
        mixing.shape()[2],
        mixing.shape()[3],
    );

    let all_f = sst.is_fortran_contiguous()
        && psl.is_fortran_contiguous()
        && temp.is_fortran_contiguous()
        && mixing.is_fortran_contiguous()
        && sst.as_array().reversed_axes().to_slice().is_some()
        && psl.as_array().reversed_axes().to_slice().is_some()
        && temp.as_array().reversed_axes().to_slice().is_some()
        && mixing.as_array().reversed_axes().to_slice().is_some();

    if all_f {
        return Some((
            F32Grid3d::BorrowedF {
                arr: sst,
                shape: s3,
            },
            F32Grid3d::BorrowedF {
                arr: psl,
                shape: p3,
            },
            F32Grid4d::BorrowedF {
                arr: temp,
                shape: t4,
            },
            F32Grid4d::BorrowedF {
                arr: mixing,
                shape: q4,
            },
            false,
        ));
    }

    let all_c = sst.is_c_contiguous()
        && psl.is_c_contiguous()
        && temp.is_c_contiguous()
        && mixing.is_c_contiguous()
        && sst.as_slice().is_ok()
        && psl.as_slice().is_ok()
        && temp.as_slice().is_ok()
        && mixing.as_slice().is_ok();

    if all_c {
        return Some((
            F32Grid3d::BorrowedC {
                arr: sst,
                shape: s3,
            },
            F32Grid3d::BorrowedC {
                arr: psl,
                shape: p3,
            },
            F32Grid4d::BorrowedC {
                arr: temp,
                shape: t4,
            },
            F32Grid4d::BorrowedC {
                arr: mixing,
                shape: q4,
            },
            true,
        ));
    }

    None
}

fn prepare_4d<'py>(
    py: Python<'py>,
    sst_obj: &Bound<'py, PyAny>,
    psl_obj: &Bound<'py, PyAny>,
    pressure_obj: &Bound<'py, PyAny>,
    temp_obj: &Bound<'py, PyAny>,
    mixing_obj: &Bound<'py, PyAny>,
) -> PyResult<Prepared4D<'py>> {
    let mut downcast = Vec::new();
    let pressure = extract_f32_1d(py, pressure_obj, "pressure_levels", &mut downcast)?;
    let (sst, psl, temp, mixing, is_c_order) =
        if let Some(borrowed) = try_borrow_4d_same_order(sst_obj, psl_obj, temp_obj, mixing_obj) {
            borrowed
        } else {
            (
                extract_f32_3d_f(py, sst_obj, "sst_in", &mut downcast)?,
                extract_f32_3d_f(py, psl_obj, "psl_in", &mut downcast)?,
                extract_f32_4d_f(py, temp_obj, "temp_in", &mut downcast)?,
                extract_f32_4d_f(py, mixing_obj, "mixing_ratio_in", &mut downcast)?,
                false,
            )
        };
    warn_f32_downcast(py, &downcast)?;

    let (num_times, nlat, nlon) = sst.shape();
    let num_levels = pressure.as_slice().len();
    if num_levels == 0 {
        return Err(PyValueError::new_err("pressure_levels must not be empty"));
    }
    if psl.shape() != (num_times, nlat, nlon) {
        return Err(PyValueError::new_err("psl_in must match sst_in shape"));
    }
    if temp.shape() != (num_times, num_levels, nlat, nlon) {
        return Err(PyValueError::new_err(
            "temp_in must have shape (num_times, num_levels, nlat, nlon)",
        ));
    }
    if mixing.shape() != (num_times, num_levels, nlat, nlon) {
        return Err(PyValueError::new_err(
            "mixing_ratio_in must have shape (num_times, num_levels, nlat, nlon)",
        ));
    }

    Ok(Prepared4D {
        sst,
        psl,
        pressure,
        temp,
        mixing,
        num_times,
        nlat,
        nlon,
        num_levels,
        is_c_order,
    })
}

// ============================================================================
// 11 Python Entry Points
// ============================================================================

/// Compute potential intensity on a 3D gridded field.
#[pyfunction]
#[pyo3(signature = (sst_in, psl_in, pressure_levels, temp_in, mixing_ratio_in))]
fn calculate_pi_gridded_data<'py>(
    py: Python<'py>,
    sst_in: &Bound<'py, PyAny>,
    psl_in: &Bound<'py, PyAny>,
    pressure_levels: &Bound<'py, PyAny>,
    temp_in: &Bound<'py, PyAny>,
    mixing_ratio_in: &Bound<'py, PyAny>,
) -> PyResult<PyGrid2Pair> {
    let inp = prepare_3d(
        py,
        sst_in,
        psl_in,
        pressure_levels,
        temp_in,
        mixing_ratio_in,
    )?;
    let (sst_s, psl_s, p_s, t_s, q_s) = (
        inp.sst.as_slice(),
        inp.psl.as_slice(),
        inp.pressure.as_slice(),
        inp.temp.as_slice(),
        inp.mixing.as_slice(),
    );
    let work = inp
        .nlat
        .saturating_mul(inp.nlon)
        .saturating_mul(inp.num_levels)
        .saturating_mul(GPI_WORK_FACTOR);
    alloc_f32_pair_2d(py, inp.nlat, inp.nlon, !inp.is_c_order, |p_out, w_out| {
        maybe_detach(py, work, || {
            if inp.is_c_order {
                rs_pi_3d_data_c_uninit(
                    sst_s,
                    psl_s,
                    p_s,
                    t_s,
                    q_s,
                    inp.nlat,
                    inp.nlon,
                    inp.num_levels,
                    p_out,
                    w_out,
                )
            } else {
                rs_pi_3d_data_uninit(
                    sst_s,
                    psl_s,
                    p_s,
                    t_s,
                    q_s,
                    inp.nlat,
                    inp.nlon,
                    inp.num_levels,
                    p_out,
                    w_out,
                )
            }
        })
    })
}

/// Compute potential intensity on a 3D gridded field with missing values.
#[pyfunction]
#[pyo3(signature = (sst_in, psl_in, pressure_levels, temp_in, mixing_ratio_in))]
fn calculate_pi_gridded_with_missing<'py>(
    py: Python<'py>,
    sst_in: &Bound<'py, PyAny>,
    psl_in: &Bound<'py, PyAny>,
    pressure_levels: &Bound<'py, PyAny>,
    temp_in: &Bound<'py, PyAny>,
    mixing_ratio_in: &Bound<'py, PyAny>,
) -> PyResult<PyGrid2Pair> {
    let inp = prepare_3d(
        py,
        sst_in,
        psl_in,
        pressure_levels,
        temp_in,
        mixing_ratio_in,
    )?;
    let (sst_s, psl_s, p_s, t_s, q_s) = (
        inp.sst.as_slice(),
        inp.psl.as_slice(),
        inp.pressure.as_slice(),
        inp.temp.as_slice(),
        inp.mixing.as_slice(),
    );
    let work = inp
        .nlat
        .saturating_mul(inp.nlon)
        .saturating_mul(inp.num_levels)
        .saturating_mul(GPI_WORK_FACTOR);
    alloc_f32_pair_2d(py, inp.nlat, inp.nlon, !inp.is_c_order, |p_out, w_out| {
        maybe_detach(py, work, || {
            if inp.is_c_order {
                rs_pi_3d_missing_c_uninit(
                    sst_s,
                    psl_s,
                    p_s,
                    t_s,
                    q_s,
                    inp.nlat,
                    inp.nlon,
                    inp.num_levels,
                    p_out,
                    w_out,
                )
            } else {
                rs_pi_3d_missing_uninit(
                    sst_s,
                    psl_s,
                    p_s,
                    t_s,
                    q_s,
                    inp.nlat,
                    inp.nlon,
                    inp.num_levels,
                    p_out,
                    w_out,
                )
            }
        })
    })
}

/// Compute potential intensity and diagnostics on a 3D gridded field.
#[pyfunction]
#[pyo3(signature = (sst_in, psl_in, pressure_levels, temp_in, mixing_ratio_in, outflow_source_flag=0, ckcd_in=0.9))]
#[allow(clippy::too_many_arguments)]
fn calculate_pi_gridded_diagnostics<'py>(
    py: Python<'py>,
    sst_in: &Bound<'py, PyAny>,
    psl_in: &Bound<'py, PyAny>,
    pressure_levels: &Bound<'py, PyAny>,
    temp_in: &Bound<'py, PyAny>,
    mixing_ratio_in: &Bound<'py, PyAny>,
    outflow_source_flag: i32,
    ckcd_in: f32,
) -> PyResult<PyGrid2Diag> {
    let inp = prepare_3d(
        py,
        sst_in,
        psl_in,
        pressure_levels,
        temp_in,
        mixing_ratio_in,
    )?;
    let (sst_s, psl_s, p_s, t_s, q_s) = (
        inp.sst.as_slice(),
        inp.psl.as_slice(),
        inp.pressure.as_slice(),
        inp.temp.as_slice(),
        inp.mixing.as_slice(),
    );
    let work = inp
        .nlat
        .saturating_mul(inp.nlon)
        .saturating_mul(inp.num_levels)
        .saturating_mul(GPI_WORK_FACTOR);
    alloc_f32_diag_2d(
        py,
        inp.nlat,
        inp.nlon,
        !inp.is_c_order,
        |p_out, w_out, t0_out, otl_out, lnpi_out, lneff_out, lndiseq_out| {
            maybe_detach(py, work, || {
                if inp.is_c_order {
                    rs_pi_3d_diag_c_uninit(
                        sst_s,
                        psl_s,
                        p_s,
                        t_s,
                        q_s,
                        inp.nlat,
                        inp.nlon,
                        inp.num_levels,
                        outflow_source_flag,
                        ckcd_in,
                        p_out,
                        w_out,
                        t0_out,
                        otl_out,
                        lnpi_out,
                        lneff_out,
                        lndiseq_out,
                    )
                } else {
                    rs_pi_3d_diag_uninit(
                        sst_s,
                        psl_s,
                        p_s,
                        t_s,
                        q_s,
                        inp.nlat,
                        inp.nlon,
                        inp.num_levels,
                        outflow_source_flag,
                        ckcd_in,
                        p_out,
                        w_out,
                        t0_out,
                        otl_out,
                        lnpi_out,
                        lneff_out,
                        lndiseq_out,
                    )
                }
            })
        },
    )
}

/// Compute potential intensity and diagnostics on a 3D gridded field with missing values.
#[pyfunction]
#[pyo3(signature = (sst_in, psl_in, pressure_levels, temp_in, mixing_ratio_in, outflow_source_flag=0, ckcd_in=0.9))]
#[allow(clippy::too_many_arguments)]
fn calculate_pi_gridded_diagnostics_with_missing<'py>(
    py: Python<'py>,
    sst_in: &Bound<'py, PyAny>,
    psl_in: &Bound<'py, PyAny>,
    pressure_levels: &Bound<'py, PyAny>,
    temp_in: &Bound<'py, PyAny>,
    mixing_ratio_in: &Bound<'py, PyAny>,
    outflow_source_flag: i32,
    ckcd_in: f32,
) -> PyResult<PyGrid2Diag> {
    let inp = prepare_3d(
        py,
        sst_in,
        psl_in,
        pressure_levels,
        temp_in,
        mixing_ratio_in,
    )?;
    let (sst_s, psl_s, p_s, t_s, q_s) = (
        inp.sst.as_slice(),
        inp.psl.as_slice(),
        inp.pressure.as_slice(),
        inp.temp.as_slice(),
        inp.mixing.as_slice(),
    );
    let work = inp
        .nlat
        .saturating_mul(inp.nlon)
        .saturating_mul(inp.num_levels)
        .saturating_mul(GPI_WORK_FACTOR);
    alloc_f32_diag_2d(
        py,
        inp.nlat,
        inp.nlon,
        !inp.is_c_order,
        |p_out, w_out, t0_out, otl_out, lnpi_out, lneff_out, lndiseq_out| {
            maybe_detach(py, work, || {
                if inp.is_c_order {
                    rs_pi_3d_diag_missing_c_uninit(
                        sst_s,
                        psl_s,
                        p_s,
                        t_s,
                        q_s,
                        inp.nlat,
                        inp.nlon,
                        inp.num_levels,
                        outflow_source_flag,
                        ckcd_in,
                        p_out,
                        w_out,
                        t0_out,
                        otl_out,
                        lnpi_out,
                        lneff_out,
                        lndiseq_out,
                    )
                } else {
                    rs_pi_3d_diag_missing_uninit(
                        sst_s,
                        psl_s,
                        p_s,
                        t_s,
                        q_s,
                        inp.nlat,
                        inp.nlon,
                        inp.num_levels,
                        outflow_source_flag,
                        ckcd_in,
                        p_out,
                        w_out,
                        t0_out,
                        otl_out,
                        lnpi_out,
                        lneff_out,
                        lndiseq_out,
                    )
                }
            })
        },
    )
}

/// Compute potential intensity for one vertical profile.
#[pyfunction]
#[pyo3(signature = (sst_in, psl_in, pressure_levels, temp_in, mixing_ratio_in, actual_levels))]
fn calculate_pi_single_profile<'py>(
    py: Python<'py>,
    sst_in: f32,
    psl_in: f32,
    pressure_levels: &Bound<'py, PyAny>,
    temp_in: &Bound<'py, PyAny>,
    mixing_ratio_in: &Bound<'py, PyAny>,
    actual_levels: isize,
) -> PyResult<(f32, f32, i32)> {
    let mut downcast = Vec::new();
    let pressure = extract_f32_1d(py, pressure_levels, "pressure_levels", &mut downcast)?;
    let temp = extract_f32_1d(py, temp_in, "temp_in", &mut downcast)?;
    let mixing = extract_f32_1d(py, mixing_ratio_in, "mixing_ratio_in", &mut downcast)?;
    warn_f32_downcast(py, &downcast)?;

    let p_s = pressure.as_slice();
    let t_s = temp.as_slice();
    let q_s = mixing.as_slice();
    let num_levels = p_s.len();
    if t_s.len() != num_levels || q_s.len() != num_levels {
        return Err(PyValueError::new_err(
            "profile inputs must share the same length",
        ));
    }
    if actual_levels < 1 || (actual_levels as usize) > num_levels {
        return Err(PyValueError::new_err(
            "actual_levels must be between 1 and the profile length",
        ));
    }
    let actual_u = actual_levels as usize;
    let res = maybe_detach(py, actual_u.saturating_mul(GPI_WORK_FACTOR), || {
        rs_pi_single_profile(sst_in, psl_in, p_s, t_s, q_s, actual_u)
    })
    .map_err(PyValueError::new_err)?;
    Ok((res.min_pressure, res.max_wind, res.error_flag))
}

type PiProfileDiagnostics = (f32, f32, i32, f32, f32, f32, f32, f32, f32);

/// Compute potential intensity and diagnostics for one vertical profile.
#[pyfunction]
#[pyo3(signature = (sst_in, psl_in, pressure_levels, temp_in, mixing_ratio_in, actual_levels, outflow_source_flag=0, ckcd_in=0.9))]
#[allow(clippy::too_many_arguments)]
fn calculate_pi_profile_diagnostics<'py>(
    py: Python<'py>,
    sst_in: f32,
    psl_in: f32,
    pressure_levels: &Bound<'py, PyAny>,
    temp_in: &Bound<'py, PyAny>,
    mixing_ratio_in: &Bound<'py, PyAny>,
    actual_levels: isize,
    outflow_source_flag: i32,
    ckcd_in: f32,
) -> PyResult<PiProfileDiagnostics> {
    let mut downcast = Vec::new();
    let pressure = extract_f32_1d(py, pressure_levels, "pressure_levels", &mut downcast)?;
    let temp = extract_f32_1d(py, temp_in, "temp_in", &mut downcast)?;
    let mixing = extract_f32_1d(py, mixing_ratio_in, "mixing_ratio_in", &mut downcast)?;
    warn_f32_downcast(py, &downcast)?;

    let p_s = pressure.as_slice();
    let t_s = temp.as_slice();
    let q_s = mixing.as_slice();
    let num_levels = p_s.len();
    if t_s.len() != num_levels || q_s.len() != num_levels {
        return Err(PyValueError::new_err(
            "profile inputs must share the same length",
        ));
    }
    if actual_levels < 1 || (actual_levels as usize) > num_levels {
        return Err(PyValueError::new_err(
            "actual_levels must be between 1 and the profile length",
        ));
    }
    let actual_u = actual_levels as usize;
    let res = maybe_detach(py, actual_u.saturating_mul(GPI_WORK_FACTOR), || {
        rs_pi_profile_diag(
            sst_in,
            psl_in,
            p_s,
            t_s,
            q_s,
            actual_u,
            outflow_source_flag,
            ckcd_in,
        )
    })
    .map_err(PyValueError::new_err)?;
    Ok((
        res.min_pressure,
        res.max_wind,
        res.error_flag,
        res.outflow_temp,
        res.outflow_level,
        res.lnpi,
        res.lneff,
        res.lndiseq,
        res.lnckcd,
    ))
}

/// Compute potential intensity on a 4D time-varying field.
#[pyfunction]
#[pyo3(signature = (sst_in, psl_in, pressure_levels, temp_in, mixing_ratio_in))]
fn calculate_pi_4d_data<'py>(
    py: Python<'py>,
    sst_in: &Bound<'py, PyAny>,
    psl_in: &Bound<'py, PyAny>,
    pressure_levels: &Bound<'py, PyAny>,
    temp_in: &Bound<'py, PyAny>,
    mixing_ratio_in: &Bound<'py, PyAny>,
) -> PyResult<PyGrid3Pair> {
    let inp = prepare_4d(
        py,
        sst_in,
        psl_in,
        pressure_levels,
        temp_in,
        mixing_ratio_in,
    )?;
    let (sst_s, psl_s, p_s, t_s, q_s) = (
        inp.sst.as_slice(),
        inp.psl.as_slice(),
        inp.pressure.as_slice(),
        inp.temp.as_slice(),
        inp.mixing.as_slice(),
    );
    let work = inp
        .num_times
        .saturating_mul(inp.nlat)
        .saturating_mul(inp.nlon)
        .saturating_mul(inp.num_levels)
        .saturating_mul(GPI_WORK_FACTOR);
    alloc_f32_pair_3d(
        py,
        inp.num_times,
        inp.nlat,
        inp.nlon,
        !inp.is_c_order,
        |p_out, w_out| {
            maybe_detach(py, work, || {
                if inp.is_c_order {
                    rs_pi_4d_data_c_uninit(
                        sst_s,
                        psl_s,
                        p_s,
                        t_s,
                        q_s,
                        inp.nlat,
                        inp.nlon,
                        inp.num_levels,
                        inp.num_times,
                        p_out,
                        w_out,
                    )
                } else {
                    rs_pi_4d_data_uninit(
                        sst_s,
                        psl_s,
                        p_s,
                        t_s,
                        q_s,
                        inp.nlat,
                        inp.nlon,
                        inp.num_levels,
                        inp.num_times,
                        p_out,
                        w_out,
                    )
                }
            })
        },
    )
}

/// Compute potential intensity on a 4D time-varying field with missing values.
#[pyfunction]
#[pyo3(signature = (sst_in, psl_in, pressure_levels, temp_in, mixing_ratio_in))]
fn calculate_pi_4d_with_missing<'py>(
    py: Python<'py>,
    sst_in: &Bound<'py, PyAny>,
    psl_in: &Bound<'py, PyAny>,
    pressure_levels: &Bound<'py, PyAny>,
    temp_in: &Bound<'py, PyAny>,
    mixing_ratio_in: &Bound<'py, PyAny>,
) -> PyResult<PyGrid3Pair> {
    let inp = prepare_4d(
        py,
        sst_in,
        psl_in,
        pressure_levels,
        temp_in,
        mixing_ratio_in,
    )?;
    let (sst_s, psl_s, p_s, t_s, q_s) = (
        inp.sst.as_slice(),
        inp.psl.as_slice(),
        inp.pressure.as_slice(),
        inp.temp.as_slice(),
        inp.mixing.as_slice(),
    );
    let work = inp
        .num_times
        .saturating_mul(inp.nlat)
        .saturating_mul(inp.nlon)
        .saturating_mul(inp.num_levels)
        .saturating_mul(GPI_WORK_FACTOR);
    alloc_f32_pair_3d(
        py,
        inp.num_times,
        inp.nlat,
        inp.nlon,
        !inp.is_c_order,
        |p_out, w_out| {
            maybe_detach(py, work, || {
                if inp.is_c_order {
                    rs_pi_4d_missing_c_uninit(
                        sst_s,
                        psl_s,
                        p_s,
                        t_s,
                        q_s,
                        inp.nlat,
                        inp.nlon,
                        inp.num_levels,
                        inp.num_times,
                        p_out,
                        w_out,
                    )
                } else {
                    rs_pi_4d_missing_uninit(
                        sst_s,
                        psl_s,
                        p_s,
                        t_s,
                        q_s,
                        inp.nlat,
                        inp.nlon,
                        inp.num_levels,
                        inp.num_times,
                        p_out,
                        w_out,
                    )
                }
            })
        },
    )
}

/// Compute potential intensity and diagnostics on a 4D time-varying field.
#[pyfunction]
#[pyo3(signature = (sst_in, psl_in, pressure_levels, temp_in, mixing_ratio_in, outflow_source_flag=0, ckcd_in=0.9))]
#[allow(clippy::too_many_arguments)]
fn calculate_pi_4d_diagnostics<'py>(
    py: Python<'py>,
    sst_in: &Bound<'py, PyAny>,
    psl_in: &Bound<'py, PyAny>,
    pressure_levels: &Bound<'py, PyAny>,
    temp_in: &Bound<'py, PyAny>,
    mixing_ratio_in: &Bound<'py, PyAny>,
    outflow_source_flag: i32,
    ckcd_in: f32,
) -> PyResult<PyGrid3Diag> {
    let inp = prepare_4d(
        py,
        sst_in,
        psl_in,
        pressure_levels,
        temp_in,
        mixing_ratio_in,
    )?;
    let (sst_s, psl_s, p_s, t_s, q_s) = (
        inp.sst.as_slice(),
        inp.psl.as_slice(),
        inp.pressure.as_slice(),
        inp.temp.as_slice(),
        inp.mixing.as_slice(),
    );
    let work = inp
        .num_times
        .saturating_mul(inp.nlat)
        .saturating_mul(inp.nlon)
        .saturating_mul(inp.num_levels)
        .saturating_mul(GPI_WORK_FACTOR);
    alloc_f32_diag_3d(
        py,
        inp.num_times,
        inp.nlat,
        inp.nlon,
        !inp.is_c_order,
        |p_out, w_out, t0_out, otl_out, lnpi_out, lneff_out, lndiseq_out| {
            maybe_detach(py, work, || {
                if inp.is_c_order {
                    rs_pi_4d_diag_c_uninit(
                        sst_s,
                        psl_s,
                        p_s,
                        t_s,
                        q_s,
                        inp.nlat,
                        inp.nlon,
                        inp.num_levels,
                        inp.num_times,
                        outflow_source_flag,
                        ckcd_in,
                        p_out,
                        w_out,
                        t0_out,
                        otl_out,
                        lnpi_out,
                        lneff_out,
                        lndiseq_out,
                    )
                } else {
                    rs_pi_4d_diag_uninit(
                        sst_s,
                        psl_s,
                        p_s,
                        t_s,
                        q_s,
                        inp.nlat,
                        inp.nlon,
                        inp.num_levels,
                        inp.num_times,
                        outflow_source_flag,
                        ckcd_in,
                        p_out,
                        w_out,
                        t0_out,
                        otl_out,
                        lnpi_out,
                        lneff_out,
                        lndiseq_out,
                    )
                }
            })
        },
    )
}

/// Compute potential intensity and diagnostics on a 4D time-varying field with missing values.
#[pyfunction]
#[pyo3(signature = (sst_in, psl_in, pressure_levels, temp_in, mixing_ratio_in, outflow_source_flag=0, ckcd_in=0.9))]
#[allow(clippy::too_many_arguments)]
fn calculate_pi_4d_diagnostics_with_missing<'py>(
    py: Python<'py>,
    sst_in: &Bound<'py, PyAny>,
    psl_in: &Bound<'py, PyAny>,
    pressure_levels: &Bound<'py, PyAny>,
    temp_in: &Bound<'py, PyAny>,
    mixing_ratio_in: &Bound<'py, PyAny>,
    outflow_source_flag: i32,
    ckcd_in: f32,
) -> PyResult<PyGrid3Diag> {
    let inp = prepare_4d(
        py,
        sst_in,
        psl_in,
        pressure_levels,
        temp_in,
        mixing_ratio_in,
    )?;
    let (sst_s, psl_s, p_s, t_s, q_s) = (
        inp.sst.as_slice(),
        inp.psl.as_slice(),
        inp.pressure.as_slice(),
        inp.temp.as_slice(),
        inp.mixing.as_slice(),
    );
    let work = inp
        .num_times
        .saturating_mul(inp.nlat)
        .saturating_mul(inp.nlon)
        .saturating_mul(inp.num_levels)
        .saturating_mul(GPI_WORK_FACTOR);
    alloc_f32_diag_3d(
        py,
        inp.num_times,
        inp.nlat,
        inp.nlon,
        !inp.is_c_order,
        |p_out, w_out, t0_out, otl_out, lnpi_out, lneff_out, lndiseq_out| {
            maybe_detach(py, work, || {
                if inp.is_c_order {
                    rs_pi_4d_diag_missing_c_uninit(
                        sst_s,
                        psl_s,
                        p_s,
                        t_s,
                        q_s,
                        inp.nlat,
                        inp.nlon,
                        inp.num_levels,
                        inp.num_times,
                        outflow_source_flag,
                        ckcd_in,
                        p_out,
                        w_out,
                        t0_out,
                        otl_out,
                        lnpi_out,
                        lneff_out,
                        lndiseq_out,
                    )
                } else {
                    rs_pi_4d_diag_missing_uninit(
                        sst_s,
                        psl_s,
                        p_s,
                        t_s,
                        q_s,
                        inp.nlat,
                        inp.nlon,
                        inp.num_levels,
                        inp.num_times,
                        outflow_source_flag,
                        ckcd_in,
                        p_out,
                        w_out,
                        t0_out,
                        otl_out,
                        lnpi_out,
                        lneff_out,
                        lndiseq_out,
                    )
                }
            })
        },
    )
}

/// Compute CAPE for one parcel/environment profile pair.
#[pyfunction]
#[pyo3(signature = (parcel_temp, parcel_mixing_ratio, parcel_pressure, temp_profile, mixing_ratio_profile, pressure_profile, num_points, buoyancy_param))]
#[allow(clippy::too_many_arguments)]
fn cape<'py>(
    py: Python<'py>,
    parcel_temp: f32,
    parcel_mixing_ratio: f32,
    parcel_pressure: f32,
    temp_profile: &Bound<'py, PyAny>,
    mixing_ratio_profile: &Bound<'py, PyAny>,
    pressure_profile: &Bound<'py, PyAny>,
    num_points: isize,
    buoyancy_param: f32,
) -> PyResult<(f32, f32, f32, i32)> {
    let mut downcast = Vec::new();
    let temp = extract_f32_1d(py, temp_profile, "temp_profile", &mut downcast)?;
    let mixing = extract_f32_1d(
        py,
        mixing_ratio_profile,
        "mixing_ratio_profile",
        &mut downcast,
    )?;
    let pressure = extract_f32_1d(py, pressure_profile, "pressure_profile", &mut downcast)?;
    warn_f32_downcast(py, &downcast)?;

    let t_s = temp.as_slice();
    let q_s = mixing.as_slice();
    let p_s = pressure.as_slice();
    let array_size = t_s.len();
    if q_s.len() != array_size || p_s.len() != array_size {
        return Err(PyValueError::new_err(
            "CAPE profile inputs must share the same length",
        ));
    }
    if num_points < 1 || (num_points as usize) > array_size {
        return Err(PyValueError::new_err(
            "num_points must be between 1 and the profile length",
        ));
    }
    let num_u = num_points as usize;
    let res = maybe_detach(py, num_u.saturating_mul(GPI_WORK_FACTOR), || {
        rs_cape(
            parcel_temp,
            parcel_mixing_ratio,
            parcel_pressure,
            t_s,
            q_s,
            p_s,
            num_u,
            buoyancy_param,
        )
    })
    .map_err(PyValueError::new_err)?;
    Ok((
        res.cape,
        res.outflow_temp,
        res.outflow_level,
        res.error_flag,
    ))
}

/// Register the `gpi` submodule on `_backend_rs`.
pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(parent.py(), "gpi")?;
    m.add_function(wrap_pyfunction!(calculate_pi_gridded_data, &m)?)?;
    m.add_function(wrap_pyfunction!(calculate_pi_gridded_with_missing, &m)?)?;
    m.add_function(wrap_pyfunction!(calculate_pi_gridded_diagnostics, &m)?)?;
    m.add_function(wrap_pyfunction!(
        calculate_pi_gridded_diagnostics_with_missing,
        &m
    )?)?;
    m.add_function(wrap_pyfunction!(calculate_pi_single_profile, &m)?)?;
    m.add_function(wrap_pyfunction!(calculate_pi_profile_diagnostics, &m)?)?;
    m.add_function(wrap_pyfunction!(calculate_pi_4d_data, &m)?)?;
    m.add_function(wrap_pyfunction!(calculate_pi_4d_with_missing, &m)?)?;
    m.add_function(wrap_pyfunction!(calculate_pi_4d_diagnostics, &m)?)?;
    m.add_function(wrap_pyfunction!(
        calculate_pi_4d_diagnostics_with_missing,
        &m
    )?)?;
    m.add_function(wrap_pyfunction!(cape, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}
