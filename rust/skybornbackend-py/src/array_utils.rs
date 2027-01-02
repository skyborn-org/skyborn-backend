//! Shared crate-internal PyO3 array extraction, packing, axis normalization,
//! and uninitialized-slice helpers.

use std::mem::MaybeUninit;

use numpy::ndarray::ArrayView2;
use numpy::{
    PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArrayDyn, PyReadwriteArrayDyn,
    PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// # Safety
/// `ptr` must point to a uniquely owned uninitialized buffer of at least `len` elements.
#[inline]
pub(crate) unsafe fn ptr_uninit_mut<'a, T>(ptr: *mut T, len: usize) -> &'a mut [MaybeUninit<T>] {
    if len == 0 {
        &mut []
    } else {
        // SAFETY: Caller guarantees `ptr` points to a uniquely owned buffer of `len` elements.
        unsafe { std::slice::from_raw_parts_mut(ptr as *mut MaybeUninit<T>, len) }
    }
}

/// Borrowed or owned contiguous 1D `f64` sequence extracted from a Python array-like object.
pub(crate) enum F64Seq<'py> {
    Borrowed(PyReadonlyArray1<'py, f64>),
    Owned(Vec<f64>),
}

impl<'py> F64Seq<'py> {
    #[inline]
    pub(crate) fn as_slice(&self) -> &[f64] {
        match self {
            Self::Borrowed(a) => a.as_slice().unwrap_or(&[]),
            Self::Owned(v) => v.as_slice(),
        }
    }

    pub(crate) fn into_owned_vec(self) -> Vec<f64> {
        match self {
            Self::Owned(v) => v,
            other => other.as_slice().to_vec(),
        }
    }
}

fn extract_f64_1d_inner<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    make_err: impl FnOnce() -> String,
) -> PyResult<F64Seq<'py>> {
    if let Ok(arr64) = obj.cast::<PyArray1<f64>>() {
        let ro = arr64.readonly();
        if ro.as_slice().is_ok() {
            return Ok(F64Seq::Borrowed(ro));
        }
        return Ok(F64Seq::Owned(ro.as_array().iter().copied().collect()));
    }
    if let Ok(arr64) = obj.extract::<PyReadonlyArray1<'py, f64>>() {
        if arr64.as_slice().is_ok() {
            return Ok(F64Seq::Borrowed(arr64));
        }
        return Ok(F64Seq::Owned(arr64.as_array().iter().copied().collect()));
    }
    if let Ok(arr32) = obj.extract::<PyReadonlyArray1<'py, f32>>() {
        return Ok(F64Seq::Owned(
            arr32.as_array().iter().map(|&v| v as f64).collect(),
        ));
    }
    if let Ok(untyped) = obj.cast::<PyUntypedArray>() {
        if untyped.ndim() != 1 {
            return Err(PyValueError::new_err(make_err()));
        }
    }
    let np = py.import("numpy")?;
    let arr_obj = np.call_method1("asarray", (obj, np.getattr("float64")?))?;
    let arr64 = arr_obj
        .extract::<PyReadonlyArray1<'py, f64>>()
        .map_err(|_| PyValueError::new_err(make_err()))?;
    if arr64.as_slice().is_ok() {
        Ok(F64Seq::Borrowed(arr64))
    } else {
        Ok(F64Seq::Owned(arr64.as_array().iter().copied().collect()))
    }
}

/// Extract a 1D `f64` sequence, raising `PyValueError(ndim_err)` if the input is not 1D.
#[inline]
pub(crate) fn extract_f64_1d<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    ndim_err: &str,
) -> PyResult<F64Seq<'py>> {
    extract_f64_1d_inner(py, obj, || ndim_err.to_string())
}

/// Extract a 1D `f64` sequence, raising `PyValueError("{name} must be a 1D array")` if not 1D.
#[inline]
pub(crate) fn extract_f64_1d_named<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<F64Seq<'py>> {
    extract_f64_1d_inner(py, obj, || format!("{name} must be a 1D array"))
}

/// Pack a 2D array view into Fortran (column-major) order using a custom element conversion.
pub(crate) fn pack_2d_f_order_map<T: Copy, U>(
    arr: &ArrayView2<'_, T>,
    cast: impl Fn(T) -> U,
) -> Vec<U> {
    let (r, c) = (arr.shape()[0], arr.shape()[1]);
    let mut out = Vec::with_capacity(r * c);
    for j in 0..c {
        for i in 0..r {
            out.push(cast(arr[[i, j]]));
        }
    }
    out
}

/// Pack a 2D array view into Fortran (column-major) order as `Vec<f64>`.
pub(crate) fn pack_2d_f_order<T: Copy + Into<f64>>(arr: &ArrayView2<'_, T>) -> Vec<f64> {
    pack_2d_f_order_map(arr, Into::into)
}

/// Normalize a possibly negative axis index for an array of `ndim` dimensions.
pub(crate) fn normalize_axis(
    axis: isize,
    ndim: usize,
    name: &str,
    empty_ndim_err: Option<&str>,
) -> PyResult<usize> {
    if ndim == 0 {
        if let Some(err) = empty_ndim_err {
            return Err(PyValueError::new_err(err.to_string()));
        }
    }
    let ndim_i = ndim as isize;
    let norm = if axis < 0 { axis + ndim_i } else { axis };
    if norm < 0 || norm >= ndim_i {
        return Err(PyValueError::new_err(format!(
            "{name} {axis} is out of bounds for array of dimension {ndim}"
        )));
    }
    Ok(norm as usize)
}

/// Float array input coerced via `numpy.asarray(..., float64)` when not already `f32`/`f64`.
pub(crate) enum FloatInput<'py> {
    F64(PyReadonlyArrayDyn<'py, f64>),
    F32(PyReadonlyArrayDyn<'py, f32>),
}

impl<'py> FloatInput<'py> {
    pub(crate) fn extract(
        py: Python<'py>,
        obj: &Bound<'py, PyAny>,
        expected_ndim: usize,
        name: &str,
    ) -> PyResult<Self> {
        if let Ok(arr64) = obj.extract::<PyReadonlyArrayDyn<'py, f64>>() {
            if arr64.ndim() != expected_ndim {
                return Err(PyValueError::new_err(format!(
                    "{name} must be a {expected_ndim}D array"
                )));
            }
            return Ok(Self::F64(arr64));
        }
        if let Ok(arr32) = obj.extract::<PyReadonlyArrayDyn<'py, f32>>() {
            if arr32.ndim() != expected_ndim {
                return Err(PyValueError::new_err(format!(
                    "{name} must be a {expected_ndim}D array"
                )));
            }
            return Ok(Self::F32(arr32));
        }
        let np = py.import("numpy")?;
        let arr_obj = np.call_method1("asarray", (obj, np.getattr("float64")?))?;
        let arr64 = arr_obj
            .extract::<PyReadonlyArrayDyn<'py, f64>>()
            .map_err(|_| {
                PyValueError::new_err(format!("{name} must be a {expected_ndim}D array"))
            })?;
        if arr64.ndim() != expected_ndim {
            return Err(PyValueError::new_err(format!(
                "{name} must be a {expected_ndim}D array"
            )));
        }
        Ok(Self::F64(arr64))
    }

    pub(crate) fn extract_min_ndim(
        py: Python<'py>,
        obj: &Bound<'py, PyAny>,
        min_ndim: usize,
        name: &str,
    ) -> PyResult<Self> {
        if let Ok(arr64) = obj.extract::<PyReadonlyArrayDyn<'py, f64>>() {
            if arr64.ndim() < min_ndim {
                return Err(PyValueError::new_err(format!(
                    "{name} must have at least {min_ndim} dimensions"
                )));
            }
            return Ok(Self::F64(arr64));
        }
        if let Ok(arr32) = obj.extract::<PyReadonlyArrayDyn<'py, f32>>() {
            if arr32.ndim() < min_ndim {
                return Err(PyValueError::new_err(format!(
                    "{name} must have at least {min_ndim} dimensions"
                )));
            }
            return Ok(Self::F32(arr32));
        }
        let np = py.import("numpy")?;
        let arr_obj = np.call_method1("asarray", (obj, np.getattr("float64")?))?;
        let arr64 = arr_obj
            .extract::<PyReadonlyArrayDyn<'py, f64>>()
            .map_err(|_| {
                PyValueError::new_err(format!("{name} must have at least {min_ndim} dimensions"))
            })?;
        if arr64.ndim() < min_ndim {
            return Err(PyValueError::new_err(format!(
                "{name} must have at least {min_ndim} dimensions"
            )));
        }
        Ok(Self::F64(arr64))
    }

    pub(crate) fn shape(&self) -> &[usize] {
        match self {
            Self::F64(a) => a.shape(),
            Self::F32(a) => a.shape(),
        }
    }
}

/// Strictly typed read-only `float32` or `float64` NumPy array.
pub(crate) enum FloatReadonly<'py> {
    F64(PyReadonlyArrayDyn<'py, f64>),
    F32(PyReadonlyArrayDyn<'py, f32>),
}

impl<'py> FloatReadonly<'py> {
    pub(crate) fn extract(obj: &Bound<'py, PyAny>, name: &str) -> PyResult<Self> {
        if let Ok(a) = obj.extract::<PyReadonlyArrayDyn<'py, f64>>() {
            return Ok(Self::F64(a));
        }
        if let Ok(a) = obj.extract::<PyReadonlyArrayDyn<'py, f32>>() {
            return Ok(Self::F32(a));
        }
        Err(PyValueError::new_err(format!(
            "{name} must be a float32 or float64 NumPy array"
        )))
    }

    pub(crate) fn shape(&self) -> Vec<usize> {
        match self {
            Self::F64(a) => a.shape().to_vec(),
            Self::F32(a) => a.shape().to_vec(),
        }
    }

    pub(crate) fn ndim(&self) -> usize {
        match self {
            Self::F64(a) => a.ndim(),
            Self::F32(a) => a.ndim(),
        }
    }

    pub(crate) fn is_f64(&self) -> bool {
        matches!(self, Self::F64(_))
    }
}

/// Writable `float32` or `float64` output NumPy array validated against an expected shape.
pub(crate) enum FloatOut<'py> {
    F64(PyReadwriteArrayDyn<'py, f64>),
    F32(PyReadwriteArrayDyn<'py, f32>),
}

impl<'py> FloatOut<'py> {
    pub(crate) fn extract(obj: &Bound<'py, PyAny>, expected_shape: &[usize]) -> PyResult<Self> {
        if let Ok(a) = obj.extract::<PyReadwriteArrayDyn<'py, f64>>() {
            if a.shape() != expected_shape {
                return Err(PyValueError::new_err(format!(
                    "out shape {:?} does not match expected shape {:?}",
                    a.shape(),
                    expected_shape
                )));
            }
            return Ok(Self::F64(a));
        }
        if let Ok(a) = obj.extract::<PyReadwriteArrayDyn<'py, f32>>() {
            if a.shape() != expected_shape {
                return Err(PyValueError::new_err(format!(
                    "out shape {:?} does not match expected shape {:?}",
                    a.shape(),
                    expected_shape
                )));
            }
            return Ok(Self::F32(a));
        }
        Err(PyValueError::new_err(
            "out must be a writable float32 or float64 NumPy array matching the expected shape",
        ))
    }
}
