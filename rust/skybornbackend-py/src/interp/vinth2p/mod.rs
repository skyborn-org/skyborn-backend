//! PyO3 bindings for `skyborn-interp::vinth2p` (14 legacy `vinth2p_kernels` + modern zero-transpose ND APIs).

mod legacy_nodes;
mod nd;

use numpy::{PyReadonlyArray1, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

pub(super) enum F64Seq<'py> {
    Borrowed(PyReadonlyArray1<'py, f64>),
    Owned(Vec<f64>),
}

impl<'py> F64Seq<'py> {
    pub(super) fn as_slice(&self) -> &[f64] {
        match self {
            Self::Borrowed(a) => a.as_slice().expect("validated contiguous"),
            Self::Owned(v) => v.as_slice(),
        }
    }
}

pub(super) fn extract_f64_1d<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<F64Seq<'py>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'py, f64>>() {
        if arr.as_slice().is_ok() {
            return Ok(F64Seq::Borrowed(arr));
        }
        return Ok(F64Seq::Owned(arr.as_array().iter().copied().collect()));
    }
    if let Ok(arr32) = obj.extract::<PyReadonlyArray1<'py, f32>>() {
        return Ok(F64Seq::Owned(
            arr32.as_array().iter().map(|&v| v as f64).collect(),
        ));
    }
    if let Ok(untyped) = obj.cast::<PyUntypedArray>() {
        if untyped.ndim() != 1 {
            return Err(PyValueError::new_err(format!("{name} must be a 1D array")));
        }
    }
    let np = py.import("numpy")?;
    let arr_obj = np.call_method1("asarray", (obj, np.getattr("float64")?))?;
    let arr = arr_obj
        .extract::<PyReadonlyArray1<'py, f64>>()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a 1D array")))?;
    Ok(F64Seq::Owned(arr.as_array().iter().copied().collect()))
}

pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(parent.py(), "vinth2p")?;
    legacy_nodes::register(&m)?;
    nd::register(&m)?;
    parent.add_submodule(&m)?;
    Ok(())
}
