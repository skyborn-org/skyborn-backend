//! Shared ND interpolation helpers for `interp` PyO3 bindings (`int2p`, `isentropic`).

use numpy::ndarray::{ArrayViewD, ArrayViewMutD, IxDyn};
use numpy::{PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use skyborn_core::BackendFloat;
use skyborn_interp::int2p::MissingSpec;

use crate::array_utils::copy_iter_to_vec;

pub(super) fn extract_1d_targets<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    missing: MissingSpec,
    name: &str,
) -> PyResult<Vec<f64>> {
    if let Ok(arr64) = obj.extract::<PyReadonlyArrayDyn<'py, f64>>() {
        if arr64.ndim() != 1 {
            return Err(PyValueError::new_err(format!("{name} must be 1D")));
        }
        let view = arr64.as_array();
        return copy_iter_to_vec(
            view.iter()
                .map(|&v| if missing.is_missing(v) { f64::NAN } else { v }),
            view.len(),
            name,
        );
    }
    if let Ok(arr32) = obj.extract::<PyReadonlyArrayDyn<'py, f32>>() {
        if arr32.ndim() != 1 {
            return Err(PyValueError::new_err(format!("{name} must be 1D")));
        }
        let view = arr32.as_array();
        return copy_iter_to_vec(
            view.iter().map(|&v| {
                if missing.is_missing(v) {
                    f64::NAN
                } else {
                    v as f64
                }
            }),
            view.len(),
            name,
        );
    }
    let np = py.import("numpy")?;
    let arr_obj = np.call_method1("asarray", (obj, np.getattr("float64")?))?;
    let arr64 = arr_obj.extract::<PyReadonlyArrayDyn<'_, f64>>()?;
    if arr64.ndim() != 1 {
        return Err(PyValueError::new_err(format!("{name} must be 1D")));
    }
    let view = arr64.as_array();
    copy_iter_to_vec(
        view.iter()
            .map(|&v| if missing.is_missing(v) { f64::NAN } else { v }),
        view.len(),
        name,
    )
}

#[inline]
pub(super) fn decode_other_coords(
    mut col_idx: usize,
    shape: &[usize],
    axis: usize,
    idx: &mut [usize],
) {
    for d in (0..shape.len()).rev() {
        if d == axis {
            continue;
        }
        let dim = shape[d];
        idx[d] = col_idx % dim;
        col_idx /= dim;
    }
}

pub(super) fn scatter_to_strided_out<O: BackendFloat>(
    out_shape: &[usize],
    buf: &[O],
    mut dst: ArrayViewMutD<'_, O>,
) -> PyResult<()> {
    let src = ArrayViewD::from_shape(IxDyn(out_shape), buf)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    dst.assign(&src);
    Ok(())
}
