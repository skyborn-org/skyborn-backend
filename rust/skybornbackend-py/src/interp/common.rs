//! Shared ND interpolation helpers for `interp` PyO3 bindings (`int2p`, `isentropic`).

use numpy::ndarray::{ArrayViewD, ArrayViewMutD, IxDyn};
use numpy::{PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::{PyMemoryError, PyValueError};
use pyo3::prelude::*;
use skyborn_core::alloc::try_vec_filled;
use skyborn_core::{BackendFloat, PAR_WORK_THRESHOLD};
use skyborn_interp::int2p::MissingSpec;

use crate::array_utils::FloatOut;

pub(in crate::interp) fn try_alloc_out_buf<T: Clone>(val: T, len: usize) -> PyResult<Vec<T>> {
    try_vec_filled(val, len).map_err(|_| {
        PyMemoryError::new_err(format!(
            "failed to allocate owned output buffer of {len} elements"
        ))
    })
}

/// Write to a caller-provided `float64`/`float32` `out` NumPy array with a sound GIL-detach
/// boundary: when `work >= PAR_WORK_THRESHOLD` (so `maybe_detach` will release the GIL),
/// allocate an owned Rust buffer, run the kernel without holding a mutable borrow of `out`,
/// and copy back only after the GIL is re-acquired.
pub(super) fn write_float_out<'py, F64, F32>(
    out_obj: &Bound<'py, PyAny>,
    out_shape: &[usize],
    work: usize,
    f64_fn: F64,
    f32_fn: F32,
) -> PyResult<Py<PyAny>>
where
    F64: FnOnce(&mut [f64]) -> PyResult<()>,
    F32: FnOnce(&mut [f32]) -> PyResult<()>,
{
    let total_out: usize = out_shape.iter().product();
    let will_detach = work >= PAR_WORK_THRESHOLD;
    match FloatOut::extract(out_obj, out_shape)? {
        FloatOut::F64(mut out64) => {
            if !will_detach && out64.is_c_contiguous() {
                let out_sl = out64.as_slice_mut()?;
                f64_fn(out_sl)?;
            } else {
                let mut tmp = try_alloc_out_buf(0.0_f64, total_out)?;
                f64_fn(&mut tmp)?;
                if out64.is_c_contiguous() {
                    out64.as_slice_mut()?.copy_from_slice(&tmp);
                } else {
                    scatter_to_strided_out(out_shape, &tmp, out64.as_array_mut())?;
                }
            }
        }
        FloatOut::F32(mut out32) => {
            if !will_detach && out32.is_c_contiguous() {
                let out_sl = out32.as_slice_mut()?;
                f32_fn(out_sl)?;
            } else {
                let mut tmp = try_alloc_out_buf(0.0_f32, total_out)?;
                f32_fn(&mut tmp)?;
                if out32.is_c_contiguous() {
                    out32.as_slice_mut()?.copy_from_slice(&tmp);
                } else {
                    scatter_to_strided_out(out_shape, &tmp, out32.as_array_mut())?;
                }
            }
        }
    }
    Ok(out_obj.clone().unbind())
}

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
        return Ok(arr64
            .as_array()
            .iter()
            .map(|&v| if missing.is_missing(v) { f64::NAN } else { v })
            .collect());
    }
    if let Ok(arr32) = obj.extract::<PyReadonlyArrayDyn<'py, f32>>() {
        if arr32.ndim() != 1 {
            return Err(PyValueError::new_err(format!("{name} must be 1D")));
        }
        return Ok(arr32
            .as_array()
            .iter()
            .map(|&v| {
                if missing.is_missing(v) {
                    f64::NAN
                } else {
                    v as f64
                }
            })
            .collect());
    }
    let np = py.import("numpy")?;
    let arr_obj = np.call_method1("asarray", (obj, np.getattr("float64")?))?;
    let arr64 = arr_obj.extract::<PyReadonlyArrayDyn<'_, f64>>()?;
    if arr64.ndim() != 1 {
        return Err(PyValueError::new_err(format!("{name} must be 1D")));
    }
    Ok(arr64
        .as_array()
        .iter()
        .map(|&v| if missing.is_missing(v) { f64::NAN } else { v })
        .collect())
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
