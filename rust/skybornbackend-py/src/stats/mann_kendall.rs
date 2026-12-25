//! PyO3 bindings for `skyborn-stats::mann_kendall` (1:1 parity with `mann_kendall_core_module.c`).

use numpy::{
    PyArray1, PyArrayMethods, PyReadonlyArray2, PyReadonlyArrayDyn, PyUntypedArray,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use skyborn_stats::mann_kendall::{
    compute_grouped_slope_count,
    grouped_correlated_stats_batch as rs_grouped_correlated_stats_batch,
    grouped_sen_slope_batch as rs_grouped_sen_slope_batch, mk_batch_v2 as rs_mk_batch_v2,
    mk_grouped_batch_v2 as rs_mk_grouped_batch_v2, mk_grouped_v2_work_estimate,
    mk_hamed_rao_score_var_sen_batch as rs_mk_hamed_rao_score_var_sen_batch,
    mk_partial_batch_v2 as rs_mk_partial_batch_v2, mk_partial_v2_work_estimate,
    mk_score_var_batch as rs_mk_score_var_batch,
    mk_score_var_sen_batch as rs_mk_score_var_sen_batch, mk_v2_work_estimate,
    mk_yue_wang_score_var_sen_batch as rs_mk_yue_wang_score_var_sen_batch,
    partial_stats_batch as rs_partial_stats_batch,
    partial_stats_sen_batch as rs_partial_stats_sen_batch, sen_slope_batch as rs_sen_slope_batch,
    CovariateInput, FloatSlice, MannKendallError, Matrix2D, MkBatchOutput, PartialBatchOutput,
    Series1D, Tensor3D,
};

use crate::maybe_detach;

fn mk_err(err: MannKendallError) -> PyErr {
    match err {
        MannKendallError::LagOutOfBounds => PyIndexError::new_err(err.message()),
        _ => PyValueError::new_err(err.message()),
    }
}

enum F64MatF<'py> {
    Borrowed {
        arr: PyReadonlyArray2<'py, f64>,
        shape: (usize, usize),
    },
    Owned {
        buf: Vec<f64>,
        shape: (usize, usize),
    },
}

impl<'py> F64MatF<'py> {
    #[inline]
    fn shape(&self) -> (usize, usize) {
        match self {
            Self::Borrowed { shape, .. } | Self::Owned { shape, .. } => *shape,
        }
    }

    #[inline]
    fn as_slice(&self) -> &[f64] {
        match self {
            Self::Borrowed { arr, .. } => arr.as_array().reversed_axes().to_slice().unwrap_or(&[]),
            Self::Owned { buf, .. } => buf.as_slice(),
        }
    }
}

fn pack_2d_c_to_f_tiled(src: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; rows * cols];
    const TILE: usize = 32;
    let mut r0 = 0;
    while r0 < rows {
        let r_end = (r0 + TILE).min(rows);
        let mut c0 = 0;
        while c0 < cols {
            let c_end = (c0 + TILE).min(cols);
            for r in r0..r_end {
                let row_off = r * cols;
                for c in c0..c_end {
                    out[c * rows + r] = src[row_off + c];
                }
            }
            c0 += TILE;
        }
        r0 += TILE;
    }
    out
}

fn pack_2d_f_order<T: Copy + Into<f64>>(arr: &numpy::ndarray::ArrayView2<'_, T>) -> Vec<f64> {
    let (r, c) = (arr.shape()[0], arr.shape()[1]);
    let mut out = Vec::with_capacity(r * c);
    for j in 0..c {
        for i in 0..r {
            out.push(arr[[i, j]].into());
        }
    }
    out
}

fn extract_f64_2d_f<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<F64MatF<'py>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'py, f64>>() {
        let shape = (arr.shape()[0], arr.shape()[1]);
        if shape.0 == 0 || shape.1 == 0 {
            return Ok(F64MatF::Owned {
                buf: Vec::new(),
                shape,
            });
        }
        if arr.is_fortran_contiguous() && arr.as_array().reversed_axes().to_slice().is_some() {
            return Ok(F64MatF::Borrowed { arr, shape });
        }
        if arr.is_c_contiguous() {
            if let Ok(sl) = arr.as_slice() {
                return Ok(F64MatF::Owned {
                    buf: pack_2d_c_to_f_tiled(sl, shape.0, shape.1),
                    shape,
                });
            }
        }
        let view = arr.as_array();
        return Ok(F64MatF::Owned {
            buf: pack_2d_f_order(&view),
            shape,
        });
    }
    if let Ok(arr32) = obj.extract::<PyReadonlyArray2<'py, f32>>() {
        let view = arr32.as_array();
        let shape = (view.shape()[0], view.shape()[1]);
        return Ok(F64MatF::Owned {
            buf: pack_2d_f_order(&view),
            shape,
        });
    }
    if let Ok(untyped) = obj.cast::<PyUntypedArray>() {
        if untyped.ndim() != 2 {
            return Err(PyValueError::new_err(format!("{name} must be a 2D array")));
        }
    }
    let np = py.import("numpy")?;
    let arr_obj = np.call_method1("asfortranarray", (obj, np.getattr("float64")?))?;
    let arr = arr_obj
        .extract::<PyReadonlyArray2<'py, f64>>()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a 2D array")))?;
    let shape = (arr.shape()[0], arr.shape()[1]);
    if shape.0 == 0 || shape.1 == 0 {
        return Ok(F64MatF::Owned {
            buf: Vec::new(),
            shape,
        });
    }
    if arr.is_fortran_contiguous() && arr.as_array().reversed_axes().to_slice().is_some() {
        return Ok(F64MatF::Borrowed { arr, shape });
    }
    let view = arr.as_array();
    Ok(F64MatF::Owned {
        buf: pack_2d_f_order(&view),
        shape,
    })
}

type PyF64Pair = (Py<PyArray1<f64>>, Py<PyArray1<f64>>);
type PyF64Triple = (Py<PyArray1<f64>>, Py<PyArray1<f64>>, Py<PyArray1<f64>>);
type PyF64Quad = (
    Py<PyArray1<f64>>,
    Py<PyArray1<f64>>,
    Py<PyArray1<f64>>,
    Py<PyArray1<f64>>,
);
type CorrelatedStatsOut = (Py<PyArray1<f64>>, Py<PyArray1<f64>>, f64);

#[inline]
fn sen_work_estimate(ntime: usize, nseries: usize) -> usize {
    nseries.saturating_mul(ntime).saturating_mul(ntime.min(512)) / 2
}

#[pyfunction]
fn mk_score_var_batch<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    modified: i32,
) -> PyResult<PyF64Pair> {
    let mat = extract_f64_2d_f(py, data, "data")?;
    let (ntime, nseries) = mat.shape();
    let data_sl = mat.as_slice();
    let is_modified = modified != 0;

    let s_arr = PyArray1::<f64>::zeros(py, [nseries], false);
    let var_arr = PyArray1::<f64>::zeros(py, [nseries], false);
    let work = if is_modified {
        sen_work_estimate(ntime, nseries)
    } else {
        nseries
            .saturating_mul(ntime)
            .saturating_mul(ntime.max(2).ilog2() as usize)
    };

    {
        let mut s_rw = s_arr.readwrite();
        let mut var_rw = var_arr.readwrite();
        let s_sl = s_rw.as_slice_mut()?;
        let var_sl = var_rw.as_slice_mut()?;
        maybe_detach(py, work, || {
            rs_mk_score_var_batch(data_sl, ntime, nseries, is_modified, s_sl, var_sl)
        })
        .map_err(mk_err)?;
    }

    Ok((s_arr.unbind(), var_arr.unbind()))
}

#[pyfunction]
fn sen_slope_batch<'py>(py: Python<'py>, data: &Bound<'py, PyAny>) -> PyResult<Py<PyArray1<f64>>> {
    let mat = extract_f64_2d_f(py, data, "data")?;
    let (ntime, nseries) = mat.shape();
    let data_sl = mat.as_slice();

    let slopes_arr = PyArray1::<f64>::zeros(py, [nseries], false);
    let work = sen_work_estimate(ntime, nseries);

    {
        let mut slopes_rw = slopes_arr.readwrite();
        let slopes_sl = slopes_rw.as_slice_mut()?;
        maybe_detach(py, work, || {
            rs_sen_slope_batch(data_sl, ntime, nseries, slopes_sl)
        })
        .map_err(mk_err)?;
    }

    Ok(slopes_arr.unbind())
}

#[pyfunction]
fn grouped_sen_slope_batch<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    period: i32,
) -> PyResult<Py<PyArray1<f64>>> {
    let mat = extract_f64_2d_f(py, data, "data")?;
    let (ntime, nseries) = mat.shape();
    let data_sl = mat.as_slice();

    let slopes_arr = PyArray1::<f64>::zeros(py, [nseries], false);
    let nslopes = compute_grouped_slope_count(ntime, period);
    let work = nseries.saturating_mul(nslopes.min(ntime * 256));

    {
        let mut slopes_rw = slopes_arr.readwrite();
        let slopes_sl = slopes_rw.as_slice_mut()?;
        maybe_detach(py, work, || {
            rs_grouped_sen_slope_batch(data_sl, ntime, nseries, period, slopes_sl)
        })
        .map_err(mk_err)?;
    }

    Ok(slopes_arr.unbind())
}

#[pyfunction]
fn grouped_correlated_stats_batch<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    period: i32,
) -> PyResult<CorrelatedStatsOut> {
    let mat = extract_f64_2d_f(py, data, "data")?;
    let (ntime, nseries) = mat.shape();
    let data_sl = mat.as_slice();

    let s_arr = PyArray1::<f64>::zeros(py, [nseries], false);
    let var_arr = PyArray1::<f64>::zeros(py, [nseries], false);
    let work = nseries
        .saturating_mul(ntime)
        .saturating_mul(period.max(1) as usize);

    let denom = {
        let mut s_rw = s_arr.readwrite();
        let mut var_rw = var_arr.readwrite();
        let s_sl = s_rw.as_slice_mut()?;
        let var_sl = var_rw.as_slice_mut()?;
        maybe_detach(py, work, || {
            rs_grouped_correlated_stats_batch(data_sl, ntime, nseries, period, s_sl, var_sl)
        })
        .map_err(mk_err)?
    };

    Ok((s_arr.unbind(), var_arr.unbind(), denom))
}

#[pyfunction]
fn partial_stats_batch<'py>(
    py: Python<'py>,
    response: &Bound<'py, PyAny>,
    covariate: &Bound<'py, PyAny>,
) -> PyResult<PyF64Triple> {
    let resp_mat = extract_f64_2d_f(py, response, "response")?;
    let cov_mat = extract_f64_2d_f(py, covariate, "covariate")?;
    if resp_mat.shape() != cov_mat.shape() {
        return Err(PyValueError::new_err(
            "response and covariate must share the same 2D shape",
        ));
    }
    let (ntime, nseries) = resp_mat.shape();
    let resp_sl = resp_mat.as_slice();
    let cov_sl = cov_mat.as_slice();

    let s_arr = PyArray1::<f64>::zeros(py, [nseries], false);
    let var_arr = PyArray1::<f64>::zeros(py, [nseries], false);
    let tau_arr = PyArray1::<f64>::zeros(py, [nseries], false);
    let work = nseries
        .saturating_mul(ntime)
        .saturating_mul(ntime.max(2).ilog2() as usize);

    {
        let mut s_rw = s_arr.readwrite();
        let mut var_rw = var_arr.readwrite();
        let mut tau_rw = tau_arr.readwrite();
        let s_sl = s_rw.as_slice_mut()?;
        let var_sl = var_rw.as_slice_mut()?;
        let tau_sl = tau_rw.as_slice_mut()?;
        maybe_detach(py, work, || {
            rs_partial_stats_batch(resp_sl, cov_sl, ntime, nseries, s_sl, var_sl, tau_sl)
        })
        .map_err(mk_err)?;
    }

    Ok((s_arr.unbind(), var_arr.unbind(), tau_arr.unbind()))
}

#[pyfunction]
fn partial_stats_sen_batch<'py>(
    py: Python<'py>,
    response: &Bound<'py, PyAny>,
    covariate: &Bound<'py, PyAny>,
) -> PyResult<PyF64Quad> {
    let resp_mat = extract_f64_2d_f(py, response, "response")?;
    let cov_mat = extract_f64_2d_f(py, covariate, "covariate")?;
    if resp_mat.shape() != cov_mat.shape() {
        return Err(PyValueError::new_err(
            "response and covariate must share the same 2D shape",
        ));
    }
    let (ntime, nseries) = resp_mat.shape();
    let resp_sl = resp_mat.as_slice();
    let cov_sl = cov_mat.as_slice();

    let s_arr = PyArray1::<f64>::zeros(py, [nseries], false);
    let var_arr = PyArray1::<f64>::zeros(py, [nseries], false);
    let tau_arr = PyArray1::<f64>::zeros(py, [nseries], false);
    let slopes_arr = PyArray1::<f64>::zeros(py, [nseries], false);
    let work = sen_work_estimate(ntime, nseries);

    {
        let mut s_rw = s_arr.readwrite();
        let mut var_rw = var_arr.readwrite();
        let mut tau_rw = tau_arr.readwrite();
        let mut slopes_rw = slopes_arr.readwrite();
        let s_sl = s_rw.as_slice_mut()?;
        let var_sl = var_rw.as_slice_mut()?;
        let tau_sl = tau_rw.as_slice_mut()?;
        let slopes_sl = slopes_rw.as_slice_mut()?;
        maybe_detach(py, work, || {
            rs_partial_stats_sen_batch(
                resp_sl, cov_sl, ntime, nseries, s_sl, var_sl, tau_sl, slopes_sl,
            )
        })
        .map_err(mk_err)?;
    }

    Ok((
        s_arr.unbind(),
        var_arr.unbind(),
        tau_arr.unbind(),
        slopes_arr.unbind(),
    ))
}

fn run_3_out_batch<'py, F>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    op: F,
) -> PyResult<PyF64Triple>
where
    F: FnOnce(
            &[f64],
            usize,
            usize,
            &mut [f64],
            &mut [f64],
            &mut [f64],
        ) -> Result<(), MannKendallError>
        + Send,
{
    let mat = extract_f64_2d_f(py, data, "data")?;
    let (ntime, nseries) = mat.shape();
    let data_sl = mat.as_slice();

    let s_arr = PyArray1::<f64>::zeros(py, [nseries], false);
    let var_arr = PyArray1::<f64>::zeros(py, [nseries], false);
    let slopes_arr = PyArray1::<f64>::zeros(py, [nseries], false);
    let work = sen_work_estimate(ntime, nseries);

    {
        let mut s_rw = s_arr.readwrite();
        let mut var_rw = var_arr.readwrite();
        let mut slopes_rw = slopes_arr.readwrite();
        let s_sl = s_rw.as_slice_mut()?;
        let var_sl = var_rw.as_slice_mut()?;
        let slopes_sl = slopes_rw.as_slice_mut()?;
        maybe_detach(py, work, || {
            op(data_sl, ntime, nseries, s_sl, var_sl, slopes_sl)
        })
        .map_err(mk_err)?;
    }

    Ok((s_arr.unbind(), var_arr.unbind(), slopes_arr.unbind()))
}

#[pyfunction]
fn mk_score_var_sen_batch<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    modified: i32,
) -> PyResult<PyF64Triple> {
    run_3_out_batch(
        py,
        data,
        |data_sl, ntime, nseries, s_sl, var_sl, slopes_sl| {
            rs_mk_score_var_sen_batch(
                data_sl,
                ntime,
                nseries,
                modified != 0,
                s_sl,
                var_sl,
                slopes_sl,
            )
        },
    )
}

#[pyfunction]
fn mk_yue_wang_score_var_sen_batch<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    lag: i32,
) -> PyResult<PyF64Triple> {
    run_3_out_batch(
        py,
        data,
        |data_sl, ntime, nseries, s_sl, var_sl, slopes_sl| {
            rs_mk_yue_wang_score_var_sen_batch(
                data_sl, ntime, nseries, lag, s_sl, var_sl, slopes_sl,
            )
        },
    )
}

#[pyfunction]
fn mk_hamed_rao_score_var_sen_batch<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    interval: f64,
    lag: i32,
) -> PyResult<PyF64Triple> {
    run_3_out_batch(
        py,
        data,
        |data_sl, ntime, nseries, s_sl, var_sl, slopes_sl| {
            rs_mk_hamed_rao_score_var_sen_batch(
                data_sl, ntime, nseries, interval, lag, s_sl, var_sl, slopes_sl,
            )
        },
    )
}

enum ExtractedFloatArray<'py> {
    F64(PyReadonlyArrayDyn<'py, f64>),
    F32(PyReadonlyArrayDyn<'py, f32>),
}

fn borrow_typed_span<'a, 'py, T: numpy::Element>(
    arr: &'a PyReadonlyArrayDyn<'py, T>,
) -> PyResult<(&'a [T], usize, [isize; 3])> {
    let shape = arr.shape();
    let ndim = shape.len();
    if ndim > 3 {
        return Err(PyValueError::new_err("expected array with ndim <= 3"));
    }
    let mut elem_strides = [0isize; 3];
    if shape.contains(&0) {
        return Ok((&[], 0, elem_strides));
    }
    let elem_size = std::mem::size_of::<T>() as isize;
    let byte_strides = arr.strides();
    let mut min_off: isize = 0;
    let mut max_off: isize = 0;
    for i in 0..ndim {
        let bs = byte_strides[i];
        if bs % elem_size != 0 {
            return Err(PyValueError::new_err(
                "array stride is not a multiple of element size",
            ));
        }
        let es = bs / elem_size;
        elem_strides[i] = es;
        let span = isize::try_from(shape[i] - 1)
            .ok()
            .and_then(|n| n.checked_mul(es))
            .ok_or_else(|| PyValueError::new_err("array stride arithmetic overflow"))?;
        if span >= 0 {
            max_off = max_off
                .checked_add(span)
                .ok_or_else(|| PyValueError::new_err("array span arithmetic overflow"))?;
        } else {
            min_off = min_off
                .checked_add(span)
                .ok_or_else(|| PyValueError::new_err("array span arithmetic overflow"))?;
        }
    }
    let offset = usize::try_from(-min_off)
        .map_err(|_| PyValueError::new_err("negative array offset overflow"))?;
    let span_len = (max_off - min_off)
        .checked_add(1)
        .and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| PyValueError::new_err("array span length overflow"))?;
    let data_ptr = arr.data();
    if !(data_ptr as usize).is_multiple_of(std::mem::align_of::<T>()) {
        return Err(PyValueError::new_err("array data pointer is unaligned"));
    }
    // SAFETY:
    // - `arr` holds an active `PyReadonlyArrayDyn` borrow guard for `'a`, preventing concurrent
    //   mutable Rust borrows of this NumPy buffer.
    // - `data_ptr` is aligned to `align_of::<T>()` and every stride is a multiple of `size_of::<T>()`,
    //   so `data_ptr.offset(min_off)` is aligned for `T`.
    // - `min_off..=max_off` is the exact tightest element bounding box of the valid NumPy view.
    let slice = unsafe { std::slice::from_raw_parts(data_ptr.offset(min_off), span_len) };
    Ok((slice, offset, elem_strides))
}

fn extract_float_array<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    expected_ndims: &[usize],
    name: &str,
) -> PyResult<ExtractedFloatArray<'py>> {
    let ndim_err = |ndim: usize| -> PyErr {
        if expected_ndims.len() == 1 {
            PyValueError::new_err(format!(
                "{name} must be a {}D array, got {ndim}D",
                expected_ndims[0]
            ))
        } else {
            PyValueError::new_err(format!("{name} must be a 1D or 2D array, got {ndim}D"))
        }
    };

    if let Ok(untyped) = obj.cast::<PyUntypedArray>() {
        let ndim = untyped.ndim();
        if !expected_ndims.contains(&ndim) {
            return Err(ndim_err(ndim));
        }
        if let Ok(arr64) = obj.extract::<PyReadonlyArrayDyn<'py, f64>>() {
            if borrow_typed_span(&arr64).is_ok() {
                return Ok(ExtractedFloatArray::F64(arr64));
            }
        }
        if let Ok(arr32) = obj.extract::<PyReadonlyArrayDyn<'py, f32>>() {
            if borrow_typed_span(&arr32).is_ok() {
                return Ok(ExtractedFloatArray::F32(arr32));
            }
        }
    }

    let np = py.import("numpy")?;
    let arr_obj = np.call_method1("ascontiguousarray", (obj, np.getattr("float64")?))?;
    let arr = arr_obj
        .extract::<PyReadonlyArrayDyn<'py, f64>>()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a numeric array")))?;
    let ndim = arr.ndim();
    if !expected_ndims.contains(&ndim) {
        return Err(ndim_err(ndim));
    }
    Ok(ExtractedFloatArray::F64(arr))
}

impl<'py> ExtractedFloatArray<'py> {
    fn ndim(&self) -> usize {
        match self {
            Self::F64(arr) => arr.ndim(),
            Self::F32(arr) => arr.ndim(),
        }
    }

    fn as_matrix_2d(&self) -> PyResult<Matrix2D<'_>> {
        match self {
            Self::F64(arr) => {
                let shape = arr.shape();
                let (slice, offset, strides) = borrow_typed_span(arr)?;
                Matrix2D::new(
                    FloatSlice::F64(slice),
                    offset,
                    shape[0],
                    shape[1],
                    strides[0],
                    strides[1],
                )
                .map_err(mk_err)
            }
            Self::F32(arr) => {
                let shape = arr.shape();
                let (slice, offset, strides) = borrow_typed_span(arr)?;
                Matrix2D::new(
                    FloatSlice::F32(slice),
                    offset,
                    shape[0],
                    shape[1],
                    strides[0],
                    strides[1],
                )
                .map_err(mk_err)
            }
        }
    }

    fn as_tensor_3d(&self) -> PyResult<Tensor3D<'_>> {
        match self {
            Self::F64(arr) => {
                let shape = arr.shape();
                let (slice, offset, strides) = borrow_typed_span(arr)?;
                Tensor3D::new(
                    FloatSlice::F64(slice),
                    offset,
                    shape[0],
                    shape[1],
                    shape[2],
                    strides[0],
                    strides[1],
                    strides[2],
                )
                .map_err(mk_err)
            }
            Self::F32(arr) => {
                let shape = arr.shape();
                let (slice, offset, strides) = borrow_typed_span(arr)?;
                Tensor3D::new(
                    FloatSlice::F32(slice),
                    offset,
                    shape[0],
                    shape[1],
                    shape[2],
                    strides[0],
                    strides[1],
                    strides[2],
                )
                .map_err(mk_err)
            }
        }
    }

    fn as_series_1d(&self) -> PyResult<Series1D<'_>> {
        match self {
            Self::F64(arr) => {
                let shape = arr.shape();
                let (slice, offset, strides) = borrow_typed_span(arr)?;
                Series1D::new(FloatSlice::F64(slice), offset, shape[0], strides[0]).map_err(mk_err)
            }
            Self::F32(arr) => {
                let shape = arr.shape();
                let (slice, offset, strides) = borrow_typed_span(arr)?;
                Series1D::new(FloatSlice::F32(slice), offset, shape[0], strides[0]).map_err(mk_err)
            }
        }
    }
}

type MkBatch6Out = (
    Py<PyArray1<f64>>,
    Py<PyArray1<bool>>,
    Py<PyArray1<f64>>,
    Py<PyArray1<f64>>,
    Py<PyArray1<f64>>,
    Py<PyArray1<f64>>,
);

type MkPartial11Out = (
    Py<PyArray1<f64>>,
    Py<PyArray1<bool>>,
    Py<PyArray1<f64>>,
    Py<PyArray1<f64>>,
    Py<PyArray1<f64>>,
    Py<PyArray1<f64>>,
    Py<PyArray1<f64>>,
    Py<PyArray1<f64>>,
    Py<PyArray1<f64>>,
    Py<PyArray1<f64>>,
    Py<PyArray1<f64>>,
);

fn run_mk_v2_6out<'py, F>(
    py: Python<'py>,
    nseries: usize,
    work: usize,
    op: F,
) -> PyResult<MkBatch6Out>
where
    F: FnOnce(MkBatchOutput<'_>) -> Result<(), MannKendallError> + Send,
{
    let trend_arr = PyArray1::<f64>::zeros(py, [nseries], false);
    let h_arr = PyArray1::<bool>::zeros(py, [nseries], false);
    let p_arr = PyArray1::<f64>::zeros(py, [nseries], false);
    let z_arr = PyArray1::<f64>::zeros(py, [nseries], false);
    let tau_arr = PyArray1::<f64>::zeros(py, [nseries], false);
    let se_arr = PyArray1::<f64>::zeros(py, [nseries], false);

    {
        let mut trend_rw = trend_arr.readwrite();
        let mut h_rw = h_arr.readwrite();
        let mut p_rw = p_arr.readwrite();
        let mut z_rw = z_arr.readwrite();
        let mut tau_rw = tau_arr.readwrite();
        let mut se_rw = se_arr.readwrite();

        let out = MkBatchOutput {
            trend: trend_rw.as_slice_mut()?,
            h: h_rw.as_slice_mut()?,
            p: p_rw.as_slice_mut()?,
            z: z_rw.as_slice_mut()?,
            tau: tau_rw.as_slice_mut()?,
            std_error: se_rw.as_slice_mut()?,
        };
        maybe_detach(py, work, || op(out)).map_err(mk_err)?;
    }

    Ok((
        trend_arr.unbind(),
        h_arr.unbind(),
        p_arr.unbind(),
        z_arr.unbind(),
        tau_arr.unbind(),
        se_arr.unbind(),
    ))
}

#[pyfunction]
#[pyo3(signature = (data, test_kind, method_kind, z_crit, period=1, lag=None))]
fn mk_batch_v2<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    test_kind: i32,
    method_kind: i32,
    z_crit: f64,
    period: i32,
    lag: Option<i32>,
) -> PyResult<MkBatch6Out> {
    let extracted = extract_float_array(py, data, &[2], "data")?;
    let mat = extracted.as_matrix_2d()?;
    let work = mk_v2_work_estimate(mat.ntime, mat.nseries, test_kind, method_kind);
    let lag_val = lag.unwrap_or(-1);
    run_mk_v2_6out(py, mat.nseries, work, |out| {
        rs_mk_batch_v2(mat, test_kind, method_kind, z_crit, period, lag_val, out)
    })
}

#[pyfunction]
fn mk_grouped_batch_v2<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    test_kind: i32,
    method_kind: i32,
    z_crit: f64,
) -> PyResult<MkBatch6Out> {
    let extracted = extract_float_array(py, data, &[3], "data")?;
    let tensor = extracted.as_tensor_3d()?;
    let work = mk_grouped_v2_work_estimate(
        tensor.ntime,
        tensor.ngroups,
        tensor.nseries,
        test_kind,
        method_kind,
    );
    run_mk_v2_6out(py, tensor.nseries, work, |out| {
        rs_mk_grouped_batch_v2(tensor, test_kind, method_kind, z_crit, out)
    })
}

#[pyfunction]
fn mk_partial_batch_v2<'py>(
    py: Python<'py>,
    response: &Bound<'py, PyAny>,
    covariate: &Bound<'py, PyAny>,
    method_kind: i32,
    z_crit: f64,
) -> PyResult<MkPartial11Out> {
    let resp_arr = extract_float_array(py, response, &[2], "response")?;
    let cov_arr = extract_float_array(py, covariate, &[1, 2], "covariate")?;

    let resp_mat = resp_arr.as_matrix_2d()?;
    let cov_in = if cov_arr.ndim() == 1 {
        CovariateInput::Shared1D(cov_arr.as_series_1d()?)
    } else {
        CovariateInput::Paired2D(cov_arr.as_matrix_2d()?)
    };

    let nseries = resp_mat.nseries;
    let work = mk_partial_v2_work_estimate(resp_mat.ntime, nseries, method_kind);

    let trend_arr = PyArray1::<f64>::zeros(py, [nseries], false);
    let h_arr = PyArray1::<bool>::zeros(py, [nseries], false);
    let p_arr = PyArray1::<f64>::zeros(py, [nseries], false);
    let z_arr = PyArray1::<f64>::zeros(py, [nseries], false);
    let tau_arr = PyArray1::<f64>::zeros(py, [nseries], false);
    let s_arr = PyArray1::<f64>::zeros(py, [nseries], false);
    let var_s_arr = PyArray1::<f64>::zeros(py, [nseries], false);
    let intercept_arr = PyArray1::<f64>::zeros(py, [nseries], false);
    let se_arr = PyArray1::<f64>::zeros(py, [nseries], false);
    let n_arr = PyArray1::<f64>::zeros(py, [nseries], false);
    let n_dropped_arr = PyArray1::<f64>::zeros(py, [nseries], false);

    {
        let mut trend_rw = trend_arr.readwrite();
        let mut h_rw = h_arr.readwrite();
        let mut p_rw = p_arr.readwrite();
        let mut z_rw = z_arr.readwrite();
        let mut tau_rw = tau_arr.readwrite();
        let mut s_rw = s_arr.readwrite();
        let mut var_s_rw = var_s_arr.readwrite();
        let mut intercept_rw = intercept_arr.readwrite();
        let mut se_rw = se_arr.readwrite();
        let mut n_rw = n_arr.readwrite();
        let mut n_dropped_rw = n_dropped_arr.readwrite();

        let out = PartialBatchOutput {
            trend: trend_rw.as_slice_mut()?,
            h: h_rw.as_slice_mut()?,
            p: p_rw.as_slice_mut()?,
            z: z_rw.as_slice_mut()?,
            tau: tau_rw.as_slice_mut()?,
            s: s_rw.as_slice_mut()?,
            var_s: var_s_rw.as_slice_mut()?,
            intercept: intercept_rw.as_slice_mut()?,
            std_error: se_rw.as_slice_mut()?,
            n: n_rw.as_slice_mut()?,
            n_dropped: n_dropped_rw.as_slice_mut()?,
        };
        maybe_detach(py, work, || {
            rs_mk_partial_batch_v2(resp_mat, cov_in, method_kind, z_crit, out)
        })
        .map_err(mk_err)?;
    }

    Ok((
        trend_arr.unbind(),
        h_arr.unbind(),
        p_arr.unbind(),
        z_arr.unbind(),
        tau_arr.unbind(),
        s_arr.unbind(),
        var_s_arr.unbind(),
        intercept_arr.unbind(),
        se_arr.unbind(),
        n_arr.unbind(),
        n_dropped_arr.unbind(),
    ))
}

/// Register the `mann_kendall` PyO3 submodule and its 9 v1 + 3 v2 batch entry points on `parent`.
pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(parent.py(), "mann_kendall")?;
    m.add_function(wrap_pyfunction!(mk_score_var_batch, &m)?)?;
    m.add_function(wrap_pyfunction!(sen_slope_batch, &m)?)?;
    m.add_function(wrap_pyfunction!(grouped_sen_slope_batch, &m)?)?;
    m.add_function(wrap_pyfunction!(grouped_correlated_stats_batch, &m)?)?;
    m.add_function(wrap_pyfunction!(partial_stats_batch, &m)?)?;
    m.add_function(wrap_pyfunction!(partial_stats_sen_batch, &m)?)?;
    m.add_function(wrap_pyfunction!(mk_score_var_sen_batch, &m)?)?;
    m.add_function(wrap_pyfunction!(mk_yue_wang_score_var_sen_batch, &m)?)?;
    m.add_function(wrap_pyfunction!(mk_hamed_rao_score_var_sen_batch, &m)?)?;
    m.add_function(wrap_pyfunction!(mk_batch_v2, &m)?)?;
    m.add_function(wrap_pyfunction!(mk_grouped_batch_v2, &m)?)?;
    m.add_function(wrap_pyfunction!(mk_partial_batch_v2, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}
