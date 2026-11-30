//! PyO3 bindings for `skyborn-stats::mann_kendall` (1:1 parity with `mann_kendall_core_module.c`).

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray2, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use skyborn_stats::mann_kendall::{
    compute_grouped_slope_count, grouped_correlated_stats_batch as rs_grouped_correlated_stats_batch,
    grouped_sen_slope_batch as rs_grouped_sen_slope_batch,
    mk_hamed_rao_score_var_sen_batch as rs_mk_hamed_rao_score_var_sen_batch,
    mk_score_var_batch as rs_mk_score_var_batch,
    mk_score_var_sen_batch as rs_mk_score_var_sen_batch,
    mk_yue_wang_score_var_sen_batch as rs_mk_yue_wang_score_var_sen_batch,
    partial_stats_batch as rs_partial_stats_batch,
    partial_stats_sen_batch as rs_partial_stats_sen_batch, sen_slope_batch as rs_sen_slope_batch,
    MannKendallError,
};

use crate::maybe_detach;

fn mk_err(err: MannKendallError) -> PyErr {
    PyValueError::new_err(err.message())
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
            Self::Borrowed { arr, .. } => arr
                .as_array()
                .reversed_axes()
                .to_slice()
                .expect("validated F-contiguous"),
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

#[inline]
fn sen_work_estimate(ntime: usize, nseries: usize) -> usize {
    nseries.saturating_mul(ntime).saturating_mul(ntime.min(512)) / 2
}

#[pyfunction]
fn mk_score_var_batch<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    modified: i32,
) -> PyResult<(Py<PyArray1<f64>>, Py<PyArray1<f64>>)> {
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
fn sen_slope_batch<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
) -> PyResult<Py<PyArray1<f64>>> {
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
) -> PyResult<(Py<PyArray1<f64>>, Py<PyArray1<f64>>, f64)> {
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
) -> PyResult<(Py<PyArray1<f64>>, Py<PyArray1<f64>>, Py<PyArray1<f64>>)> {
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
) -> PyResult<(
    Py<PyArray1<f64>>,
    Py<PyArray1<f64>>,
    Py<PyArray1<f64>>,
    Py<PyArray1<f64>>,
)> {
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
) -> PyResult<(Py<PyArray1<f64>>, Py<PyArray1<f64>>, Py<PyArray1<f64>>)>
where
    F: FnOnce(&[f64], usize, usize, &mut [f64], &mut [f64], &mut [f64]) -> Result<(), MannKendallError>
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
        maybe_detach(py, work, || op(data_sl, ntime, nseries, s_sl, var_sl, slopes_sl))
            .map_err(mk_err)?;
    }

    Ok((s_arr.unbind(), var_arr.unbind(), slopes_arr.unbind()))
}

#[pyfunction]
fn mk_score_var_sen_batch<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    modified: i32,
) -> PyResult<(Py<PyArray1<f64>>, Py<PyArray1<f64>>, Py<PyArray1<f64>>)> {
    run_3_out_batch(py, data, |data_sl, ntime, nseries, s_sl, var_sl, slopes_sl| {
        rs_mk_score_var_sen_batch(
            data_sl,
            ntime,
            nseries,
            modified != 0,
            s_sl,
            var_sl,
            slopes_sl,
        )
    })
}

#[pyfunction]
fn mk_yue_wang_score_var_sen_batch<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    lag: i32,
) -> PyResult<(Py<PyArray1<f64>>, Py<PyArray1<f64>>, Py<PyArray1<f64>>)> {
    run_3_out_batch(py, data, |data_sl, ntime, nseries, s_sl, var_sl, slopes_sl| {
        rs_mk_yue_wang_score_var_sen_batch(data_sl, ntime, nseries, lag, s_sl, var_sl, slopes_sl)
    })
}

#[pyfunction]
fn mk_hamed_rao_score_var_sen_batch<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    interval: f64,
    lag: i32,
) -> PyResult<(Py<PyArray1<f64>>, Py<PyArray1<f64>>, Py<PyArray1<f64>>)> {
    run_3_out_batch(py, data, |data_sl, ntime, nseries, s_sl, var_sl, slopes_sl| {
        rs_mk_hamed_rao_score_var_sen_batch(
            data_sl, ntime, nseries, interval, lag, s_sl, var_sl, slopes_sl,
        )
    })
}

/// Register the `mann_kendall` PyO3 submodule and its 9 batch entry points on `parent`.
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
    parent.add_submodule(&m)?;
    Ok(())
}
