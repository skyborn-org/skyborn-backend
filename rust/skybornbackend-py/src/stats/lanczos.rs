//! PyO3 bindings for `skyborn-stats::lanczos` (parity with `_lanczos_core_module.c` + batch fast path).

use numpy::{
    PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArray3,
};
use pyo3::exceptions::{PyMemoryError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use skyborn_stats::lanczos::{
    apply_filter_1d_batch_skipna_uninit as rs_apply_1d_batch_skipna_uninit,
    apply_filter_1d_batch_uninit as rs_apply_1d_batch_uninit,
    apply_filter_1d_periodic_uninit as rs_apply_1d_periodic_uninit,
    apply_filter_1d_uninit as rs_apply_1d_uninit, apply_filter_2d_c_uninit,
    apply_filter_2d_f_uninit, apply_filter_3d_c_uninit, apply_filter_3d_f_uninit,
    compute_lanczos_weights as rs_weights, LanczosBoundary, LanczosError, MAX_LANCZOS_WINDOW,
};

use crate::array_utils::{
    checked_mul_dims, checked_mul_dims3, ptr_uninit_mut, try_vec_with_capacity_py,
};
use crate::{borrow_1d_slice, maybe_detach};

#[pyfunction]
fn compute_lanczos_weights<'py>(
    py: Python<'py>,
    cutoff_freq: f64,
    nwt: isize,
    pass_type: i32,
) -> PyResult<(Py<PyArray1<f64>>, i32)> {
    if nwt < 3 {
        return Err(PyValueError::new_err("window size must be >= 3"));
    }
    let w = rs_weights(cutoff_freq, nwt as usize, pass_type).map_err(|e| match e {
        LanczosError::WindowTooSmall => PyValueError::new_err("window size must be >= 3"),
        LanczosError::WindowEven => PyValueError::new_err("window size must be odd"),
        LanczosError::CutoffOutOfRange => PyValueError::new_err("cutoff_freq must be in (0, 0.5)"),
        LanczosError::WeightNormFailed => PyRuntimeError::new_err("weight normalization failed"),
        LanczosError::InvalidPassType => {
            PyValueError::new_err("pass_type must be 1 (low) or 2 (high)")
        }
        LanczosError::WindowTooLarge => {
            PyValueError::new_err(format!("window size must be <= {MAX_LANCZOS_WINDOW}"))
        }
        LanczosError::AllocationFailed => {
            PyMemoryError::new_err("failed to allocate Lanczos weights buffer")
        }
    })?;
    Ok((PyArray1::from_vec(py, w).unbind(), 0))
}

#[pyfunction]
fn apply_filter_1d<'py>(
    py: Python<'py>,
    data: PyReadonlyArray1<'py, f64>,
    weights: PyReadonlyArray1<'py, f64>,
) -> PyResult<Py<PyArray1<f64>>> {
    let wlen = weights.as_array().len();
    if wlen == 0 {
        return Err(PyValueError::new_err("weights must be non-empty"));
    }
    if wlen % 2 == 0 {
        return Err(PyValueError::new_err("weights must have odd length"));
    }
    let d = borrow_1d_slice(&data)?;
    let w = borrow_1d_slice(&weights)?;
    let n = d.len();
    // SAFETY: `py_out` is uniquely owned with `n` elements initialized by `rs_apply_1d_uninit`.
    let (py_out, out_uninit) = unsafe {
        let out = PyArray1::<f64>::new(py, [n], false);
        let u = ptr_uninit_mut(out.data(), n);
        (out, u)
    };
    maybe_detach(py, n.saturating_mul(w.len()), || {
        rs_apply_1d_uninit(&d, &w, out_uninit)
    });
    Ok(py_out.unbind())
}

#[pyfunction]
fn apply_filter_1d_periodic<'py>(
    py: Python<'py>,
    data: PyReadonlyArray1<'py, f64>,
    weights: PyReadonlyArray1<'py, f64>,
) -> PyResult<Py<PyArray1<f64>>> {
    let wlen = weights.as_array().len();
    if wlen == 0 {
        return Err(PyValueError::new_err("weights must be non-empty"));
    }
    if wlen % 2 == 0 {
        return Err(PyValueError::new_err("weights must have odd length"));
    }
    let d = borrow_1d_slice(&data)?;
    let w = borrow_1d_slice(&weights)?;
    let n = d.len();
    // SAFETY: `py_out` is uniquely owned with `n` elements initialized by `rs_apply_1d_periodic_uninit`.
    let (py_out, out_uninit) = unsafe {
        let out = PyArray1::<f64>::new(py, [n], false);
        let u = ptr_uninit_mut(out.data(), n);
        (out, u)
    };
    maybe_detach(py, n.saturating_mul(w.len()), || {
        rs_apply_1d_periodic_uninit(&d, &w, out_uninit)
    });
    Ok(py_out.unbind())
}

/// Batched C-order `(nseries, n)` 1D convolution across independent series.
#[pyfunction]
#[pyo3(signature = (data, weights, periodic=false))]
fn apply_filter_1d_batch<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f64>,
    weights: PyReadonlyArray1<'py, f64>,
    periodic: bool,
) -> PyResult<Py<PyArray2<f64>>> {
    let wlen = weights.as_array().len();
    if wlen == 0 {
        return Err(PyValueError::new_err("weights must be non-empty"));
    }
    if wlen % 2 == 0 {
        return Err(PyValueError::new_err("weights must have odd length"));
    }
    let view = data.as_array();
    let (nseries, n) = (view.shape()[0], view.shape()[1]);
    let w = borrow_1d_slice(&weights)?;
    let total = checked_mul_dims(nseries, n, "apply_filter_1d_batch")?;
    let packed_owned;
    let d_slice: &[f64] = if let Some(s) = view.as_slice() {
        s
    } else {
        let mut packed = try_vec_with_capacity_py(total, "apply_filter_1d_batch")?;
        for row in 0..nseries {
            for col in 0..n {
                packed.push(view[[row, col]]);
            }
        }
        packed_owned = packed;
        &packed_owned
    };
    // SAFETY: `py_out` is uniquely owned with `total` elements initialized by `rs_apply_1d_batch_uninit`.
    let (py_out, out_uninit) = unsafe {
        let out = PyArray2::<f64>::new(py, [nseries, n], false);
        let u = ptr_uninit_mut(out.data(), total);
        (out, u)
    };
    maybe_detach(py, total.saturating_mul(w.len()), || {
        rs_apply_1d_batch_uninit(d_slice, nseries, n, &w, periodic, out_uninit);
    });
    Ok(py_out.unbind())
}

/// Batched C-order `(nseries, n)` NaN-aware 1D convolution across independent series.
#[pyfunction]
#[pyo3(signature = (data, weights, boundary="reflect", fill_value=f64::NAN, min_periods=1))]
fn apply_filter_1d_batch_skipna<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f64>,
    weights: PyReadonlyArray1<'py, f64>,
    boundary: &str,
    fill_value: f64,
    min_periods: isize,
) -> PyResult<Py<PyArray2<f64>>> {
    let wlen = weights.as_array().len();
    if wlen == 0 {
        return Err(PyValueError::new_err("weights must be non-empty"));
    }
    if wlen % 2 == 0 {
        return Err(PyValueError::new_err("weights must have odd length"));
    }
    if min_periods < 1 {
        return Err(PyValueError::new_err("min_periods must be >= 1"));
    }
    let boundary_mode = match boundary {
        "reflect" => LanczosBoundary::Reflect,
        "periodic" => LanczosBoundary::Periodic,
        "constant" => LanczosBoundary::Constant,
        _ => {
            return Err(PyValueError::new_err(format!(
                "Unknown boundary mode {boundary:?}. Valid options are: 'reflect', 'periodic', 'constant'."
            )));
        }
    };
    let min_periods_usize = min_periods as usize;
    let view = data.as_array();
    let (nseries, n) = (view.shape()[0], view.shape()[1]);
    let w = borrow_1d_slice(&weights)?;
    let total = checked_mul_dims(nseries, n, "apply_filter_1d_batch_skipna")?;
    let packed_owned;
    let d_slice: &[f64] = if let Some(s) = view.as_slice() {
        s
    } else {
        let mut packed = try_vec_with_capacity_py(total, "apply_filter_1d_batch_skipna")?;
        for row in 0..nseries {
            for col in 0..n {
                packed.push(view[[row, col]]);
            }
        }
        packed_owned = packed;
        &packed_owned
    };
    // SAFETY: `py_out` is uniquely owned with `total` elements initialized by `rs_apply_1d_batch_skipna_uninit`.
    let (py_out, out_uninit) = unsafe {
        let out = PyArray2::<f64>::new(py, [nseries, n], false);
        let u = ptr_uninit_mut(out.data(), total);
        (out, u)
    };
    maybe_detach(py, total.saturating_mul(w.len()), || {
        rs_apply_1d_batch_skipna_uninit(
            d_slice,
            nseries,
            n,
            &w,
            boundary_mode,
            fill_value,
            min_periods_usize,
            out_uninit,
        );
    });
    Ok(py_out.unbind())
}

#[pyfunction]
fn apply_filter_2d<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f64>,
    weights_y: PyReadonlyArray1<'py, f64>,
    weights_x: PyReadonlyArray1<'py, f64>,
) -> PyResult<Py<PyArray2<f64>>> {
    if weights_y.as_array().is_empty() || weights_x.as_array().is_empty() {
        return Err(PyValueError::new_err(
            "weights_y and weights_x must be non-empty",
        ));
    }
    let v = data.as_array();
    let (ny, nx) = (v.shape()[0], v.shape()[1]);
    let wy = borrow_1d_slice(&weights_y)?;
    let wx = borrow_1d_slice(&weights_x)?;
    let total = checked_mul_dims(ny, nx, "apply_filter_2d")?;
    let work = total.saturating_mul(wy.len().saturating_add(wx.len()));

    if let Some(c_sl) = v.as_slice() {
        // SAFETY: `py_out` is uniquely owned with `total` elements initialized by `apply_filter_2d_c_uninit`.
        let (py_out, out_uninit) = unsafe {
            let out = PyArray2::<f64>::new(py, [ny, nx], false);
            let u = ptr_uninit_mut(out.data(), total);
            (out, u)
        };
        maybe_detach(py, work, || {
            apply_filter_2d_c_uninit(c_sl, ny, nx, &wy, &wx, out_uninit)
        });
        Ok(py_out.unbind())
    } else if let Some(f_sl) = v.t().as_slice() {
        // SAFETY: `py_out` is uniquely owned with `total` elements initialized by `apply_filter_2d_f_uninit`.
        let (py_out, out_uninit) = unsafe {
            let out = PyArray2::<f64>::new(py, [ny, nx], true);
            let u = ptr_uninit_mut(out.data(), total);
            (out, u)
        };
        maybe_detach(py, work, || {
            apply_filter_2d_f_uninit(f_sl, ny, nx, &wy, &wx, out_uninit)
        });
        Ok(py_out.unbind())
    } else {
        let mut packed = try_vec_with_capacity_py(total, "apply_filter_2d")?;
        for i in 0..ny {
            for j in 0..nx {
                packed.push(v[[i, j]]);
            }
        }
        // SAFETY: `py_out` is uniquely owned with `total` elements initialized by `apply_filter_2d_c_uninit`.
        let (py_out, out_uninit) = unsafe {
            let out = PyArray2::<f64>::new(py, [ny, nx], false);
            let u = ptr_uninit_mut(out.data(), total);
            (out, u)
        };
        maybe_detach(py, work, || {
            apply_filter_2d_c_uninit(&packed, ny, nx, &wy, &wx, out_uninit)
        });
        Ok(py_out.unbind())
    }
}

#[pyfunction]
fn apply_filter_3d<'py>(
    py: Python<'py>,
    data: PyReadonlyArray3<'py, f64>,
    weights_z: PyReadonlyArray1<'py, f64>,
    weights_y: PyReadonlyArray1<'py, f64>,
    weights_x: PyReadonlyArray1<'py, f64>,
) -> PyResult<Py<PyArray3<f64>>> {
    if weights_z.as_array().is_empty()
        || weights_y.as_array().is_empty()
        || weights_x.as_array().is_empty()
    {
        return Err(PyValueError::new_err(
            "weights_z, weights_y, and weights_x must be non-empty",
        ));
    }
    let v = data.as_array();
    let (nz, ny, nx) = (v.shape()[0], v.shape()[1], v.shape()[2]);
    let wz = borrow_1d_slice(&weights_z)?;
    let wy = borrow_1d_slice(&weights_y)?;
    let wx = borrow_1d_slice(&weights_x)?;
    let total = checked_mul_dims3(nz, ny, nx, "apply_filter_3d")?;
    let work = total.saturating_mul(wz.len().saturating_add(wy.len()).saturating_add(wx.len()));

    if let Some(c_sl) = v.as_slice() {
        // SAFETY: `py_out` is uniquely owned with `total` elements initialized by `apply_filter_3d_c_uninit`.
        let (py_out, out_uninit) = unsafe {
            let out = PyArray3::<f64>::new(py, [nz, ny, nx], false);
            let u = ptr_uninit_mut(out.data(), total);
            (out, u)
        };
        maybe_detach(py, work, || {
            apply_filter_3d_c_uninit(c_sl, nz, ny, nx, &wz, &wy, &wx, out_uninit)
        });
        Ok(py_out.unbind())
    } else if let Some(f_sl) = v.permuted_axes([2, 1, 0]).as_slice() {
        // SAFETY: `py_out` is uniquely owned with `total` elements initialized by `apply_filter_3d_f_uninit`.
        let (py_out, out_uninit) = unsafe {
            let out = PyArray3::<f64>::new(py, [nz, ny, nx], true);
            let u = ptr_uninit_mut(out.data(), total);
            (out, u)
        };
        maybe_detach(py, work, || {
            apply_filter_3d_f_uninit(f_sl, nz, ny, nx, &wz, &wy, &wx, out_uninit)
        });
        Ok(py_out.unbind())
    } else {
        let mut packed = try_vec_with_capacity_py(total, "apply_filter_3d")?;
        for k in 0..nz {
            for i in 0..ny {
                for j in 0..nx {
                    packed.push(v[[k, i, j]]);
                }
            }
        }
        // SAFETY: `py_out` is uniquely owned with `total` elements initialized by `apply_filter_3d_c_uninit`.
        let (py_out, out_uninit) = unsafe {
            let out = PyArray3::<f64>::new(py, [nz, ny, nx], false);
            let u = ptr_uninit_mut(out.data(), total);
            (out, u)
        };
        maybe_detach(py, work, || {
            apply_filter_3d_c_uninit(&packed, nz, ny, nx, &wz, &wy, &wx, out_uninit)
        });
        Ok(py_out.unbind())
    }
}

pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(parent.py(), "lanczos")?;
    m.add_function(wrap_pyfunction!(compute_lanczos_weights, &m)?)?;
    m.add_function(wrap_pyfunction!(apply_filter_1d, &m)?)?;
    m.add_function(wrap_pyfunction!(apply_filter_1d_periodic, &m)?)?;
    m.add_function(wrap_pyfunction!(apply_filter_1d_batch, &m)?)?;
    m.add_function(wrap_pyfunction!(apply_filter_1d_batch_skipna, &m)?)?;
    m.add_function(wrap_pyfunction!(apply_filter_2d, &m)?)?;
    m.add_function(wrap_pyfunction!(apply_filter_3d, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}
