//! PyO3 bindings for `skyborn-stats::lanczos` (parity with `_lanczos_core_module.c` + batch fast path).

use numpy::{
    ndarray::ShapeBuilder, PyArray1, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArray3,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use skyborn_stats::lanczos::{
    apply_filter_1d as rs_apply_1d, apply_filter_1d_batch as rs_apply_1d_batch,
    apply_filter_1d_periodic as rs_apply_1d_periodic, apply_filter_2d_f, apply_filter_3d_f,
    compute_lanczos_weights as rs_weights, LanczosError,
};

use crate::maybe_detach;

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
    })?;
    Ok((PyArray1::from_vec(py, w).unbind(), 0))
}

#[pyfunction]
fn apply_filter_1d<'py>(
    py: Python<'py>,
    data: PyReadonlyArray1<'py, f64>,
    weights: PyReadonlyArray1<'py, f64>,
) -> PyResult<Py<PyArray1<f64>>> {
    let d = data.as_slice()?;
    let w = weights.as_slice()?;
    let mut out = vec![0.0_f64; d.len()];
    maybe_detach(py, d.len() * w.len(), || rs_apply_1d(d, w, &mut out));
    Ok(PyArray1::from_vec(py, out).unbind())
}

#[pyfunction]
fn apply_filter_1d_periodic<'py>(
    py: Python<'py>,
    data: PyReadonlyArray1<'py, f64>,
    weights: PyReadonlyArray1<'py, f64>,
) -> PyResult<Py<PyArray1<f64>>> {
    let d = data.as_slice()?;
    let w = weights.as_slice()?;
    let mut out = vec![0.0_f64; d.len()];
    maybe_detach(py, d.len() * w.len(), || {
        rs_apply_1d_periodic(d, w, &mut out)
    });
    Ok(PyArray1::from_vec(py, out).unbind())
}

/// Batched C-order `(nseries, n)` 1D convolution across independent series using `rayon`.
#[pyfunction]
#[pyo3(signature = (data, weights, periodic=false))]
fn apply_filter_1d_batch<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f64>,
    weights: PyReadonlyArray1<'py, f64>,
    periodic: bool,
) -> PyResult<Py<PyArray2<f64>>> {
    let view = data.as_array();
    let (nseries, n) = (view.shape()[0], view.shape()[1]);
    let d_contig = view.as_standard_layout();
    let d_slice = d_contig.as_slice().expect("standard layout");
    let w = weights.as_slice()?;
    let mut out = vec![0.0_f64; nseries * n];
    maybe_detach(py, nseries * n * w.len(), || {
        rs_apply_1d_batch(d_slice, nseries, n, w, periodic, &mut out);
    });
    let nd_arr = numpy::ndarray::Array2::from_shape_vec((nseries, n), out)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(PyArray2::from_owned_array(py, nd_arr).unbind())
}

#[pyfunction]
fn apply_filter_2d<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f64>,
    weights_y: PyReadonlyArray1<'py, f64>,
    weights_x: PyReadonlyArray1<'py, f64>,
) -> PyResult<Py<PyArray2<f64>>> {
    let v = data.as_array();
    let (ny, nx) = (v.shape()[0], v.shape()[1]);
    let wy = weights_y.as_slice()?;
    let wx = weights_x.as_slice()?;
    let mut out = vec![0.0_f64; ny * nx];

    if let Some(f_sl) = v.t().as_slice() {
        maybe_detach(py, ny * nx, || apply_filter_2d_f(f_sl, ny, nx, wy, wx, &mut out));
    } else {
        let mut packed = Vec::with_capacity(ny * nx);
        for j in 0..nx {
            for i in 0..ny {
                packed.push(v[[i, j]]);
            }
        }
        maybe_detach(py, ny * nx, || {
            apply_filter_2d_f(&packed, ny, nx, wy, wx, &mut out)
        });
    }

    let nd_arr = numpy::ndarray::Array2::from_shape_vec((ny, nx).f(), out)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(PyArray2::from_owned_array(py, nd_arr).unbind())
}

#[pyfunction]
fn apply_filter_3d<'py>(
    py: Python<'py>,
    data: PyReadonlyArray3<'py, f64>,
    weights_z: PyReadonlyArray1<'py, f64>,
    weights_y: PyReadonlyArray1<'py, f64>,
    weights_x: PyReadonlyArray1<'py, f64>,
) -> PyResult<Py<PyArray3<f64>>> {
    let v = data.as_array();
    let (nz, ny, nx) = (v.shape()[0], v.shape()[1], v.shape()[2]);
    let wz = weights_z.as_slice()?;
    let wy = weights_y.as_slice()?;
    let wx = weights_x.as_slice()?;
    let mut out = vec![0.0_f64; nz * ny * nx];

    if let Some(f_sl) = v.permuted_axes([2, 1, 0]).as_slice() {
        maybe_detach(py, nz * ny * nx, || {
            apply_filter_3d_f(f_sl, nz, ny, nx, wz, wy, wx, &mut out)
        });
    } else {
        let mut packed = Vec::with_capacity(nz * ny * nx);
        for j in 0..nx {
            for i in 0..ny {
                for k in 0..nz {
                    packed.push(v[[k, i, j]]);
                }
            }
        }
        maybe_detach(py, nz * ny * nx, || {
            apply_filter_3d_f(&packed, nz, ny, nx, wz, wy, wx, &mut out)
        });
    }

    let nd_arr = numpy::ndarray::Array3::from_shape_vec((nz, ny, nx).f(), out)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(PyArray3::from_owned_array(py, nd_arr).unbind())
}

pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(parent.py(), "lanczos")?;
    m.add_function(wrap_pyfunction!(compute_lanczos_weights, &m)?)?;
    m.add_function(wrap_pyfunction!(apply_filter_1d, &m)?)?;
    m.add_function(wrap_pyfunction!(apply_filter_1d_periodic, &m)?)?;
    m.add_function(wrap_pyfunction!(apply_filter_1d_batch, &m)?)?;
    m.add_function(wrap_pyfunction!(apply_filter_2d, &m)?)?;
    m.add_function(wrap_pyfunction!(apply_filter_3d, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}
