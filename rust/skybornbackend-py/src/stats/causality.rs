//! PyO3 bindings for `skyborn-stats::causality` (100% parity with `causality_core_module.c`).

use numpy::{
    ndarray::ShapeBuilder, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use skyborn_stats::causality::{
    ar1_filter_batch_cols, liang_batch_cols, liang_single as rs_liang_single, CausalityError,
};

use crate::maybe_detach;

fn causality_err_to_py(err: CausalityError, _ctx: &str) -> PyErr {
    PyValueError::new_err(err.message())
}

#[pyfunction]
fn liang_single<'py>(
    py: Python<'py>,
    y1: PyReadonlyArray1<'py, f64>,
    y2: PyReadonlyArray1<'py, f64>,
    npt: i32,
) -> PyResult<(f64, f64, f64, f64, f64)> {
    let s1 = y1.as_slice()?;
    let s2 = y2.as_slice()?;
    if s1.len() != s2.len() {
        return Err(PyValueError::new_err("Liang inputs must share a length"));
    }
    if npt < 1 {
        return Err(causality_err_to_py(
            CausalityError::TooShort,
            "Liang information-flow kernel",
        ));
    }
    let res = maybe_detach(py, s1.len(), || rs_liang_single(s1, s2, npt as usize))
        .map_err(|e| causality_err_to_py(e, "Liang information-flow kernel"))?;
    Ok((res.t21, res.tau21, res.z, res.dh1_star, res.dh1_noise))
}

/// Pack a 2D array into contiguous `(nm, nsim)` columns without failing on C/strided views.
fn pack_f_cols_2d(arr: &numpy::ndarray::ArrayView2<'_, f64>) -> Vec<f64> {
    let (nm, nsim) = (arr.shape()[0], arr.shape()[1]);
    if let Some(sl) = arr.t().as_slice() {
        return sl.to_vec();
    }
    let mut out = Vec::with_capacity(nm * nsim);
    for col in 0..nsim {
        for row in 0..nm {
            out.push(arr[[row, col]]);
        }
    }
    out
}

#[pyfunction]
fn liang_batch<'py>(
    py: Python<'py>,
    y1: PyReadonlyArray2<'py, f64>,
    y2: PyReadonlyArray2<'py, f64>,
    npt: i32,
) -> PyResult<(Py<PyArray1<f64>>, Py<PyArray1<f64>>)> {
    let v1 = y1.as_array();
    let v2 = y2.as_array();
    if v1.shape() != v2.shape() {
        return Err(PyValueError::new_err(
            "Liang batch inputs must share a shape",
        ));
    }
    if npt < 1 {
        return Err(causality_err_to_py(
            CausalityError::TooShort,
            "Liang batch kernel",
        ));
    }
    let (nm, nsim) = (v1.shape()[0], v1.shape()[1]);
    let (t21, tau21) = if let (Some(s1), Some(s2)) = (v1.t().as_slice(), v2.t().as_slice()) {
        maybe_detach(py, nm * nsim, || {
            liang_batch_cols(s1, s2, nm, nsim, npt as usize)
        })
    } else {
        let p1 = pack_f_cols_2d(&v1);
        let p2 = pack_f_cols_2d(&v2);
        maybe_detach(py, nm * nsim, || {
            liang_batch_cols(&p1, &p2, nm, nsim, npt as usize)
        })
    }
    .map_err(|e| causality_err_to_py(e, "Liang batch kernel"))?;

    Ok((
        PyArray1::from_vec(py, t21).unbind(),
        PyArray1::from_vec(py, tau21).unbind(),
    ))
}

#[pyfunction]
fn ar1_filter_batch<'py>(
    py: Python<'py>,
    innovations: PyReadonlyArray2<'py, f64>,
    g: f64,
    nout: i32,
) -> PyResult<Py<PyArray2<f64>>> {
    let v = innovations.as_array();
    let (nnoise, nsim) = (v.shape()[0], v.shape()[1]);
    let burnin = 50usize;
    if nout < 1 || nsim < 1 || nnoise < burnin + (nout as usize) {
        return Err(causality_err_to_py(
            CausalityError::InvalidAr1Dims,
            "AR(1) filter kernel",
        ));
    }
    let nout_u = nout as usize;
    let out_cols = if let Some(s) = v.t().as_slice() {
        maybe_detach(py, nnoise * nsim, || {
            ar1_filter_batch_cols(s, nnoise, nsim, nout_u, burnin, g)
        })
    } else {
        let p = pack_f_cols_2d(&v);
        maybe_detach(py, nnoise * nsim, || {
            ar1_filter_batch_cols(&p, nnoise, nsim, nout_u, burnin, g)
        })
    }
    .map_err(|e| causality_err_to_py(e, "AR(1) filter kernel"))?;

    // Return Fortran-contiguous (nout, nsim) array matching legacy C extension.
    let nd_arr = numpy::ndarray::Array2::from_shape_vec((nout_u, nsim).f(), out_cols)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(PyArray2::from_owned_array(py, nd_arr).unbind())
}

pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(parent.py(), "causality")?;
    m.add_function(wrap_pyfunction!(liang_single, &m)?)?;
    m.add_function(wrap_pyfunction!(liang_batch, &m)?)?;
    m.add_function(wrap_pyfunction!(ar1_filter_batch, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}
