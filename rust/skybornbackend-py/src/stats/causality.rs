//! PyO3 bindings for `skyborn-stats::causality` (100% parity with `causality_core_module.c`).

use std::mem::MaybeUninit;

use numpy::{
    PyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use skyborn_stats::causality::{
    ar1_filter_batch_c_to_f_uninit, ar1_filter_batch_f_uninit, liang_batch_c_uninit,
    liang_batch_f_uninit, liang_single as rs_liang_single, CausalityError,
};

use crate::maybe_detach;

#[inline]
unsafe fn raw_uninit_mut<'a, T: numpy::Element, D: numpy::ndarray::Dimension>(
    arr: &'a Bound<'_, PyArray<T, D>>,
    len: usize,
) -> &'a mut [MaybeUninit<T>] {
    if len == 0 {
        &mut []
    } else {
        std::slice::from_raw_parts_mut(arr.data() as *mut MaybeUninit<T>, len)
    }
}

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
    let s1_owned;
    let s1 = if let Ok(sl) = y1.as_slice() {
        sl
    } else {
        s1_owned = y1.as_array().iter().copied().collect::<Vec<f64>>();
        &s1_owned
    };
    let s2_owned;
    let s2 = if let Ok(sl) = y2.as_slice() {
        sl
    } else {
        s2_owned = y2.as_array().iter().copied().collect::<Vec<f64>>();
        &s2_owned
    };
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

fn pack_c_rows_2d(arr: &numpy::ndarray::ArrayView2<'_, f64>) -> Vec<f64> {
    let (nm, nsim) = (arr.shape()[0], arr.shape()[1]);
    let mut out = Vec::with_capacity(nm * nsim);
    for row in 0..nm {
        for col in 0..nsim {
            out.push(arr[[row, col]]);
        }
    }
    out
}

fn pack_f_cols_2d(arr: &numpy::ndarray::ArrayView2<'_, f64>) -> Vec<f64> {
    let (nm, nsim) = (arr.shape()[0], arr.shape()[1]);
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
    let npt_u = npt as usize;
    let py_t21 = unsafe { PyArray1::<f64>::new(py, [nsim], false) };
    let py_tau21 = unsafe { PyArray1::<f64>::new(py, [nsim], false) };
    let t21_uninit = unsafe { raw_uninit_mut(&py_t21, nsim) };
    let tau21_uninit = unsafe { raw_uninit_mut(&py_tau21, nsim) };

    let res = match (v1.as_slice(), v2.as_slice()) {
        (Some(s1), Some(s2)) => maybe_detach(py, nm * nsim, || {
            liang_batch_c_uninit(s1, s2, nm, nsim, npt_u, t21_uninit, tau21_uninit)
        }),
        _ => match (v1.t().as_slice(), v2.t().as_slice()) {
            (Some(s1), Some(s2)) => maybe_detach(py, nm * nsim, || {
                liang_batch_f_uninit(s1, s2, nm, nsim, npt_u, t21_uninit, tau21_uninit)
            }),
            (Some(s1), None) => {
                let p2 = pack_f_cols_2d(&v2);
                maybe_detach(py, nm * nsim, || {
                    liang_batch_f_uninit(s1, &p2, nm, nsim, npt_u, t21_uninit, tau21_uninit)
                })
            }
            (None, Some(s2)) => {
                let p1 = pack_f_cols_2d(&v1);
                maybe_detach(py, nm * nsim, || {
                    liang_batch_f_uninit(&p1, s2, nm, nsim, npt_u, t21_uninit, tau21_uninit)
                })
            }
            (None, None) => {
                let p1_owned;
                let s1 = if let Some(s) = v1.as_slice() {
                    s
                } else {
                    p1_owned = pack_c_rows_2d(&v1);
                    &p1_owned
                };
                let p2_owned;
                let s2 = if let Some(s) = v2.as_slice() {
                    s
                } else {
                    p2_owned = pack_c_rows_2d(&v2);
                    &p2_owned
                };
                maybe_detach(py, nm * nsim, || {
                    liang_batch_c_uninit(s1, s2, nm, nsim, npt_u, t21_uninit, tau21_uninit)
                })
            }
        },
    };

    res.map_err(|e| causality_err_to_py(e, "Liang batch kernel"))?;
    Ok((py_t21.unbind(), py_tau21.unbind()))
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
    let total_out = nout_u * nsim;
    let py_out = unsafe { PyArray2::<f64>::new(py, [nout_u, nsim], true) };
    let out_uninit = unsafe { raw_uninit_mut(&py_out, total_out) };

    let res = if let Some(f_sl) = v.t().as_slice() {
        maybe_detach(py, nnoise * nsim, || {
            ar1_filter_batch_f_uninit(f_sl, nnoise, nsim, nout_u, burnin, g, out_uninit)
        })
    } else if let Some(c_sl) = v.as_slice() {
        maybe_detach(py, nnoise * nsim, || {
            ar1_filter_batch_c_to_f_uninit(c_sl, nnoise, nsim, nout_u, burnin, g, out_uninit)
        })
    } else {
        let p = pack_c_rows_2d(&v);
        maybe_detach(py, nnoise * nsim, || {
            ar1_filter_batch_c_to_f_uninit(&p, nnoise, nsim, nout_u, burnin, g, out_uninit)
        })
    };

    res.map_err(|e| causality_err_to_py(e, "AR(1) filter kernel"))?;
    Ok(py_out.unbind())
}

pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(parent.py(), "causality")?;
    m.add_function(wrap_pyfunction!(liang_single, &m)?)?;
    m.add_function(wrap_pyfunction!(liang_batch, &m)?)?;
    m.add_function(wrap_pyfunction!(ar1_filter_batch, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}
