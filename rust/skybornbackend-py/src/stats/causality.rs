//! PyO3 bindings for `skyborn-stats::causality` (100% parity with `causality_core_module.c`).

use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use skyborn_stats::causality::{
    ar1_filter_batch_c_to_f_uninit, ar1_filter_batch_f_uninit, liang_batch_c_uninit,
    liang_batch_f_uninit, liang_single as rs_liang_single, CausalityError,
};

use crate::array_utils::{checked_mul_dims, ptr_uninit_mut, try_vec_with_capacity_py};
use crate::{borrow_1d_slice, maybe_detach};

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
    let s1 = borrow_1d_slice(&y1)?;
    let s2 = borrow_1d_slice(&y2)?;
    if s1.len() != s2.len() {
        return Err(PyValueError::new_err("Liang inputs must share a length"));
    }
    if npt < 1 {
        return Err(causality_err_to_py(
            CausalityError::TooShort,
            "Liang information-flow kernel",
        ));
    }
    let res = maybe_detach(py, s1.len(), || rs_liang_single(&s1, &s2, npt as usize))
        .map_err(|e| causality_err_to_py(e, "Liang information-flow kernel"))?;
    Ok((res.t21, res.tau21, res.z, res.dh1_star, res.dh1_noise))
}

fn pack_c_rows_2d(arr: &numpy::ndarray::ArrayView2<'_, f64>) -> PyResult<Vec<f64>> {
    let (nm, nsim) = (arr.shape()[0], arr.shape()[1]);
    let total = checked_mul_dims(nm, nsim, "causality pack_c_rows_2d")?;
    let mut out = try_vec_with_capacity_py(total, "causality pack_c_rows_2d")?;
    for row in 0..nm {
        for col in 0..nsim {
            out.push(arr[[row, col]]);
        }
    }
    Ok(out)
}

fn pack_f_cols_2d(arr: &numpy::ndarray::ArrayView2<'_, f64>) -> PyResult<Vec<f64>> {
    let (nm, nsim) = (arr.shape()[0], arr.shape()[1]);
    let total = checked_mul_dims(nm, nsim, "causality pack_f_cols_2d")?;
    let mut out = try_vec_with_capacity_py(total, "causality pack_f_cols_2d")?;
    for col in 0..nsim {
        for row in 0..nm {
            out.push(arr[[row, col]]);
        }
    }
    Ok(out)
}

type PyF64Pair = (Py<PyArray1<f64>>, Py<PyArray1<f64>>);

#[pyfunction]
fn liang_batch<'py>(
    py: Python<'py>,
    y1: PyReadonlyArray2<'py, f64>,
    y2: PyReadonlyArray2<'py, f64>,
    npt: i32,
) -> PyResult<PyF64Pair> {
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
    let work = nm.saturating_mul(nsim);

    enum LiangInputs<'a> {
        C(&'a [f64], &'a [f64]),
        COwned(Option<Vec<f64>>, Option<Vec<f64>>),
        F(&'a [f64], &'a [f64]),
        FOwned1(Vec<f64>, &'a [f64]),
        FOwned2(&'a [f64], Vec<f64>),
    }

    let v1_t = v1.t();
    let v2_t = v2.t();
    let inputs = match (v1.as_slice(), v2.as_slice()) {
        (Some(s1), Some(s2)) => LiangInputs::C(s1, s2),
        _ => match (v1_t.as_slice(), v2_t.as_slice()) {
            (Some(s1), Some(s2)) => LiangInputs::F(s1, s2),
            (Some(s1), None) => LiangInputs::FOwned2(s1, pack_f_cols_2d(&v2)?),
            (None, Some(s2)) => LiangInputs::FOwned1(pack_f_cols_2d(&v1)?, s2),
            (None, None) => {
                let p1 = if v1.as_slice().is_some() {
                    None
                } else {
                    Some(pack_c_rows_2d(&v1)?)
                };
                let p2 = if v2.as_slice().is_some() {
                    None
                } else {
                    Some(pack_c_rows_2d(&v2)?)
                };
                LiangInputs::COwned(p1, p2)
            }
        },
    };

    // SAFETY: `py_t21` and `py_tau21` are freshly allocated arrays of length `nsim`,
    // initialized by `liang_batch_*_uninit` below before returning.
    let (py_t21, py_tau21, t21_uninit, tau21_uninit) = unsafe {
        let t21 = PyArray1::<f64>::new(py, [nsim], false);
        let tau21 = PyArray1::<f64>::new(py, [nsim], false);
        let t21_u = ptr_uninit_mut(t21.data(), nsim);
        let tau21_u = ptr_uninit_mut(tau21.data(), nsim);
        (t21, tau21, t21_u, tau21_u)
    };

    let res = match &inputs {
        LiangInputs::C(s1, s2) => maybe_detach(py, work, || {
            liang_batch_c_uninit(s1, s2, nm, nsim, npt_u, t21_uninit, tau21_uninit)
        }),
        LiangInputs::COwned(p1, p2) => {
            let s1 = p1.as_deref().or_else(|| v1.as_slice()).unwrap_or(&[]);
            let s2 = p2.as_deref().or_else(|| v2.as_slice()).unwrap_or(&[]);
            maybe_detach(py, work, || {
                liang_batch_c_uninit(s1, s2, nm, nsim, npt_u, t21_uninit, tau21_uninit)
            })
        }
        LiangInputs::F(s1, s2) => maybe_detach(py, work, || {
            liang_batch_f_uninit(s1, s2, nm, nsim, npt_u, t21_uninit, tau21_uninit)
        }),
        LiangInputs::FOwned1(p1, s2) => maybe_detach(py, work, || {
            liang_batch_f_uninit(p1, s2, nm, nsim, npt_u, t21_uninit, tau21_uninit)
        }),
        LiangInputs::FOwned2(s1, p2) => maybe_detach(py, work, || {
            liang_batch_f_uninit(s1, p2, nm, nsim, npt_u, t21_uninit, tau21_uninit)
        }),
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
    let total_out = checked_mul_dims(nout_u, nsim, "ar1_filter_batch")?;
    let work = nnoise.saturating_mul(nsim);

    let packed_c = if v.t().as_slice().is_some() || v.as_slice().is_some() {
        None
    } else {
        Some(pack_c_rows_2d(&v)?)
    };

    // SAFETY: `py_out` is a freshly allocated F-order array of `total_out` elements,
    // initialized by `ar1_filter_batch_*_uninit` below before returning.
    let (py_out, out_uninit) = unsafe {
        let out = PyArray2::<f64>::new(py, [nout_u, nsim], true);
        let out_u = ptr_uninit_mut(out.data(), total_out);
        (out, out_u)
    };

    let res = if let Some(f_sl) = v.t().as_slice() {
        maybe_detach(py, work, || {
            ar1_filter_batch_f_uninit(f_sl, nnoise, nsim, nout_u, burnin, g, out_uninit)
        })
    } else if let Some(c_sl) = v.as_slice() {
        maybe_detach(py, work, || {
            ar1_filter_batch_c_to_f_uninit(c_sl, nnoise, nsim, nout_u, burnin, g, out_uninit)
        })
    } else {
        let p = packed_c.as_deref().unwrap_or(&[]);
        maybe_detach(py, work, || {
            ar1_filter_batch_c_to_f_uninit(p, nnoise, nsim, nout_u, burnin, g, out_uninit)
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
