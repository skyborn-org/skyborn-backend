//! PyO3 bindings for `skyborn-thermo::srh` (100% parity with `srh_core_module.c`).

use numpy::{PyArray2, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use skyborn_thermo::srh::{
    srh_grid_with_order as rs_srh_grid_with_order, srh_profile as rs_srh_profile,
};

use super::common::extract_f64_3d;
use crate::array_utils::{extract_f64_1d, ptr_uninit_mut};
use crate::maybe_detach;

type SrhGridOut = (Py<PyArray2<f64>>, Py<PyArray2<f64>>, Py<PyArray2<f64>>);

/// Compute `(positive, negative, total)` storm-relative helicity for one profile.
#[pyfunction]
#[pyo3(signature = (height, u, v, depth, bottom=0.0, storm_u=0.0, storm_v=0.0))]
#[allow(clippy::too_many_arguments)]
fn srh_profile<'py>(
    py: Python<'py>,
    height: &Bound<'py, PyAny>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    depth: f64,
    bottom: f64,
    storm_u: f64,
    storm_v: f64,
) -> PyResult<(f64, f64, f64)> {
    const NDIM_ERR: &str = "height, u, and v must be 1D arrays";
    let h = extract_f64_1d(py, height, NDIM_ERR)?;
    let ua = extract_f64_1d(py, u, NDIM_ERR)?;
    let va = extract_f64_1d(py, v, NDIM_ERR)?;

    let h_s = h.as_slice();
    let u_s = ua.as_slice();
    let v_s = va.as_slice();
    let nlev = h_s.len();
    if u_s.len() != nlev || v_s.len() != nlev {
        return Err(PyValueError::new_err(
            "height, u, and v must share a length",
        ));
    }

    let res = maybe_detach(py, nlev, || {
        rs_srh_profile(h_s, u_s, v_s, depth, bottom, storm_u, storm_v)
    })
    .map_err(PyValueError::new_err)?;
    Ok((res.pos, res.neg, res.total))
}

/// Compute storm-relative helicity for a 3D grid of profiles.
#[pyfunction]
#[pyo3(signature = (height, u, v, depth, bottom=0.0, storm_u=0.0, storm_v=0.0))]
#[allow(clippy::too_many_arguments)]
fn srh_grid<'py>(
    py: Python<'py>,
    height: &Bound<'py, PyAny>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    depth: f64,
    bottom: f64,
    storm_u: f64,
    storm_v: f64,
) -> PyResult<SrhGridOut> {
    const NDIM_ERR: &str = "height, u, and v must be 3D arrays";
    let h = extract_f64_3d(py, height, NDIM_ERR, true)?;
    let ua = extract_f64_3d(py, u, NDIM_ERR, false)?;
    let va = extract_f64_3d(py, v, NDIM_ERR, false)?;

    let hs = h.shape();
    if ua.shape() != hs || va.shape() != hs {
        return Err(PyValueError::new_err("height, u, and v must share a shape"));
    }
    let (nlev, nlat, nlon) = (hs[0], hs[1], hs[2]);
    let ncols = nlat
        .checked_mul(nlon)
        .ok_or_else(|| PyValueError::new_err("grid dimensions overflow"))?;
    let total = nlev
        .checked_mul(ncols)
        .ok_or_else(|| PyValueError::new_err("grid dimensions overflow"))?;

    let c_order_out = ua.is_c_order() && va.is_c_order();
    let h_1d = h.as_broadcast_1d();
    let h_g = h.as_grid_input();
    let u_g = ua.as_grid_input();
    let v_g = va.as_grid_input();

    // SAFETY: All three arrays are uniquely owned `(nlat, nlon)` buffers initialized below.
    let (pos_arr, neg_arr, tot_arr) = unsafe {
        (
            PyArray2::<f64>::new(py, [nlat, nlon], !c_order_out),
            PyArray2::<f64>::new(py, [nlat, nlon], !c_order_out),
            PyArray2::<f64>::new(py, [nlat, nlon], !c_order_out),
        )
    };

    // SAFETY: `pos_raw`, `neg_raw`, `tot_raw` are disjoint `ncols` buffers initialized by `rs_srh_grid_with_order`.
    unsafe {
        let pos_raw = ptr_uninit_mut(pos_arr.data(), ncols);
        let neg_raw = ptr_uninit_mut(neg_arr.data(), ncols);
        let tot_raw = ptr_uninit_mut(tot_arr.data(), ncols);
        maybe_detach(py, total, || {
            rs_srh_grid_with_order(
                nlev,
                nlat,
                nlon,
                h_1d,
                h_g,
                u_g,
                v_g,
                depth,
                bottom,
                storm_u,
                storm_v,
                c_order_out,
                pos_raw,
                neg_raw,
                tot_raw,
            )
        })
        .map_err(PyValueError::new_err)?;
    }

    Ok((pos_arr.unbind(), neg_arr.unbind(), tot_arr.unbind()))
}

/// Register the `srh` PyO3 submodule onto `_backend_rs`.
pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(parent.py(), "srh")?;
    m.add_function(wrap_pyfunction!(srh_profile, &m)?)?;
    m.add_function(wrap_pyfunction!(srh_grid, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}
