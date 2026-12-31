//! PyO3 bindings for `skyborn-thermo::dcape` (100% parity with `dcape_core_module.c`).

use numpy::{PyArray2, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use skyborn_thermo::dcape::{
    dcape_grid_with_order as rs_dcape_grid_with_order, dcape_profile as rs_dcape_profile,
};

use super::common::extract_f64_3d;
use crate::array_utils::{extract_f64_1d, ptr_uninit_mut};
use crate::maybe_detach;

/// Compute DCAPE for a single profile.
#[pyfunction]
#[pyo3(signature = (pressure, temperature, dewpoint))]
fn dcape_profile<'py>(
    py: Python<'py>,
    pressure: &Bound<'py, PyAny>,
    temperature: &Bound<'py, PyAny>,
    dewpoint: &Bound<'py, PyAny>,
) -> PyResult<f64> {
    const NDIM_ERR: &str = "pressure, temperature, and dewpoint must be 1D arrays";
    let p = extract_f64_1d(py, pressure, NDIM_ERR)?;
    let t = extract_f64_1d(py, temperature, NDIM_ERR)?;
    let td = extract_f64_1d(py, dewpoint, NDIM_ERR)?;

    let p_s = p.as_slice();
    let t_s = t.as_slice();
    let td_s = td.as_slice();
    let nlev = p_s.len();
    if t_s.len() != nlev || td_s.len() != nlev {
        return Err(PyValueError::new_err(
            "pressure, temperature, and dewpoint must share a length",
        ));
    }

    maybe_detach(py, nlev, || rs_dcape_profile(p_s, t_s, td_s)).map_err(PyValueError::new_err)
}

/// Compute DCAPE for a 3D grid of profiles.
#[pyfunction]
#[pyo3(signature = (pressure, temperature, dewpoint))]
fn dcape_grid<'py>(
    py: Python<'py>,
    pressure: &Bound<'py, PyAny>,
    temperature: &Bound<'py, PyAny>,
    dewpoint: &Bound<'py, PyAny>,
) -> PyResult<Py<PyArray2<f64>>> {
    const NDIM_ERR: &str = "pressure, temperature, and dewpoint must be 3D arrays";
    let p = extract_f64_3d(py, pressure, NDIM_ERR, true)?;
    let t = extract_f64_3d(py, temperature, NDIM_ERR, false)?;
    let td = extract_f64_3d(py, dewpoint, NDIM_ERR, false)?;

    let ps = p.shape();
    if t.shape() != ps || td.shape() != ps {
        return Err(PyValueError::new_err(
            "pressure, temperature, and dewpoint must share a shape",
        ));
    }
    let (nlev, nlat, nlon) = (ps[0], ps[1], ps[2]);
    let ncols = nlat
        .checked_mul(nlon)
        .ok_or_else(|| PyValueError::new_err("grid dimensions overflow"))?;
    let total = nlev
        .checked_mul(ncols)
        .ok_or_else(|| PyValueError::new_err("grid dimensions overflow"))?;

    let c_order_out = t.is_c_order() && td.is_c_order();
    let p_1d = p.as_broadcast_1d();
    let p_g = p.as_grid_input();
    let t_g = t.as_grid_input();
    let td_g = td.as_grid_input();

    // SAFETY: `out_arr` is uniquely owned with `ncols` elements initialized by `rs_dcape_grid_with_order`.
    let out_arr = unsafe { PyArray2::<f64>::new(py, [nlat, nlon], !c_order_out) };
    // SAFETY: `out_raw` is a disjoint slice of `ncols` slots filled before returning.
    unsafe {
        let out_raw = ptr_uninit_mut(out_arr.data(), ncols);
        maybe_detach(py, total, || {
            rs_dcape_grid_with_order(nlev, nlat, nlon, p_1d, p_g, t_g, td_g, c_order_out, out_raw)
        })
        .map_err(PyValueError::new_err)?;
    }

    Ok(out_arr.unbind())
}

/// Register the `dcape` PyO3 submodule onto `_backend_rs`.
pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(parent.py(), "dcape")?;
    m.add_function(wrap_pyfunction!(dcape_profile, &m)?)?;
    m.add_function(wrap_pyfunction!(dcape_grid, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}
