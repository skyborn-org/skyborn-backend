//! PyO3 bindings for `skyborn-gridfill` (legacy Dawson parity + spherical regular/Gaussian/reduced).

use numpy::{
    PyArray1, PyReadonlyArray1, PyReadonlyArray3, PyReadonlyArrayDyn,
    PyReadwriteArray3, PyReadwriteArrayDyn, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use skyborn_gridfill::dawson::{
    poisson_fill_corder as rs_poisson_fill_corder, poisson_fill_grids_strided,
    poisson_fill_slice_inplace_with_const, DawsonOptions,
};
use skyborn_gridfill::reduced::reduced_gaussian_poisson_fill_batch;
use skyborn_gridfill::spherical::{spherical_poisson_fill_batch, SphericalOptions};
use skyborn_gridfill::InitMode;

use crate::maybe_detach;

fn parse_init_mode(
    initialize_zonal: bool,
    initialize_zonal_linear: bool,
    initial_value: f64,
) -> InitMode {
    if initialize_zonal {
        InitMode::ZonalMean
    } else if initialize_zonal_linear {
        InitMode::ZonalLinear
    } else {
        InitMode::Constant(initial_value)
    }
}

/// Exact drop-in replacement for Cython `poisson_fill_grids`:
/// `poisson_fill_grids(grids, masks, relaxc, tolerance, itermax, cyclic, initialize_zonal, initialize_zonal_linear, initial_value)`
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn poisson_fill_grids<'py>(
    py: Python<'py>,
    mut grids: PyReadwriteArray3<'py, f64>,
    masks: PyReadonlyArray3<'py, i32>,
    relaxc: f64,
    tolerance: f64,
    itermax: u32,
    cyclic: i32,
    initialize_zonal: i32,
    initialize_zonal_linear: i32,
    initial_value: f64,
) -> PyResult<(Py<PyArray1<u32>>, Py<PyArray1<f64>>)> {
    let g_shape = grids.shape().to_vec();
    let m_shape = masks.shape().to_vec();
    let (nlat, nlon, ngrid) = (g_shape[0], g_shape[1], g_shape[2]);
    if nlat < 3 || nlon < 3 {
        return Err(PyValueError::new_err(format!(
            "The x and y directions must have at least 3 points, got x: {nlon} and y: {nlat}"
        )));
    }
    if m_shape[0] != nlat || m_shape[1] != nlon || m_shape[2] != ngrid {
        return Err(PyValueError::new_err(format!(
            "The dimensions of the grids and the masks must match, but found ({nlat}, {nlon}, {ngrid}) != ({}, {}, {})",
            m_shape[0], m_shape[1], m_shape[2]
        )));
    }

    let opts = DawsonOptions {
        relaxc,
        tolerance,
        itermax,
        cyclic: cyclic != 0,
        init_mode: parse_init_mode(
            initialize_zonal != 0,
            initialize_zonal_linear != 0,
            initial_value,
        ),
    };

    let item_g = std::mem::size_of::<f64>() as isize;
    let item_m = std::mem::size_of::<i32>() as isize;
    let g_raw_strides = grids.strides().to_vec();
    let m_raw_strides = masks.strides().to_vec();

    let (numiter, resmax) = if grids.is_c_contiguous() && masks.is_c_contiguous() {
        let gs = [
            g_raw_strides[0] / item_g,
            g_raw_strides[1] / item_g,
            g_raw_strides[2] / item_g,
        ];
        let ms = [
            m_raw_strides[0] / item_m,
            m_raw_strides[1] / item_m,
            m_raw_strides[2] / item_m,
        ];
        let g_slice = grids.as_slice_mut()?;
        let m_slice = masks.as_slice()?;
        let work = (ngrid * nlat * nlon) * (itermax.min(100) as usize);
        maybe_detach(py, work, || {
            poisson_fill_grids_strided(
                g_slice,
                gs,
                m_slice,
                ms,
                [nlat, nlon, ngrid],
                &opts,
                initial_value,
            )
        })
        .map_err(PyValueError::new_err)?
    } else {
        // Non-contiguous/strided `grids` (e.g. `rollaxis` view): pack into `(ngrid, nlat, nlon)` planes,
        // solve in parallel without GIL, then write updated missing cells back.
        let plane = nlat * nlon;
        let g_view = grids.as_array();
        let m_view = masks.as_array();
        let mut packed_g = Vec::with_capacity(ngrid * plane);
        let mut packed_m = Vec::with_capacity(ngrid * plane);
        for k in 0..ngrid {
            for i in 0..nlat {
                for j in 0..nlon {
                    packed_g.push(g_view[[i, j, k]]);
                    packed_m.push(m_view[[i, j, k]]);
                }
            }
        }
        let work = (ngrid * plane) * (itermax.min(100) as usize);
        let res = maybe_detach(py, work, || {
            use rayon::prelude::*;
            let mut ni = vec![0_u32; ngrid];
            let mut rm = vec![0.0_f64; ngrid];
            if ngrid >= 2 && ngrid * plane >= skyborn_core::PAR_WORK_THRESHOLD {
                packed_g
                    .par_chunks_mut(plane)
                    .zip(packed_m.par_chunks(plane))
                    .zip(ni.par_iter_mut())
                    .zip(rm.par_iter_mut())
                    .for_each(|(((gp, mp), n_out), r_out)| {
                        let (it, rs) = poisson_fill_slice_inplace_with_const(
                            gp,
                            mp,
                            nlat,
                            nlon,
                            &opts,
                            initial_value,
                        )
                        .expect("validated shape");
                        *n_out = it;
                        *r_out = rs;
                    });
            } else {
                for k in 0..ngrid {
                    let gp = &mut packed_g[k * plane..(k + 1) * plane];
                    let mp = &packed_m[k * plane..(k + 1) * plane];
                    let (it, rs) = poisson_fill_slice_inplace_with_const(
                        gp,
                        mp,
                        nlat,
                        nlon,
                        &opts,
                        initial_value,
                    )
                    .map_err(PyValueError::new_err)?;
                    ni[k] = it;
                    rm[k] = rs;
                }
            }
            Ok::<_, PyErr>((ni, rm))
        })?;
        let mut g_mut = grids.as_array_mut();
        for k in 0..ngrid {
            let base = k * plane;
            for i in 0..nlat {
                for j in 0..nlon {
                    let idx = base + i * nlon + j;
                    if packed_m[idx] != 0 {
                        g_mut[[i, j, k]] = packed_g[idx];
                    }
                }
            }
        }
        res
    };

    Ok((
        PyArray1::from_vec(py, numiter).unbind(),
        PyArray1::from_vec(py, resmax).unbind(),
    ))
}

fn split_leading_spatial(shape: &[usize], op: &str) -> PyResult<(usize, usize, usize)> {
    if shape.len() < 2 {
        return Err(PyValueError::new_err(format!(
            "{op} expects at least 2 dimensions (..., nlat, nlon), got {:?}",
            shape
        )));
    }
    let nlat = shape[shape.len() - 2];
    let nlon = shape[shape.len() - 1];
    let nt: usize = shape[..shape.len() - 2].iter().product();
    Ok((nt, nlat, nlon))
}

/// Zero-copy C-order Dawson Poisson SOR on `(..., nlat, nlon)` float32/float64 grids.
#[pyfunction]
#[pyo3(signature = (grids, masks=None, relaxc=0.6, tolerance=1e-4, itermax=500, cyclic=true, init_mode="zonal_mean", initial_value=0.0))]
#[allow(clippy::too_many_arguments)]
fn poisson_fill_corder<'py>(
    py: Python<'py>,
    grids: &Bound<'py, PyAny>,
    masks: Option<PyReadonlyArrayDyn<'py, i32>>,
    relaxc: f64,
    tolerance: f64,
    itermax: u32,
    cyclic: bool,
    init_mode: &str,
    initial_value: f64,
) -> PyResult<(Py<PyArray1<u32>>, Py<PyArray1<f64>>)> {
    let opts = DawsonOptions {
        relaxc,
        tolerance,
        itermax,
        cyclic,
        init_mode: match init_mode {
            "zonal_mean" | "zonal" => InitMode::ZonalMean,
            "zonal_linear" => InitMode::ZonalLinear,
            "constant" => InitMode::Constant(initial_value),
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown init_mode '{other}', expected 'zonal_mean', 'zonal_linear', or 'constant'"
                )))
            }
        },
    };
    let mask_vec: Option<Vec<i32>> = match masks {
        Some(ref m) => Some(m.as_array().iter().copied().collect()),
        None => None,
    };

    if let Ok(mut g64) = grids.extract::<PyReadwriteArrayDyn<'py, f64>>() {
        let shape = g64.shape().to_vec();
        let (nt, nlat, nlon) = split_leading_spatial(&shape, "poisson_fill_corder")?;
        if let (Some(ref mv), Some(ref m_arr)) = (&mask_vec, &masks) {
            if m_arr.shape() != shape.as_slice() {
                return Err(PyValueError::new_err("grids and masks shapes must match"));
            }
            let _ = mv;
        }
        let g_slice = g64.as_slice_mut()?;
        let m_ref = mask_vec.as_deref();
        let (ni, rm) = maybe_detach(py, nt * nlat * nlon, || {
            rs_poisson_fill_corder(g_slice, m_ref, nt, nlat, nlon, &opts)
        })
        .map_err(PyValueError::new_err)?;
        return Ok((
            PyArray1::from_vec(py, ni).unbind(),
            PyArray1::from_vec(py, rm).unbind(),
        ));
    }

    if let Ok(mut g32) = grids.extract::<PyReadwriteArrayDyn<'py, f32>>() {
        let shape = g32.shape().to_vec();
        let (nt, nlat, nlon) = split_leading_spatial(&shape, "poisson_fill_corder")?;
        if let Some(ref m_arr) = masks {
            if m_arr.shape() != shape.as_slice() {
                return Err(PyValueError::new_err("grids and masks shapes must match"));
            }
        }
        let g_slice = g32.as_slice_mut()?;
        let m_ref = mask_vec.as_deref();
        let (ni, rm) = maybe_detach(py, nt * nlat * nlon, || {
            rs_poisson_fill_corder(g_slice, m_ref, nt, nlat, nlon, &opts)
        })
        .map_err(PyValueError::new_err)?;
        return Ok((
            PyArray1::from_vec(py, ni).unbind(),
            PyArray1::from_vec(py, rm).unbind(),
        ));
    }

    Err(PyValueError::new_err(
        "poisson_fill_corder expects C-contiguous float32 or float64 writable NumPy array",
    ))
}

/// Spherical-metric conservative Poisson SOR on regular (including poles) or full Gaussian grids
/// `(..., nlat, nlon)` (float32 or float64, C-contiguous).
#[pyfunction]
#[pyo3(signature = (grids, colat_rad, masks=None, omega=None, tolerance=1e-5, itermax=1000, init_mode="zonal_mean", initial_value=0.0))]
#[allow(clippy::too_many_arguments)]
fn spherical_poisson_fill<'py>(
    py: Python<'py>,
    grids: &Bound<'py, PyAny>,
    colat_rad: PyReadonlyArray1<'py, f64>,
    masks: Option<PyReadonlyArrayDyn<'py, i32>>,
    omega: Option<f64>,
    tolerance: f64,
    itermax: u32,
    init_mode: &str,
    initial_value: f64,
) -> PyResult<(Py<PyArray1<u32>>, Py<PyArray1<f64>>)> {
    let colat = colat_rad.as_slice()?;
    let opts = SphericalOptions {
        omega,
        tolerance,
        itermax,
        init_mode: match init_mode {
            "zonal_mean" | "zonal" => InitMode::ZonalMean,
            "zonal_linear" => InitMode::ZonalLinear,
            "constant" => InitMode::Constant(initial_value),
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown init_mode '{other}'"
                )))
            }
        },
    };
    let mask_vec: Option<Vec<i32>> = masks.as_ref().map(|m| m.as_array().iter().copied().collect());

    if let Ok(mut g64) = grids.extract::<PyReadwriteArrayDyn<'py, f64>>() {
        let shape = g64.shape().to_vec();
        let (nt, nlat, nlon) = split_leading_spatial(&shape, "spherical_poisson_fill")?;
        if let Some(ref m_arr) = masks {
            if m_arr.shape() != shape.as_slice() {
                return Err(PyValueError::new_err("grids and masks shapes must match"));
            }
        }
        let g_slice = g64.as_slice_mut()?;
        let m_ref = mask_vec.as_deref();
        let (ni, rm) = maybe_detach(py, nt * nlat * nlon, || {
            spherical_poisson_fill_batch(g_slice, m_ref, nt, nlat, nlon, colat, &opts)
        })
        .map_err(PyValueError::new_err)?;
        return Ok((
            PyArray1::from_vec(py, ni).unbind(),
            PyArray1::from_vec(py, rm).unbind(),
        ));
    }

    if let Ok(mut g32) = grids.extract::<PyReadwriteArrayDyn<'py, f32>>() {
        let shape = g32.shape().to_vec();
        let (nt, nlat, nlon) = split_leading_spatial(&shape, "spherical_poisson_fill")?;
        if let Some(ref m_arr) = masks {
            if m_arr.shape() != shape.as_slice() {
                return Err(PyValueError::new_err("grids and masks shapes must match"));
            }
        }
        let g_slice = g32.as_slice_mut()?;
        let m_ref = mask_vec.as_deref();
        let (ni, rm) = maybe_detach(py, nt * nlat * nlon, || {
            spherical_poisson_fill_batch(g_slice, m_ref, nt, nlat, nlon, colat, &opts)
        })
        .map_err(PyValueError::new_err)?;
        return Ok((
            PyArray1::from_vec(py, ni).unbind(),
            PyArray1::from_vec(py, rm).unbind(),
        ));
    }

    Err(PyValueError::new_err(
        "spherical_poisson_fill expects C-contiguous float32 or float64 writable NumPy array",
    ))
}

/// Spherical-metric conservative Poisson SOR on packed reduced Gaussian grids `(..., sum(pl))`
/// (float32 or float64, C-contiguous).
#[pyfunction]
#[pyo3(signature = (grids, pl, colat_rad, masks=None, omega=None, tolerance=1e-5, itermax=1000, init_mode="zonal_mean", initial_value=0.0))]
#[allow(clippy::too_many_arguments)]
fn reduced_gaussian_poisson_fill<'py>(
    py: Python<'py>,
    grids: &Bound<'py, PyAny>,
    pl: PyReadonlyArray1<'py, i64>,
    colat_rad: PyReadonlyArray1<'py, f64>,
    masks: Option<PyReadonlyArrayDyn<'py, i32>>,
    omega: Option<f64>,
    tolerance: f64,
    itermax: u32,
    init_mode: &str,
    initial_value: f64,
) -> PyResult<(Py<PyArray1<u32>>, Py<PyArray1<f64>>)> {
    let pl_vec: Vec<usize> = pl
        .as_slice()?
        .iter()
        .map(|&v| usize::try_from(v).map_err(|_| PyValueError::new_err("pl entries must be >= 0")))
        .collect::<PyResult<Vec<_>>>()?;
    let npoints: usize = pl_vec.iter().sum();
    let colat = colat_rad.as_slice()?;
    let opts = SphericalOptions {
        omega,
        tolerance,
        itermax,
        init_mode: match init_mode {
            "zonal_mean" | "zonal" => InitMode::ZonalMean,
            "zonal_linear" => InitMode::ZonalLinear,
            "constant" => InitMode::Constant(initial_value),
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown init_mode '{other}'"
                )))
            }
        },
    };
    let mask_vec: Option<Vec<i32>> = masks.as_ref().map(|m| m.as_array().iter().copied().collect());

    let extract_nt = |shape: &[usize]| -> PyResult<usize> {
        if shape.is_empty() || shape[shape.len() - 1] != npoints {
            return Err(PyValueError::new_err(format!(
                "reduced_gaussian_poisson_fill expects trailing dimension {npoints}, got {:?}",
                shape
            )));
        }
        Ok(shape[..shape.len() - 1].iter().product())
    };

    if let Ok(mut g64) = grids.extract::<PyReadwriteArrayDyn<'py, f64>>() {
        let shape = g64.shape().to_vec();
        let nt = extract_nt(&shape)?;
        if let Some(ref m_arr) = masks {
            if m_arr.shape() != shape.as_slice() {
                return Err(PyValueError::new_err("grids and masks shapes must match"));
            }
        }
        let g_slice = g64.as_slice_mut()?;
        let m_ref = mask_vec.as_deref();
        let (ni, rm) = maybe_detach(py, nt * npoints, || {
            reduced_gaussian_poisson_fill_batch(g_slice, m_ref, nt, &pl_vec, colat, &opts)
        })
        .map_err(PyValueError::new_err)?;
        return Ok((
            PyArray1::from_vec(py, ni).unbind(),
            PyArray1::from_vec(py, rm).unbind(),
        ));
    }

    if let Ok(mut g32) = grids.extract::<PyReadwriteArrayDyn<'py, f32>>() {
        let shape = g32.shape().to_vec();
        let nt = extract_nt(&shape)?;
        if let Some(ref m_arr) = masks {
            if m_arr.shape() != shape.as_slice() {
                return Err(PyValueError::new_err("grids and masks shapes must match"));
            }
        }
        let g_slice = g32.as_slice_mut()?;
        let m_ref = mask_vec.as_deref();
        let (ni, rm) = maybe_detach(py, nt * npoints, || {
            reduced_gaussian_poisson_fill_batch(g_slice, m_ref, nt, &pl_vec, colat, &opts)
        })
        .map_err(PyValueError::new_err)?;
        return Ok((
            PyArray1::from_vec(py, ni).unbind(),
            PyArray1::from_vec(py, rm).unbind(),
        ));
    }

    Err(PyValueError::new_err(
        "reduced_gaussian_poisson_fill expects C-contiguous float32 or float64 writable NumPy array",
    ))
}

pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(parent.py(), "gridfill")?;
    m.add_function(wrap_pyfunction!(poisson_fill_grids, &m)?)?;
    m.add_function(wrap_pyfunction!(poisson_fill_corder, &m)?)?;
    m.add_function(wrap_pyfunction!(spherical_poisson_fill, &m)?)?;
    m.add_function(wrap_pyfunction!(reduced_gaussian_poisson_fill, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}
