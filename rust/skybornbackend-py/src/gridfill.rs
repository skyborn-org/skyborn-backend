//! PyO3 bindings for `skyborn-gridfill` (planar 5-point Poisson SOR + spherical regular/Gaussian/reduced,
//! layered PDE methods, 3D Cartesian vector wind, and reusable plans).

use std::borrow::Cow;

use numpy::{
    PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3,
    PyReadonlyArrayDyn, PyReadwriteArray3, PyReadwriteArrayDyn, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use skyborn_gridfill::poisson::{
    poisson_fill_corder as rs_poisson_fill_corder, poisson_fill_grids_strided,
    poisson_fill_slice_inplace_with_const, PoissonOptions,
};
use skyborn_gridfill::reduced::{
    reduced_gaussian_fill_batch, reduced_gaussian_fill_uv_batch, ReducedGridFillPlan,
};
use skyborn_gridfill::spherical::{
    spherical_fill_batch, spherical_fill_uv_batch, SphericalGridFillPlan,
};
use skyborn_gridfill::{
    FillMethod, GridFillInfo, GridFillOptions, InitMode, MaxIterSpec, ToleranceSpec,
    PAR_WORK_THRESHOLD,
};

use crate::{detach_with_workers, maybe_detach};

const DEFAULT_SCREENED_LENGTH_RAD: f64 = 2_000_000.0 / 6_371_220.0;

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

fn parse_init_mode_str(init_mode: &str, initial_value: f64) -> PyResult<InitMode> {
    match init_mode {
        "zonal_mean" | "zonal" => Ok(InitMode::ZonalMean),
        "zonal_linear" => Ok(InitMode::ZonalLinear),
        "constant" => Ok(InitMode::Constant(initial_value)),
        other => Err(PyValueError::new_err(format!(
            "unknown init_mode '{other}', expected 'zonal_mean', 'zonal_linear', or 'constant'"
        ))),
    }
}

fn parse_method(
    method: &str,
    length_scale_rad: Option<f64>,
    blend_alpha: f64,
    blend_length_rad: f64,
) -> PyResult<FillMethod> {
    let m = match method {
        "harmonic" | "laplace" => FillMethod::Harmonic,
        "biharmonic" => FillMethod::Biharmonic,
        "blend" => FillMethod::Blend {
            alpha: blend_alpha,
            length_scale_rad: blend_length_rad,
        },
        "screened" | "helmholtz" => FillMethod::Screened {
            length_scale_rad: length_scale_rad.unwrap_or(DEFAULT_SCREENED_LENGTH_RAD),
        },
        other => {
            return Err(PyValueError::new_err(format!(
            "unknown method '{other}', expected 'harmonic', 'biharmonic', 'blend', or 'screened'"
        )))
        }
    };
    m.validate().map_err(PyValueError::new_err)?;
    Ok(m)
}

fn parse_tol(
    tol: Option<&Bound<'_, PyAny>>,
    legacy_tolerance: Option<f64>,
) -> PyResult<ToleranceSpec> {
    if let Some(obj) = tol {
        if !obj.is_none() {
            if let Ok(s) = obj.extract::<String>() {
                if s == "auto" {
                    return Ok(ToleranceSpec::Auto);
                }
                return Err(PyValueError::new_err(format!(
                    "unknown tol string '{s}', expected 'auto' or float"
                )));
            }
            if let Ok(v) = obj.extract::<f64>() {
                if !v.is_finite() || v <= 0.0 {
                    return Err(PyValueError::new_err(format!(
                        "tol must be finite and > 0, got {v}"
                    )));
                }
                return Ok(ToleranceSpec::Relative(v));
            }
            return Err(PyValueError::new_err(
                "tol must be 'auto', a positive float, or None",
            ));
        }
    }
    match legacy_tolerance {
        Some(t) => {
            if !t.is_finite() || t < 0.0 {
                return Err(PyValueError::new_err(format!(
                    "tolerance must be finite and >= 0, got {t}"
                )));
            }
            Ok(ToleranceSpec::Absolute(t))
        }
        None => Ok(ToleranceSpec::Auto),
    }
}

fn parse_max_iter(
    max_iter: Option<&Bound<'_, PyAny>>,
    legacy_itermax: Option<u32>,
) -> PyResult<MaxIterSpec> {
    if let Some(obj) = max_iter {
        if !obj.is_none() {
            if let Ok(s) = obj.extract::<String>() {
                if s == "auto" {
                    return Ok(MaxIterSpec::Auto);
                }
                return Err(PyValueError::new_err(format!(
                    "unknown max_iter string '{s}', expected 'auto' or non-negative int"
                )));
            }
            if let Ok(n) = obj.extract::<u32>() {
                return Ok(MaxIterSpec::Fixed(n));
            }
            return Err(PyValueError::new_err(
                "max_iter must be 'auto', a non-negative integer, or None",
            ));
        }
    }
    Ok(legacy_itermax.map_or(MaxIterSpec::Auto, MaxIterSpec::Fixed))
}

#[allow(clippy::too_many_arguments)]
fn build_gridfill_options(
    method: &str,
    init_mode: &str,
    initial_value: f64,
    tol: Option<&Bound<'_, PyAny>>,
    legacy_tolerance: Option<f64>,
    max_iter: Option<&Bound<'_, PyAny>>,
    legacy_itermax: Option<u32>,
    omega: Option<f64>,
    length_scale_rad: Option<f64>,
    blend_alpha: f64,
    blend_length_rad: f64,
) -> PyResult<GridFillOptions> {
    if let Some(om) = omega {
        if !om.is_finite() || om <= 0.0 || om >= 2.0 {
            return Err(PyValueError::new_err(format!(
                "relaxation parameter omega must lie in (0, 2), got {om}"
            )));
        }
    }
    Ok(GridFillOptions {
        method: parse_method(method, length_scale_rad, blend_alpha, blend_length_rad)?,
        init_mode: parse_init_mode_str(init_mode, initial_value)?,
        tol: parse_tol(tol, legacy_tolerance)?,
        max_iter: parse_max_iter(max_iter, legacy_itermax)?,
        omega,
    })
}

fn iter_estimate(max_iter: MaxIterSpec) -> usize {
    match max_iter {
        MaxIterSpec::Auto => 100,
        MaxIterSpec::Fixed(n) => (n.min(100)) as usize,
    }
}

fn borrow_1d_f64<'py>(arr: &'py PyReadonlyArray1<'py, f64>) -> PyResult<Cow<'py, [f64]>> {
    if arr.is_c_contiguous() {
        Ok(Cow::Borrowed(arr.as_slice()?))
    } else {
        Ok(Cow::Owned(arr.as_array().iter().copied().collect()))
    }
}

fn borrow_mask_dyn<'py>(
    masks: &'py Option<PyReadonlyArrayDyn<'py, i32>>,
    g_shape: &[usize],
    trailing_ndim: usize,
) -> PyResult<Option<Cow<'py, [i32]>>> {
    let Some(ref m_arr) = masks else {
        return Ok(None);
    };
    let m_shape = m_arr.shape();
    let tail_shape = &g_shape[g_shape.len() - trailing_ndim..];
    if m_shape != g_shape && m_shape != tail_shape {
        return Err(PyValueError::new_err(format!(
            "grids and masks shapes must match (or mask may match trailing {:?}), got {:?} vs {:?}",
            tail_shape, g_shape, m_shape
        )));
    }
    if m_arr.is_c_contiguous() {
        Ok(Some(Cow::Borrowed(m_arr.as_slice()?)))
    } else {
        Ok(Some(Cow::Owned(m_arr.as_array().iter().copied().collect())))
    }
}

fn info_to_pydict<'py>(py: Python<'py>, info: &GridFillInfo) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("converged", info.converged)?;
    d.set_item("n_iter", info.n_iter)?;
    d.set_item("rel_residual", info.rel_residual)?;
    d.set_item("abs_residual", info.abs_residual)?;
    d.set_item("est_error", info.est_error)?;
    d.set_item("gap_radius", info.gap_radius)?;
    d.set_item("omega_used", info.omega_used)?;
    d.set_item("n_missing", info.n_missing)?;
    Ok(d.unbind())
}

fn return_fill_result(
    py: Python<'_>,
    infos: Vec<GridFillInfo>,
    return_info: bool,
    tol: ToleranceSpec,
) -> PyResult<Py<PyAny>> {
    if return_info {
        let mut dicts = Vec::with_capacity(infos.len());
        for info in &infos {
            dicts.push(info_to_pydict(py, info)?);
        }
        let list = PyList::new(py, dicts)?;
        return Ok(list.into_any().unbind());
    }
    let is_abs = matches!(tol, ToleranceSpec::Absolute(_));
    let ni: Vec<u32> = infos.iter().map(|i| i.n_iter).collect();
    let rm: Vec<f64> = infos
        .iter()
        .map(|i| {
            if is_abs {
                i.abs_residual
            } else {
                i.rel_residual
            }
        })
        .collect();
    let tup = PyTuple::new(
        py,
        [
            PyArray1::from_vec(py, ni).into_any(),
            PyArray1::from_vec(py, rm).into_any(),
        ],
    )?;
    Ok(tup.into_any().unbind())
}

type GridfillStatsOut = (Py<PyArray1<u32>>, Py<PyArray1<f64>>);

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
) -> PyResult<GridfillStatsOut> {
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

    let opts = PoissonOptions {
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
        // Non-contiguous/strided `grids` (e.g. Fortran order or `rollaxis` view): pack into `(ngrid, nlat, nlon)` planes,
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
            use skyborn_core::parallel::{par_try_for_each_index, DisjointChunksMut};
            let mut ni = vec![0_u32; ngrid];
            let mut rm = vec![0.0_f64; ngrid];
            if ngrid >= 2 && ngrid * plane >= PAR_WORK_THRESHOLD {
                let gp_ch = DisjointChunksMut::new(&mut packed_g, plane);
                let ni_ch = DisjointChunksMut::new(&mut ni, 1);
                let rm_ch = DisjointChunksMut::new(&mut rm, 1);
                par_try_for_each_index(ngrid, |k| {
                    let (it, rs) = poisson_fill_slice_inplace_with_const(
                        gp_ch.take(k),
                        &packed_m[k * plane..(k + 1) * plane],
                        nlat,
                        nlon,
                        &opts,
                        initial_value,
                    )
                    .map_err(PyValueError::new_err)?;
                    *ni_ch.take_one(k) = it;
                    *rm_ch.take_one(k) = rs;
                    Ok::<_, PyErr>(())
                })?;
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

fn split_leading_reduced(shape: &[usize], npoints: usize, op: &str) -> PyResult<usize> {
    if shape.is_empty() || shape[shape.len() - 1] != npoints {
        return Err(PyValueError::new_err(format!(
            "{op} expects trailing dimension {npoints}, got {:?}",
            shape
        )));
    }
    Ok(shape[..shape.len() - 1].iter().product())
}

/// Zero-copy C-order planar 5-point Poisson SOR on `(..., nlat, nlon)` float32/float64 grids.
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
) -> PyResult<GridfillStatsOut> {
    let opts = PoissonOptions {
        relaxc,
        tolerance,
        itermax,
        cyclic,
        init_mode: parse_init_mode_str(init_mode, initial_value)?,
    };

    if let Ok(mut g64) = grids.extract::<PyReadwriteArrayDyn<'py, f64>>() {
        if !g64.is_c_contiguous() {
            return Err(PyValueError::new_err(
                "poisson_fill_corder expects C-contiguous float32 or float64 writable NumPy array",
            ));
        }
        let shape = g64.shape().to_vec();
        let (nt, nlat, nlon) = split_leading_spatial(&shape, "poisson_fill_corder")?;
        let mask_cow = borrow_mask_dyn(&masks, &shape, 2)?;
        let g_slice = g64.as_slice_mut()?;
        let m_ref = mask_cow.as_deref();
        let work = (nt * nlat * nlon).saturating_mul(itermax.min(100) as usize);
        let (ni, rm) = maybe_detach(py, work, || {
            rs_poisson_fill_corder(g_slice, m_ref, nt, nlat, nlon, &opts)
        })
        .map_err(PyValueError::new_err)?;
        return Ok((
            PyArray1::from_vec(py, ni).unbind(),
            PyArray1::from_vec(py, rm).unbind(),
        ));
    }

    if let Ok(mut g32) = grids.extract::<PyReadwriteArrayDyn<'py, f32>>() {
        if !g32.is_c_contiguous() {
            return Err(PyValueError::new_err(
                "poisson_fill_corder expects C-contiguous float32 or float64 writable NumPy array",
            ));
        }
        let shape = g32.shape().to_vec();
        let (nt, nlat, nlon) = split_leading_spatial(&shape, "poisson_fill_corder")?;
        let mask_cow = borrow_mask_dyn(&masks, &shape, 2)?;
        let g_slice = g32.as_slice_mut()?;
        let m_ref = mask_cow.as_deref();
        let work = (nt * nlat * nlon).saturating_mul(itermax.min(100) as usize);
        let (ni, rm) = maybe_detach(py, work, || {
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

/// Spherical-metric conservative solver on regular (with/without poles) or full Gaussian grids
/// `(..., nlat, nlon)` (float32 or float64, C-contiguous).
#[pyfunction]
#[pyo3(signature = (
    grids,
    colat_rad,
    masks=None,
    omega=None,
    tolerance=None,
    itermax=None,
    init_mode="zonal_mean",
    initial_value=0.0,
    method="harmonic",
    tol=None,
    max_iter=None,
    length_scale_rad=None,
    blend_alpha=0.5,
    blend_length_rad=0.05,
    return_info=false
))]
#[allow(clippy::too_many_arguments)]
fn spherical_poisson_fill<'py>(
    py: Python<'py>,
    grids: &Bound<'py, PyAny>,
    colat_rad: PyReadonlyArray1<'py, f64>,
    masks: Option<PyReadonlyArrayDyn<'py, i32>>,
    omega: Option<f64>,
    tolerance: Option<f64>,
    itermax: Option<u32>,
    init_mode: &str,
    initial_value: f64,
    method: &str,
    tol: Option<&Bound<'py, PyAny>>,
    max_iter: Option<&Bound<'py, PyAny>>,
    length_scale_rad: Option<f64>,
    blend_alpha: f64,
    blend_length_rad: f64,
    return_info: bool,
) -> PyResult<Py<PyAny>> {
    let colat = borrow_1d_f64(&colat_rad)?;
    let opts = build_gridfill_options(
        method,
        init_mode,
        initial_value,
        tol,
        tolerance,
        max_iter,
        itermax,
        omega,
        length_scale_rad,
        blend_alpha,
        blend_length_rad,
    )?;

    if let Ok(mut g64) = grids.extract::<PyReadwriteArrayDyn<'py, f64>>() {
        if !g64.is_c_contiguous() {
            return Err(PyValueError::new_err(
                "spherical_poisson_fill expects C-contiguous float32 or float64 writable NumPy array",
            ));
        }
        let shape = g64.shape().to_vec();
        let (nt, nlat, nlon) = split_leading_spatial(&shape, "spherical_poisson_fill")?;
        let mask_cow = borrow_mask_dyn(&masks, &shape, 2)?;
        let g_slice = g64.as_slice_mut()?;
        let m_ref = mask_cow.as_deref();
        let work = (nt * nlat * nlon).saturating_mul(iter_estimate(opts.max_iter));
        let infos = maybe_detach(py, work, || {
            spherical_fill_batch(g_slice, m_ref, nt, nlat, nlon, &colat, &opts)
        })
        .map_err(PyValueError::new_err)?;
        return return_fill_result(py, infos, return_info, opts.tol);
    }

    if let Ok(mut g32) = grids.extract::<PyReadwriteArrayDyn<'py, f32>>() {
        if !g32.is_c_contiguous() {
            return Err(PyValueError::new_err(
                "spherical_poisson_fill expects C-contiguous float32 or float64 writable NumPy array",
            ));
        }
        let shape = g32.shape().to_vec();
        let (nt, nlat, nlon) = split_leading_spatial(&shape, "spherical_poisson_fill")?;
        let mask_cow = borrow_mask_dyn(&masks, &shape, 2)?;
        let g_slice = g32.as_slice_mut()?;
        let m_ref = mask_cow.as_deref();
        let work = (nt * nlat * nlon).saturating_mul(iter_estimate(opts.max_iter));
        let infos = maybe_detach(py, work, || {
            spherical_fill_batch(g_slice, m_ref, nt, nlat, nlon, &colat, &opts)
        })
        .map_err(PyValueError::new_err)?;
        return return_fill_result(py, infos, return_info, opts.tol);
    }

    Err(PyValueError::new_err(
        "spherical_poisson_fill expects C-contiguous float32 or float64 writable NumPy array",
    ))
}

/// 3D Cartesian `(Vx, Vy, Vz)` tangent-projected vector wind fill on regular or full Gaussian grids
/// `(..., nlat, nlon)` (float32 or float64, C-contiguous).
#[pyfunction]
#[pyo3(signature = (
    u,
    v,
    colat_rad,
    lon_rad,
    masks=None,
    masks_u=None,
    masks_v=None,
    omega=None,
    tol=None,
    max_iter=None,
    init_mode="zonal_mean",
    initial_value=0.0,
    method="harmonic",
    length_scale_rad=None,
    blend_alpha=0.5,
    blend_length_rad=0.05,
    return_info=false
))]
#[allow(clippy::too_many_arguments)]
fn spherical_poisson_fill_uv<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    colat_rad: PyReadonlyArray1<'py, f64>,
    lon_rad: PyReadonlyArray1<'py, f64>,
    masks: Option<PyReadonlyArrayDyn<'py, i32>>,
    masks_u: Option<PyReadonlyArrayDyn<'py, i32>>,
    masks_v: Option<PyReadonlyArrayDyn<'py, i32>>,
    omega: Option<f64>,
    tol: Option<&Bound<'py, PyAny>>,
    max_iter: Option<&Bound<'py, PyAny>>,
    init_mode: &str,
    initial_value: f64,
    method: &str,
    length_scale_rad: Option<f64>,
    blend_alpha: f64,
    blend_length_rad: f64,
    return_info: bool,
) -> PyResult<Py<PyAny>> {
    let colat = borrow_1d_f64(&colat_rad)?;
    let lon = borrow_1d_f64(&lon_rad)?;
    let opts = build_gridfill_options(
        method,
        init_mode,
        initial_value,
        tol,
        None,
        max_iter,
        None,
        omega,
        length_scale_rad,
        blend_alpha,
        blend_length_rad,
    )?;

    if let (Ok(mut u64), Ok(mut v64)) = (
        u.extract::<PyReadwriteArrayDyn<'py, f64>>(),
        v.extract::<PyReadwriteArrayDyn<'py, f64>>(),
    ) {
        if !u64.is_c_contiguous() || !v64.is_c_contiguous() {
            return Err(PyValueError::new_err(
                "spherical_poisson_fill_uv expects C-contiguous float32 or float64 writable NumPy arrays",
            ));
        }
        let shape = u64.shape().to_vec();
        if v64.shape() != shape.as_slice() {
            return Err(PyValueError::new_err("u and v shapes must match"));
        }
        let (nt, nlat, nlon) = split_leading_spatial(&shape, "spherical_poisson_fill_uv")?;
        let m_shared = borrow_mask_dyn(&masks, &shape, 2)?;
        let m_u = borrow_mask_dyn(&masks_u, &shape, 2)?;
        let m_v = borrow_mask_dyn(&masks_v, &shape, 2)?;
        let mu_ref = m_u.as_deref().or(m_shared.as_deref());
        let mv_ref = m_v.as_deref().or(m_shared.as_deref());
        let u_slice = u64.as_slice_mut()?;
        let v_slice = v64.as_slice_mut()?;
        let work = (3 * nt * nlat * nlon).saturating_mul(iter_estimate(opts.max_iter));
        let infos = maybe_detach(py, work, || {
            spherical_fill_uv_batch(
                u_slice, v_slice, mu_ref, mv_ref, nt, nlat, nlon, &colat, &lon, &opts,
            )
        })
        .map_err(PyValueError::new_err)?;
        return return_fill_result(py, infos, return_info, opts.tol);
    }

    if let (Ok(mut u32), Ok(mut v32)) = (
        u.extract::<PyReadwriteArrayDyn<'py, f32>>(),
        v.extract::<PyReadwriteArrayDyn<'py, f32>>(),
    ) {
        if !u32.is_c_contiguous() || !v32.is_c_contiguous() {
            return Err(PyValueError::new_err(
                "spherical_poisson_fill_uv expects C-contiguous float32 or float64 writable NumPy arrays",
            ));
        }
        let shape = u32.shape().to_vec();
        if v32.shape() != shape.as_slice() {
            return Err(PyValueError::new_err("u and v shapes must match"));
        }
        let (nt, nlat, nlon) = split_leading_spatial(&shape, "spherical_poisson_fill_uv")?;
        let m_shared = borrow_mask_dyn(&masks, &shape, 2)?;
        let m_u = borrow_mask_dyn(&masks_u, &shape, 2)?;
        let m_v = borrow_mask_dyn(&masks_v, &shape, 2)?;
        let mu_ref = m_u.as_deref().or(m_shared.as_deref());
        let mv_ref = m_v.as_deref().or(m_shared.as_deref());
        let u_slice = u32.as_slice_mut()?;
        let v_slice = v32.as_slice_mut()?;
        let work = (3 * nt * nlat * nlon).saturating_mul(iter_estimate(opts.max_iter));
        let infos = maybe_detach(py, work, || {
            spherical_fill_uv_batch(
                u_slice, v_slice, mu_ref, mv_ref, nt, nlat, nlon, &colat, &lon, &opts,
            )
        })
        .map_err(PyValueError::new_err)?;
        return return_fill_result(py, infos, return_info, opts.tol);
    }

    Err(PyValueError::new_err(
        "spherical_poisson_fill_uv expects matching C-contiguous float32 or float64 writable NumPy arrays",
    ))
}

fn parse_pl(pl: PyReadonlyArray1<'_, i64>) -> PyResult<Vec<usize>> {
    let raw: Cow<'_, [i64]> = if pl.is_c_contiguous() {
        Cow::Borrowed(pl.as_slice()?)
    } else {
        Cow::Owned(pl.as_array().iter().copied().collect())
    };
    raw.iter()
        .map(|&v| usize::try_from(v).map_err(|_| PyValueError::new_err("pl entries must be >= 0")))
        .collect()
}

/// Spherical-metric conservative solver on packed reduced Gaussian grids `(..., sum(pl))`
/// (float32 or float64, C-contiguous).
#[pyfunction]
#[pyo3(signature = (
    grids,
    pl,
    colat_rad,
    masks=None,
    omega=None,
    tolerance=None,
    itermax=None,
    init_mode="zonal_mean",
    initial_value=0.0,
    method="harmonic",
    tol=None,
    max_iter=None,
    length_scale_rad=None,
    blend_alpha=0.5,
    blend_length_rad=0.05,
    return_info=false
))]
#[allow(clippy::too_many_arguments)]
fn reduced_gaussian_poisson_fill<'py>(
    py: Python<'py>,
    grids: &Bound<'py, PyAny>,
    pl: PyReadonlyArray1<'py, i64>,
    colat_rad: PyReadonlyArray1<'py, f64>,
    masks: Option<PyReadonlyArrayDyn<'py, i32>>,
    omega: Option<f64>,
    tolerance: Option<f64>,
    itermax: Option<u32>,
    init_mode: &str,
    initial_value: f64,
    method: &str,
    tol: Option<&Bound<'py, PyAny>>,
    max_iter: Option<&Bound<'py, PyAny>>,
    length_scale_rad: Option<f64>,
    blend_alpha: f64,
    blend_length_rad: f64,
    return_info: bool,
) -> PyResult<Py<PyAny>> {
    let pl_vec = parse_pl(pl)?;
    let npoints: usize = pl_vec.iter().sum();
    let colat = borrow_1d_f64(&colat_rad)?;
    let opts = build_gridfill_options(
        method,
        init_mode,
        initial_value,
        tol,
        tolerance,
        max_iter,
        itermax,
        omega,
        length_scale_rad,
        blend_alpha,
        blend_length_rad,
    )?;

    if let Ok(mut g64) = grids.extract::<PyReadwriteArrayDyn<'py, f64>>() {
        if !g64.is_c_contiguous() {
            return Err(PyValueError::new_err(
                "reduced_gaussian_poisson_fill expects C-contiguous float32 or float64 writable NumPy array",
            ));
        }
        let shape = g64.shape().to_vec();
        let nt = split_leading_reduced(&shape, npoints, "reduced_gaussian_poisson_fill")?;
        let mask_cow = borrow_mask_dyn(&masks, &shape, 1)?;
        let g_slice = g64.as_slice_mut()?;
        let m_ref = mask_cow.as_deref();
        let work = (nt * npoints).saturating_mul(iter_estimate(opts.max_iter));
        let infos = maybe_detach(py, work, || {
            reduced_gaussian_fill_batch(g_slice, m_ref, nt, &pl_vec, &colat, &opts)
        })
        .map_err(PyValueError::new_err)?;
        return return_fill_result(py, infos, return_info, opts.tol);
    }

    if let Ok(mut g32) = grids.extract::<PyReadwriteArrayDyn<'py, f32>>() {
        if !g32.is_c_contiguous() {
            return Err(PyValueError::new_err(
                "reduced_gaussian_poisson_fill expects C-contiguous float32 or float64 writable NumPy array",
            ));
        }
        let shape = g32.shape().to_vec();
        let nt = split_leading_reduced(&shape, npoints, "reduced_gaussian_poisson_fill")?;
        let mask_cow = borrow_mask_dyn(&masks, &shape, 1)?;
        let g_slice = g32.as_slice_mut()?;
        let m_ref = mask_cow.as_deref();
        let work = (nt * npoints).saturating_mul(iter_estimate(opts.max_iter));
        let infos = maybe_detach(py, work, || {
            reduced_gaussian_fill_batch(g_slice, m_ref, nt, &pl_vec, &colat, &opts)
        })
        .map_err(PyValueError::new_err)?;
        return return_fill_result(py, infos, return_info, opts.tol);
    }

    Err(PyValueError::new_err(
        "reduced_gaussian_poisson_fill expects C-contiguous float32 or float64 writable NumPy array",
    ))
}

/// 3D Cartesian `(Vx, Vy, Vz)` tangent-projected vector wind fill on packed reduced Gaussian
/// grids `(..., sum(pl))` (float32 or float64, C-contiguous).
#[pyfunction]
#[pyo3(signature = (
    u,
    v,
    pl,
    colat_rad,
    lon_rad=None,
    masks=None,
    masks_u=None,
    masks_v=None,
    omega=None,
    tol=None,
    max_iter=None,
    init_mode="zonal_mean",
    initial_value=0.0,
    method="harmonic",
    length_scale_rad=None,
    blend_alpha=0.5,
    blend_length_rad=0.05,
    return_info=false
))]
#[allow(clippy::too_many_arguments)]
fn reduced_gaussian_poisson_fill_uv<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    pl: PyReadonlyArray1<'py, i64>,
    colat_rad: PyReadonlyArray1<'py, f64>,
    lon_rad: Option<PyReadonlyArray1<'py, f64>>,
    masks: Option<PyReadonlyArrayDyn<'py, i32>>,
    masks_u: Option<PyReadonlyArrayDyn<'py, i32>>,
    masks_v: Option<PyReadonlyArrayDyn<'py, i32>>,
    omega: Option<f64>,
    tol: Option<&Bound<'py, PyAny>>,
    max_iter: Option<&Bound<'py, PyAny>>,
    init_mode: &str,
    initial_value: f64,
    method: &str,
    length_scale_rad: Option<f64>,
    blend_alpha: f64,
    blend_length_rad: f64,
    return_info: bool,
) -> PyResult<Py<PyAny>> {
    let pl_vec = parse_pl(pl)?;
    let npoints: usize = pl_vec.iter().sum();
    let colat = borrow_1d_f64(&colat_rad)?;
    let lon_cow = match lon_rad {
        Some(ref l) => Some(borrow_1d_f64(l)?),
        None => None,
    };
    let opts = build_gridfill_options(
        method,
        init_mode,
        initial_value,
        tol,
        None,
        max_iter,
        None,
        omega,
        length_scale_rad,
        blend_alpha,
        blend_length_rad,
    )?;

    if let (Ok(mut u64), Ok(mut v64)) = (
        u.extract::<PyReadwriteArrayDyn<'py, f64>>(),
        v.extract::<PyReadwriteArrayDyn<'py, f64>>(),
    ) {
        if !u64.is_c_contiguous() || !v64.is_c_contiguous() {
            return Err(PyValueError::new_err(
                "reduced_gaussian_poisson_fill_uv expects C-contiguous float32 or float64 writable NumPy arrays",
            ));
        }
        let shape = u64.shape().to_vec();
        if v64.shape() != shape.as_slice() {
            return Err(PyValueError::new_err("u and v shapes must match"));
        }
        let nt = split_leading_reduced(&shape, npoints, "reduced_gaussian_poisson_fill_uv")?;
        let m_shared = borrow_mask_dyn(&masks, &shape, 1)?;
        let m_u = borrow_mask_dyn(&masks_u, &shape, 1)?;
        let m_v = borrow_mask_dyn(&masks_v, &shape, 1)?;
        let mu_ref = m_u.as_deref().or(m_shared.as_deref());
        let mv_ref = m_v.as_deref().or(m_shared.as_deref());
        let u_slice = u64.as_slice_mut()?;
        let v_slice = v64.as_slice_mut()?;
        let work = (3 * nt * npoints).saturating_mul(iter_estimate(opts.max_iter));
        let infos = maybe_detach(py, work, || {
            reduced_gaussian_fill_uv_batch(
                u_slice,
                v_slice,
                mu_ref,
                mv_ref,
                nt,
                &pl_vec,
                &colat,
                lon_cow.as_deref(),
                &opts,
            )
        })
        .map_err(PyValueError::new_err)?;
        return return_fill_result(py, infos, return_info, opts.tol);
    }

    if let (Ok(mut u32), Ok(mut v32)) = (
        u.extract::<PyReadwriteArrayDyn<'py, f32>>(),
        v.extract::<PyReadwriteArrayDyn<'py, f32>>(),
    ) {
        if !u32.is_c_contiguous() || !v32.is_c_contiguous() {
            return Err(PyValueError::new_err(
                "reduced_gaussian_poisson_fill_uv expects C-contiguous float32 or float64 writable NumPy arrays",
            ));
        }
        let shape = u32.shape().to_vec();
        if v32.shape() != shape.as_slice() {
            return Err(PyValueError::new_err("u and v shapes must match"));
        }
        let nt = split_leading_reduced(&shape, npoints, "reduced_gaussian_poisson_fill_uv")?;
        let m_shared = borrow_mask_dyn(&masks, &shape, 1)?;
        let m_u = borrow_mask_dyn(&masks_u, &shape, 1)?;
        let m_v = borrow_mask_dyn(&masks_v, &shape, 1)?;
        let mu_ref = m_u.as_deref().or(m_shared.as_deref());
        let mv_ref = m_v.as_deref().or(m_shared.as_deref());
        let u_slice = u32.as_slice_mut()?;
        let v_slice = v32.as_slice_mut()?;
        let work = (3 * nt * npoints).saturating_mul(iter_estimate(opts.max_iter));
        let infos = maybe_detach(py, work, || {
            reduced_gaussian_fill_uv_batch(
                u_slice,
                v_slice,
                mu_ref,
                mv_ref,
                nt,
                &pl_vec,
                &colat,
                lon_cow.as_deref(),
                &opts,
            )
        })
        .map_err(PyValueError::new_err)?;
        return return_fill_result(py, infos, return_info, opts.tol);
    }

    Err(PyValueError::new_err(
        "reduced_gaussian_poisson_fill_uv expects matching C-contiguous float32 or float64 writable NumPy arrays",
    ))
}

/// Reusable precomputed spherical regular/Gaussian grid-fill plan.
#[pyclass(module = "skybornbackend._backend_rs.gridfill")]
struct SphericalPlan {
    inner: SphericalGridFillPlan,
}

#[pymethods]
impl SphericalPlan {
    #[new]
    fn new(
        py: Python<'_>,
        colat_rad: PyReadonlyArray1<'_, f64>,
        mask: PyReadonlyArray2<'_, i32>,
    ) -> PyResult<Self> {
        let shape = mask.shape();
        let (nlat, nlon) = (shape[0], shape[1]);
        let colat_vec = borrow_1d_f64(&colat_rad)?.into_owned();
        let mask_vec: Vec<i32> = if mask.is_c_contiguous() {
            mask.as_slice()?.to_vec()
        } else {
            mask.as_array().iter().copied().collect()
        };
        let inner = detach_with_workers(py, || {
            SphericalGridFillPlan::new(nlat, nlon, &colat_vec, &mask_vec)
        })
        .map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let py = slf.py();
        let cls = slf.get_type().into_any().unbind();
        let borrow = slf.borrow();
        let colat_arr = PyArray1::from_slice(py, borrow.inner.colat_rad())
            .into_any()
            .unbind();
        let mask_arr = PyArray1::from_slice(py, borrow.inner.mask())
            .reshape([borrow.inner.nlat(), borrow.inner.nlon()])?
            .into_any()
            .unbind();
        let args = PyTuple::new(py, [colat_arr, mask_arr])?.into_any().unbind();
        Ok((cls, args))
    }

    #[getter]
    fn nlat(&self) -> usize {
        self.inner.nlat()
    }

    #[getter]
    fn nlon(&self) -> usize {
        self.inner.nlon()
    }

    #[getter]
    fn gap_radius(&self) -> u32 {
        self.inner.gap_radius()
    }

    #[getter]
    fn n_missing(&self) -> usize {
        self.inner.n_missing()
    }

    #[pyo3(signature = (
        grids,
        method="harmonic",
        init_mode="zonal_mean",
        initial_value=0.0,
        tol=None,
        max_iter=None,
        omega=None,
        length_scale_rad=None,
        blend_alpha=0.5,
        blend_length_rad=0.05,
        return_info=false
    ))]
    #[allow(clippy::too_many_arguments)]
    fn fill<'py>(
        &self,
        py: Python<'py>,
        grids: &Bound<'py, PyAny>,
        method: &str,
        init_mode: &str,
        initial_value: f64,
        tol: Option<&Bound<'py, PyAny>>,
        max_iter: Option<&Bound<'py, PyAny>>,
        omega: Option<f64>,
        length_scale_rad: Option<f64>,
        blend_alpha: f64,
        blend_length_rad: f64,
        return_info: bool,
    ) -> PyResult<Py<PyAny>> {
        let opts = build_gridfill_options(
            method,
            init_mode,
            initial_value,
            tol,
            None,
            max_iter,
            None,
            omega,
            length_scale_rad,
            blend_alpha,
            blend_length_rad,
        )?;
        let expected_lat = self.inner.nlat();
        let expected_lon = self.inner.nlon();

        if let Ok(mut g64) = grids.extract::<PyReadwriteArrayDyn<'py, f64>>() {
            if !g64.is_c_contiguous() {
                return Err(PyValueError::new_err(
                    "SphericalPlan.fill expects C-contiguous float32 or float64 writable NumPy array",
                ));
            }
            let shape = g64.shape().to_vec();
            let (nt, nlat, nlon) = split_leading_spatial(&shape, "SphericalPlan.fill")?;
            if nlat != expected_lat || nlon != expected_lon {
                return Err(PyValueError::new_err(format!(
                    "expected trailing shape ({expected_lat}, {expected_lon}), got ({nlat}, {nlon})"
                )));
            }
            let g_slice = g64.as_slice_mut()?;
            let work = (nt * nlat * nlon).saturating_mul(iter_estimate(opts.max_iter));
            let infos = maybe_detach(py, work, || self.inner.fill_batch(g_slice, nt, &opts))
                .map_err(PyValueError::new_err)?;
            return return_fill_result(py, infos, return_info, opts.tol);
        }

        if let Ok(mut g32) = grids.extract::<PyReadwriteArrayDyn<'py, f32>>() {
            if !g32.is_c_contiguous() {
                return Err(PyValueError::new_err(
                    "SphericalPlan.fill expects C-contiguous float32 or float64 writable NumPy array",
                ));
            }
            let shape = g32.shape().to_vec();
            let (nt, nlat, nlon) = split_leading_spatial(&shape, "SphericalPlan.fill")?;
            if nlat != expected_lat || nlon != expected_lon {
                return Err(PyValueError::new_err(format!(
                    "expected trailing shape ({expected_lat}, {expected_lon}), got ({nlat}, {nlon})"
                )));
            }
            let g_slice = g32.as_slice_mut()?;
            let work = (nt * nlat * nlon).saturating_mul(iter_estimate(opts.max_iter));
            let infos = maybe_detach(py, work, || self.inner.fill_batch(g_slice, nt, &opts))
                .map_err(PyValueError::new_err)?;
            return return_fill_result(py, infos, return_info, opts.tol);
        }

        Err(PyValueError::new_err(
            "SphericalPlan.fill expects C-contiguous float32 or float64 writable NumPy array",
        ))
    }

    #[pyo3(signature = (
        u,
        v,
        lon_rad,
        method="harmonic",
        init_mode="zonal_mean",
        initial_value=0.0,
        tol=None,
        max_iter=None,
        omega=None,
        length_scale_rad=None,
        blend_alpha=0.5,
        blend_length_rad=0.05,
        return_info=false
    ))]
    #[allow(clippy::too_many_arguments)]
    fn fill_uv<'py>(
        &self,
        py: Python<'py>,
        u: &Bound<'py, PyAny>,
        v: &Bound<'py, PyAny>,
        lon_rad: PyReadonlyArray1<'py, f64>,
        method: &str,
        init_mode: &str,
        initial_value: f64,
        tol: Option<&Bound<'py, PyAny>>,
        max_iter: Option<&Bound<'py, PyAny>>,
        omega: Option<f64>,
        length_scale_rad: Option<f64>,
        blend_alpha: f64,
        blend_length_rad: f64,
        return_info: bool,
    ) -> PyResult<Py<PyAny>> {
        let lon = borrow_1d_f64(&lon_rad)?;
        let opts = build_gridfill_options(
            method,
            init_mode,
            initial_value,
            tol,
            None,
            max_iter,
            None,
            omega,
            length_scale_rad,
            blend_alpha,
            blend_length_rad,
        )?;
        let expected_lat = self.inner.nlat();
        let expected_lon = self.inner.nlon();

        if let (Ok(mut u64), Ok(mut v64)) = (
            u.extract::<PyReadwriteArrayDyn<'py, f64>>(),
            v.extract::<PyReadwriteArrayDyn<'py, f64>>(),
        ) {
            if !u64.is_c_contiguous() || !v64.is_c_contiguous() {
                return Err(PyValueError::new_err(
                    "SphericalPlan.fill_uv expects C-contiguous float32 or float64 writable NumPy arrays",
                ));
            }
            let shape = u64.shape().to_vec();
            if v64.shape() != shape.as_slice() {
                return Err(PyValueError::new_err("u and v shapes must match"));
            }
            let (nt, nlat, nlon) = split_leading_spatial(&shape, "SphericalPlan.fill_uv")?;
            if nlat != expected_lat || nlon != expected_lon {
                return Err(PyValueError::new_err(format!(
                    "expected trailing shape ({expected_lat}, {expected_lon}), got ({nlat}, {nlon})"
                )));
            }
            let u_slice = u64.as_slice_mut()?;
            let v_slice = v64.as_slice_mut()?;
            let work = (3 * nt * nlat * nlon).saturating_mul(iter_estimate(opts.max_iter));
            let infos = maybe_detach(py, work, || {
                self.inner.fill_uv_batch(u_slice, v_slice, &lon, nt, &opts)
            })
            .map_err(PyValueError::new_err)?;
            return return_fill_result(py, infos, return_info, opts.tol);
        }

        if let (Ok(mut u32), Ok(mut v32)) = (
            u.extract::<PyReadwriteArrayDyn<'py, f32>>(),
            v.extract::<PyReadwriteArrayDyn<'py, f32>>(),
        ) {
            if !u32.is_c_contiguous() || !v32.is_c_contiguous() {
                return Err(PyValueError::new_err(
                    "SphericalPlan.fill_uv expects C-contiguous float32 or float64 writable NumPy arrays",
                ));
            }
            let shape = u32.shape().to_vec();
            if v32.shape() != shape.as_slice() {
                return Err(PyValueError::new_err("u and v shapes must match"));
            }
            let (nt, nlat, nlon) = split_leading_spatial(&shape, "SphericalPlan.fill_uv")?;
            if nlat != expected_lat || nlon != expected_lon {
                return Err(PyValueError::new_err(format!(
                    "expected trailing shape ({expected_lat}, {expected_lon}), got ({nlat}, {nlon})"
                )));
            }
            let u_slice = u32.as_slice_mut()?;
            let v_slice = v32.as_slice_mut()?;
            let work = (3 * nt * nlat * nlon).saturating_mul(iter_estimate(opts.max_iter));
            let infos = maybe_detach(py, work, || {
                self.inner.fill_uv_batch(u_slice, v_slice, &lon, nt, &opts)
            })
            .map_err(PyValueError::new_err)?;
            return return_fill_result(py, infos, return_info, opts.tol);
        }

        Err(PyValueError::new_err(
            "SphericalPlan.fill_uv expects matching C-contiguous float32 or float64 writable NumPy arrays",
        ))
    }
}

/// Reusable precomputed reduced Gaussian grid-fill plan.
#[pyclass(module = "skybornbackend._backend_rs.gridfill")]
struct ReducedPlan {
    inner: ReducedGridFillPlan,
}

#[pymethods]
impl ReducedPlan {
    #[new]
    fn new(
        py: Python<'_>,
        pl: PyReadonlyArray1<'_, i64>,
        colat_rad: PyReadonlyArray1<'_, f64>,
        mask: PyReadonlyArray1<'_, i32>,
    ) -> PyResult<Self> {
        let pl_vec = parse_pl(pl)?;
        let colat_vec = borrow_1d_f64(&colat_rad)?.into_owned();
        let mask_vec: Vec<i32> = if mask.is_c_contiguous() {
            mask.as_slice()?.to_vec()
        } else {
            mask.as_array().iter().copied().collect()
        };
        let inner = detach_with_workers(py, || {
            ReducedGridFillPlan::new(&pl_vec, &colat_vec, &mask_vec)
        })
        .map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let py = slf.py();
        let cls = slf.get_type().into_any().unbind();
        let borrow = slf.borrow();
        let pl_i64: Vec<i64> = borrow
            .inner
            .pl()
            .iter()
            .map(|&v| {
                i64::try_from(v).map_err(|_| PyValueError::new_err("pl entry exceeds i64::MAX"))
            })
            .collect::<PyResult<_>>()?;
        let pl_arr = PyArray1::from_vec(py, pl_i64).into_any().unbind();
        let colat_arr = PyArray1::from_slice(py, borrow.inner.colat_rad())
            .into_any()
            .unbind();
        let mask_arr = PyArray1::from_slice(py, borrow.inner.mask())
            .into_any()
            .unbind();
        let args = PyTuple::new(py, [pl_arr, colat_arr, mask_arr])?
            .into_any()
            .unbind();
        Ok((cls, args))
    }

    #[getter]
    fn nlat(&self) -> usize {
        self.inner.nlat()
    }

    #[getter]
    fn npoints(&self) -> usize {
        self.inner.npoints()
    }

    #[getter]
    fn gap_radius(&self) -> u32 {
        self.inner.gap_radius()
    }

    #[getter]
    fn n_missing(&self) -> usize {
        self.inner.n_missing()
    }

    #[pyo3(signature = (
        grids,
        method="harmonic",
        init_mode="zonal_mean",
        initial_value=0.0,
        tol=None,
        max_iter=None,
        omega=None,
        length_scale_rad=None,
        blend_alpha=0.5,
        blend_length_rad=0.05,
        return_info=false
    ))]
    #[allow(clippy::too_many_arguments)]
    fn fill<'py>(
        &self,
        py: Python<'py>,
        grids: &Bound<'py, PyAny>,
        method: &str,
        init_mode: &str,
        initial_value: f64,
        tol: Option<&Bound<'py, PyAny>>,
        max_iter: Option<&Bound<'py, PyAny>>,
        omega: Option<f64>,
        length_scale_rad: Option<f64>,
        blend_alpha: f64,
        blend_length_rad: f64,
        return_info: bool,
    ) -> PyResult<Py<PyAny>> {
        let opts = build_gridfill_options(
            method,
            init_mode,
            initial_value,
            tol,
            None,
            max_iter,
            None,
            omega,
            length_scale_rad,
            blend_alpha,
            blend_length_rad,
        )?;
        let npoints = self.inner.npoints();

        if let Ok(mut g64) = grids.extract::<PyReadwriteArrayDyn<'py, f64>>() {
            if !g64.is_c_contiguous() {
                return Err(PyValueError::new_err(
                    "ReducedPlan.fill expects C-contiguous float32 or float64 writable NumPy array",
                ));
            }
            let shape = g64.shape().to_vec();
            let nt = split_leading_reduced(&shape, npoints, "ReducedPlan.fill")?;
            let g_slice = g64.as_slice_mut()?;
            let work = (nt * npoints).saturating_mul(iter_estimate(opts.max_iter));
            let infos = maybe_detach(py, work, || self.inner.fill_batch(g_slice, nt, &opts))
                .map_err(PyValueError::new_err)?;
            return return_fill_result(py, infos, return_info, opts.tol);
        }

        if let Ok(mut g32) = grids.extract::<PyReadwriteArrayDyn<'py, f32>>() {
            if !g32.is_c_contiguous() {
                return Err(PyValueError::new_err(
                    "ReducedPlan.fill expects C-contiguous float32 or float64 writable NumPy array",
                ));
            }
            let shape = g32.shape().to_vec();
            let nt = split_leading_reduced(&shape, npoints, "ReducedPlan.fill")?;
            let g_slice = g32.as_slice_mut()?;
            let work = (nt * npoints).saturating_mul(iter_estimate(opts.max_iter));
            let infos = maybe_detach(py, work, || self.inner.fill_batch(g_slice, nt, &opts))
                .map_err(PyValueError::new_err)?;
            return return_fill_result(py, infos, return_info, opts.tol);
        }

        Err(PyValueError::new_err(
            "ReducedPlan.fill expects C-contiguous float32 or float64 writable NumPy array",
        ))
    }

    #[pyo3(signature = (
        u,
        v,
        lon_rad=None,
        method="harmonic",
        init_mode="zonal_mean",
        initial_value=0.0,
        tol=None,
        max_iter=None,
        omega=None,
        length_scale_rad=None,
        blend_alpha=0.5,
        blend_length_rad=0.05,
        return_info=false
    ))]
    #[allow(clippy::too_many_arguments)]
    fn fill_uv<'py>(
        &self,
        py: Python<'py>,
        u: &Bound<'py, PyAny>,
        v: &Bound<'py, PyAny>,
        lon_rad: Option<PyReadonlyArray1<'py, f64>>,
        method: &str,
        init_mode: &str,
        initial_value: f64,
        tol: Option<&Bound<'py, PyAny>>,
        max_iter: Option<&Bound<'py, PyAny>>,
        omega: Option<f64>,
        length_scale_rad: Option<f64>,
        blend_alpha: f64,
        blend_length_rad: f64,
        return_info: bool,
    ) -> PyResult<Py<PyAny>> {
        let lon_cow = match lon_rad {
            Some(ref l) => Some(borrow_1d_f64(l)?),
            None => None,
        };
        let opts = build_gridfill_options(
            method,
            init_mode,
            initial_value,
            tol,
            None,
            max_iter,
            None,
            omega,
            length_scale_rad,
            blend_alpha,
            blend_length_rad,
        )?;
        let npoints = self.inner.npoints();

        if let (Ok(mut u64), Ok(mut v64)) = (
            u.extract::<PyReadwriteArrayDyn<'py, f64>>(),
            v.extract::<PyReadwriteArrayDyn<'py, f64>>(),
        ) {
            if !u64.is_c_contiguous() || !v64.is_c_contiguous() {
                return Err(PyValueError::new_err(
                    "ReducedPlan.fill_uv expects C-contiguous float32 or float64 writable NumPy arrays",
                ));
            }
            let shape = u64.shape().to_vec();
            if v64.shape() != shape.as_slice() {
                return Err(PyValueError::new_err("u and v shapes must match"));
            }
            let nt = split_leading_reduced(&shape, npoints, "ReducedPlan.fill_uv")?;
            let u_slice = u64.as_slice_mut()?;
            let v_slice = v64.as_slice_mut()?;
            let work = (3 * nt * npoints).saturating_mul(iter_estimate(opts.max_iter));
            let infos = maybe_detach(py, work, || {
                self.inner
                    .fill_uv_batch(u_slice, v_slice, lon_cow.as_deref(), nt, &opts)
            })
            .map_err(PyValueError::new_err)?;
            return return_fill_result(py, infos, return_info, opts.tol);
        }

        if let (Ok(mut u32), Ok(mut v32)) = (
            u.extract::<PyReadwriteArrayDyn<'py, f32>>(),
            v.extract::<PyReadwriteArrayDyn<'py, f32>>(),
        ) {
            if !u32.is_c_contiguous() || !v32.is_c_contiguous() {
                return Err(PyValueError::new_err(
                    "ReducedPlan.fill_uv expects C-contiguous float32 or float64 writable NumPy arrays",
                ));
            }
            let shape = u32.shape().to_vec();
            if v32.shape() != shape.as_slice() {
                return Err(PyValueError::new_err("u and v shapes must match"));
            }
            let nt = split_leading_reduced(&shape, npoints, "ReducedPlan.fill_uv")?;
            let u_slice = u32.as_slice_mut()?;
            let v_slice = v32.as_slice_mut()?;
            let work = (3 * nt * npoints).saturating_mul(iter_estimate(opts.max_iter));
            let infos = maybe_detach(py, work, || {
                self.inner
                    .fill_uv_batch(u_slice, v_slice, lon_cow.as_deref(), nt, &opts)
            })
            .map_err(PyValueError::new_err)?;
            return return_fill_result(py, infos, return_info, opts.tol);
        }

        Err(PyValueError::new_err(
            "ReducedPlan.fill_uv expects matching C-contiguous float32 or float64 writable NumPy arrays",
        ))
    }
}

pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(parent.py(), "gridfill")?;
    m.add_function(wrap_pyfunction!(poisson_fill_grids, &m)?)?;
    m.add_function(wrap_pyfunction!(poisson_fill_corder, &m)?)?;
    m.add_function(wrap_pyfunction!(spherical_poisson_fill, &m)?)?;
    m.add_function(wrap_pyfunction!(spherical_poisson_fill_uv, &m)?)?;
    m.add_function(wrap_pyfunction!(reduced_gaussian_poisson_fill, &m)?)?;
    m.add_function(wrap_pyfunction!(reduced_gaussian_poisson_fill_uv, &m)?)?;
    m.add_class::<SphericalPlan>()?;
    m.add_class::<ReducedPlan>()?;
    parent.add_submodule(&m)?;
    Ok(())
}
