//! Legacy 2D Fortran column-major and C-order flat `vinth2p_kernels` PyO3 bindings.

use std::mem::MaybeUninit;

use numpy::{
    PyArray2, PyArrayMethods, PyReadonlyArray2, PyReadwriteArray1, PyReadwriteArray2,
    PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use skyborn_interp::vinth2p::{
    delta_pressure_hybrid_pa as rs_delta_pressure_hybrid_pa,
    delta_pressure_hybrid_pa_uninit as rs_delta_pressure_hybrid_pa_uninit,
    geopotential_height_hybrid_corder_pa as rs_geopotential_height_hybrid_corder_pa,
    pressure_at_hybrid_levels_pa as rs_pressure_at_hybrid_levels_pa,
    pressure_at_hybrid_levels_pa_uninit as rs_pressure_at_hybrid_levels_pa_uninit,
    sigma2hybrid_nodes as rs_sigma2hybrid_nodes,
    sigma2hybrid_nodes_corder as rs_sigma2hybrid_nodes_corder,
    sigma2hybrid_nodes_uninit as rs_sigma2hybrid_nodes_uninit,
    vinth2p_ecmwf_nodes_corder_pa as rs_vinth2p_ecmwf_nodes_corder_pa,
    vinth2p_ecmwf_nodes_pa as rs_vinth2p_ecmwf_nodes_pa,
    vinth2p_ecmwf_nodes_pa_uninit as rs_vinth2p_ecmwf_nodes_pa_uninit,
    vinth2p_nodes_corder_pa as rs_vinth2p_nodes_corder_pa, vinth2p_nodes_pa as rs_vinth2p_nodes_pa,
    vinth2p_nodes_pa_c_in_uninit as rs_vinth2p_nodes_pa_c_in_uninit,
    vinth2p_nodes_pa_uninit as rs_vinth2p_nodes_pa_uninit,
};

use crate::array_utils::{
    checked_mul_dims, checked_mul_dims3, extract_f64_1d_named as extract_f64_1d, pack_2d_f_order,
    try_vec_filled_py,
};
use crate::maybe_detach;

// ============================================================================
// Input / Output Extraction Helpers
// ============================================================================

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
    fn shape(&self) -> (usize, usize) {
        match self {
            Self::Borrowed { shape, .. } | Self::Owned { shape, .. } => *shape,
        }
    }

    fn as_slice(&self) -> &[f64] {
        match self {
            Self::Borrowed { arr, .. } => arr.as_array().reversed_axes().to_slice().unwrap_or(&[]),
            Self::Owned { buf, .. } => buf.as_slice(),
        }
    }
}

fn extract_f64_2d_f<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<F64MatF<'py>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'py, f64>>() {
        let shape = (arr.shape()[0], arr.shape()[1]);
        if arr.is_fortran_contiguous() && arr.as_array().reversed_axes().to_slice().is_some() {
            return Ok(F64MatF::Borrowed { arr, shape });
        }
        let view = arr.as_array();
        return Ok(F64MatF::Owned {
            buf: pack_2d_f_order(&view)?,
            shape,
        });
    }
    if let Ok(arr32) = obj.extract::<PyReadonlyArray2<'py, f32>>() {
        let view = arr32.as_array();
        let shape = (view.shape()[0], view.shape()[1]);
        return Ok(F64MatF::Owned {
            buf: pack_2d_f_order(&view)?,
            shape,
        });
    }
    if let Ok(untyped) = obj.cast::<PyUntypedArray>() {
        if untyped.ndim() != 2 {
            return Err(PyValueError::new_err(format!("{name} must be a 2D array")));
        }
    }
    let np = py.import("numpy")?;
    let arr_obj = np.call_method1("asarray", (obj, np.getattr("float64")?))?;
    let arr = arr_obj
        .extract::<PyReadonlyArray2<'py, f64>>()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a 2D array")))?;
    let view = arr.as_array();
    let shape = (view.shape()[0], view.shape()[1]);
    Ok(F64MatF::Owned {
        buf: pack_2d_f_order(&view)?,
        shape,
    })
}

fn with_rw_2d_f_order<'py, F>(
    mut arr: PyReadwriteArray2<'py, f64>,
    rows: usize,
    cols: usize,
    f: F,
) -> PyResult<()>
where
    F: FnOnce(&mut [f64]) -> Result<(), String>,
{
    let mut view = arr.as_array_mut();
    if let Some(slice) = view.view_mut().reversed_axes().into_slice() {
        f(slice).map_err(PyValueError::new_err)?;
    } else {
        let total = checked_mul_dims(rows, cols, "with_rw_2d_f_order")?;
        let mut buf = try_vec_filled_py(0.0_f64, total, "with_rw_2d_f_order")?;
        f(&mut buf).map_err(PyValueError::new_err)?;
        for j in 0..cols {
            for i in 0..rows {
                view[[i, j]] = buf[j * rows + i];
            }
        }
    }
    Ok(())
}

fn with_rw_1d_c_order<'py, F>(
    mut arr: PyReadwriteArray1<'py, f64>,
    len: usize,
    f: F,
) -> PyResult<()>
where
    F: FnOnce(&mut [f64]) -> Result<(), String>,
{
    if let Ok(slice) = arr.as_slice_mut() {
        f(slice).map_err(PyValueError::new_err)?;
    } else {
        let mut buf = try_vec_filled_py(0.0_f64, len, "with_rw_1d_c_order")?;
        f(&mut buf).map_err(PyValueError::new_err)?;
        let mut view = arr.as_array_mut();
        for (dst, &src) in view.iter_mut().zip(buf.iter()) {
            *dst = src;
        }
    }
    Ok(())
}

/// Allocate a fresh F-order `PyArray2<f64>` without zero-fill and initialize every element via `f`.
///
/// # Safety
/// `f` must initialize all `rows * cols` elements whenever it returns `Ok(())`.
unsafe fn alloc_f_array2_uninit<'py, F>(
    py: Python<'py>,
    rows: usize,
    cols: usize,
    f: F,
) -> PyResult<Py<PyArray2<f64>>>
where
    F: FnOnce(&mut [MaybeUninit<f64>]) -> Result<(), String>,
{
    let len = checked_mul_dims(rows, cols, "alloc_f_array2_uninit")?;
    // SAFETY: Caller guarantees `f` initializes all `len = rows * cols` slots before returning `Ok`.
    unsafe {
        let out_arr = PyArray2::<f64>::new(py, [rows, cols], true);
        if len > 0 {
            let raw = std::slice::from_raw_parts_mut(out_arr.data() as *mut MaybeUninit<f64>, len);
            f(raw).map_err(PyValueError::new_err)?;
        } else {
            let mut empty: [MaybeUninit<f64>; 0] = [];
            f(&mut empty).map_err(PyValueError::new_err)?;
        }
        Ok(out_arr.unbind())
    }
}

fn nonneg_dim(val: isize, name: &str) -> PyResult<usize> {
    usize::try_from(val).map_err(|_| PyValueError::new_err(format!("{name} must be >= 0")))
}

// ============================================================================
// 14 Legacy Functions (100% parity with vinth2p_kernels_module.c)
// ============================================================================

/// Return-allocating hybrid-to-pressure interpolation (2D Fortran column-major).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn dvinth2p_nodes_pa<'py>(
    py: Python<'py>,
    dati: &Bound<'py, PyAny>,
    hbcofa: &Bound<'py, PyAny>,
    hbcofb: &Bound<'py, PyAny>,
    p0: f64,
    plevo: &Bound<'py, PyAny>,
    intyp: i32,
    psfc: &Bound<'py, PyAny>,
    spvl: f64,
    kxtrp: i32,
) -> PyResult<Py<PyArray2<f64>>> {
    let hbcofa_v = extract_f64_1d(py, hbcofa, "hbcofa")?;
    let hbcofb_v = extract_f64_1d(py, hbcofb, "hbcofb")?;
    let plevo_v = extract_f64_1d(py, plevo, "plevo")?;
    let psfc_v = extract_f64_1d(py, psfc, "psfc")?;

    let hbcofa_s = hbcofa_v.as_slice();
    let hbcofb_s = hbcofb_v.as_slice();
    let plevo_s = plevo_v.as_slice();
    let psfc_s = psfc_v.as_slice();
    let nlevo = plevo_s.len();

    // Fast zero-copy path for C-contiguous f64 `dati` (avoids transposing `dati` before running).
    if let Ok(arr) = dati.extract::<PyReadonlyArray2<'py, f64>>() {
        let (nlevi, ncol) = (arr.shape()[0], arr.shape()[1]);
        if hbcofa_s.len() != nlevi || hbcofb_s.len() != nlevi || psfc_s.len() != ncol {
            return Err(PyValueError::new_err(
                "vinth2p_nodes_pa input shapes are inconsistent",
            ));
        }
        if arr.is_fortran_contiguous() {
            if let Some(dati_s) = arr.as_array().reversed_axes().to_slice() {
                // SAFETY: `rs_vinth2p_nodes_pa_uninit` initializes every element in `nlevo * ncol`.
                return unsafe {
                    alloc_f_array2_uninit(py, nlevo, ncol, |out| {
                        maybe_detach(py, ncol * nlevo.max(nlevi), || {
                            rs_vinth2p_nodes_pa_uninit(
                                dati_s, out, hbcofa_s, hbcofb_s, p0, plevo_s, intyp, psfc_s, spvl,
                                kxtrp, nlevi, ncol,
                            )
                        })
                    })
                };
            }
        }
        if arr.is_c_contiguous() {
            if let Ok(dati_c) = arr.as_slice() {
                // SAFETY: `rs_vinth2p_nodes_pa_c_in_uninit` initializes every element in `nlevo * ncol`.
                return unsafe {
                    alloc_f_array2_uninit(py, nlevo, ncol, |out| {
                        maybe_detach(py, ncol * nlevo.max(nlevi), || {
                            rs_vinth2p_nodes_pa_c_in_uninit(
                                dati_c, out, hbcofa_s, hbcofb_s, p0, plevo_s, intyp, psfc_s, spvl,
                                kxtrp, nlevi, ncol,
                            )
                        })
                    })
                };
            }
        }
    }

    let dati_f = extract_f64_2d_f(py, dati, "dati")?;
    let (nlevi, ncol) = dati_f.shape();
    let dati_s = dati_f.as_slice();
    if hbcofa_s.len() != nlevi || hbcofb_s.len() != nlevi || psfc_s.len() != ncol {
        return Err(PyValueError::new_err(
            "vinth2p_nodes_pa input shapes are inconsistent",
        ));
    }

    // SAFETY: `rs_vinth2p_nodes_pa_uninit` initializes every element in `nlevo * ncol`.
    unsafe {
        alloc_f_array2_uninit(py, nlevo, ncol, |out| {
            maybe_detach(py, ncol * nlevo.max(nlevi), || {
                rs_vinth2p_nodes_pa_uninit(
                    dati_s, out, hbcofa_s, hbcofb_s, p0, plevo_s, intyp, psfc_s, spvl, kxtrp,
                    nlevi, ncol,
                )
            })
        })
    }
}

/// In-place hybrid-to-pressure interpolation (2D Fortran column-major).
#[pyfunction]
#[pyo3(signature = (dati, dato, hbcofa, hbcofb, p0, plevo, intyp, psfc, spvl, kxtrp, nlevi=0, ncol=0, nlevo=0))]
#[allow(clippy::too_many_arguments)]
fn dvinth2p_nodes_pa_into<'py>(
    py: Python<'py>,
    dati: &Bound<'py, PyAny>,
    dato: PyReadwriteArray2<'py, f64>,
    hbcofa: &Bound<'py, PyAny>,
    hbcofb: &Bound<'py, PyAny>,
    p0: f64,
    plevo: &Bound<'py, PyAny>,
    intyp: i32,
    psfc: &Bound<'py, PyAny>,
    spvl: f64,
    kxtrp: i32,
    nlevi: isize,
    ncol: isize,
    nlevo: isize,
) -> PyResult<()> {
    let dati_f = extract_f64_2d_f(py, dati, "dati")?;
    let hbcofa_v = extract_f64_1d(py, hbcofa, "hbcofa")?;
    let hbcofb_v = extract_f64_1d(py, hbcofb, "hbcofb")?;
    let plevo_v = extract_f64_1d(py, plevo, "plevo")?;
    let psfc_v = extract_f64_1d(py, psfc, "psfc")?;

    let (d0, d1) = dati_f.shape();
    let dati_s = dati_f.as_slice();
    let hbcofa_s = hbcofa_v.as_slice();
    let hbcofb_s = hbcofb_v.as_slice();
    let plevo_s = plevo_v.as_slice();
    let psfc_s = psfc_v.as_slice();
    let dato_shape = dato.shape().to_vec();
    let nlevi_u = if nlevi == 0 {
        d0
    } else {
        nonneg_dim(nlevi, "nlevi")?
    };
    let ncol_u = if ncol == 0 {
        d1
    } else {
        nonneg_dim(ncol, "ncol")?
    };
    let nlevo_u = if nlevo == 0 {
        plevo_s.len()
    } else {
        nonneg_dim(nlevo, "nlevo")?
    };

    if d0 != nlevi_u
        || d1 != ncol_u
        || dato_shape[0] != nlevo_u
        || dato_shape[1] != ncol_u
        || hbcofa_s.len() != nlevi_u
        || hbcofb_s.len() != nlevi_u
        || plevo_s.len() != nlevo_u
        || psfc_s.len() != ncol_u
    {
        return Err(PyValueError::new_err(
            "vinth2p_nodes_pa_into input shapes are inconsistent",
        ));
    }

    with_rw_2d_f_order(dato, nlevo_u, ncol_u, |out_slice| {
        maybe_detach(py, ncol_u * nlevo_u.max(nlevi_u), || {
            rs_vinth2p_nodes_pa(
                dati_s, out_slice, hbcofa_s, hbcofb_s, p0, plevo_s, intyp, psfc_s, spvl, kxtrp,
                nlevi_u, ncol_u,
            )
        })
    })
}

/// Return-allocating ECMWF hybrid-to-pressure interpolation (2D Fortran column-major).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn dvinth2p_ecmwf_nodes_pa<'py>(
    py: Python<'py>,
    dati: &Bound<'py, PyAny>,
    hbcofa: &Bound<'py, PyAny>,
    hbcofb: &Bound<'py, PyAny>,
    p0: f64,
    plevo: &Bound<'py, PyAny>,
    intyp: i32,
    psfc: &Bound<'py, PyAny>,
    spvl: f64,
    kxtrp: i32,
    varflg: i32,
    tbot: &Bound<'py, PyAny>,
    phis: &Bound<'py, PyAny>,
) -> PyResult<Py<PyArray2<f64>>> {
    let dati_f = extract_f64_2d_f(py, dati, "dati")?;
    let hbcofa_v = extract_f64_1d(py, hbcofa, "hbcofa")?;
    let hbcofb_v = extract_f64_1d(py, hbcofb, "hbcofb")?;
    let plevo_v = extract_f64_1d(py, plevo, "plevo")?;
    let psfc_v = extract_f64_1d(py, psfc, "psfc")?;
    let tbot_v = extract_f64_1d(py, tbot, "tbot")?;
    let phis_v = extract_f64_1d(py, phis, "phis")?;

    let (nlevi, ncol) = dati_f.shape();
    let dati_s = dati_f.as_slice();
    let hbcofa_s = hbcofa_v.as_slice();
    let hbcofb_s = hbcofb_v.as_slice();
    let plevo_s = plevo_v.as_slice();
    let psfc_s = psfc_v.as_slice();
    let tbot_s = tbot_v.as_slice();
    let phis_s = phis_v.as_slice();
    let nlevo = plevo_s.len();
    if hbcofa_s.len() != nlevi
        || hbcofb_s.len() != nlevi
        || psfc_s.len() != ncol
        || tbot_s.len() != ncol
        || phis_s.len() != ncol
    {
        return Err(PyValueError::new_err(
            "vinth2p_ecmwf_nodes_pa input shapes are inconsistent",
        ));
    }

    // SAFETY: `rs_vinth2p_ecmwf_nodes_pa_uninit` initializes every element in `nlevo * ncol`.
    unsafe {
        alloc_f_array2_uninit(py, nlevo, ncol, |out| {
            maybe_detach(py, ncol * nlevo.max(nlevi), || {
                rs_vinth2p_ecmwf_nodes_pa_uninit(
                    dati_s, out, hbcofa_s, hbcofb_s, p0, plevo_s, intyp, psfc_s, spvl, kxtrp,
                    varflg, tbot_s, phis_s, nlevi, ncol,
                )
            })
        })
    }
}

/// In-place ECMWF hybrid-to-pressure interpolation (2D Fortran column-major).
#[pyfunction]
#[pyo3(signature = (dati, dato, hbcofa, hbcofb, p0, plevo, intyp, psfc, spvl, kxtrp, varflg, tbot, phis, nlevi=0, ncol=0, nlevo=0))]
#[allow(clippy::too_many_arguments)]
fn dvinth2p_ecmwf_nodes_pa_into<'py>(
    py: Python<'py>,
    dati: &Bound<'py, PyAny>,
    dato: PyReadwriteArray2<'py, f64>,
    hbcofa: &Bound<'py, PyAny>,
    hbcofb: &Bound<'py, PyAny>,
    p0: f64,
    plevo: &Bound<'py, PyAny>,
    intyp: i32,
    psfc: &Bound<'py, PyAny>,
    spvl: f64,
    kxtrp: i32,
    varflg: i32,
    tbot: &Bound<'py, PyAny>,
    phis: &Bound<'py, PyAny>,
    nlevi: isize,
    ncol: isize,
    nlevo: isize,
) -> PyResult<()> {
    let dati_f = extract_f64_2d_f(py, dati, "dati")?;
    let hbcofa_v = extract_f64_1d(py, hbcofa, "hbcofa")?;
    let hbcofb_v = extract_f64_1d(py, hbcofb, "hbcofb")?;
    let plevo_v = extract_f64_1d(py, plevo, "plevo")?;
    let psfc_v = extract_f64_1d(py, psfc, "psfc")?;
    let tbot_v = extract_f64_1d(py, tbot, "tbot")?;
    let phis_v = extract_f64_1d(py, phis, "phis")?;

    let (d0, d1) = dati_f.shape();
    let dati_s = dati_f.as_slice();
    let hbcofa_s = hbcofa_v.as_slice();
    let hbcofb_s = hbcofb_v.as_slice();
    let plevo_s = plevo_v.as_slice();
    let psfc_s = psfc_v.as_slice();
    let tbot_s = tbot_v.as_slice();
    let phis_s = phis_v.as_slice();
    let dato_shape = dato.shape().to_vec();
    let nlevi_u = if nlevi == 0 {
        d0
    } else {
        nonneg_dim(nlevi, "nlevi")?
    };
    let ncol_u = if ncol == 0 {
        d1
    } else {
        nonneg_dim(ncol, "ncol")?
    };
    let nlevo_u = if nlevo == 0 {
        plevo_s.len()
    } else {
        nonneg_dim(nlevo, "nlevo")?
    };

    if d0 != nlevi_u
        || d1 != ncol_u
        || dato_shape[0] != nlevo_u
        || dato_shape[1] != ncol_u
        || hbcofa_s.len() != nlevi_u
        || hbcofb_s.len() != nlevi_u
        || plevo_s.len() != nlevo_u
        || psfc_s.len() != ncol_u
        || tbot_s.len() != ncol_u
        || phis_s.len() != ncol_u
    {
        return Err(PyValueError::new_err(
            "vinth2p_ecmwf_nodes_pa_into input shapes are inconsistent",
        ));
    }

    with_rw_2d_f_order(dato, nlevo_u, ncol_u, |out_slice| {
        maybe_detach(py, ncol_u * nlevo_u.max(nlevi_u), || {
            rs_vinth2p_ecmwf_nodes_pa(
                dati_s, out_slice, hbcofa_s, hbcofb_s, p0, plevo_s, intyp, psfc_s, spvl, kxtrp,
                varflg, tbot_s, phis_s, nlevi_u, ncol_u,
            )
        })
    })
}

/// Return hybrid layer thicknesses `(nlevo, ncol)` in Fortran column-major order.
#[pyfunction]
#[pyo3(signature = (psfc, hbcofa, hbcofb, p0, nlevo=0, ncol=0, nlev=0))]
#[allow(clippy::too_many_arguments)]
fn ddelta_pressure_hybrid_pa<'py>(
    py: Python<'py>,
    psfc: &Bound<'py, PyAny>,
    hbcofa: &Bound<'py, PyAny>,
    hbcofb: &Bound<'py, PyAny>,
    p0: f64,
    nlevo: isize,
    ncol: isize,
    nlev: isize,
) -> PyResult<Py<PyArray2<f64>>> {
    let psfc_v = extract_f64_1d(py, psfc, "psfc")?;
    let hbcofa_v = extract_f64_1d(py, hbcofa, "hbcofa")?;
    let hbcofb_v = extract_f64_1d(py, hbcofb, "hbcofb")?;

    let psfc_s = psfc_v.as_slice();
    let hbcofa_s = hbcofa_v.as_slice();
    let hbcofb_s = hbcofb_v.as_slice();
    let ncol_u = if ncol == 0 {
        psfc_s.len()
    } else {
        nonneg_dim(ncol, "ncol")?
    };
    let nlev_u = if nlev == 0 {
        hbcofa_s.len()
    } else {
        nonneg_dim(nlev, "nlev")?
    };
    let nlevo_u = if nlevo == 0 {
        nlev_u.saturating_sub(1)
    } else {
        nonneg_dim(nlevo, "nlevo")?
    };

    if nlev_u == 0 || psfc_s.len() != ncol_u || hbcofa_s.len() != nlev_u || hbcofb_s.len() != nlev_u
    {
        return Err(PyValueError::new_err(
            "delta_pressure_hybrid input shapes are inconsistent",
        ));
    }

    // SAFETY: `rs_delta_pressure_hybrid_pa_uninit` initializes every element in `nlevo_u * ncol_u`.
    unsafe {
        alloc_f_array2_uninit(py, nlevo_u, ncol_u, |dph| {
            maybe_detach(py, nlevo_u * ncol_u, || {
                rs_delta_pressure_hybrid_pa_uninit(
                    psfc_s, dph, hbcofa_s, hbcofb_s, p0, ncol_u, nlev_u, nlevo_u,
                )
            })
        })
    }
}

/// Write hybrid layer thicknesses `(nlevo, ncol)` into a provided Fortran column-major buffer.
#[pyfunction]
#[pyo3(signature = (psfc, dph, hbcofa, hbcofb, p0, nlevo=0, ncol=0, nlev=0))]
#[allow(clippy::too_many_arguments)]
fn ddelta_pressure_hybrid_pa_into<'py>(
    py: Python<'py>,
    psfc: &Bound<'py, PyAny>,
    dph: PyReadwriteArray2<'py, f64>,
    hbcofa: &Bound<'py, PyAny>,
    hbcofb: &Bound<'py, PyAny>,
    p0: f64,
    nlevo: isize,
    ncol: isize,
    nlev: isize,
) -> PyResult<()> {
    let psfc_v = extract_f64_1d(py, psfc, "psfc")?;
    let hbcofa_v = extract_f64_1d(py, hbcofa, "hbcofa")?;
    let hbcofb_v = extract_f64_1d(py, hbcofb, "hbcofb")?;

    let psfc_s = psfc_v.as_slice();
    let hbcofa_s = hbcofa_v.as_slice();
    let hbcofb_s = hbcofb_v.as_slice();
    let dph_shape = dph.shape().to_vec();
    let ncol_u = if ncol == 0 {
        psfc_s.len()
    } else {
        nonneg_dim(ncol, "ncol")?
    };
    let nlev_u = if nlev == 0 {
        hbcofa_s.len()
    } else {
        nonneg_dim(nlev, "nlev")?
    };
    let nlevo_u = if nlevo == 0 {
        dph_shape[0]
    } else {
        nonneg_dim(nlevo, "nlevo")?
    };

    if psfc_s.len() != ncol_u
        || dph_shape[0] != nlevo_u
        || dph_shape[1] != ncol_u
        || hbcofa_s.len() != nlev_u
        || hbcofb_s.len() != nlev_u
    {
        return Err(PyValueError::new_err(
            "delta_pressure_hybrid_into input shapes are inconsistent",
        ));
    }

    with_rw_2d_f_order(dph, nlevo_u, ncol_u, |dph_slice| {
        maybe_detach(py, nlevo_u * ncol_u, || {
            rs_delta_pressure_hybrid_pa(
                psfc_s, dph_slice, hbcofa_s, hbcofb_s, p0, ncol_u, nlev_u, nlevo_u,
            )
        })
    })
}

/// Return hybrid-level pressures `(nlev, ncol)` in Fortran column-major order.
#[pyfunction]
#[pyo3(signature = (psfc, hbcofa, hbcofb, p0, ncol=0, nlev=0))]
fn dpressure_at_hybrid_levels_pa<'py>(
    py: Python<'py>,
    psfc: &Bound<'py, PyAny>,
    hbcofa: &Bound<'py, PyAny>,
    hbcofb: &Bound<'py, PyAny>,
    p0: f64,
    ncol: isize,
    nlev: isize,
) -> PyResult<Py<PyArray2<f64>>> {
    let psfc_v = extract_f64_1d(py, psfc, "psfc")?;
    let hbcofa_v = extract_f64_1d(py, hbcofa, "hbcofa")?;
    let hbcofb_v = extract_f64_1d(py, hbcofb, "hbcofb")?;

    let psfc_s = psfc_v.as_slice();
    let hbcofa_s = hbcofa_v.as_slice();
    let hbcofb_s = hbcofb_v.as_slice();
    let ncol_u = if ncol == 0 {
        psfc_s.len()
    } else {
        nonneg_dim(ncol, "ncol")?
    };
    let nlev_u = if nlev == 0 {
        hbcofa_s.len()
    } else {
        nonneg_dim(nlev, "nlev")?
    };

    if psfc_s.len() != ncol_u || hbcofa_s.len() != nlev_u || hbcofb_s.len() != nlev_u {
        return Err(PyValueError::new_err(
            "pressure_at_hybrid_levels input shapes are inconsistent",
        ));
    }

    // SAFETY: `rs_pressure_at_hybrid_levels_pa_uninit` initializes every element in `nlev_u * ncol_u`.
    unsafe {
        alloc_f_array2_uninit(py, nlev_u, ncol_u, |pressure| {
            maybe_detach(py, nlev_u * ncol_u, || {
                rs_pressure_at_hybrid_levels_pa_uninit(
                    psfc_s, pressure, hbcofa_s, hbcofb_s, p0, ncol_u, nlev_u,
                )
            })
        })
    }
}

/// Write hybrid-level pressures `(nlev, ncol)` into a provided Fortran column-major buffer.
#[pyfunction]
#[pyo3(signature = (psfc, pressure, hbcofa, hbcofb, p0, ncol=0, nlev=0))]
#[allow(clippy::too_many_arguments)]
fn dpressure_at_hybrid_levels_pa_into<'py>(
    py: Python<'py>,
    psfc: &Bound<'py, PyAny>,
    pressure: PyReadwriteArray2<'py, f64>,
    hbcofa: &Bound<'py, PyAny>,
    hbcofb: &Bound<'py, PyAny>,
    p0: f64,
    ncol: isize,
    nlev: isize,
) -> PyResult<()> {
    let psfc_v = extract_f64_1d(py, psfc, "psfc")?;
    let hbcofa_v = extract_f64_1d(py, hbcofa, "hbcofa")?;
    let hbcofb_v = extract_f64_1d(py, hbcofb, "hbcofb")?;

    let psfc_s = psfc_v.as_slice();
    let hbcofa_s = hbcofa_v.as_slice();
    let hbcofb_s = hbcofb_v.as_slice();
    let p_shape = pressure.shape().to_vec();
    let ncol_u = if ncol == 0 {
        psfc_s.len()
    } else {
        nonneg_dim(ncol, "ncol")?
    };
    let nlev_u = if nlev == 0 {
        hbcofa_s.len()
    } else {
        nonneg_dim(nlev, "nlev")?
    };

    if psfc_s.len() != ncol_u
        || p_shape[0] != nlev_u
        || p_shape[1] != ncol_u
        || hbcofa_s.len() != nlev_u
        || hbcofb_s.len() != nlev_u
    {
        return Err(PyValueError::new_err(
            "pressure_at_hybrid_levels_into input shapes are inconsistent",
        ));
    }

    with_rw_2d_f_order(pressure, nlev_u, ncol_u, |p_slice| {
        maybe_detach(py, nlev_u * ncol_u, || {
            rs_pressure_at_hybrid_levels_pa(psfc_s, p_slice, hbcofa_s, hbcofb_s, p0, ncol_u, nlev_u)
        })
    })
}

/// In-place C-order geopotential-height kernel over flat `(nouter * nlev * ninner)` buffers.
#[pyfunction]
#[pyo3(signature = (temp_flat, q_flat, z3_flat, psfc, phis, hyai, hybi, p0, nouter=0, nlev=0, ninner=0))]
#[allow(clippy::too_many_arguments)]
fn dgeopotential_height_hybrid_corder_pa_into<'py>(
    py: Python<'py>,
    temp_flat: &Bound<'py, PyAny>,
    q_flat: &Bound<'py, PyAny>,
    z3_flat: PyReadwriteArray1<'py, f64>,
    psfc: &Bound<'py, PyAny>,
    phis: &Bound<'py, PyAny>,
    hyai: &Bound<'py, PyAny>,
    hybi: &Bound<'py, PyAny>,
    p0: f64,
    nouter: isize,
    nlev: isize,
    ninner: isize,
) -> PyResult<()> {
    let t_v = extract_f64_1d(py, temp_flat, "temp_flat")?;
    let q_v = extract_f64_1d(py, q_flat, "q_flat")?;
    let psfc_v = extract_f64_1d(py, psfc, "psfc")?;
    let phis_v = extract_f64_1d(py, phis, "phis")?;
    let hyai_v = extract_f64_1d(py, hyai, "hyai")?;
    let hybi_v = extract_f64_1d(py, hybi, "hybi")?;

    let t_s = t_v.as_slice();
    let q_s = q_v.as_slice();
    let psfc_s = psfc_v.as_slice();
    let phis_s = phis_v.as_slice();
    let hyai_s = hyai_v.as_slice();
    let hybi_s = hybi_v.as_slice();
    let nouter_u = nonneg_dim(nouter, "nouter")?;
    let nlev_u = nonneg_dim(nlev, "nlev")?;
    let ninner_u = nonneg_dim(ninner, "ninner")?;
    let total = checked_mul_dims3(
        nouter_u,
        nlev_u,
        ninner_u,
        "dgeopotential_height_hybrid_corder_pa_into",
    )?;
    let cols = checked_mul_dims(
        nouter_u,
        ninner_u,
        "dgeopotential_height_hybrid_corder_pa_into",
    )?;

    if t_s.len() != total
        || q_s.len() != total
        || z3_flat.shape()[0] != total
        || psfc_s.len() != cols
        || phis_s.len() != cols
        || hyai_s.len() != nlev_u + 1
        || hybi_s.len() != nlev_u + 1
    {
        return Err(PyValueError::new_err(
            "geopotential_height_hybrid_corder input shapes are inconsistent",
        ));
    }

    with_rw_1d_c_order(z3_flat, total, |z3_slice| {
        maybe_detach(py, total, || {
            rs_geopotential_height_hybrid_corder_pa(
                t_s, q_s, z3_slice, psfc_s, phis_s, hyai_s, hybi_s, p0, nouter_u, nlev_u, ninner_u,
            )
        })
    })
}

/// Return-allocating sigma-to-hybrid interpolation (2D Fortran column-major).
#[pyfunction]
#[pyo3(signature = (dati, sigmai, sigmao, intyp, spvl, nlevo=0, nlevi=0, ncol=0))]
#[allow(clippy::too_many_arguments)]
fn dsigma2hybrid_nodes<'py>(
    py: Python<'py>,
    dati: &Bound<'py, PyAny>,
    sigmai: &Bound<'py, PyAny>,
    sigmao: &Bound<'py, PyAny>,
    intyp: i32,
    spvl: f64,
    nlevo: isize,
    nlevi: isize,
    ncol: isize,
) -> PyResult<Py<PyArray2<f64>>> {
    let dati_f = extract_f64_2d_f(py, dati, "dati")?;
    let sigmai_v = extract_f64_1d(py, sigmai, "sigmai")?;
    let sigmao_f = extract_f64_2d_f(py, sigmao, "sigmao")?;

    let (d0, d1) = dati_f.shape();
    let (s0, s1) = sigmao_f.shape();
    let dati_s = dati_f.as_slice();
    let sigmai_s = sigmai_v.as_slice();
    let sigmao_s = sigmao_f.as_slice();
    let nlevi_u = if nlevi == 0 {
        d0
    } else {
        nonneg_dim(nlevi, "nlevi")?
    };
    let ncol_u = if ncol == 0 {
        d1
    } else {
        nonneg_dim(ncol, "ncol")?
    };
    let nlevo_u = if nlevo == 0 {
        s0
    } else {
        nonneg_dim(nlevo, "nlevo")?
    };

    if d0 != nlevi_u || d1 != ncol_u || sigmai_s.len() != nlevi_u || s0 != nlevo_u || s1 != ncol_u {
        return Err(PyValueError::new_err(
            "sigma2hybrid input shapes are inconsistent",
        ));
    }

    // SAFETY: `rs_sigma2hybrid_nodes_uninit` initializes every element in `nlevo_u * ncol_u`.
    unsafe {
        alloc_f_array2_uninit(py, nlevo_u, ncol_u, |out| {
            maybe_detach(py, ncol_u * nlevo_u.max(nlevi_u), || {
                rs_sigma2hybrid_nodes_uninit(
                    dati_s, out, sigmai_s, sigmao_s, intyp, spvl, nlevi_u, ncol_u, nlevo_u,
                )
            })
        })
    }
}

/// In-place sigma-to-hybrid interpolation (2D Fortran column-major).
#[pyfunction]
#[pyo3(signature = (dati, dato, sigmai, sigmao, intyp, spvl, nlevo=0, nlevi=0, ncol=0))]
#[allow(clippy::too_many_arguments)]
fn dsigma2hybrid_nodes_into<'py>(
    py: Python<'py>,
    dati: &Bound<'py, PyAny>,
    dato: PyReadwriteArray2<'py, f64>,
    sigmai: &Bound<'py, PyAny>,
    sigmao: &Bound<'py, PyAny>,
    intyp: i32,
    spvl: f64,
    nlevo: isize,
    nlevi: isize,
    ncol: isize,
) -> PyResult<()> {
    let dati_f = extract_f64_2d_f(py, dati, "dati")?;
    let sigmai_v = extract_f64_1d(py, sigmai, "sigmai")?;
    let sigmao_f = extract_f64_2d_f(py, sigmao, "sigmao")?;

    let (d0, d1) = dati_f.shape();
    let (s0, s1) = sigmao_f.shape();
    let dati_s = dati_f.as_slice();
    let sigmai_s = sigmai_v.as_slice();
    let sigmao_s = sigmao_f.as_slice();
    let dato_shape = dato.shape().to_vec();
    let nlevi_u = if nlevi == 0 {
        d0
    } else {
        nonneg_dim(nlevi, "nlevi")?
    };
    let ncol_u = if ncol == 0 {
        d1
    } else {
        nonneg_dim(ncol, "ncol")?
    };
    let nlevo_u = if nlevo == 0 {
        dato_shape[0]
    } else {
        nonneg_dim(nlevo, "nlevo")?
    };

    if d0 != nlevi_u
        || d1 != ncol_u
        || dato_shape[0] != nlevo_u
        || dato_shape[1] != ncol_u
        || sigmai_s.len() != nlevi_u
        || s0 != nlevo_u
        || s1 != ncol_u
    {
        return Err(PyValueError::new_err(
            "sigma2hybrid_into input shapes are inconsistent",
        ));
    }

    with_rw_2d_f_order(dato, nlevo_u, ncol_u, |out_slice| {
        maybe_detach(py, ncol_u * nlevo_u.max(nlevi_u), || {
            rs_sigma2hybrid_nodes(
                dati_s, out_slice, sigmai_s, sigmao_s, intyp, spvl, nlevi_u, ncol_u, nlevo_u,
            )
        })
    })
}

/// In-place C-order sigma-to-hybrid interpolation over flat `(nouter * nlevi * ninner)` buffers.
#[pyfunction]
#[pyo3(signature = (dati_flat, dato_flat, sigmai, hyam, hybm, p0, psfc, intyp, spvl, nouter, ninner, nlevo, nlevi=0))]
#[allow(clippy::too_many_arguments)]
fn dsigma2hybrid_nodes_corder_into<'py>(
    py: Python<'py>,
    dati_flat: &Bound<'py, PyAny>,
    dato_flat: PyReadwriteArray1<'py, f64>,
    sigmai: &Bound<'py, PyAny>,
    hyam: &Bound<'py, PyAny>,
    hybm: &Bound<'py, PyAny>,
    p0: f64,
    psfc: &Bound<'py, PyAny>,
    intyp: i32,
    spvl: f64,
    nouter: isize,
    ninner: isize,
    nlevo: isize,
    nlevi: isize,
) -> PyResult<()> {
    let dati_v = extract_f64_1d(py, dati_flat, "dati_flat")?;
    let sigmai_v = extract_f64_1d(py, sigmai, "sigmai")?;
    let hyam_v = extract_f64_1d(py, hyam, "hyam")?;
    let hybm_v = extract_f64_1d(py, hybm, "hybm")?;
    let psfc_v = extract_f64_1d(py, psfc, "psfc")?;

    let dati_s = dati_v.as_slice();
    let sigmai_s = sigmai_v.as_slice();
    let hyam_s = hyam_v.as_slice();
    let hybm_s = hybm_v.as_slice();
    let psfc_s = psfc_v.as_slice();
    let nouter_u = nonneg_dim(nouter, "nouter")?;
    let ninner_u = nonneg_dim(ninner, "ninner")?;
    let nlevo_u = nonneg_dim(nlevo, "nlevo")?;
    let nlevi_u = if nlevi == 0 {
        sigmai_s.len()
    } else {
        nonneg_dim(nlevi, "nlevi")?
    };

    let cols = checked_mul_dims(nouter_u, ninner_u, "dsigma2hybrid_nodes_corder_into")?;
    let in_len = checked_mul_dims3(
        nouter_u,
        nlevi_u,
        ninner_u,
        "dsigma2hybrid_nodes_corder_into",
    )?;
    let out_len = checked_mul_dims3(
        nouter_u,
        nlevo_u,
        ninner_u,
        "dsigma2hybrid_nodes_corder_into",
    )?;
    if sigmai_s.len() != nlevi_u
        || hyam_s.len() != nlevo_u
        || hybm_s.len() != nlevo_u
        || psfc_s.len() != cols
        || dati_s.len() != in_len
        || dato_flat.shape()[0] != out_len
    {
        return Err(PyValueError::new_err(
            "sigma2hybrid_corder input shapes are inconsistent",
        ));
    }

    with_rw_1d_c_order(dato_flat, out_len, |out_slice| {
        maybe_detach(py, cols.saturating_mul(nlevo_u.max(nlevi_u)), || {
            rs_sigma2hybrid_nodes_corder(
                dati_s, out_slice, sigmai_s, hyam_s, hybm_s, p0, psfc_s, intyp, spvl, nouter_u,
                nlevi_u, ninner_u, nlevo_u,
            )
        })
    })
}

/// In-place C-order hybrid-to-pressure interpolation over flat `(nouter * nlevi * ninner)` buffers.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn dvinth2p_nodes_corder_pa_into<'py>(
    py: Python<'py>,
    dati_flat: &Bound<'py, PyAny>,
    dato_flat: PyReadwriteArray1<'py, f64>,
    hbcofa: &Bound<'py, PyAny>,
    hbcofb: &Bound<'py, PyAny>,
    p0: f64,
    plevo: &Bound<'py, PyAny>,
    intyp: i32,
    psfc: &Bound<'py, PyAny>,
    spvl: f64,
    kxtrp: i32,
    nouter: isize,
    ninner: isize,
) -> PyResult<()> {
    let dati_v = extract_f64_1d(py, dati_flat, "dati_flat")?;
    let hbcofa_v = extract_f64_1d(py, hbcofa, "hbcofa")?;
    let hbcofb_v = extract_f64_1d(py, hbcofb, "hbcofb")?;
    let plevo_v = extract_f64_1d(py, plevo, "plevo")?;
    let psfc_v = extract_f64_1d(py, psfc, "psfc")?;

    let dati_s = dati_v.as_slice();
    let hbcofa_s = hbcofa_v.as_slice();
    let hbcofb_s = hbcofb_v.as_slice();
    let plevo_s = plevo_v.as_slice();
    let psfc_s = psfc_v.as_slice();
    let nouter_u = nonneg_dim(nouter, "nouter")?;
    let ninner_u = nonneg_dim(ninner, "ninner")?;
    let nlevi_u = hbcofa_s.len();
    let nlevo_u = plevo_s.len();
    let cols = checked_mul_dims(nouter_u, ninner_u, "dvinth2p_nodes_corder_pa_into")?;
    let in_len = checked_mul_dims3(nouter_u, nlevi_u, ninner_u, "dvinth2p_nodes_corder_pa_into")?;
    let out_len = checked_mul_dims3(nouter_u, nlevo_u, ninner_u, "dvinth2p_nodes_corder_pa_into")?;

    if hbcofb_s.len() != nlevi_u
        || psfc_s.len() != cols
        || dati_s.len() != in_len
        || dato_flat.shape()[0] != out_len
    {
        return Err(PyValueError::new_err(
            "vinth2p_nodes_corder input shapes are inconsistent",
        ));
    }

    with_rw_1d_c_order(dato_flat, out_len, |out_slice| {
        maybe_detach(py, cols.saturating_mul(nlevo_u.max(nlevi_u)), || {
            rs_vinth2p_nodes_corder_pa(
                dati_s, out_slice, hbcofa_s, hbcofb_s, p0, plevo_s, intyp, psfc_s, spvl, kxtrp,
                nouter_u, nlevi_u, ninner_u,
            )
        })
    })
}

/// In-place C-order ECMWF hybrid-to-pressure interpolation over flat buffers.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn dvinth2p_ecmwf_nodes_corder_pa_into<'py>(
    py: Python<'py>,
    dati_flat: &Bound<'py, PyAny>,
    dato_flat: PyReadwriteArray1<'py, f64>,
    hbcofa: &Bound<'py, PyAny>,
    hbcofb: &Bound<'py, PyAny>,
    p0: f64,
    plevo: &Bound<'py, PyAny>,
    intyp: i32,
    psfc: &Bound<'py, PyAny>,
    spvl: f64,
    kxtrp: i32,
    nouter: isize,
    ninner: isize,
    varflg: i32,
    tbot: &Bound<'py, PyAny>,
    phis: &Bound<'py, PyAny>,
) -> PyResult<()> {
    let dati_v = extract_f64_1d(py, dati_flat, "dati_flat")?;
    let hbcofa_v = extract_f64_1d(py, hbcofa, "hbcofa")?;
    let hbcofb_v = extract_f64_1d(py, hbcofb, "hbcofb")?;
    let plevo_v = extract_f64_1d(py, plevo, "plevo")?;
    let psfc_v = extract_f64_1d(py, psfc, "psfc")?;
    let tbot_v = extract_f64_1d(py, tbot, "tbot")?;
    let phis_v = extract_f64_1d(py, phis, "phis")?;

    let dati_s = dati_v.as_slice();
    let hbcofa_s = hbcofa_v.as_slice();
    let hbcofb_s = hbcofb_v.as_slice();
    let plevo_s = plevo_v.as_slice();
    let psfc_s = psfc_v.as_slice();
    let tbot_s = tbot_v.as_slice();
    let phis_s = phis_v.as_slice();
    let nouter_u = nonneg_dim(nouter, "nouter")?;
    let ninner_u = nonneg_dim(ninner, "ninner")?;
    let nlevi_u = hbcofa_s.len();
    let nlevo_u = plevo_s.len();
    let cols = checked_mul_dims(nouter_u, ninner_u, "dvinth2p_ecmwf_nodes_corder_pa_into")?;
    let in_len = checked_mul_dims3(
        nouter_u,
        nlevi_u,
        ninner_u,
        "dvinth2p_ecmwf_nodes_corder_pa_into",
    )?;
    let out_len = checked_mul_dims3(
        nouter_u,
        nlevo_u,
        ninner_u,
        "dvinth2p_ecmwf_nodes_corder_pa_into",
    )?;

    if hbcofb_s.len() != nlevi_u
        || psfc_s.len() != cols
        || tbot_s.len() != cols
        || phis_s.len() != cols
        || dati_s.len() != in_len
        || dato_flat.shape()[0] != out_len
    {
        return Err(PyValueError::new_err(
            "vinth2p_ecmwf_nodes_corder input shapes are inconsistent",
        ));
    }

    with_rw_1d_c_order(dato_flat, out_len, |out_slice| {
        maybe_detach(py, cols.saturating_mul(nlevo_u.max(nlevi_u)), || {
            rs_vinth2p_ecmwf_nodes_corder_pa(
                dati_s, out_slice, hbcofa_s, hbcofb_s, p0, plevo_s, intyp, psfc_s, spvl, kxtrp,
                nouter_u, nlevi_u, ninner_u, varflg, tbot_s, phis_s,
            )
        })
    })
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(dvinth2p_nodes_pa, m)?)?;
    m.add_function(wrap_pyfunction!(dvinth2p_nodes_pa_into, m)?)?;
    m.add_function(wrap_pyfunction!(dvinth2p_ecmwf_nodes_pa, m)?)?;
    m.add_function(wrap_pyfunction!(dvinth2p_ecmwf_nodes_pa_into, m)?)?;
    m.add_function(wrap_pyfunction!(ddelta_pressure_hybrid_pa, m)?)?;
    m.add_function(wrap_pyfunction!(ddelta_pressure_hybrid_pa_into, m)?)?;
    m.add_function(wrap_pyfunction!(dpressure_at_hybrid_levels_pa, m)?)?;
    m.add_function(wrap_pyfunction!(dpressure_at_hybrid_levels_pa_into, m)?)?;
    m.add_function(wrap_pyfunction!(
        dgeopotential_height_hybrid_corder_pa_into,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(dsigma2hybrid_nodes, m)?)?;
    m.add_function(wrap_pyfunction!(dsigma2hybrid_nodes_into, m)?)?;
    m.add_function(wrap_pyfunction!(dsigma2hybrid_nodes_corder_into, m)?)?;
    m.add_function(wrap_pyfunction!(dvinth2p_nodes_corder_pa_into, m)?)?;
    m.add_function(wrap_pyfunction!(dvinth2p_ecmwf_nodes_corder_pa_into, m)?)?;
    Ok(())
}
