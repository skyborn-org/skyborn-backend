//! PyO3 bindings for `skyborn-dynamics::growth_rate` (`dbarot_growth_rate_1d`,
//! `dbaroc_growth_rate_1d`, `dbaroc_growth_rate_profiles`).

use std::mem::MaybeUninit;

use numpy::{
    PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArray,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use skyborn_dynamics::growth_rate::{
    dbaroc_growth_rate_1d as rs_dbaroc_growth_rate_1d,
    dbaroc_growth_rate_profiles_layout_uninit as rs_dbaroc_growth_rate_profiles_layout_uninit,
    dbarot_growth_rate_1d as rs_dbarot_growth_rate_1d, ProfileMatrixView, NWAVENUMBERS,
};

use crate::maybe_detach;

enum F64Seq<'py> {
    Borrowed(PyReadonlyArray1<'py, f64>),
    Owned(Vec<f64>),
}

impl<'py> F64Seq<'py> {
    #[inline]
    fn as_slice(&self) -> &[f64] {
        match self {
            Self::Borrowed(a) => a.as_slice().unwrap_or(&[]),
            Self::Owned(v) => v.as_slice(),
        }
    }
}

fn extract_f64_1d<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<F64Seq<'py>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'py, f64>>() {
        if arr.as_slice().is_ok() {
            return Ok(F64Seq::Borrowed(arr));
        }
        return Ok(F64Seq::Owned(arr.as_array().iter().copied().collect()));
    }
    if let Ok(arr32) = obj.extract::<PyReadonlyArray1<'py, f32>>() {
        return Ok(F64Seq::Owned(
            arr32.as_array().iter().map(|&v| v as f64).collect(),
        ));
    }
    if let Ok(untyped) = obj.cast::<PyUntypedArray>() {
        if untyped.ndim() != 1 {
            return Err(PyValueError::new_err(format!("{name} must be a 1D array")));
        }
    }
    let np = py.import("numpy")?;
    let arr_obj = np.call_method1("asarray", (obj, np.getattr("float64")?))?;
    let arr = arr_obj
        .extract::<PyReadonlyArray1<'py, f64>>()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a 1D array")))?;
    Ok(F64Seq::Owned(arr.as_array().iter().copied().collect()))
}

enum F64Mat2D<'py> {
    BorrowedF {
        arr: PyReadonlyArray2<'py, f64>,
        shape: (usize, usize),
    },
    BorrowedC {
        arr: PyReadonlyArray2<'py, f64>,
        shape: (usize, usize),
    },
    OwnedF {
        buf: Vec<f64>,
        shape: (usize, usize),
    },
}

impl<'py> F64Mat2D<'py> {
    #[inline]
    fn shape(&self) -> (usize, usize) {
        match self {
            Self::BorrowedF { shape, .. }
            | Self::BorrowedC { shape, .. }
            | Self::OwnedF { shape, .. } => *shape,
        }
    }

    #[inline]
    fn as_view(&self) -> ProfileMatrixView<'_> {
        match self {
            Self::BorrowedF { arr, shape } => ProfileMatrixView {
                data: arr.as_array().reversed_axes().to_slice().unwrap_or(&[]),
                nlev: shape.0,
                nprofile: shape.1,
                is_f_order: true,
            },
            Self::BorrowedC { arr, shape } => ProfileMatrixView {
                data: arr.as_slice().unwrap_or(&[]),
                nlev: shape.0,
                nprofile: shape.1,
                is_f_order: false,
            },
            Self::OwnedF { buf, shape } => ProfileMatrixView {
                data: buf.as_slice(),
                nlev: shape.0,
                nprofile: shape.1,
                is_f_order: true,
            },
        }
    }
}

fn pack_2d_f_order<T: Copy + Into<f64>>(arr: &numpy::ndarray::ArrayView2<'_, T>) -> Vec<f64> {
    let (r, c) = (arr.shape()[0], arr.shape()[1]);
    let mut out = Vec::with_capacity(r * c);
    for j in 0..c {
        for i in 0..r {
            out.push(arr[[i, j]].into());
        }
    }
    out
}

fn extract_f64_2d<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<F64Mat2D<'py>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'py, f64>>() {
        let shape = (arr.shape()[0], arr.shape()[1]);
        if arr.is_fortran_contiguous() && arr.as_array().reversed_axes().to_slice().is_some() {
            return Ok(F64Mat2D::BorrowedF { arr, shape });
        }
        if arr.is_c_contiguous() && arr.as_slice().is_ok() {
            return Ok(F64Mat2D::BorrowedC { arr, shape });
        }
        let view = arr.as_array();
        return Ok(F64Mat2D::OwnedF {
            buf: pack_2d_f_order(&view),
            shape,
        });
    }
    if let Ok(arr32) = obj.extract::<PyReadonlyArray2<'py, f32>>() {
        let view = arr32.as_array();
        let shape = (view.shape()[0], view.shape()[1]);
        return Ok(F64Mat2D::OwnedF {
            buf: pack_2d_f_order(&view),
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
    Ok(F64Mat2D::OwnedF {
        buf: pack_2d_f_order(&view),
        shape,
    })
}

/// Compute the Chemke-style barotropic growth rate and return `(max_growth, ier)`.
#[pyfunction]
fn dbarot_growth_rate_1d<'py>(
    py: Python<'py>,
    lat: &Bound<'py, PyAny>,
    u: &Bound<'py, PyAny>,
) -> PyResult<(f64, i32)> {
    let lat_v = extract_f64_1d(py, lat, "lat")?;
    let u_v = extract_f64_1d(py, u, "u")?;
    let lat_s = lat_v.as_slice();
    let u_s = u_v.as_slice();

    if lat_s.len() != u_s.len() {
        return Err(PyValueError::new_err("lat and u must have the same length"));
    }

    let nlat = lat_s.len();
    let work_elems = NWAVENUMBERS.saturating_mul(nlat).saturating_mul(nlat);
    maybe_detach(py, work_elems, || rs_dbarot_growth_rate_1d(lat_s, u_s))
        .map_err(PyValueError::new_err)
}

/// Compute the Chemke-style baroclinic growth rate for a single vertical profile
/// and return `(max_growth, ier)`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn dbaroc_growth_rate_1d<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    theta: &Bound<'py, PyAny>,
    pressure: &Bound<'py, PyAny>,
    temperature: &Bound<'py, PyAny>,
    f_cor: f64,
    beta: f64,
    smooth_window: i32,
    wavenumber_mode: i32,
    wavenumber_count: i32,
    zonal_length: f64,
) -> PyResult<(f64, i32)> {
    let u_v = extract_f64_1d(py, u, "u")?;
    let theta_v = extract_f64_1d(py, theta, "theta")?;
    let pressure_v = extract_f64_1d(py, pressure, "pressure")?;
    let temperature_v = extract_f64_1d(py, temperature, "temperature")?;

    let u_s = u_v.as_slice();
    let theta_s = theta_v.as_slice();
    let pressure_s = pressure_v.as_slice();
    let temperature_s = temperature_v.as_slice();

    let nlev = u_s.len();
    if theta_s.len() != nlev || pressure_s.len() != nlev || temperature_s.len() != nlev {
        return Err(PyValueError::new_err(
            "all 1D inputs must have the same length",
        ));
    }

    let nw = usize::try_from(wavenumber_count).unwrap_or(0).max(1);
    let work_elems = nw.saturating_mul(nlev).saturating_mul(nlev);
    maybe_detach(py, work_elems, || {
        rs_dbaroc_growth_rate_1d(
            u_s,
            theta_s,
            pressure_s,
            temperature_s,
            f_cor,
            beta,
            smooth_window,
            wavenumber_mode,
            wavenumber_count,
            zonal_length,
        )
    })
    .map_err(PyValueError::new_err)
}

type GrowthRateOut = (Py<PyArray1<f64>>, Py<PyArray1<i32>>);

/// Compute batched Chemke-style baroclinic growth rates across multiple profiles
/// and return `(growth, ier)` NumPy arrays.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn dbaroc_growth_rate_profiles<'py>(
    py: Python<'py>,
    u_input: &Bound<'py, PyAny>,
    temperature_input: &Bound<'py, PyAny>,
    source_pressure: &Bound<'py, PyAny>,
    target_pressure: &Bound<'py, PyAny>,
    f_cor: &Bound<'py, PyAny>,
    beta: &Bound<'py, PyAny>,
    interp_kind: i32,
    smooth_window: i32,
    wavenumber_mode: i32,
    wavenumber_count: i32,
    zonal_length: &Bound<'py, PyAny>,
) -> PyResult<GrowthRateOut> {
    let u_mat = extract_f64_2d(py, u_input, "u_input")?;
    let temp_mat = extract_f64_2d(py, temperature_input, "temperature_input")?;
    let source_p_v = extract_f64_1d(py, source_pressure, "source_pressure")?;
    let target_p_mat = extract_f64_2d(py, target_pressure, "target_pressure")?;
    let f_cor_v = extract_f64_1d(py, f_cor, "f_cor")?;
    let beta_v = extract_f64_1d(py, beta, "beta")?;
    let zonal_len_v = extract_f64_1d(py, zonal_length, "zonal_length")?;

    let (nlev_in, nprofile) = u_mat.shape();
    let (t_lev_in, t_nprofile) = temp_mat.shape();
    let (nlev_out, tp_nprofile) = target_p_mat.shape();

    if t_lev_in != nlev_in || t_nprofile != nprofile || tp_nprofile != nprofile {
        return Err(PyValueError::new_err(
            "all batched inputs must share the profile dimension",
        ));
    }

    let source_p_s = source_p_v.as_slice();
    let f_cor_s = f_cor_v.as_slice();
    let beta_s = beta_v.as_slice();
    let zonal_len_s = zonal_len_v.as_slice();

    if source_p_s.len() != nlev_in {
        return Err(PyValueError::new_err(
            "source_pressure length must match input vertical dimension",
        ));
    }
    if f_cor_s.len() != nprofile || beta_s.len() != nprofile || zonal_len_s.len() != nprofile {
        return Err(PyValueError::new_err(
            "f_cor, beta, and zonal_length lengths must match nprofile",
        ));
    }

    let u_view = u_mat.as_view();
    let temp_view = temp_mat.as_view();
    let target_p_view = target_p_mat.as_view();

    // SAFETY: `rs_dbaroc_growth_rate_profiles_layout_uninit` initializes every element in
    // `0..nprofile` on `Ok(())`.
    let (growth_arr, ier_arr) = unsafe {
        (
            PyArray1::<f64>::new(py, [nprofile], false),
            PyArray1::<i32>::new(py, [nprofile], false),
        )
    };

    if nprofile > 0 {
        // SAFETY: `growth_arr` and `ier_arr` were just allocated with `nprofile` elements.
        let (growth_raw, ier_raw) = unsafe {
            (
                std::slice::from_raw_parts_mut(
                    growth_arr.data() as *mut MaybeUninit<f64>,
                    nprofile,
                ),
                std::slice::from_raw_parts_mut(ier_arr.data() as *mut MaybeUninit<i32>, nprofile),
            )
        };
        let nw = usize::try_from(wavenumber_count).unwrap_or(0).max(1);
        let work_elems = nprofile
            .saturating_mul(nw)
            .saturating_mul(nlev_out.max(1))
            .saturating_mul(nlev_out.max(1));

        maybe_detach(py, work_elems, || {
            rs_dbaroc_growth_rate_profiles_layout_uninit(
                u_view,
                temp_view,
                source_p_s,
                target_p_view,
                f_cor_s,
                beta_s,
                interp_kind,
                smooth_window,
                wavenumber_mode,
                wavenumber_count,
                zonal_len_s,
                growth_raw,
                ier_raw,
            )
        })
        .map_err(PyValueError::new_err)?;
    }

    Ok((growth_arr.unbind(), ier_arr.unbind()))
}

/// Register the `growth_rate` submodule onto the parent `_backend_rs` PyO3 module.
pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(parent.py(), "growth_rate")?;
    m.add_function(wrap_pyfunction!(dbarot_growth_rate_1d, &m)?)?;
    m.add_function(wrap_pyfunction!(dbaroc_growth_rate_1d, &m)?)?;
    m.add_function(wrap_pyfunction!(dbaroc_growth_rate_profiles, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}
