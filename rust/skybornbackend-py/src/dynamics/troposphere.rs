//! PyO3 bindings for `skyborn-dynamics::troposphere` (`tropopause_grid_2d/3d/4d`, `tropopause_profile_1d`).

use std::mem::MaybeUninit;

use numpy::ndarray::{ArrayView2, ArrayView3, ArrayView4, Ix2, Ix3, Ix4};
use numpy::{
    PyArray1, PyArray2, PyArray3, PyArrayDyn, PyArrayMethods, PyReadonlyArray1, PyReadonlyArrayDyn,
    PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;
use skyborn_core::BackendFloat;
use skyborn_dynamics::troposphere::{
    is_missing_value, tropopause_grid_2d_c_order_uninit as rs_tropopause_grid_2d_c_order_uninit,
    tropopause_grid_2d_uninit as rs_tropopause_grid_2d_uninit,
    tropopause_grid_3d_c_order_uninit as rs_tropopause_grid_3d_c_order_uninit,
    tropopause_grid_3d_uninit as rs_tropopause_grid_3d_uninit,
    tropopause_grid_4d_uninit as rs_tropopause_grid_4d_uninit,
    tropopause_grid_c_order_uninit as rs_tropopause_grid_c_order_uninit,
    tropopause_profile_1d as rs_tropopause_profile_1d, PreparedLevels, TropopauseResult,
    TropopauseScratch,
};

use crate::maybe_detach;

const TROPOPAUSE_PAR_THRESHOLD: usize = 65_536;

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

fn extract_1d_f64<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    ndim_err: &str,
) -> PyResult<F64Seq<'py>> {
    if let Ok(arr64) = obj.extract::<PyReadonlyArray1<'py, f64>>() {
        if arr64.as_slice().is_ok() {
            return Ok(F64Seq::Borrowed(arr64));
        }
        return Ok(F64Seq::Owned(arr64.as_array().iter().copied().collect()));
    }
    if let Ok(arr32) = obj.extract::<PyReadonlyArray1<'py, f32>>() {
        return Ok(F64Seq::Owned(
            arr32.as_array().iter().map(|&v| v as f64).collect(),
        ));
    }
    if let Ok(untyped) = obj.cast::<PyUntypedArray>() {
        if untyped.ndim() != 1 {
            return Err(PyValueError::new_err(ndim_err.to_string()));
        }
    }
    let np = py.import("numpy")?;
    let arr_obj = np.call_method1("asarray", (obj, np.getattr("float64")?))?;
    let arr64 = arr_obj
        .extract::<PyReadonlyArray1<'py, f64>>()
        .map_err(|_| PyValueError::new_err(ndim_err.to_string()))?;
    Ok(F64Seq::Owned(arr64.as_array().iter().copied().collect()))
}

enum FloatInput<'py> {
    F64(PyReadonlyArrayDyn<'py, f64>),
    F32(PyReadonlyArrayDyn<'py, f32>),
}

impl<'py> FloatInput<'py> {
    fn extract(py: Python<'py>, obj: &Bound<'py, PyAny>, expected_ndim: usize) -> PyResult<Self> {
        if let Ok(arr64) = obj.extract::<PyReadonlyArrayDyn<'py, f64>>() {
            if arr64.ndim() != expected_ndim {
                return Err(PyValueError::new_err(format!(
                    "tfull must be a {expected_ndim}D array"
                )));
            }
            return Ok(Self::F64(arr64));
        }
        if let Ok(arr32) = obj.extract::<PyReadonlyArrayDyn<'py, f32>>() {
            if arr32.ndim() != expected_ndim {
                return Err(PyValueError::new_err(format!(
                    "tfull must be a {expected_ndim}D array"
                )));
            }
            return Ok(Self::F32(arr32));
        }
        let np = py.import("numpy")?;
        let arr_obj = np.call_method1("asarray", (obj, np.getattr("float64")?))?;
        let arr64 = arr_obj
            .extract::<PyReadonlyArrayDyn<'py, f64>>()
            .map_err(|_| {
                PyValueError::new_err(format!("tfull must be a {expected_ndim}D array"))
            })?;
        if arr64.ndim() != expected_ndim {
            return Err(PyValueError::new_err(format!(
                "tfull must be a {expected_ndim}D array"
            )));
        }
        Ok(Self::F64(arr64))
    }

    fn extract_min_ndim(
        py: Python<'py>,
        obj: &Bound<'py, PyAny>,
        min_ndim: usize,
    ) -> PyResult<Self> {
        if let Ok(arr64) = obj.extract::<PyReadonlyArrayDyn<'py, f64>>() {
            if arr64.ndim() < min_ndim {
                return Err(PyValueError::new_err(format!(
                    "tfull must have at least {min_ndim} dimensions"
                )));
            }
            return Ok(Self::F64(arr64));
        }
        if let Ok(arr32) = obj.extract::<PyReadonlyArrayDyn<'py, f32>>() {
            if arr32.ndim() < min_ndim {
                return Err(PyValueError::new_err(format!(
                    "tfull must have at least {min_ndim} dimensions"
                )));
            }
            return Ok(Self::F32(arr32));
        }
        let np = py.import("numpy")?;
        let arr_obj = np.call_method1("asarray", (obj, np.getattr("float64")?))?;
        let arr64 = arr_obj
            .extract::<PyReadonlyArrayDyn<'py, f64>>()
            .map_err(|_| {
                PyValueError::new_err(format!("tfull must have at least {min_ndim} dimensions"))
            })?;
        if arr64.ndim() < min_ndim {
            return Err(PyValueError::new_err(format!(
                "tfull must have at least {min_ndim} dimensions"
            )));
        }
        Ok(Self::F64(arr64))
    }

    fn shape(&self) -> &[usize] {
        match self {
            Self::F64(a) => a.shape(),
            Self::F32(a) => a.shape(),
        }
    }
}

#[inline]
fn validate_nlevm(nlevm: isize, nlev: usize) -> PyResult<()> {
    if nlevm < 0 || (nlevm as usize) != nlev + 1 {
        return Err(PyValueError::new_err("nlevm must equal len(pfull) + 1"));
    }
    Ok(())
}

#[inline(always)]
fn eval_missing_result(tmsg: f64) -> TropopauseResult {
    TropopauseResult {
        ptrop_hpa: tmsg,
        htrop_m: tmsg,
        itrop: -999,
        lapse_rate: tmsg,
        success: false,
    }
}

#[allow(clippy::too_many_arguments)]
fn run_2d_strided<T: BackendFloat>(
    py: Python<'_>,
    pfull: &[f64],
    view: ArrayView2<'_, T>,
    tmsg: f64,
    lapsec: f64,
    punit: i32,
    ptrop_hpa: &mut [MaybeUninit<f64>],
    htrop_m: &mut [MaybeUninit<f64>],
    itrop: &mut [MaybeUninit<i32>],
    lapse_rate: &mut [MaybeUninit<f64>],
    success: &mut [MaybeUninit<bool>],
) {
    let (nspatial, nlev) = (view.shape()[0], view.shape()[1]);
    let prep = PreparedLevels::new(pfull, tmsg, punit);
    let total = nspatial * nlev;

    maybe_detach(py, total, || {
        if prep.has_missing_p() {
            let miss = eval_missing_result(tmsg);
            for i in 0..nspatial {
                ptrop_hpa[i].write(miss.ptrop_hpa);
                htrop_m[i].write(miss.htrop_m);
                itrop[i].write(miss.itrop);
                lapse_rate[i].write(miss.lapse_rate);
                success[i].write(miss.success);
            }
            return;
        }

        let eval_i = |i: usize, scratch: &mut TropopauseScratch| -> TropopauseResult {
            scratch.ensure_len(nlev);
            let mut valid = true;
            for k in 0..nlev {
                let val = view[[i, k]].to_f64();
                if is_missing_value(val, tmsg) {
                    valid = false;
                    break;
                }
                scratch.profile_t[k] = val;
            }
            if valid {
                prep.eval_scratch_profile(tmsg, lapsec, punit, scratch)
            } else {
                eval_missing_result(tmsg)
            }
        };

        if total >= TROPOPAUSE_PAR_THRESHOLD && nspatial >= 2 {
            let chunk_pts = (TROPOPAUSE_PAR_THRESHOLD / nlev.max(1)).clamp(1, nspatial);
            ptrop_hpa
                .par_chunks_mut(chunk_pts)
                .zip(htrop_m.par_chunks_mut(chunk_pts))
                .zip(itrop.par_chunks_mut(chunk_pts))
                .zip(lapse_rate.par_chunks_mut(chunk_pts))
                .zip(success.par_chunks_mut(chunk_pts))
                .enumerate()
                .for_each_init(
                    || TropopauseScratch::with_capacity(nlev),
                    |scratch, (chunk_idx, ((((p_c, h_c), i_c), l_c), s_c))| {
                        let start = chunk_idx * chunk_pts;
                        for local in 0..p_c.len() {
                            let res = eval_i(start + local, scratch);
                            p_c[local].write(res.ptrop_hpa);
                            h_c[local].write(res.htrop_m);
                            i_c[local].write(res.itrop);
                            l_c[local].write(res.lapse_rate);
                            s_c[local].write(res.success);
                        }
                    },
                );
        } else {
            let mut scratch = TropopauseScratch::with_capacity(nlev);
            for i in 0..nspatial {
                let res = eval_i(i, &mut scratch);
                ptrop_hpa[i].write(res.ptrop_hpa);
                htrop_m[i].write(res.htrop_m);
                itrop[i].write(res.itrop);
                lapse_rate[i].write(res.lapse_rate);
                success[i].write(res.success);
            }
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn run_3d_impl<F>(
    py: Python<'_>,
    pfull: &[f64],
    nlat: usize,
    nlon: usize,
    nlev: usize,
    tmsg: f64,
    lapsec: f64,
    punit: i32,
    ptrop_hpa: &mut [MaybeUninit<f64>],
    htrop_m: &mut [MaybeUninit<f64>],
    itrop: &mut [MaybeUninit<i32>],
    lapse_rate: &mut [MaybeUninit<f64>],
    success_f: &mut [MaybeUninit<bool>],
    load_profile: F,
) where
    F: Fn(usize, usize, &mut [f64]) -> bool + Sync,
{
    let nspatial = nlat * nlon;
    let total = nspatial * nlev;
    let prep = PreparedLevels::new(pfull, tmsg, punit);

    maybe_detach(py, total, || {
        if prep.has_missing_p() {
            let miss = eval_missing_result(tmsg);
            for idx in 0..nspatial {
                ptrop_hpa[idx].write(miss.ptrop_hpa);
                htrop_m[idx].write(miss.htrop_m);
                itrop[idx].write(miss.itrop);
                lapse_rate[idx].write(miss.lapse_rate);
                success_f[idx].write(miss.success);
            }
            return;
        }

        let eval_flat = |flat: usize, scratch: &mut TropopauseScratch| -> TropopauseResult {
            let i = flat % nlat;
            let j = flat / nlat;
            scratch.ensure_len(nlev);
            let valid = load_profile(i, j, &mut scratch.profile_t[..nlev]);
            if valid {
                prep.eval_scratch_profile(tmsg, lapsec, punit, scratch)
            } else {
                eval_missing_result(tmsg)
            }
        };

        if total >= TROPOPAUSE_PAR_THRESHOLD && nspatial >= 2 {
            let chunk_pts = (TROPOPAUSE_PAR_THRESHOLD / nlev.max(1)).clamp(1, nspatial);
            ptrop_hpa
                .par_chunks_mut(chunk_pts)
                .zip(htrop_m.par_chunks_mut(chunk_pts))
                .zip(itrop.par_chunks_mut(chunk_pts))
                .zip(lapse_rate.par_chunks_mut(chunk_pts))
                .zip(success_f.par_chunks_mut(chunk_pts))
                .enumerate()
                .for_each_init(
                    || TropopauseScratch::with_capacity(nlev),
                    |scratch, (chunk_idx, ((((p_c, h_c), i_c), l_c), s_c))| {
                        let start = chunk_idx * chunk_pts;
                        for local in 0..p_c.len() {
                            let res = eval_flat(start + local, scratch);
                            p_c[local].write(res.ptrop_hpa);
                            h_c[local].write(res.htrop_m);
                            i_c[local].write(res.itrop);
                            l_c[local].write(res.lapse_rate);
                            s_c[local].write(res.success);
                        }
                    },
                );
        } else {
            let mut scratch = TropopauseScratch::with_capacity(nlev);
            for flat in 0..nspatial {
                let res = eval_flat(flat, &mut scratch);
                ptrop_hpa[flat].write(res.ptrop_hpa);
                htrop_m[flat].write(res.htrop_m);
                itrop[flat].write(res.itrop);
                lapse_rate[flat].write(res.lapse_rate);
                success_f[flat].write(res.success);
            }
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn run_4d_impl<F>(
    py: Python<'_>,
    pfull: &[f64],
    nlat: usize,
    nlon: usize,
    nlev: usize,
    ntime: usize,
    tmsg: f64,
    lapsec: f64,
    punit: i32,
    ptrop_hpa: &mut [MaybeUninit<f64>],
    htrop_m: &mut [MaybeUninit<f64>],
    itrop: &mut [MaybeUninit<i32>],
    lapse_rate: &mut [MaybeUninit<f64>],
    success_f: &mut [MaybeUninit<bool>],
    load_profile: F,
) where
    F: Fn(usize, usize, usize, &mut [f64]) -> bool + Sync,
{
    let total_out = nlat * nlon * ntime;
    let total = total_out * nlev;
    let prep = PreparedLevels::new(pfull, tmsg, punit);

    maybe_detach(py, total, || {
        if prep.has_missing_p() {
            let miss = eval_missing_result(tmsg);
            for flat in 0..total_out {
                ptrop_hpa[flat].write(miss.ptrop_hpa);
                htrop_m[flat].write(miss.htrop_m);
                itrop[flat].write(miss.itrop);
                lapse_rate[flat].write(miss.lapse_rate);
                success_f[flat].write(miss.success);
            }
            return;
        }

        let eval_flat = |flat: usize, scratch: &mut TropopauseScratch| -> TropopauseResult {
            let i = flat % nlat;
            let rem = flat / nlat;
            let j = rem % nlon;
            let t = rem / nlon;
            scratch.ensure_len(nlev);
            let valid = load_profile(i, j, t, &mut scratch.profile_t[..nlev]);
            if valid {
                prep.eval_scratch_profile(tmsg, lapsec, punit, scratch)
            } else {
                eval_missing_result(tmsg)
            }
        };

        if total >= TROPOPAUSE_PAR_THRESHOLD && total_out >= 2 {
            let chunk_pts = (TROPOPAUSE_PAR_THRESHOLD / nlev.max(1)).clamp(1, total_out);
            ptrop_hpa
                .par_chunks_mut(chunk_pts)
                .zip(htrop_m.par_chunks_mut(chunk_pts))
                .zip(itrop.par_chunks_mut(chunk_pts))
                .zip(lapse_rate.par_chunks_mut(chunk_pts))
                .zip(success_f.par_chunks_mut(chunk_pts))
                .enumerate()
                .for_each_init(
                    || TropopauseScratch::with_capacity(nlev),
                    |scratch, (chunk_idx, ((((p_c, h_c), i_c), l_c), s_c))| {
                        let start = chunk_idx * chunk_pts;
                        for local in 0..p_c.len() {
                            let res = eval_flat(start + local, scratch);
                            p_c[local].write(res.ptrop_hpa);
                            h_c[local].write(res.htrop_m);
                            i_c[local].write(res.itrop);
                            l_c[local].write(res.lapse_rate);
                            s_c[local].write(res.success);
                        }
                    },
                );
        } else {
            let mut scratch = TropopauseScratch::with_capacity(nlev);
            for flat in 0..total_out {
                let res = eval_flat(flat, &mut scratch);
                ptrop_hpa[flat].write(res.ptrop_hpa);
                htrop_m[flat].write(res.htrop_m);
                itrop[flat].write(res.itrop);
                lapse_rate[flat].write(res.lapse_rate);
                success_f[flat].write(res.success);
            }
        }
    });
}

#[inline(always)]
fn load_from_view3<T: BackendFloat>(
    view: &ArrayView3<'_, T>,
    i: usize,
    j: usize,
    tmsg: f64,
    dst: &mut [f64],
) -> bool {
    for (k, out) in dst.iter_mut().enumerate() {
        let val = view[[i, j, k]].to_f64();
        if is_missing_value(val, tmsg) {
            return false;
        }
        *out = val;
    }
    true
}

#[inline(always)]
fn load_from_view4<T: BackendFloat>(
    view: &ArrayView4<'_, T>,
    i: usize,
    j: usize,
    t: usize,
    tmsg: f64,
    dst: &mut [f64],
) -> bool {
    for (k, out) in dst.iter_mut().enumerate() {
        let val = view[[i, j, k, t]].to_f64();
        if is_missing_value(val, tmsg) {
            return false;
        }
        *out = val;
    }
    true
}

/// Compute WMO tropopause properties for 2D cross-sections `(nspatial, nlev)`.
#[pyfunction]
#[pyo3(signature = (nlevm, pfull, tfull, tmsg, lapsec, punit))]
#[allow(clippy::type_complexity)]
fn tropopause_grid_2d<'py>(
    py: Python<'py>,
    nlevm: isize,
    pfull: &Bound<'py, PyAny>,
    tfull: &Bound<'py, PyAny>,
    tmsg: f64,
    lapsec: f64,
    punit: i32,
) -> PyResult<(
    Py<PyArray1<f64>>,
    Py<PyArray1<f64>>,
    Py<PyArray1<i32>>,
    Py<PyArray1<f64>>,
    Py<PyArray1<bool>>,
)> {
    let p_seq = extract_1d_f64(py, pfull, "pfull must be a 1D array")?;
    let t_in = FloatInput::extract(py, tfull, 2)?;
    let t_shape = t_in.shape();
    let (nspatial, nlev) = (t_shape[0], t_shape[1]);
    let p_s = p_seq.as_slice();
    if p_s.len() != nlev {
        return Err(PyValueError::new_err(
            "pfull length must match tfull.shape[1]",
        ));
    }
    validate_nlevm(nlevm, nlev)?;

    // SAFETY: All five arrays have exact length `nspatial`; when `nspatial > 0`,
    // every element is initialized via `MaybeUninit` slices before returning.
    let (ptrop_arr, htrop_arr, itrop_arr, lapse_arr, success_arr) = unsafe {
        (
            PyArray1::<f64>::new(py, [nspatial], true),
            PyArray1::<f64>::new(py, [nspatial], true),
            PyArray1::<i32>::new(py, [nspatial], true),
            PyArray1::<f64>::new(py, [nspatial], true),
            PyArray1::<bool>::new(py, [nspatial], false),
        )
    };

    if nspatial == 0 {
        return Ok((
            ptrop_arr.unbind(),
            htrop_arr.unbind(),
            itrop_arr.unbind(),
            lapse_arr.unbind(),
            success_arr.unbind(),
        ));
    }

    // SAFETY: All five arrays are freshly allocated with exact length `nspatial`.
    let (p_raw, h_raw, i_raw, l_raw, s_raw) = unsafe {
        (
            std::slice::from_raw_parts_mut(ptrop_arr.data() as *mut MaybeUninit<f64>, nspatial),
            std::slice::from_raw_parts_mut(htrop_arr.data() as *mut MaybeUninit<f64>, nspatial),
            std::slice::from_raw_parts_mut(itrop_arr.data() as *mut MaybeUninit<i32>, nspatial),
            std::slice::from_raw_parts_mut(lapse_arr.data() as *mut MaybeUninit<f64>, nspatial),
            std::slice::from_raw_parts_mut(success_arr.data() as *mut MaybeUninit<bool>, nspatial),
        )
    };

    match &t_in {
        FloatInput::F64(arr) => {
            if arr.is_fortran_contiguous() {
                if let Some(t_s) = arr.as_array().reversed_axes().to_slice() {
                    maybe_detach(py, nspatial * nlev, || {
                        rs_tropopause_grid_2d_uninit(
                            nspatial, nlev, p_s, t_s, tmsg, lapsec, punit, p_raw, h_raw, i_raw,
                            l_raw, s_raw,
                        )
                    })
                    .map_err(PyValueError::new_err)?;
                    return Ok((
                        ptrop_arr.unbind(),
                        htrop_arr.unbind(),
                        itrop_arr.unbind(),
                        lapse_arr.unbind(),
                        success_arr.unbind(),
                    ));
                }
            }
            if arr.is_c_contiguous() {
                if let Ok(t_c) = arr.as_slice() {
                    maybe_detach(py, nspatial * nlev, || {
                        rs_tropopause_grid_2d_c_order_uninit(
                            nspatial, nlev, p_s, t_c, tmsg, lapsec, punit, p_raw, h_raw, i_raw,
                            l_raw, s_raw,
                        )
                    })
                    .map_err(PyValueError::new_err)?;
                    return Ok((
                        ptrop_arr.unbind(),
                        htrop_arr.unbind(),
                        itrop_arr.unbind(),
                        lapse_arr.unbind(),
                        success_arr.unbind(),
                    ));
                }
            }
            let view = arr
                .as_array()
                .into_dimensionality::<Ix2>()
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            run_2d_strided(
                py, p_s, view, tmsg, lapsec, punit, p_raw, h_raw, i_raw, l_raw, s_raw,
            );
        }
        FloatInput::F32(arr) => {
            let view = arr
                .as_array()
                .into_dimensionality::<Ix2>()
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            run_2d_strided(
                py, p_s, view, tmsg, lapsec, punit, p_raw, h_raw, i_raw, l_raw, s_raw,
            );
        }
    }

    Ok((
        ptrop_arr.unbind(),
        htrop_arr.unbind(),
        itrop_arr.unbind(),
        lapse_arr.unbind(),
        success_arr.unbind(),
    ))
}

/// Compute WMO tropopause properties for 3D grids `(nlat, nlon, nlev)`.
#[pyfunction]
#[pyo3(signature = (nlevm, pfull, tfull, tmsg, lapsec, punit))]
#[allow(clippy::type_complexity)]
fn tropopause_grid_3d<'py>(
    py: Python<'py>,
    nlevm: isize,
    pfull: &Bound<'py, PyAny>,
    tfull: &Bound<'py, PyAny>,
    tmsg: f64,
    lapsec: f64,
    punit: i32,
) -> PyResult<(
    Py<PyArray2<f64>>,
    Py<PyArray2<f64>>,
    Py<PyArray2<i32>>,
    Py<PyArray2<f64>>,
    Py<PyArray2<bool>>,
)> {
    let p_seq = extract_1d_f64(py, pfull, "pfull must be a 1D array")?;
    let t_in = FloatInput::extract(py, tfull, 3)?;
    let t_shape = t_in.shape();
    let (nlat, nlon, nlev) = (t_shape[0], t_shape[1], t_shape[2]);
    let p_s = p_seq.as_slice();
    if p_s.len() != nlev {
        return Err(PyValueError::new_err(
            "pfull length must match tfull.shape[2]",
        ));
    }
    validate_nlevm(nlevm, nlev)?;

    let out_len = nlat
        .checked_mul(nlon)
        .ok_or_else(|| PyValueError::new_err("array size overflow"))?;
    // SAFETY: All five arrays have exact length `out_len`; when `out_len > 0`,
    // every element is initialized via `MaybeUninit` / `DisjointBoolPtr` before returning.
    let (ptrop_arr, htrop_arr, itrop_arr, lapse_arr, success_arr) = unsafe {
        (
            PyArray2::<f64>::new(py, [nlat, nlon], true),
            PyArray2::<f64>::new(py, [nlat, nlon], true),
            PyArray2::<i32>::new(py, [nlat, nlon], true),
            PyArray2::<f64>::new(py, [nlat, nlon], true),
            PyArray2::<bool>::new(py, [nlat, nlon], true),
        )
    };

    if out_len == 0 {
        return Ok((
            ptrop_arr.unbind(),
            htrop_arr.unbind(),
            itrop_arr.unbind(),
            lapse_arr.unbind(),
            success_arr.unbind(),
        ));
    }

    // SAFETY: All five arrays are freshly allocated with exact length `out_len`.
    let (p_raw, h_raw, i_raw, l_raw, s_raw) = unsafe {
        (
            std::slice::from_raw_parts_mut(ptrop_arr.data() as *mut MaybeUninit<f64>, out_len),
            std::slice::from_raw_parts_mut(htrop_arr.data() as *mut MaybeUninit<f64>, out_len),
            std::slice::from_raw_parts_mut(itrop_arr.data() as *mut MaybeUninit<i32>, out_len),
            std::slice::from_raw_parts_mut(lapse_arr.data() as *mut MaybeUninit<f64>, out_len),
            std::slice::from_raw_parts_mut(success_arr.data() as *mut MaybeUninit<bool>, out_len),
        )
    };

    match &t_in {
        FloatInput::F64(arr) => {
            if arr.is_fortran_contiguous() {
                if let Some(t_s) = arr.as_array().reversed_axes().to_slice() {
                    maybe_detach(py, out_len * nlev, || {
                        rs_tropopause_grid_3d_uninit(
                            nlat, nlon, nlev, p_s, t_s, tmsg, lapsec, punit, p_raw, h_raw, i_raw,
                            l_raw, s_raw,
                        )
                    })
                    .map_err(PyValueError::new_err)?;
                    return Ok((
                        ptrop_arr.unbind(),
                        htrop_arr.unbind(),
                        itrop_arr.unbind(),
                        lapse_arr.unbind(),
                        success_arr.unbind(),
                    ));
                }
            }
            if arr.is_c_contiguous() {
                if let Ok(t_c) = arr.as_slice() {
                    maybe_detach(py, out_len * nlev, || {
                        rs_tropopause_grid_3d_c_order_uninit(
                            nlat, nlon, nlev, p_s, t_c, tmsg, lapsec, punit, p_raw, h_raw, i_raw,
                            l_raw, s_raw,
                        )
                    })
                    .map_err(PyValueError::new_err)?;
                    return Ok((
                        ptrop_arr.unbind(),
                        htrop_arr.unbind(),
                        itrop_arr.unbind(),
                        lapse_arr.unbind(),
                        success_arr.unbind(),
                    ));
                }
            }
            let view = arr
                .as_array()
                .into_dimensionality::<Ix3>()
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            run_3d_impl(
                py,
                p_s,
                nlat,
                nlon,
                nlev,
                tmsg,
                lapsec,
                punit,
                p_raw,
                h_raw,
                i_raw,
                l_raw,
                s_raw,
                |i, j, dst| load_from_view3(&view, i, j, tmsg, dst),
            );
        }
        FloatInput::F32(arr) => {
            let view = arr
                .as_array()
                .into_dimensionality::<Ix3>()
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            run_3d_impl(
                py,
                p_s,
                nlat,
                nlon,
                nlev,
                tmsg,
                lapsec,
                punit,
                p_raw,
                h_raw,
                i_raw,
                l_raw,
                s_raw,
                |i, j, dst| load_from_view3(&view, i, j, tmsg, dst),
            );
        }
    }

    Ok((
        ptrop_arr.unbind(),
        htrop_arr.unbind(),
        itrop_arr.unbind(),
        lapse_arr.unbind(),
        success_arr.unbind(),
    ))
}

/// Compute WMO tropopause properties for 4D time series `(nlat, nlon, nlev, ntime)`.
#[pyfunction]
#[pyo3(signature = (nlevm, pfull, tfull, tmsg, lapsec, punit))]
#[allow(clippy::type_complexity)]
fn tropopause_grid_4d<'py>(
    py: Python<'py>,
    nlevm: isize,
    pfull: &Bound<'py, PyAny>,
    tfull: &Bound<'py, PyAny>,
    tmsg: f64,
    lapsec: f64,
    punit: i32,
) -> PyResult<(
    Py<PyArray3<f64>>,
    Py<PyArray3<f64>>,
    Py<PyArray3<i32>>,
    Py<PyArray3<f64>>,
    Py<PyArray3<bool>>,
)> {
    let p_seq = extract_1d_f64(py, pfull, "pfull must be a 1D array")?;
    let t_in = FloatInput::extract(py, tfull, 4)?;
    let t_shape = t_in.shape();
    let (nlat, nlon, nlev, ntime) = (t_shape[0], t_shape[1], t_shape[2], t_shape[3]);
    let p_s = p_seq.as_slice();
    if p_s.len() != nlev {
        return Err(PyValueError::new_err(
            "pfull length must match tfull.shape[2]",
        ));
    }
    validate_nlevm(nlevm, nlev)?;

    let nspatial = nlat
        .checked_mul(nlon)
        .ok_or_else(|| PyValueError::new_err("array size overflow"))?;
    let out_len = nspatial
        .checked_mul(ntime)
        .ok_or_else(|| PyValueError::new_err("array size overflow"))?;
    // SAFETY: All five arrays have exact length `out_len`; when `out_len > 0`,
    // every element is initialized via `MaybeUninit` / `DisjointBoolPtr` before returning.
    let (ptrop_arr, htrop_arr, itrop_arr, lapse_arr, success_arr) = unsafe {
        (
            PyArray3::<f64>::new(py, [nlat, nlon, ntime], true),
            PyArray3::<f64>::new(py, [nlat, nlon, ntime], true),
            PyArray3::<i32>::new(py, [nlat, nlon, ntime], true),
            PyArray3::<f64>::new(py, [nlat, nlon, ntime], true),
            PyArray3::<bool>::new(py, [nlat, nlon, ntime], true),
        )
    };

    if out_len == 0 {
        return Ok((
            ptrop_arr.unbind(),
            htrop_arr.unbind(),
            itrop_arr.unbind(),
            lapse_arr.unbind(),
            success_arr.unbind(),
        ));
    }

    // SAFETY: All five arrays are freshly allocated with exact length `out_len`.
    let (p_raw, h_raw, i_raw, l_raw, s_raw) = unsafe {
        (
            std::slice::from_raw_parts_mut(ptrop_arr.data() as *mut MaybeUninit<f64>, out_len),
            std::slice::from_raw_parts_mut(htrop_arr.data() as *mut MaybeUninit<f64>, out_len),
            std::slice::from_raw_parts_mut(itrop_arr.data() as *mut MaybeUninit<i32>, out_len),
            std::slice::from_raw_parts_mut(lapse_arr.data() as *mut MaybeUninit<f64>, out_len),
            std::slice::from_raw_parts_mut(success_arr.data() as *mut MaybeUninit<bool>, out_len),
        )
    };

    match &t_in {
        FloatInput::F64(arr) => {
            if arr.is_fortran_contiguous() {
                if let Some(t_s) = arr.as_array().reversed_axes().to_slice() {
                    maybe_detach(py, out_len * nlev, || {
                        rs_tropopause_grid_4d_uninit(
                            nlat, nlon, nlev, ntime, p_s, t_s, tmsg, lapsec, punit, p_raw, h_raw,
                            i_raw, l_raw, s_raw,
                        )
                    })
                    .map_err(PyValueError::new_err)?;
                    return Ok((
                        ptrop_arr.unbind(),
                        htrop_arr.unbind(),
                        itrop_arr.unbind(),
                        lapse_arr.unbind(),
                        success_arr.unbind(),
                    ));
                }
            }
            let view = arr
                .as_array()
                .into_dimensionality::<Ix4>()
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            run_4d_impl(
                py,
                p_s,
                nlat,
                nlon,
                nlev,
                ntime,
                tmsg,
                lapsec,
                punit,
                p_raw,
                h_raw,
                i_raw,
                l_raw,
                s_raw,
                |i, j, t, dst| load_from_view4(&view, i, j, t, tmsg, dst),
            );
        }
        FloatInput::F32(arr) => {
            let view = arr
                .as_array()
                .into_dimensionality::<Ix4>()
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            run_4d_impl(
                py,
                p_s,
                nlat,
                nlon,
                nlev,
                ntime,
                tmsg,
                lapsec,
                punit,
                p_raw,
                h_raw,
                i_raw,
                l_raw,
                s_raw,
                |i, j, t, dst| load_from_view4(&view, i, j, t, tmsg, dst),
            );
        }
    }

    Ok((
        ptrop_arr.unbind(),
        htrop_arr.unbind(),
        itrop_arr.unbind(),
        lapse_arr.unbind(),
        success_arr.unbind(),
    ))
}

/// Compute WMO tropopause properties for a single 1D vertical profile.
#[pyfunction]
#[pyo3(signature = (nlevm, pfull, tfull, tmsg, lapsec, punit))]
fn tropopause_profile_1d<'py>(
    py: Python<'py>,
    nlevm: isize,
    pfull: &Bound<'py, PyAny>,
    tfull: &Bound<'py, PyAny>,
    tmsg: f64,
    lapsec: f64,
    punit: i32,
) -> PyResult<(f64, f64, i32, f64, bool)> {
    let p_seq = extract_1d_f64(py, pfull, "pfull and tfull must be 1D arrays")?;
    let t_seq = extract_1d_f64(py, tfull, "pfull and tfull must be 1D arrays")?;
    let p_s = p_seq.as_slice();
    let t_s = t_seq.as_slice();
    if p_s.len() != t_s.len() {
        return Err(PyValueError::new_err(
            "pfull and tfull must have the same length",
        ));
    }
    validate_nlevm(nlevm, p_s.len())?;

    let res =
        rs_tropopause_profile_1d(p_s, t_s, tmsg, lapsec, punit).map_err(PyValueError::new_err)?;
    Ok((
        res.ptrop_hpa,
        res.htrop_m,
        res.itrop,
        res.lapse_rate,
        res.success,
    ))
}

/// Run WMO tropopause on a generic ND C-order or strided `PyReadonlyArrayDyn<T>` with arbitrary `lev_axis`.
#[allow(clippy::too_many_arguments)]
fn run_c_order_nd_typed<T: BackendFloat + numpy::Element>(
    py: Python<'_>,
    arr: &PyReadonlyArrayDyn<'_, T>,
    p_s: &[f64],
    outer: usize,
    nlev: usize,
    inner: usize,
    axis: usize,
    out_shape: &[usize],
    tmsg: f64,
    lapsec: f64,
    punit: i32,
    p_raw: &mut [MaybeUninit<f64>],
    h_raw: &mut [MaybeUninit<f64>],
    i_raw: &mut [MaybeUninit<i32>],
    l_raw: &mut [MaybeUninit<f64>],
    s_raw: &mut [MaybeUninit<bool>],
) -> PyResult<()> {
    let out_len = outer * inner;
    let total = out_len * nlev;
    if arr.is_c_contiguous() {
        if let Ok(t_sl) = arr.as_slice() {
            maybe_detach(py, total, || {
                rs_tropopause_grid_c_order_uninit(
                    outer, nlev, inner, p_s, t_sl, tmsg, lapsec, punit, p_raw, h_raw, i_raw, l_raw,
                    s_raw,
                )
            })
            .map_err(PyValueError::new_err)?;
            return Ok(());
        }
    }

    // Strided fallback: evaluate each profile directly without allocating a full copy of `tfull`.
    let view = arr.as_array();
    let prep = PreparedLevels::new(p_s, tmsg, punit);
    let ndim = view.ndim();
    maybe_detach(py, total, || {
        if prep.has_missing_p() {
            let miss = eval_missing_result(tmsg);
            for idx in 0..out_len {
                p_raw[idx].write(miss.ptrop_hpa);
                h_raw[idx].write(miss.htrop_m);
                i_raw[idx].write(miss.itrop);
                l_raw[idx].write(miss.lapse_rate);
                s_raw[idx].write(miss.success);
            }
            return;
        }

        let eval_flat =
            |flat: usize, scratch: &mut TropopauseScratch, idx: &mut [usize]| -> TropopauseResult {
                let mut rem = flat;
                for d in (0..out_shape.len()).rev() {
                    let sz = out_shape[d];
                    let coord = rem % sz;
                    rem /= sz;
                    let dst_d = if d >= axis { d + 1 } else { d };
                    idx[dst_d] = coord;
                }
                scratch.ensure_len(nlev);
                let mut valid = true;
                for (k, slot) in scratch.profile_t.iter_mut().enumerate().take(nlev) {
                    idx[axis] = k;
                    let val = view[&*idx].to_f64();
                    if is_missing_value(val, tmsg) {
                        valid = false;
                        break;
                    }
                    *slot = val;
                }
                if valid {
                    prep.eval_scratch_profile(tmsg, lapsec, punit, scratch)
                } else {
                    eval_missing_result(tmsg)
                }
            };

        if total >= TROPOPAUSE_PAR_THRESHOLD && out_len >= 2 {
            let chunk_pts = (TROPOPAUSE_PAR_THRESHOLD / nlev.max(1)).clamp(1, out_len);
            p_raw
                .par_chunks_mut(chunk_pts)
                .zip(h_raw.par_chunks_mut(chunk_pts))
                .zip(i_raw.par_chunks_mut(chunk_pts))
                .zip(l_raw.par_chunks_mut(chunk_pts))
                .zip(s_raw.par_chunks_mut(chunk_pts))
                .enumerate()
                .for_each_init(
                    || (TropopauseScratch::with_capacity(nlev), vec![0usize; ndim]),
                    |(scratch, idx), (chunk_idx, ((((p_c, h_c), i_c), l_c), s_c))| {
                        let start = chunk_idx * chunk_pts;
                        for local in 0..p_c.len() {
                            let res = eval_flat(start + local, scratch, idx);
                            p_c[local].write(res.ptrop_hpa);
                            h_c[local].write(res.htrop_m);
                            i_c[local].write(res.itrop);
                            l_c[local].write(res.lapse_rate);
                            s_c[local].write(res.success);
                        }
                    },
                );
        } else {
            let mut scratch = TropopauseScratch::with_capacity(nlev);
            let mut idx = vec![0usize; ndim];
            for flat in 0..out_len {
                let res = eval_flat(flat, &mut scratch, &mut idx);
                p_raw[flat].write(res.ptrop_hpa);
                h_raw[flat].write(res.htrop_m);
                i_raw[flat].write(res.itrop);
                l_raw[flat].write(res.lapse_rate);
                s_raw[flat].write(res.success);
            }
        }
    });
    Ok(())
}

/// Compute WMO tropopause properties for arbitrary-rank C-order temperature data with level axis `lev_axis`,
/// returning C-contiguous outputs with `lev_axis` removed.
#[pyfunction]
#[pyo3(signature = (tfull, pfull, lev_axis=-1, tmsg=-999.0, lapsec=2.0, punit=0))]
#[allow(clippy::type_complexity)]
fn tropopause_grid_c_order<'py>(
    py: Python<'py>,
    tfull: &Bound<'py, PyAny>,
    pfull: &Bound<'py, PyAny>,
    lev_axis: isize,
    tmsg: f64,
    lapsec: f64,
    punit: i32,
) -> PyResult<(
    Py<PyArrayDyn<f64>>,
    Py<PyArrayDyn<f64>>,
    Py<PyArrayDyn<i32>>,
    Py<PyArrayDyn<f64>>,
    Py<PyArrayDyn<bool>>,
)> {
    let p_seq = extract_1d_f64(py, pfull, "pfull must be a 1D array")?;
    let t_in = FloatInput::extract_min_ndim(py, tfull, 2)?;
    let t_shape = t_in.shape();
    let ndim = t_shape.len();
    let norm_axis = if lev_axis < 0 {
        (ndim as isize) + lev_axis
    } else {
        lev_axis
    };
    if norm_axis < 0 || (norm_axis as usize) >= ndim {
        return Err(PyValueError::new_err(format!(
            "lev_axis {lev_axis} is out of bounds for array of dimension {ndim}"
        )));
    }
    let axis = norm_axis as usize;
    let nlev = t_shape[axis];
    let p_s = p_seq.as_slice();
    if p_s.len() != nlev {
        return Err(PyValueError::new_err(format!(
            "pfull length ({}) must match tfull.shape[{axis}] ({nlev})",
            p_s.len()
        )));
    }

    let mut outer = 1usize;
    for &d in &t_shape[..axis] {
        outer = outer
            .checked_mul(d)
            .ok_or_else(|| PyValueError::new_err("array size overflow"))?;
    }
    let mut inner = 1usize;
    for &d in &t_shape[axis + 1..] {
        inner = inner
            .checked_mul(d)
            .ok_or_else(|| PyValueError::new_err("array size overflow"))?;
    }
    let out_len = outer
        .checked_mul(inner)
        .ok_or_else(|| PyValueError::new_err("array size overflow"))?;
    let mut out_shape = Vec::with_capacity(ndim - 1);
    out_shape.extend_from_slice(&t_shape[..axis]);
    out_shape.extend_from_slice(&t_shape[axis + 1..]);

    // SAFETY: Every output buffer has exact length `out_len`; when `out_len > 0`,
    // every element is written before returning.
    let (ptrop_arr, htrop_arr, itrop_arr, lapse_arr, success_arr) = unsafe {
        (
            PyArrayDyn::<f64>::new(py, out_shape.as_slice(), false),
            PyArrayDyn::<f64>::new(py, out_shape.as_slice(), false),
            PyArrayDyn::<i32>::new(py, out_shape.as_slice(), false),
            PyArrayDyn::<f64>::new(py, out_shape.as_slice(), false),
            PyArrayDyn::<bool>::new(py, out_shape.as_slice(), false),
        )
    };

    if out_len == 0 {
        return Ok((
            ptrop_arr.unbind(),
            htrop_arr.unbind(),
            itrop_arr.unbind(),
            lapse_arr.unbind(),
            success_arr.unbind(),
        ));
    }

    // SAFETY: All five arrays are freshly allocated with exact length `out_len`.
    let (p_raw, h_raw, i_raw, l_raw, s_raw) = unsafe {
        (
            std::slice::from_raw_parts_mut(ptrop_arr.data() as *mut MaybeUninit<f64>, out_len),
            std::slice::from_raw_parts_mut(htrop_arr.data() as *mut MaybeUninit<f64>, out_len),
            std::slice::from_raw_parts_mut(itrop_arr.data() as *mut MaybeUninit<i32>, out_len),
            std::slice::from_raw_parts_mut(lapse_arr.data() as *mut MaybeUninit<f64>, out_len),
            std::slice::from_raw_parts_mut(success_arr.data() as *mut MaybeUninit<bool>, out_len),
        )
    };

    match &t_in {
        FloatInput::F64(arr) => run_c_order_nd_typed(
            py, arr, p_s, outer, nlev, inner, axis, &out_shape, tmsg, lapsec, punit, p_raw, h_raw,
            i_raw, l_raw, s_raw,
        )?,
        FloatInput::F32(arr) => run_c_order_nd_typed(
            py, arr, p_s, outer, nlev, inner, axis, &out_shape, tmsg, lapsec, punit, p_raw, h_raw,
            i_raw, l_raw, s_raw,
        )?,
    }

    Ok((
        ptrop_arr.unbind(),
        htrop_arr.unbind(),
        itrop_arr.unbind(),
        lapse_arr.unbind(),
        success_arr.unbind(),
    ))
}

/// Register the `troposphere` submodule on `_backend_rs`.
pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(parent.py(), "troposphere")?;
    m.add_function(wrap_pyfunction!(tropopause_grid_2d, &m)?)?;
    m.add_function(wrap_pyfunction!(tropopause_grid_3d, &m)?)?;
    m.add_function(wrap_pyfunction!(tropopause_grid_4d, &m)?)?;
    m.add_function(wrap_pyfunction!(tropopause_grid_c_order, &m)?)?;
    m.add_function(wrap_pyfunction!(tropopause_profile_1d, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}
