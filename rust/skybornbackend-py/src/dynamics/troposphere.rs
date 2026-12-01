//! PyO3 bindings for `skyborn-dynamics::troposphere` (`tropopause_grid_2d/3d/4d`, `tropopause_profile_1d`).

use std::mem::MaybeUninit;

use numpy::ndarray::{ArrayView2, ArrayView3, ArrayView4, Ix2, Ix3, Ix4};
use numpy::{
    PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray1, PyReadonlyArrayDyn,
    PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;
use skyborn_core::{BackendFloat, PAR_WORK_THRESHOLD};
use skyborn_dynamics::troposphere::{
    is_missing_value, tropopause_grid_2d_uninit as rs_tropopause_grid_2d_uninit,
    tropopause_profile_1d as rs_tropopause_profile_1d, PreparedLevels, TropopauseResult,
    TropopauseScratch,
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
            Self::Borrowed(a) => a.as_slice().expect("validated contiguous"),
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

    fn shape(&self) -> &[usize] {
        match self {
            Self::F64(a) => a.shape(),
            Self::F32(a) => a.shape(),
        }
    }
}

#[derive(Clone, Copy)]
struct DisjointBoolPtr(*mut MaybeUninit<bool>);

// SAFETY: Callers map each `(i, j, ...)` bijectively to a unique C-order index.
unsafe impl Send for DisjointBoolPtr {}
// SAFETY: Same disjoint-index invariant as `Send`.
unsafe impl Sync for DisjointBoolPtr {}

impl DisjointBoolPtr {
    #[inline(always)]
    unsafe fn write_at(self, offset: usize, val: bool) {
        (*self.0.add(offset)).write(val);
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

        if total >= PAR_WORK_THRESHOLD && nspatial >= 2 {
            let chunk_pts = (PAR_WORK_THRESHOLD / nlev.max(1)).clamp(1, nspatial);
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
    success_c_ptr: DisjointBoolPtr,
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
                // SAFETY: `idx` ranges bijectively over `0..nspatial`.
                unsafe { success_c_ptr.write_at(idx, miss.success) };
            }
            return;
        }

        let eval_flat = |flat: usize, scratch: &mut TropopauseScratch| -> (usize, TropopauseResult) {
            let i = flat % nlat;
            let j = flat / nlat;
            scratch.ensure_len(nlev);
            let valid = load_profile(i, j, &mut scratch.profile_t[..nlev]);
            let res = if valid {
                prep.eval_scratch_profile(tmsg, lapsec, punit, scratch)
            } else {
                eval_missing_result(tmsg)
            };
            (i * nlon + j, res)
        };

        if total >= PAR_WORK_THRESHOLD && nspatial >= 2 {
            let chunk_pts = (PAR_WORK_THRESHOLD / nlev.max(1)).clamp(1, nspatial);
            ptrop_hpa
                .par_chunks_mut(chunk_pts)
                .zip(htrop_m.par_chunks_mut(chunk_pts))
                .zip(itrop.par_chunks_mut(chunk_pts))
                .zip(lapse_rate.par_chunks_mut(chunk_pts))
                .enumerate()
                .for_each_init(
                    || TropopauseScratch::with_capacity(nlev),
                    |scratch, (chunk_idx, (((p_c, h_c), i_c), l_c))| {
                        let start = chunk_idx * chunk_pts;
                        for local in 0..p_c.len() {
                            let (c_off, res) = eval_flat(start + local, scratch);
                            p_c[local].write(res.ptrop_hpa);
                            h_c[local].write(res.htrop_m);
                            i_c[local].write(res.itrop);
                            l_c[local].write(res.lapse_rate);
                            // SAFETY: `c_off = i * nlon + j` is injective across `(i, j)`.
                            unsafe { success_c_ptr.write_at(c_off, res.success) };
                        }
                    },
                );
        } else {
            let mut scratch = TropopauseScratch::with_capacity(nlev);
            for flat in 0..nspatial {
                let (c_off, res) = eval_flat(flat, &mut scratch);
                ptrop_hpa[flat].write(res.ptrop_hpa);
                htrop_m[flat].write(res.htrop_m);
                itrop[flat].write(res.itrop);
                lapse_rate[flat].write(res.lapse_rate);
                // SAFETY: `c_off = i * nlon + j` is injective across `(i, j)`.
                unsafe { success_c_ptr.write_at(c_off, res.success) };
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
    success_c_ptr: DisjointBoolPtr,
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
                // SAFETY: `flat` ranges bijectively over `0..total_out`.
                unsafe { success_c_ptr.write_at(flat, miss.success) };
            }
            return;
        }

        let eval_flat = |flat: usize, scratch: &mut TropopauseScratch| -> (usize, TropopauseResult) {
            let i = flat % nlat;
            let rem = flat / nlat;
            let j = rem % nlon;
            let t = rem / nlon;
            scratch.ensure_len(nlev);
            let valid = load_profile(i, j, t, &mut scratch.profile_t[..nlev]);
            let res = if valid {
                prep.eval_scratch_profile(tmsg, lapsec, punit, scratch)
            } else {
                eval_missing_result(tmsg)
            };
            ((i * nlon + j) * ntime + t, res)
        };

        if total >= PAR_WORK_THRESHOLD && total_out >= 2 {
            let chunk_pts = (PAR_WORK_THRESHOLD / nlev.max(1)).clamp(1, total_out);
            ptrop_hpa
                .par_chunks_mut(chunk_pts)
                .zip(htrop_m.par_chunks_mut(chunk_pts))
                .zip(itrop.par_chunks_mut(chunk_pts))
                .zip(lapse_rate.par_chunks_mut(chunk_pts))
                .enumerate()
                .for_each_init(
                    || TropopauseScratch::with_capacity(nlev),
                    |scratch, (chunk_idx, (((p_c, h_c), i_c), l_c))| {
                        let start = chunk_idx * chunk_pts;
                        for local in 0..p_c.len() {
                            let (c_off, res) = eval_flat(start + local, scratch);
                            p_c[local].write(res.ptrop_hpa);
                            h_c[local].write(res.htrop_m);
                            i_c[local].write(res.itrop);
                            l_c[local].write(res.lapse_rate);
                            // SAFETY: `(i * nlon + j) * ntime + t` is injective across `(i, j, t)`.
                            unsafe { success_c_ptr.write_at(c_off, res.success) };
                        }
                    },
                );
        } else {
            let mut scratch = TropopauseScratch::with_capacity(nlev);
            for flat in 0..total_out {
                let (c_off, res) = eval_flat(flat, &mut scratch);
                ptrop_hpa[flat].write(res.ptrop_hpa);
                htrop_m[flat].write(res.htrop_m);
                itrop[flat].write(res.itrop);
                lapse_rate[flat].write(res.lapse_rate);
                // SAFETY: `(i * nlon + j) * ntime + t` is injective across `(i, j, t)`.
                unsafe { success_c_ptr.write_at(c_off, res.success) };
            }
        }
    });
}

#[inline(always)]
fn load_from_view2_col_stride<T: BackendFloat>(
    tfull_f: &[T],
    idx: usize,
    nspatial: usize,
    tmsg: f64,
    dst: &mut [f64],
) -> bool {
    for (k, out) in dst.iter_mut().enumerate() {
        let val = tfull_f[k * nspatial + idx].to_f64();
        if is_missing_value(val, tmsg) {
            return false;
        }
        *out = val;
    }
    true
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
    let p_raw =
        unsafe { std::slice::from_raw_parts_mut(ptrop_arr.data() as *mut MaybeUninit<f64>, nspatial) };
    let h_raw =
        unsafe { std::slice::from_raw_parts_mut(htrop_arr.data() as *mut MaybeUninit<f64>, nspatial) };
    let i_raw =
        unsafe { std::slice::from_raw_parts_mut(itrop_arr.data() as *mut MaybeUninit<i32>, nspatial) };
    let l_raw =
        unsafe { std::slice::from_raw_parts_mut(lapse_arr.data() as *mut MaybeUninit<f64>, nspatial) };
    let s_raw = unsafe {
        std::slice::from_raw_parts_mut(success_arr.data() as *mut MaybeUninit<bool>, nspatial)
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
            PyArray2::<bool>::new(py, [nlat, nlon], false),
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

    let p_raw =
        unsafe { std::slice::from_raw_parts_mut(ptrop_arr.data() as *mut MaybeUninit<f64>, out_len) };
    let h_raw =
        unsafe { std::slice::from_raw_parts_mut(htrop_arr.data() as *mut MaybeUninit<f64>, out_len) };
    let i_raw =
        unsafe { std::slice::from_raw_parts_mut(itrop_arr.data() as *mut MaybeUninit<i32>, out_len) };
    let l_raw =
        unsafe { std::slice::from_raw_parts_mut(lapse_arr.data() as *mut MaybeUninit<f64>, out_len) };
    let s_ptr = DisjointBoolPtr(success_arr.data() as *mut MaybeUninit<bool>);

    match &t_in {
        FloatInput::F64(arr) => {
            if arr.is_fortran_contiguous() {
                if let Some(t_s) = arr.as_array().reversed_axes().to_slice() {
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
                        s_ptr,
                        |i, j, dst| load_from_view2_col_stride(t_s, j * nlat + i, out_len, tmsg, dst),
                    );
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
                s_ptr,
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
                s_ptr,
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
            PyArray3::<bool>::new(py, [nlat, nlon, ntime], false),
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

    let p_raw =
        unsafe { std::slice::from_raw_parts_mut(ptrop_arr.data() as *mut MaybeUninit<f64>, out_len) };
    let h_raw =
        unsafe { std::slice::from_raw_parts_mut(htrop_arr.data() as *mut MaybeUninit<f64>, out_len) };
    let i_raw =
        unsafe { std::slice::from_raw_parts_mut(itrop_arr.data() as *mut MaybeUninit<i32>, out_len) };
    let l_raw =
        unsafe { std::slice::from_raw_parts_mut(lapse_arr.data() as *mut MaybeUninit<f64>, out_len) };
    let s_ptr = DisjointBoolPtr(success_arr.data() as *mut MaybeUninit<bool>);

    match &t_in {
        FloatInput::F64(arr) => {
            if arr.is_fortran_contiguous() {
                if let Some(t_s) = arr.as_array().reversed_axes().to_slice() {
                    let t_plane = nspatial * nlev;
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
                        s_ptr,
                        |i, j, t, dst| {
                            load_from_view2_col_stride(
                                &t_s[t * t_plane..(t + 1) * t_plane],
                                j * nlat + i,
                                nspatial,
                                tmsg,
                                dst,
                            )
                        },
                    );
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
                s_ptr,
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
                s_ptr,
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

    let res = rs_tropopause_profile_1d(p_s, t_s, tmsg, lapsec, punit)
        .map_err(PyValueError::new_err)?;
    Ok((
        res.ptrop_hpa,
        res.htrop_m,
        res.itrop,
        res.lapse_rate,
        res.success,
    ))
}

/// Register the `troposphere` submodule on `_backend_rs`.
pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(parent.py(), "troposphere")?;
    m.add_function(wrap_pyfunction!(tropopause_grid_2d, &m)?)?;
    m.add_function(wrap_pyfunction!(tropopause_grid_3d, &m)?)?;
    m.add_function(wrap_pyfunction!(tropopause_grid_4d, &m)?)?;
    m.add_function(wrap_pyfunction!(tropopause_profile_1d, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}
