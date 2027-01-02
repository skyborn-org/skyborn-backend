//! Pure-Rust pressure-coordinate vertical interpolation kernels (`int2p`).
//!
//! Provides both:
//! - [`dinterp_pressure_1d`]: exact legacy parity with `int2p_kernels.f90` / `DINT2P`.
//! - [`interp_pressure_corder`] / [`interp_pressure_corder_1d_pin`] / [`Int2pScratch`]:
//!   universal `f32`/`f64`, arbitrary `lev_axis`, `rayon`-parallel kernels with internal `f64` math
//!   and `NaN` / custom `spvl` missing-value handling.

use std::mem::MaybeUninit;

use skyborn_core::fast_math::fast_ln_f64_hp;
use skyborn_core::parallel::{
    current_num_threads, par_for_each_index, par_for_each_init, DisjointChunksMut,
};
use skyborn_core::{BackendFloat, PAR_WORK_THRESHOLD};

/// Missing-value configuration shared across `int2p` and `isentropic` kernels.
///
/// When `spvl` is `None` or `NaN`, any non-finite input is treated as missing and missing
/// outputs are filled with `NaN`. When `spvl` is finite, both non-finite inputs and values equal
/// to `spvl` (in either `f64` or target float precision `T`) are treated as missing.
#[derive(Clone, Copy, Debug, Default)]
pub struct MissingSpec {
    /// Optional finite special missing value (`None` means `NaN`-driven missingness).
    pub spvl: Option<f64>,
}

impl MissingSpec {
    /// Returns `true` when `val` is non-finite or matches the configured finite `spvl`.
    #[inline]
    pub fn is_missing<T: BackendFloat>(self, val: T) -> bool {
        if !val.is_finite() {
            return true;
        }
        match self.spvl {
            Some(s) if s.is_finite() => {
                let s_t = T::from_f64(s);
                (s_t.is_finite() && val == s_t) || val.to_f64() == s
            }
            _ => false,
        }
    }

    /// Returns the output missing fill value in type `O`.
    #[inline]
    pub fn out_fill<O: BackendFloat>(self) -> O {
        match self.spvl {
            Some(s) if s.is_finite() => {
                let s_o = O::from_f64(s);
                if s_o.is_finite() {
                    s_o
                } else {
                    O::NAN
                }
            }
            _ => O::NAN,
        }
    }
}

/// Reusable thread-local scratch workspace for 1D pressure-profile compaction.
#[derive(Clone, Debug, Default)]
pub struct Int2pScratch {
    /// Valid source pressures compacted and oriented in descending order.
    pub p_valid: Vec<f64>,
    /// Valid source field values corresponding to `p_valid`.
    pub x_valid: Vec<f64>,
}

impl Int2pScratch {
    /// Creates scratch buffers pre-sized for profiles of length `nlev`.
    pub fn with_capacity(nlev: usize) -> Self {
        Self {
            p_valid: Vec::with_capacity(nlev),
            x_valid: Vec::with_capacity(nlev),
        }
    }
}

/// Precomputed vertical lookup and interpolation weights for a 1D pressure profile.
#[derive(Clone, Copy, Debug)]
enum PoutPlan {
    Missing,
    Exact(usize),
    Interp {
        idx_hi: usize,
        idx_lo: usize,
        weight: f64,
        low_extrap_compat: bool,
    },
}

/// Wrapper allowing parallel disjoint writes to a shared output slice across column indices.
struct DisjointMutPtr<T>(*mut T);

// SAFETY: Callers partition `(outer, inner)` column indices disjointly across tasks, and the
// mapping `(outer, k, inner) -> outer * (npout * ninner) + k * ninner + inner` is injective.
unsafe impl<T: Send> Send for DisjointMutPtr<T> {}
// SAFETY: Same disjoint-index invariant as `Send`.
unsafe impl<T: Send> Sync for DisjointMutPtr<T> {}

impl<T> Copy for DisjointMutPtr<T> {}
impl<T> Clone for DisjointMutPtr<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> DisjointMutPtr<T> {
    /// # Safety
    /// Caller must ensure `offset` is in bounds and disjoint across concurrent threads.
    #[inline]
    unsafe fn write_at(self, offset: usize, val: T) {
        // SAFETY: Caller guarantees `offset` is in bounds and disjoint across threads.
        unsafe {
            *self.0.add(offset) = val;
        }
    }
}

#[inline]
fn interpolate_linear(x_hi: f64, x_lo: f64, p_target: f64, p_hi: f64, p_lo: f64) -> f64 {
    x_lo + ((x_hi - x_lo) / (p_hi - p_lo)) * (p_target - p_lo)
}

#[inline]
fn interpolate_log(x_hi: f64, x_lo: f64, p_target: f64, p_hi: f64, p_lo: f64) -> f64 {
    let ln_lo = fast_ln_f64_hp(p_lo);
    x_lo + ((x_hi - x_lo) / (fast_ln_f64_hp(p_hi) - ln_lo)) * (fast_ln_f64_hp(p_target) - ln_lo)
}

/// Preserves the archived `DINT2P` low-end log extrapolation convention from `int2p_kernels.f90`.
#[inline]
fn extrapolate_log_low_compat(x_hi: f64, x_lo: f64, p_target: f64, p_hi: f64, p_lo: f64) -> f64 {
    let ln_hi = fast_ln_f64_hp(p_hi);
    x_lo + ((x_lo - x_hi) / (fast_ln_f64_hp(p_lo) - ln_hi)) * (fast_ln_f64_hp(p_target) - ln_hi)
}

#[inline]
fn interpolate_value(
    x_hi: f64,
    x_lo: f64,
    p_target: f64,
    p_hi: f64,
    p_lo: f64,
    loglin: i32,
) -> f64 {
    if loglin == 1 {
        interpolate_linear(x_hi, x_lo, p_target, p_hi, p_lo)
    } else {
        interpolate_log(x_hi, x_lo, p_target, p_hi, p_lo)
    }
}

#[inline]
fn locate_exact_match_desc(target: f64, levels: &[f64]) -> Option<usize> {
    let mut low = 0_isize;
    let mut high = (levels.len() as isize) - 1;
    while low <= high {
        let mid = low + (high - low) / 2;
        let p_mid = levels[mid as usize];
        if target == p_mid {
            return Some(mid as usize);
        }
        if target > p_mid {
            high = mid - 1;
        } else {
            low = mid + 1;
        }
    }
    None
}

#[inline]
fn locate_interval_desc(target: f64, levels: &[f64]) -> Option<usize> {
    let nlev = levels.len();
    if nlev < 2 || target >= levels[0] || target <= levels[nlev - 1] {
        return None;
    }
    let mut low = 0_isize;
    let mut high = (nlev as isize) - 2;
    while low <= high {
        let mid = low + (high - low) / 2;
        let idx = mid as usize;
        let p_hi = levels[idx];
        let p_lo = levels[idx + 1];
        if target < p_hi && target > p_lo {
            return Some(idx);
        }
        if target > p_hi {
            high = mid - 1;
        } else {
            low = mid + 1;
        }
    }
    None
}

#[inline]
fn eval_point_desc(
    p_target: f64,
    p_valid: &[f64],
    x_valid: &[f64],
    linlog: i32,
    missing_out: f64,
) -> f64 {
    let nvalid = p_valid.len();
    if nvalid < 2 {
        return missing_out;
    }

    let p_top = p_valid[0];
    let p_bot = p_valid[nvalid - 1];
    let loglin = linlog.abs();

    if p_target > p_top {
        if linlog < 0 {
            return interpolate_value(x_valid[0], x_valid[1], p_target, p_top, p_valid[1], loglin);
        }
        return missing_out;
    }

    if p_target < p_bot {
        if linlog < 0 {
            if loglin == 1 {
                return interpolate_value(
                    x_valid[nvalid - 2],
                    x_valid[nvalid - 1],
                    p_target,
                    p_valid[nvalid - 2],
                    p_bot,
                    loglin,
                );
            }
            return extrapolate_log_low_compat(
                x_valid[nvalid - 2],
                x_valid[nvalid - 1],
                p_target,
                p_valid[nvalid - 2],
                p_bot,
            );
        }
        return missing_out;
    }

    if p_target == p_top {
        return x_valid[0];
    }
    if p_target == p_bot {
        return x_valid[nvalid - 1];
    }

    let mut low = 0_isize;
    let mut high = (nvalid as isize) - 2;
    while low <= high {
        let mid = low + (high - low) / 2;
        let idx = mid as usize;
        let p_hi = p_valid[idx];
        let p_lo = p_valid[idx + 1];
        if p_target == p_hi {
            return x_valid[idx];
        }
        if p_target == p_lo {
            return x_valid[idx + 1];
        }
        if p_target < p_hi && p_target > p_lo {
            return interpolate_value(x_valid[idx], x_valid[idx + 1], p_target, p_hi, p_lo, loglin);
        }
        if p_target > p_hi {
            high = mid - 1;
        } else {
            low = mid + 1;
        }
    }

    missing_out
}

trait F64OutSlot: Send {
    fn put(&mut self, val: f64);
}

impl F64OutSlot for f64 {
    #[inline(always)]
    fn put(&mut self, val: f64) {
        *self = val;
    }
}

impl F64OutSlot for MaybeUninit<f64> {
    #[inline(always)]
    fn put(&mut self, val: f64) {
        self.write(val);
    }
}

const STACK_NLEV_CAP: usize = 256;

#[inline(always)]
fn eval_desc_monotonic<S: F64OutSlot>(
    ppout: &[f64],
    xxout: &mut [S],
    p_valid: &[f64],
    x_valid: &[f64],
    linlog: i32,
    xmsg: f64,
    reverse_output: bool,
) {
    let nvalid = p_valid.len();
    let npout = ppout.len();
    let p_top = p_valid[0];
    let p_bot = p_valid[nvalid - 1];
    let loglin = linlog.abs();

    let mut cursor = 0usize;
    let mut cached_idx = usize::MAX;
    let mut cached_ln_hi = 0.0_f64;
    let mut cached_ln_lo = 0.0_f64;

    let mut step = |dst_idx: usize| {
        let p_target = ppout[dst_idx];
        let val = if p_target == xmsg {
            xmsg
        } else if p_target > p_top {
            if linlog < 0 {
                interpolate_value(x_valid[0], x_valid[1], p_target, p_top, p_valid[1], loglin)
            } else {
                xmsg
            }
        } else if p_target < p_bot {
            if linlog < 0 {
                if loglin == 1 {
                    interpolate_value(
                        x_valid[nvalid - 2],
                        x_valid[nvalid - 1],
                        p_target,
                        p_valid[nvalid - 2],
                        p_bot,
                        loglin,
                    )
                } else {
                    extrapolate_log_low_compat(
                        x_valid[nvalid - 2],
                        x_valid[nvalid - 1],
                        p_target,
                        p_valid[nvalid - 2],
                        p_bot,
                    )
                }
            } else {
                xmsg
            }
        } else if p_target == p_top {
            x_valid[0]
        } else if p_target == p_bot {
            x_valid[nvalid - 1]
        } else if p_target > p_valid[cursor] {
            eval_point_desc(p_target, p_valid, x_valid, linlog, xmsg)
        } else {
            while cursor + 2 < nvalid && p_valid[cursor + 1] > p_target {
                cursor += 1;
            }
            let p_hi = p_valid[cursor];
            let p_lo = p_valid[cursor + 1];
            if p_target == p_hi {
                x_valid[cursor]
            } else if p_target == p_lo {
                x_valid[cursor + 1]
            } else if p_target < p_hi && p_target > p_lo {
                if loglin == 1 {
                    interpolate_linear(x_valid[cursor], x_valid[cursor + 1], p_target, p_hi, p_lo)
                } else {
                    if cursor != cached_idx {
                        if cached_idx != usize::MAX && cursor == cached_idx + 1 {
                            cached_ln_hi = cached_ln_lo;
                            cached_ln_lo = fast_ln_f64_hp(p_lo);
                        } else {
                            cached_ln_hi = fast_ln_f64_hp(p_hi);
                            cached_ln_lo = fast_ln_f64_hp(p_lo);
                        }
                        cached_idx = cursor;
                    }
                    let x_hi = x_valid[cursor];
                    let x_lo = x_valid[cursor + 1];
                    x_lo + ((x_hi - x_lo) / (cached_ln_hi - cached_ln_lo))
                        * (fast_ln_f64_hp(p_target) - cached_ln_lo)
                }
            } else {
                eval_point_desc(p_target, p_valid, x_valid, linlog, xmsg)
            }
        };
        xxout[dst_idx].put(val);
    };

    if reverse_output {
        for dst_idx in (0..npout).rev() {
            step(dst_idx);
        }
    } else {
        for dst_idx in 0..npout {
            step(dst_idx);
        }
    }
}

fn dinterp_pressure_1d_impl<S: F64OutSlot>(
    ppin: &[f64],
    xxin: &[f64],
    ppout: &[f64],
    xxout: &mut [S],
    linlog: i32,
    xmsg: f64,
) -> Result<i32, String> {
    if ppin.len() != xxin.len() {
        return Err("ppin and xxin must have the same length".to_string());
    }
    if xxout.len() != ppout.len() {
        return Err("xxout and ppout must have the same length".to_string());
    }
    let npin = ppin.len();
    let npout = ppout.len();
    if npin < 2 || npout < 1 {
        for slot in xxout.iter_mut() {
            slot.put(xmsg);
        }
        return Ok(1);
    }

    let reverse_input = ppin[0] < ppin[1];
    let reverse_output = npout > 1 && ppout[0] < ppout[1];

    // Fast zero-copy path when input is already descending and contains no `xmsg`.
    if !reverse_input && !ppin.contains(&xmsg) && !xxin.contains(&xmsg) {
        if npout >= PAR_WORK_THRESHOLD {
            let chunk_size = npout
                .div_ceil(current_num_threads().saturating_mul(4))
                .max(1);
            let out_ch = DisjointChunksMut::new(xxout, chunk_size);
            par_for_each_index(out_ch.len(), &|cidx| {
                let start = cidx * chunk_size;
                let dst = out_ch.take(cidx);
                for (offset, slot) in dst.iter_mut().enumerate() {
                    let p_target = ppout[start + offset];
                    slot.put(if p_target == xmsg {
                        xmsg
                    } else {
                        eval_point_desc(p_target, ppin, xxin, linlog, xmsg)
                    });
                }
            });
        } else {
            eval_desc_monotonic(ppout, xxout, ppin, xxin, linlog, xmsg, reverse_output);
        }
        return Ok(0);
    }

    let (p_valid_ref, x_valid_ref): (&[f64], &[f64]);
    let mut p_stack = [const { MaybeUninit::<f64>::uninit() }; STACK_NLEV_CAP];
    let mut x_stack = [const { MaybeUninit::<f64>::uninit() }; STACK_NLEV_CAP];
    let mut p_heap = Vec::new();
    let mut x_heap = Vec::new();
    let mut nvalid = 0usize;

    if npin <= STACK_NLEV_CAP {
        if reverse_input {
            for i in (0..npin).rev() {
                let p = ppin[i];
                let x = xxin[i];
                if p != xmsg && x != xmsg {
                    p_stack[nvalid].write(p);
                    x_stack[nvalid].write(x);
                    nvalid += 1;
                }
            }
        } else {
            for i in 0..npin {
                let p = ppin[i];
                let x = xxin[i];
                if p != xmsg && x != xmsg {
                    p_stack[nvalid].write(p);
                    x_stack[nvalid].write(x);
                    nvalid += 1;
                }
            }
        }
        // SAFETY: `0..nvalid` elements were initialized right above.
        unsafe {
            p_valid_ref = std::slice::from_raw_parts(p_stack.as_ptr() as *const f64, nvalid);
            x_valid_ref = std::slice::from_raw_parts(x_stack.as_ptr() as *const f64, nvalid);
        }
    } else {
        p_heap.reserve(npin);
        x_heap.reserve(npin);
        if reverse_input {
            for i in (0..npin).rev() {
                let p = ppin[i];
                let x = xxin[i];
                if p != xmsg && x != xmsg {
                    p_heap.push(p);
                    x_heap.push(x);
                }
            }
        } else {
            for i in 0..npin {
                let p = ppin[i];
                let x = xxin[i];
                if p != xmsg && x != xmsg {
                    p_heap.push(p);
                    x_heap.push(x);
                }
            }
        }
        p_valid_ref = p_heap.as_slice();
        x_valid_ref = x_heap.as_slice();
        nvalid = p_valid_ref.len();
    }

    if nvalid < 2 {
        for slot in xxout.iter_mut() {
            slot.put(xmsg);
        }
        return Ok(1000);
    }

    if npout >= PAR_WORK_THRESHOLD {
        let chunk_size = npout
            .div_ceil(current_num_threads().saturating_mul(4))
            .max(1);
        let out_ch = DisjointChunksMut::new(xxout, chunk_size);
        par_for_each_index(out_ch.len(), &|cidx| {
            let start = cidx * chunk_size;
            let dst = out_ch.take(cidx);
            for (offset, slot) in dst.iter_mut().enumerate() {
                let p_target = ppout[start + offset];
                slot.put(if p_target == xmsg {
                    xmsg
                } else {
                    eval_point_desc(p_target, p_valid_ref, x_valid_ref, linlog, xmsg)
                });
            }
        });
    } else {
        eval_desc_monotonic(
            ppout,
            xxout,
            p_valid_ref,
            x_valid_ref,
            linlog,
            xmsg,
            reverse_output,
        );
    }

    Ok(0)
}

/// Legacy 1D pressure-coordinate interpolation kernel matching `int2p_kernels.f90`.
///
/// Returns `(xxout, ier)` where `ier == 0` on success, `ier == 1` when `ppin.len() < 2` or
/// `ppout.is_empty()`, and `ier == 1000` when fewer than 2 non-missing input levels exist.
pub fn dinterp_pressure_1d(
    ppin: &[f64],
    xxin: &[f64],
    ppout: &[f64],
    linlog: i32,
    xmsg: f64,
) -> Result<(Vec<f64>, i32), String> {
    if ppin.len() != xxin.len() {
        return Err("ppin and xxin must have the same length".to_string());
    }
    let mut xxout = vec![xmsg; ppout.len()];
    let ier = dinterp_pressure_1d_impl(ppin, xxin, ppout, &mut xxout, linlog, xmsg)?;
    Ok((xxout, ier))
}

/// Legacy 1D pressure-coordinate interpolation writing directly into uninitialized memory.
///
/// When `Ok(ier)` is returned, all elements of `xxout` are initialized.
pub fn dinterp_pressure_1d_uninit(
    ppin: &[f64],
    xxin: &[f64],
    ppout: &[f64],
    xxout: &mut [MaybeUninit<f64>],
    linlog: i32,
    xmsg: f64,
) -> Result<i32, String> {
    dinterp_pressure_1d_impl(ppin, xxin, ppout, xxout, linlog, xmsg)
}

/// Evaluates one pre-compacted profile in `scratch` (descending `p_valid`) onto `pout`.
#[inline]
pub fn eval_compacted_profile<O: BackendFloat>(
    p_valid: &[f64],
    x_valid: &[f64],
    pout: &[f64],
    linlog: i32,
    out_fill: O,
    mut write_at: impl FnMut(usize, O),
) {
    let npout = pout.len();
    if p_valid.len() < 2 {
        for k in 0..npout {
            write_at(k, out_fill);
        }
        return;
    }

    let out_fill_f64 = out_fill.to_f64();
    for (k, &p_target) in pout.iter().enumerate() {
        if !p_target.is_finite() {
            write_at(k, out_fill);
        } else {
            let val = eval_point_desc(p_target, p_valid, x_valid, linlog, out_fill_f64);
            if val.is_finite() {
                write_at(k, O::from_f64(val));
            } else {
                write_at(k, out_fill);
            }
        }
    }
}

/// Compacts, orients descending, and interpolates one `(pin, xin)` profile into `write_at`.
///
/// Suitable for strided / non-contiguous ND views where inputs are yielded via iterators.
#[inline]
pub fn interp_profile_from_iter<P, X, O>(
    pin_xin: impl Iterator<Item = (P, X)>,
    pout: &[f64],
    linlog: i32,
    missing: MissingSpec,
    scratch: &mut Int2pScratch,
    mut write_at: impl FnMut(usize, O),
) where
    P: BackendFloat,
    X: BackendFloat,
    O: BackendFloat,
{
    scratch.p_valid.clear();
    scratch.x_valid.clear();
    for (p, x) in pin_xin {
        if !missing.is_missing(p) && !missing.is_missing(x) {
            scratch.p_valid.push(p.to_f64());
            scratch.x_valid.push(x.to_f64());
        }
    }

    let nvalid = scratch.p_valid.len();
    if nvalid >= 2 && scratch.p_valid[0] < scratch.p_valid[nvalid - 1] {
        scratch.p_valid.reverse();
        scratch.x_valid.reverse();
    }

    let out_fill = missing.out_fill::<O>();
    eval_compacted_profile(
        &scratch.p_valid,
        &scratch.x_valid,
        pout,
        linlog,
        out_fill,
        &mut write_at,
    );
}

fn build_1d_pin_plan<P: BackendFloat>(
    pin: &[P],
    pout: &[f64],
    linlog: i32,
    missing: MissingSpec,
) -> (Vec<usize>, Vec<f64>, Vec<PoutPlan>) {
    let nlev = pin.len();
    let mut valid_indices = Vec::with_capacity(nlev);
    let mut p_valid = Vec::with_capacity(nlev);
    for (k, &p) in pin.iter().enumerate() {
        if !missing.is_missing(p) {
            valid_indices.push(k);
            p_valid.push(p.to_f64());
        }
    }

    if p_valid.len() >= 2 && p_valid[0] < p_valid[p_valid.len() - 1] {
        valid_indices.reverse();
        p_valid.reverse();
    }

    let nvalid = p_valid.len();
    if nvalid < 2 {
        return (valid_indices, p_valid, vec![PoutPlan::Missing; pout.len()]);
    }

    let loglin = linlog.abs();
    let mut plans = Vec::with_capacity(pout.len());
    for &p_target in pout {
        if !p_target.is_finite() {
            plans.push(PoutPlan::Missing);
            continue;
        }
        if let Some(exact_idx) = locate_exact_match_desc(p_target, &p_valid) {
            plans.push(PoutPlan::Exact(valid_indices[exact_idx]));
            continue;
        }
        if p_target > p_valid[0] {
            if linlog < 0 {
                let p_hi = p_valid[0];
                let p_lo = p_valid[1];
                let weight = if loglin == 1 {
                    (p_target - p_lo) / (p_hi - p_lo)
                } else {
                    (fast_ln_f64_hp(p_target) - fast_ln_f64_hp(p_lo))
                        / (fast_ln_f64_hp(p_hi) - fast_ln_f64_hp(p_lo))
                };
                plans.push(PoutPlan::Interp {
                    idx_hi: valid_indices[0],
                    idx_lo: valid_indices[1],
                    weight,
                    low_extrap_compat: false,
                });
            } else {
                plans.push(PoutPlan::Missing);
            }
            continue;
        }
        if p_target < p_valid[nvalid - 1] {
            if linlog < 0 {
                let p_hi = p_valid[nvalid - 2];
                let p_lo = p_valid[nvalid - 1];
                if loglin == 1 {
                    plans.push(PoutPlan::Interp {
                        idx_hi: valid_indices[nvalid - 2],
                        idx_lo: valid_indices[nvalid - 1],
                        weight: (p_target - p_lo) / (p_hi - p_lo),
                        low_extrap_compat: false,
                    });
                } else {
                    let ln_hi = fast_ln_f64_hp(p_hi);
                    plans.push(PoutPlan::Interp {
                        idx_hi: valid_indices[nvalid - 2],
                        idx_lo: valid_indices[nvalid - 1],
                        weight: (fast_ln_f64_hp(p_target) - ln_hi) / (fast_ln_f64_hp(p_lo) - ln_hi),
                        low_extrap_compat: true,
                    });
                }
            } else {
                plans.push(PoutPlan::Missing);
            }
            continue;
        }
        if let Some(idx) = locate_interval_desc(p_target, &p_valid) {
            let p_hi = p_valid[idx];
            let p_lo = p_valid[idx + 1];
            let weight = if loglin == 1 {
                (p_target - p_lo) / (p_hi - p_lo)
            } else {
                let ln_lo = fast_ln_f64_hp(p_lo);
                (fast_ln_f64_hp(p_target) - ln_lo) / (fast_ln_f64_hp(p_hi) - ln_lo)
            };
            plans.push(PoutPlan::Interp {
                idx_hi: valid_indices[idx],
                idx_lo: valid_indices[idx + 1],
                weight,
                low_extrap_compat: false,
            });
        } else {
            plans.push(PoutPlan::Missing);
        }
    }

    (valid_indices, p_valid, plans)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_with_1d_plan<X: BackendFloat, O: BackendFloat>(
    plans: &[PoutPlan],
    valid_indices: &[usize],
    p_valid_1d: &[f64],
    pout: &[f64],
    linlog: i32,
    missing: MissingSpec,
    out_fill: O,
    scratch: &mut Int2pScratch,
    get_x: impl Fn(usize) -> X,
    mut write_at: impl FnMut(usize, O),
) {
    if p_valid_1d.len() < 2 {
        for k in 0..pout.len() {
            write_at(k, out_fill);
        }
        return;
    }

    let all_x_valid = valid_indices
        .iter()
        .all(|&idx| !missing.is_missing(get_x(idx)));
    if all_x_valid {
        for (k, &plan) in plans.iter().enumerate() {
            match plan {
                PoutPlan::Missing => write_at(k, out_fill),
                PoutPlan::Exact(src_idx) => {
                    let v = get_x(src_idx).to_f64();
                    write_at(
                        k,
                        if v.is_finite() {
                            O::from_f64(v)
                        } else {
                            out_fill
                        },
                    );
                }
                PoutPlan::Interp {
                    idx_hi,
                    idx_lo,
                    weight,
                    low_extrap_compat,
                } => {
                    let x_hi = get_x(idx_hi).to_f64();
                    let x_lo = get_x(idx_lo).to_f64();
                    let val = if low_extrap_compat {
                        x_lo + (x_lo - x_hi) * weight
                    } else {
                        x_lo + (x_hi - x_lo) * weight
                    };
                    write_at(
                        k,
                        if val.is_finite() {
                            O::from_f64(val)
                        } else {
                            out_fill
                        },
                    );
                }
            }
        }
        return;
    }

    scratch.p_valid.clear();
    scratch.x_valid.clear();
    for (&src_idx, &p_val) in valid_indices.iter().zip(p_valid_1d.iter()) {
        let x_val = get_x(src_idx);
        if !missing.is_missing(x_val) {
            scratch.p_valid.push(p_val);
            scratch.x_valid.push(x_val.to_f64());
        }
    }
    eval_compacted_profile(
        &scratch.p_valid,
        &scratch.x_valid,
        pout,
        linlog,
        out_fill,
        write_at,
    );
}

/// C-order N-D pressure interpolation with full ND `pin` over `(nouter, nlev, ninner)`.
///
/// `pin` and `xin` have length `nouter * nlev * ninner`; `out` has length `nouter * pout.len() * ninner`.
#[allow(clippy::too_many_arguments)]
pub fn interp_pressure_corder<P: BackendFloat, X: BackendFloat, O: BackendFloat>(
    pin: &[P],
    xin: &[X],
    pout: &[f64],
    nouter: usize,
    nlev: usize,
    ninner: usize,
    linlog: i32,
    missing: MissingSpec,
    out: &mut [O],
) -> Result<(), String> {
    let npout = pout.len();
    let in_len = nouter
        .checked_mul(nlev)
        .and_then(|v| v.checked_mul(ninner))
        .ok_or_else(|| "input buffer size overflow".to_string())?;
    let out_len = nouter
        .checked_mul(npout)
        .and_then(|v| v.checked_mul(ninner))
        .ok_or_else(|| "output buffer size overflow".to_string())?;
    if pin.len() != in_len || xin.len() != in_len {
        return Err("pin and xin lengths must match nouter * nlev * ninner".to_string());
    }
    if out.len() != out_len {
        return Err("out length must match nouter * npout * ninner".to_string());
    }

    let total_cols = nouter * ninner;
    if total_cols == 0 || npout == 0 {
        return Ok(());
    }
    let out_fill = missing.out_fill::<O>();
    if nlev < 2 {
        out.fill(out_fill);
        return Ok(());
    }

    let par = total_cols >= 2 && total_cols * (nlev + npout) >= PAR_WORK_THRESHOLD;
    let in_plane = nlev * ninner;
    let out_plane = npout * ninner;

    if par && ninner == 1 {
        let out_ch = DisjointChunksMut::new(out, npout);
        par_for_each_init(
            out_ch.len(),
            || Int2pScratch::with_capacity(nlev),
            |scratch, col_idx| {
                let p_col = &pin[col_idx * nlev..(col_idx + 1) * nlev];
                let x_col = &xin[col_idx * nlev..(col_idx + 1) * nlev];
                let out_col = out_ch.take(col_idx);
                interp_profile_from_iter(
                    p_col.iter().copied().zip(x_col.iter().copied()),
                    pout,
                    linlog,
                    missing,
                    scratch,
                    |k, v| out_col[k] = v,
                );
            },
        );
    } else if par && nouter >= 16 {
        let out_ch = DisjointChunksMut::new(out, out_plane);
        par_for_each_init(
            out_ch.len(),
            || Int2pScratch::with_capacity(nlev),
            |scratch, o_idx| {
                let p_slice = &pin[o_idx * in_plane..(o_idx + 1) * in_plane];
                let x_slice = &xin[o_idx * in_plane..(o_idx + 1) * in_plane];
                let out_slice = out_ch.take(o_idx);
                for inner in 0..ninner {
                    interp_profile_from_iter(
                        (0..nlev)
                            .map(|k| (p_slice[k * ninner + inner], x_slice[k * ninner + inner])),
                        pout,
                        linlog,
                        missing,
                        scratch,
                        |k, v| out_slice[k * ninner + inner] = v,
                    );
                }
            },
        );
    } else if par {
        let out_ptr = DisjointMutPtr(out.as_mut_ptr());
        const TILE: usize = 64;
        let ntiles = total_cols.div_ceil(TILE);
        par_for_each_init(
            ntiles,
            || Int2pScratch::with_capacity(nlev),
            |scratch, tile_idx| {
                let col_start = tile_idx * TILE;
                let col_end = (col_start + TILE).min(total_cols);
                for col_idx in col_start..col_end {
                    let outer = col_idx / ninner;
                    let inner = col_idx % ninner;
                    let in_base = outer * in_plane + inner;
                    let out_base = outer * out_plane + inner;
                    interp_profile_from_iter(
                        (0..nlev).map(|k| (pin[in_base + k * ninner], xin[in_base + k * ninner])),
                        pout,
                        linlog,
                        missing,
                        scratch,
                        |k, v| {
                            // SAFETY: `outer < nouter`, `k < npout`, `inner < ninner`, and each
                            // `col_idx` maps injectively to `(outer, inner)` across threads.
                            unsafe {
                                out_ptr.write_at(out_base + k * ninner, v);
                            }
                        },
                    );
                }
            },
        );
    } else {
        let mut scratch = Int2pScratch::with_capacity(nlev);
        for outer in 0..nouter {
            let p_slice = &pin[outer * in_plane..(outer + 1) * in_plane];
            let x_slice = &xin[outer * in_plane..(outer + 1) * in_plane];
            let out_slice = &mut out[outer * out_plane..(outer + 1) * out_plane];
            for inner in 0..ninner {
                interp_profile_from_iter(
                    (0..nlev).map(|k| (p_slice[k * ninner + inner], x_slice[k * ninner + inner])),
                    pout,
                    linlog,
                    missing,
                    &mut scratch,
                    |k, v| out_slice[k * ninner + inner] = v,
                );
            }
        }
    }

    Ok(())
}

/// C-order N-D pressure interpolation with 1D `pin` (`len == nlev`) over `(nouter, nlev, ninner)`.
///
/// Precomputes pressure brackets and interpolation weights once across all columns when `xin`
/// columns contain no missing values, falling back per-column on missing entries.
#[allow(clippy::too_many_arguments)]
pub fn interp_pressure_corder_1d_pin<P: BackendFloat, X: BackendFloat, O: BackendFloat>(
    pin: &[P],
    xin: &[X],
    pout: &[f64],
    nouter: usize,
    nlev: usize,
    ninner: usize,
    linlog: i32,
    missing: MissingSpec,
    out: &mut [O],
) -> Result<(), String> {
    if pin.len() != nlev {
        return Err("1D pin length must match nlev".to_string());
    }
    let npout = pout.len();
    let in_len = nouter
        .checked_mul(nlev)
        .and_then(|v| v.checked_mul(ninner))
        .ok_or_else(|| "input buffer size overflow".to_string())?;
    let out_len = nouter
        .checked_mul(npout)
        .and_then(|v| v.checked_mul(ninner))
        .ok_or_else(|| "output buffer size overflow".to_string())?;
    if xin.len() != in_len {
        return Err("xin length must match nouter * nlev * ninner".to_string());
    }
    if out.len() != out_len {
        return Err("out length must match nouter * npout * ninner".to_string());
    }

    let total_cols = nouter * ninner;
    if total_cols == 0 || npout == 0 {
        return Ok(());
    }
    let out_fill = missing.out_fill::<O>();
    if nlev < 2 {
        out.fill(out_fill);
        return Ok(());
    }

    let (valid_indices, p_valid_1d, plans) = build_1d_pin_plan(pin, pout, linlog, missing);
    if p_valid_1d.len() < 2 {
        out.fill(out_fill);
        return Ok(());
    }

    let par = total_cols >= 2 && total_cols * (nlev + npout) >= PAR_WORK_THRESHOLD;
    let in_plane = nlev * ninner;
    let out_plane = npout * ninner;

    if par && ninner == 1 {
        let out_ch = DisjointChunksMut::new(out, npout);
        par_for_each_init(
            out_ch.len(),
            || Int2pScratch::with_capacity(nlev),
            |scratch, col_idx| {
                let x_col = &xin[col_idx * nlev..(col_idx + 1) * nlev];
                let out_col = out_ch.take(col_idx);
                eval_with_1d_plan(
                    &plans,
                    &valid_indices,
                    &p_valid_1d,
                    pout,
                    linlog,
                    missing,
                    out_fill,
                    scratch,
                    |k| x_col[k],
                    |k, v| out_col[k] = v,
                );
            },
        );
    } else if par && nouter >= 16 {
        let out_ch = DisjointChunksMut::new(out, out_plane);
        par_for_each_init(
            out_ch.len(),
            || Int2pScratch::with_capacity(nlev),
            |scratch, o_idx| {
                let x_slice = &xin[o_idx * in_plane..(o_idx + 1) * in_plane];
                let out_slice = out_ch.take(o_idx);
                for inner in 0..ninner {
                    eval_with_1d_plan(
                        &plans,
                        &valid_indices,
                        &p_valid_1d,
                        pout,
                        linlog,
                        missing,
                        out_fill,
                        scratch,
                        |k| x_slice[k * ninner + inner],
                        |k, v| out_slice[k * ninner + inner] = v,
                    );
                }
            },
        );
    } else if par {
        let out_ptr = DisjointMutPtr(out.as_mut_ptr());
        const TILE: usize = 64;
        let ntiles = total_cols.div_ceil(TILE);
        par_for_each_init(
            ntiles,
            || Int2pScratch::with_capacity(nlev),
            |scratch, tile_idx| {
                let col_start = tile_idx * TILE;
                let col_end = (col_start + TILE).min(total_cols);
                for col_idx in col_start..col_end {
                    let outer = col_idx / ninner;
                    let inner = col_idx % ninner;
                    let in_base = outer * in_plane + inner;
                    let out_base = outer * out_plane + inner;
                    eval_with_1d_plan(
                        &plans,
                        &valid_indices,
                        &p_valid_1d,
                        pout,
                        linlog,
                        missing,
                        out_fill,
                        scratch,
                        |k| xin[in_base + k * ninner],
                        |k, v| {
                            // SAFETY: `outer < nouter`, `k < npout`, `inner < ninner`, and each
                            // `col_idx` maps injectively to `(outer, inner)` across threads.
                            unsafe {
                                out_ptr.write_at(out_base + k * ninner, v);
                            }
                        },
                    );
                }
            },
        );
    } else {
        let mut scratch = Int2pScratch::with_capacity(nlev);
        for outer in 0..nouter {
            let x_slice = &xin[outer * in_plane..(outer + 1) * in_plane];
            let out_slice = &mut out[outer * out_plane..(outer + 1) * out_plane];
            for inner in 0..ninner {
                eval_with_1d_plan(
                    &plans,
                    &valid_indices,
                    &p_valid_1d,
                    pout,
                    linlog,
                    missing,
                    out_fill,
                    &mut scratch,
                    |k| x_slice[k * ninner + inner],
                    |k, v| out_slice[k * ninner + inner] = v,
                );
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_linear_and_log_exact_and_extrap() {
        let pin = [1000.0, 850.0, 500.0, 200.0];
        let xin = [300.0, 290.0, 260.0, 220.0];
        let pout = [1050.0, 850.0, 700.0, 100.0];
        let xmsg = -9999.0;

        let (out_lin, ier) = dinterp_pressure_1d(&pin, &xin, &pout, 1, xmsg).unwrap();
        assert_eq!(ier, 0);
        assert_eq!(out_lin[0], xmsg);
        assert!((out_lin[1] - 290.0).abs() < 1e-14);
        let exp_700 = 260.0 + ((290.0 - 260.0) / (850.0 - 500.0)) * (700.0 - 500.0);
        assert!((out_lin[2] - exp_700).abs() < 1e-13);
        assert_eq!(out_lin[3], xmsg);

        // Increasing input and output order must give identical result at 700 hPa
        let pin_inc = [200.0, 500.0, 850.0, 1000.0];
        let xin_inc = [220.0, 260.0, 290.0, 300.0];
        let pout_inc = [100.0, 700.0, 850.0, 1050.0];
        let (out_inc, ier_inc) =
            dinterp_pressure_1d(&pin_inc, &xin_inc, &pout_inc, -2, xmsg).unwrap();
        assert_eq!(ier_inc, 0);
        assert!((out_inc[2] - 290.0).abs() < 1e-14);
        assert!(out_inc[0].is_finite() && out_inc[0] != xmsg);
        assert!(out_inc[3].is_finite() && out_inc[3] != xmsg);
    }

    #[test]
    fn legacy_error_codes_and_missing_levels() {
        let xmsg = 1e20;
        let (out1, ier1) = dinterp_pressure_1d(&[500.0], &[1.0], &[500.0], 1, xmsg).unwrap();
        assert_eq!(ier1, 1);
        assert_eq!(out1, vec![xmsg]);

        let (out2, ier2) =
            dinterp_pressure_1d(&[1000.0, xmsg, 500.0], &[1.0, 2.0, xmsg], &[700.0], 1, xmsg)
                .unwrap();
        assert_eq!(ier2, 1000);
        assert_eq!(out2, vec![xmsg]);
    }

    #[test]
    fn nd_corder_f32_and_f64_1d_pin_parity() {
        let pin = [1000.0_f64, 850.0, 500.0, 200.0];
        let pout = [925.0_f64, 700.0, 300.0];
        let nouter = 2;
        let nlev = 4;
        let ninner = 3;
        let mut xin = vec![0.0_f64; nouter * nlev * ninner];
        for o in 0..nouter {
            for k in 0..nlev {
                for i in 0..ninner {
                    xin[o * nlev * ninner + k * ninner + i] =
                        250.0 + (o as f64) * 5.0 + (nlev - k) as f64 * 12.0 + i as f64;
                }
            }
        }
        xin[nlev * ninner + ninner + 2] = f64::NAN;

        let mut out_1d_pin = vec![0.0_f64; nouter * pout.len() * ninner];
        interp_pressure_corder_1d_pin(
            &pin,
            &xin,
            &pout,
            nouter,
            nlev,
            ninner,
            2,
            MissingSpec { spvl: None },
            &mut out_1d_pin,
        )
        .unwrap();

        let pin_nd: Vec<f64> = (0..nouter)
            .flat_map(|_| (0..nlev).flat_map(|k| std::iter::repeat_n(pin[k], ninner)))
            .collect();
        let mut out_nd_pin = vec![0.0_f64; nouter * pout.len() * ninner];
        interp_pressure_corder(
            &pin_nd,
            &xin,
            &pout,
            nouter,
            nlev,
            ninner,
            2,
            MissingSpec { spvl: None },
            &mut out_nd_pin,
        )
        .unwrap();

        for (&a, &b) in out_1d_pin.iter().zip(out_nd_pin.iter()) {
            assert!((a - b).abs() < 1e-13);
        }

        // Verify exact parity against dinterp_pressure_1d for column (outer=1, inner=2) with NaN
        let col_x: Vec<f64> = (0..nlev)
            .map(|k| {
                let v = xin[nlev * ninner + k * ninner + 2];
                if v.is_nan() {
                    -9999.0
                } else {
                    v
                }
            })
            .collect();
        let (ref_col, ier) = dinterp_pressure_1d(&pin, &col_x, &pout, 2, -9999.0).unwrap();
        assert_eq!(ier, 0);
        for k in 0..pout.len() {
            let got = out_1d_pin[pout.len() * ninner + k * ninner + 2];
            assert!((got - ref_col[k]).abs() < 1e-13);
        }

        // Verify f32 output preserves spvl
        let xin_f32: Vec<f32> = xin
            .iter()
            .map(|&v| if v.is_nan() { -999.5_f32 } else { v as f32 })
            .collect();
        let pin_f32: Vec<f32> = pin.iter().map(|&v| v as f32).collect();
        let pout_f32 = [1100.0, 700.0];
        let mut out_f32 = vec![0.0_f32; nouter * pout_f32.len() * ninner];
        interp_pressure_corder_1d_pin(
            &pin_f32,
            &xin_f32,
            &pout_f32,
            nouter,
            nlev,
            ninner,
            1,
            MissingSpec { spvl: Some(-999.5) },
            &mut out_f32,
        )
        .unwrap();
        assert_eq!(out_f32[0], -999.5_f32);
    }
}
