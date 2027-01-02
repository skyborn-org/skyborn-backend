//! Duchon (1979) Lanczos-windowed sinc filter weights and 1D/2D/3D reflect & periodic convolutions.

use skyborn_core::parallel::{current_num_threads, par_for_each_range, DisjointChunksMut};
use std::cell::RefCell;
use std::f64::consts::PI;
use std::mem::MaybeUninit;

/// Minimum scalar multiply-add work (`elements * weights`) before dispatching `rayon`.
const LANCZOS_PAR_OPS_THRESHOLD: usize = 500_000;

/// Maximum scratch buffer elements retained per thread (16 MiB).
const MAX_THREAD_SCRATCH_ELEMS: usize = 2_097_152;

/// Generous upper bound on the Lanczos filter window length `nwt` (odd, ~128 MiB of `f64` weights).
pub const MAX_LANCZOS_WINDOW: usize = 16_777_215;

/// Minimum absolute valid weight sum required before dividing in NaN-aware convolution.
const SKIPNA_WEIGHT_SUM_EPS: f64 = 1.0e-12;

/// Boundary handling mode for NaN-aware 1D Lanczos convolution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LanczosBoundary {
    /// Mirror values at the array edges (`idx = |k|` at 0, `2n-2-k` at `n-1`).
    Reflect,
    /// Wrap around cyclically at the array edges.
    Periodic,
    /// Pad out-of-bounds positions with a constant `fill_value`.
    Constant,
}

thread_local! {
    static LANCZOS_SCRATCH: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
}

#[inline]
fn with_scratch_f64<R>(len: usize, f: impl FnOnce(&mut [MaybeUninit<f64>]) -> R) -> R {
    if len <= MAX_THREAD_SCRATCH_ELEMS {
        LANCZOS_SCRATCH.with(|cell| {
            if let Ok(mut buf) = cell.try_borrow_mut() {
                buf.clear();
                if buf.capacity() < len {
                    buf.reserve(len);
                }
                let spare = &mut buf.spare_capacity_mut()[..len];
                return f(spare);
            }
            let mut fallback = Vec::<f64>::with_capacity(len);
            let spare = &mut fallback.spare_capacity_mut()[..len];
            f(spare)
        })
    } else {
        let mut fallback = Vec::<f64>::with_capacity(len);
        let spare = &mut fallback.spare_capacity_mut()[..len];
        f(spare)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LanczosError {
    WindowTooSmall = 1,
    WindowEven = 2,
    CutoffOutOfRange = 3,
    WeightNormFailed = 4,
    InvalidPassType = 5,
    WindowTooLarge = 6,
    AllocationFailed = 7,
}

/// Compute normalized Duchon (1979) Lanczos low-pass (`pass_type == 1`) or high-pass (`2`) weights.
pub fn compute_lanczos_weights(
    cutoff_freq: f64,
    nwt: usize,
    pass_type: i32,
) -> Result<Vec<f64>, LanczosError> {
    if nwt < 3 {
        return Err(LanczosError::WindowTooSmall);
    }
    if nwt.is_multiple_of(2) {
        return Err(LanczosError::WindowEven);
    }
    if nwt > MAX_LANCZOS_WINDOW || nwt.checked_mul(std::mem::size_of::<f64>()).is_none() {
        return Err(LanczosError::WindowTooLarge);
    }
    if !(cutoff_freq > 0.0 && cutoff_freq < 0.5) {
        return Err(LanczosError::CutoffOutOfRange);
    }
    if pass_type != 1 && pass_type != 2 {
        return Err(LanczosError::InvalidPassType);
    }

    let mwt = (nwt - 1) / 2;
    let fcon = 2.0 * cutoff_freq;
    let mwt_f = mwt as f64;
    let mut weights = skyborn_core::alloc::try_vec_filled(0.0_f64, nwt)
        .map_err(|_| LanczosError::AllocationFailed)?;

    for (idx, w) in weights.iter_mut().enumerate() {
        let k = (idx as isize) - (mwt as isize);
        if k == 0 {
            *w = fcon;
        } else {
            let x = k as f64;
            let fact = (fcon * PI * x).sin() / (PI * x);
            let pxm = PI * x / mwt_f;
            let sigma = pxm.sin() / pxm;
            *w = fact * sigma;
        }
    }

    let sumw: f64 = weights.iter().sum();
    if sumw.abs() <= 1.0e-10 {
        return Err(LanczosError::WeightNormFailed);
    }
    let inv = 1.0 / sumw;
    for w in &mut weights {
        *w *= inv;
    }

    match pass_type {
        1 => Ok(weights),
        2 => {
            for w in &mut weights {
                *w = -*w;
            }
            weights[mwt] += 1.0;
            Ok(weights)
        }
        _ => Err(LanczosError::InvalidPassType),
    }
}

#[inline(always)]
fn reflect_index(k: isize, n: usize) -> usize {
    if k < 0 {
        ((-k) as usize).min(n - 1)
    } else if (k as usize) >= n {
        let rem = (2 * (n as isize) - 2 - k).max(0) as usize;
        rem.min(n - 1)
    } else {
        k as usize
    }
}

/// Convolve an interior 1D slice `src[start..end]` (where `start >= mwt` and `end + mwt <= src.len()`)
/// into `dst[0..end - start]` using 8-wide unrolling for vectorization.
#[inline]
fn convolve_1d_interior_uninit(
    src: &[f64],
    weights: &[f64],
    mwt: usize,
    start: usize,
    end: usize,
    dst: &mut [MaybeUninit<f64>],
) {
    let len = end - start;
    let nwt = weights.len();
    let mut k = 0usize;
    while k + 8 <= len {
        let base = start - mwt + k;
        let s_win = &src[base..base + nwt + 7];
        let mut a0 = 0.0_f64;
        let mut a1 = 0.0_f64;
        let mut a2 = 0.0_f64;
        let mut a3 = 0.0_f64;
        let mut a4 = 0.0_f64;
        let mut a5 = 0.0_f64;
        let mut a6 = 0.0_f64;
        let mut a7 = 0.0_f64;
        for (wj, &w) in weights.iter().enumerate() {
            let p = &s_win[wj..wj + 8];
            a0 = p[0].mul_add(w, a0);
            a1 = p[1].mul_add(w, a1);
            a2 = p[2].mul_add(w, a2);
            a3 = p[3].mul_add(w, a3);
            a4 = p[4].mul_add(w, a4);
            a5 = p[5].mul_add(w, a5);
            a6 = p[6].mul_add(w, a6);
            a7 = p[7].mul_add(w, a7);
        }
        let d_out = &mut dst[k..k + 8];
        d_out[0].write(a0);
        d_out[1].write(a1);
        d_out[2].write(a2);
        d_out[3].write(a3);
        d_out[4].write(a4);
        d_out[5].write(a5);
        d_out[6].write(a6);
        d_out[7].write(a7);
        k += 8;
    }
    while k < len {
        let base = start - mwt + k;
        let s_win = &src[base..base + nwt];
        let mut a = 0.0_f64;
        for (wj, &w) in weights.iter().enumerate() {
            a += s_win[wj] * w;
        }
        dst[k].write(a);
        k += 1;
    }
}

#[inline]
fn convolve_1d_reflect_range_uninit(
    data: &[f64],
    weights: &[f64],
    start: usize,
    dst: &mut [MaybeUninit<f64>],
) {
    let n = data.len();
    let nwt = weights.len();
    let mwt = (nwt - 1) / 2;
    let mwt_i = mwt as isize;
    let end = start + dst.len();

    if n < nwt {
        for (off, out_slot) in dst.iter_mut().enumerate() {
            let ii = (start + off) as isize;
            let mut acc = 0.0_f64;
            for (wj, &w) in weights.iter().enumerate() {
                acc += data[reflect_index(ii + (wj as isize) - mwt_i, n)] * w;
            }
            out_slot.write(acc);
        }
        return;
    }

    let int_lo = mwt;
    let int_hi = n - (nwt - 1 - mwt);

    // Left boundary portion within [start, end)
    let left_end = end.min(int_lo);
    for i in start..left_end {
        let ii = i as isize;
        let mut acc = 0.0_f64;
        for (wj, &w) in weights.iter().enumerate() {
            acc += data[reflect_index(ii + (wj as isize) - mwt_i, n)] * w;
        }
        dst[i - start].write(acc);
    }

    // Interior portion within [start, end)
    let mid_start = start.max(int_lo);
    let mid_end = end.min(int_hi);
    if mid_start < mid_end {
        convolve_1d_interior_uninit(
            data,
            weights,
            mwt,
            mid_start,
            mid_end,
            &mut dst[mid_start - start..mid_end - start],
        );
    }

    // Right boundary portion within [start, end)
    let right_start = start.max(int_hi);
    for i in right_start..end {
        let ii = i as isize;
        let mut acc = 0.0_f64;
        for (wj, &w) in weights.iter().enumerate() {
            acc += data[reflect_index(ii + (wj as isize) - mwt_i, n)] * w;
        }
        dst[i - start].write(acc);
    }
}

#[inline]
fn convolve_1d_periodic_range_uninit(
    data: &[f64],
    weights: &[f64],
    start: usize,
    dst: &mut [MaybeUninit<f64>],
) {
    let n = data.len();
    let nwt = weights.len();
    let mwt = (nwt - 1) / 2;
    let mwt_i = mwt as isize;
    let end = start + dst.len();

    if n < nwt {
        for (off, out_slot) in dst.iter_mut().enumerate() {
            let ii = (start + off) as isize;
            let mut acc = 0.0_f64;
            for (wj, &w) in weights.iter().enumerate() {
                let idx = (ii + (wj as isize) - mwt_i).rem_euclid(n as isize) as usize;
                acc += data[idx] * w;
            }
            out_slot.write(acc);
        }
        return;
    }

    let int_lo = mwt;
    let int_hi = n - (nwt - 1 - mwt);

    let left_end = end.min(int_lo);
    for i in start..left_end {
        let ii = i as isize;
        let mut acc = 0.0_f64;
        for (wj, &w) in weights.iter().enumerate() {
            let idx = (ii + (wj as isize) - mwt_i).rem_euclid(n as isize) as usize;
            acc += data[idx] * w;
        }
        dst[i - start].write(acc);
    }

    let mid_start = start.max(int_lo);
    let mid_end = end.min(int_hi);
    if mid_start < mid_end {
        convolve_1d_interior_uninit(
            data,
            weights,
            mwt,
            mid_start,
            mid_end,
            &mut dst[mid_start - start..mid_end - start],
        );
    }

    let right_start = start.max(int_hi);
    for i in right_start..end {
        let ii = i as isize;
        let mut acc = 0.0_f64;
        for (wj, &w) in weights.iter().enumerate() {
            let idx = (ii + (wj as isize) - mwt_i).rem_euclid(n as isize) as usize;
            acc += data[idx] * w;
        }
        dst[i - start].write(acc);
    }
}

#[inline]
fn zero_init_uninit(dst: &mut [MaybeUninit<f64>]) {
    for slot in dst.iter_mut() {
        slot.write(0.0);
    }
}

/// Apply 1D Lanczos filter with mirror/reflect boundaries into an uninitialized slice.
pub fn apply_filter_1d_uninit(data: &[f64], weights: &[f64], out: &mut [MaybeUninit<f64>]) {
    let n = data.len();
    let nwt = weights.len();
    if n == 0 {
        return;
    }
    let dst = &mut out[..n];
    if nwt == 0 {
        zero_init_uninit(dst);
        return;
    }
    if n * nwt >= LANCZOS_PAR_OPS_THRESHOLD {
        let chunk = (n / current_num_threads()).max(1024);
        let chunks = DisjointChunksMut::new(dst, chunk);
        par_for_each_range(n, chunk, &|ci, start, _| {
            convolve_1d_reflect_range_uninit(data, weights, start, chunks.take(ci));
        });
    } else {
        convolve_1d_reflect_range_uninit(data, weights, 0, dst);
    }
}

/// Apply 1D Lanczos filter with mirror/reflect boundaries (`idx = |k|` at 0, `2n-2-k` at `n-1`).
pub fn apply_filter_1d(data: &[f64], weights: &[f64], out: &mut [f64]) {
    let n = data.len().min(out.len());
    // SAFETY: `out` is initialized `f64` and `MaybeUninit<f64>` has identical layout; we only write `..n`.
    let uninit_out =
        unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut MaybeUninit<f64>, n) };
    apply_filter_1d_uninit(&data[..n], weights, uninit_out);
}

/// Apply 1D Lanczos filter with periodic boundaries into an uninitialized slice.
pub fn apply_filter_1d_periodic_uninit(
    data: &[f64],
    weights: &[f64],
    out: &mut [MaybeUninit<f64>],
) {
    let n = data.len();
    let nwt = weights.len();
    if n == 0 {
        return;
    }
    let dst = &mut out[..n];
    if nwt == 0 {
        zero_init_uninit(dst);
        return;
    }
    if n * nwt >= LANCZOS_PAR_OPS_THRESHOLD {
        let chunk = (n / current_num_threads()).max(1024);
        let chunks = DisjointChunksMut::new(dst, chunk);
        par_for_each_range(n, chunk, &|ci, start, _| {
            convolve_1d_periodic_range_uninit(data, weights, start, chunks.take(ci));
        });
    } else {
        convolve_1d_periodic_range_uninit(data, weights, 0, dst);
    }
}

/// Apply 1D Lanczos filter with periodic boundaries.
pub fn apply_filter_1d_periodic(data: &[f64], weights: &[f64], out: &mut [f64]) {
    let n = data.len().min(out.len());
    // SAFETY: `out` is initialized `f64` and `MaybeUninit<f64>` has identical layout; we only write `..n`.
    let uninit_out =
        unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut MaybeUninit<f64>, n) };
    apply_filter_1d_periodic_uninit(&data[..n], weights, uninit_out);
}

/// Batched C-order `(nseries, n)` 1D filter into an uninitialized output slice.
pub fn apply_filter_1d_batch_uninit(
    data: &[f64],
    nseries: usize,
    n: usize,
    weights: &[f64],
    periodic: bool,
    out: &mut [MaybeUninit<f64>],
) {
    if nseries == 0 || n == 0 {
        return;
    }
    let total = nseries * n;
    if weights.is_empty() {
        zero_init_uninit(&mut out[..total]);
        return;
    }
    let total_ops = total.saturating_mul(weights.len());
    let run_one = |(src, dst): (&[f64], &mut [MaybeUninit<f64>])| {
        if periodic {
            convolve_1d_periodic_range_uninit(src, weights, 0, dst);
        } else {
            convolve_1d_reflect_range_uninit(src, weights, 0, dst);
        }
    };
    if nseries >= 2 && total_ops >= LANCZOS_PAR_OPS_THRESHOLD {
        let target_tasks = current_num_threads() * 4;
        let rows_per_task = (nseries / target_tasks).max(4);
        let chunk_elems = rows_per_task * n;
        let src = &data[..total];
        let out_chunks = DisjointChunksMut::new(&mut out[..total], chunk_elems);
        par_for_each_range(total, chunk_elems, &|ci, start, end| {
            let s_blk = &src[start..end];
            let d_blk = out_chunks.take(ci);
            for pair in s_blk.chunks(n).zip(d_blk.chunks_mut(n)) {
                run_one(pair);
            }
        });
    } else {
        for pair in data[..total].chunks(n).zip(out[..total].chunks_mut(n)) {
            run_one(pair);
        }
    }
}

/// Batched C-order `(nseries, n)` 1D filter with `rayon` over independent series.
pub fn apply_filter_1d_batch(
    data: &[f64],
    nseries: usize,
    n: usize,
    weights: &[f64],
    periodic: bool,
    out: &mut [f64],
) {
    let total = nseries * n;
    // SAFETY: `out` has `total` initialized `f64` elements and `MaybeUninit<f64>` has identical layout.
    let uninit_out =
        unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut MaybeUninit<f64>, total) };
    apply_filter_1d_batch_uninit(data, nseries, n, weights, periodic, uninit_out);
}

#[inline]
fn nan_init_uninit(dst: &mut [MaybeUninit<f64>]) {
    for slot in dst.iter_mut() {
        slot.write(f64::NAN);
    }
}

#[inline(always)]
fn finalize_skipna_window(acc: f64, wsum: f64, valid_count: usize, min_periods: usize) -> f64 {
    if valid_count >= min_periods && wsum.abs() > SKIPNA_WEIGHT_SUM_EPS {
        acc / wsum
    } else {
        f64::NAN
    }
}

#[inline]
fn convolve_1d_skipna_boundary_point(
    data: &[f64],
    weights: &[f64],
    mwt_i: isize,
    i: usize,
    boundary: LanczosBoundary,
    fill_value: f64,
    fill_is_nan: bool,
    min_periods: usize,
) -> f64 {
    let n = data.len();
    let ii = i as isize;
    let mut acc = 0.0_f64;
    let mut wsum = 0.0_f64;
    let mut valid_count = 0usize;

    match boundary {
        LanczosBoundary::Reflect => {
            for (wj, &w) in weights.iter().enumerate() {
                let x = data[reflect_index(ii + (wj as isize) - mwt_i, n)];
                if !x.is_nan() {
                    acc = x.mul_add(w, acc);
                    wsum += w;
                    valid_count += 1;
                }
            }
        }
        LanczosBoundary::Periodic => {
            let n_i = n as isize;
            for (wj, &w) in weights.iter().enumerate() {
                let idx = (ii + (wj as isize) - mwt_i).rem_euclid(n_i) as usize;
                let x = data[idx];
                if !x.is_nan() {
                    acc = x.mul_add(w, acc);
                    wsum += w;
                    valid_count += 1;
                }
            }
        }
        LanczosBoundary::Constant => {
            for (wj, &w) in weights.iter().enumerate() {
                let k = ii + (wj as isize) - mwt_i;
                if k < 0 || (k as usize) >= n {
                    if !fill_is_nan {
                        acc = fill_value.mul_add(w, acc);
                        wsum += w;
                        valid_count += 1;
                    }
                } else {
                    let x = data[k as usize];
                    if !x.is_nan() {
                        acc = x.mul_add(w, acc);
                        wsum += w;
                        valid_count += 1;
                    }
                }
            }
        }
    }

    finalize_skipna_window(acc, wsum, valid_count, min_periods)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn convolve_1d_skipna_range_uninit(
    data: &[f64],
    weights: &[f64],
    boundary: LanczosBoundary,
    fill_value: f64,
    min_periods: usize,
    start: usize,
    dst: &mut [MaybeUninit<f64>],
) {
    let n = data.len();
    let nwt = weights.len();
    let mwt = (nwt - 1) / 2;
    let mwt_i = mwt as isize;
    let fill_is_nan = fill_value.is_nan();
    let end = start + dst.len();

    if n < nwt {
        for (off, out_slot) in dst.iter_mut().enumerate() {
            out_slot.write(convolve_1d_skipna_boundary_point(
                data,
                weights,
                mwt_i,
                start + off,
                boundary,
                fill_value,
                fill_is_nan,
                min_periods,
            ));
        }
        return;
    }

    let int_lo = mwt;
    let int_hi = n - (nwt - 1 - mwt);

    let left_end = end.min(int_lo);
    for i in start..left_end {
        dst[i - start].write(convolve_1d_skipna_boundary_point(
            data,
            weights,
            mwt_i,
            i,
            boundary,
            fill_value,
            fill_is_nan,
            min_periods,
        ));
    }

    let mid_start = start.max(int_lo);
    let mid_end = end.min(int_hi);
    for i in mid_start..mid_end {
        let base = i - mwt;
        let s_win = &data[base..base + nwt];
        let mut acc = 0.0_f64;
        let mut wsum = 0.0_f64;
        let mut valid_count = 0usize;
        for (&x, &w) in s_win.iter().zip(weights.iter()) {
            if !x.is_nan() {
                acc = x.mul_add(w, acc);
                wsum += w;
                valid_count += 1;
            }
        }
        dst[i - start].write(finalize_skipna_window(acc, wsum, valid_count, min_periods));
    }

    let right_start = start.max(int_hi);
    for i in right_start..end {
        dst[i - start].write(convolve_1d_skipna_boundary_point(
            data,
            weights,
            mwt_i,
            i,
            boundary,
            fill_value,
            fill_is_nan,
            min_periods,
        ));
    }
}

/// Batched C-order `(nseries, n)` NaN-aware 1D filter into an uninitialized output slice.
///
/// Skips `NaN` samples within each window, renormalizing by the sum of valid weights when at
/// least `min_periods` valid samples are present and the valid weight sum exceeds `1e-12` in
/// magnitude; otherwise writes `NaN`.
#[allow(clippy::too_many_arguments)]
pub fn apply_filter_1d_batch_skipna_uninit(
    data: &[f64],
    nseries: usize,
    n: usize,
    weights: &[f64],
    boundary: LanczosBoundary,
    fill_value: f64,
    min_periods: usize,
    out: &mut [MaybeUninit<f64>],
) {
    if nseries == 0 || n == 0 {
        return;
    }
    let total = nseries * n;
    if weights.is_empty() {
        nan_init_uninit(&mut out[..total]);
        return;
    }
    let min_p = min_periods.max(1);
    let total_ops = total.saturating_mul(weights.len());
    if nseries >= 2 && total_ops >= LANCZOS_PAR_OPS_THRESHOLD {
        let target_tasks = current_num_threads() * 4;
        let rows_per_task = (nseries / target_tasks).max(4);
        let chunk_elems = rows_per_task * n;
        let src = &data[..total];
        let out_chunks = DisjointChunksMut::new(&mut out[..total], chunk_elems);
        par_for_each_range(total, chunk_elems, &|ci, start, end| {
            let s_blk = &src[start..end];
            let d_blk = out_chunks.take(ci);
            for (row_src, row_dst) in s_blk.chunks(n).zip(d_blk.chunks_mut(n)) {
                convolve_1d_skipna_range_uninit(
                    row_src, weights, boundary, fill_value, min_p, 0, row_dst,
                );
            }
        });
    } else if nseries == 1 && total_ops >= LANCZOS_PAR_OPS_THRESHOLD {
        let chunk = (n / current_num_threads()).max(1024);
        let chunks = DisjointChunksMut::new(&mut out[..n], chunk);
        let src = &data[..n];
        par_for_each_range(n, chunk, &|ci, start, _| {
            convolve_1d_skipna_range_uninit(
                src,
                weights,
                boundary,
                fill_value,
                min_p,
                start,
                chunks.take(ci),
            );
        });
    } else {
        for (row_src, row_dst) in data[..total].chunks(n).zip(out[..total].chunks_mut(n)) {
            convolve_1d_skipna_range_uninit(
                row_src, weights, boundary, fill_value, min_p, 0, row_dst,
            );
        }
    }
}

/// Batched C-order `(nseries, n)` NaN-aware 1D filter with `rayon` over independent series.
#[allow(clippy::too_many_arguments)]
pub fn apply_filter_1d_batch_skipna(
    data: &[f64],
    nseries: usize,
    n: usize,
    weights: &[f64],
    boundary: LanczosBoundary,
    fill_value: f64,
    min_periods: usize,
    out: &mut [f64],
) {
    let total = nseries * n;
    // SAFETY: `out` has `total` initialized `f64` elements and `MaybeUninit<f64>` has identical layout.
    let uninit_out =
        unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut MaybeUninit<f64>, total) };
    apply_filter_1d_batch_skipna_uninit(
        data,
        nseries,
        n,
        weights,
        boundary,
        fill_value,
        min_periods,
        uninit_out,
    );
}

/// Filter along the outer axis (`outer`, stride `inner`) broadcasting scalar weights across
/// contiguous unit-stride `inner` lanes. Writes every element of `dst[..outer * inner]`.
#[inline]
fn filter_outer_axis_row(
    src: &[f64],
    outer: usize,
    inner: usize,
    weights: &[f64],
    o: usize,
    dst_row: &mut [MaybeUninit<f64>],
) {
    let wlen = weights.len();
    let mw = ((wlen - 1) / 2) as isize;
    let oo = o as isize;

    // Collect row slice offsets once per row (stack-allocated for common window sizes <= 128).
    let mut stack_offs = [0usize; 128];
    let mut heap_offs = Vec::new();
    let offs: &mut [usize] = if wlen <= 128 {
        &mut stack_offs[..wlen]
    } else {
        heap_offs.resize(wlen, 0);
        &mut heap_offs
    };

    if o >= mw as usize && o + (mw as usize) < outer {
        let base_row = o - (mw as usize);
        for (wj, slot) in offs.iter_mut().enumerate() {
            *slot = (base_row + wj) * inner;
        }
    } else {
        for (wj, slot) in offs.iter_mut().enumerate() {
            *slot = reflect_index(oo + (wj as isize) - mw, outer) * inner;
        }
    }

    // Batch 4 weights at a time: first batch writes dst_row without reading it;
    // remaining batches accumulate in-place.
    let first_end = wlen.min(4);
    match first_end {
        1 => {
            let s0 = &src[offs[0]..offs[0] + inner];
            let w0 = weights[0];
            for (d, &x0) in dst_row.iter_mut().zip(s0.iter()) {
                d.write(x0 * w0);
            }
        }
        2 => {
            let s0 = &src[offs[0]..offs[0] + inner];
            let s1 = &src[offs[1]..offs[1] + inner];
            let (w0, w1) = (weights[0], weights[1]);
            for i in 0..inner {
                dst_row[i].write(s0[i] * w0 + s1[i] * w1);
            }
        }
        3 => {
            let s0 = &src[offs[0]..offs[0] + inner];
            let s1 = &src[offs[1]..offs[1] + inner];
            let s2 = &src[offs[2]..offs[2] + inner];
            let (w0, w1, w2) = (weights[0], weights[1], weights[2]);
            for i in 0..inner {
                dst_row[i].write(s0[i] * w0 + s1[i] * w1 + s2[i] * w2);
            }
        }
        _ => {
            let s0 = &src[offs[0]..offs[0] + inner];
            let s1 = &src[offs[1]..offs[1] + inner];
            let s2 = &src[offs[2]..offs[2] + inner];
            let s3 = &src[offs[3]..offs[3] + inner];
            let (w0, w1, w2, w3) = (weights[0], weights[1], weights[2], weights[3]);
            for i in 0..inner {
                dst_row[i].write(s0[i] * w0 + s1[i] * w1 + s2[i] * w2 + s3[i] * w3);
            }
        }
    }

    if wlen <= first_end {
        return;
    }

    // Safety: first_end >= 1 wrote every element of dst_row[..inner].
    let dst_init =
        unsafe { std::slice::from_raw_parts_mut(dst_row.as_mut_ptr() as *mut f64, inner) };

    let mut wj = first_end;
    while wj + 4 <= wlen {
        let s0 = &src[offs[wj]..offs[wj] + inner];
        let s1 = &src[offs[wj + 1]..offs[wj + 1] + inner];
        let s2 = &src[offs[wj + 2]..offs[wj + 2] + inner];
        let s3 = &src[offs[wj + 3]..offs[wj + 3] + inner];
        let (w0, w1, w2, w3) = (
            weights[wj],
            weights[wj + 1],
            weights[wj + 2],
            weights[wj + 3],
        );
        for i in 0..inner {
            dst_init[i] += s0[i] * w0 + s1[i] * w1 + s2[i] * w2 + s3[i] * w3;
        }
        wj += 4;
    }

    match wlen - wj {
        0 => {}
        1 => {
            let s0 = &src[offs[wj]..offs[wj] + inner];
            let w0 = weights[wj];
            for i in 0..inner {
                dst_init[i] += s0[i] * w0;
            }
        }
        2 => {
            let s0 = &src[offs[wj]..offs[wj] + inner];
            let s1 = &src[offs[wj + 1]..offs[wj + 1] + inner];
            let (w0, w1) = (weights[wj], weights[wj + 1]);
            for i in 0..inner {
                dst_init[i] += s0[i] * w0 + s1[i] * w1;
            }
        }
        _ => {
            let s0 = &src[offs[wj]..offs[wj] + inner];
            let s1 = &src[offs[wj + 1]..offs[wj + 1] + inner];
            let s2 = &src[offs[wj + 2]..offs[wj + 2] + inner];
            let (w0, w1, w2) = (weights[wj], weights[wj + 1], weights[wj + 2]);
            for i in 0..inner {
                dst_init[i] += s0[i] * w0 + s1[i] * w1 + s2[i] * w2;
            }
        }
    }
}

fn filter_outer_axis_uninit(
    src: &[f64],
    outer: usize,
    inner: usize,
    weights: &[f64],
    dst: &mut [MaybeUninit<f64>],
) {
    if outer == 0 || inner == 0 {
        return;
    }
    let total = outer * inner;
    if weights.is_empty() {
        zero_init_uninit(&mut dst[..total]);
        return;
    }
    let total_ops = total.saturating_mul(weights.len());
    if outer >= 2 && total_ops >= LANCZOS_PAR_OPS_THRESHOLD {
        let target_tasks = current_num_threads() * 4;
        let rows_per_task = (outer / target_tasks).max(4);
        let chunk_elems = rows_per_task * inner;
        let out_chunks = DisjointChunksMut::new(&mut dst[..total], chunk_elems);
        par_for_each_range(total, chunk_elems, &|ci, _, _| {
            let row0 = ci * rows_per_task;
            let d_blk = out_chunks.take(ci);
            for (off, dst_row) in d_blk.chunks_mut(inner).enumerate() {
                filter_outer_axis_row(src, outer, inner, weights, row0 + off, dst_row);
            }
        });
    } else {
        for (o, dst_row) in dst[..total].chunks_mut(inner).enumerate() {
            filter_outer_axis_row(src, outer, inner, weights, o, dst_row);
        }
    }
}

/// Filter row-major (C-order) `data(ny, nx)` along `y` (axis 0) then `x` (axis 1) into uninitialized `filtered`.
pub fn apply_filter_2d_c_uninit(
    data: &[f64],
    ny: usize,
    nx: usize,
    weights_y: &[f64],
    weights_x: &[f64],
    filtered: &mut [MaybeUninit<f64>],
) {
    let total = ny * nx;
    if total == 0 {
        return;
    }
    if weights_y.is_empty() || weights_x.is_empty() {
        zero_init_uninit(&mut filtered[..total]);
        return;
    }
    with_scratch_f64(total, |temp_uninit| {
        // Pass 1: filter along y (outer axis, stride nx)
        filter_outer_axis_uninit(data, ny, nx, weights_y, temp_uninit);
        // Safety: filter_outer_axis_uninit initialized all `total` elements.
        let temp_init =
            unsafe { std::slice::from_raw_parts(temp_uninit.as_ptr() as *const f64, total) };
        // Pass 2: filter along x (contiguous rows of length nx)
        apply_filter_1d_batch_uninit(temp_init, ny, nx, weights_x, false, filtered);
    });
}

/// Filter column-major (F-order) `data(ny, nx)` along `y` (axis 0) then `x` (axis 1) into uninitialized `filtered`.
pub fn apply_filter_2d_f_uninit(
    data: &[f64],
    ny: usize,
    nx: usize,
    weights_y: &[f64],
    weights_x: &[f64],
    filtered: &mut [MaybeUninit<f64>],
) {
    let total = ny * nx;
    if total == 0 {
        return;
    }
    if weights_y.is_empty() || weights_x.is_empty() {
        zero_init_uninit(&mut filtered[..total]);
        return;
    }
    with_scratch_f64(total, |temp_uninit| {
        // Pass 1: filter along y (contiguous columns of length ny)
        apply_filter_1d_batch_uninit(data, nx, ny, weights_y, false, temp_uninit);
        // Safety: apply_filter_1d_batch_uninit initialized all `total` elements.
        let temp_init =
            unsafe { std::slice::from_raw_parts(temp_uninit.as_ptr() as *const f64, total) };
        // Pass 2: filter along x (outer axis of F-order `(nx, ny)`, broadcasting weights across contiguous y-lanes)
        filter_outer_axis_uninit(temp_init, nx, ny, weights_x, filtered);
    });
}

/// Filter row-major (C-order) `data(nz, ny, nx)` along `z`, `y`, and `x` axes with reflect boundaries.
#[allow(clippy::too_many_arguments)]
pub fn apply_filter_3d_c_uninit(
    data: &[f64],
    nz: usize,
    ny: usize,
    nx: usize,
    weights_z: &[f64],
    weights_y: &[f64],
    weights_x: &[f64],
    filtered: &mut [MaybeUninit<f64>],
) {
    let total = nz * ny * nx;
    if total == 0 {
        return;
    }
    if weights_z.is_empty() || weights_y.is_empty() || weights_x.is_empty() {
        zero_init_uninit(&mut filtered[..total]);
        return;
    }
    let plane_yx = ny * nx;
    let mut temp1 = Vec::<f64>::with_capacity(total);
    let temp1_uninit = &mut temp1.spare_capacity_mut()[..total];
    // Pass 1: z (outer axis, stride ny * nx)
    filter_outer_axis_uninit(data, nz, plane_yx, weights_z, temp1_uninit);
    // SAFETY: `filter_outer_axis_uninit` initialized all `total` elements of `temp1`.
    unsafe { temp1.set_len(total) };

    let mut temp2 = Vec::<f64>::with_capacity(total);
    let temp2_uninit = &mut temp2.spare_capacity_mut()[..total];
    // Pass 2: y (middle axis within each z-plane of shape (ny, nx))
    let total_ops_y = total.saturating_mul(weights_y.len());
    if nz >= 2 && total_ops_y >= LANCZOS_PAR_OPS_THRESHOLD {
        let out_chunks = DisjointChunksMut::new(temp2_uninit, plane_yx);
        par_for_each_range(total, plane_yx, &|ci, start, end| {
            let src_p = &temp1[start..end];
            let dst_p = out_chunks.take(ci);
            for i in 0..ny {
                filter_outer_axis_row(
                    src_p,
                    ny,
                    nx,
                    weights_y,
                    i,
                    &mut dst_p[i * nx..(i + 1) * nx],
                );
            }
        });
    } else {
        for (src_p, dst_p) in temp1
            .chunks(plane_yx)
            .zip(temp2_uninit.chunks_mut(plane_yx))
        {
            for i in 0..ny {
                filter_outer_axis_row(
                    src_p,
                    ny,
                    nx,
                    weights_y,
                    i,
                    &mut dst_p[i * nx..(i + 1) * nx],
                );
            }
        }
    }
    // SAFETY: Pass 2 initialized all `total` elements of `temp2`.
    unsafe { temp2.set_len(total) };

    // Pass 3: x (contiguous rows of length nx)
    apply_filter_1d_batch_uninit(&temp2, nz * ny, nx, weights_x, false, filtered);
}

/// Filter column-major (F-order) `data(nz, ny, nx)` along `z`, `y`, and `x` axes into uninitialized `filtered`.
#[allow(clippy::too_many_arguments)]
pub fn apply_filter_3d_f_uninit(
    data: &[f64],
    nz: usize,
    ny: usize,
    nx: usize,
    weights_z: &[f64],
    weights_y: &[f64],
    weights_x: &[f64],
    filtered: &mut [MaybeUninit<f64>],
) {
    let total = nz * ny * nx;
    if total == 0 {
        return;
    }
    if weights_z.is_empty() || weights_y.is_empty() || weights_x.is_empty() {
        zero_init_uninit(&mut filtered[..total]);
        return;
    }
    let plane_zy = nz * ny;
    let mut temp1 = Vec::<f64>::with_capacity(total);
    let temp1_uninit = &mut temp1.spare_capacity_mut()[..total];
    // Pass 1: z (contiguous length nz)
    apply_filter_1d_batch_uninit(data, ny * nx, nz, weights_z, false, temp1_uninit);
    // SAFETY: `apply_filter_1d_batch_uninit` initialized all `total` elements of `temp1`.
    unsafe { temp1.set_len(total) };

    let mut temp2 = Vec::<f64>::with_capacity(total);
    let temp2_uninit = &mut temp2.spare_capacity_mut()[..total];
    // Pass 2: y (per x-plane of shape (ny, nz) in F-order)
    let total_ops_y = total.saturating_mul(weights_y.len());
    if nx >= 2 && total_ops_y >= LANCZOS_PAR_OPS_THRESHOLD {
        let out_chunks = DisjointChunksMut::new(temp2_uninit, plane_zy);
        par_for_each_range(total, plane_zy, &|ci, start, end| {
            let src_p = &temp1[start..end];
            let dst_p = out_chunks.take(ci);
            for i in 0..ny {
                filter_outer_axis_row(
                    src_p,
                    ny,
                    nz,
                    weights_y,
                    i,
                    &mut dst_p[i * nz..(i + 1) * nz],
                );
            }
        });
    } else {
        for (src_p, dst_p) in temp1
            .chunks(plane_zy)
            .zip(temp2_uninit.chunks_mut(plane_zy))
        {
            for i in 0..ny {
                filter_outer_axis_row(
                    src_p,
                    ny,
                    nz,
                    weights_y,
                    i,
                    &mut dst_p[i * nz..(i + 1) * nz],
                );
            }
        }
    }
    // SAFETY: Pass 2 initialized all `total` elements of `temp2`.
    unsafe { temp2.set_len(total) };

    // Pass 3: x (outer axis of F-order `(nx, nz * ny)`)
    filter_outer_axis_uninit(&temp2, nx, plane_zy, weights_x, filtered);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_apply_1d_reflect(data: &[f64], weights: &[f64]) -> Vec<f64> {
        let n = data.len();
        let mwt = ((weights.len() - 1) / 2) as isize;
        (0..n)
            .map(|i| {
                let mut acc = 0.0;
                for (wj, &w) in weights.iter().enumerate() {
                    acc += data[reflect_index(i as isize + wj as isize - mwt, n)] * w;
                }
                acc
            })
            .collect()
    }

    #[test]
    fn lanczos_weights_and_constant_preservation() {
        let w_lp = compute_lanczos_weights(0.1, 11, 1).unwrap();
        assert!((w_lp.iter().sum::<f64>() - 1.0).abs() < 1e-14);
        let w_hp = compute_lanczos_weights(0.1, 11, 2).unwrap();
        assert!(w_hp.iter().sum::<f64>().abs() < 1e-14);

        let ones = vec![3.25_f64; 40];
        let mut out = vec![0.0_f64; 40];
        apply_filter_1d(&ones, &w_lp, &mut out);
        for &v in &out {
            assert!((v - 3.25).abs() < 1e-14);
        }
        apply_filter_1d_periodic(&ones, &w_lp, &mut out);
        for &v in &out {
            assert!((v - 3.25).abs() < 1e-14);
        }
    }

    #[test]
    fn lanczos_1d_2d_3d_c_f_parity() {
        let wy = compute_lanczos_weights(0.18, 15, 1).unwrap();
        let wx = compute_lanczos_weights(0.12, 21, 2).unwrap();
        let wz = compute_lanczos_weights(0.25, 5, 1).unwrap();

        // 1D exact parity vs naive
        let s: Vec<f64> = (0..137).map(|i| (i as f64 * 0.17).sin() + 0.3).collect();
        let mut out1d = vec![0.0_f64; s.len()];
        apply_filter_1d(&s, &wy, &mut out1d);
        let ref1d = naive_apply_1d_reflect(&s, &wy);
        let max_d1 = out1d
            .iter()
            .zip(ref1d.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_d1 < 1e-14, "1d diff {max_d1}");

        // 2D C-order vs F-order parity
        let (ny, nx) = (41usize, 63usize);
        let mut data_c = vec![0.0_f64; ny * nx];
        let mut data_f = vec![0.0_f64; ny * nx];
        for i in 0..ny {
            for j in 0..nx {
                let v = ((i * 7 + j * 13) as f64 * 0.05).sin() + 0.2 * (j as f64 * 0.1).cos();
                data_c[i * nx + j] = v;
                data_f[j * ny + i] = v;
            }
        }
        let mut out_c_vec = Vec::<f64>::with_capacity(ny * nx);
        apply_filter_2d_c_uninit(
            &data_c,
            ny,
            nx,
            &wy,
            &wx,
            &mut out_c_vec.spare_capacity_mut()[..ny * nx],
        );
        // SAFETY: `apply_filter_2d_c_uninit` initialized all `ny * nx` elements.
        unsafe { out_c_vec.set_len(ny * nx) };

        let mut out_f_vec = Vec::<f64>::with_capacity(ny * nx);
        apply_filter_2d_f_uninit(
            &data_f,
            ny,
            nx,
            &wy,
            &wx,
            &mut out_f_vec.spare_capacity_mut()[..ny * nx],
        );
        // SAFETY: `apply_filter_2d_f_uninit` initialized all `ny * nx` elements.
        unsafe { out_f_vec.set_len(ny * nx) };

        let mut max_d2 = 0.0_f64;
        for i in 0..ny {
            for j in 0..nx {
                max_d2 = max_d2.max((out_c_vec[i * nx + j] - out_f_vec[j * ny + i]).abs());
            }
        }
        assert!(max_d2 < 1e-14, "2d C vs F diff {max_d2}");

        // 3D C-order vs F-order parity
        let (nz, ny3, nx3) = (9usize, 17usize, 23usize);
        let total3 = nz * ny3 * nx3;
        let mut d3_c = vec![0.0_f64; total3];
        let mut d3_f = vec![0.0_f64; total3];
        for k in 0..nz {
            for i in 0..ny3 {
                for j in 0..nx3 {
                    let v = ((k * 11 + i * 5 + j * 3) as f64 * 0.07).cos();
                    d3_c[(k * ny3 + i) * nx3 + j] = v;
                    d3_f[(j * ny3 + i) * nz + k] = v;
                }
            }
        }
        let mut o3_c = Vec::<f64>::with_capacity(total3);
        apply_filter_3d_c_uninit(
            &d3_c,
            nz,
            ny3,
            nx3,
            &wz,
            &wy,
            &wx,
            &mut o3_c.spare_capacity_mut()[..total3],
        );
        // SAFETY: `apply_filter_3d_c_uninit` initialized all `total3` elements.
        unsafe { o3_c.set_len(total3) };

        let mut o3_f = Vec::<f64>::with_capacity(total3);
        apply_filter_3d_f_uninit(
            &d3_f,
            nz,
            ny3,
            nx3,
            &wz,
            &wy,
            &wx,
            &mut o3_f.spare_capacity_mut()[..total3],
        );
        // SAFETY: `apply_filter_3d_f_uninit` initialized all `total3` elements.
        unsafe { o3_f.set_len(total3) };

        let mut max_d3 = 0.0_f64;
        for k in 0..nz {
            for i in 0..ny3 {
                for j in 0..nx3 {
                    max_d3 = max_d3
                        .max((o3_c[(k * ny3 + i) * nx3 + j] - o3_f[(j * ny3 + i) * nz + k]).abs());
                }
            }
        }
        assert!(max_d3 < 1e-14, "3d C vs F diff {max_d3}");
    }

    #[test]
    fn test_compute_lanczos_weights_bounds_and_validation() {
        assert_eq!(
            compute_lanczos_weights(0.25, (1usize << 40) + 1, 1),
            Err(LanczosError::WindowTooLarge)
        );
        assert_eq!(
            compute_lanczos_weights(0.25, MAX_LANCZOS_WINDOW + 2, 1),
            Err(LanczosError::WindowTooLarge)
        );
        assert_eq!(
            compute_lanczos_weights(0.25, usize::MAX, 1),
            Err(LanczosError::WindowTooLarge)
        );
        assert_eq!(
            compute_lanczos_weights(f64::NAN, 11, 1),
            Err(LanczosError::CutoffOutOfRange)
        );
        assert_eq!(
            compute_lanczos_weights(0.25, 11, 3),
            Err(LanczosError::InvalidPassType)
        );
    }

    #[test]
    fn test_apply_filter_uninit_empty_weights_zero_initializes() {
        let sentinel = f64::from_bits(0xDEAD_BEEF_CAFE_BABEu64);
        let valid_w = [1.0_f64];
        let empty_w: [f64; 0] = [];

        let check_all_zero = |buf: &[MaybeUninit<f64>]| {
            for slot in buf {
                // SAFETY: The kernel must initialize every element of `buf` before returning.
                let val = unsafe { slot.assume_init() };
                assert_eq!(val.to_bits(), 0.0_f64.to_bits());
            }
        };

        let data1 = vec![1.5_f64; 16];
        let mut out1 = vec![MaybeUninit::new(sentinel); data1.len()];
        apply_filter_1d_uninit(&data1, &empty_w, &mut out1);
        check_all_zero(&out1);

        let mut out1_per = vec![MaybeUninit::new(sentinel); data1.len()];
        apply_filter_1d_periodic_uninit(&data1, &empty_w, &mut out1_per);
        check_all_zero(&out1_per);

        let data_batch = vec![2.0_f64; 4 * 8];
        for periodic in [false, true] {
            let mut out_batch = vec![MaybeUninit::new(sentinel); data_batch.len()];
            apply_filter_1d_batch_uninit(&data_batch, 4, 8, &empty_w, periodic, &mut out_batch);
            check_all_zero(&out_batch);
        }

        let (ny, nx) = (4usize, 6usize);
        let data2 = vec![3.0_f64; ny * nx];
        for (wy, wx) in [(&empty_w[..], &valid_w[..]), (&valid_w[..], &empty_w[..])] {
            let mut out2_c = vec![MaybeUninit::new(sentinel); ny * nx];
            apply_filter_2d_c_uninit(&data2, ny, nx, wy, wx, &mut out2_c);
            check_all_zero(&out2_c);

            let mut out2_f = vec![MaybeUninit::new(sentinel); ny * nx];
            apply_filter_2d_f_uninit(&data2, ny, nx, wy, wx, &mut out2_f);
            check_all_zero(&out2_f);
        }

        let (nz, ny3, nx3) = (2usize, 3usize, 4usize);
        let total3 = nz * ny3 * nx3;
        let data3 = vec![4.0_f64; total3];
        for (wz, wy, wx) in [
            (&empty_w[..], &valid_w[..], &valid_w[..]),
            (&valid_w[..], &empty_w[..], &valid_w[..]),
            (&valid_w[..], &valid_w[..], &empty_w[..]),
        ] {
            let mut out3_c = vec![MaybeUninit::new(sentinel); total3];
            apply_filter_3d_c_uninit(&data3, nz, ny3, nx3, wz, wy, wx, &mut out3_c);
            check_all_zero(&out3_c);

            let mut out3_f = vec![MaybeUninit::new(sentinel); total3];
            apply_filter_3d_f_uninit(&data3, nz, ny3, nx3, wz, wy, wx, &mut out3_f);
            check_all_zero(&out3_f);
        }

        // Empty weights in skipna kernel must also initialize every slot (to NaN).
        for boundary in [
            LanczosBoundary::Reflect,
            LanczosBoundary::Periodic,
            LanczosBoundary::Constant,
        ] {
            let mut out_skipna = vec![MaybeUninit::new(sentinel); data_batch.len()];
            apply_filter_1d_batch_skipna_uninit(
                &data_batch,
                4,
                8,
                &empty_w,
                boundary,
                f64::NAN,
                1,
                &mut out_skipna,
            );
            for slot in &out_skipna {
                // SAFETY: The kernel must initialize every element of `out_skipna` before returning.
                let val = unsafe { slot.assume_init() };
                assert!(val.is_nan());
            }
        }
    }

    #[test]
    fn test_skipna_parity_with_finite_data() {
        let w = compute_lanczos_weights(0.15, 11, 1).unwrap();
        let nseries = 4;
        let n = 48;
        let data: Vec<f64> = (0..nseries * n)
            .map(|i| (i as f64 * 0.13).sin() + 0.4 * (i as f64 * 0.05).cos())
            .collect();

        let mut ref_reflect = vec![0.0_f64; nseries * n];
        apply_filter_1d_batch(&data, nseries, n, &w, false, &mut ref_reflect);
        let mut skip_reflect = vec![0.0_f64; nseries * n];
        apply_filter_1d_batch_skipna(
            &data,
            nseries,
            n,
            &w,
            LanczosBoundary::Reflect,
            f64::NAN,
            1,
            &mut skip_reflect,
        );
        for (a, b) in ref_reflect.iter().zip(skip_reflect.iter()) {
            assert!((a - b).abs() < 1e-14);
        }

        let mut ref_periodic = vec![0.0_f64; nseries * n];
        apply_filter_1d_batch(&data, nseries, n, &w, true, &mut ref_periodic);
        let mut skip_periodic = vec![0.0_f64; nseries * n];
        apply_filter_1d_batch_skipna(
            &data,
            nseries,
            n,
            &w,
            LanczosBoundary::Periodic,
            f64::NAN,
            1,
            &mut skip_periodic,
        );
        for (a, b) in ref_periodic.iter().zip(skip_periodic.iter()) {
            assert!((a - b).abs() < 1e-14);
        }
    }

    #[test]
    fn test_skipna_interior_nan_renormalization_and_min_periods() {
        let weights = [0.25_f64, 0.5, 0.25];
        let data = [10.0, f64::NAN, 30.0, 40.0, f64::NAN, f64::NAN];
        let mut out_mp1 = vec![0.0_f64; data.len()];
        apply_filter_1d_batch_skipna(
            &data,
            1,
            data.len(),
            &weights,
            LanczosBoundary::Constant,
            f64::NAN,
            1,
            &mut out_mp1,
        );
        // i=0: window [NaN, 10, NaN] -> 10.0
        assert!((out_mp1[0] - 10.0).abs() < 1e-14);
        // i=1: window [10, NaN, 30] -> (0.25*10 + 0.25*30) / (0.25 + 0.25) = 20.0
        assert!((out_mp1[1] - 20.0).abs() < 1e-14);
        // i=2: window [NaN, 30, 40] -> (0.5*30 + 0.25*40) / (0.5 + 0.25) = 25 / 0.75
        assert!((out_mp1[2] - (25.0 / 0.75)).abs() < 1e-14);
        // i=3: window [30, 40, NaN] -> (0.25*30 + 0.5*40) / 0.75 = 27.5 / 0.75
        assert!((out_mp1[3] - (27.5 / 0.75)).abs() < 1e-14);
        // i=4: window [40, NaN, NaN] -> 40.0
        assert!((out_mp1[4] - 40.0).abs() < 1e-14);
        // i=5: window [NaN, NaN, NaN] -> NaN
        assert!(out_mp1[5].is_nan());

        // With min_periods = 2, i=0 (1 valid), i=4 (1 valid), i=5 (0 valid) become NaN
        let mut out_mp2 = vec![0.0_f64; data.len()];
        apply_filter_1d_batch_skipna(
            &data,
            1,
            data.len(),
            &weights,
            LanczosBoundary::Constant,
            f64::NAN,
            2,
            &mut out_mp2,
        );
        assert!(out_mp2[0].is_nan());
        assert!((out_mp2[1] - 20.0).abs() < 1e-14);
        assert!((out_mp2[2] - (25.0 / 0.75)).abs() < 1e-14);
        assert!((out_mp2[3] - (27.5 / 0.75)).abs() < 1e-14);
        assert!(out_mp2[4].is_nan());
        assert!(out_mp2[5].is_nan());
    }

    #[test]
    fn test_skipna_constant_finite_fill_and_near_zero_weight_sum() {
        let weights = [0.25_f64, 0.5, 0.25];
        let data = [10.0, 10.0, 10.0, 10.0];
        let mut out = vec![0.0_f64; data.len()];
        apply_filter_1d_batch_skipna(
            &data,
            1,
            data.len(),
            &weights,
            LanczosBoundary::Constant,
            0.0,
            1,
            &mut out,
        );
        // i=0: window [0.0, 10.0, 10.0] -> (0.5*10 + 0.25*10) / 1.0 = 7.5
        assert!((out[0] - 7.5).abs() < 1e-14);
        assert!((out[1] - 10.0).abs() < 1e-14);
        assert!((out[2] - 10.0).abs() < 1e-14);
        assert!((out[3] - 7.5).abs() < 1e-14);

        // Near-zero valid weight sum returns NaN instead of dividing by zero
        let zero_sum_weights = [-0.5_f64, 1.0, 0.5];
        let data_zero = [2.0, f64::NAN, 4.0];
        let mut out_zero = vec![0.0_f64; 3];
        apply_filter_1d_batch_skipna(
            &data_zero,
            1,
            3,
            &zero_sum_weights,
            LanczosBoundary::Constant,
            f64::NAN,
            1,
            &mut out_zero,
        );
        // At i=1, valid samples are 2.0 (w=-0.5) and 4.0 (w=+0.5) -> wsum == 0.0 -> NaN
        assert!(out_zero[1].is_nan());
    }

    #[test]
    fn test_skipna_even_weight_length_is_bounds_safe() {
        let weights = [0.25_f64; 4];
        let data = [1.0, 2.0, 3.0, 4.0, 5.0];
        let mut out = vec![0.0_f64; data.len()];
        for boundary in [
            LanczosBoundary::Reflect,
            LanczosBoundary::Periodic,
            LanczosBoundary::Constant,
        ] {
            apply_filter_1d_batch_skipna(
                &data,
                1,
                data.len(),
                &weights,
                boundary,
                0.0,
                1,
                &mut out,
            );
            assert!(out.iter().all(|v| v.is_finite()));
        }
        // Short input (n < nwt) also stays bounds-safe
        let short = [1.0, 2.0, 3.0];
        let mut out_short = vec![0.0_f64; short.len()];
        apply_filter_1d_batch_skipna(
            &short,
            1,
            short.len(),
            &weights,
            LanczosBoundary::Constant,
            f64::NAN,
            1,
            &mut out_short,
        );
        assert!(out_short.iter().all(|v| v.is_finite()));
    }
}
