//! Exact Sen / Theil-Sen slope selection (branchless direct `O(n^2)` and `O(n log^2 n)`
//! `u32` inversion-bracket selection), OLS linear regression, and residual standard error.

use std::cmp::Ordering;

use super::{
    cmp_no_nan, compute_grouped_slope_count, DIRECT_SLOPE_COUNT_THRESHOLD, FINAL_ENUM_LIMIT,
    SAMPLE_COUNT,
};

#[inline]
pub(super) fn population_std_shifted(vals: &[f64], shift: f64) -> f64 {
    let n = vals.len();
    if n == 0 {
        return f64::NAN;
    }
    let inv_n = 1.0 / (n as f64);
    let mut sum = 0.0_f64;
    for &v in vals {
        sum += v - shift;
    }
    let mean = sum * inv_n;
    let mut ss = 0.0_f64;
    for &v in vals {
        let d = (v - shift) - mean;
        ss += d * d;
    }
    (ss * inv_n).sqrt()
}

#[inline]
pub(super) fn population_std(vals: &[f64]) -> f64 {
    population_std_shifted(vals, 0.0)
}

#[inline]
pub(super) fn linregress_uniform_x(y: &[f64], x_scale: f64, std_x_scale: f64) -> (f64, f64, f64) {
    let n = y.len();
    let nf = n as f64;
    let x_mean = 0.5 * ((n - 1) as f64) * x_scale;
    let mut y_sum = 0.0_f64;
    for &v in y {
        y_sum += v;
    }
    let y_mean = y_sum / nf;

    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for (i, &v) in y.iter().enumerate() {
        let dx = (i as f64) * x_scale - x_mean;
        num += dx * (v - y_mean);
        den += dx * dx;
    }
    let slope = num / den;
    let intercept = y_mean - slope * x_mean;

    // Residual std_error uses `std_x_scale` (normally equal to `x_scale`).
    let mut res_sum = 0.0_f64;
    let inv_n = 1.0 / nf;
    for (i, &v) in y.iter().enumerate() {
        res_sum += v - ((i as f64) * std_x_scale * slope + intercept);
    }
    let res_mean = res_sum * inv_n;
    let mut ss = 0.0_f64;
    for (i, &v) in y.iter().enumerate() {
        let d = (v - ((i as f64) * std_x_scale * slope + intercept)) - res_mean;
        ss += d * d;
    }
    let std_error = (ss * inv_n).sqrt() / nf.sqrt();
    (slope, intercept, std_error)
}

#[inline]
pub(super) fn linregress_xy(x: &[f64], y: &[f64], x_fit_div: f64) -> (f64, f64, f64) {
    let n = y.len();
    let nf = n as f64;
    let inv_n = 1.0 / nf;
    let mut sx = 0.0_f64;
    let mut sy = 0.0_f64;
    for (&xi, &yi) in x.iter().zip(y.iter()) {
        sx += xi;
        sy += yi;
    }
    let xm = sx * inv_n;
    let ym = sy * inv_n;

    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for (&xi, &yi) in x.iter().zip(y.iter()) {
        let dx = xi - xm;
        num += dx * (yi - ym);
        den += dx * dx;
    }
    let slope = num / den;
    let intercept = ym - slope * xm;

    let mut res_sum = 0.0_f64;
    for (&xi, &yi) in x.iter().zip(y.iter()) {
        res_sum += yi - ((xi / x_fit_div) * slope + intercept);
    }
    let res_mean = res_sum * inv_n;
    let mut ss = 0.0_f64;
    for (&xi, &yi) in x.iter().zip(y.iter()) {
        let d = (yi - ((xi / x_fit_div) * slope + intercept)) - res_mean;
        ss += d * d;
    }
    let std_error = (ss * inv_n).sqrt() / nf.sqrt();
    (slope, intercept, std_error)
}

#[inline]
pub(super) fn median_from_slope_buf(slopes: &mut [f64], all_finite: bool) -> f64 {
    let nslopes = slopes.len();
    if nslopes == 0 {
        return f64::NAN;
    }
    let mid = nslopes / 2;
    if all_finite {
        if nslopes.is_multiple_of(2) {
            let (left, upper_ref, _) =
                slopes.select_nth_unstable_by(mid, |&a, &b| cmp_no_nan(a, b));
            let upper = *upper_ref;
            let mut lower = left[0];
            for &v in &left[1..] {
                if v > lower {
                    lower = v;
                }
            }
            0.5 * (lower + upper)
        } else {
            let (_, med_ref, _) = slopes.select_nth_unstable_by(mid, |&a, &b| cmp_no_nan(a, b));
            *med_ref
        }
    } else if nslopes.is_multiple_of(2) {
        let (left, upper_ref, _) = slopes.select_nth_unstable_by(mid, f64::total_cmp);
        let upper = *upper_ref;
        let mut lower = left[0];
        for &v in &left[1..] {
            if v.total_cmp(&lower) == Ordering::Greater {
                lower = v;
            }
        }
        0.5 * (lower + upper)
    } else {
        let (_, med_ref, _) = slopes.select_nth_unstable_by(mid, f64::total_cmp);
        *med_ref
    }
}

/// Pure branchless pairwise slope generation (vectorized FSUB + FMUL in NEON/AVX2).
fn sen_slope_direct(y: &[f64], inv_lag: &[f64], slope_work: &mut [f64], all_finite: bool) -> f64 {
    let n = y.len();
    if n < 2 {
        return f64::NAN;
    }
    let nslopes = n * (n - 1) / 2;
    let mut idx = 0usize;
    for lag in 1..n {
        let factor = inv_lag[lag - 1];
        let len = n - lag;
        let hi = &y[lag..n];
        let lo = &y[..len];
        let dst = &mut slope_work[idx..idx + len];
        for i in 0..len {
            dst[i] = (hi[i] - lo[i]) * factor;
        }
        idx += len;
    }
    median_from_slope_buf(&mut slope_work[..nslopes], all_finite)
}

/// Sen slope with arbitrary increasing time coordinates `x` (used by partial MK with NaNs).
///
/// Uses direct pairwise materialization up to `DIRECT_SLOPE_COUNT_THRESHOLD` slopes and
/// switches to `O(n log^2 n)` / `O(n)`-memory inversion-bracket selection above it.
pub(super) fn sen_slope_with_x(x: &[f64], y: &[f64], scratch: &mut SenScratch) -> f64 {
    debug_assert_eq!(x.len(), y.len());
    let n = x.len().min(y.len());
    if n < 2 {
        return f64::NAN;
    }
    grouped_sen_slope_with_x(&x[..n], &y[..n], &[0, n], scratch)
}

#[inline]
pub(super) fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

#[inline]
fn uniform_u64(state: &mut u64, upper: u64) -> u64 {
    splitmix64(state) % upper
}

fn merge_sort_idx_by_z(z: &[f64], idx: &mut [u32], tmp: &mut [u32]) -> u64 {
    let len = idx.len();
    if len <= 24 {
        let mut inv = 0u64;
        for i in 1..len {
            let key_idx = idx[i];
            let key_z = z[key_idx as usize];
            let mut j = i;
            while j > 0 && z[idx[j - 1] as usize] > key_z {
                idx[j] = idx[j - 1];
                j -= 1;
                inv += 1;
            }
            idx[j] = key_idx;
        }
        return inv;
    }
    let mid = len / 2;
    let mut inv = merge_sort_idx_by_z(z, &mut idx[..mid], &mut tmp[..mid])
        + merge_sort_idx_by_z(z, &mut idx[mid..], &mut tmp[mid..]);
    let (left, right) = idx.split_at(mid);
    let mut i = 0;
    let mut j = 0;
    let mut k = 0;
    while i < left.len() && j < right.len() {
        if z[left[i] as usize] <= z[right[j] as usize] {
            tmp[k] = left[i];
            i += 1;
        } else {
            tmp[k] = right[j];
            j += 1;
            inv += (left.len() - i) as u64;
        }
        k += 1;
    }
    if i < left.len() {
        tmp[k..k + (left.len() - i)].copy_from_slice(&left[i..]);
    } else if j < right.len() {
        tmp[k..k + (right.len() - j)].copy_from_slice(&right[j..]);
    }
    idx.copy_from_slice(&tmp[..len]);
    inv
}

fn merge_sort_pairs_count(seq: &mut [(u32, u32)], tmp: &mut [(u32, u32)]) -> u64 {
    let len = seq.len();
    if len <= 24 {
        let mut inv = 0u64;
        for i in 1..len {
            let key = seq[i];
            let mut j = i;
            while j > 0 && seq[j - 1].0 > key.0 {
                seq[j] = seq[j - 1];
                j -= 1;
                inv += 1;
            }
            seq[j] = key;
        }
        return inv;
    }
    let mid = len / 2;
    let mut inv = merge_sort_pairs_count(&mut seq[..mid], &mut tmp[..mid])
        + merge_sort_pairs_count(&mut seq[mid..], &mut tmp[mid..]);
    let (left, right) = seq.split_at(mid);
    let mut i = 0;
    let mut j = 0;
    let mut k = 0;
    while i < left.len() && j < right.len() {
        if left[i].0 <= right[j].0 {
            tmp[k] = left[i];
            i += 1;
        } else {
            tmp[k] = right[j];
            j += 1;
            inv += (left.len() - i) as u64;
        }
        k += 1;
    }
    if i < left.len() {
        tmp[k..k + (left.len() - i)].copy_from_slice(&left[i..]);
    } else if j < right.len() {
        tmp[k..k + (right.len() - j)].copy_from_slice(&right[j..]);
    }
    seq.copy_from_slice(&tmp[..len]);
    inv
}

pub(super) fn merge_sort_pairs_sample(
    seq: &mut [(u32, u32)],
    tmp: &mut [(u32, u32)],
    targets: &[u64],
    cursor: &mut usize,
    seen: &mut u64,
    out: &mut Vec<(u32, u32)>,
) {
    if *cursor >= targets.len() {
        return;
    }
    let len = seq.len();
    if len <= 24 {
        for i in 1..len {
            let key = seq[i];
            let mut j = i;
            while j > 0 && seq[j - 1].0 > key.0 {
                seq[j] = seq[j - 1];
                j -= 1;
                while *cursor < targets.len() && targets[*cursor] <= *seen {
                    if targets[*cursor] == *seen {
                        out.push((seq[j].1, key.1));
                    }
                    *cursor += 1;
                }
                *seen += 1;
                if *cursor >= targets.len() {
                    seq[j] = key;
                    return;
                }
            }
            seq[j] = key;
        }
        return;
    }
    let mid = len / 2;
    merge_sort_pairs_sample(&mut seq[..mid], &mut tmp[..mid], targets, cursor, seen, out);
    if *cursor >= targets.len() {
        return;
    }
    merge_sort_pairs_sample(&mut seq[mid..], &mut tmp[mid..], targets, cursor, seen, out);
    if *cursor >= targets.len() {
        return;
    }
    let (left, right) = seq.split_at(mid);
    let mut i = 0;
    let mut j = 0;
    let mut k = 0;
    while i < left.len() && j < right.len() {
        if left[i].0 <= right[j].0 {
            tmp[k] = left[i];
            i += 1;
        } else {
            let m_inv = (left.len() - i) as u64;
            let end = *seen + m_inv;
            while *cursor < targets.len() && targets[*cursor] < end {
                if targets[*cursor] >= *seen {
                    let t = i + (targets[*cursor] - *seen) as usize;
                    out.push((left[t].1, right[j].1));
                }
                *cursor += 1;
            }
            *seen = end;
            if *cursor >= targets.len() {
                return;
            }
            tmp[k] = right[j];
            j += 1;
        }
        k += 1;
    }
    if i < left.len() {
        tmp[k..k + (left.len() - i)].copy_from_slice(&left[i..]);
    } else if j < right.len() {
        tmp[k..k + (right.len() - j)].copy_from_slice(&right[j..]);
    }
    seq.copy_from_slice(&tmp[..len]);
}

fn merge_sort_pairs_collect(
    seq: &mut [(u32, u32)],
    tmp: &mut [(u32, u32)],
    out: &mut Vec<(u32, u32)>,
) {
    let len = seq.len();
    if len <= 24 {
        for i in 1..len {
            let key = seq[i];
            let mut j = i;
            while j > 0 && seq[j - 1].0 > key.0 {
                seq[j] = seq[j - 1];
                j -= 1;
                out.push((seq[j].1, key.1));
            }
            seq[j] = key;
        }
        return;
    }
    let mid = len / 2;
    merge_sort_pairs_collect(&mut seq[..mid], &mut tmp[..mid], out);
    merge_sort_pairs_collect(&mut seq[mid..], &mut tmp[mid..], out);
    let (left, right) = seq.split_at(mid);
    let mut i = 0;
    let mut j = 0;
    let mut k = 0;
    while i < left.len() && j < right.len() {
        if left[i].0 <= right[j].0 {
            tmp[k] = left[i];
            i += 1;
        } else {
            for item in &left[i..] {
                out.push((item.1, right[j].1));
            }
            tmp[k] = right[j];
            j += 1;
        }
        k += 1;
    }
    if i < left.len() {
        tmp[k..k + (left.len() - i)].copy_from_slice(&left[i..]);
    } else if j < right.len() {
        tmp[k..k + (right.len() - j)].copy_from_slice(&right[j..]);
    }
    seq.copy_from_slice(&tmp[..len]);
}

#[derive(Default)]
pub(super) struct SenScratch {
    pub(super) slope_work: Vec<f64>,
    y_flat: Vec<f64>,
    ys: Vec<f64>,
    xs: Vec<f64>,
    z: Vec<f64>,
    p_lo: Vec<u32>,
    p_hi: Vec<u32>,
    p_lo_cand: Vec<u32>,
    p_hi_cand: Vec<u32>,
    idx_tmp: Vec<u32>,
    pos_lo: Vec<u32>,
    seq: Vec<(u32, u32)>,
    seq_tmp: Vec<(u32, u32)>,
    offsets: Vec<usize>,
    flips_per_group: Vec<u64>,
    pairs: Vec<(u32, u32)>,
    cand_slopes: Vec<f64>,
}

impl SenScratch {
    fn ensure_direct(&mut self, nslopes: usize) {
        if self.slope_work.len() < nslopes {
            self.slope_work.resize(nslopes, 0.0);
        }
    }

    fn ensure_fast(&mut self, n: usize, ngroups: usize, max_group_len: usize) {
        if self.ys.len() < n {
            self.ys.resize(n, 0.0);
            self.z.resize(n, 0.0);
            self.p_lo.resize(n, 0);
            self.p_hi.resize(n, 0);
            self.p_lo_cand.resize(n, 0);
            self.p_hi_cand.resize(n, 0);
            self.idx_tmp.resize(n, 0);
        }
        if self.pos_lo.len() < max_group_len {
            self.pos_lo.resize(max_group_len, 0);
            self.seq.resize(max_group_len, (0, 0));
            self.seq_tmp.resize(max_group_len, (0, 0));
        }
        if self.offsets.len() < ngroups + 1 {
            self.offsets.resize(ngroups + 1, 0);
        }
        if self.flips_per_group.len() < ngroups {
            self.flips_per_group.resize(ngroups, 0);
        }
    }

    fn ensure_xs(&mut self, n: usize) {
        if self.xs.len() < n {
            self.xs.resize(n, 0.0);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_slope_cut(
    ys: &[f64],
    xs: Option<&[f64]>,
    offsets: &[usize],
    m: f64,
    z: &mut [f64],
    p_hi_cand: &mut [u32],
    p_lo_cand: &mut [u32],
    idx_tmp: &mut [u32],
) -> (u64, u64) {
    let mut count_lt = 0u64;
    let mut count_eq = 0u64;

    for w in offsets.windows(2) {
        let start = w[0];
        let end = w[1];
        let len = end - start;
        if len < 2 {
            if len == 1 {
                p_hi_cand[start] = 0;
                p_lo_cand[start] = 0;
            }
            continue;
        }
        if let Some(xs) = xs {
            for k in 0..len {
                z[start + k] = ys[start + k] - m * xs[start + k];
                p_hi_cand[start + k] = k as u32;
            }
        } else {
            for k in 0..len {
                z[start + k] = ys[start + k] - m * (k as f64);
                p_hi_cand[start + k] = k as u32;
            }
        }
        let inv = merge_sort_idx_by_z(
            &z[start..end],
            &mut p_hi_cand[start..end],
            &mut idx_tmp[..len],
        );
        count_lt += inv;

        p_lo_cand[start..end].copy_from_slice(&p_hi_cand[start..end]);
        let mut run_start = 0usize;
        while run_start < len {
            let zv = z[start + p_hi_cand[start + run_start] as usize];
            let mut run_end = run_start;
            while run_end + 1 < len && z[start + p_hi_cand[start + run_end + 1] as usize] == zv {
                run_end += 1;
            }
            let r = (run_end - run_start + 1) as u64;
            if r > 1 {
                count_eq += r * (r - 1) / 2;
                p_lo_cand[start + run_start..=start + run_end].reverse();
            }
            run_start = run_end + 1;
        }
    }

    (count_lt, count_eq)
}

fn count_flips_between_perms(
    offsets: &[usize],
    p_lo: &[u32],
    p_hi: &[u32],
    pos_lo: &mut [u32],
    seq: &mut [(u32, u32)],
    seq_tmp: &mut [(u32, u32)],
    flips_per_group: &mut [u64],
) -> u64 {
    let mut total_flips = 0u64;
    for (g, w) in offsets.windows(2).enumerate() {
        let start = w[0];
        let end = w[1];
        let len = end - start;
        if len < 2 {
            flips_per_group[g] = 0;
            continue;
        }
        for (pos, &elem) in p_lo[start..end].iter().enumerate() {
            pos_lo[elem as usize] = pos as u32;
        }
        for (pos, &elem) in p_hi[start..end].iter().enumerate() {
            seq[pos] = (pos_lo[elem as usize], elem);
        }
        let f = merge_sort_pairs_count(&mut seq[..len], &mut seq_tmp[..len]);
        flips_per_group[g] = f;
        total_flips += f;
    }
    total_flips
}

fn finish_with_pending(val: f64, pending: Option<f64>) -> f64 {
    match pending {
        Some(other) => 0.5 * (other + val),
        None => val,
    }
}

fn solve_single_rank_fresh(
    x_flat: Option<&[f64]>,
    y_flat: &[f64],
    ngroups: usize,
    total_pairs: u64,
    target_rank: u64,
    parent: &SenScratch,
) -> f64 {
    let n = y_flat.len();
    let max_len = parent.offsets[..ngroups + 1]
        .windows(2)
        .map(|w| w[1] - w[0])
        .max()
        .unwrap_or(0);
    let mut sub = SenScratch::default();
    sub.ensure_fast(n, ngroups, max_len);
    sub.ys[..n].copy_from_slice(&parent.ys[..n]);
    if x_flat.is_some() {
        sub.ensure_xs(n);
        sub.xs[..n].copy_from_slice(&parent.xs[..n]);
    }
    sub.offsets[..ngroups + 1].copy_from_slice(&parent.offsets[..ngroups + 1]);
    select_rank_range_fast(
        x_flat,
        y_flat,
        ngroups,
        total_pairs,
        target_rank,
        target_rank,
        &mut sub,
    )
}

fn select_rank_range_fast(
    x_flat: Option<&[f64]>,
    y_flat: &[f64],
    ngroups: usize,
    total_pairs: u64,
    mut rank_lo: u64,
    mut rank_hi: u64,
    scratch: &mut SenScratch,
) -> f64 {
    // Initialize p_lo = 0..len and p_hi = len-1..0 for m_lo = -inf, m_hi = +inf.
    for (g, w) in scratch.offsets[..ngroups + 1].windows(2).enumerate() {
        let start = w[0];
        let end = w[1];
        let len = end - start;
        let len_u64 = len as u64;
        scratch.flips_per_group[g] = len_u64 * len_u64.saturating_sub(1) / 2;
        for k in 0..len {
            scratch.p_lo[start + k] = k as u32;
            scratch.p_hi[start + k] = (len - 1 - k) as u32;
        }
    }

    let mut m_lo = f64::NEG_INFINITY;
    let mut m_hi = f64::INFINITY;
    let mut count_lo = 0u64;
    let mut count_hi = total_pairs;
    let mut rng_state = 0x517cc1b727220a95_u64 ^ (total_pairs.wrapping_mul(0x9e3779b97f4a7c15));
    let mut prev_flips = u64::MAX;
    let mut pending_other: Option<f64> = None;

    for iter in 0..96 {
        // On iter 0, p_lo and p_hi are exact reverses: flips = total_pairs analytically.
        let flips = if iter == 0 {
            total_pairs
        } else {
            count_flips_between_perms(
                &scratch.offsets[..ngroups + 1],
                &scratch.p_lo,
                &scratch.p_hi,
                &mut scratch.pos_lo,
                &mut scratch.seq,
                &mut scratch.seq_tmp,
                &mut scratch.flips_per_group,
            )
        };

        if flips == 0 {
            let ans = if m_lo.is_finite() && m_hi.is_finite() {
                0.5 * (m_lo + m_hi)
            } else if m_lo.is_finite() {
                m_lo
            } else {
                m_hi
            };
            return finish_with_pending(ans, pending_other);
        }

        if flips <= FINAL_ENUM_LIMIT && flips == (count_hi - count_lo) {
            scratch.cand_slopes.clear();
            for g in 0..ngroups {
                if scratch.flips_per_group[g] == 0 {
                    continue;
                }
                let start = scratch.offsets[g];
                let end = scratch.offsets[g + 1];
                let len = end - start;
                for (pos, &elem) in scratch.p_lo[start..end].iter().enumerate() {
                    scratch.pos_lo[elem as usize] = pos as u32;
                }
                for (pos, &elem) in scratch.p_hi[start..end].iter().enumerate() {
                    scratch.seq[pos] = (scratch.pos_lo[elem as usize], elem);
                }
                scratch.pairs.clear();
                merge_sort_pairs_collect(
                    &mut scratch.seq[..len],
                    &mut scratch.seq_tmp[..len],
                    &mut scratch.pairs,
                );
                let yg = &y_flat[start..end];
                if let Some(xf) = x_flat {
                    let xg = &xf[start..end];
                    for &(u, v) in &scratch.pairs {
                        let a = u.min(v) as usize;
                        let b = u.max(v) as usize;
                        scratch.cand_slopes.push((yg[b] - yg[a]) / (xg[b] - xg[a]));
                    }
                } else {
                    for &(u, v) in &scratch.pairs {
                        let a = u.min(v) as usize;
                        let b = u.max(v) as usize;
                        scratch
                            .cand_slopes
                            .push((yg[b] - yg[a]) * (1.0 / ((b - a) as f64)));
                    }
                }
            }
            let k1 = (rank_lo - count_lo) as usize;
            let k2 = (rank_hi - count_lo) as usize;
            if k1 == k2 {
                let (_, &mut val, _) = scratch
                    .cand_slopes
                    .select_nth_unstable_by(k1, |&a, &b| cmp_no_nan(a, b));
                return finish_with_pending(val, pending_other);
            }
            let (_, &mut v1, right) = scratch
                .cand_slopes
                .select_nth_unstable_by(k1, |&a, &b| cmp_no_nan(a, b));
            let mut v2 = right[0];
            for &v in &right[1..] {
                if v < v2 {
                    v2 = v;
                }
            }
            return 0.5 * (v1 + v2);
        }

        if m_lo.is_finite()
            && m_hi.is_finite()
            && (m_hi - m_lo) <= 1.0e-14 * (1.0 + m_lo.abs() + m_hi.abs())
        {
            return finish_with_pending(0.5 * (m_lo + m_hi), pending_other);
        }

        let n_samples = SAMPLE_COUNT.min(flips as usize);
        scratch.cand_slopes.clear();

        if iter == 0 {
            // Direct O(1)-per-sample uniform pair sampling without inversion sorting.
            if ngroups == 1 {
                let start = scratch.offsets[0];
                let end = scratch.offsets[1];
                let len = end - start;
                let yg = &y_flat[start..end];
                if let Some(xf) = x_flat {
                    let xg = &xf[start..end];
                    for _ in 0..n_samples {
                        let u = uniform_u64(&mut rng_state, len as u64) as usize;
                        let v0 = uniform_u64(&mut rng_state, (len - 1) as u64) as usize;
                        let v = if v0 >= u { v0 + 1 } else { v0 };
                        let (a, b) = if u < v { (u, v) } else { (v, u) };
                        scratch.cand_slopes.push((yg[b] - yg[a]) / (xg[b] - xg[a]));
                    }
                } else {
                    for _ in 0..n_samples {
                        let u = uniform_u64(&mut rng_state, len as u64) as usize;
                        let v0 = uniform_u64(&mut rng_state, (len - 1) as u64) as usize;
                        let v = if v0 >= u { v0 + 1 } else { v0 };
                        let (a, b) = if u < v { (u, v) } else { (v, u) };
                        scratch
                            .cand_slopes
                            .push((yg[b] - yg[a]) * (1.0 / ((b - a) as f64)));
                    }
                }
            } else {
                let mut targets = [0u64; SAMPLE_COUNT];
                for t in &mut targets[..n_samples] {
                    *t = uniform_u64(&mut rng_state, flips);
                }
                targets[..n_samples].sort_unstable();
                let mut group_base = 0u64;
                let mut t_idx = 0usize;
                for g in 0..ngroups {
                    let gf = scratch.flips_per_group[g];
                    let group_end = group_base + gf;
                    let t_start = t_idx;
                    while t_idx < n_samples && targets[t_idx] < group_end {
                        t_idx += 1;
                    }
                    if t_idx > t_start {
                        let start = scratch.offsets[g];
                        let end = scratch.offsets[g + 1];
                        let len = end - start;
                        let yg = &y_flat[start..end];
                        if let Some(xf) = x_flat {
                            let xg = &xf[start..end];
                            for _ in t_start..t_idx {
                                let u = uniform_u64(&mut rng_state, len as u64) as usize;
                                let v0 = uniform_u64(&mut rng_state, (len - 1) as u64) as usize;
                                let v = if v0 >= u { v0 + 1 } else { v0 };
                                let (a, b) = if u < v { (u, v) } else { (v, u) };
                                scratch.cand_slopes.push((yg[b] - yg[a]) / (xg[b] - xg[a]));
                            }
                        } else {
                            for _ in t_start..t_idx {
                                let u = uniform_u64(&mut rng_state, len as u64) as usize;
                                let v0 = uniform_u64(&mut rng_state, (len - 1) as u64) as usize;
                                let v = if v0 >= u { v0 + 1 } else { v0 };
                                let (a, b) = if u < v { (u, v) } else { (v, u) };
                                scratch
                                    .cand_slopes
                                    .push((yg[b] - yg[a]) * (1.0 / ((b - a) as f64)));
                            }
                        }
                    }
                    group_base = group_end;
                }
            }
        } else {
            let mut targets = [0u64; SAMPLE_COUNT];
            for t in &mut targets[..n_samples] {
                *t = uniform_u64(&mut rng_state, flips);
            }
            targets[..n_samples].sort_unstable();
            let mut n_unique = 0usize;
            for idx in 0..n_samples {
                if n_unique == 0 || targets[idx] != targets[n_unique - 1] {
                    targets[n_unique] = targets[idx];
                    n_unique += 1;
                }
            }

            let mut group_base = 0u64;
            let mut t_idx = 0usize;
            for g in 0..ngroups {
                let gf = scratch.flips_per_group[g];
                let group_end = group_base + gf;
                let t_start = t_idx;
                while t_idx < n_unique && targets[t_idx] < group_end {
                    t_idx += 1;
                }
                if t_idx > t_start {
                    let mut local_targets = [0u64; SAMPLE_COUNT];
                    let local_len = t_idx - t_start;
                    for (dst, &src) in local_targets[..local_len]
                        .iter_mut()
                        .zip(&targets[t_start..t_idx])
                    {
                        *dst = src - group_base;
                    }
                    let start = scratch.offsets[g];
                    let end = scratch.offsets[g + 1];
                    let len = end - start;
                    for (pos, &elem) in scratch.p_lo[start..end].iter().enumerate() {
                        scratch.pos_lo[elem as usize] = pos as u32;
                    }
                    for (pos, &elem) in scratch.p_hi[start..end].iter().enumerate() {
                        scratch.seq[pos] = (scratch.pos_lo[elem as usize], elem);
                    }
                    scratch.pairs.clear();
                    let mut cursor = 0usize;
                    let mut seen = 0u64;
                    merge_sort_pairs_sample(
                        &mut scratch.seq[..len],
                        &mut scratch.seq_tmp[..len],
                        &local_targets[..local_len],
                        &mut cursor,
                        &mut seen,
                        &mut scratch.pairs,
                    );
                    let yg = &y_flat[start..end];
                    if let Some(xf) = x_flat {
                        let xg = &xf[start..end];
                        for &(u, v) in &scratch.pairs {
                            let a = u.min(v) as usize;
                            let b = u.max(v) as usize;
                            let s = (yg[b] - yg[a]) / (xg[b] - xg[a]);
                            if s > m_lo && s < m_hi {
                                scratch.cand_slopes.push(s);
                            }
                        }
                    } else {
                        for &(u, v) in &scratch.pairs {
                            let a = u.min(v) as usize;
                            let b = u.max(v) as usize;
                            let s = (yg[b] - yg[a]) * (1.0 / ((b - a) as f64));
                            if s > m_lo && s < m_hi {
                                scratch.cand_slopes.push(s);
                            }
                        }
                    }
                }
                group_base = group_end;
            }
        }

        let m = if scratch.cand_slopes.is_empty() {
            if m_lo.is_finite() && m_hi.is_finite() {
                return finish_with_pending(0.5 * (m_lo + m_hi), pending_other);
            }
            0.0
        } else {
            scratch
                .cand_slopes
                .sort_unstable_by(|&a, &b| cmp_no_nan(a, b));
            let slow_shrink = flips.saturating_mul(5) >= prev_flips.saturating_mul(4);
            let pick = if slow_shrink {
                scratch.cand_slopes.len() / 2
            } else {
                let mid_rank = 0.5 * ((rank_lo + rank_hi) as f64);
                let span = (count_hi.saturating_sub(count_lo)).max(1) as f64;
                let frac = ((mid_rank - count_lo as f64) / span).clamp(0.0, 1.0);
                ((frac * ((scratch.cand_slopes.len() - 1) as f64)).round() as usize)
                    .min(scratch.cand_slopes.len() - 1)
            };
            scratch.cand_slopes[pick]
        };
        prev_flips = flips;

        let (c_lt, c_eq) = eval_slope_cut(
            &scratch.ys,
            x_flat.map(|_| scratch.xs.as_slice()),
            &scratch.offsets[..ngroups + 1],
            m,
            &mut scratch.z,
            &mut scratch.p_hi_cand,
            &mut scratch.p_lo_cand,
            &mut scratch.idx_tmp,
        );
        let c_le = c_lt + c_eq;

        if c_lt <= rank_lo && rank_hi < c_le {
            return finish_with_pending(m, pending_other);
        } else if rank_hi < c_lt {
            if c_lt < count_hi {
                m_hi = m;
                count_hi = c_lt;
                std::mem::swap(&mut scratch.p_hi, &mut scratch.p_hi_cand);
            } else if m_lo.is_finite() && m_hi.is_finite() {
                m_hi = m;
            } else {
                return finish_with_pending(m, pending_other);
            }
        } else if rank_lo >= c_le {
            if c_le > count_lo {
                m_lo = m;
                count_lo = c_le;
                std::mem::swap(&mut scratch.p_lo, &mut scratch.p_lo_cand);
            } else if m_lo.is_finite() && m_hi.is_finite() {
                m_lo = m;
            } else {
                return finish_with_pending(m, pending_other);
            }
        } else if c_lt <= rank_lo && rank_lo < c_le {
            pending_other = Some(m);
            rank_lo = rank_hi;
            m_lo = m;
            count_lo = c_le;
            std::mem::swap(&mut scratch.p_lo, &mut scratch.p_lo_cand);
        } else if c_lt <= rank_hi && rank_hi < c_le {
            pending_other = Some(m);
            rank_hi = rank_lo;
            m_hi = m;
            count_hi = c_lt;
            std::mem::swap(&mut scratch.p_hi, &mut scratch.p_hi_cand);
        } else {
            pending_other = Some(solve_single_rank_fresh(
                x_flat,
                y_flat,
                ngroups,
                total_pairs,
                rank_hi,
                scratch,
            ));
            rank_hi = rank_lo;
            m_hi = m;
            count_hi = c_lt;
            std::mem::swap(&mut scratch.p_hi, &mut scratch.p_hi_cand);
        }
    }

    let fallback = if m_lo.is_finite() && m_hi.is_finite() {
        0.5 * (m_lo + m_hi)
    } else {
        0.0
    };
    finish_with_pending(fallback, pending_other)
}

pub(super) fn sen_slope_fast(y: &[f64], inv_lag: &[f64], scratch: &mut SenScratch) -> f64 {
    let n = y.len();
    if n < 2 {
        return f64::NAN;
    }
    let nslopes = n * (n - 1) / 2;
    let all_finite = y.iter().all(|v| v.is_finite());
    if nslopes <= DIRECT_SLOPE_COUNT_THRESHOLD || !all_finite || n > u32::MAX as usize {
        scratch.ensure_direct(nslopes);
        return sen_slope_direct(y, inv_lag, &mut scratch.slope_work, all_finite);
    }

    scratch.ensure_fast(n, 1, n);
    scratch.offsets[0] = 0;
    scratch.offsets[1] = n;

    let mut y_min = y[0];
    let mut y_max = y[0];
    for &v in &y[1..] {
        if v < y_min {
            y_min = v;
        }
        if v > y_max {
            y_max = v;
        }
    }
    let y_ref = 0.5 * y_min + 0.5 * y_max;
    for (dst, &src) in scratch.ys[..n].iter_mut().zip(y.iter()) {
        *dst = src - y_ref;
    }

    let total = nslopes as u64;
    let rank_lo = (total - 1) / 2;
    let rank_hi = total / 2;
    select_rank_range_fast(None, y, 1, total, rank_lo, rank_hi, scratch)
}

pub(super) fn grouped_sen_slope_series(
    y: &[f64],
    period: i32,
    inv_lag: &[f64],
    scratch: &mut SenScratch,
) -> f64 {
    let n = y.len();
    if n < 2 || period <= 0 {
        return f64::NAN;
    }
    let nslopes = compute_grouped_slope_count(n, period);
    if nslopes == 0 {
        return f64::NAN;
    }
    let p = period as usize;
    let ngroups = p.min(n);
    let all_finite = y.iter().all(|v| v.is_finite());

    if nslopes <= DIRECT_SLOPE_COUNT_THRESHOLD || !all_finite || n > u32::MAX as usize {
        scratch.ensure_direct(nslopes);
        let mut idx = 0usize;
        for g in 0..ngroups {
            let group_count = 1 + (n - 1 - g) / p;
            for lag in 1..group_count {
                let factor = inv_lag[lag - 1];
                for i in 0..(group_count - lag) {
                    scratch.slope_work[idx] = (y[g + (i + lag) * p] - y[g + i * p]) * factor;
                    idx += 1;
                }
            }
        }
        return median_from_slope_buf(&mut scratch.slope_work[..nslopes], all_finite);
    }

    let max_group_len = 1 + (n - 1) / p;
    scratch.ensure_fast(n, ngroups, max_group_len);
    if scratch.y_flat.len() < n {
        scratch.y_flat.resize(n, 0.0);
    }

    let mut offset = 0usize;
    scratch.offsets[0] = 0;
    for g in 0..ngroups {
        let group_count = 1 + (n - 1 - g) / p;
        let mut y_min = y[g];
        let mut y_max = y[g];
        for i in 0..group_count {
            let v = y[g + i * p];
            scratch.y_flat[offset + i] = v;
            if v < y_min {
                y_min = v;
            }
            if v > y_max {
                y_max = v;
            }
        }
        let y_ref = 0.5 * y_min + 0.5 * y_max;
        for i in 0..group_count {
            scratch.ys[offset + i] = scratch.y_flat[offset + i] - y_ref;
        }
        offset += group_count;
        scratch.offsets[g + 1] = offset;
    }

    let total = nslopes as u64;
    let rank_lo = (total - 1) / 2;
    let rank_hi = total / 2;
    let y_flat = std::mem::take(&mut scratch.y_flat);
    let ans = select_rank_range_fast(None, &y_flat, ngroups, total, rank_lo, rank_hi, scratch);
    scratch.y_flat = y_flat;
    ans
}

/// Exact grouped Sen / Theil-Sen slope over packed `(x_flat, y_flat)` slices partitioned by
/// ragged group `offsets` (`offsets.len() == ngroups + 1`).
///
/// Uses branchless direct materialization up to `DIRECT_SLOPE_COUNT_THRESHOLD` total slopes
/// and switches to `O(n log^2 n)` / `O(n)`-memory inversion-bracket selection above it
/// whenever coordinates are finite and strictly increasing within every group.
pub(super) fn grouped_sen_slope_with_x(
    x_flat: &[f64],
    y_flat: &[f64],
    offsets: &[usize],
    scratch: &mut SenScratch,
) -> f64 {
    if offsets.len() < 2 {
        return f64::NAN;
    }
    let ngroups = offsets.len() - 1;
    debug_assert_eq!(offsets[0], 0);
    debug_assert!(offsets[ngroups] <= x_flat.len());
    debug_assert!(offsets[ngroups] <= y_flat.len());

    let mut total_slopes = 0u64;
    let mut max_group_len = 0usize;
    let mut all_finite = true;
    let mut strictly_increasing = true;
    for w in offsets.windows(2) {
        let start = w[0];
        let end = w[1];
        let len = end.saturating_sub(start);
        if len > max_group_len {
            max_group_len = len;
        }
        if len < 2 {
            continue;
        }
        let len_u64 = len as u64;
        total_slopes = total_slopes.saturating_add(len_u64 * (len_u64 - 1) / 2);
        let xg = &x_flat[start..end];
        let yg = &y_flat[start..end];
        if all_finite && (!xg[0].is_finite() || !yg[0].is_finite()) {
            all_finite = false;
        }
        for k in 1..len {
            if !xg[k].is_finite() || !yg[k].is_finite() {
                all_finite = false;
            }
            if !(xg[k] > xg[k - 1]) {
                strictly_increasing = false;
            }
        }
    }
    if total_slopes == 0 {
        return f64::NAN;
    }

    if total_slopes <= DIRECT_SLOPE_COUNT_THRESHOLD as u64
        || !all_finite
        || !strictly_increasing
        || max_group_len > u32::MAX as usize
    {
        let nslopes = total_slopes as usize;
        scratch.ensure_direct(nslopes);
        let mut idx = 0usize;
        let mut slopes_all_finite = true;
        for w in offsets.windows(2) {
            let start = w[0];
            let end = w[1];
            let len = end.saturating_sub(start);
            if len < 2 {
                continue;
            }
            let xg = &x_flat[start..end];
            let yg = &y_flat[start..end];
            for i in 0..len - 1 {
                let xi = xg[i];
                let yi = yg[i];
                let rem = len - 1 - i;
                let xj = &xg[i + 1..len];
                let yj = &yg[i + 1..len];
                let dst = &mut scratch.slope_work[idx..idx + rem];
                for k in 0..rem {
                    let s = (yj[k] - yi) / (xj[k] - xi);
                    if !s.is_finite() {
                        slopes_all_finite = false;
                    }
                    dst[k] = s;
                }
                idx += rem;
            }
        }
        return median_from_slope_buf(&mut scratch.slope_work[..nslopes], slopes_all_finite);
    }

    let n = offsets[ngroups];
    scratch.ensure_fast(n, ngroups, max_group_len);
    scratch.ensure_xs(n);
    scratch.offsets[..ngroups + 1].copy_from_slice(offsets);

    for w in offsets.windows(2) {
        let start = w[0];
        let end = w[1];
        let len = end - start;
        if len < 2 {
            continue;
        }
        let yg = &y_flat[start..end];
        let xg = &x_flat[start..end];
        let mut y_min = yg[0];
        let mut y_max = yg[0];
        for &v in &yg[1..] {
            if v < y_min {
                y_min = v;
            }
            if v > y_max {
                y_max = v;
            }
        }
        let y_ref = 0.5 * y_min + 0.5 * y_max;
        let x_ref = 0.5 * xg[0] + 0.5 * xg[len - 1];
        for k in 0..len {
            scratch.ys[start + k] = yg[k] - y_ref;
            scratch.xs[start + k] = xg[k] - x_ref;
        }
    }

    let rank_lo = (total_slopes - 1) / 2;
    let rank_hi = total_slopes / 2;
    select_rank_range_fast(
        Some(&x_flat[..n]),
        &y_flat[..n],
        ngroups,
        total_slopes,
        rank_lo,
        rank_hi,
        scratch,
    )
}

#[inline]
pub(super) fn theil_std_error_uniform_x(
    y: &[f64],
    slope: f64,
    ws: &mut [f64],
    tmp: &mut Vec<f64>,
) -> f64 {
    let n = y.len();
    for i in 0..n {
        ws[i] = y[i] - (i as f64) * slope;
    }
    tmp.clear();
    tmp.extend_from_slice(&ws[..n]);
    let all_finite = tmp.iter().all(|v| v.is_finite());
    let c = median_from_slope_buf(tmp, all_finite);
    population_std_shifted(&ws[..n], c) / (n as f64).sqrt()
}

#[inline]
pub(super) fn theil_std_error_general_x(
    x: &[f64],
    y: &[f64],
    slope: f64,
    ws: &mut [f64],
    tmp: &mut Vec<f64>,
) -> f64 {
    let n = y.len();
    for i in 0..n {
        ws[i] = y[i] - x[i] * slope;
    }
    tmp.clear();
    tmp.extend_from_slice(&ws[..n]);
    let all_finite = tmp.iter().all(|v| v.is_finite());
    let c = median_from_slope_buf(tmp, all_finite);
    population_std_shifted(&ws[..n], c) / (n as f64).sqrt()
}

#[inline]
pub(super) fn median_copy(vals: &[f64], tmp: &mut Vec<f64>) -> f64 {
    tmp.clear();
    tmp.extend_from_slice(vals);
    let all_finite = tmp.iter().all(|v| v.is_finite());
    median_from_slope_buf(tmp, all_finite)
}
