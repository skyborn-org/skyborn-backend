//! Pure-Rust batch kernels for Mann-Kendall trend detection, Sen/Theil-Sen slopes,
//! autocorrelated variance adjustments (Yue-Wang and Hamed-Rao), correlated seasonal/grouped
//! statistics, and partial Mann-Kendall tests.
//!
//! All batch entry points expect Fortran-order (column-major) `data(ntime, nseries)` slices
//! where each contiguous `ntime`-element column is one clean series.

use std::cmp::Ordering;
use std::error::Error;
use std::fmt;

use rayon::prelude::*;
use skyborn_core::PAR_WORK_THRESHOLD;

/// Pairwise-slope count threshold above which Sen slope switches from materialized
/// quickselect (`O(n^2)`) to `O(n log^2 n)` inversion-bracket selection (`O(n)` memory).
const DIRECT_SLOPE_COUNT_THRESHOLD: usize = 73_728; // n = 384 -> 384 * 383 / 2 = 73,536

/// Maximum active inversion count before exact candidate enumeration in slope selection.
const FINAL_ENUM_LIMIT: u64 = 4_096;

/// Number of uniform inversion samples drawn per narrowing round in slope selection.
const SAMPLE_COUNT: usize = 63;

/// Errors returned by `mann_kendall` batch kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MannKendallError {
    /// Input slice length does not match `ntime * nseries`.
    InputLengthMismatch,
    /// Output slice length is smaller than `nseries`.
    OutputLengthMismatch,
    /// Paired response and covariate batches do not have matching dimensions.
    PairedShapeMismatch,
    /// Requested dimensions overflow `usize` arithmetic.
    SizeOverflow,
}

impl MannKendallError {
    /// Return a human-readable error message suitable for Python exceptions.
    pub fn message(self) -> &'static str {
        match self {
            Self::InputLengthMismatch => "input slice length does not match ntime * nseries",
            Self::OutputLengthMismatch => "output slice length does not match nseries",
            Self::PairedShapeMismatch => "response and covariate must share the same 2D shape",
            Self::SizeOverflow => "array dimensions overflow address space",
        }
    }
}

impl fmt::Display for MannKendallError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.message())
    }
}

impl Error for MannKendallError {}

// ============================================================================
// Validation & Parallel Scheduling Helpers
// ============================================================================

fn checked_matrix_len(ntime: usize, nseries: usize) -> Result<usize, MannKendallError> {
    ntime
        .checked_mul(nseries)
        .ok_or(MannKendallError::SizeOverflow)
}

fn validate_single_batch(
    data: &[f64],
    ntime: usize,
    nseries: usize,
    outputs: &[&[f64]],
) -> Result<usize, MannKendallError> {
    let total = checked_matrix_len(ntime, nseries)?;
    if data.len() != total {
        return Err(MannKendallError::InputLengthMismatch);
    }
    for out in outputs {
        if out.len() != nseries {
            return Err(MannKendallError::OutputLengthMismatch);
        }
    }
    Ok(total)
}

fn validate_paired_batch(
    response: &[f64],
    covariate: &[f64],
    ntime: usize,
    nseries: usize,
    outputs: &[&[f64]],
) -> Result<usize, MannKendallError> {
    let total = checked_matrix_len(ntime, nseries)?;
    if response.len() != total || covariate.len() != total {
        return Err(MannKendallError::PairedShapeMismatch);
    }
    for out in outputs {
        if out.len() != nseries {
            return Err(MannKendallError::OutputLengthMismatch);
        }
    }
    Ok(total)
}

#[inline]
fn coarse_chunk_cols(nseries: usize) -> usize {
    let nthreads = rayon::current_num_threads().max(1);
    (nseries / (nthreads * 4)).max(1)
}

#[inline]
fn should_parallelize(nseries: usize, work_estimate: usize) -> bool {
    nseries >= 2 && work_estimate >= PAR_WORK_THRESHOLD
}

/// Compute the total number of within-group pairwise slopes when a clean flat series
/// of length `n` is split into `period` interleaved groups.
pub fn compute_grouped_slope_count(n: usize, period: i32) -> usize {
    if n < 2 || period <= 0 {
        return 0;
    }
    let p = period as usize;
    let mut total = 0usize;
    let limit = p.min(n);
    for g in 0..limit {
        let group_count = 1 + (n - 1 - g) / p;
        if group_count > 1 {
            total = total.saturating_add(group_count * (group_count - 1) / 2);
        }
    }
    total
}

// ============================================================================
// Low-Level O(n log n) Order, Inversion, Tie, and Rank Primitives
// ============================================================================

#[inline]
fn cmp_no_nan(a: f64, b: f64) -> Ordering {
    if a < b {
        Ordering::Less
    } else if a > b {
        Ordering::Greater
    } else {
        Ordering::Equal
    }
}

#[inline]
fn dot_product(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let n = a.len();
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let mut i = 0;
    while i + 4 <= n {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    while i < n {
        s0 += a[i] * b[i];
        i += 1;
    }
    (s0 + s1) + (s2 + s3)
}

#[inline]
fn insertion_sort_inv(work: &mut [f64]) -> i64 {
    let mut inv = 0i64;
    for i in 1..work.len() {
        let key = work[i];
        let mut j = i;
        while j > 0 && work[j - 1] > key {
            work[j] = work[j - 1];
            j -= 1;
            inv += 1;
        }
        work[j] = key;
    }
    inv
}

fn merge_sort_inv(work: &mut [f64], scratch: &mut [f64]) -> i64 {
    let len = work.len();
    if len <= 24 {
        return insertion_sort_inv(work);
    }
    let mid = len / 2;
    let mut inv = merge_sort_inv(&mut work[..mid], &mut scratch[..mid])
        + merge_sort_inv(&mut work[mid..], &mut scratch[mid..]);
    let (left, right) = work.split_at(mid);
    let mut i = 0;
    let mut j = 0;
    let mut k = 0;
    while i < left.len() && j < right.len() {
        if left[i] <= right[j] {
            scratch[k] = left[i];
            i += 1;
        } else {
            scratch[k] = right[j];
            j += 1;
            inv += (left.len() - i) as i64;
        }
        k += 1;
    }
    if i < left.len() {
        scratch[k..k + (left.len() - i)].copy_from_slice(&left[i..]);
    } else if j < right.len() {
        scratch[k..k + (right.len() - j)].copy_from_slice(&right[j..]);
    }
    work.copy_from_slice(&scratch[..len]);
    inv
}

/// Compute `(tie_pairs, tie_term)` from an ascending sorted slice without NaNs.
#[inline]
fn tie_stats_from_sorted(sorted: &[f64]) -> (i64, f64) {
    let n = sorted.len();
    if n <= 1 {
        return (0, 0.0);
    }
    let mut tie_pairs = 0i64;
    let mut tie_term = 0.0_f64;
    let mut run = 1usize;
    for i in 1..n {
        if sorted[i] == sorted[i - 1] {
            run += 1;
        } else {
            if run > 1 {
                let r = run as i64;
                tie_pairs += r * (r - 1) / 2;
                let rf = run as f64;
                tie_term += rf * (rf - 1.0) * (2.0 * rf + 5.0);
            }
            run = 1;
        }
    }
    if run > 1 {
        let r = run as i64;
        tie_pairs += r * (r - 1) / 2;
        let rf = run as f64;
        tie_term += rf * (rf - 1.0) * (2.0 * rf + 5.0);
    }
    (tie_pairs, tie_term)
}

#[inline]
fn base_variance_from_sorted(sorted: &[f64]) -> f64 {
    let n = sorted.len();
    if n <= 1 {
        return 0.0;
    }
    let (_, tie_term) = tie_stats_from_sorted(sorted);
    let nf = n as f64;
    (nf * (nf - 1.0) * (2.0 * nf + 5.0) - tie_term) / 18.0
}

fn s_value_quadratic_fallback(y: &[f64]) -> f64 {
    let n = y.len();
    let mut s = 0i64;
    for i in 0..n.saturating_sub(1) {
        let yi = y[i];
        for &yj in &y[i + 1..] {
            if yj > yi {
                s += 1;
            } else if yj < yi {
                s -= 1;
            }
        }
    }
    s as f64
}

fn compute_s_and_base_var(y: &[f64], sorted_work: &mut [f64], scratch: &mut [f64]) -> (f64, f64) {
    let n = y.len();
    if n <= 1 {
        return (0.0, 0.0);
    }
    if y.iter().any(|v| v.is_nan()) {
        let s = s_value_quadratic_fallback(y);
        sorted_work[..n].copy_from_slice(y);
        sorted_work[..n].sort_by(f64::total_cmp);
        return (s, base_variance_from_sorted(&sorted_work[..n]));
    }
    sorted_work[..n].copy_from_slice(y);
    let inv = merge_sort_inv(&mut sorted_work[..n], &mut scratch[..n]);
    let (tie_pairs, tie_term) = tie_stats_from_sorted(&sorted_work[..n]);
    let ni = n as i64;
    let total_pairs = ni * (ni - 1) / 2;
    let s = (total_pairs - tie_pairs - 2 * inv) as f64;
    let nf = n as f64;
    let var_s = (nf * (nf - 1.0) * (2.0 * nf + 5.0) - tie_term) / 18.0;
    (s, var_s)
}

fn compute_s_value(y: &[f64], work: &mut [f64], scratch: &mut [f64]) -> f64 {
    compute_s_and_base_var(y, work, scratch).0
}

fn compute_base_variance(y: &[f64], sorted_work: &mut [f64]) -> f64 {
    let n = y.len();
    if n <= 1 {
        return 0.0;
    }
    sorted_work[..n].copy_from_slice(y);
    if sorted_work[..n].iter().any(|v| v.is_nan()) {
        sorted_work[..n].sort_by(f64::total_cmp);
    } else {
        sorted_work[..n].sort_unstable_by(|&a, &b| cmp_no_nan(a, b));
    }
    base_variance_from_sorted(&sorted_work[..n])
}

fn compute_average_ranks(values: &[f64], indices: &mut [usize], ranks: &mut [f64]) {
    let n = values.len();
    if n == 0 {
        return;
    }
    if values.iter().any(|v| v.is_nan()) {
        for j in 0..n {
            let vj = values[j];
            let mut s = 0i64;
            for &vi in values {
                if vj > vi {
                    s += 1;
                } else if vj < vi {
                    s -= 1;
                }
            }
            ranks[j] = 0.5 * ((n as i64 + 1 + s) as f64);
        }
        return;
    }

    for (pos, slot) in indices[..n].iter_mut().enumerate() {
        *slot = pos;
    }
    indices[..n].sort_unstable_by(|&a, &b| cmp_no_nan(values[a], values[b]));

    let mut run_start = 0usize;
    while run_start < n {
        let v = values[indices[run_start]];
        let mut run_end = run_start;
        while run_end + 1 < n && values[indices[run_end + 1]] == v {
            run_end += 1;
        }
        let avg_rank = 0.5 * ((run_start + run_end + 2) as f64);
        for &orig_idx in &indices[run_start..=run_end] {
            ranks[orig_idx] = avg_rank;
        }
        run_start = run_end + 1;
    }
}

fn compute_k_stat_quadratic(left: &[f64], right: &[f64]) -> f64 {
    let n = left.len();
    if n <= 1 {
        return 0.0;
    }
    let mut k = 0i64;
    for i in 0..n - 1 {
        let li = left[i];
        let ri = right[i];
        for j in i + 1..n {
            let prod = (left[j] - li) * (right[j] - ri);
            if prod > 0.0 {
                k += 1;
            } else if prod < 0.0 {
                k -= 1;
            }
        }
    }
    k as f64
}

/// Compute `K(left, right) = sum_{i < j} sgn((left[j] - left[i]) * (right[j] - right[i]))`
/// in `O(n log n)` via Knight's (1966) lexicographic sort + inversion count.
fn compute_k_stat(
    left: &[f64],
    right: &[f64],
    indices: &mut [usize],
    r_sorted: &mut [f64],
    r_scratch: &mut [f64],
) -> f64 {
    let n = left.len();
    debug_assert_eq!(n, right.len());
    if n <= 1 {
        return 0.0;
    }
    if n <= 32 || left.iter().any(|v| v.is_nan()) || right.iter().any(|v| v.is_nan()) {
        return compute_k_stat_quadratic(left, right);
    }

    for (pos, slot) in indices[..n].iter_mut().enumerate() {
        *slot = pos;
    }
    indices[..n].sort_unstable_by(|&a, &b| {
        cmp_no_nan(left[a], left[b]).then_with(|| cmp_no_nan(right[a], right[b]))
    });

    let mut t_l = 0i64;
    let mut t_lr = 0i64;
    let mut run_l = 1usize;
    let mut run_lr = 1usize;
    r_sorted[0] = right[indices[0]];

    for k in 1..n {
        let prev = indices[k - 1];
        let curr = indices[k];
        r_sorted[k] = right[curr];
        if left[curr] == left[prev] {
            run_l += 1;
            if right[curr] == right[prev] {
                run_lr += 1;
            } else {
                if run_lr > 1 {
                    let r = run_lr as i64;
                    t_lr += r * (r - 1) / 2;
                }
                run_lr = 1;
            }
        } else {
            if run_l > 1 {
                let r = run_l as i64;
                t_l += r * (r - 1) / 2;
            }
            if run_lr > 1 {
                let r = run_lr as i64;
                t_lr += r * (r - 1) / 2;
            }
            run_l = 1;
            run_lr = 1;
        }
    }
    if run_l > 1 {
        let r = run_l as i64;
        t_l += r * (r - 1) / 2;
    }
    if run_lr > 1 {
        let r = run_lr as i64;
        t_lr += r * (r - 1) / 2;
    }

    let inv_r = merge_sort_inv(&mut r_sorted[..n], &mut r_scratch[..n]);
    let (t_r, _) = tie_stats_from_sorted(&r_sorted[..n]);

    let ni = n as i64;
    let total_pairs = ni * (ni - 1) / 2;
    (total_pairs - t_l - t_r + t_lr - 2 * inv_r) as f64
}

// ============================================================================
// Exact Sen / Theil-Sen Slope Selection (Direct + O(n log^2 n) O(n)-Space)
// ============================================================================

#[inline]
fn median_from_slope_buf(slopes: &mut [f64]) -> f64 {
    let nslopes = slopes.len();
    if nslopes == 0 {
        return f64::NAN;
    }
    let mid = nslopes / 2;
    if nslopes % 2 == 0 {
        let (left, upper_ref, _) = slopes.select_nth_unstable_by(mid, f64::total_cmp);
        let upper = *upper_ref;
        let mut lower = left[0];
        for &v in &left[1..] {
            if v > lower {
                lower = v;
            }
        }
        0.5 * (lower + upper)
    } else {
        let (_, med_ref, _) = slopes.select_nth_unstable_by(mid, f64::total_cmp);
        *med_ref
    }
}

fn sen_slope_direct(y: &[f64], inv_lag: &[f64], slope_work: &mut [f64]) -> f64 {
    let n = y.len();
    if n < 2 {
        return f64::NAN;
    }
    let nslopes = n * (n - 1) / 2;
    let mut idx = 0usize;
    for lag in 1..n {
        let factor = inv_lag[lag - 1];
        for i in 0..(n - lag) {
            slope_work[idx] = (y[i + lag] - y[i]) * factor;
            idx += 1;
        }
    }
    median_from_slope_buf(&mut slope_work[..nslopes])
}

fn s_and_sen_slope_direct(y: &[f64], inv_lag: &[f64], slope_work: &mut [f64]) -> (f64, f64) {
    let n = y.len();
    if n < 2 {
        return (0.0, f64::NAN);
    }
    let nslopes = n * (n - 1) / 2;
    let mut s_count = 0i64;
    let mut idx = 0usize;
    for lag in 1..n {
        let factor = inv_lag[lag - 1];
        for i in 0..(n - lag) {
            let dy = y[i + lag] - y[i];
            slope_work[idx] = dy * factor;
            idx += 1;
            if dy > 0.0 {
                s_count += 1;
            } else if dy < 0.0 {
                s_count -= 1;
            }
        }
    }
    (s_count as f64, median_from_slope_buf(&mut slope_work[..nslopes]))
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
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

fn merge_sort_idx_by_z(z: &[f64], idx: &mut [usize], tmp: &mut [usize]) -> u64 {
    let len = idx.len();
    if len <= 24 {
        let mut inv = 0u64;
        for i in 1..len {
            let key_idx = idx[i];
            let key_z = z[key_idx];
            let mut j = i;
            while j > 0 && z[idx[j - 1]] > key_z {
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
        if z[left[i]] <= z[right[j]] {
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

fn merge_sort_pairs_count(seq: &mut [(usize, usize)], tmp: &mut [(usize, usize)]) -> u64 {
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

fn merge_sort_pairs_sample(
    seq: &mut [(usize, usize)],
    tmp: &mut [(usize, usize)],
    targets: &[u64],
    cursor: &mut usize,
    seen: &mut u64,
    out: &mut Vec<(usize, usize)>,
) {
    let len = seq.len();
    if len <= 24 {
        for i in 1..len {
            let key = seq[i];
            let mut j = i;
            while j > 0 && seq[j - 1].0 > key.0 {
                seq[j] = seq[j - 1];
                j -= 1;
                if *cursor < targets.len() && targets[*cursor] == *seen {
                    out.push((seq[j].1, key.1));
                    *cursor += 1;
                }
                *seen += 1;
            }
            seq[j] = key;
        }
        return;
    }
    let mid = len / 2;
    merge_sort_pairs_sample(
        &mut seq[..mid],
        &mut tmp[..mid],
        targets,
        cursor,
        seen,
        out,
    );
    merge_sort_pairs_sample(
        &mut seq[mid..],
        &mut tmp[mid..],
        targets,
        cursor,
        seen,
        out,
    );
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
                let t = i + (targets[*cursor] - *seen) as usize;
                out.push((left[t].1, right[j].1));
                *cursor += 1;
            }
            *seen = end;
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
    seq: &mut [(usize, usize)],
    tmp: &mut [(usize, usize)],
    out: &mut Vec<(usize, usize)>,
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
struct SenScratch {
    slope_work: Vec<f64>,
    y_flat: Vec<f64>,
    ys: Vec<f64>,
    z: Vec<f64>,
    p_lo: Vec<usize>,
    p_hi: Vec<usize>,
    p_lo_cand: Vec<usize>,
    p_hi_cand: Vec<usize>,
    idx_tmp: Vec<usize>,
    pos_lo: Vec<usize>,
    seq: Vec<(usize, usize)>,
    seq_tmp: Vec<(usize, usize)>,
    offsets: Vec<usize>,
    flips_per_group: Vec<u64>,
    pairs: Vec<(usize, usize)>,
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
}

fn eval_slope_cut(
    ys: &[f64],
    offsets: &[usize],
    m: f64,
    z: &mut [f64],
    p_hi_cand: &mut [usize],
    p_lo_cand: &mut [usize],
    idx_tmp: &mut [usize],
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
        for k in 0..len {
            z[start + k] = ys[start + k] - m * (k as f64);
            p_hi_cand[start + k] = k;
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
            let zv = z[start + p_hi_cand[start + run_start]];
            let mut run_end = run_start;
            while run_end + 1 < len && z[start + p_hi_cand[start + run_end + 1]] == zv {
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
    p_lo: &[usize],
    p_hi: &[usize],
    pos_lo: &mut [usize],
    seq: &mut [(usize, usize)],
    seq_tmp: &mut [(usize, usize)],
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
            pos_lo[elem] = pos;
        }
        for (pos, &elem) in p_hi[start..end].iter().enumerate() {
            seq[pos] = (pos_lo[elem], elem);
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
    sub.offsets[..ngroups + 1].copy_from_slice(&parent.offsets[..ngroups + 1]);
    select_rank_range_fast(y_flat, ngroups, total_pairs, target_rank, target_rank, &mut sub)
}

fn select_rank_range_fast(
    y_flat: &[f64],
    ngroups: usize,
    total_pairs: u64,
    mut rank_lo: u64,
    mut rank_hi: u64,
    scratch: &mut SenScratch,
) -> f64 {
    // Initialize p_lo and p_hi for m_lo = -inf, m_hi = +inf.
    for w in scratch.offsets[..ngroups + 1].windows(2) {
        let start = w[0];
        let end = w[1];
        let len = end - start;
        for k in 0..len {
            scratch.p_lo[start + k] = k;
            scratch.p_hi[start + k] = len - 1 - k;
        }
    }

    let mut m_lo = f64::NEG_INFINITY;
    let mut m_hi = f64::INFINITY;
    let mut count_lo = 0u64;
    let mut count_hi = total_pairs;
    let mut rng_state = 0x517cc1b727220a95_u64 ^ (total_pairs.wrapping_mul(0x9e3779b97f4a7c15));
    let mut prev_flips = u64::MAX;
    let mut pending_other: Option<f64> = None;

    for _iter in 0..96 {
        let flips = count_flips_between_perms(
            &scratch.offsets[..ngroups + 1],
            &scratch.p_lo,
            &scratch.p_hi,
            &mut scratch.pos_lo,
            &mut scratch.seq,
            &mut scratch.seq_tmp,
            &mut scratch.flips_per_group,
        );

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
                    scratch.pos_lo[elem] = pos;
                }
                for (pos, &elem) in scratch.p_hi[start..end].iter().enumerate() {
                    scratch.seq[pos] = (scratch.pos_lo[elem], elem);
                }
                scratch.pairs.clear();
                merge_sort_pairs_collect(
                    &mut scratch.seq[..len],
                    &mut scratch.seq_tmp[..len],
                    &mut scratch.pairs,
                );
                let yg = &y_flat[start..end];
                for &(u, v) in &scratch.pairs {
                    let a = u.min(v);
                    let b = u.max(v);
                    scratch
                        .cand_slopes
                        .push((yg[b] - yg[a]) * (1.0 / ((b - a) as f64)));
                }
            }
            let k1 = (rank_lo - count_lo) as usize;
            let k2 = (rank_hi - count_lo) as usize;
            if k1 == k2 {
                let (_, &mut val, _) = scratch
                    .cand_slopes
                    .select_nth_unstable_by(k1, f64::total_cmp);
                return finish_with_pending(val, pending_other);
            }
            let (_, &mut v1, right) = scratch
                .cand_slopes
                .select_nth_unstable_by(k1, f64::total_cmp);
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

        // Sample up to SAMPLE_COUNT random inversions across groups.
        let n_samples = SAMPLE_COUNT.min(flips as usize);
        let mut targets = [0u64; SAMPLE_COUNT];
        for t in &mut targets[..n_samples] {
            *t = uniform_u64(&mut rng_state, flips);
        }
        targets[..n_samples].sort_unstable();

        scratch.cand_slopes.clear();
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
                    scratch.pos_lo[elem] = pos;
                }
                for (pos, &elem) in scratch.p_hi[start..end].iter().enumerate() {
                    scratch.seq[pos] = (scratch.pos_lo[elem], elem);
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
                for &(u, v) in &scratch.pairs {
                    let a = u.min(v);
                    let b = u.max(v);
                    let s = (yg[b] - yg[a]) * (1.0 / ((b - a) as f64));
                    if s > m_lo && s < m_hi {
                        scratch.cand_slopes.push(s);
                    }
                }
            }
            group_base = group_end;
        }

        let m = if scratch.cand_slopes.is_empty() {
            if m_lo.is_finite() && m_hi.is_finite() {
                return finish_with_pending(0.5 * (m_lo + m_hi), pending_other);
            }
            0.0
        } else {
            scratch.cand_slopes.sort_unstable_by(f64::total_cmp);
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
            // c_lt == rank_hi && c_eq == 0: solve rank_hi separately, continue on rank_lo.
            pending_other = Some(solve_single_rank_fresh(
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

fn sen_slope_fast(y: &[f64], inv_lag: &[f64], scratch: &mut SenScratch) -> f64 {
    let n = y.len();
    if n < 2 {
        return f64::NAN;
    }
    let nslopes = n * (n - 1) / 2;
    if nslopes <= DIRECT_SLOPE_COUNT_THRESHOLD || y.iter().any(|v| !v.is_finite()) {
        scratch.ensure_direct(nslopes);
        return sen_slope_direct(y, inv_lag, &mut scratch.slope_work);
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
    select_rank_range_fast(y, 1, total, rank_lo, rank_hi, scratch)
}

fn grouped_sen_slope_series(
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

    if nslopes <= DIRECT_SLOPE_COUNT_THRESHOLD || y.iter().any(|v| !v.is_finite()) {
        scratch.ensure_direct(nslopes);
        let mut idx = 0usize;
        for g in 0..ngroups {
            let group_count = 1 + (n - 1 - g) / p;
            for lag in 1..group_count {
                let factor = inv_lag[lag - 1];
                for i in 0..(group_count - lag) {
                    scratch.slope_work[idx] =
                        (y[g + (i + lag) * p] - y[g + i * p]) * factor;
                    idx += 1;
                }
            }
        }
        return median_from_slope_buf(&mut scratch.slope_work[..nslopes]);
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
    // Temporarily move y_flat out so `scratch` can be passed mutably.
    let y_flat = std::mem::take(&mut scratch.y_flat);
    let ans = select_rank_range_fast(&y_flat, ngroups, total, rank_lo, rank_hi, scratch);
    scratch.y_flat = y_flat;
    ans
}

// ============================================================================
// Variance Adjustments (Yue-Wang & Hamed-Rao)
// ============================================================================

struct MkWorkScratch {
    sorted: Vec<f64>,
    sort_tmp: Vec<f64>,
    centered: Vec<f64>,
    detrended: Vec<f64>,
    indices: Vec<usize>,
    ranks: Vec<f64>,
    sen: SenScratch,
}

impl MkWorkScratch {
    fn new(n: usize) -> Self {
        Self {
            sorted: vec![0.0; n],
            sort_tmp: vec![0.0; n],
            centered: vec![0.0; n],
            detrended: vec![0.0; n],
            indices: vec![0; n],
            ranks: vec![0.0; n],
            sen: SenScratch::default(),
        }
    }
}

fn modified_variance_with_slope_lag(
    y: &[f64],
    base_var: f64,
    slope: f64,
    max_lag: i32,
    centered: &mut [f64],
    detrended: &mut [f64],
) -> f64 {
    let n = y.len();
    if max_lag <= 0 {
        return base_var;
    }
    if n == 0 {
        return f64::NAN;
    }

    let mut sum_det = 0.0_f64;
    for i in 0..n {
        let d = y[i] - ((i + 1) as f64) * slope;
        detrended[i] = d;
        sum_det += d;
    }
    let nf = n as f64;
    let mean_val = sum_det / nf;
    for i in 0..n {
        centered[i] = detrended[i] - mean_val;
    }
    let denom = dot_product(&centered[..n], &centered[..n]);
    if denom == 0.0 {
        return f64::NAN;
    }

    let eff_lag = (max_lag as usize).min(n - 1);
    let mut n_star = 1.0_f64;
    for lag in 1..=eff_lag {
        let numer = dot_product(&centered[..n - lag], &centered[lag..n]);
        n_star += 2.0 * (1.0 - (lag as f64) / nf) * (numer / denom);
    }
    base_var * n_star
}

fn hamed_rao_variance_with_slope_lag(
    y: &[f64],
    base_var: f64,
    slope: f64,
    interval: f64,
    max_lag: i32,
    indices: &mut [usize],
    ranks: &mut [f64],
    centered: &mut [f64],
) -> f64 {
    let n = y.len();
    if n < 3 || max_lag <= 0 {
        return base_var;
    }

    for i in 0..n {
        centered[i] = y[i] - ((i + 1) as f64) * slope;
    }
    compute_average_ranks(&centered[..n], &mut indices[..n], &mut ranks[..n]);
    let mean_rank = 0.5 * ((n + 1) as f64);
    for i in 0..n {
        centered[i] = ranks[i] - mean_rank;
    }
    let denom = dot_product(&centered[..n], &centered[..n]);
    if denom == 0.0 {
        return f64::NAN;
    }

    let eff_lag = (max_lag as usize).min(n - 1);
    let mut sni = 0.0_f64;
    for lag in 1..=eff_lag {
        let numer = dot_product(&centered[..n - lag], &centered[lag..n]);
        let acf = numer / denom;
        if acf < -interval || acf > interval {
            let rem = (n - lag) as f64;
            let weight = rem * (rem - 1.0) * (rem - 2.0);
            sni += weight * acf;
        }
    }
    let nf = n as f64;
    let n_ns = 1.0 + 2.0 * sni / (nf * (nf - 1.0) * (nf - 2.0));
    base_var * n_ns
}

// ============================================================================
// Grouped Correlated & Partial MK Series Kernels
// ============================================================================

struct GroupedCorrScratch {
    group_work: Vec<f64>,
    rank_work: Vec<f64>,
    sort_work: Vec<f64>,
    sort_tmp: Vec<f64>,
    indices: Vec<usize>,
    r_sorted: Vec<f64>,
    r_scratch: Vec<f64>,
}

impl GroupedCorrScratch {
    fn new(ncycles: usize, period: usize) -> Self {
        let total = ncycles * period;
        Self {
            group_work: vec![0.0; total],
            rank_work: vec![0.0; total],
            sort_work: vec![0.0; ncycles],
            sort_tmp: vec![0.0; ncycles],
            indices: vec![0; ncycles],
            r_sorted: vec![0.0; ncycles],
            r_scratch: vec![0.0; ncycles],
        }
    }
}

fn correlated_grouped_stats_series(
    y: &[f64],
    period: i32,
    sc: &mut GroupedCorrScratch,
) -> (f64, f64, f64) {
    let n = y.len();
    if period <= 0 {
        return (0.0, 0.0, 0.0);
    }
    let p = period as usize;
    let ncycles = n / p;
    if ncycles == 0 {
        return (0.0, 0.0, 0.0);
    }

    for gi in 0..p {
        let base = gi * ncycles;
        for c in 0..ncycles {
            sc.group_work[base + c] = y[gi + c * p];
        }
    }

    let mut s_value = 0.0_f64;
    let mut denom = 0.0_f64;
    let pair_denom = 0.5 * ((ncycles * ncycles.saturating_sub(1)) as f64);

    for gi in 0..p {
        let base = gi * ncycles;
        let grp = &sc.group_work[base..base + ncycles];
        if ncycles > 1 {
            s_value += compute_s_value(grp, &mut sc.sort_work, &mut sc.sort_tmp);
            denom += pair_denom;
        }
        compute_average_ranks(
            grp,
            &mut sc.indices,
            &mut sc.rank_work[base..base + ncycles],
        );
    }

    let mut var_s = 0.0_f64;
    let n_real = ncycles as f64;
    let n_np1_sq = n_real * (n_real + 1.0) * (n_real + 1.0);

    for gi in 0..p {
        let bi = gi * ncycles;
        let grp_i = &sc.group_work[bi..bi + ncycles];
        let rank_i = &sc.rank_work[bi..bi + ncycles];

        let k_ii = compute_k_stat(
            grp_i,
            grp_i,
            &mut sc.indices,
            &mut sc.r_sorted,
            &mut sc.r_scratch,
        );
        let rank_sum_ii = dot_product(rank_i, rank_i);
        let gamma_ii = (k_ii + 4.0 * rank_sum_ii - n_np1_sq) / 3.0;
        var_s += gamma_ii;

        for gj in 0..gi {
            let bj = gj * ncycles;
            let grp_j = &sc.group_work[bj..bj + ncycles];
            let rank_j = &sc.rank_work[bj..bj + ncycles];

            let k_ij = compute_k_stat(
                grp_i,
                grp_j,
                &mut sc.indices,
                &mut sc.r_sorted,
                &mut sc.r_scratch,
            );
            let rank_sum_ij = dot_product(rank_i, rank_j);
            let gamma_ij = (k_ij + 4.0 * rank_sum_ij - n_np1_sq) / 3.0;
            var_s += 2.0 * gamma_ij;
        }
    }

    (s_value, var_s, denom)
}

struct PartialScratch {
    sort_work: Vec<f64>,
    sort_tmp: Vec<f64>,
    indices: Vec<usize>,
    rank_x: Vec<f64>,
    rank_y: Vec<f64>,
    r_sorted: Vec<f64>,
    r_scratch: Vec<f64>,
    sen: SenScratch,
}

impl PartialScratch {
    fn new(n: usize) -> Self {
        Self {
            sort_work: vec![0.0; n],
            sort_tmp: vec![0.0; n],
            indices: vec![0; n],
            rank_x: vec![0.0; n],
            rank_y: vec![0.0; n],
            r_sorted: vec![0.0; n],
            r_scratch: vec![0.0; n],
            sen: SenScratch::default(),
        }
    }
}

fn partial_stats_series(
    x: &[f64],
    y: &[f64],
    sc: &mut PartialScratch,
) -> (f64, f64, f64) {
    let n = x.len();
    let x_score = compute_s_value(x, &mut sc.sort_work, &mut sc.sort_tmp);
    let y_score = compute_s_value(y, &mut sc.sort_work, &mut sc.sort_tmp);

    compute_average_ranks(x, &mut sc.indices, &mut sc.rank_x);
    compute_average_ranks(y, &mut sc.indices, &mut sc.rank_y);

    let k_value = compute_k_stat(
        x,
        y,
        &mut sc.indices,
        &mut sc.r_sorted,
        &mut sc.r_scratch,
    );

    let n_real = n as f64;
    let var_no_ties = n_real * ((n - 1) as f64) * ((2 * n + 5) as f64) / 18.0;
    let rank_dot = dot_product(&sc.rank_x[..n], &sc.rank_y[..n]);
    let sigma = (k_value + 4.0 * rank_dot - n_real * (n_real + 1.0) * (n_real + 1.0)) / 3.0;
    let rho = sigma / var_no_ties;

    let s_value = x_score - rho * y_score;
    let var_s = (1.0 - rho * rho) * var_no_ties;
    let tau = x_score / (0.5 * n_real * ((n - 1) as f64));
    (s_value, var_s, tau)
}

fn build_inv_lag(ntime: usize) -> Vec<f64> {
    if ntime <= 1 {
        return Vec::new();
    }
    (1..ntime).map(|lag| 1.0 / (lag as f64)).collect()
}

// ============================================================================
// Public Batch Entry Points (1:1 Parity with Fortran/C Kernels)
// ============================================================================

/// Compute the Mann-Kendall `S` score and variance for a Fortran-order `data(ntime, nseries)` batch.
///
/// When `modified` is `false`, computes the standard tie-corrected Mann-Kendall variance.
/// When `modified` is `true`, computes the Yue-Wang lag-unlimited autocorrelation-corrected variance.
pub fn mk_score_var_batch(
    data: &[f64],
    ntime: usize,
    nseries: usize,
    modified: bool,
    s_values: &mut [f64],
    var_values: &mut [f64],
) -> Result<(), MannKendallError> {
    let total = validate_single_batch(data, ntime, nseries, &[s_values, var_values])?;
    if nseries == 0 {
        return Ok(());
    }
    if ntime <= 1 {
        s_values.fill(0.0);
        var_values.fill(0.0);
        return Ok(());
    }

    let inv_lag = if modified {
        build_inv_lag(ntime)
    } else {
        Vec::new()
    };

    let run_col = |col: &[f64], s_out: &mut f64, var_out: &mut f64, sc: &mut MkWorkScratch| {
        let (s, base_var) = compute_s_and_base_var(col, &mut sc.sorted, &mut sc.sort_tmp);
        *s_out = s;
        if modified {
            let slope = sen_slope_fast(col, &inv_lag, &mut sc.sen);
            *var_out = modified_variance_with_slope_lag(
                col,
                base_var,
                slope,
                (ntime - 1) as i32,
                &mut sc.centered,
                &mut sc.detrended,
            );
        } else {
            *var_out = base_var;
        }
    };

    let work_est = if modified {
        nseries.saturating_mul(ntime).saturating_mul(ntime.min(512)) / 2
    } else {
        nseries
            .saturating_mul(ntime)
            .saturating_mul(ntime.max(2).ilog2() as usize)
    };

    if should_parallelize(nseries, work_est) {
        let chunk_cols = coarse_chunk_cols(nseries);
        data[..total]
            .par_chunks(ntime * chunk_cols)
            .zip(s_values.par_chunks_mut(chunk_cols))
            .zip(var_values.par_chunks_mut(chunk_cols))
            .for_each_init(
                || MkWorkScratch::new(ntime),
                |sc, ((d_chunk, s_chunk), v_chunk)| {
                    for ((col, s_out), var_out) in d_chunk
                        .chunks_exact(ntime)
                        .zip(s_chunk.iter_mut())
                        .zip(v_chunk.iter_mut())
                    {
                        run_col(col, s_out, var_out, sc);
                    }
                },
            );
    } else {
        let mut sc = MkWorkScratch::new(ntime);
        for ((col, s_out), var_out) in data[..total]
            .chunks_exact(ntime)
            .zip(s_values.iter_mut())
            .zip(var_values.iter_mut())
        {
            run_col(col, s_out, var_out, &mut sc);
        }
    }
    Ok(())
}

/// Compute the exact Sen / Theil-Sen slope for each column of Fortran-order `data(ntime, nseries)`.
///
/// Columns with fewer than 2 time steps receive `f64::NAN`.
pub fn sen_slope_batch(
    data: &[f64],
    ntime: usize,
    nseries: usize,
    slopes: &mut [f64],
) -> Result<(), MannKendallError> {
    let total = validate_single_batch(data, ntime, nseries, &[slopes])?;
    if nseries == 0 {
        return Ok(());
    }
    if ntime < 2 {
        slopes.fill(f64::NAN);
        return Ok(());
    }

    let inv_lag = build_inv_lag(ntime);
    let work_est = nseries.saturating_mul(ntime).saturating_mul(ntime.min(512)) / 2;

    if should_parallelize(nseries, work_est) {
        let chunk_cols = coarse_chunk_cols(nseries);
        data[..total]
            .par_chunks(ntime * chunk_cols)
            .zip(slopes.par_chunks_mut(chunk_cols))
            .for_each_init(SenScratch::default, |sc, (d_chunk, out_chunk)| {
                for (col, out) in d_chunk.chunks_exact(ntime).zip(out_chunk.iter_mut()) {
                    *out = sen_slope_fast(col, &inv_lag, sc);
                }
            });
    } else {
        let mut sc = SenScratch::default();
        for (col, out) in data[..total].chunks_exact(ntime).zip(slopes.iter_mut()) {
            *out = sen_slope_fast(col, &inv_lag, &mut sc);
        }
    }
    Ok(())
}

/// Compute the exact grouped Sen / Theil-Sen slope for each column of Fortran-order
/// `data(ntime, nseries)` split into `period` interleaved groups.
///
/// Columns with fewer than 2 within-group pairs (or `period <= 0`) receive `f64::NAN`.
pub fn grouped_sen_slope_batch(
    data: &[f64],
    ntime: usize,
    nseries: usize,
    period: i32,
    slopes: &mut [f64],
) -> Result<(), MannKendallError> {
    let total = validate_single_batch(data, ntime, nseries, &[slopes])?;
    if nseries == 0 {
        return Ok(());
    }
    let nslopes = compute_grouped_slope_count(ntime, period);
    if nslopes == 0 {
        slopes.fill(f64::NAN);
        return Ok(());
    }

    let max_group_size = 1 + (ntime - 1) / (period as usize);
    let inv_lag = build_inv_lag(max_group_size);
    let work_est = nseries.saturating_mul(nslopes.min(ntime * 256));

    if should_parallelize(nseries, work_est) {
        let chunk_cols = coarse_chunk_cols(nseries);
        data[..total]
            .par_chunks(ntime * chunk_cols)
            .zip(slopes.par_chunks_mut(chunk_cols))
            .for_each_init(SenScratch::default, |sc, (d_chunk, out_chunk)| {
                for (col, out) in d_chunk.chunks_exact(ntime).zip(out_chunk.iter_mut()) {
                    *out = grouped_sen_slope_series(col, period, &inv_lag, sc);
                }
            });
    } else {
        let mut sc = SenScratch::default();
        for (col, out) in data[..total].chunks_exact(ntime).zip(slopes.iter_mut()) {
            *out = grouped_sen_slope_series(col, period, &inv_lag, &mut sc);
        }
    }
    Ok(())
}

/// Compute correlated grouped Mann-Kendall `S` statistics, multivariate variances, and the
/// common Kendall tau denominator for a Fortran-order `data(ntime, nseries)` batch.
pub fn grouped_correlated_stats_batch(
    data: &[f64],
    ntime: usize,
    nseries: usize,
    period: i32,
    s_values: &mut [f64],
    var_values: &mut [f64],
) -> Result<f64, MannKendallError> {
    let total = validate_single_batch(data, ntime, nseries, &[s_values, var_values])?;
    if nseries == 0 {
        return Ok(0.0);
    }
    if period <= 0 {
        s_values.fill(0.0);
        var_values.fill(0.0);
        return Ok(0.0);
    }
    let p = period as usize;
    let ncycles = ntime / p;
    if ncycles == 0 {
        s_values.fill(0.0);
        var_values.fill(0.0);
        return Ok(0.0);
    }

    let common_denom = if ncycles > 1 {
        (p as f64) * 0.5 * ((ncycles * (ncycles - 1)) as f64)
    } else {
        0.0
    };

    let work_est = nseries.saturating_mul(ntime).saturating_mul(p);
    if should_parallelize(nseries, work_est) {
        let chunk_cols = coarse_chunk_cols(nseries);
        data[..total]
            .par_chunks(ntime * chunk_cols)
            .zip(s_values.par_chunks_mut(chunk_cols))
            .zip(var_values.par_chunks_mut(chunk_cols))
            .for_each_init(
                || GroupedCorrScratch::new(ncycles, p),
                |sc, ((d_chunk, s_chunk), v_chunk)| {
                    for ((col, s_out), var_out) in d_chunk
                        .chunks_exact(ntime)
                        .zip(s_chunk.iter_mut())
                        .zip(v_chunk.iter_mut())
                    {
                        let (s, v, _) = correlated_grouped_stats_series(col, period, sc);
                        *s_out = s;
                        *var_out = v;
                    }
                },
            );
    } else {
        let mut sc = GroupedCorrScratch::new(ncycles, p);
        for ((col, s_out), var_out) in data[..total]
            .chunks_exact(ntime)
            .zip(s_values.iter_mut())
            .zip(var_values.iter_mut())
        {
            let (s, v, _) = correlated_grouped_stats_series(col, period, &mut sc);
            *s_out = s;
            *var_out = v;
        }
    }
    Ok(common_denom)
}

/// Compute partial Mann-Kendall `S`, variance, and response Kendall tau for paired
/// Fortran-order `response(ntime, nseries)` and `covariate(ntime, nseries)` batches.
pub fn partial_stats_batch(
    response: &[f64],
    covariate: &[f64],
    ntime: usize,
    nseries: usize,
    s_values: &mut [f64],
    var_values: &mut [f64],
    tau_values: &mut [f64],
) -> Result<(), MannKendallError> {
    let total = validate_paired_batch(
        response,
        covariate,
        ntime,
        nseries,
        &[s_values, var_values, tau_values],
    )?;
    if nseries == 0 {
        return Ok(());
    }
    if ntime < 3 {
        s_values.fill(0.0);
        var_values.fill(0.0);
        tau_values.fill(0.0);
        return Ok(());
    }

    let work_est = nseries
        .saturating_mul(ntime)
        .saturating_mul(ntime.max(2).ilog2() as usize);

    if should_parallelize(nseries, work_est) {
        let chunk_cols = coarse_chunk_cols(nseries);
        response[..total]
            .par_chunks(ntime * chunk_cols)
            .zip(covariate[..total].par_chunks(ntime * chunk_cols))
            .zip(s_values.par_chunks_mut(chunk_cols))
            .zip(var_values.par_chunks_mut(chunk_cols))
            .zip(tau_values.par_chunks_mut(chunk_cols))
            .for_each_init(
                || PartialScratch::new(ntime),
                |sc, ((((rx_ch, ry_ch), s_ch), v_ch), t_ch)| {
                    for ((((rx, ry), s_out), var_out), tau_out) in rx_ch
                        .chunks_exact(ntime)
                        .zip(ry_ch.chunks_exact(ntime))
                        .zip(s_ch.iter_mut())
                        .zip(v_ch.iter_mut())
                        .zip(t_ch.iter_mut())
                    {
                        let (s, v, tau) = partial_stats_series(rx, ry, sc);
                        *s_out = s;
                        *var_out = v;
                        *tau_out = tau;
                    }
                },
            );
    } else {
        let mut sc = PartialScratch::new(ntime);
        for ((((rx, ry), s_out), var_out), tau_out) in response[..total]
            .chunks_exact(ntime)
            .zip(covariate[..total].chunks_exact(ntime))
            .zip(s_values.iter_mut())
            .zip(var_values.iter_mut())
            .zip(tau_values.iter_mut())
        {
            let (s, v, tau) = partial_stats_series(rx, ry, &mut sc);
            *s_out = s;
            *var_out = v;
            *tau_out = tau;
        }
    }
    Ok(())
}

/// Compute partial Mann-Kendall `S`, variance, response Kendall tau, and exact response
/// Sen slopes for paired Fortran-order `response(ntime, nseries)` and `covariate(ntime, nseries)`.
pub fn partial_stats_sen_batch(
    response: &[f64],
    covariate: &[f64],
    ntime: usize,
    nseries: usize,
    s_values: &mut [f64],
    var_values: &mut [f64],
    tau_values: &mut [f64],
    slopes: &mut [f64],
) -> Result<(), MannKendallError> {
    let total = validate_paired_batch(
        response,
        covariate,
        ntime,
        nseries,
        &[s_values, var_values, tau_values, slopes],
    )?;
    if nseries == 0 {
        return Ok(());
    }
    if ntime < 2 {
        s_values.fill(0.0);
        var_values.fill(0.0);
        tau_values.fill(0.0);
        slopes.fill(f64::NAN);
        return Ok(());
    }

    let inv_lag = build_inv_lag(ntime);
    let work_est = nseries.saturating_mul(ntime).saturating_mul(ntime.min(512)) / 2;

    let run_col = |rx: &[f64],
                   ry: &[f64],
                   s_out: &mut f64,
                   var_out: &mut f64,
                   tau_out: &mut f64,
                   slope_out: &mut f64,
                   sc: &mut PartialScratch| {
        let (s, v, tau) = partial_stats_series(rx, ry, sc);
        *s_out = s;
        *var_out = v;
        *tau_out = tau;
        *slope_out = sen_slope_fast(rx, &inv_lag, &mut sc.sen);
    };

    if should_parallelize(nseries, work_est) {
        let chunk_cols = coarse_chunk_cols(nseries);
        response[..total]
            .par_chunks(ntime * chunk_cols)
            .zip(covariate[..total].par_chunks(ntime * chunk_cols))
            .zip(s_values.par_chunks_mut(chunk_cols))
            .zip(var_values.par_chunks_mut(chunk_cols))
            .zip(tau_values.par_chunks_mut(chunk_cols))
            .zip(slopes.par_chunks_mut(chunk_cols))
            .for_each_init(
                || PartialScratch::new(ntime),
                |sc, (((((rx_ch, ry_ch), s_ch), v_ch), t_ch), sl_ch)| {
                    for (((((rx, ry), s_out), var_out), tau_out), slope_out) in rx_ch
                        .chunks_exact(ntime)
                        .zip(ry_ch.chunks_exact(ntime))
                        .zip(s_ch.iter_mut())
                        .zip(v_ch.iter_mut())
                        .zip(t_ch.iter_mut())
                        .zip(sl_ch.iter_mut())
                    {
                        run_col(rx, ry, s_out, var_out, tau_out, slope_out, sc);
                    }
                },
            );
    } else {
        let mut sc = PartialScratch::new(ntime);
        for (((((rx, ry), s_out), var_out), tau_out), slope_out) in response[..total]
            .chunks_exact(ntime)
            .zip(covariate[..total].chunks_exact(ntime))
            .zip(s_values.iter_mut())
            .zip(var_values.iter_mut())
            .zip(tau_values.iter_mut())
            .zip(slopes.iter_mut())
        {
            run_col(rx, ry, s_out, var_out, tau_out, slope_out, &mut sc);
        }
    }
    Ok(())
}

#[inline]
fn compute_s_slope_base_var(
    col: &[f64],
    inv_lag: &[f64],
    nslopes: usize,
    sc: &mut MkWorkScratch,
) -> (f64, f64, f64) {
    if nslopes <= DIRECT_SLOPE_COUNT_THRESHOLD || col.iter().any(|v| !v.is_finite()) {
        sc.sen.ensure_direct(nslopes);
        let (s, sl) = s_and_sen_slope_direct(col, inv_lag, &mut sc.sen.slope_work);
        let bv = compute_base_variance(col, &mut sc.sorted);
        (s, sl, bv)
    } else {
        let (s, bv) = compute_s_and_base_var(col, &mut sc.sorted, &mut sc.sort_tmp);
        let sl = sen_slope_fast(col, inv_lag, &mut sc.sen);
        (s, sl, bv)
    }
}

fn run_score_var_sen_with_var<F>(
    data: &[f64],
    ntime: usize,
    nseries: usize,
    var_under_2: f64,
    s_values: &mut [f64],
    var_values: &mut [f64],
    slopes: &mut [f64],
    var_fn: F,
) -> Result<(), MannKendallError>
where
    F: Fn(&[f64], f64, f64, &mut MkWorkScratch) -> f64 + Sync,
{
    let total = validate_single_batch(data, ntime, nseries, &[s_values, var_values, slopes])?;
    if nseries == 0 {
        return Ok(());
    }
    if ntime < 2 {
        s_values.fill(0.0);
        var_values.fill(var_under_2);
        slopes.fill(f64::NAN);
        return Ok(());
    }

    let inv_lag = build_inv_lag(ntime);
    let nslopes = ntime * (ntime - 1) / 2;
    let work_est = nseries.saturating_mul(ntime).saturating_mul(ntime.min(512)) / 2;

    if should_parallelize(nseries, work_est) {
        let chunk_cols = coarse_chunk_cols(nseries);
        data[..total]
            .par_chunks(ntime * chunk_cols)
            .zip(s_values.par_chunks_mut(chunk_cols))
            .zip(var_values.par_chunks_mut(chunk_cols))
            .zip(slopes.par_chunks_mut(chunk_cols))
            .for_each_init(
                || MkWorkScratch::new(ntime),
                |sc, (((d_ch, s_ch), v_ch), sl_ch)| {
                    for (((col, s_out), var_out), slope_out) in d_ch
                        .chunks_exact(ntime)
                        .zip(s_ch.iter_mut())
                        .zip(v_ch.iter_mut())
                        .zip(sl_ch.iter_mut())
                    {
                        let (s, slope, base_var) =
                            compute_s_slope_base_var(col, &inv_lag, nslopes, sc);
                        *s_out = s;
                        *slope_out = slope;
                        *var_out = var_fn(col, base_var, slope, sc);
                    }
                },
            );
    } else {
        let mut sc = MkWorkScratch::new(ntime);
        for (((col, s_out), var_out), slope_out) in data[..total]
            .chunks_exact(ntime)
            .zip(s_values.iter_mut())
            .zip(var_values.iter_mut())
            .zip(slopes.iter_mut())
        {
            let (s, slope, base_var) = compute_s_slope_base_var(col, &inv_lag, nslopes, &mut sc);
            *s_out = s;
            *slope_out = slope;
            *var_out = var_fn(col, base_var, slope, &mut sc);
        }
    }
    Ok(())
}

/// Compute Mann-Kendall `S`, variance, and exact Sen slope in one pass for a Fortran-order
/// `data(ntime, nseries)` batch.
pub fn mk_score_var_sen_batch(
    data: &[f64],
    ntime: usize,
    nseries: usize,
    modified: bool,
    s_values: &mut [f64],
    var_values: &mut [f64],
    slopes: &mut [f64],
) -> Result<(), MannKendallError> {
    run_score_var_sen_with_var(
        data,
        ntime,
        nseries,
        0.0,
        s_values,
        var_values,
        slopes,
        |col, base_var, slope, sc| {
            if modified {
                modified_variance_with_slope_lag(
                    col,
                    base_var,
                    slope,
                    (ntime - 1) as i32,
                    &mut sc.centered,
                    &mut sc.detrended,
                )
            } else {
                base_var
            }
        },
    )
}

/// Compute lag-limited Yue-Wang Mann-Kendall `S`, modified variance, and exact Sen slope
/// for a Fortran-order `data(ntime, nseries)` batch.
pub fn mk_yue_wang_score_var_sen_batch(
    data: &[f64],
    ntime: usize,
    nseries: usize,
    lag: i32,
    s_values: &mut [f64],
    var_values: &mut [f64],
    slopes: &mut [f64],
) -> Result<(), MannKendallError> {
    run_score_var_sen_with_var(
        data,
        ntime,
        nseries,
        if lag <= 0 { 0.0 } else { f64::NAN },
        s_values,
        var_values,
        slopes,
        |col, base_var, slope, sc| {
            modified_variance_with_slope_lag(
                col,
                base_var,
                slope,
                lag,
                &mut sc.centered,
                &mut sc.detrended,
            )
        },
    )
}

/// Compute Hamed-Rao Mann-Kendall `S`, rank-autocorrelation modified variance, and exact Sen
/// slope for a Fortran-order `data(ntime, nseries)` batch.
pub fn mk_hamed_rao_score_var_sen_batch(
    data: &[f64],
    ntime: usize,
    nseries: usize,
    interval: f64,
    lag: i32,
    s_values: &mut [f64],
    var_values: &mut [f64],
    slopes: &mut [f64],
) -> Result<(), MannKendallError> {
    run_score_var_sen_with_var(
        data,
        ntime,
        nseries,
        0.0,
        s_values,
        var_values,
        slopes,
        |col, base_var, slope, sc| {
            hamed_rao_variance_with_slope_lag(
                col,
                base_var,
                slope,
                interval,
                lag,
                &mut sc.indices,
                &mut sc.ranks,
                &mut sc.centered,
            )
        },
    )
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn brute_force_s(y: &[f64]) -> f64 {
        let mut s = 0.0_f64;
        for i in 0..y.len().saturating_sub(1) {
            for j in i + 1..y.len() {
                if y[j] > y[i] {
                    s += 1.0;
                } else if y[j] < y[i] {
                    s -= 1.0;
                }
            }
        }
        s
    }

    fn brute_force_sen_slope(y: &[f64]) -> f64 {
        let n = y.len();
        if n < 2 {
            return f64::NAN;
        }
        let mut slopes = Vec::with_capacity(n * (n - 1) / 2);
        for lag in 1..n {
            let factor = 1.0 / (lag as f64);
            for i in 0..(n - lag) {
                slopes.push((y[i + lag] - y[i]) * factor);
            }
        }
        slopes.sort_by(f64::total_cmp);
        let m = slopes.len();
        if m % 2 == 0 {
            0.5 * (slopes[m / 2 - 1] + slopes[m / 2])
        } else {
            slopes[m / 2]
        }
    }

    fn brute_force_grouped_sen_slope(y: &[f64], period: usize) -> f64 {
        let mut slopes = Vec::new();
        for g in 0..period.min(y.len()) {
            let cnt = 1 + (y.len() - 1 - g) / period;
            for lag in 1..cnt {
                let factor = 1.0 / (lag as f64);
                for i in 0..(cnt - lag) {
                    slopes.push((y[g + (i + lag) * period] - y[g + i * period]) * factor);
                }
            }
        }
        if slopes.is_empty() {
            return f64::NAN;
        }
        slopes.sort_by(f64::total_cmp);
        let m = slopes.len();
        if m % 2 == 0 {
            0.5 * (slopes[m / 2 - 1] + slopes[m / 2])
        } else {
            slopes[m / 2]
        }
    }

    fn make_pseudo_random(n: usize, seed: u64) -> Vec<f64> {
        let mut st = seed;
        (0..n)
            .map(|i| {
                let bits = splitmix64(&mut st);
                let unit = ((bits >> 11) as f64) / ((1u64 << 53) as f64);
                (unit - 0.5) * 10.0 + 0.015 * (i as f64)
            })
            .collect()
    }

    #[test]
    fn fast_s_and_base_var_match_quadratic_with_ties_and_neg_zero() {
        let cases = [
            vec![],
            vec![42.0],
            vec![1.0, 2.0],
            vec![5.0, 5.0, 5.0, 5.0],
            vec![-0.0, 0.0, -0.0, 1.0, 1.0, -2.0],
            vec![1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 5.0, 5.0],
            vec![1.0, 3.0, 2.0, 4.0, 3.0, 5.0, 4.0, 6.0, 5.0, 7.0],
            make_pseudo_random(137, 0x1234_5678_9abc_def0),
            make_pseudo_random(600, 0xfedc_ba98_7654_3210),
        ];

        for y in &cases {
            let n = y.len();
            let mut work = vec![0.0; n];
            let mut scratch = vec![0.0; n];
            let (s, var_s) = compute_s_and_base_var(y, &mut work, &mut scratch);
            let s_ref = brute_force_s(y);
            assert_eq!(s, s_ref, "S mismatch for len={n}");

            let mut sorted = y.clone();
            sorted.sort_by(f64::total_cmp);
            let var_ref = base_variance_from_sorted(&sorted);
            assert!((var_s - var_ref).abs() <= 1e-13);
        }
    }

    #[test]
    fn knight_k_stat_matches_quadratic_with_joint_and_separate_ties() {
        let pairs = [
            (vec![1.0, 1.0, 2.0], vec![2.0, 1.0, 1.0]),
            (vec![1.0, 1.0, 2.0], vec![1.0, 1.0, 2.0]),
            (vec![1.0, 1.0, 2.0, 2.0], vec![2.0, 2.0, 1.0, 1.0]),
            (
                make_pseudo_random(95, 11),
                make_pseudo_random(95, 22)
                    .into_iter()
                    .map(|v| (v * 3.0).round() / 3.0)
                    .collect(),
            ),
            (make_pseudo_random(250, 33), make_pseudo_random(250, 44)),
        ];

        for (l, r) in &pairs {
            let n = l.len();
            let mut indices = vec![0usize; n];
            let mut r_sorted = vec![0.0; n];
            let mut r_scratch = vec![0.0; n];
            let k_fast = compute_k_stat(l, r, &mut indices, &mut r_sorted, &mut r_scratch);
            let k_ref = compute_k_stat_quadratic(l, r);
            assert_eq!(k_fast, k_ref, "K mismatch for n={n}");
        }
    }

    #[test]
    fn fast_o_n_log2_n_sen_slope_matches_brute_force() {
        // Test across the DIRECT_SLOPE_COUNT_THRESHOLD boundary (n = 385, 450, 600, 750)
        // including heavy ties, odd/even N, large offsets, tiny scales, and constant series.
        let mut cases: Vec<Vec<f64>> = vec![
            make_pseudo_random(385, 101), // even N = 385*384/2 = 73,920
            make_pseudo_random(401, 202), // odd N? 401*400/2 = 80,200 (even); 402 -> 402*401/2 = 80,601 (odd)
            make_pseudo_random(402, 303),
            make_pseudo_random(550, 404)
                .into_iter()
                .map(|v| 1.0e9 + v * 1.0e-4)
                .collect(),
            make_pseudo_random(512, 505)
                .into_iter()
                .map(|v| (v * 2.0).round() / 3.0)
                .collect(),
            vec![7.25; 420],
            (0..450).map(|i| -0.75 * (i as f64)).collect(),
        ];
        // Also test strongly skewed data with outliers
        let mut skewed = make_pseudo_random(410, 606);
        skewed[0] = -1.0e5;
        skewed[409] = 1.0e5;
        cases.push(skewed);

        for y in &cases {
            let inv_lag = build_inv_lag(y.len());
            let mut sc = SenScratch::default();
            let got = sen_slope_fast(y, &inv_lag, &mut sc);
            let expected = brute_force_sen_slope(y);
            assert!(
                (got - expected).abs() <= 1e-13 * (1.0 + expected.abs()),
                "Sen slope mismatch for n={}: got={got}, expected={expected}",
                y.len()
            );
        }
    }

    #[test]
    fn fast_grouped_sen_slope_matches_brute_force() {
        // Trigger fast path when nslopes > 73,728: e.g., n = 800, period = 2 -> ~160k slopes
        let y_big = make_pseudo_random(800, 707);
        let y_small = vec![1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 3.5, 5.0, 4.5, 6.0, 5.5, 7.0];
        for (y, period) in [(&y_small, 3), (&y_big, 2), (&y_big, 4)] {
            let max_g = 1 + (y.len() - 1) / period;
            let inv_lag = build_inv_lag(max_g);
            let mut sc = SenScratch::default();
            let got = grouped_sen_slope_series(y, period as i32, &inv_lag, &mut sc);
            let expected = brute_force_grouped_sen_slope(y, period);
            assert!(
                (got - expected).abs() <= 1e-13 * (1.0 + expected.abs()),
                "Grouped Sen mismatch (n={}, period={}): got={got}, expected={expected}",
                y.len(),
                period
            );
        }
    }

    #[test]
    fn batch_entry_points_and_edge_cases() {
        // Empty nseries == 0
        mk_score_var_batch(&[], 10, 0, false, &mut [], &mut []).unwrap();
        sen_slope_batch(&[], 10, 0, &mut []).unwrap();
        grouped_sen_slope_batch(&[], 10, 0, 4, &mut []).unwrap();
        let d0 = grouped_correlated_stats_batch(&[], 10, 0, 4, &mut [], &mut []).unwrap();
        assert_eq!(d0, 0.0);
        partial_stats_batch(&[], &[], 10, 0, &mut [], &mut [], &mut []).unwrap();
        partial_stats_sen_batch(&[], &[], 10, 0, &mut [], &mut [], &mut [], &mut []).unwrap();
        mk_score_var_sen_batch(&[], 10, 0, false, &mut [], &mut [], &mut []).unwrap();
        mk_yue_wang_score_var_sen_batch(&[], 10, 0, 2, &mut [], &mut [], &mut []).unwrap();
        mk_hamed_rao_score_var_sen_batch(&[], 10, 0, 0.5, 2, &mut [], &mut [], &mut []).unwrap();

        // ntime = 1 edge cases
        let data1 = [3.0, 4.0];
        let mut s = [0.0; 2];
        let mut v = [0.0; 2];
        let mut sl = [0.0; 2];
        mk_yue_wang_score_var_sen_batch(&data1, 1, 2, 0, &mut s, &mut v, &mut sl).unwrap();
        assert_eq!(v, [0.0, 0.0]);
        assert!(sl.iter().all(|x| x.is_nan()));
        mk_yue_wang_score_var_sen_batch(&data1, 1, 2, 1, &mut s, &mut v, &mut sl).unwrap();
        assert!(v.iter().all(|x| x.is_nan()));

        // Known SciPy parity series: [1, 1, 2, 3, 5, 8] + constant column [2, 2, 2, 2, 2, 2]
        let data = [1.0, 1.0, 2.0, 3.0, 5.0, 8.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0];
        mk_score_var_sen_batch(&data, 6, 2, false, &mut s, &mut v, &mut sl).unwrap();
        assert_eq!(s, [14.0, 0.0]);
        assert!((v[0] - (6.0 * 5.0 * 17.0 - 2.0 * 1.0 * 9.0) / 18.0).abs() <= 1e-13);
        assert_eq!(v[1], 0.0);
        assert!((sl[0] - (4.0 / 3.0)).abs() <= 1e-13);
        assert_eq!(sl[1], 0.0);

        // Yue-Wang on linear trend gives zero detrended variance -> NaN var_s
        let linear = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let mut s1 = [0.0; 1];
        let mut v1 = [0.0; 1];
        let mut sl1 = [0.0; 1];
        mk_yue_wang_score_var_sen_batch(&linear, 6, 1, 2, &mut s1, &mut v1, &mut sl1).unwrap();
        assert_eq!(s1[0], 15.0);
        assert!((sl1[0] - 1.0).abs() <= 1e-13);
        assert!(v1[0].is_nan());

        // Hamed-Rao on known series
        let y_hr = [1.0, 3.0, 2.0, 4.0, 3.0, 5.0, 4.0, 6.0, 5.0, 7.0];
        mk_hamed_rao_score_var_sen_batch(&y_hr, 10, 1, 0.619795, 9, &mut s1, &mut v1, &mut sl1)
            .unwrap();
        assert_eq!(s1[0], 34.0);
        assert!(v1[0].is_finite() && v1[0] > 0.0);

        // Grouped correlated stats
        let y_grp = [1.0, 2.0, 2.0, 4.0, 3.0, 6.0, 4.0, 8.0];
        let mut sg = [0.0; 1];
        let mut vg = [0.0; 1];
        let denom = grouped_correlated_stats_batch(&y_grp, 8, 1, 2, &mut sg, &mut vg).unwrap();
        assert_eq!(sg[0], 12.0);
        assert_eq!(denom, 12.0);
        assert!(vg[0] > 0.0);

        // Partial stats + sen slope (including n=2 boundary)
        let resp2 = [1.0, 3.0];
        let cov2 = [2.0, 4.0];
        let mut sp = [0.0; 1];
        let mut vp = [0.0; 1];
        let mut tp = [0.0; 1];
        let mut slp = [0.0; 1];
        partial_stats_batch(&resp2, &cov2, 2, 1, &mut sp, &mut vp, &mut tp).unwrap();
        assert_eq!((sp[0], vp[0], tp[0]), (0.0, 0.0, 0.0));
        partial_stats_sen_batch(&resp2, &cov2, 2, 1, &mut sp, &mut vp, &mut tp, &mut slp).unwrap();
        assert_eq!(sp[0], 0.0);
        assert_eq!(vp[0], 0.0);
        assert_eq!(tp[0], 1.0);
        assert_eq!(slp[0], 2.0);

        // Parallel batch path (exercise rayon chunks across >16k work)
        let ntime = 60;
        let nseries = 400;
        let big: Vec<f64> = (0..nseries)
            .flat_map(|c| make_pseudo_random(ntime, 1000 + c as u64))
            .collect();
        let mut s_par = vec![0.0; nseries];
        let mut v_par = vec![0.0; nseries];
        let mut sl_par = vec![0.0; nseries];
        mk_score_var_sen_batch(&big, ntime, nseries, true, &mut s_par, &mut v_par, &mut sl_par)
            .unwrap();
        assert!((s_par[0] - brute_force_s(&big[..ntime])).abs() <= 1e-13);
        assert!((sl_par[0] - brute_force_sen_slope(&big[..ntime])).abs() <= 1e-13);

        // Validation error checks
        assert_eq!(
            mk_score_var_batch(&data, 6, 3, false, &mut s, &mut v),
            Err(MannKendallError::InputLengthMismatch)
        );
        assert_eq!(
            partial_stats_batch(&data, &data1, 6, 2, &mut s, &mut v, &mut sl),
            Err(MannKendallError::PairedShapeMismatch)
        );
    }
}
