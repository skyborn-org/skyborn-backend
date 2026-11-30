//! Low-level `O(n log n)` Kendall `S` score, tie correction, base variance,
//! average ranks, and Knight `K` statistic primitives.

use super::cmp_no_nan;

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
pub(super) fn tie_stats_from_sorted(sorted: &[f64]) -> (i64, f64) {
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
pub(super) fn base_variance_from_sorted(sorted: &[f64]) -> f64 {
    let n = sorted.len();
    if n <= 1 {
        return 0.0;
    }
    let (_, tie_term) = tie_stats_from_sorted(sorted);
    let nf = n as f64;
    (nf * (nf - 1.0) * (2.0 * nf + 5.0) - tie_term) / 18.0
}

#[inline]
pub(super) fn variance_without_ties(n: usize) -> f64 {
    let nf = n as f64;
    nf * (nf - 1.0) * (2.0 * nf + 5.0) / 18.0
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

pub(super) fn compute_s_and_base_var(
    y: &[f64],
    sorted_work: &mut [f64],
    scratch: &mut [f64],
) -> (f64, f64) {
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

fn merge_sort_idx_by_val_inv(values: &[f64], idx: &mut [usize], tmp: &mut [usize]) -> i64 {
    let len = idx.len();
    if len <= 24 {
        let mut inv = 0i64;
        for i in 1..len {
            let key_idx = idx[i];
            let key_v = values[key_idx];
            let mut j = i;
            while j > 0 && values[idx[j - 1]] > key_v {
                idx[j] = idx[j - 1];
                j -= 1;
                inv += 1;
            }
            idx[j] = key_idx;
        }
        return inv;
    }
    let mid = len / 2;
    let mut inv = merge_sort_idx_by_val_inv(values, &mut idx[..mid], &mut tmp[..mid])
        + merge_sort_idx_by_val_inv(values, &mut idx[mid..], &mut tmp[mid..]);
    let (left, right) = idx.split_at(mid);
    let mut i = 0;
    let mut j = 0;
    let mut k = 0;
    while i < left.len() && j < right.len() {
        if values[left[i]] <= values[right[j]] {
            tmp[k] = left[i];
            i += 1;
        } else {
            tmp[k] = right[j];
            j += 1;
            inv += (left.len() - i) as i64;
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

pub(super) fn compute_average_ranks(values: &[f64], indices: &mut [usize], ranks: &mut [f64]) {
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

/// Compute `(S, tie_pairs, average_ranks)` in ONE stable index-sort pass.
/// Also leaves `indices[..n]` sorted ascending by `values`.
pub(super) fn compute_s_ranks_and_ties(
    values: &[f64],
    indices: &mut [usize],
    idx_tmp: &mut [usize],
    ranks: &mut [f64],
) -> (f64, i64) {
    let n = values.len();
    if n == 0 {
        return (0.0, 0);
    }
    if values.iter().any(|v| v.is_nan()) {
        let s = s_value_quadratic_fallback(values);
        compute_average_ranks(values, indices, ranks);
        return (s, 0);
    }

    for (pos, slot) in indices[..n].iter_mut().enumerate() {
        *slot = pos;
    }
    let inv = merge_sort_idx_by_val_inv(values, &mut indices[..n], &mut idx_tmp[..n]);

    let mut tie_pairs = 0i64;
    let mut run_start = 0usize;
    while run_start < n {
        let v = values[indices[run_start]];
        let mut run_end = run_start;
        while run_end + 1 < n && values[indices[run_end + 1]] == v {
            run_end += 1;
        }
        let run_len = run_end - run_start + 1;
        if run_len > 1 {
            let r = run_len as i64;
            tie_pairs += r * (r - 1) / 2;
        }
        let avg_rank = 0.5 * ((run_start + run_end + 2) as f64);
        for &orig_idx in &indices[run_start..=run_end] {
            ranks[orig_idx] = avg_rank;
        }
        run_start = run_end + 1;
    }

    let ni = n as i64;
    let total_pairs = ni * (ni - 1) / 2;
    let s = (total_pairs - tie_pairs - 2 * inv) as f64;
    (s, tie_pairs)
}

pub(super) fn compute_k_stat_quadratic(left: &[f64], right: &[f64]) -> f64 {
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

/// Compute `K(left, right)` reusing `left_sorted_indices` (already sorted ascending by `left`).
/// Only tie-runs in `left` need secondary sorting by `right`, avoiding a full `(left, right)` sort.
pub(super) fn compute_k_stat_presorted(
    left: &[f64],
    right: &[f64],
    left_sorted_indices: &[usize],
    idx_work: &mut [usize],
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

    idx_work[..n].copy_from_slice(&left_sorted_indices[..n]);

    let mut t_l = 0i64;
    let mut t_lr = 0i64;
    let mut run_start = 0usize;
    while run_start < n {
        let lv = left[idx_work[run_start]];
        let mut run_end = run_start;
        while run_end + 1 < n && left[idx_work[run_end + 1]] == lv {
            run_end += 1;
        }
        let run_len = run_end - run_start + 1;
        if run_len > 1 {
            let r = run_len as i64;
            t_l += r * (r - 1) / 2;
            idx_work[run_start..=run_end].sort_unstable_by(|&a, &b| cmp_no_nan(right[a], right[b]));
            let mut sub_start = run_start;
            while sub_start <= run_end {
                let rv = right[idx_work[sub_start]];
                let mut sub_end = sub_start;
                while sub_end + 1 <= run_end && right[idx_work[sub_end + 1]] == rv {
                    sub_end += 1;
                }
                let sr = (sub_end - sub_start + 1) as i64;
                if sr > 1 {
                    t_lr += sr * (sr - 1) / 2;
                }
                sub_start = sub_end + 1;
            }
        }
        run_start = run_end + 1;
    }

    for k in 0..n {
        r_sorted[k] = right[idx_work[k]];
    }
    let inv_r = merge_sort_inv(&mut r_sorted[..n], &mut r_scratch[..n]);
    let (t_r, _) = tie_stats_from_sorted(&r_sorted[..n]);

    let ni = n as i64;
    let total_pairs = ni * (ni - 1) / 2;
    (total_pairs - t_l - t_r + t_lr - 2 * inv_r) as f64
}

#[cfg(test)]
pub(super) fn compute_k_stat(
    left: &[f64],
    right: &[f64],
    indices: &mut [usize],
    r_sorted: &mut [f64],
    r_scratch: &mut [f64],
) -> f64 {
    let n = left.len();
    if n <= 32 || left.iter().any(|v| v.is_nan()) || right.iter().any(|v| v.is_nan()) {
        return compute_k_stat_quadratic(left, right);
    }
    for (pos, slot) in indices[..n].iter_mut().enumerate() {
        *slot = pos;
    }
    indices[..n].sort_unstable_by(|&a, &b| cmp_no_nan(left[a], left[b]));
    let left_sorted = indices[..n].to_vec();
    compute_k_stat_presorted(left, right, &left_sorted, indices, r_sorted, r_scratch)
}
