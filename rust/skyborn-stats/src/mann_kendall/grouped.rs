//! Regional, multivariate, and correlated multivariate Mann-Kendall kernels.

use super::autocorr::MkWorkScratch;
use super::score::{
    compute_k_stat_presorted, compute_k_stat_quadratic, compute_s_and_base_var,
    compute_s_ranks_and_ties,
};
use super::slope::{
    grouped_sen_slope_series, linregress_uniform_x, linregress_xy, median_copy,
    median_from_slope_buf, population_std,
};
use super::{dot_product, normal_two_tailed_p, z_from_s_var};

pub(super) struct GroupedCorrScratch {
    group_work: Vec<f64>,
    rank_work: Vec<f64>,
    tie_pairs: Vec<i64>,
    sorted_indices: Vec<usize>,
    idx_tmp: Vec<usize>,
    idx_work: Vec<usize>,
    r_sorted: Vec<f64>,
    r_scratch: Vec<f64>,
}

impl GroupedCorrScratch {
    pub(super) fn new(ncycles: usize, period: usize) -> Self {
        let total = ncycles * period;
        Self {
            group_work: vec![0.0; total],
            rank_work: vec![0.0; total],
            tie_pairs: vec![0; period],
            sorted_indices: vec![0; total],
            idx_tmp: vec![0; ncycles],
            idx_work: vec![0; ncycles],
            r_sorted: vec![0.0; ncycles],
            r_scratch: vec![0.0; ncycles],
        }
    }

    fn ensure(&mut self, ncycles: usize, period: usize) {
        let total = ncycles * period;
        if self.group_work.len() < total {
            self.group_work.resize(total, 0.0);
            self.rank_work.resize(total, 0.0);
            self.sorted_indices.resize(total, 0);
        }
        if self.tie_pairs.len() < period {
            self.tie_pairs.resize(period, 0);
        }
        if self.idx_tmp.len() < ncycles {
            self.idx_tmp.resize(ncycles, 0);
            self.idx_work.resize(ncycles, 0);
            self.r_sorted.resize(ncycles, 0.0);
            self.r_scratch.resize(ncycles, 0.0);
        }
    }
}

pub(super) fn correlated_grouped_stats_series(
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
    sc.ensure(ncycles, p);

    for gi in 0..p {
        let base = gi * ncycles;
        for c in 0..ncycles {
            sc.group_work[base + c] = y[gi + c * p];
        }
    }

    let mut s_value = 0.0_f64;
    let mut denom = 0.0_f64;
    let ni = ncycles as i64;
    let total_pairs_i64 = ni * ni.saturating_sub(1) / 2;
    let pair_denom = total_pairs_i64 as f64;

    // Single stable index-sort per group extracts S, tie_pairs, average ranks, and sorted order!
    for gi in 0..p {
        let base = gi * ncycles;
        let grp = &sc.group_work[base..base + ncycles];
        let (s_g, tp_g) = compute_s_ranks_and_ties(
            grp,
            &mut sc.sorted_indices[base..base + ncycles],
            &mut sc.idx_tmp[..ncycles],
            &mut sc.rank_work[base..base + ncycles],
        );
        sc.tie_pairs[gi] = tp_g;
        if ncycles > 1 {
            s_value += s_g;
            denom += pair_denom;
        }
    }

    let mut var_s = 0.0_f64;
    let n_real = ncycles as f64;
    let n_np1_sq = n_real * (n_real + 1.0) * (n_real + 1.0);

    for gi in 0..p {
        let bi = gi * ncycles;
        let grp_i = &sc.group_work[bi..bi + ncycles];
        let rank_i = &sc.rank_work[bi..bi + ncycles];
        let idx_i = &sc.sorted_indices[bi..bi + ncycles];

        // Analytical diagonal: K(grp_i, grp_i) = n*(n-1)/2 - tie_pairs_i (0 extra work!).
        let k_ii = if grp_i.iter().any(|v| v.is_nan()) {
            compute_k_stat_quadratic(grp_i, grp_i)
        } else {
            (total_pairs_i64 - sc.tie_pairs[gi]) as f64
        };
        let rank_sum_ii = dot_product(rank_i, rank_i);
        let gamma_ii = (k_ii + 4.0 * rank_sum_ii - n_np1_sq) / 3.0;
        var_s += gamma_ii;

        for gj in 0..gi {
            let bj = gj * ncycles;
            let grp_j = &sc.group_work[bj..bj + ncycles];
            let rank_j = &sc.rank_work[bj..bj + ncycles];

            let k_ij = compute_k_stat_presorted(
                grp_i,
                grp_j,
                idx_i,
                &mut sc.idx_work[..ncycles],
                &mut sc.r_sorted[..ncycles],
                &mut sc.r_scratch[..ncycles],
            );
            let rank_sum_ij = dot_product(rank_i, rank_j);
            let gamma_ij = (k_ij + 4.0 * rank_sum_ij - n_np1_sq) / 3.0;
            var_s += 2.0 * gamma_ij;
        }
    }

    (s_value, var_s, denom)
}

pub(super) struct GroupedV2Scratch {
    mk: MkWorkScratch,
    grouped_corr: GroupedCorrScratch,
    pub(super) tile_buf: Vec<f64>,
    group_y: Vec<f64>,
    group_t: Vec<f64>,
    clean_rows: Vec<f64>,
    flat_y: Vec<f64>,
    flat_x: Vec<f64>,
    slopes_tmp: Vec<f64>,
    ws: Vec<f64>,
}

impl GroupedV2Scratch {
    pub(super) fn new(ntime: usize, ngroups: usize) -> Self {
        let total = ntime * ngroups;
        Self {
            mk: MkWorkScratch::new(ntime),
            grouped_corr: GroupedCorrScratch::new(ntime.max(1), ngroups.max(1)),
            tile_buf: Vec::new(),
            group_y: Vec::with_capacity(ntime),
            group_t: Vec::with_capacity(ntime),
            clean_rows: Vec::with_capacity(total),
            flat_y: Vec::with_capacity(total),
            flat_x: Vec::with_capacity(total),
            slopes_tmp: Vec::new(),
            ws: vec![0.0; total],
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn eval_grouped_v2_series(
    interleaved: &[f64],
    ntime: usize,
    ngroups: usize,
    test_kind: i32,
    method_kind: i32,
    z_crit: f64,
    inv_lag: &[f64],
    sc: &mut GroupedV2Scratch,
) -> (f64, bool, f64, f64, f64, f64) {
    let total = ntime * ngroups;
    let gf = ngroups as f64;
    sc.flat_y.clear();
    sc.flat_x.clear();
    for (idx, &v) in interleaved[..total].iter().enumerate() {
        if v.is_finite() {
            sc.flat_y.push(v);
            sc.flat_x.push((idx as f64) / gf);
        }
    }
    let n_finite = sc.flat_y.len();
    if n_finite < 3 {
        return (f64::NAN, false, f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }
    let is_clean = n_finite == total;

    let (slope, std_error) = if method_kind == 0 {
        let sl = if is_clean {
            grouped_sen_slope_series(
                &interleaved[..total],
                ngroups as i32,
                inv_lag,
                &mut sc.mk.sen,
            )
        } else {
            sc.slopes_tmp.clear();
            for g in 0..ngroups {
                sc.group_y.clear();
                sc.group_t.clear();
                for t in 0..ntime {
                    let v = interleaved[t * ngroups + g];
                    if v.is_finite() {
                        sc.group_y.push(v);
                        sc.group_t.push(t as f64);
                    }
                }
                let ng = sc.group_y.len();
                for i in 0..ng.saturating_sub(1) {
                    let yi = sc.group_y[i];
                    let ti = sc.group_t[i];
                    for j in i + 1..ng {
                        sc.slopes_tmp
                            .push((sc.group_y[j] - yi) / (sc.group_t[j] - ti));
                    }
                }
            }
            if sc.slopes_tmp.is_empty() {
                f64::NAN
            } else {
                let all_fin = sc.slopes_tmp.iter().all(|v| v.is_finite());
                median_from_slope_buf(&mut sc.slopes_tmp, all_fin)
            }
        };
        let med_y = median_copy(&sc.flat_y, &mut sc.slopes_tmp);
        let med_x_scaled = if is_clean {
            0.5 * ((total - 1) as f64) / gf
        } else {
            // `flat_x` already stores `flat_idx / ngroups`.
            median_copy(&sc.flat_x, &mut sc.slopes_tmp)
        };
        let intercept = med_y - med_x_scaled * sl;
        for i in 0..n_finite {
            sc.ws[i] = sc.flat_y[i] - (sc.flat_x[i] * sl + intercept);
        }
        let se = population_std(&sc.ws[..n_finite]) / (n_finite as f64).sqrt();
        (sl, se)
    } else if is_clean {
        let scale = 1.0 / gf;
        let (sl, _, se) = linregress_uniform_x(&interleaved[..total], scale, scale);
        (sl, se)
    } else {
        let (sl, _, se) = linregress_xy(&sc.flat_x, &sc.flat_y, 1.0);
        (sl, se)
    };

    let (s_total, var_total, denom, continuity) = if test_kind == 0 {
        let mut s_sum = 0.0_f64;
        let mut v_sum = 0.0_f64;
        let mut d_sum = 0.0_f64;
        for g in 0..ngroups {
            sc.group_y.clear();
            for t in 0..ntime {
                let v = interleaved[t * ngroups + g];
                if v.is_finite() {
                    sc.group_y.push(v);
                }
            }
            let ng = sc.group_y.len();
            if ng == 0 {
                continue;
            }
            sc.mk.ensure_len(ng);
            let (sg, vg) = compute_s_and_base_var(
                &sc.group_y,
                &mut sc.mk.sorted[..ng],
                &mut sc.mk.sort_tmp[..ng],
            );
            s_sum += sg;
            v_sum += vg;
            d_sum += 0.5 * (ng as f64) * ((ng - 1) as f64);
        }
        (s_sum, v_sum, d_sum, true)
    } else {
        sc.clean_rows.clear();
        if is_clean {
            let (s_val, v_val, d_val) = correlated_grouped_stats_series(
                &interleaved[..total],
                ngroups as i32,
                &mut sc.grouped_corr,
            );
            (s_val, v_val, d_val, false)
        } else {
            for t in 0..ntime {
                let row = &interleaved[t * ngroups..(t + 1) * ngroups];
                if !row.iter().any(|v| v.is_nan()) {
                    sc.clean_rows.extend_from_slice(row);
                }
            }
            if sc.clean_rows.is_empty() {
                (0.0, 0.0, 0.0, false)
            } else {
                let (s_val, v_val, d_val) = correlated_grouped_stats_series(
                    &sc.clean_rows,
                    ngroups as i32,
                    &mut sc.grouped_corr,
                );
                (s_val, v_val, d_val, false)
            }
        }
    };

    let z = z_from_s_var(s_total, var_total, continuity);
    let p = normal_two_tailed_p(z);
    let h = z.abs() > z_crit;
    let tau = if denom != 0.0 {
        s_total / denom
    } else {
        f64::NAN
    };
    (slope, h, p, z, tau, std_error)
}
