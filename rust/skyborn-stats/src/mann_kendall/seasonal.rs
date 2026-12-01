//! Seasonal and correlated seasonal Mann-Kendall per-series v2 kernels.

use super::batch::MkV2Scratch;
use super::grouped::correlated_grouped_stats_series;
use super::score::compute_s_and_base_var;
use super::slope::{
    grouped_sen_slope_series, linregress_uniform_x, linregress_xy, median_copy,
    median_from_slope_buf, population_std,
};
use super::{normal_two_tailed_p, z_from_s_var};

/// Evaluate standard seasonal Mann-Kendall (`test_kind == 5`) on a single series.
/// Preserves original `0..ntime` indices for intra-season pairing and `x_finite`.
pub(super) fn eval_seasonal_v2_series(
    raw_col: &[f64],
    y_clean: &[f64],
    is_clean: bool,
    method_kind: i32,
    z_crit: f64,
    period: usize,
    inv_lag: &[f64],
    sc: &mut MkV2Scratch,
) -> (f64, bool, f64, f64, f64, f64) {
    let ntime = raw_col.len();
    let n_valid = y_clean.len();
    let p_len = period;
    let pf = p_len as f64;
    let mut s_total = 0.0_f64;
    let mut var_total = 0.0_f64;
    let mut denom = 0.0_f64;

    for g in 0..p_len.min(ntime) {
        sc.season_y.clear();
        let mut idx = g;
        while idx < ntime {
            let v = raw_col[idx];
            if v.is_finite() {
                sc.season_y.push(v);
            }
            idx += p_len;
        }
        let ng = sc.season_y.len();
        if ng == 0 {
            continue;
        }
        sc.mk.ensure_len(ng);
        let (sg, vg) = compute_s_and_base_var(
            &sc.season_y,
            &mut sc.mk.sorted[..ng],
            &mut sc.mk.sort_tmp[..ng],
        );
        s_total += sg;
        var_total += vg;
        denom += 0.5 * (ng as f64) * ((ng - 1) as f64);
    }

    let (slope, std_error) = if method_kind == 0 {
        let sl = if is_clean {
            grouped_sen_slope_series(raw_col, p_len as i32, inv_lag, &mut sc.mk.sen)
        } else {
            sc.slopes_tmp.clear();
            for g in 0..p_len.min(ntime) {
                sc.season_y.clear();
                sc.season_t.clear();
                let mut cyc = 0usize;
                let mut idx = g;
                while idx < ntime {
                    let v = raw_col[idx];
                    if v.is_finite() {
                        sc.season_y.push(v);
                        sc.season_t.push(cyc as f64);
                    }
                    cyc += 1;
                    idx += p_len;
                }
                let ng = sc.season_y.len();
                for i in 0..ng.saturating_sub(1) {
                    let yi = sc.season_y[i];
                    let ti = sc.season_t[i];
                    for j in i + 1..ng {
                        sc.slopes_tmp
                            .push((sc.season_y[j] - yi) / (sc.season_t[j] - ti));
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
        let med_y = median_copy(y_clean, &mut sc.slopes_tmp);
        let med_x = if is_clean {
            0.5 * ((ntime - 1) as f64)
        } else {
            median_copy(&sc.clean_idx, &mut sc.slopes_tmp)
        };
        let intercept = med_y - (med_x / pf) * sl;
        for i in 0..n_valid {
            let xf = if is_clean {
                i as f64
            } else {
                sc.clean_idx[i]
            };
            sc.ws[i] = y_clean[i] - ((xf / pf) * sl + intercept);
        }
        let se = population_std(&sc.ws[..n_valid]) / (n_valid as f64).sqrt();
        (sl, se)
    } else if is_clean {
        let (sl, _, se) = linregress_uniform_x(raw_col, 1.0, 1.0);
        (sl, se)
    } else {
        let (sl, _, se) = linregress_xy(&sc.clean_idx, y_clean, pf);
        (sl, se)
    };

    let z = z_from_s_var(s_total, var_total, true);
    let p = normal_two_tailed_p(z);
    let h = z.abs() > z_crit;
    let tau = if denom != 0.0 {
        s_total / denom
    } else {
        f64::NAN
    };
    (slope, h, p, z, tau, std_error)
}

/// Evaluate correlated seasonal Mann-Kendall (`test_kind == 6`) on a single NaN-compressed series.
/// Drops any incomplete trailing cycle when computing `S`, `var_s`, and `tau`.
pub(super) fn eval_correlated_seasonal_v2_series(
    y: &[f64],
    is_clean: bool,
    method_kind: i32,
    z_crit: f64,
    period: usize,
    inv_lag: &[f64],
    sc: &mut MkV2Scratch,
) -> (f64, bool, f64, f64, f64, f64) {
    let n = y.len();
    let p_len = period;
    let pf = p_len as f64;
    let ncycles = n / p_len;
    let (s_total, var_total, denom) = if ncycles == 0 {
        (0.0, 0.0, 0.0)
    } else {
        correlated_grouped_stats_series(
            &y[..ncycles * p_len],
            p_len as i32,
            &mut sc.grouped_corr,
        )
    };

    let (slope, std_error) = if method_kind == 0 {
        let sl = grouped_sen_slope_series(y, p_len as i32, inv_lag, &mut sc.mk.sen);
        let med_y = median_copy(y, &mut sc.slopes_tmp);
        let med_x = 0.5 * ((n - 1) as f64);
        let intercept = med_y - (med_x / pf) * sl;
        for i in 0..n {
            sc.ws[i] = y[i] - (((i as f64) / pf) * sl + intercept);
        }
        let se = population_std(&sc.ws[..n]) / (n as f64).sqrt();
        (sl, se)
    } else if is_clean {
        let (sl, _, se) = linregress_uniform_x(y, 1.0, 1.0);
        (sl, se)
    } else {
        let (sl, _, se) = linregress_uniform_x(y, 1.0, 1.0 / pf);
        (sl, se)
    };

    let z = z_from_s_var(s_total, var_total, false);
    let p = normal_two_tailed_p(z);
    let h = z.abs() > z_crit;
    let tau = if denom != 0.0 {
        s_total / denom
    } else {
        f64::NAN
    };
    (slope, h, p, z, tau, std_error)
}
