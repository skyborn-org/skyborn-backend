//! Partial Mann-Kendall series kernels with shared 1D or paired 2D covariates.

use super::score::{compute_k_stat_presorted, compute_s_ranks_and_ties};
use super::slope::{
    linregress_uniform_x, linregress_xy, median_copy, sen_slope_fast, sen_slope_with_x,
    theil_std_error_general_x, theil_std_error_uniform_x, SenScratch,
};
use super::{dot_product, normal_two_tailed_p, z_from_s_var};

pub(super) struct PartialScratch {
    indices_x: Vec<usize>,
    indices_y: Vec<usize>,
    idx_tmp: Vec<usize>,
    idx_work: Vec<usize>,
    rank_x: Vec<f64>,
    rank_y: Vec<f64>,
    r_sorted: Vec<f64>,
    r_scratch: Vec<f64>,
    pub(super) sen: SenScratch,
}

impl PartialScratch {
    pub(super) fn new(n: usize) -> Self {
        Self {
            indices_x: vec![0; n],
            indices_y: vec![0; n],
            idx_tmp: vec![0; n],
            idx_work: vec![0; n],
            rank_x: vec![0.0; n],
            rank_y: vec![0.0; n],
            r_sorted: vec![0.0; n],
            r_scratch: vec![0.0; n],
            sen: SenScratch::default(),
        }
    }

    fn ensure(&mut self, n: usize) {
        if self.indices_x.len() < n {
            self.indices_x.resize(n, 0);
            self.indices_y.resize(n, 0);
            self.idx_tmp.resize(n, 0);
            self.idx_work.resize(n, 0);
            self.rank_x.resize(n, 0.0);
            self.rank_y.resize(n, 0.0);
            self.r_sorted.resize(n, 0.0);
            self.r_scratch.resize(n, 0.0);
        }
    }
}

/// Optional precomputed covariate statistics for clean 1D shared covariates in `mk_partial_batch_v2`.
pub(super) struct PrecomputedCovStats {
    pub(super) y: Vec<f64>,
    pub(super) y_score: f64,
    pub(super) rank_y: Vec<f64>,
}

fn partial_stats_series_with_cov(
    x: &[f64],
    y: &[f64],
    pre_cov: Option<&PrecomputedCovStats>,
    sc: &mut PartialScratch,
) -> (f64, f64, f64) {
    let n = x.len();
    sc.ensure(n);
    let (x_score, _) = compute_s_ranks_and_ties(
        x,
        &mut sc.indices_x[..n],
        &mut sc.idx_tmp[..n],
        &mut sc.rank_x[..n],
    );

    let (y_score, rank_y_slice): (f64, &[f64]) = match pre_cov {
        Some(pc) => (pc.y_score, &pc.rank_y[..n]),
        None => {
            let (ys, _) = compute_s_ranks_and_ties(
                y,
                &mut sc.indices_y[..n],
                &mut sc.idx_tmp[..n],
                &mut sc.rank_y[..n],
            );
            (ys, &sc.rank_y[..n])
        }
    };

    let k_value = compute_k_stat_presorted(
        x,
        y,
        &sc.indices_x[..n],
        &mut sc.idx_work[..n],
        &mut sc.r_sorted[..n],
        &mut sc.r_scratch[..n],
    );

    let n_real = n as f64;
    let var_no_ties = n_real * ((n - 1) as f64) * ((2 * n + 5) as f64) / 18.0;
    let rank_dot = dot_product(&sc.rank_x[..n], rank_y_slice);
    let sigma = (k_value + 4.0 * rank_dot - n_real * (n_real + 1.0) * (n_real + 1.0)) / 3.0;
    let rho = sigma / var_no_ties;

    let s_value = x_score - rho * y_score;
    let var_s = (1.0 - rho * rho) * var_no_ties;
    let tau = x_score / (0.5 * n_real * ((n - 1) as f64));
    (s_value, var_s, tau)
}

#[inline]
pub(super) fn partial_stats_series(
    x: &[f64],
    y: &[f64],
    sc: &mut PartialScratch,
) -> (f64, f64, f64) {
    partial_stats_series_with_cov(x, y, None, sc)
}

pub(super) struct PartialV2Scratch {
    pub(super) partial: PartialScratch,
    pub(super) tile_resp: Vec<f64>,
    pub(super) tile_cov: Vec<f64>,
    joint_rx: Vec<f64>,
    joint_ry: Vec<f64>,
    resp_y: Vec<f64>,
    resp_x: Vec<f64>,
    ws: Vec<f64>,
    med_tmp: Vec<f64>,
}

impl PartialV2Scratch {
    pub(super) fn new(ntime: usize) -> Self {
        Self {
            partial: PartialScratch::new(ntime),
            tile_resp: Vec::new(),
            tile_cov: Vec::new(),
            joint_rx: Vec::with_capacity(ntime),
            joint_ry: Vec::with_capacity(ntime),
            resp_y: Vec::with_capacity(ntime),
            resp_x: Vec::with_capacity(ntime),
            ws: vec![0.0; ntime],
            med_tmp: Vec::new(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn eval_partial_v2_series(
    rx_raw: &[f64],
    ry_raw: &[f64],
    pre_cov: Option<&PrecomputedCovStats>,
    method_kind: i32,
    z_crit: f64,
    inv_lag: &[f64],
    sc: &mut PartialV2Scratch,
) -> (f64, bool, f64, f64, f64, f64, f64, f64, f64, f64, f64) {
    let ntime = rx_raw.len();
    sc.joint_rx.clear();
    sc.joint_ry.clear();
    for i in 0..ntime {
        let vx = rx_raw[i];
        let vy = ry_raw[i];
        if vx.is_finite() && vy.is_finite() {
            sc.joint_rx.push(vx);
            sc.joint_ry.push(vy);
        }
    }
    let n_valid = sc.joint_rx.len();
    let n_dropped = (ntime - n_valid) as f64;
    if n_valid < 3 {
        return (
            f64::NAN,
            false,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            n_valid as f64,
            n_dropped,
        );
    }

    let joint_clean = n_valid == ntime;
    let (s_val, var_s, tau) = if joint_clean {
        partial_stats_series_with_cov(rx_raw, ry_raw, pre_cov, &mut sc.partial)
    } else {
        partial_stats_series_with_cov(&sc.joint_rx, &sc.joint_ry, None, &mut sc.partial)
    };
    let z = z_from_s_var(s_val, var_s, false);
    let p = normal_two_tailed_p(z);
    let h = z.is_finite() && z.abs() > z_crit;

    // Response-only finite mask with original time indices 0..ntime for trend/intercept/std_error.
    sc.resp_y.clear();
    sc.resp_x.clear();
    for (t, &v) in rx_raw.iter().enumerate() {
        if v.is_finite() {
            sc.resp_y.push(v);
            sc.resp_x.push(t as f64);
        }
    }
    let n_resp = sc.resp_y.len();
    let (trend, intercept, std_error) = if n_resp < 2 {
        (f64::NAN, f64::NAN, f64::NAN)
    } else if n_resp == ntime {
        if method_kind == 0 {
            let sl = sen_slope_fast(rx_raw, inv_lag, &mut sc.partial.sen);
            let med_y = median_copy(rx_raw, &mut sc.med_tmp);
            let med_x = 0.5 * ((ntime - 1) as f64);
            let inter = med_y - med_x * sl;
            let se = theil_std_error_uniform_x(rx_raw, sl, &mut sc.ws[..ntime], &mut sc.med_tmp);
            (sl, inter, se)
        } else {
            linregress_uniform_x(rx_raw, 1.0, 1.0)
        }
    } else if method_kind == 0 {
        let sl = sen_slope_with_x(&sc.resp_x, &sc.resp_y, &mut sc.partial.sen.slope_work);
        let med_y = median_copy(&sc.resp_y, &mut sc.med_tmp);
        let med_x = median_copy(&sc.resp_x, &mut sc.med_tmp);
        let inter = med_y - med_x * sl;
        let se = theil_std_error_general_x(
            &sc.resp_x,
            &sc.resp_y,
            sl,
            &mut sc.ws[..n_resp],
            &mut sc.med_tmp,
        );
        (sl, inter, se)
    } else {
        linregress_xy(&sc.resp_x, &sc.resp_y, 1.0)
    };

    (
        trend,
        h,
        p,
        z,
        tau,
        s_val,
        var_s,
        intercept,
        std_error,
        n_valid as f64,
        n_dropped,
    )
}
