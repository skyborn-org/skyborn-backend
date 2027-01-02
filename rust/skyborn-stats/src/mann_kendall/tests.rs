use super::*;

use super::autocorr::{autocov_lags_unrolled4, RealFftPlan};
use super::batch::MkV2Scratch;
use super::grouped::{eval_grouped_v2_series, GroupedV2Scratch};
use super::partial::{eval_partial_v2_series, PartialV2Scratch};
use super::score::{
    base_variance_from_sorted, compute_k_stat, compute_k_stat_quadratic, compute_s_and_base_var,
    compute_s_ranks_and_ties,
};
use super::seasonal::eval_seasonal_v2_series;
use super::slope::{
    grouped_sen_slope_series, grouped_sen_slope_with_x, merge_sort_pairs_sample, sen_slope_fast,
    sen_slope_with_x, splitmix64, SenScratch,
};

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
#[allow(clippy::excessive_precision)]
fn cody_erfc_matches_reference_to_machine_precision() {
    // Precomputed exact reference values from IEEE-754 libm erfc across all 3 Cody branches.
    let cases: [(f64, f64); 14] = [
        (0.0, 1.0),
        (0.1, 8.87537083981715158e-01),
        (0.46875, 5.07386526782062086e-01),
        (0.5, 4.79500122186953481e-01),
        (
            1.959963984540054 * std::f64::consts::FRAC_1_SQRT_2,
            4.99999999999999889e-02,
        ),
        (2.5, 4.06952017444958973e-04),
        (4.0, 1.54172579002800200e-08),
        (4.0001, 1.54045647435901483e-08),
        (7.0, 4.18382560777941480e-23),
        (10.0, 2.08848758376254457e-45),
        (20.0, 5.39586561160790118e-176),
        (26.5, 2.21090766426373425e-307),
        (27.5, 0.0),
        (-1.0, 1.8427007929497149),
    ];
    for (x, expected) in cases {
        let got = erfc_f64(x);
        if expected == 0.0 {
            assert_eq!(got, 0.0, "x={x}");
        } else {
            let rel = (got - expected).abs() / expected;
            assert!(
                rel <= 1e-14,
                "x={x}: got={got}, expected={expected}, rel={rel}"
            );
        }
    }
    assert!(erfc_f64(f64::NAN).is_nan());
    assert_eq!(erfc_f64(f64::INFINITY), 0.0);
    assert_eq!(erfc_f64(f64::NEG_INFINITY), 2.0);
}

#[test]
fn fft_autocovariance_matches_direct_dot_product_within_1e13() {
    let mut fft = RealFftPlan::default();
    for &n in &[128usize, 129, 255, 256, 257, 512, 777] {
        let mut x = make_pseudo_random(n, 0xdead_beef_cafe_0000 ^ (n as u64));
        let mean = x.iter().sum::<f64>() / (n as f64);
        for v in &mut x {
            *v -= mean;
        }
        let eff_lag = n - 1;
        let mut fft_out = vec![0.0_f64; eff_lag];
        let mut dir_out = vec![0.0_f64; eff_lag];
        fft.linear_autocov_lags(&x, eff_lag, &mut fft_out);
        autocov_lags_unrolled4(&x, eff_lag, &mut dir_out);
        let denom = dot_product(&x, &x);
        let mut max_err = 0.0_f64;
        for lag in 1..=eff_lag {
            let direct = dot_product(&x[..n - lag], &x[lag..n]);
            assert!(
                (dir_out[lag - 1] - direct).abs() <= 1e-13 * (1.0 + denom),
                "unrolled4 mismatch at n={n}, lag={lag}"
            );
            let err = (fft_out[lag - 1] - direct).abs() / (1.0 + denom);
            if err > max_err {
                max_err = err;
            }
        }
        assert!(
            max_err <= 1e-13,
            "FFT autocov max rel err={max_err} exceeded 1e-13 for n={n}"
        );
    }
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

        // Also verify single-sort `compute_s_ranks_and_ties`
        let mut idx = vec![0usize; n];
        let mut idx_tmp = vec![0usize; n];
        let mut ranks = vec![0.0; n];
        let (s2, _) = compute_s_ranks_and_ties(y, &mut idx, &mut idx_tmp, &mut ranks);
        assert_eq!(s2, s_ref, "compute_s_ranks_and_ties S mismatch for len={n}");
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
    let mut cases: Vec<Vec<f64>> = vec![
        make_pseudo_random(154, 98),
        make_pseudo_random(156, 99),
        make_pseudo_random(199, 100),
        make_pseudo_random(201, 101),
        make_pseudo_random(385, 102),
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

    let data1 = [3.0, 4.0];
    let mut s = [0.0; 2];
    let mut v = [0.0; 2];
    let mut sl = [0.0; 2];
    mk_yue_wang_score_var_sen_batch(&data1, 1, 2, 0, &mut s, &mut v, &mut sl).unwrap();
    assert_eq!(v, [0.0, 0.0]);
    assert!(sl.iter().all(|x| x.is_nan()));
    mk_yue_wang_score_var_sen_batch(&data1, 1, 2, 1, &mut s, &mut v, &mut sl).unwrap();
    assert!(v.iter().all(|x| x.is_nan()));

    let data = [1.0, 1.0, 2.0, 3.0, 5.0, 8.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0];
    mk_score_var_sen_batch(&data, 6, 2, false, &mut s, &mut v, &mut sl).unwrap();
    assert_eq!(s, [14.0, 0.0]);
    assert!((v[0] - (6.0 * 5.0 * 17.0 - 2.0 * 1.0 * 9.0) / 18.0).abs() <= 1e-13);
    assert_eq!(v[1], 0.0);
    assert!((sl[0] - (4.0 / 3.0)).abs() <= 1e-13);
    assert_eq!(sl[1], 0.0);

    let linear = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let mut s1 = [0.0; 1];
    let mut v1 = [0.0; 1];
    let mut sl1 = [0.0; 1];
    mk_yue_wang_score_var_sen_batch(&linear, 6, 1, 2, &mut s1, &mut v1, &mut sl1).unwrap();
    assert_eq!(s1[0], 15.0);
    assert!((sl1[0] - 1.0).abs() <= 1e-13);
    assert!(v1[0].is_nan());

    let y_hr = [1.0, 3.0, 2.0, 4.0, 3.0, 5.0, 4.0, 6.0, 5.0, 7.0];
    mk_hamed_rao_score_var_sen_batch(&y_hr, 10, 1, 0.619795, 9, &mut s1, &mut v1, &mut sl1)
        .unwrap();
    assert_eq!(s1[0], 34.0);
    assert!(v1[0].is_finite() && v1[0] > 0.0);

    let y_grp = [1.0, 2.0, 2.0, 4.0, 3.0, 6.0, 4.0, 8.0];
    let mut sg = [0.0; 1];
    let mut vg = [0.0; 1];
    let denom = grouped_correlated_stats_batch(&y_grp, 8, 1, 2, &mut sg, &mut vg).unwrap();
    assert_eq!(sg[0], 12.0);
    assert_eq!(denom, 12.0);
    assert!(vg[0] > 0.0);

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

    let ntime = 60;
    let nseries = 400;
    let big: Vec<f64> = (0..nseries)
        .flat_map(|c| make_pseudo_random(ntime, 1000 + c as u64))
        .collect();
    let mut s_par = vec![0.0; nseries];
    let mut v_par = vec![0.0; nseries];
    let mut sl_par = vec![0.0; nseries];
    mk_score_var_sen_batch(
        &big,
        ntime,
        nseries,
        true,
        &mut s_par,
        &mut v_par,
        &mut sl_par,
    )
    .unwrap();
    assert!((s_par[0] - brute_force_s(&big[..ntime])).abs() <= 1e-13);
    assert!((sl_par[0] - brute_force_sen_slope(&big[..ntime])).abs() <= 1e-13);

    assert_eq!(
        mk_score_var_batch(&data, 6, 3, false, &mut s, &mut v),
        Err(MannKendallError::InputLengthMismatch)
    );
    assert_eq!(
        partial_stats_batch(&data, &data1, 6, 2, &mut s, &mut v, &mut sl),
        Err(MannKendallError::PairedShapeMismatch)
    );
}

#[test]
fn v2_c_order_f32_and_strided_match_f_order_f64() {
    let ntime = 140;
    let nseries = 24;
    let mut f_f64 = vec![0.0_f64; ntime * nseries];
    let mut c_f64 = vec![0.0_f64; ntime * nseries];
    let mut c_f32 = vec![0.0_f32; ntime * nseries];
    for s in 0..nseries {
        let mut col = make_pseudo_random(ntime, 500 + s as u64);
        if s == 3 {
            col.fill(2.5); // constant column
        } else if s == 5 {
            col[10] = f64::NAN;
            col[40] = f64::NAN;
        } else if s == 7 {
            col.fill(f64::NAN);
            col[0] = 1.0;
            col[2] = 2.0; // n_valid = 2 < 3
        }
        for t in 0..ntime {
            let v = col[t];
            f_f64[s * ntime + t] = v;
            c_f64[t * nseries + s] = v;
            c_f32[t * nseries + s] = v as f32;
        }
    }

    let z_crit = 1.959963984540054;
    for &test_kind in &[0, 1, 2, 3, 4, 5, 6] {
        for &method_kind in &[0, 1] {
            let mut tr_f = vec![0.0; nseries];
            let mut h_f = vec![false; nseries];
            let mut p_f = vec![0.0; nseries];
            let mut z_f = vec![0.0; nseries];
            let mut tau_f = vec![0.0; nseries];
            let mut se_f = vec![0.0; nseries];
            mk_batch_v2(
                Matrix2D::from_f_contiguous_f64(&f_f64, ntime, nseries).unwrap(),
                test_kind,
                method_kind,
                z_crit,
                12,
                -1,
                MkBatchOutput {
                    trend: &mut tr_f,
                    h: &mut h_f,
                    p: &mut p_f,
                    z: &mut z_f,
                    tau: &mut tau_f,
                    std_error: &mut se_f,
                },
            )
            .unwrap();

            let mut tr_c = vec![0.0; nseries];
            let mut h_c = vec![false; nseries];
            let mut p_c = vec![0.0; nseries];
            let mut z_c = vec![0.0; nseries];
            let mut tau_c = vec![0.0; nseries];
            let mut se_c = vec![0.0; nseries];
            mk_batch_v2(
                Matrix2D::from_c_contiguous_f64(&c_f64, ntime, nseries).unwrap(),
                test_kind,
                method_kind,
                z_crit,
                12,
                -1,
                MkBatchOutput {
                    trend: &mut tr_c,
                    h: &mut h_c,
                    p: &mut p_c,
                    z: &mut z_c,
                    tau: &mut tau_c,
                    std_error: &mut se_c,
                },
            )
            .unwrap();

            assert_eq!(
                h_f, h_c,
                "h mismatch for test={test_kind}, method={method_kind}"
            );
            for i in 0..nseries {
                assert!(
                    (tr_f[i].is_nan() && tr_c[i].is_nan()) || (tr_f[i] - tr_c[i]).abs() <= 1e-14,
                    "trend mismatch at i={i}, test={test_kind}"
                );
                assert!((p_f[i].is_nan() && p_c[i].is_nan()) || (p_f[i] - p_c[i]).abs() <= 1e-14);
                assert!((z_f[i].is_nan() && z_c[i].is_nan()) || (z_f[i] - z_c[i]).abs() <= 1e-14);
                assert!(
                    (tau_f[i].is_nan() && tau_c[i].is_nan())
                        || (tau_f[i] - tau_c[i]).abs() <= 1e-14
                );
                assert!(
                    (se_f[i].is_nan() && se_c[i].is_nan()) || (se_f[i] - se_c[i]).abs() <= 1e-14
                );
            }
        }
    }

    // Verify f32 C-order executes cleanly & matches widened f64 copy
    let widened_c: Vec<f64> = c_f32.iter().map(|&v| v as f64).collect();
    let mut tr32 = vec![0.0; nseries];
    let mut h32 = vec![false; nseries];
    let mut p32 = vec![0.0; nseries];
    let mut z32 = vec![0.0; nseries];
    let mut tau32 = vec![0.0; nseries];
    let mut se32 = vec![0.0; nseries];
    mk_batch_v2(
        Matrix2D::new(
            FloatSlice::F32(&c_f32),
            0,
            ntime,
            nseries,
            nseries as isize,
            1,
        )
        .unwrap(),
        0,
        0,
        z_crit,
        12,
        -1,
        MkBatchOutput {
            trend: &mut tr32,
            h: &mut h32,
            p: &mut p32,
            z: &mut z32,
            tau: &mut tau32,
            std_error: &mut se32,
        },
    )
    .unwrap();

    let mut tr64 = vec![0.0; nseries];
    let mut h64 = vec![false; nseries];
    let mut p64 = vec![0.0; nseries];
    let mut z64 = vec![0.0; nseries];
    let mut tau64 = vec![0.0; nseries];
    let mut se64 = vec![0.0; nseries];
    mk_batch_v2(
        Matrix2D::from_c_contiguous_f64(&widened_c, ntime, nseries).unwrap(),
        0,
        0,
        z_crit,
        12,
        -1,
        MkBatchOutput {
            trend: &mut tr64,
            h: &mut h64,
            p: &mut p64,
            z: &mut z64,
            tau: &mut tau64,
            std_error: &mut se64,
        },
    )
    .unwrap();
    assert_eq!(h32, h64);
    for i in 0..nseries {
        assert!((tr32[i].is_nan() && tr64[i].is_nan()) || (tr32[i] - tr64[i]).abs() <= 1e-14);
    }

    // Verify lag OOB error on clean series vs NaN on NaN-only series
    let clean_small = [1.0, 2.0, 3.0, 4.0, 5.0];
    let mut tr_e = [0.0; 1];
    let mut h_e = [false; 1];
    let mut p_e = [0.0; 1];
    let mut z_e = [0.0; 1];
    let mut tau_e = [0.0; 1];
    let mut se_e = [0.0; 1];
    let err = mk_batch_v2(
        Matrix2D::from_f_contiguous_f64(&clean_small, 5, 1).unwrap(),
        1,
        0,
        z_crit,
        12,
        5,
        MkBatchOutput {
            trend: &mut tr_e,
            h: &mut h_e,
            p: &mut p_e,
            z: &mut z_e,
            tau: &mut tau_e,
            std_error: &mut se_e,
        },
    );
    assert_eq!(err, Err(MannKendallError::LagOutOfBounds));
}

#[test]
fn v2_grouped_and_partial_match_edge_cases() {
    let z_crit = 1.959963984540054;
    // 3D (ntime=5, ngroups=2, nseries=2)
    let data3d = [
        1.0,
        5.0,
        2.0,
        4.0,
        2.0,
        4.0,
        3.0,
        f64::NAN,
        3.0,
        3.0,
        4.0,
        2.0,
        4.0,
        2.0,
        5.0,
        1.0,
        5.0,
        1.0,
        6.0,
        0.5,
    ];
    for &tk in &[0, 1] {
        let mut tr = [0.0; 2];
        let mut h = [false; 2];
        let mut p = [0.0; 2];
        let mut z = [0.0; 2];
        let mut tau = [0.0; 2];
        let mut se = [0.0; 2];
        mk_grouped_batch_v2(
            Tensor3D::new(FloatSlice::F64(&data3d), 0, 5, 2, 2, 4, 2, 1).unwrap(),
            tk,
            0,
            z_crit,
            MkBatchOutput {
                trend: &mut tr,
                h: &mut h,
                p: &mut p,
                z: &mut z,
                tau: &mut tau,
                std_error: &mut se,
            },
        )
        .unwrap();
        assert!((tr[0] - 1.0).abs() <= 1e-13);
        assert!(tr[1].is_finite());
    }

    // Partial v2 with 1D covariate vs broadcast 2D covariate (including NaNs)
    let resp = [
        1.0,
        2.0,
        2.0,
        f64::NAN,
        3.0,
        4.0,
        4.0,
        5.0,
        5.0,
        6.0,
        6.0,
        7.0,
    ];
    let cov1d = [0.5, 1.0, f64::NAN, 2.0, 2.5, 3.0];
    let cov2d = [
        0.5,
        0.5,
        1.0,
        1.0,
        f64::NAN,
        f64::NAN,
        2.0,
        2.0,
        2.5,
        2.5,
        3.0,
        3.0,
    ];

    let mut tr1 = [0.0; 2];
    let mut h1 = [false; 2];
    let mut p1 = [0.0; 2];
    let mut z1 = [0.0; 2];
    let mut tau1 = [0.0; 2];
    let mut s1 = [0.0; 2];
    let mut v1 = [0.0; 2];
    let mut i1 = [0.0; 2];
    let mut se1 = [0.0; 2];
    let mut n1 = [0.0; 2];
    let mut nd1 = [0.0; 2];
    mk_partial_batch_v2(
        Matrix2D::from_c_contiguous_f64(&resp, 6, 2).unwrap(),
        CovariateInput::Shared1D(Series1D::new(FloatSlice::F64(&cov1d), 0, 6, 1).unwrap()),
        0,
        z_crit,
        PartialBatchOutput {
            trend: &mut tr1,
            h: &mut h1,
            p: &mut p1,
            z: &mut z1,
            tau: &mut tau1,
            s: &mut s1,
            var_s: &mut v1,
            intercept: &mut i1,
            std_error: &mut se1,
            n: &mut n1,
            n_dropped: &mut nd1,
        },
    )
    .unwrap();

    let mut tr2 = [0.0; 2];
    let mut h2 = [false; 2];
    let mut p2 = [0.0; 2];
    let mut z2 = [0.0; 2];
    let mut tau2 = [0.0; 2];
    let mut s2 = [0.0; 2];
    let mut v2 = [0.0; 2];
    let mut i2 = [0.0; 2];
    let mut se2 = [0.0; 2];
    let mut n2 = [0.0; 2];
    let mut nd2 = [0.0; 2];
    mk_partial_batch_v2(
        Matrix2D::from_c_contiguous_f64(&resp, 6, 2).unwrap(),
        CovariateInput::Paired2D(Matrix2D::from_c_contiguous_f64(&cov2d, 6, 2).unwrap()),
        0,
        z_crit,
        PartialBatchOutput {
            trend: &mut tr2,
            h: &mut h2,
            p: &mut p2,
            z: &mut z2,
            tau: &mut tau2,
            s: &mut s2,
            var_s: &mut v2,
            intercept: &mut i2,
            std_error: &mut se2,
            n: &mut n2,
            n_dropped: &mut nd2,
        },
    )
    .unwrap();

    assert_eq!(n1, [5.0, 4.0]);
    assert_eq!(nd1, [1.0, 2.0]);
    assert_eq!(n1, n2);
    assert_eq!(nd1, nd2);
    assert_eq!(h1, h2);
    assert!((tr1[0] - 1.0).abs() <= 1e-13);
    assert!((tr1[1] - 1.0).abs() <= 1e-13);
    assert!((i1[0] - 1.0).abs() <= 1e-13);
    assert!((i1[1] - 2.0).abs() <= 1e-13);
    for k in 0..2 {
        assert!((s1[k] - s2[k]).abs() <= 1e-14);
        assert!((v1[k] - v2[k]).abs() <= 1e-14);
        assert!((z1[k] - z2[k]).abs() <= 1e-14 || (z1[k].is_nan() && z2[k].is_nan()));
    }
}

#[test]
fn v2_fft_and_edge_case_invariants() {
    let z_crit = 1.959963984540054;
    // 1) Long n=256 series exercising FFT autocovariance in yue_wang & hamed_rao + constant/linear edge cases
    let n = 256;
    let nseries = 3;
    let mut mat = vec![0.0_f64; n * nseries];
    for t in 0..n {
        mat[t] = make_pseudo_random(n, 888)[t]; // col 0: random + trend
        mat[n + t] = 5.0; // col 1: constant (S == 0 -> z = 0, p = 1, h = false)
        mat[2 * n + t] = t as f64; // col 2: exact linear (yw denom==0 -> var_s=NaN -> z=NaN, p=NaN, h=false)
    }
    for &tk in &[1, 2, 3, 4] {
        let mut tr = [0.0; 3];
        let mut h = [false; 3];
        let mut p = [0.0; 3];
        let mut z = [0.0; 3];
        let mut tau = [0.0; 3];
        let mut se = [0.0; 3];
        mk_batch_v2(
            Matrix2D::from_f_contiguous_f64(&mat, n, nseries).unwrap(),
            tk,
            0,
            z_crit,
            12,
            -1,
            MkBatchOutput {
                trend: &mut tr,
                h: &mut h,
                p: &mut p,
                z: &mut z,
                tau: &mut tau,
                std_error: &mut se,
            },
        )
        .unwrap();
        assert!(tr[0].is_finite() && p[0].is_finite());
        // Constant series: S == 0 => z = 0.0, p = 1.0, h = false
        assert_eq!(z[1], 0.0, "constant z mismatch for test_kind={tk}");
        assert_eq!(p[1], 1.0, "constant p mismatch for test_kind={tk}");
        assert!(!h[1], "constant h mismatch for test_kind={tk}");
        if tk == 1 {
            // Linear yue_wang: zero detrended variance => z/p NaN, h false
            assert!(z[2].is_nan());
            assert!(p[2].is_nan());
            assert!(!h[2]);
        }
    }

    // 2) Seasonal & correlated_seasonal short/NaN trailing cycle edge case (n_valid=10, period=12 -> 0 complete cycles)
    let short_seas = [1.0, 2.0, f64::NAN, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
    let mut tr = [0.0; 1];
    let mut h = [false; 1];
    let mut p = [0.0; 1];
    let mut z = [0.0; 1];
    let mut tau = [0.0; 1];
    let mut se = [0.0; 1];
    mk_batch_v2(
        Matrix2D::from_f_contiguous_f64(&short_seas, 11, 1).unwrap(),
        6,
        0,
        z_crit,
        12,
        -1,
        MkBatchOutput {
            trend: &mut tr,
            h: &mut h,
            p: &mut p,
            z: &mut z,
            tau: &mut tau,
            std_error: &mut se,
        },
    )
    .unwrap();
    assert!(tr[0].is_nan());
    assert!(tau[0].is_nan());
    assert!(z[0].is_nan());
    assert!(!h[0]);

    // 3) Partial v2 ntime < 3 returns n & n_dropped accurately
    let r2 = [1.0, f64::NAN, 2.0, 3.0];
    let c2 = [1.0, 2.0];
    let mut pr_tr = [0.0; 2];
    let mut pr_h = [false; 2];
    let mut pr_p = [0.0; 2];
    let mut pr_z = [0.0; 2];
    let mut pr_tau = [0.0; 2];
    let mut pr_s = [0.0; 2];
    let mut pr_v = [0.0; 2];
    let mut pr_i = [0.0; 2];
    let mut pr_se = [0.0; 2];
    let mut pr_n = [0.0; 2];
    let mut pr_nd = [0.0; 2];
    mk_partial_batch_v2(
        Matrix2D::from_c_contiguous_f64(&r2, 2, 2).unwrap(),
        CovariateInput::Shared1D(Series1D::new(FloatSlice::F64(&c2), 0, 2, 1).unwrap()),
        1,
        z_crit,
        PartialBatchOutput {
            trend: &mut pr_tr,
            h: &mut pr_h,
            p: &mut pr_p,
            z: &mut pr_z,
            tau: &mut pr_tau,
            s: &mut pr_s,
            var_s: &mut pr_v,
            intercept: &mut pr_i,
            std_error: &mut pr_se,
            n: &mut pr_n,
            n_dropped: &mut pr_nd,
        },
    )
    .unwrap();
    assert_eq!(pr_n, [2.0, 1.0]);
    assert_eq!(pr_nd, [0.0, 1.0]);
    assert!(pr_tr.iter().all(|v| v.is_nan()));
    assert!(!pr_h[0] && !pr_h[1]);
}

#[test]
fn large_512x256_batch_sen_and_autocorr_no_panic() {
    // Regression test for duplicate sample targets in `merge_sort_pairs_sample` (n=512, 256 series)
    let ntime = 512usize;
    let nseries = 256usize;
    let mut f_data = Vec::with_capacity(ntime * nseries);
    for s in 0..nseries {
        f_data.extend(make_pseudo_random(ntime, 0x9001_0000 ^ (s as u64)));
    }

    let mut slopes = vec![0.0_f64; nseries];
    sen_slope_batch(&f_data, ntime, nseries, &mut slopes).unwrap();
    assert!(slopes.iter().all(|v| v.is_finite()));
    for &col_idx in &[0usize, 1, 7, 42, 255] {
        let expected = brute_force_sen_slope(&f_data[col_idx * ntime..(col_idx + 1) * ntime]);
        assert!((slopes[col_idx] - expected).abs() <= 1e-13 * (1.0 + expected.abs()));
    }

    // Direct duplicate-target stress test for `merge_sort_pairs_sample` (len <= 24 and len > 24)
    for &len in &[16usize, 64usize] {
        let mut seq: Vec<(u32, u32)> = (0..len).map(|i| ((len - 1 - i) as u32, i as u32)).collect();
        let mut tmp = vec![(0u32, 0u32); len];
        let max_inv = (len * (len - 1) / 2) as u64;
        let targets = [0u64, 0, 1, 1, 5, 5, max_inv - 1, max_inv - 1];
        let mut cursor = 0usize;
        let mut seen = 0u64;
        let mut out = Vec::new();
        merge_sort_pairs_sample(
            &mut seq,
            &mut tmp,
            &targets,
            &mut cursor,
            &mut seen,
            &mut out,
        );
        assert_eq!(cursor, targets.len());
        assert_eq!(out.len(), targets.len());
    }

    let mut s_yw = vec![0.0_f64; nseries];
    let mut v_yw = vec![0.0_f64; nseries];
    let mut sl_yw = vec![0.0_f64; nseries];
    mk_yue_wang_score_var_sen_batch(
        &f_data, ntime, nseries, 200, &mut s_yw, &mut v_yw, &mut sl_yw,
    )
    .unwrap();
    assert!(sl_yw.iter().all(|v| v.is_finite()));

    let z_crit = 1.959963984540054;
    for &tk in &[1i32, 2i32] {
        let mut tr = vec![0.0_f64; nseries];
        let mut h = vec![false; nseries];
        let mut p = vec![0.0_f64; nseries];
        let mut z = vec![0.0_f64; nseries];
        let mut tau = vec![0.0_f64; nseries];
        let mut se = vec![0.0_f64; nseries];
        mk_batch_v2(
            Matrix2D::from_f_contiguous_f64(&f_data, ntime, nseries).unwrap(),
            tk,
            0,
            z_crit,
            12,
            -1,
            MkBatchOutput {
                trend: &mut tr,
                h: &mut h,
                p: &mut p,
                z: &mut z,
                tau: &mut tau,
                std_error: &mut se,
            },
        )
        .unwrap();
        assert!(tr.iter().all(|v| v.is_finite()));
        for (i, &pv) in p.iter().enumerate() {
            if !pv.is_finite() {
                assert!(
                    z[i].is_nan(),
                    "tk={tk}, i={i}: p={pv}, z={}, tr={}",
                    z[i],
                    tr[i]
                );
            }
        }
    }
}

fn brute_force_grouped_sen_with_x(x: &[f64], y: &[f64], offsets: &[usize]) -> f64 {
    let mut slopes = Vec::new();
    for w in offsets.windows(2) {
        let start = w[0];
        let end = w[1];
        if end <= start + 1 {
            continue;
        }
        for i in start..end - 1 {
            for j in i + 1..end {
                slopes.push((y[j] - y[i]) / (x[j] - x[i]));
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

#[test]
fn generalized_sen_slope_with_x_matches_brute_force() {
    let mut sc = SenScratch::default();

    // 1) Single-group irregular strictly increasing coordinates (below & above threshold, odd/even pairs).
    for &(n, seed, shift) in &[
        (2usize, 1u64, 0.0),
        (50, 2, 0.0),
        (155, 3, 0.0),
        (200, 4, 0.0), // 19,900 pairs (even)
        (201, 5, 0.0), // 20,100 pairs (even)
        (202, 6, 0.0), // 20,301 pairs (odd)
        (320, 7, 1.0e9),
    ] {
        let mut st = seed ^ 0x55aa;
        let mut x = Vec::with_capacity(n);
        let mut cur = shift;
        for _ in 0..n {
            let step = 0.25 + ((splitmix64(&mut st) % 17) as f64) * 0.5;
            cur += step;
            x.push(cur);
        }
        let y = make_pseudo_random(n, seed ^ 0x1234);
        let got = sen_slope_with_x(&x, &y, &mut sc);
        let expected = brute_force_grouped_sen_with_x(&x, &y, &[0, n]);
        assert!(
            (got - expected).abs() <= 1e-12 * (1.0 + expected.abs()),
            "sen_slope_with_x mismatch n={n}: got={got}, expected={expected}"
        );
    }

    // 2) Ragged groups with empty groups, single-element groups, and tied slopes.
    let group_lens = [0usize, 1, 180, 0, 1, 215, 75, 0, 120, 1];
    let mut x_flat = Vec::new();
    let mut y_flat = Vec::new();
    let mut offsets = vec![0usize];
    let mut st = 0xabcd_1234_u64;
    for (g, &len) in group_lens.iter().enumerate() {
        let mut cur = 0.0;
        for k in 0..len {
            cur += 1.0 + ((splitmix64(&mut st) % 5) as f64);
            x_flat.push(cur);
            let raw = ((splitmix64(&mut st) >> 11) as f64) / ((1u64 << 53) as f64);
            // Mix continuous and quantized/tied groups.
            let val = if g % 2 == 0 {
                (raw * 6.0).round() / 2.0
            } else {
                (raw - 0.5) * 8.0 + 0.02 * (k as f64)
            };
            y_flat.push(val);
        }
        offsets.push(x_flat.len());
    }
    let got = grouped_sen_slope_with_x(&x_flat, &y_flat, &offsets, &mut sc);
    let expected = brute_force_grouped_sen_with_x(&x_flat, &y_flat, &offsets);
    assert!(
        (got - expected).abs() <= 1e-12 * (1.0 + expected.abs()),
        "ragged grouped_sen_slope_with_x mismatch: got={got}, expected={expected}"
    );

    // 3) All empty/single-element groups -> NaN; non-finite fallback matches brute force.
    assert!(grouped_sen_slope_with_x(&[1.0, 2.0], &[3.0, 4.0], &[0, 0, 1, 2], &mut sc).is_nan());
    let x_nf = [0.0, 1.0, 2.0, 3.0];
    let y_nf = [1.0, f64::INFINITY, 2.0, 4.0];
    let got_nf = sen_slope_with_x(&x_nf, &y_nf, &mut sc);
    let exp_nf = brute_force_grouped_sen_with_x(&x_nf, &y_nf, &[0, 4]);
    assert_eq!(got_nf.to_bits(), exp_nf.to_bits());
}

#[test]
fn nan_masked_v2_partial_seasonal_grouped_match_brute_force() {
    let z_crit = 1.959963984540054;

    // 1) Partial v2 (method_kind=0): sparse, dense, clustered, and tied NaN patterns above threshold.
    let ntime_p = 360usize;
    let nseries_p = 4usize;
    let mut resp = Vec::with_capacity(ntime_p * nseries_p);
    for s in 0..nseries_p {
        let mut col = make_pseudo_random(ntime_p, 0x3000 + s as u64);
        match s {
            0 => col[ntime_p / 2] = f64::NAN, // single NaN
            1 => {
                // dense ~40% NaN
                for i in (0..ntime_p).step_by(5) {
                    col[i] = f64::NAN;
                    if i + 2 < ntime_p {
                        col[i + 2] = f64::NAN;
                    }
                }
            }
            2 => {
                // clustered NaN block
                for v in &mut col[80..140] {
                    *v = f64::NAN;
                }
            }
            _ => {
                // tied values + scattered NaNs
                for v in &mut col {
                    *v = (*v * 2.0).round() / 2.0;
                }
                col[0] = f64::NAN;
                col[17] = f64::NAN;
                col[ntime_p - 1] = f64::NAN;
            }
        }
        resp.extend_from_slice(&col);
    }
    let cov = make_pseudo_random(ntime_p, 0x3999);
    let mut p_tr = vec![0.0; nseries_p];
    let mut p_h = vec![false; nseries_p];
    let mut p_p = vec![0.0; nseries_p];
    let mut p_z = vec![0.0; nseries_p];
    let mut p_tau = vec![0.0; nseries_p];
    let mut p_s = vec![0.0; nseries_p];
    let mut p_v = vec![0.0; nseries_p];
    let mut p_i = vec![0.0; nseries_p];
    let mut p_se = vec![0.0; nseries_p];
    let mut p_n = vec![0.0; nseries_p];
    let mut p_nd = vec![0.0; nseries_p];
    mk_partial_batch_v2(
        Matrix2D::from_f_contiguous_f64(&resp, ntime_p, nseries_p).unwrap(),
        CovariateInput::Shared1D(Series1D::new(FloatSlice::F64(&cov), 0, ntime_p, 1).unwrap()),
        0,
        z_crit,
        PartialBatchOutput {
            trend: &mut p_tr,
            h: &mut p_h,
            p: &mut p_p,
            z: &mut p_z,
            tau: &mut p_tau,
            s: &mut p_s,
            var_s: &mut p_v,
            intercept: &mut p_i,
            std_error: &mut p_se,
            n: &mut p_n,
            n_dropped: &mut p_nd,
        },
    )
    .unwrap();
    for s in 0..nseries_p {
        let col = &resp[s * ntime_p..(s + 1) * ntime_p];
        let mut xf = Vec::new();
        let mut yf = Vec::new();
        for (t, &v) in col.iter().enumerate() {
            if v.is_finite() {
                xf.push(t as f64);
                yf.push(v);
            }
        }
        let expected = brute_force_grouped_sen_with_x(&xf, &yf, &[0, yf.len()]);
        assert!(
            (p_tr[s] - expected).abs() <= 1e-12 * (1.0 + expected.abs()),
            "partial v2 trend mismatch s={s}: got={}, expected={expected}",
            p_tr[s]
        );
    }

    // 2) Seasonal v2 (test_kind=5, method_kind=0): sparse, clustered, and ragged-season NaNs.
    let period = 6usize;
    let ntime_s = 1200usize; // 200 per season => 6 * 19,900 = 119,400 slopes
    let nseries_s = 3usize;
    let mut s_data = Vec::with_capacity(ntime_s * nseries_s);
    for s in 0..nseries_s {
        let mut col = make_pseudo_random(ntime_s, 0x4000 + s as u64);
        match s {
            0 => col[ntime_s / 2] = f64::NAN,
            1 => {
                // Wipe out season 0 completely, leave only 1 point in season 1, cluster NaNs in season 2.
                for idx in (0..ntime_s).step_by(period) {
                    col[idx] = f64::NAN;
                }
                for idx in (1..ntime_s).step_by(period).skip(1) {
                    col[idx] = f64::NAN;
                }
                for cyc in 40..90 {
                    col[cyc * period + 2] = f64::NAN;
                }
            }
            _ => {
                for i in (0..ntime_s).step_by(3) {
                    col[i] = f64::NAN;
                }
            }
        }
        s_data.extend_from_slice(&col);
    }
    let mut s_tr = vec![0.0; nseries_s];
    let mut s_h = vec![false; nseries_s];
    let mut s_p = vec![0.0; nseries_s];
    let mut s_z = vec![0.0; nseries_s];
    let mut s_tau = vec![0.0; nseries_s];
    let mut s_se = vec![0.0; nseries_s];
    mk_batch_v2(
        Matrix2D::from_f_contiguous_f64(&s_data, ntime_s, nseries_s).unwrap(),
        5,
        0,
        z_crit,
        period as i32,
        -1,
        MkBatchOutput {
            trend: &mut s_tr,
            h: &mut s_h,
            p: &mut s_p,
            z: &mut s_z,
            tau: &mut s_tau,
            std_error: &mut s_se,
        },
    )
    .unwrap();
    for s in 0..nseries_s {
        let col = &s_data[s * ntime_s..(s + 1) * ntime_s];
        let mut xf = Vec::new();
        let mut yf = Vec::new();
        let mut offsets = vec![0usize];
        for g in 0..period {
            let mut cyc = 0usize;
            let mut idx = g;
            while idx < ntime_s {
                if col[idx].is_finite() {
                    xf.push(cyc as f64);
                    yf.push(col[idx]);
                }
                cyc += 1;
                idx += period;
            }
            offsets.push(yf.len());
        }
        let expected = brute_force_grouped_sen_with_x(&xf, &yf, &offsets);
        assert!(
            (s_tr[s] - expected).abs() <= 1e-12 * (1.0 + expected.abs()),
            "seasonal v2 trend mismatch s={s}: got={}, expected={expected}",
            s_tr[s]
        );
    }

    // 3) Grouped v2 (test_kind=0 & 1, method_kind=0): sparse, clustered, and ragged-group NaNs.
    let ntime_g = 220usize;
    let ngroups = 4usize; // 4 * 24,090 = 96,360 slopes
    let nseries_g = 3usize;
    let mut g_data = Vec::with_capacity(ntime_g * ngroups * nseries_g);
    for s in 0..nseries_g {
        let mut block = make_pseudo_random(ntime_g * ngroups, 0x5000 + s as u64);
        match s {
            0 => block[(ntime_g / 2) * ngroups] = f64::NAN,
            1 => {
                // Empty group 0, 1-element group 1, clustered NaNs in group 2.
                for t in 0..ntime_g {
                    block[t * ngroups] = f64::NAN;
                    if t > 0 {
                        block[t * ngroups + 1] = f64::NAN;
                    }
                    if (50..110).contains(&t) {
                        block[t * ngroups + 2] = f64::NAN;
                    }
                }
            }
            _ => {
                for t in (0..ntime_g).step_by(4) {
                    block[t * ngroups + (t % ngroups)] = f64::NAN;
                }
            }
        }
        g_data.extend_from_slice(&block);
    }
    let g_view = Tensor3D::new(
        FloatSlice::F64(&g_data),
        0,
        ntime_g,
        ngroups,
        nseries_g,
        ngroups as isize,
        1,
        (ntime_g * ngroups) as isize,
    )
    .unwrap();
    for &tk in &[0i32, 1i32] {
        let mut g_tr = vec![0.0; nseries_g];
        let mut g_h = vec![false; nseries_g];
        let mut g_p = vec![0.0; nseries_g];
        let mut g_z = vec![0.0; nseries_g];
        let mut g_tau = vec![0.0; nseries_g];
        let mut g_se = vec![0.0; nseries_g];
        mk_grouped_batch_v2(
            g_view,
            tk,
            0,
            z_crit,
            MkBatchOutput {
                trend: &mut g_tr,
                h: &mut g_h,
                p: &mut g_p,
                z: &mut g_z,
                tau: &mut g_tau,
                std_error: &mut g_se,
            },
        )
        .unwrap();
        for s in 0..nseries_g {
            let block = &g_data[s * ntime_g * ngroups..(s + 1) * ntime_g * ngroups];
            let mut xf = Vec::new();
            let mut yf = Vec::new();
            let mut offsets = vec![0usize];
            for g in 0..ngroups {
                for t in 0..ntime_g {
                    let v = block[t * ngroups + g];
                    if v.is_finite() {
                        xf.push(t as f64);
                        yf.push(v);
                    }
                }
                offsets.push(yf.len());
            }
            let expected = brute_force_grouped_sen_with_x(&xf, &yf, &offsets);
            assert!(
                (g_tr[s] - expected).abs() <= 1e-12 * (1.0 + expected.abs()),
                "grouped v2 (tk={tk}) trend mismatch s={s}: got={}, expected={expected}",
                g_tr[s]
            );
        }
    }
}

#[test]
fn nan_masked_sen_scratch_stays_linear_above_threshold() {
    let z_crit = 1.959963984540054;

    // 1) Partial v2: ntime = 500 with 1 NaN => 124,251 slopes >> DIRECT_SLOPE_COUNT_THRESHOLD.
    let ntime_p = 500usize;
    let mut rx = make_pseudo_random(ntime_p, 0x6001);
    rx[250] = f64::NAN;
    let ry = make_pseudo_random(ntime_p, 0x6002);
    let inv_lag_p = build_inv_lag(ntime_p);
    let mut p_sc = PartialV2Scratch::new(ntime_p);
    let _ = eval_partial_v2_series(&rx, &ry, None, 0, z_crit, &inv_lag_p, &mut p_sc);
    assert_eq!(
        p_sc.partial.sen.slope_work.capacity(),
        0,
        "partial v2 should not materialize pairwise slopes above threshold"
    );

    // 2) Seasonal v2: ntime = 2400, period = 12 with 1 NaN => ~238,601 slopes >> threshold.
    let ntime_s = 2400usize;
    let period = 12usize;
    let mut s_raw = make_pseudo_random(ntime_s, 0x6003);
    s_raw[1200] = f64::NAN;
    let mut s_sc = MkV2Scratch::new(ntime_s, period);
    let mut y_clean = Vec::with_capacity(ntime_s);
    s_sc.clean_idx.clear();
    for (t, &v) in s_raw.iter().enumerate() {
        if v.is_finite() {
            y_clean.push(v);
            s_sc.clean_idx.push(t as f64);
        }
    }
    let inv_lag_s = build_inv_lag(ntime_s / period + 1);
    let _ = eval_seasonal_v2_series(
        &s_raw, &y_clean, false, 0, z_crit, period, &inv_lag_s, &mut s_sc,
    );
    assert_eq!(
        s_sc.mk.sen.slope_work.capacity(),
        0,
        "seasonal v2 should not materialize pairwise slopes into slope_work"
    );
    assert!(
        s_sc.slopes_tmp.capacity() <= 2 * ntime_s,
        "seasonal v2 slopes_tmp capacity ({}) exceeded O(n) bound ({})",
        s_sc.slopes_tmp.capacity(),
        2 * ntime_s
    );

    // 3) Grouped v2: ntime = 300, ngroups = 4 with 1 NaN => ~179,101 slopes >> threshold.
    let ntime_g = 300usize;
    let ngroups = 4usize;
    let total_g = ntime_g * ngroups;
    let mut g_raw = make_pseudo_random(total_g, 0x6004);
    g_raw[(ntime_g / 2) * ngroups] = f64::NAN;
    let inv_lag_g = build_inv_lag(ntime_g);
    let mut g_sc = GroupedV2Scratch::new(ntime_g, ngroups);
    let _ = eval_grouped_v2_series(
        &g_raw, ntime_g, ngroups, 0, 0, z_crit, &inv_lag_g, &mut g_sc,
    );
    assert_eq!(
        g_sc.mk.sen.slope_work.capacity(),
        0,
        "grouped v2 should not materialize pairwise slopes into slope_work"
    );
    assert!(
        g_sc.slopes_tmp.capacity() <= 2 * total_g,
        "grouped v2 slopes_tmp capacity ({}) exceeded O(n) bound ({})",
        g_sc.slopes_tmp.capacity(),
        2 * total_g
    );
}
