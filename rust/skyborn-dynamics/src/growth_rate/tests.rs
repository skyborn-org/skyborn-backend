use super::*;

fn to_f_order(rows: &[Vec<f64>]) -> Vec<f64> {
    let nrows = rows.len();
    let ncols = rows[0].len();
    let mut out = vec![0.0; nrows * ncols];
    for r in 0..nrows {
        for c in 0..ncols {
            out[c * nrows + r] = rows[r][c];
        }
    }
    out
}

fn to_c_order(rows: &[Vec<f64>]) -> Vec<f64> {
    let nrows = rows.len();
    let ncols = rows[0].len();
    let mut out = vec![0.0; nrows * ncols];
    for r in 0..nrows {
        for c in 0..ncols {
            out[r * ncols + c] = rows[r][c];
        }
    }
    out
}

#[test]
fn test_epslon_matches_ieee_f64_epsilon() {
    assert!((epslon(1.0) - f64::EPSILON).abs() == 0.0);
    assert!((epslon(-2.5) - 2.5 * f64::EPSILON).abs() == 0.0);
}

#[test]
fn test_qz_real_and_complex_eigenvalues() {
    // 3x3 generalized eigenproblem with known eigenvalues:
    // lambda = 2 (real) and 1 +/- 3i (complex conjugate pair), B = diag(1, 2, 1)
    // A = [[2, 0, 0], [0, 2, 6], [0, -3, 1]] => B^-1 A = [[2, 0, 0], [0, 1, 3], [0, -3, 1]]
    let mut a = to_f_order(&[
        vec![2.0, 0.0, 0.0],
        vec![0.0, 2.0, 6.0],
        vec![0.0, -3.0, 1.0],
    ]);
    let mut b = to_f_order(&[
        vec![1.0, 0.0, 0.0],
        vec![0.0, 2.0, 0.0],
        vec![0.0, 0.0, 1.0],
    ]);
    let mut alfr = [0.0; 3];
    let mut alfi = [0.0; 3];
    let mut beta = [0.0; 3];

    let (max_imag, info) =
        generalized_eig_max_imag(3, &mut a, &mut b, &mut alfr, &mut alfi, &mut beta).unwrap();
    assert_eq!(info, 0);
    assert!((max_imag - 3.0).abs() < 1e-13, "max_imag={max_imag}");

    let mut eigs: Vec<(f64, f64)> = (0..3)
        .map(|i| (alfr[i] / beta[i], alfi[i] / beta[i]))
        .collect();
    eigs.sort_by(|x, y| x.1.partial_cmp(&y.1).unwrap());
    assert!((eigs[0].0 - 1.0).abs() < 1e-13 && (eigs[0].1 + 3.0).abs() < 1e-13);
    assert!((eigs[1].0 - 2.0).abs() < 1e-13 && eigs[1].1.abs() < 1e-13);
    assert!((eigs[2].0 - 1.0).abs() < 1e-13 && (eigs[2].1 - 3.0).abs() < 1e-13);
}

#[test]
fn test_qz_singular_b_block() {
    let mut a = to_f_order(&[vec![3.0, 1.0], vec![0.0, 2.0]]);
    let mut b = to_f_order(&[vec![0.0, 0.0], vec![0.0, 1.0]]);
    let mut alfr = [0.0; 2];
    let mut alfi = [0.0; 2];
    let mut beta = [0.0; 2];
    let (max_imag, info) =
        generalized_eig_max_imag(2, &mut a, &mut b, &mut alfr, &mut alfi, &mut beta).unwrap();
    assert_eq!(info, 0);
    assert!(max_imag.abs() < 1e-14);
}

#[test]
fn test_interp_pressure_profile_ier_codes() {
    let mut out = vec![0.0; 2];
    let mut p_work = Vec::new();
    let mut v_work = Vec::new();
    // ier=1: fewer than 2 levels
    assert_eq!(
        barot::interp_pressure_profile_no_extrap_with_scratch(
            &[1000.0],
            &[1.0],
            &[1000.0, 900.0],
            1,
            &mut out,
            &mut p_work,
            &mut v_work,
        ),
        1
    );
    // ier=1: non-monotonic source
    assert_eq!(
        barot::interp_pressure_profile_no_extrap_with_scratch(
            &[1000.0, 800.0, 900.0],
            &[1.0, 2.0, 3.0],
            &[850.0, 950.0],
            1,
            &mut out,
            &mut p_work,
            &mut v_work,
        ),
        1
    );
    // ier=2: target not strictly increasing
    assert_eq!(
        barot::interp_pressure_profile_no_extrap_with_scratch(
            &[1000.0, 500.0],
            &[10.0, 20.0],
            &[800.0, 700.0],
            1,
            &mut out,
            &mut p_work,
            &mut v_work,
        ),
        2
    );
    // ier=3: non-positive pressure for log interp
    assert_eq!(
        barot::interp_pressure_profile_no_extrap_with_scratch(
            &[0.0, 500.0],
            &[10.0, 20.0],
            &[100.0, 400.0],
            2,
            &mut out,
            &mut p_work,
            &mut v_work,
        ),
        3
    );
    // ier=4: out of range (extrapolation disallowed)
    assert_eq!(
        barot::interp_pressure_profile_no_extrap_with_scratch(
            &[1000.0, 500.0],
            &[10.0, 20.0],
            &[400.0, 800.0],
            1,
            &mut out,
            &mut p_work,
            &mut v_work,
        ),
        4
    );
    // ier=0: descending source reversed automatically
    assert_eq!(
        barot::interp_pressure_profile_no_extrap_with_scratch(
            &[1000.0, 500.0],
            &[10.0, 20.0],
            &[500.0, 750.0],
            1,
            &mut out,
            &mut p_work,
            &mut v_work,
        ),
        0
    );
    assert!((out[0] - 20.0).abs() < 1e-13);
    assert!((out[1] - 15.0).abs() < 1e-13);
}

#[test]
fn test_dbarot_growth_rate_1d_and_errors() {
    let (g_short, ier_short) = dbarot_growth_rate_1d(&[30.0, 45.0], &[10.0, 15.0]).unwrap();
    assert_eq!(ier_short, 1);
    assert!(g_short.is_nan());

    // Constant flow -> nearly neutral (growth ~ 0)
    let lat: Vec<f64> = (-60..=60).step_by(5).map(|v| v as f64).collect();
    let u_const = vec![15.0; lat.len()];
    let (g_const, ier_const) = dbarot_growth_rate_1d(&lat, &u_const).unwrap();
    assert_eq!(ier_const, 0);
    assert!(g_const.abs() < 1e-12, "g_const={g_const}");

    // Sharp barotropic jet -> unstable positive growth rate
    let u_jet: Vec<f64> = lat
        .iter()
        .map(|&phi| 30.0 * (-((phi - 45.0) / 8.0).powi(2)).exp())
        .collect();
    let (g_jet, ier_jet) = dbarot_growth_rate_1d(&lat, &u_jet).unwrap();
    assert_eq!(ier_jet, 0);
    assert!(g_jet > 1e-7 && g_jet.is_finite(), "g_jet={g_jet}");
}

#[test]
fn test_dbaroc_growth_rate_1d_ier_codes_and_modes() {
    let p = [20000.0, 40000.0, 60000.0, 80000.0, 100000.0];
    let t = [220.0, 235.0, 255.0, 272.0, 288.0];
    let u = [8.0, 14.0, 24.0, 32.0, 38.0];
    let theta: Vec<f64> = t
        .iter()
        .zip(p.iter())
        .map(|(&ti, &pi)| ti * (REFERENCE_PRESSURE_PA / pi).powf(KAPPA))
        .collect();
    let lat_rad = 45.0 * DEG_TO_RAD;
    let f_cor = 2.0 * OMEGA * lat_rad.sin();
    let beta = 2.0 * OMEGA * lat_rad.cos() / RADIUS;

    // Error codes 1..=5
    assert_eq!(
        dbaroc_growth_rate_1d(
            &u[..2],
            &theta[..2],
            &p[..2],
            &t[..2],
            f_cor,
            beta,
            1,
            1,
            200,
            1.0
        )
        .unwrap()
        .1,
        1
    );
    assert_eq!(
        dbaroc_growth_rate_1d(&u, &theta, &p, &t, f_cor, beta, 0, 1, 200, 1.0)
            .unwrap()
            .1,
        2
    );
    assert_eq!(
        dbaroc_growth_rate_1d(&u, &theta, &p, &t, f_cor, beta, 1, 1, 1, 1.0)
            .unwrap()
            .1,
        3
    );
    assert_eq!(
        dbaroc_growth_rate_1d(&u, &theta, &p, &t, f_cor, beta, 1, 3, 200, 1.0)
            .unwrap()
            .1,
        4
    );
    assert_eq!(
        dbaroc_growth_rate_1d(&u, &theta, &p, &t, f_cor, beta, 1, 2, 200, 0.0)
            .unwrap()
            .1,
        5
    );

    // High-res mode with and without smoothing
    let (g1, ier1) =
        dbaroc_growth_rate_1d(&u, &theta, &p, &t, f_cor, beta, 1, 1, 200, 1.0).unwrap();
    assert_eq!(ier1, 0);
    assert!(g1 > 0.0 && g1.is_finite());

    let (g_smooth, ier_smooth) =
        dbaroc_growth_rate_1d(&u, &theta, &p, &t, f_cor, beta, 5, 1, 200, 1.0).unwrap();
    assert_eq!(ier_smooth, 0);
    assert!(g_smooth > 0.0 && g_smooth <= g1 + 1e-15);

    // Low-res mode
    let zonal_len = 2.0 * PI * RADIUS * lat_rad.cos();
    let (g_low, ier_low) =
        dbaroc_growth_rate_1d(&u, &theta, &p, &t, f_cor, beta, 1, 2, 80, zonal_len).unwrap();
    assert_eq!(ier_low, 0);
    assert!(g_low > 0.0 && g_low.is_finite());

    // Equator with no turning point -> ier = 300
    let (_, ier_300) = dbaroc_growth_rate_1d(
        &u,
        &theta,
        &p,
        &t,
        0.0,
        2.0 * OMEGA / RADIUS,
        1,
        1,
        200,
        1.0,
    )
    .unwrap();
    assert_eq!(ier_300, 300);
}

#[test]
fn test_dbaroc_growth_rate_profiles_f_and_c_order_and_parallel() {
    let source_p = [20000.0, 40000.0, 60000.0, 80000.0, 100000.0];
    let nlev_in = source_p.len();
    let nlev_out = 5;
    let nprofile = 8; // >= 4 so parallel profile path runs when work >= threshold

    let mut u_rows = vec![vec![0.0; nprofile]; nlev_in];
    let mut t_rows = vec![vec![0.0; nprofile]; nlev_in];
    let mut p_tgt_rows = vec![vec![0.0; nprofile]; nlev_out];
    let mut f_cor = vec![0.0; nprofile];
    let mut beta = vec![0.0; nprofile];
    let mut zonal_len = vec![1.0; nprofile];

    for col in 0..nprofile {
        let lat = 35.0 + 3.0 * (col as f64);
        let rad = lat * DEG_TO_RAD;
        f_cor[col] = 2.0 * OMEGA * rad.sin();
        beta[col] = 2.0 * OMEGA * rad.cos() / RADIUS;
        zonal_len[col] = 2.0 * PI * RADIUS * rad.cos();

        let p_top = if col == 3 {
            10000.0
        } else {
            20000.0 + 1000.0 * (col as f64)
        };
        for k in 0..nlev_in {
            u_rows[k][col] = 8.0 + 7.5 * (k as f64) + 0.5 * (col as f64);
            t_rows[k][col] = 220.0 + 17.0 * (k as f64);
        }
        for (k, p_row) in p_tgt_rows.iter_mut().enumerate() {
            p_row[col] = p_top + (100000.0 - p_top) * (k as f64) / ((nlev_out - 1) as f64);
        }
    }

    let u_f = to_f_order(&u_rows);
    let t_f = to_f_order(&t_rows);
    let p_f = to_f_order(&p_tgt_rows);

    let mut growth_f = vec![0.0; nprofile];
    let mut ier_f = vec![0; nprofile];
    dbaroc_growth_rate_profiles(
        &u_f,
        &t_f,
        &source_p,
        &p_f,
        &f_cor,
        &beta,
        2,
        1,
        1,
        200,
        &zonal_len,
        &mut growth_f,
        &mut ier_f,
        nlev_in,
        nprofile,
        nlev_out,
    )
    .unwrap();

    // Profile 3 has p_top=10000 < 20000 => ier = 100 (interpolation out of range)
    assert_eq!(ier_f[3], 100);
    assert!(growth_f[3].is_nan());
    for col in 0..nprofile {
        if col != 3 {
            assert_eq!(ier_f[col], 0, "col={col}");
            assert!(growth_f[col] > 0.0 && growth_f[col].is_finite());
        }
    }

    // Verify C-order zero-copy layout produces identical results
    let u_c = to_c_order(&u_rows);
    let t_c = to_c_order(&t_rows);
    let p_c = to_c_order(&p_tgt_rows);
    let mut growth_c: Vec<MaybeUninit<f64>> = vec![MaybeUninit::uninit(); nprofile];
    let mut ier_c: Vec<MaybeUninit<i32>> = vec![MaybeUninit::uninit(); nprofile];

    dbaroc_growth_rate_profiles_layout_uninit(
        ProfileMatrixView {
            data: &u_c,
            nlev: nlev_in,
            nprofile,
            is_f_order: false,
        },
        ProfileMatrixView {
            data: &t_c,
            nlev: nlev_in,
            nprofile,
            is_f_order: false,
        },
        &source_p,
        ProfileMatrixView {
            data: &p_c,
            nlev: nlev_out,
            nprofile,
            is_f_order: false,
        },
        &f_cor,
        &beta,
        2,
        1,
        1,
        200,
        &zonal_len,
        &mut growth_c,
        &mut ier_c,
    )
    .unwrap();

    for col in 0..nprofile {
        // SAFETY: `dbaroc_growth_rate_c_order_uninit` initialized all `nprofile` entries.
        let (gc, ic) = unsafe { (growth_c[col].assume_init(), ier_c[col].assume_init()) };
        assert_eq!(ic, ier_f[col]);
        if ic == 0 {
            assert!((gc - growth_f[col]).abs() <= 1e-15);
        } else {
            assert!(gc.is_nan());
        }
    }
}

#[test]
fn test_finalize_helpers_edge_cases() {
    let (g, ier) = finalize_barot_growth(&[f64::NAN, f64::NAN]);
    assert_eq!(ier, 200);
    assert!(g.is_nan());

    // Monotonic increasing => no turning point => ier = 300
    let mut growth_scratch = [0.0; 3];
    let (g, ier) =
        baroc::finalize_baroc_growth_with_scratch(&[1.0, 2.0, 3.0], 1, &mut growth_scratch);
    assert_eq!(ier, 300);
    assert!(g.is_nan());

    let mut smoothed = [0.0; 3];
    barot::apply_centered_running_mean_unchecked(&[1.0, f64::NAN, 3.0], 3, &mut smoothed);
    assert!((smoothed[0] - 1.0).abs() < 1e-14);
    assert!((smoothed[1] - 2.0).abs() < 1e-14);
    assert!((smoothed[2] - 3.0).abs() < 1e-14);
}

#[test]
fn test_fast_eig_matches_qz_across_baroc_and_barot() {
    // Compare fast tridiagonal-to-Hessenberg-QR path directly against full EISPACK QZ
    let nlev = 17usize;
    let pressure: Vec<f64> = (0..nlev)
        .map(|i| 10000.0 + (90000.0 * i as f64) / ((nlev - 1) as f64))
        .collect();
    let temperature: Vec<f64> = pressure
        .iter()
        .map(|&p| 215.0 + 75.0 * (p / 100000.0).powf(0.28))
        .collect();
    let u: Vec<f64> = (0..nlev)
        .map(|i| 45.0 - 40.0 * (i as f64) / ((nlev - 1) as f64))
        .collect();
    let theta: Vec<f64> = temperature
        .iter()
        .zip(pressure.iter())
        .map(|(&t, &p)| t * (REFERENCE_PRESSURE_PA / p).powf(KAPPA))
        .collect();
    let lat_rad = 45.0 * DEG_TO_RAD;
    let f_cor = 2.0 * OMEGA * lat_rad.sin();
    let beta = 2.0 * OMEGA * lat_rad.cos() / RADIUS;

    let off = nlev - 1;
    let mut dz1 = vec![0.0; off];
    let mut dz2 = vec![0.0; nlev];
    for i in 0..off {
        dz1[i] = (pressure[i + 1] + pressure[i]) * 0.5;
    }
    dz2[0] = pressure[1] - pressure[0];
    for i in 1..off {
        dz2[i] = dz1[i] - dz1[i - 1];
    }
    dz2[off] = pressure[off] - pressure[off - 1];
    let f2 = f_cor * f_cor;
    let mut nz = vec![0.0; off];
    for i in 0..off {
        let rho_i = pressure[i] / (GAS_CONSTANT_DRY * temperature[i]);
        nz[i] = -((theta[i + 1] - theta[i]) / (rho_i * theta[i]));
    }
    let mut ad = vec![0.0; nlev];
    let mut al = vec![0.0; off];
    let mut au = vec![0.0; off];
    let mut bd = vec![0.0; nlev];
    let mut bl = vec![0.0; off];
    let mut bu = vec![0.0; off];
    ad[0] = beta + u[0] * f2 / dz2[0] * (-1.0 / nz[0]) - f2 / dz2[0] * ((u[1] - u[0]) / nz[0]);
    bd[0] = f2 / dz2[0] * (-1.0 / nz[0]);
    au[0] = u[0] * f2 / (dz2[0] * nz[0]);
    bu[0] = f2 / (dz2[0] * nz[0]);
    for n in 1..off {
        al[n - 1] = u[n] * f2 / (dz2[n] * nz[n - 1]);
        au[n] = u[n] * f2 / (dz2[n] * nz[n]);
        ad[n] = beta + u[n] * f2 / dz2[n] * (-1.0 / nz[n - 1] - 1.0 / nz[n])
            - f2 / dz2[n] * (((u[n - 1] - u[n]) / nz[n - 1]) - ((u[n] - u[n + 1]) / nz[n]));
        bl[n - 1] = f2 / (dz2[n] * nz[n - 1]);
        bu[n] = f2 / (dz2[n] * nz[n]);
        bd[n] = f2 / dz2[n] * (-1.0 / nz[n - 1] - 1.0 / nz[n]);
    }
    al[off - 1] = u[off] * f2 / (dz2[off] * nz[off - 1]);
    bl[off - 1] = f2 / (dz2[off] * nz[off - 1]);
    ad[off] = beta + u[off] * f2 / dz2[off] * (-1.0 / nz[off - 1])
        - f2 / dz2[off] * ((u[off - 1] - u[off]) / nz[off - 1]);
    bd[off] = f2 / dz2[off] * (-1.0 / nz[off - 1]);

    let mut scratch = eig::FastEigScratch::with_order(nlev);
    let mut a_qz = vec![0.0; nlev * nlev];
    let mut b_qz = vec![0.0; nlev * nlev];
    let mut alfr = vec![0.0; nlev];
    let mut alfi = vec![0.0; nlev];
    let mut beta_v = vec![0.0; nlev];

    for k in 0..200 {
        let kval = (k as f64) * WAVENUMBER_STEP;
        let g_fast = eig::solve_tridiag_mode_fast(
            nlev,
            &u,
            &ad,
            &al,
            &au,
            &bd,
            &bl,
            &bu,
            kval,
            &mut scratch,
        )
        .unwrap();

        let kval2 = kval * kval;
        let kval3 = kval2 * kval;
        a_qz.fill(0.0);
        b_qz.fill(0.0);
        for i in 0..nlev {
            a_qz[i * nlev + i] = kval * ad[i] - kval3 * u[i];
            b_qz[i * nlev + i] = bd[i] - kval2;
        }
        for i in 0..off {
            a_qz[i * nlev + i + 1] = kval * al[i];
            a_qz[(i + 1) * nlev + i] = kval * au[i];
            b_qz[i * nlev + i + 1] = bl[i];
            b_qz[(i + 1) * nlev + i] = bu[i];
        }
        let (g_qz, info) = generalized_eig_max_imag(
            nlev,
            &mut a_qz,
            &mut b_qz,
            &mut alfr,
            &mut alfi,
            &mut beta_v,
        )
        .unwrap();
        assert_eq!(info, 0);
        let diff = (g_fast - g_qz).abs();
        let tol = 1e-14 + 1e-11 * g_qz.abs();
        assert!(
            diff <= tol,
            "k={k}: g_fast={g_fast}, g_qz={g_qz}, diff={diff}, tol={tol}"
        );
    }
}

#[test]
fn test_baroc_wavenumber_count_bounds_and_fallible_scratch() {
    let p = [100000.0, 85000.0, 50000.0];
    let t = [290.0, 280.0, 260.0];
    let u = [5.0, 10.0, 20.0];
    let theta = [290.0, 295.0, 310.0];

    // Oversized wavenumber_count is rejected before allocation
    for &bad in &[MAX_WAVENUMBER_COUNT + 1, i32::MAX] {
        let err =
            dbaroc_growth_rate_1d(&u, &theta, &p, &t, 1e-4, 1.6e-11, 1, 1, bad, 1.0).unwrap_err();
        assert!(err.contains("wavenumber_count"), "unexpected err: {err}");
        assert!(!is_alloc_error(&err));
    }

    // Legacy ier=3 behavior is preserved for wavenumber_count < 2
    for &small in &[-5, 0, 1] {
        let (g, ier) =
            dbaroc_growth_rate_1d(&u, &theta, &p, &t, 1e-4, 1.6e-11, 1, 1, small, 1.0).unwrap();
        assert_eq!(ier, 3);
        assert!(g.is_nan());
    }

    // Batched profiles reject oversized wavenumber_count for both sequential and parallel counts
    for nprofile in [0usize, 1, 4] {
        let u_in = vec![10.0; 3 * nprofile];
        let t_in = vec![280.0; 3 * nprofile];
        let tgt_p = vec![85000.0; 3 * nprofile];
        let f_cor = vec![1e-4; nprofile];
        let beta = vec![1.6e-11; nprofile];
        let zlen = vec![1.0; nprofile];
        let mut growth = vec![0.0; nprofile];
        let mut ier = vec![0; nprofile];

        for &bad in &[MAX_WAVENUMBER_COUNT + 1, i32::MAX] {
            let err = dbaroc_growth_rate_profiles(
                &u_in,
                &t_in,
                &p,
                &tgt_p,
                &f_cor,
                &beta,
                1,
                1,
                1,
                bad,
                &zlen,
                &mut growth,
                &mut ier,
                3,
                nprofile,
                3,
            )
            .unwrap_err();
            assert!(err.contains("wavenumber_count"), "unexpected err: {err}");
        }
    }

    // Fallible scratch allocation returns an allocation error instead of aborting
    let oom_1d = Baroc1dScratch::with_capacities(5, usize::MAX / 8).unwrap_err();
    assert!(
        is_alloc_error(&oom_1d),
        "expected alloc error, got: {oom_1d}"
    );

    let oom_prof = BarocProfileScratch::with_capacities(5, 5, usize::MAX / 8).unwrap_err();
    assert!(
        is_alloc_error(&oom_prof),
        "expected alloc error, got: {oom_prof}"
    );
}
