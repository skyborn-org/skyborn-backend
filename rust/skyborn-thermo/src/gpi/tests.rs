#![allow(clippy::excessive_precision)]

use std::mem::MaybeUninit;

use super::*;

const REF_PRESSURE: [f32; 31] = [
    1000.0, 975.0, 950.0, 925.0, 900.0, 875.0, 850.0, 825.0, 800.0, 775.0, 750.0, 725.0, 700.0,
    650.0, 600.0, 550.0, 500.0, 450.0, 400.0, 350.0, 300.0, 250.0, 200.0, 150.0, 100.0, 70.0, 50.0,
    40.0, 30.0, 20.0, 10.0,
];
const REF_TEMPERATURE: [f32; 31] = [
    293.88763, 291.75888, 291.1573, 293.55966, 294.65005, 294.286, 293.2548, 291.79144, 290.23657,
    288.49313, 286.61826, 284.711, 282.7347, 278.97507, 275.20212, 271.2525, 267.10474, 262.72827,
    257.18222, 250.52026, 242.07008, 231.6812, 218.98672, 205.27437, 194.63583, 198.26859,
    206.55276, 210.16296, 214.18282, 220.24586, 230.28867,
];
const REF_MIXING_RATIO: [f32; 31] = [
    1.3553351e-02,
    1.3145609e-02,
    1.1686340e-02,
    9.6715530e-03,
    9.8413313e-03,
    9.4759287e-03,
    9.3629621e-03,
    9.3664555e-03,
    9.0157352e-03,
    8.8141104e-03,
    8.6447019e-03,
    8.1797363e-03,
    7.4918712e-03,
    6.0313386e-03,
    4.6655103e-03,
    3.5558715e-03,
    2.3869141e-03,
    1.4301763e-03,
    8.4419337e-04,
    4.0377824e-04,
    2.0452886e-04,
    1.0052809e-04,
    4.0650654e-05,
    9.5531608e-06,
    3.0853794e-06,
    2.7602934e-06,
    2.5137867e-06,
    2.5053700e-06,
    2.5645911e-06,
    2.6952043e-06,
    2.8689381e-06,
];

#[test]
fn test_weak_pi_reference_profile_diagnostics() {
    let diag = calculate_pi_profile_diagnostics(
        296.59235,
        101230.06,
        &REF_PRESSURE,
        &REF_TEMPERATURE,
        &REF_MIXING_RATIO,
        REF_PRESSURE.len(),
        0,
        0.9,
    )
    .unwrap();

    assert_eq!(diag.error_flag, 1);
    assert!((diag.min_pressure - 1011.89518).abs() < 2e-3);
    assert!((diag.max_wind - 5.38697).abs() < 2e-3);
    assert!((diag.outflow_temp - 231.67411).abs() < 2e-3);
    assert!((diag.outflow_level - 249.97206).abs() < 2e-3);
    assert!((diag.lnckcd - 0.9_f32.ln()).abs() < 1e-6);
    assert!((diag.lnpi - (diag.lneff + diag.lndiseq + diag.lnckcd)).abs() < 1e-5);
}

#[test]
fn test_single_profile_and_cold_sst_flag() {
    let p = [1000.0_f32, 850.0, 700.0, 500.0];
    let t = [300.0_f32, 285.0, 270.0, 250.0];
    let q = [0.012_f32, 0.008, 0.005, 0.003];

    let warm = calculate_pi_single_profile(300.0, 101325.0, &p, &t, &q, 4).unwrap();
    assert_eq!(warm.error_flag, 1);
    assert!(warm.min_pressure > 800.0 && warm.min_pressure < 1020.0);
    assert!(warm.max_wind > 0.0);

    let cold = calculate_pi_single_profile(275.0, 101325.0, &p, &t, &q, 4).unwrap();
    assert_eq!(cold.error_flag, 0);
    assert_eq!(cold.min_pressure, UNDEF);
    assert_eq!(cold.max_wind, UNDEF);
}

#[test]
fn test_cape_solver_behavior() {
    let p = [1000.0_f32, 850.0, 700.0, 500.0, 300.0];
    let t = [300.0_f32, 289.0, 277.0, 258.0, 232.0];
    let q = [0.018_f32, 0.011, 0.006, 0.002, 0.0003];

    let res = cape(302.0, 0.020, 1000.0, &t, &q, &p, 5, 0.0).unwrap();
    assert_eq!(res.error_flag, 1);
    assert!(res.cape > 0.0);
    assert!(res.outflow_level > 0.0 && res.outflow_level <= 1000.0);

    // Dry/cold parcel returns error_flag == 0 and cape == 0
    let dry = cape(190.0, 1e-8, 1000.0, &t, &q, &p, 5, 0.0).unwrap();
    assert_eq!(dry.error_flag, 0);
    assert_eq!(dry.cape, 0.0);
}

#[test]
fn test_gridded_3d_cold_and_missing_parity() {
    let nlat = 2;
    let nlon = 3;
    let p = [1000.0_f32, 850.0, 700.0, 500.0];
    let num_levels = p.len();
    let mut sst = vec![300.0_f32; nlat * nlon];
    sst[0] = UNDEF;
    sst[1] = 270.0; // cold
    let psl = vec![101000.0_f32; nlat * nlon];

    let mut temp = vec![0.0_f32; nlat * nlon * num_levels];
    let mut mixr = vec![0.0_f32; nlat * nlon * num_levels];
    let t_prof = [300.0_f32, 285.0, 270.0, 250.0];
    let q_prof = [0.014_f32, 0.009, 0.005, 0.002];
    for col in 0..(nlat * nlon) {
        for k in 0..num_levels {
            temp[col * num_levels + k] = t_prof[k];
            mixr[col * num_levels + k] = q_prof[k];
        }
    }
    // Make column 2 have subsurface UNDEF at surface level 0 -> starts at 850 hPa
    temp[2 * num_levels] = UNDEF;

    let mut min_p = vec![MaybeUninit::<f32>::uninit(); nlat * nlon];
    let mut max_w = vec![MaybeUninit::<f32>::uninit(); nlat * nlon];
    let err = calculate_pi_gridded_with_missing_uninit(
        &sst, &psl, &p, &temp, &mixr, nlat, nlon, num_levels, &mut min_p, &mut max_w,
    )
    .unwrap();
    assert_eq!(err, 1);
    // SAFETY: `calculate_pi_gridded_with_missing_uninit` initialized all `nlat * nlon` entries.
    let (mp0, mw0, mp1, mw1, mp2, mp3) = unsafe {
        (
            min_p[0].assume_init(),
            max_w[0].assume_init(),
            min_p[1].assume_init(),
            max_w[1].assume_init(),
            min_p[2].assume_init(),
            min_p[3].assume_init(),
        )
    };
    assert_eq!(mp0, UNDEF);
    assert_eq!(mw0, UNDEF);
    assert_eq!(mp1, UNDEF);
    assert_eq!(mw1, UNDEF);
    assert!(mp2 > 800.0 && mp2 < 1020.0);
    assert!(mp3 > 800.0 && mp3 < 1020.0);

    // All-cold grid still reports error_flag == 1
    let cold_sst = vec![270.0_f32; nlat * nlon];
    let cold_err = calculate_pi_gridded_data_uninit(
        &cold_sst, &psl, &p, &temp, &mixr, nlat, nlon, num_levels, &mut min_p, &mut max_w,
    )
    .unwrap();
    assert_eq!(cold_err, 1);
    assert!(min_p.iter().all(|v| {
        // SAFETY: `calculate_pi_gridded_data_uninit` initialized all `nlat * nlon` entries.
        unsafe { v.assume_init() == UNDEF }
    }));
}

#[test]
fn test_4d_parallel_matches_single_profile() {
    // Large enough to trigger Rayon parallel path (>= PAR_WORK_THRESHOLD)
    let num_times = 10;
    let nlat = 10;
    let nlon = 10;
    let num_levels = REF_PRESSURE.len();
    let n_surf = num_times * nlat * nlon;

    let mut sst = vec![296.59235_f32; n_surf];
    sst[0] = UNDEF;
    let psl = vec![101230.06_f32; n_surf];
    let mut temp = vec![0.0_f32; n_surf * num_levels];
    let mut mixr = vec![0.0_f32; n_surf * num_levels];
    for col in 0..(nlat * nlon) {
        for k in 0..num_levels {
            for t in 0..num_times {
                let idx = (col * num_levels + k) * num_times + t;
                temp[idx] = REF_TEMPERATURE[k];
                mixr[idx] = REF_MIXING_RATIO[k];
            }
        }
    }

    let mut min_p = vec![MaybeUninit::<f32>::uninit(); n_surf];
    let mut max_w = vec![MaybeUninit::<f32>::uninit(); n_surf];
    let mut t0 = vec![MaybeUninit::<f32>::uninit(); n_surf];
    let mut otl = vec![MaybeUninit::<f32>::uninit(); n_surf];
    let mut lnpi = vec![MaybeUninit::<f32>::uninit(); n_surf];
    let mut lneff = vec![MaybeUninit::<f32>::uninit(); n_surf];
    let mut lndiseq = vec![MaybeUninit::<f32>::uninit(); n_surf];

    let (err, lnckcd) = calculate_pi_4d_diagnostics_with_missing_uninit(
        &sst,
        &psl,
        &REF_PRESSURE,
        &temp,
        &mixr,
        nlat,
        nlon,
        num_levels,
        num_times,
        0,
        0.9,
        &mut min_p,
        &mut max_w,
        &mut t0,
        &mut otl,
        &mut lnpi,
        &mut lneff,
        &mut lndiseq,
    )
    .unwrap();

    assert_eq!(err, 1);
    assert!((lnckcd - 0.9_f32.ln()).abs() < 1e-6);
    // SAFETY: `calculate_pi_4d_diagnostics_with_missing_uninit` initialized all `n_surf` entries.
    let (mp0, mw0, mp1, mw1, t0_last, otl_last) = unsafe {
        (
            min_p[0].assume_init(),
            max_w[0].assume_init(),
            min_p[1].assume_init(),
            max_w[1].assume_init(),
            t0[n_surf - 1].assume_init(),
            otl[n_surf - 1].assume_init(),
        )
    };
    assert_eq!(mp0, UNDEF);
    assert_eq!(mw0, UNDEF);
    assert!((mp1 - 1011.89518).abs() < 2e-3);
    assert!((mw1 - 5.38697).abs() < 2e-3);
    assert!((t0_last - 231.67411).abs() < 2e-3);
    assert!((otl_last - 249.97206).abs() < 2e-3);
}

#[test]
fn test_cape_jmin_ignores_levels_below_parcel() {
    let p = [1000.0_f32, 950.0, 925.0, 850.0, 700.0, 500.0, 300.0, 150.0];
    let t_base = [298.0_f32, 294.0, 291.5, 286.0, 275.0, 256.0, 230.0, 204.0];
    let q_base = [
        0.016_f32, 0.014, 0.013, 0.010, 0.006, 0.002, 0.0003, 0.00002,
    ];

    let mut t_pert = t_base;
    let mut q_pert = q_base;
    // Perturb levels strictly below the parcel (P > 940.0 hPa)
    t_pert[0] += 8.0;
    t_pert[1] -= 6.0;
    q_pert[0] = 0.025;
    q_pert[1] = 0.002;

    let res_base = cape(301.0, 0.020, 940.0, &t_base, &q_base, &p, p.len(), 0.0).unwrap();
    let res_pert = cape(301.0, 0.020, 940.0, &t_pert, &q_pert, &p, p.len(), 0.0).unwrap();
    assert_eq!(res_base.error_flag, 1);
    assert!(res_base.cape > 0.0);
    assert_eq!(res_base.cape, res_pert.cape);
    assert_eq!(res_base.outflow_temp, res_pert.outflow_temp);
    assert_eq!(res_base.outflow_level, res_pert.outflow_level);

    // Buoyant only at jmin (level 2 = 925 hPa, all higher levels cold) -> zero CAPE
    let t_cap = [298.0_f32, 294.0, 280.0, 315.0, 310.0, 300.0, 290.0, 280.0];
    let res_zero = cape(301.0, 0.020, 940.0, &t_cap, &q_base, &p, p.len(), 0.0).unwrap();
    assert_eq!(res_zero.error_flag, 1);
    assert_eq!(res_zero.cape, 0.0);
    assert_eq!(res_zero.outflow_level, 0.0);
}

#[test]
fn test_c_order_matches_f_order_3d_and_4d() {
    let num_times = 4;
    let nlat = 5;
    let nlon = 6;
    let num_levels = REF_PRESSURE.len();
    let n_plane = nlat * nlon;
    let n_surf = num_times * n_plane;

    // Build 3D F-order and C-order
    let mut sst_3f = vec![296.59235_f32; n_plane];
    sst_3f[3] = UNDEF;
    let psl_3f = vec![101230.06_f32; n_plane];
    let mut temp_3f = vec![0.0_f32; n_plane * num_levels];
    let mut mixr_3f = vec![0.0_f32; n_plane * num_levels];
    let mut sst_3c = vec![0.0_f32; n_plane];
    let mut psl_3c = vec![0.0_f32; n_plane];
    let mut temp_3c = vec![0.0_f32; num_levels * n_plane];
    let mut mixr_3c = vec![0.0_f32; num_levels * n_plane];

    for j in 0..nlon {
        for i in 0..nlat {
            let col_f = j * nlat + i;
            let pt_c = i * nlon + j;
            sst_3c[pt_c] = sst_3f[col_f];
            psl_3c[pt_c] = psl_3f[col_f];
            for k in 0..num_levels {
                let t_val = REF_TEMPERATURE[k] + 0.1 * (i as f32) - 0.05 * (j as f32);
                let q_val = REF_MIXING_RATIO[k];
                temp_3f[col_f * num_levels + k] = t_val;
                mixr_3f[col_f * num_levels + k] = q_val;
                temp_3c[k * n_plane + pt_c] = t_val;
                mixr_3c[k * n_plane + pt_c] = q_val;
            }
        }
    }
    // Subsurface missing on point (i=1, j=2)
    let col_sub_f = 2 * nlat + 1;
    let pt_sub_c = nlon + 2;
    temp_3f[col_sub_f * num_levels] = UNDEF;
    temp_3c[pt_sub_c] = UNDEF;

    let mut mp_3f = vec![MaybeUninit::uninit(); n_plane];
    let mut mw_3f = vec![MaybeUninit::uninit(); n_plane];
    let mut mp_3c = vec![MaybeUninit::uninit(); n_plane];
    let mut mw_3c = vec![MaybeUninit::uninit(); n_plane];
    let ef_f = calculate_pi_gridded_with_missing_uninit(
        &sst_3f,
        &psl_3f,
        &REF_PRESSURE,
        &temp_3f,
        &mixr_3f,
        nlat,
        nlon,
        num_levels,
        &mut mp_3f,
        &mut mw_3f,
    )
    .unwrap();
    let ef_c = calculate_pi_gridded_with_missing_c_uninit(
        &sst_3c,
        &psl_3c,
        &REF_PRESSURE,
        &temp_3c,
        &mixr_3c,
        nlat,
        nlon,
        num_levels,
        &mut mp_3c,
        &mut mw_3c,
    )
    .unwrap();
    assert_eq!(ef_f, ef_c);
    for j in 0..nlon {
        for i in 0..nlat {
            let col_f = j * nlat + i;
            let pt_c = i * nlon + j;
            // SAFETY: Both 3D GPI buffers were initialized by the preceding calls.
            unsafe {
                assert_eq!(mp_3f[col_f].assume_init(), mp_3c[pt_c].assume_init());
                assert_eq!(mw_3f[col_f].assume_init(), mw_3c[pt_c].assume_init());
            }
        }
    }

    // Build 4D F-order and C-order
    let mut sst_4f = vec![296.59235_f32; n_surf];
    sst_4f[0] = UNDEF;
    let psl_4f = vec![101230.06_f32; n_surf];
    let mut temp_4f = vec![0.0_f32; n_surf * num_levels];
    let mut mixr_4f = vec![0.0_f32; n_surf * num_levels];
    let mut sst_4c = vec![0.0_f32; n_surf];
    let mut psl_4c = vec![0.0_f32; n_surf];
    let mut temp_4c = vec![0.0_f32; n_surf * num_levels];
    let mut mixr_4c = vec![0.0_f32; n_surf * num_levels];

    for j in 0..nlon {
        for i in 0..nlat {
            let col_f = j * nlat + i;
            let pt_c = i * nlon + j;
            for t in 0..num_times {
                let idx_f = col_f * num_times + t;
                let idx_c = t * n_plane + pt_c;
                sst_4c[idx_c] = sst_4f[idx_f];
                psl_4c[idx_c] = psl_4f[idx_f];
                for k in 0..num_levels {
                    let t_val = REF_TEMPERATURE[k] + 0.05 * (t as f32) + 0.03 * (i as f32);
                    let q_val = REF_MIXING_RATIO[k];
                    temp_4f[(col_f * num_levels + k) * num_times + t] = t_val;
                    mixr_4f[(col_f * num_levels + k) * num_times + t] = q_val;
                    temp_4c[(t * num_levels + k) * n_plane + pt_c] = t_val;
                    mixr_4c[(t * num_levels + k) * n_plane + pt_c] = q_val;
                }
            }
        }
    }

    let mut mp_4f = vec![MaybeUninit::uninit(); n_surf];
    let mut mw_4f = vec![MaybeUninit::uninit(); n_surf];
    let mut mp_4c = vec![MaybeUninit::uninit(); n_surf];
    let mut mw_4c = vec![MaybeUninit::uninit(); n_surf];
    let (ef4_f, lnck_f) = {
        let mut t0 = vec![MaybeUninit::uninit(); n_surf];
        let mut otl = vec![MaybeUninit::uninit(); n_surf];
        let mut lnpi = vec![MaybeUninit::uninit(); n_surf];
        let mut lneff = vec![MaybeUninit::uninit(); n_surf];
        let mut lnd = vec![MaybeUninit::uninit(); n_surf];
        calculate_pi_4d_diagnostics_with_missing_uninit(
            &sst_4f,
            &psl_4f,
            &REF_PRESSURE,
            &temp_4f,
            &mixr_4f,
            nlat,
            nlon,
            num_levels,
            num_times,
            0,
            0.9,
            &mut mp_4f,
            &mut mw_4f,
            &mut t0,
            &mut otl,
            &mut lnpi,
            &mut lneff,
            &mut lnd,
        )
        .unwrap()
    };
    let (ef4_c, lnck_c) = {
        let mut t0 = vec![MaybeUninit::uninit(); n_surf];
        let mut otl = vec![MaybeUninit::uninit(); n_surf];
        let mut lnpi = vec![MaybeUninit::uninit(); n_surf];
        let mut lneff = vec![MaybeUninit::uninit(); n_surf];
        let mut lnd = vec![MaybeUninit::uninit(); n_surf];
        calculate_pi_4d_diagnostics_with_missing_c_uninit(
            &sst_4c,
            &psl_4c,
            &REF_PRESSURE,
            &temp_4c,
            &mixr_4c,
            nlat,
            nlon,
            num_levels,
            num_times,
            0,
            0.9,
            &mut mp_4c,
            &mut mw_4c,
            &mut t0,
            &mut otl,
            &mut lnpi,
            &mut lneff,
            &mut lnd,
        )
        .unwrap()
    };
    assert_eq!(ef4_f, ef4_c);
    assert_eq!(lnck_f, lnck_c);
    for j in 0..nlon {
        for i in 0..nlat {
            let col_f = j * nlat + i;
            let pt_c = i * nlon + j;
            for t in 0..num_times {
                let idx_f = col_f * num_times + t;
                let idx_c = t * n_plane + pt_c;
                // SAFETY: Both 4D GPI buffers were initialized by the preceding calls.
                unsafe {
                    assert_eq!(mp_4f[idx_f].assume_init(), mp_4c[idx_c].assume_init());
                    assert_eq!(mw_4f[idx_f].assume_init(), mw_4c[idx_c].assume_init());
                }
            }
        }
    }
}
