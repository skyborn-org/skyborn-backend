use std::mem::MaybeUninit;

use super::profile::sat_vapor_pressure_hpa;
use super::*;

fn sample_profile() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let p = vec![
        1000.0, 950.0, 900.0, 850.0, 800.0, 750.0, 700.0, 650.0, 600.0, 550.0, 500.0, 450.0, 400.0,
        350.0, 300.0, 250.0, 200.0, 150.0, 100.0,
    ];
    let t = vec![
        30.0, 29.0, 28.0, 27.0, 18.0, 15.0, 12.0, 9.0, 6.0, 3.0, 0.0, -4.0, -9.0, -15.0, -23.0,
        -33.0, -46.0, -64.0, -80.0,
    ];
    let td = vec![
        24.0, 23.0, 22.0, 21.0, 14.0, 11.0, 8.0, 5.0, 2.0, -1.0, -4.0, -8.0, -13.0, -19.0, -27.0,
        -37.0, -50.0, -68.0, -85.0,
    ];
    (p, t, td)
}

fn metpy_sounding() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let p = vec![
        1008.0, 1000.0, 950.0, 900.0, 850.0, 800.0, 750.0, 700.0, 650.0, 600.0, 550.0, 500.0,
        450.0, 400.0, 350.0, 300.0, 250.0, 200.0, 175.0, 150.0, 125.0, 100.0, 80.0, 70.0, 60.0,
        50.0, 40.0, 30.0, 25.0, 20.0,
    ];
    let t = vec![
        29.3, 28.1, 23.5, 20.9, 18.4, 15.9, 13.1, 10.1, 6.7, 3.1, -0.5, -4.5, -9.0, -14.8, -21.5,
        -29.7, -40.0, -52.4, -59.2, -66.5, -74.1, -78.5, -76.0, -71.6, -66.7, -61.3, -56.3, -51.7,
        -50.7, -47.5,
    ];
    let rh = vec![
        0.85, 0.65, 0.36, 0.39, 0.82, 0.72, 0.75, 0.86, 0.65, 0.22, 0.52, 0.66, 0.64, 0.20, 0.05,
        0.75, 0.76, 0.45, 0.25, 0.48, 0.76, 0.88, 0.56, 0.88, 0.39, 0.67, 0.15, 0.04, 0.94, 0.35,
    ];
    let td = t
        .iter()
        .zip(rh.iter())
        .map(|(&tc, &r)| {
            let es = sat_vapor_pressure_hpa(tc);
            let e = r * es;
            let l = (e / 6.112).ln();
            243.5 * l / (17.67 - l)
        })
        .collect();
    (p, t, td)
}

#[test]
fn cape_metpy_reference_and_stable() {
    let (p, t, td) = metpy_sounding();
    let res = cape_profile(&p, &t, &td).unwrap();
    assert!((res.cape - 4830.746).abs() / 4830.746 < 0.05);
    assert!(res.cin.abs() < 1.0);
    assert!((res.lfc_p - 913.55).abs() / 913.55 < 0.02);
    assert!((res.el_p - 112.25).abs() / 112.25 < 0.02);

    let stable_p = [1000.0, 900.0, 800.0, 700.0, 600.0, 500.0];
    let stable_t = [20.0, 18.0, 16.0, 14.0, 12.0, 10.0];
    let stable_td = [5.0, 3.0, 1.0, -1.0, -3.0, -5.0];
    let stable = cape_profile(&stable_p, &stable_t, &stable_td).unwrap();
    assert_eq!(stable.cape, 0.0);
    assert_eq!(stable.cin, 0.0);
    assert!(stable.lfc_p.is_nan());
    assert!(stable.el_p.is_nan());
}

#[test]
fn parcel_and_mu_consistency() {
    let (p, t, td) = sample_profile();
    let nlev = p.len();
    let mut out = vec![MaybeUninit::<f64>::uninit(); nlev];
    parcel_profile_into_uninit(&p, &t, &td, &mut out).unwrap();
    // SAFETY: `parcel_profile_into_uninit` initializes all `nlev` entries of `out`.
    let prof: Vec<f64> = out
        .into_iter()
        .map(|v| unsafe { v.assume_init() })
        .collect();
    assert!((prof[0] - t[0]).abs() < 1e-12);
    assert!(prof[nlev - 1].is_finite());

    let mup = most_unstable_parcel(&p, &t, &td, 300.0).unwrap();
    assert!(mup.index >= 0);
    let mu = mucape_profile(&p, &t, &td, 300.0).unwrap();
    assert!(mu.cape > 0.0);
}

#[test]
fn grid_fortran_corder_and_parallel_parity() {
    let (p, t, td) = sample_profile();
    let nlev = p.len();
    let nlat = 32usize;
    let nlon = 32usize; // 19 * 1024 = 19456 >= PAR_WORK_THRESHOLD
    let ncols = nlat * nlon;

    let mut p_f = Vec::with_capacity(nlev * ncols);
    let mut t_f = Vec::with_capacity(nlev * ncols);
    let mut td_f = Vec::with_capacity(nlev * ncols);
    for _ in 0..ncols {
        p_f.extend_from_slice(&p);
        t_f.extend_from_slice(&t);
        td_f.extend_from_slice(&td);
    }

    let mut p_c = vec![0.0; nlev * ncols];
    let mut t_c = vec![0.0; nlev * ncols];
    let mut td_c = vec![0.0; nlev * ncols];
    for k in 0..nlev {
        for col in 0..ncols {
            p_c[k * ncols + col] = p[k];
            t_c[k * ncols + col] = t[k];
            td_c[k * ncols + col] = td[k];
        }
    }

    let prof = cape_profile(&p, &t, &td).unwrap();

    let mut cape_f = vec![MaybeUninit::<f64>::uninit(); ncols];
    let mut cin_f = vec![MaybeUninit::<f64>::uninit(); ncols];
    let mut lfc_f = vec![MaybeUninit::<f64>::uninit(); ncols];
    let mut el_f = vec![MaybeUninit::<f64>::uninit(); ncols];
    cape_grid_with_order(
        nlev,
        nlat,
        nlon,
        None,
        GridInput3D::Fortran(&p_f),
        GridInput3D::Fortran(&t_f),
        GridInput3D::Fortran(&td_f),
        false,
        &mut cape_f,
        &mut cin_f,
        &mut lfc_f,
        &mut el_f,
    )
    .unwrap();

    let mut cape_c = vec![MaybeUninit::<f64>::uninit(); ncols];
    let mut cin_c = vec![MaybeUninit::<f64>::uninit(); ncols];
    let mut lfc_c = vec![MaybeUninit::<f64>::uninit(); ncols];
    let mut el_c = vec![MaybeUninit::<f64>::uninit(); ncols];
    cape_grid_with_order(
        nlev,
        nlat,
        nlon,
        None,
        GridInput3D::COrder(&p_c),
        GridInput3D::COrder(&t_c),
        GridInput3D::COrder(&td_c),
        false,
        &mut cape_c,
        &mut cin_c,
        &mut lfc_c,
        &mut el_c,
    )
    .unwrap();

    for idx in 0..ncols {
        // SAFETY: `cape_grid_with_order` initialized all `ncols` elements of both buffers.
        let (cf, cc) = unsafe { (cape_f[idx].assume_init(), cape_c[idx].assume_init()) };
        assert!((cf - prof.cape).abs() < 1e-12);
        assert!((cc - prof.cape).abs() < 1e-12);
    }

    // Also exercise heap scratch path (> 256 levels)
    let n_hi = 280usize;
    let p_hi: Vec<f64> = (0..n_hi)
        .map(|k| 1000.0 - 900.0 * (k as f64) / ((n_hi - 1) as f64))
        .collect();
    let t_hi: Vec<f64> = (0..n_hi)
        .map(|k| 30.0 - 110.0 * (k as f64) / ((n_hi - 1) as f64))
        .collect();
    let td_hi: Vec<f64> = t_hi.iter().map(|&v| v - 5.0).collect();
    let res_hi = cape_profile(&p_hi, &t_hi, &td_hi).unwrap();
    assert!(res_hi.cape.is_finite());
}

fn std_rk4_moist(p_start_pa: f64, t_start_k: f64, p_target_pa: f64) -> f64 {
    let dp_total = p_target_pa - p_start_pa;
    if dp_total.abs() < 1.0e-9 {
        return t_start_k;
    }
    let nstep = (dp_total.abs() / 200.0) as usize + 1;
    let h = dp_total / (nstep as f64);
    let mut p = p_start_pa;
    let mut t = t_start_k;
    let dt_dp = |pp: f64, tk: f64| -> f64 {
        let tc = tk - 273.15;
        let es = (6.112 * (17.67 * tc / (tc + 243.5)).exp() * 100.0)
            .max(1.0e-8)
            .min(0.99 * pp);
        let rs = 0.622 * es / (pp - es);
        let num = 287.05 * tk + 2.5e6 * rs;
        let den = 1004.0 + (2.5e6 * 2.5e6 * rs * 0.622) / (287.05 * tk * tk);
        (num / den) / pp
    };
    for _ in 0..nstep {
        let k1 = dt_dp(p, t);
        let k2 = dt_dp(p + 0.5 * h, t + 0.5 * h * k1);
        let k3 = dt_dp(p + 0.5 * h, t + 0.5 * h * k2);
        let k4 = dt_dp(p + h, t + h * k3);
        t += (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        p += h;
    }
    t
}

#[test]
fn shared_pressure_fast_math_and_layout_parity() {
    use crate::dcape::{dcape_grid_with_order, dcape_profile, GridInput3D as DcapeGrid};
    use crate::srh::{srh_grid_with_order, srh_profile, GridInput3D as SrhGrid};

    // 1. Verify fast_math RK4 parcel temperature matches std::f64::exp to < 1e-13 K
    let (p, t, td) = metpy_sounding();
    let t0_k = t[0] + 273.15;
    let td0_k = td[0] + 273.15;
    let tlcl_k = 56.0 + 1.0 / (1.0 / (td0_k - 56.0) + (t0_k / td0_k).ln() / 800.0);
    let plcl_hpa = p[0] * (tlcl_k / t0_k).powf(1004.0 / 287.05);
    let mut parcel_std = vec![0.0; p.len()];
    let mut k = 0usize;
    while k < p.len() && p[k] >= plcl_hpa {
        parcel_std[k] = t0_k * (p[k] / p[0]).powf(287.05 / 1004.0);
        k += 1;
    }
    if k < p.len() {
        parcel_std[k] = std_rk4_moist(plcl_hpa * 100.0, tlcl_k, p[k] * 100.0);
        for k2 in (k + 1)..p.len() {
            parcel_std[k2] = std_rk4_moist(p[k2 - 1] * 100.0, parcel_std[k2 - 1], p[k2] * 100.0);
        }
    }
    let mut parcel_fast = vec![MaybeUninit::<f64>::uninit(); p.len()];
    parcel_profile_into_uninit(&p, &t, &td, &mut parcel_fast).unwrap();
    for (i, slot) in parcel_fast.iter().enumerate() {
        // SAFETY: `parcel_profile_into_uninit` initialized all elements of `parcel_fast`.
        let got = unsafe { slot.assume_init() } + 273.15;
        assert!(
            (got - parcel_std[i]).abs() < 1e-12,
            "level {i}: got={got}, std={}",
            parcel_std[i]
        );
    }

    // 2. Verify Shared1D, COrder, Fortran, ascending pressure, and NaN parity across CAPE/MUCAPE/DCAPE/SRH
    let nlev = p.len();
    let nlat = 20usize;
    let nlon = 88usize; // 30 * 1760 = 52800 >= PAR_WORK_THRESHOLD
    let ncols = nlat * nlon;

    let mut p_c = vec![0.0; nlev * ncols];
    let mut t_c = vec![0.0; nlev * ncols];
    let mut td_c = vec![0.0; nlev * ncols];
    let mut p_f = vec![0.0; nlev * ncols];
    let mut t_f = vec![0.0; nlev * ncols];
    let mut td_f = vec![0.0; nlev * ncols];

    for j in 0..nlat {
        for i in 0..nlon {
            let col_c = j * nlon + i;
            let col_f = i * nlat + j;
            let dt = ((col_c % 19) as f64 - 9.0) * 0.15;
            let dtd = ((col_c % 11) as f64 - 5.0) * 0.12;
            for lev in 0..nlev {
                let tv = t[lev] + dt;
                let tdv = (td[lev] + dtd).min(tv - 0.5);
                p_c[lev * ncols + col_c] = p[lev];
                t_c[lev * ncols + col_c] = tv;
                td_c[lev * ncols + col_c] = tdv;
                p_f[col_f * nlev + lev] = p[lev];
                t_f[col_f * nlev + lev] = tv;
                td_f[col_f * nlev + lev] = tdv;
            }
        }
    }
    // Inject NaNs in a couple of columns to test fallback path inside SIMD batches
    t_c[2 * ncols + 5] = f64::NAN;
    let col_f_5 = 5 * nlat;
    t_f[col_f_5 * nlev + 2] = f64::NAN;
    td_c[4 * ncols + 17] = f64::NAN;
    let col_f_17 = 17 * nlat;
    td_f[col_f_17 * nlev + 4] = f64::NAN;

    let mut cape_f = vec![MaybeUninit::<f64>::uninit(); ncols];
    let mut cin_f = vec![MaybeUninit::<f64>::uninit(); ncols];
    let mut lfc_f = vec![MaybeUninit::<f64>::uninit(); ncols];
    let mut el_f = vec![MaybeUninit::<f64>::uninit(); ncols];
    cape_grid_with_order(
        nlev,
        nlat,
        nlon,
        None,
        GridInput3D::Fortran(&p_f),
        GridInput3D::Fortran(&t_f),
        GridInput3D::Fortran(&td_f),
        false,
        &mut cape_f,
        &mut cin_f,
        &mut lfc_f,
        &mut el_f,
    )
    .unwrap();

    let mut cape_c = vec![MaybeUninit::<f64>::uninit(); ncols];
    let mut cin_c = vec![MaybeUninit::<f64>::uninit(); ncols];
    let mut lfc_c = vec![MaybeUninit::<f64>::uninit(); ncols];
    let mut el_c = vec![MaybeUninit::<f64>::uninit(); ncols];
    cape_grid_with_order(
        nlev,
        nlat,
        nlon,
        Some(&p),
        GridInput3D::COrder(&[]),
        GridInput3D::COrder(&t_c),
        GridInput3D::COrder(&td_c),
        true,
        &mut cape_c,
        &mut cin_c,
        &mut lfc_c,
        &mut el_c,
    )
    .unwrap();

    let mut mu_f = vec![MaybeUninit::<f64>::uninit(); ncols];
    let mut mu_cin_f = vec![MaybeUninit::<f64>::uninit(); ncols];
    let mut mu_lfc_f = vec![MaybeUninit::<f64>::uninit(); ncols];
    let mut mu_el_f = vec![MaybeUninit::<f64>::uninit(); ncols];
    mucape_grid_with_order(
        nlev,
        nlat,
        nlon,
        None,
        GridInput3D::Fortran(&p_f),
        GridInput3D::Fortran(&t_f),
        GridInput3D::Fortran(&td_f),
        300.0,
        false,
        &mut mu_f,
        &mut mu_cin_f,
        &mut mu_lfc_f,
        &mut mu_el_f,
    )
    .unwrap();

    let mut mu_c = vec![MaybeUninit::<f64>::uninit(); ncols];
    let mut mu_cin_c = vec![MaybeUninit::<f64>::uninit(); ncols];
    let mut mu_lfc_c = vec![MaybeUninit::<f64>::uninit(); ncols];
    let mut mu_el_c = vec![MaybeUninit::<f64>::uninit(); ncols];
    mucape_grid_with_order(
        nlev,
        nlat,
        nlon,
        Some(&p),
        GridInput3D::COrder(&[]),
        GridInput3D::COrder(&t_c),
        GridInput3D::COrder(&td_c),
        300.0,
        true,
        &mut mu_c,
        &mut mu_cin_c,
        &mut mu_lfc_c,
        &mut mu_el_c,
    )
    .unwrap();

    let mut dc_f = vec![MaybeUninit::<f64>::uninit(); ncols];
    let mut dc_c = vec![MaybeUninit::<f64>::uninit(); ncols];
    dcape_grid_with_order(
        nlev,
        nlat,
        nlon,
        None,
        DcapeGrid::Fortran(&p_f),
        DcapeGrid::Fortran(&t_f),
        DcapeGrid::Fortran(&td_f),
        false,
        &mut dc_f,
    )
    .unwrap();
    dcape_grid_with_order(
        nlev,
        nlat,
        nlon,
        Some(&p),
        DcapeGrid::COrder(&[]),
        DcapeGrid::COrder(&t_c),
        DcapeGrid::COrder(&td_c),
        true,
        &mut dc_c,
    )
    .unwrap();

    // Check spot profiles against 1D profile functions
    for j in 0..nlat {
        for i in 0..nlon {
            let col_c = j * nlon + i;
            let col_f = i * nlat + j;
            // SAFETY: All grid output buffers above were fully initialized.
            let (cf, cc, mf, mc, df, dc) = unsafe {
                (
                    cape_f[col_f].assume_init(),
                    cape_c[col_c].assume_init(),
                    mu_f[col_f].assume_init(),
                    mu_c[col_c].assume_init(),
                    dc_f[col_f].assume_init(),
                    dc_c[col_c].assume_init(),
                )
            };
            assert!(
                (cf - cc).abs() <= 1e-12 + 1e-12 * cf.abs(),
                "cf={cf}, cc={cc}, i={i}, j={j}"
            );
            assert!(
                (mf - mc).abs() <= 1e-12 + 1e-12 * mf.abs(),
                "mf={mf}, mc={mc}, i={i}, j={j}"
            );
            assert!(
                (df - dc).abs() <= 1e-12 + 1e-12 * df.abs(),
                "df={df}, dc={dc}, i={i}, j={j}"
            );
            if col_c < 25 {
                let s = col_f * nlev;
                let cp =
                    cape_profile(&p_f[s..s + nlev], &t_f[s..s + nlev], &td_f[s..s + nlev]).unwrap();
                let mp = mucape_profile(
                    &p_f[s..s + nlev],
                    &t_f[s..s + nlev],
                    &td_f[s..s + nlev],
                    300.0,
                )
                .unwrap();
                let dp = dcape_profile(&p_f[s..s + nlev], &t_f[s..s + nlev], &td_f[s..s + nlev])
                    .unwrap();
                assert!(
                    (cf - cp.cape).abs() <= 1e-12 + 1e-12 * cp.cape.abs(),
                    "cf={cf}, cp={}",
                    cp.cape
                );
                assert!(
                    (mf - mp.cape).abs() <= 1e-12 + 1e-12 * mp.cape.abs(),
                    "mf={mf}, mp={}",
                    mp.cape
                );
                assert!(
                    (df - dp).abs() <= 1e-12 + 1e-12 * dp.abs(),
                    "df={df}, dp={dp}"
                );
            }
        }
    }

    // 3. Ascending pressure reversal parity
    let mut p_rev = p.clone();
    let mut t_rev = t.clone();
    let mut td_rev = td.clone();
    p_rev.reverse();
    t_rev.reverse();
    td_rev.reverse();
    let p_rev_f: Vec<f64> = (0..ncols).flat_map(|_| p_rev.iter().copied()).collect();
    let t_rev_f: Vec<f64> = (0..ncols).flat_map(|_| t_rev.iter().copied()).collect();
    let td_rev_f: Vec<f64> = (0..ncols).flat_map(|_| td_rev.iter().copied()).collect();
    cape_grid_with_order(
        nlev,
        nlat,
        nlon,
        None,
        GridInput3D::Fortran(&p_rev_f),
        GridInput3D::Fortran(&t_rev_f),
        GridInput3D::Fortran(&td_rev_f),
        false,
        &mut cape_f,
        &mut cin_f,
        &mut lfc_f,
        &mut el_f,
    )
    .unwrap();
    let expected_cape = cape_profile(&p, &t, &td).unwrap();
    // SAFETY: `cape_grid_with_order` initialized `cape_f[0]`.
    let rev_cape = unsafe { cape_f[0].assume_init() };
    assert!(
        (rev_cape - expected_cape.cape).abs() <= 1e-12 + 1e-12 * expected_cape.cape.abs(),
        "rev_cape={rev_cape}, expected={}",
        expected_cape.cape
    );

    // 4. SRH shared-1D and COrder parity
    let h1 = [250.0, 700.0, 1500.0, 3100.0, 5720.0, 7120.0];
    let u1 = [-1.0, 0.0, 2.0, 8.0, 16.0, 22.0];
    let v1 = [2.0, 7.0, 10.0, 13.0, 19.0, 10.0];
    let hn = h1.len();
    let mut u_c = vec![0.0; hn * ncols];
    let mut v_c = vec![0.0; hn * ncols];
    for lev in 0..hn {
        for col in 0..ncols {
            u_c[lev * ncols + col] = u1[lev];
            v_c[lev * ncols + col] = v1[lev];
        }
    }
    let mut pos_c = vec![MaybeUninit::<f64>::uninit(); ncols];
    let mut neg_c = vec![MaybeUninit::<f64>::uninit(); ncols];
    let mut tot_c = vec![MaybeUninit::<f64>::uninit(); ncols];
    srh_grid_with_order(
        hn,
        nlat,
        nlon,
        Some(&h1),
        SrhGrid::COrder(&[]),
        SrhGrid::COrder(&u_c),
        SrhGrid::COrder(&v_c),
        2000.0,
        250.0,
        6.0,
        8.0,
        true,
        &mut pos_c,
        &mut neg_c,
        &mut tot_c,
    )
    .unwrap();
    let srh_exp = srh_profile(&h1, &u1, &v1, 2000.0, 250.0, 6.0, 8.0).unwrap();
    // SAFETY: `srh_grid_with_order` initialized `pos_c` and `tot_c`.
    let (pos_100, tot_100) = unsafe { (pos_c[100].assume_init(), tot_c[100].assume_init()) };
    assert!((pos_100 - srh_exp.pos).abs() < 1e-12);
    assert!((tot_100 - srh_exp.total).abs() < 1e-12);
}

#[test]
fn cape_and_mucape_grid_driver_edge_cases() {
    let (p, _, _) = sample_profile();
    let nlev = p.len();

    // 1. ncols == 0 early return
    let mut empty_cape: Vec<MaybeUninit<f64>> = Vec::new();
    let mut empty_cin: Vec<MaybeUninit<f64>> = Vec::new();
    let mut empty_lfc: Vec<MaybeUninit<f64>> = Vec::new();
    let mut empty_el: Vec<MaybeUninit<f64>> = Vec::new();
    cape_grid_with_order(
        nlev,
        0,
        4,
        Some(&p),
        GridInput3D::COrder(&[]),
        GridInput3D::COrder(&[]),
        GridInput3D::COrder(&[]),
        true,
        &mut empty_cape,
        &mut empty_cin,
        &mut empty_lfc,
        &mut empty_el,
    )
    .unwrap();
    mucape_grid_with_order(
        nlev,
        4,
        0,
        Some(&p),
        GridInput3D::Fortran(&[]),
        GridInput3D::Fortran(&[]),
        GridInput3D::Fortran(&[]),
        300.0,
        false,
        &mut empty_cape,
        &mut empty_cin,
        &mut empty_lfc,
        &mut empty_el,
    )
    .unwrap();

    // 2. nlev < 2 fills all four output buffers with NaN
    let nlat = 2usize;
    let nlon = 3usize;
    let ncols = nlat * nlon;
    for small_nlev in [0usize, 1usize] {
        let p_small = vec![1000.0; small_nlev];
        let t_small = vec![25.0; small_nlev * ncols];
        let td_small = vec![20.0; small_nlev * ncols];

        let mut cape_out = vec![MaybeUninit::new(0.0); ncols];
        let mut cin_out = vec![MaybeUninit::new(0.0); ncols];
        let mut lfc_out = vec![MaybeUninit::new(0.0); ncols];
        let mut el_out = vec![MaybeUninit::new(0.0); ncols];
        cape_grid_with_order(
            small_nlev,
            nlat,
            nlon,
            Some(&p_small),
            GridInput3D::COrder(&[]),
            GridInput3D::COrder(&t_small),
            GridInput3D::COrder(&td_small),
            true,
            &mut cape_out,
            &mut cin_out,
            &mut lfc_out,
            &mut el_out,
        )
        .unwrap();
        for idx in 0..ncols {
            // SAFETY: `cape_grid_with_order` filled all four output buffers with NaN.
            unsafe {
                assert!(cape_out[idx].assume_init().is_nan());
                assert!(cin_out[idx].assume_init().is_nan());
                assert!(lfc_out[idx].assume_init().is_nan());
                assert!(el_out[idx].assume_init().is_nan());
            }
        }

        let mut mu_cape = vec![MaybeUninit::new(0.0); ncols];
        let mut mu_cin = vec![MaybeUninit::new(0.0); ncols];
        let mut mu_lfc = vec![MaybeUninit::new(0.0); ncols];
        let mut mu_el = vec![MaybeUninit::new(0.0); ncols];
        mucape_grid_with_order(
            small_nlev,
            nlat,
            nlon,
            Some(&p_small),
            GridInput3D::Fortran(&[]),
            GridInput3D::Fortran(&t_small),
            GridInput3D::Fortran(&td_small),
            300.0,
            false,
            &mut mu_cape,
            &mut mu_cin,
            &mut mu_lfc,
            &mut mu_el,
        )
        .unwrap();
        for idx in 0..ncols {
            // SAFETY: `mucape_grid_with_order` filled all four output buffers with NaN.
            unsafe {
                assert!(mu_cape[idx].assume_init().is_nan());
                assert!(mu_cin[idx].assume_init().is_nan());
                assert!(mu_lfc[idx].assume_init().is_nan());
                assert!(mu_el[idx].assume_init().is_nan());
            }
        }
    }

    // 3. Output buffer length errors
    let t_valid = vec![20.0; nlev * ncols];
    let td_valid = vec![15.0; nlev * ncols];
    let expected_err = "output buffers must have length nlat * nlon";
    for bad_buf in 0..4 {
        let len_for = |idx: usize| if idx == bad_buf { ncols - 1 } else { ncols };
        let mut b0 = vec![MaybeUninit::<f64>::uninit(); len_for(0)];
        let mut b1 = vec![MaybeUninit::<f64>::uninit(); len_for(1)];
        let mut b2 = vec![MaybeUninit::<f64>::uninit(); len_for(2)];
        let mut b3 = vec![MaybeUninit::<f64>::uninit(); len_for(3)];

        let err_cape = cape_grid_with_order(
            nlev,
            nlat,
            nlon,
            Some(&p),
            GridInput3D::COrder(&[]),
            GridInput3D::COrder(&t_valid),
            GridInput3D::COrder(&td_valid),
            true,
            &mut b0,
            &mut b1,
            &mut b2,
            &mut b3,
        )
        .unwrap_err();
        assert_eq!(err_cape, expected_err);

        let err_mucape = mucape_grid_with_order(
            nlev,
            nlat,
            nlon,
            Some(&p),
            GridInput3D::COrder(&[]),
            GridInput3D::COrder(&t_valid),
            GridInput3D::COrder(&td_valid),
            300.0,
            true,
            &mut b0,
            &mut b1,
            &mut b2,
            &mut b3,
        )
        .unwrap_err();
        assert_eq!(err_mucape, expected_err);
    }
}

#[test]
fn mucape_shared_pressure_sequential_over_512_cols() {
    let (p, t, td) = sample_profile();
    let nlev = p.len(); // 19
    let nlat = 20usize;
    let nlon = 30usize;
    let ncols = nlat * nlon; // 600 > 512, and 19 * 600 = 11_400 < PAR_WORK_THRESHOLD (16_384)
    assert!(ncols > 512);
    assert!(nlev * ncols < skyborn_core::PAR_WORK_THRESHOLD);

    let mut t_c = vec![0.0; nlev * ncols];
    let mut td_c = vec![0.0; nlev * ncols];
    let mut t_f = vec![0.0; nlev * ncols];
    let mut td_f = vec![0.0; nlev * ncols];

    for j in 0..nlat {
        for i in 0..nlon {
            let col_c = j * nlon + i;
            let col_f = i * nlat + j;
            let dt = ((col_c % 13) as f64 - 6.0) * 0.2;
            let dtd = ((col_c % 7) as f64 - 3.0) * 0.15;
            for lev in 0..nlev {
                let tv = t[lev] + dt;
                let tdv = (td[lev] + dtd).min(tv - 0.5);
                t_c[lev * ncols + col_c] = tv;
                td_c[lev * ncols + col_c] = tdv;
                t_f[col_f * nlev + lev] = tv;
                td_f[col_f * nlev + lev] = tdv;
            }
        }
    }

    let mut cape_c = vec![MaybeUninit::<f64>::uninit(); ncols];
    let mut cin_c = vec![MaybeUninit::<f64>::uninit(); ncols];
    let mut lfc_c = vec![MaybeUninit::<f64>::uninit(); ncols];
    let mut el_c = vec![MaybeUninit::<f64>::uninit(); ncols];
    mucape_grid_with_order(
        nlev,
        nlat,
        nlon,
        Some(&p),
        GridInput3D::COrder(&[]),
        GridInput3D::COrder(&t_c),
        GridInput3D::COrder(&td_c),
        300.0,
        true,
        &mut cape_c,
        &mut cin_c,
        &mut lfc_c,
        &mut el_c,
    )
    .unwrap();

    // Also test mismatched layout: C-order inputs into Fortran-order outputs
    let mut cape_f = vec![MaybeUninit::<f64>::uninit(); ncols];
    let mut cin_f = vec![MaybeUninit::<f64>::uninit(); ncols];
    let mut lfc_f = vec![MaybeUninit::<f64>::uninit(); ncols];
    let mut el_f = vec![MaybeUninit::<f64>::uninit(); ncols];
    mucape_grid_with_order(
        nlev,
        nlat,
        nlon,
        Some(&p),
        GridInput3D::COrder(&[]),
        GridInput3D::COrder(&t_c),
        GridInput3D::COrder(&td_c),
        300.0,
        false,
        &mut cape_f,
        &mut cin_f,
        &mut lfc_f,
        &mut el_f,
    )
    .unwrap();

    for j in 0..nlat {
        for i in 0..nlon {
            let col_c = j * nlon + i;
            let col_f = i * nlat + j;
            // SAFETY: Both `mucape_grid_with_order` calls initialized all `ncols` entries.
            let (cc, cf, cinc, cinf) = unsafe {
                (
                    cape_c[col_c].assume_init(),
                    cape_f[col_f].assume_init(),
                    cin_c[col_c].assume_init(),
                    cin_f[col_f].assume_init(),
                )
            };
            assert!(
                (cc - cf).abs() <= 1e-12 + 1e-12 * cc.abs(),
                "col_c={col_c}, cc={cc}, cf={cf}"
            );
            assert!(
                (cinc - cinf).abs() <= 1e-12 + 1e-12 * cinc.abs(),
                "col_c={col_c}, cinc={cinc}, cinf={cinf}"
            );

            // Spot-check columns before, around, and after the 512-column chunk boundary
            if col_c < 8 || (508..520).contains(&col_c) || col_c >= ncols - 8 {
                let s = col_f * nlev;
                let expected =
                    mucape_profile(&p, &t_f[s..s + nlev], &td_f[s..s + nlev], 300.0).unwrap();
                assert!(
                    (cc - expected.cape).abs() <= 1e-12 + 1e-12 * expected.cape.abs(),
                    "col_c={col_c}, cc={cc}, expected={}",
                    expected.cape
                );
                assert!(
                    (cinc - expected.cin).abs() <= 1e-12 + 1e-12 * expected.cin.abs(),
                    "col_c={col_c}, cinc={cinc}, expected={}",
                    expected.cin
                );
            }
        }
    }
}
