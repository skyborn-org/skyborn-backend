use std::mem::MaybeUninit;

use super::profile::sat_vapor_pressure_hpa;
use super::*;

fn sample_profile() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let p = vec![
        1000.0, 950.0, 900.0, 850.0, 800.0, 750.0, 700.0, 650.0, 600.0, 550.0, 500.0, 450.0,
        400.0, 350.0, 300.0, 250.0, 200.0, 150.0, 100.0,
    ];
    let t = vec![
        30.0, 29.0, 28.0, 27.0, 18.0, 15.0, 12.0, 9.0, 6.0, 3.0, 0.0, -4.0, -9.0, -15.0, -23.0,
        -33.0, -46.0, -64.0, -80.0,
    ];
    let td = vec![
        24.0, 23.0, 22.0, 21.0, 14.0, 11.0, 8.0, 5.0, 2.0, -1.0, -4.0, -8.0, -13.0, -19.0,
        -27.0, -37.0, -50.0, -68.0, -85.0,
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
        -29.7, -40.0, -52.4, -59.2, -66.5, -74.1, -78.5, -76.0, -71.6, -66.7, -61.3, -56.3,
        -51.7, -50.7, -47.5,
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
    let prof: Vec<f64> = out.into_iter().map(|v| unsafe { v.assume_init() }).collect();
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
    cape_grid_into_uninit(
        nlev,
        nlat,
        nlon,
        GridInput3D::Fortran(&p_f),
        GridInput3D::Fortran(&t_f),
        GridInput3D::Fortran(&td_f),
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
    cape_grid_into_uninit(
        nlev,
        nlat,
        nlon,
        GridInput3D::COrder(&p_c),
        GridInput3D::COrder(&t_c),
        GridInput3D::COrder(&td_c),
        &mut cape_c,
        &mut cin_c,
        &mut lfc_c,
        &mut el_c,
    )
    .unwrap();

    for idx in 0..ncols {
        let cf = unsafe { cape_f[idx].assume_init() };
        let cc = unsafe { cape_c[idx].assume_init() };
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
