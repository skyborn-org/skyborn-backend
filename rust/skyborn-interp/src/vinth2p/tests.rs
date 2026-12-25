use super::*;

#[test]
fn delta_pressure_and_pressure_at_hybrid_levels_match_formula() {
    let hyai = [0.0, 5000.0, 0.0];
    let hybi = [0.0, 0.25, 1.0];
    let psfc = [100_000.0, 95_000.0];

    let mut dph = vec![0.0; 4];
    delta_pressure_hybrid_pa(&psfc, &mut dph, &hyai, &hybi, 1.0, 2, 3, 2).unwrap();
    assert!((dph[0] - 30_000.0).abs() < 1e-12);
    assert!((dph[1] - 70_000.0).abs() < 1e-12);
    assert!((dph[2] - 28_750.0).abs() < 1e-12);
    assert!((dph[3] - 66_250.0).abs() < 1e-12);

    let mut pres = vec![0.0; 6];
    pressure_at_hybrid_levels_pa(&psfc, &mut pres, &hyai, &hybi, 1.0, 2, 3).unwrap();
    assert!((pres[0] - 0.0).abs() < 1e-12);
    assert!((pres[1] - 30_000.0).abs() < 1e-12);
    assert!((pres[2] - 100_000.0).abs() < 1e-12);
    assert!((pres[4] - 28_750.0).abs() < 1e-12);
}

#[test]
fn delta_pressure_nd_matches_legacy_across_axes_and_f32() {
    let hyai = [0.0, 1000.0, 5000.0, 0.0];
    let hybi = [0.0, 0.05, 0.35, 1.0];
    let ps_f64 = vec![101_325.0, 98_500.0, 85_000.0, 100_000.0, 92_000.0, 99_100.0];
    let ps_f32: Vec<f32> = ps_f64.iter().map(|&v| v as f32).collect();

    // lev_axis = 0 -> (3, 2, 3)
    let mut out0 = vec![0.0_f64; 18];
    delta_pressure_hybrid_nd(&ps_f64, &hyai, &hybi, 1.0, 1, 6, &mut out0).unwrap();

    // lev_axis = -1 -> (2, 3, 3) in f32
    let mut out_last_f32 = vec![0.0_f32; 18];
    delta_pressure_hybrid_nd(&ps_f32, &hyai, &hybi, 1.0, 6, 1, &mut out_last_f32).unwrap();

    for col in 0..6 {
        for k in 0..3 {
            let ref_val = out0[k * 6 + col];
            let got_val = out_last_f32[col * 3 + k] as f64;
            assert!((ref_val - got_val).abs() < 1e-2);
        }
    }
}

#[test]
fn geopotential_and_fused_hydrostatic_match_era5_top_and_general() {
    // Test both top interface == 0 (ERA5) and > 0 (general hypsometric).
    let hyai_era5 = [0.0, 2000.0, 10000.0, 0.0];
    let hybi_era5 = [0.0, 0.1, 0.4, 1.0];
    let hyai_gen = [500.0, 2000.0, 10000.0, 0.0];

    let t = vec![220.0, 250.0, 285.0, 225.0, 255.0, 290.0];
    let q = vec![1e-6, 1e-4, 1e-2, 2e-6, 2e-4, 1.2e-2];
    let ps = vec![101_000.0, 95_000.0];
    let phis = vec![0.0, 4900.0];

    for hyai in [hyai_era5, hyai_gen] {
        let mut z_corder = vec![0.0_f64; 6];
        geopotential_height_hybrid_corder_pa(
            &t,
            &q,
            &mut z_corder,
            &ps,
            &phis,
            &hyai,
            &hybi_era5,
            1.0,
            2,
            3,
            1,
        )
        .unwrap();

        let mut dp_fused = vec![0.0_f64; 6];
        let mut phi_fused = vec![0.0_f64; 6];
        hybrid_hydrostatic_nd(
            &t,
            &q,
            FloatSlice::F64(&ps),
            FloatSlice::F64(&phis),
            &hyai,
            &hybi_era5,
            1.0,
            2,
            3,
            1,
            true,
            DEFAULT_GRAVITY,
            &mut dp_fused,
            &mut phi_fused,
        )
        .unwrap();

        let mut dp_sep = vec![0.0_f64; 6];
        delta_pressure_hybrid_nd(&ps, &hyai, &hybi_era5, 1.0, 2, 1, &mut dp_sep).unwrap();

        for i in 0..6 {
            assert!((dp_fused[i] - dp_sep[i]).abs() < 1e-13);
            assert!((phi_fused[i] - z_corder[i] * DEFAULT_GRAVITY).abs() < 1e-10);
            if i % 3 > 0 {
                assert!(z_corder[i - 1] > z_corder[i]);
            }
        }
    }
}

#[test]
fn vinth2p_linear_log_loglog_and_ecmwf_extrapolation() {
    let hyam = [0.05, 0.15, 0.10, 0.05, 0.0];
    let hybm = [0.0, 0.05, 0.40, 0.80, 0.99];
    let p0 = 100_000.0;
    let ps = [100_000.0, 90_000.0, -999.0];
    let tbot = [285.0, 278.0, 280.0];
    // Cover hgt < 2000, 2000..2500, > 2500 via phis.
    let phis = [500.0 * 9.80616, 2250.0 * 9.80616, 3200.0 * 9.80616];
    let dati = vec![
        220.0, 240.0, 260.0, 280.0, 290.0, // col 0
        218.0, 238.0, 258.0, 275.0, 285.0, // col 1
        215.0, 235.0, 255.0, 270.0, 280.0, // col 2 (missing ps)
    ];
    let plevo = [10000.0, 50000.0, 100000.0, 105000.0];
    let spvl = -999.0;

    for intyp in [1, 2, 3] {
        let mut out = vec![0.0; 12];
        vinth2p_nodes_pa(
            &dati, &mut out, &hyam, &hybm, p0, &plevo, intyp, &ps, spvl, 0, 5, 3,
        )
        .unwrap();
        assert_eq!(out[3], spvl); // col 0: 105000 > 99000
        assert_eq!(out[8..12], [spvl; 4]); // col 2: missing ps

        let mut out_ecmwf = vec![0.0; 12];
        vinth2p_ecmwf_nodes_pa(
            &dati,
            &mut out_ecmwf,
            &hyam,
            &hybm,
            p0,
            &plevo,
            intyp,
            &ps,
            spvl,
            1,
            1,
            &tbot,
            &phis,
            5,
            3,
        )
        .unwrap();
        assert!(out_ecmwf[3] > 290.0); // extrapolated warmer below ground
        assert_eq!(out_ecmwf[8..12], [spvl; 4]);
    }

    // Test geopotential extrapolation (varflg = -1) with high phis (>2500m)
    let ps_hi = [70_000.0];
    let tbot_hi = [305.0];
    let phis_hi = [3000.0 * 9.80616];
    let dati_hi = vec![10000.0, 6000.0, 4000.0, 3200.0, 3050.0];
    let mut out_z = vec![0.0; 4];
    vinth2p_ecmwf_nodes_pa(
        &dati_hi, &mut out_z, &hyam, &hybm, p0, &plevo, 2, &ps_hi, spvl, 1, -1, &tbot_hi, &phis_hi,
        5, 1,
    )
    .unwrap();
    assert!(out_z[3] < 3000.0); // 1050 hPa below 700 hPa surface -> lower height
}

#[test]
fn streaming_reduce_nd_matches_full_interp_and_handles_all_missing() {
    let hyam = [1000.0, 15000.0, 10000.0, 0.0];
    let hybm = [0.0, 0.1, 0.5, 0.98];
    let new_levels = [10000.0, 50000.0, 95000.0];
    // Shape: (lat=2, lon=3, time=2, hybrid=4)
    let shape = [2, 3, 2, 4];
    let mut data = vec![0.0_f64; 2 * 3 * 2 * 4];
    for (i, slot) in data.iter_mut().enumerate() {
        *slot = 10.0 + (i as f64) * 0.5;
    }
    // Make lat=1 have low ps so 95000 Pa is below ground for ALL lon=0..3
    let ps = vec![
        100_000.0, 100_000.0, 101_000.0, 99_000.0, 98_000.0, 102_000.0, // lat 0
        70_000.0, 72_000.0, 68_000.0, 71_000.0, 69_000.0, 70_500.0, // lat 1
    ];

    // Full 4D interpolation with lev_axis=-1 (nouter = 12, nlevi = 4, ninner = 1)
    let mut full = vec![0.0_f64; 2 * 3 * 2 * 3];
    interp_hybrid_to_pressure_nd(
        &data,
        FloatSlice::F64(&ps),
        &hyam,
        &hybm,
        &new_levels,
        1.0,
        1,
        false,
        None,
        false,
        None,
        None,
        0,
        12,
        4,
        1,
        &mut full,
    )
    .unwrap();

    // Streaming sum & mean along lon (reduce_axis=1), lev_axis=3
    let mut sum_out = vec![0.0_f64; 2 * 2 * 3];
    let mut mean_out = vec![0.0_f64; 2 * 2 * 3];
    interp_hybrid_to_pressure_reduce_nd(
        &data,
        FloatSlice::F64(&ps),
        &hyam,
        &hybm,
        &new_levels,
        1.0,
        &shape,
        3,
        1,
        ReductionKind::Sum,
        1,
        false,
        None,
        &mut sum_out,
    )
    .unwrap();
    interp_hybrid_to_pressure_reduce_nd(
        &data,
        FloatSlice::F64(&ps),
        &hyam,
        &hybm,
        &new_levels,
        1.0,
        &shape,
        3,
        1,
        ReductionKind::Mean,
        1,
        false,
        None,
        &mut mean_out,
    )
    .unwrap();

    for lat in 0..2 {
        for t in 0..2 {
            for k in 0..3 {
                let mut acc = 0.0;
                let mut cnt = 0usize;
                for lon in 0..3 {
                    let v = full[((lat * 3 + lon) * 2 + t) * 3 + k];
                    if !v.is_nan() {
                        acc += v;
                        cnt += 1;
                    }
                }
                let idx = (lat * 2 + t) * 3 + k;
                if cnt == 0 {
                    assert!(sum_out[idx].is_nan());
                    assert!(mean_out[idx].is_nan());
                } else {
                    assert!((sum_out[idx] - acc).abs() < 1e-12);
                    assert!((mean_out[idx] - acc / (cnt as f64)).abs() < 1e-12);
                }
            }
        }
    }
    // lat=1, k=2 (95000 Pa) must be NaN because all lon had ps <= 72000 Pa
    assert!(sum_out[2 * 3 + 2].is_nan());
    assert!(mean_out[(2 + 1) * 3 + 2].is_nan());

    // Also test non-trailing lev_axis=0, reduce_axis=2 on shape (4, 2, 3)
    let shape_lead = [4, 2, 3];
    let data_lead: Vec<f64> = (0..24).map(|i| 1.0 + i as f64).collect();
    let ps_lead = vec![100_000.0; 6];
    let mut out_lead = vec![0.0_f64; 3 * 2];
    interp_hybrid_to_pressure_reduce_nd(
        &data_lead,
        FloatSlice::F64(&ps_lead),
        &hyam,
        &hybm,
        &new_levels,
        1.0,
        &shape_lead,
        0,
        2,
        ReductionKind::Mean,
        1,
        false,
        None,
        &mut out_lead,
    )
    .unwrap();
    assert!(out_lead.iter().all(|v| v.is_finite()));
}

#[test]
fn sigma2hybrid_linear_and_log_bounds() {
    let sigmai = [0.1, 0.3, 0.6, 0.9, 1.0];
    let dati = [10.0, 20.0, 30.0, 40.0, 50.0];
    let sigmao = [0.05, 0.2, 0.6, 1.1];
    let mut dato = [0.0; 4];
    let spvl = -999.0;

    sigma2hybrid_nodes(&dati, &mut dato, &sigmai, &sigmao, 1, spvl, 5, 1, 4).unwrap();
    assert_eq!(dato[0], spvl);
    assert!((dato[1] - 15.0).abs() < 1e-12);
    assert!((dato[2] - 30.0).abs() < 1e-12);
    assert_eq!(dato[3], spvl);

    let mut dato_c = [0.0; 3];
    let hyam = [10000.0, 30000.0, 0.0];
    let hybm = [0.1, 0.3, 0.95];
    let psfc = [100_000.0];
    sigma2hybrid_nodes_corder(
        &dati,
        &mut dato_c,
        &sigmai,
        &hyam,
        &hybm,
        1.0,
        &psfc,
        2,
        spvl,
        1,
        5,
        1,
        3,
    )
    .unwrap();
    assert!(dato_c.iter().all(|v| v.is_finite() && *v != spvl));
}

#[test]
fn zero_and_single_level_guards_never_panic_above_parallel_threshold() {
    let ncol = 5000usize;
    let ps = vec![100_000.0_f64; ncol];
    let plevo = [50_000.0, 70_000.0, 85_000.0, 100_000.0];
    let mut dato = vec![0.0_f64; 4 * ncol];
    vinth2p_nodes_pa(
        &[],
        &mut dato,
        &[],
        &[],
        1.0,
        &plevo,
        1,
        &ps,
        -999.0,
        0,
        0,
        ncol,
    )
    .unwrap();
    assert!(dato.iter().all(|&v| v == -999.0));

    let mut out_nd = vec![0.0_f64; 4 * ncol];
    interp_hybrid_to_pressure_nd(
        &[] as &[f64],
        FloatSlice::F64(&ps),
        &[],
        &[],
        &plevo,
        1.0,
        1,
        false,
        None,
        false,
        None,
        None,
        0,
        2,
        0,
        ncol / 2,
        &mut out_nd,
    )
    .unwrap();
    assert!(out_nd.iter().all(|v| v.is_nan()));
}

#[test]
fn vinth2p_nodes_batch16_matches_nd_and_c_in_across_intyp_and_kxtrp() {
    let nlevi = 12usize;
    let ncol = 43usize;
    let nlevo = 9usize;
    let p0 = 1000.0;
    let spvl = -999.0;
    let hyam: Vec<f64> = (0..nlevi).map(|k| 0.005 * (k as f64 + 1.0)).collect();
    let hybm: Vec<f64> = (0..nlevi)
        .map(|k| (k as f64 + 0.5) / (nlevi as f64))
        .collect();
    let plevo: Vec<f64> = (0..nlevo)
        .map(|k| 10.0 + (1010.0 * k as f64) / ((nlevo - 1) as f64))
        .collect();
    let mut ps: Vec<f64> = (0..ncol)
        .map(|c| 75000.0 + ((c * 137) % 28000) as f64)
        .collect();
    ps[37] = spvl;

    let mut dati_f = vec![0.0_f64; nlevi * ncol];
    let mut dati_c = vec![0.0_f64; nlevi * ncol];
    for c in 0..ncol {
        for k in 0..nlevi {
            let val = 210.0 + (k as f64) * 5.2 + (c as f64) * 0.3;
            dati_f[c * nlevi + k] = val;
            dati_c[k * ncol + c] = val;
        }
    }

    for &intyp in &[1_i32, 2_i32] {
        for &kxtrp in &[0_i32, 1_i32] {
            let mut out_f = vec![0.0_f64; nlevo * ncol];
            vinth2p_nodes_pa(
                &dati_f, &mut out_f, &hyam, &hybm, p0, &plevo, intyp, &ps, spvl, kxtrp, nlevi, ncol,
            )
            .unwrap();

            let mut out_c_in = vec![std::mem::MaybeUninit::<f64>::uninit(); nlevo * ncol];
            crate::vinth2p::vinth2p_nodes_pa_c_in_uninit(
                &dati_c,
                &mut out_c_in,
                &hyam,
                &hybm,
                p0,
                &plevo,
                intyp,
                &ps,
                spvl,
                kxtrp,
                nlevi,
                ncol,
            )
            .unwrap();

            let mut out_nd = vec![0.0_f64; nlevo * ncol];
            interp_hybrid_to_pressure_nd(
                &dati_c,
                FloatSlice::F64(&ps),
                &hyam,
                &hybm,
                &plevo,
                p0,
                intyp,
                kxtrp != 0,
                Some(spvl),
                false,
                None,
                None,
                0,
                1,
                nlevi,
                ncol,
                &mut out_nd,
            )
            .unwrap();

            for c in 0..ncol {
                for k in 0..nlevo {
                    let vf = out_f[c * nlevo + k];
                    // SAFETY: `dvinth2p_nodes_corder_pa_into` initialized all `ncol * nlevo` slots.
                    let vc = unsafe { out_c_in[c * nlevo + k].assume_init() };
                    let vnd = out_nd[k * ncol + c];
                    assert!(
                        (vf - vnd).abs() < 1e-13,
                        "f vs nd mismatch at ({k},{c}): {vf} vs {vnd}"
                    );
                    assert!(
                        (vc - vnd).abs() < 1e-13,
                        "c_in vs nd mismatch at ({k},{c}): {vc} vs {vnd}"
                    );
                }
            }
        }
    }
}

#[test]
fn sigma2hybrid_corder_tiled_matches_nodes_across_modes_and_layouts() {
    let nlevi = 18usize;
    let nlevo = 12usize;
    let spvl = -9999.0_f64;
    let p0 = 100_000.0_f64;
    let sigma_asc: Vec<f64> = (0..nlevi)
        .map(|k| 0.02 + 0.975 * (k as f64) / ((nlevi - 1) as f64))
        .collect();
    let sigma_desc: Vec<f64> = sigma_asc.iter().copied().rev().collect();
    let hyam: Vec<f64> = (0..nlevo)
        .map(|k| 0.002 * (1.0 - (k as f64) / (nlevo as f64)))
        .collect();
    let hybm: Vec<f64> = (0..nlevo).map(|k| (k as f64) / (nlevo as f64)).collect();

    for &(nouter, ninner) in &[(1usize, 97usize), (3usize, 70usize)] {
        let cols = nouter * ninner;
        let mut ps = Vec::with_capacity(cols);
        for c in 0..cols {
            ps.push(if c == 19 {
                f64::NAN
            } else {
                88_000.0 + ((c * 293) % 15_000) as f64
            });
        }
        let mut dati_c = vec![0.0_f64; nouter * nlevi * ninner];
        for o in 0..nouter {
            for k in 0..nlevi {
                for j in 0..ninner {
                    dati_c[(o * nlevi + k) * ninner + j] =
                        240.0 + (k as f64) * 3.1 + (j as f64) * 0.15 + (o as f64) * 1.7;
                }
            }
        }
        let mut sigmao_f = vec![0.0_f64; cols * nlevo];
        let mut dati_f = vec![0.0_f64; cols * nlevi];
        for o in 0..nouter {
            for j in 0..ninner {
                let col = o * ninner + j;
                for k in 0..nlevi {
                    dati_f[col * nlevi + k] = dati_c[(o * nlevi + k) * ninner + j];
                }
                for k in 0..nlevo {
                    sigmao_f[col * nlevo + k] = hyam[k] * p0 / ps[col] + hybm[k];
                }
            }
        }

        for &sigmai in &[&sigma_asc, &sigma_desc] {
            for &intyp in &[1_i32, 2_i32, 3_i32] {
                let mut out_c = vec![0.0_f64; nouter * nlevo * ninner];
                sigma2hybrid_nodes_corder(
                    &dati_c, &mut out_c, sigmai, &hyam, &hybm, p0, &ps, intyp, spvl, nouter, nlevi,
                    ninner, nlevo,
                )
                .unwrap();

                let mut out_f = vec![0.0_f64; cols * nlevo];
                sigma2hybrid_nodes(
                    &dati_f, &mut out_f, sigmai, &sigmao_f, intyp, spvl, nlevi, cols, nlevo,
                )
                .unwrap();

                for o in 0..nouter {
                    for k in 0..nlevo {
                        for j in 0..ninner {
                            let vc = out_c[(o * nlevo + k) * ninner + j];
                            let vf = out_f[(o * ninner + j) * nlevo + k];
                            if vf == spvl {
                                assert_eq!(vc, spvl, "spvl mismatch intyp={intyp}");
                            } else {
                                assert!(
                                    (vc - vf).abs() <= 1e-13 * vf.abs().max(1.0),
                                    "mismatch intyp={intyp} ({o},{k},{j}): {vc} vs {vf}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
