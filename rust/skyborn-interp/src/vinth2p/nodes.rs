// Legacy 14 Kernel Implementations (exact parity with vinth2p_kernels.f90)

use std::mem::MaybeUninit;

use rayon::prelude::*;
use skyborn_core::PAR_WORK_THRESHOLD;

use super::nd::interp_hybrid_to_pressure_core;
use super::{
    double_log_pressure, interpolate_linear, interpolate_log, interpolate_loglog_precomputed,
    levels_ascending, locate_bracketing_level_ordered, prepare_hybrid_pressure_vectors,
    ColScratch, ColumnSink, ColumnSource, EcmwfParams, FloatSlice, MissingRule, StridedCol,
    StridedSink, DEFAULT_GRAVITY,
};
use super::{geopotential_height_hybrid_nd, interp_hybrid_column};

/// Interpolate hybrid model levels to pressure levels (2D Fortran column-major `(nlevi, ncol)` -> `(nlevo, ncol)`).
#[allow(clippy::too_many_arguments)]
pub fn vinth2p_nodes_pa(
    dati: &[f64],
    dato: &mut [f64],
    hbcofa: &[f64],
    hbcofb: &[f64],
    p0: f64,
    plevo: &[f64],
    intyp: i32,
    psfc: &[f64],
    spvl: f64,
    kxtrp: i32,
    nlevi: usize,
    ncol: usize,
) -> Result<(), String> {
    let nlevo = plevo.len();
    if hbcofa.len() != nlevi
        || hbcofb.len() != nlevi
        || psfc.len() != ncol
        || dati.len() != nlevi * ncol
        || dato.len() != nlevo * ncol
    {
        return Err("vinth2p_nodes_pa input shapes are inconsistent".to_string());
    }
    if ncol == 0 || nlevo == 0 {
        return Ok(());
    }
    if nlevi < 2 || !(1..=3).contains(&intyp) {
        dato.fill(spvl);
        return Ok(());
    }
    let (scaled_a_mb, plevo_mb, plevo_ll) =
        prepare_hybrid_pressure_vectors(hbcofa, hbcofb, p0, plevo, intyp)?;
    let kx = kxtrp != 0;
    let rule = MissingRule::ExactSpvl(spvl);

    if ncol >= 2 && ncol * nlevo.max(nlevi) >= PAR_WORK_THRESHOLD {
        dati.par_chunks(nlevi)
            .zip(dato.par_chunks_mut(nlevo))
            .zip(psfc.par_iter())
            .for_each_init(
                || ColScratch::new(nlevi, intyp == 3),
                |scratch, ((col_in, mut col_out), &ps)| {
                    let src = col_in;
                    interp_hybrid_column(
                        &src,
                        &mut col_out,
                        &scaled_a_mb,
                        hbcofb,
                        &plevo_mb,
                        &plevo_ll,
                        intyp,
                        ps,
                        rule,
                        kx,
                        None,
                        scratch,
                    );
                },
            );
    } else {
        let mut scratch = ColScratch::new(nlevi, intyp == 3);
        for j in 0..ncol {
            let src = &dati[j * nlevi..(j + 1) * nlevi];
            let mut col_out = &mut dato[j * nlevo..(j + 1) * nlevo];
            interp_hybrid_column(
                &src,
                &mut col_out,
                &scaled_a_mb,
                hbcofb,
                &plevo_mb,
                &plevo_ll,
                intyp,
                psfc[j],
                rule,
                kx,
                None,
                &mut scratch,
            );
        }
    }
    Ok(())
}

/// Interpolate hybrid model levels to pressure levels with ECMWF below-ground extrapolation
/// (2D Fortran column-major `(nlevi, ncol)` -> `(nlevo, ncol)`).
#[allow(clippy::too_many_arguments)]
pub fn vinth2p_ecmwf_nodes_pa(
    dati: &[f64],
    dato: &mut [f64],
    hbcofa: &[f64],
    hbcofb: &[f64],
    p0: f64,
    plevo: &[f64],
    intyp: i32,
    psfc: &[f64],
    spvl: f64,
    kxtrp: i32,
    varflg: i32,
    tbot: &[f64],
    phis: &[f64],
    nlevi: usize,
    ncol: usize,
) -> Result<(), String> {
    let nlevo = plevo.len();
    if hbcofa.len() != nlevi
        || hbcofb.len() != nlevi
        || psfc.len() != ncol
        || tbot.len() != ncol
        || phis.len() != ncol
        || dati.len() != nlevi * ncol
        || dato.len() != nlevo * ncol
    {
        return Err("vinth2p_ecmwf_nodes_pa input shapes are inconsistent".to_string());
    }
    if ncol == 0 || nlevo == 0 {
        return Ok(());
    }
    if nlevi < 2 || !(1..=3).contains(&intyp) {
        dato.fill(spvl);
        return Ok(());
    }
    let (scaled_a_mb, plevo_mb, plevo_ll) =
        prepare_hybrid_pressure_vectors(hbcofa, hbcofb, p0, plevo, intyp)?;
    let kx = kxtrp != 0;
    let rule = MissingRule::ExactSpvl(spvl);

    if ncol >= 2 && ncol * nlevo.max(nlevi) >= PAR_WORK_THRESHOLD {
        dati.par_chunks(nlevi)
            .zip(dato.par_chunks_mut(nlevo))
            .zip(psfc.par_iter())
            .zip(tbot.par_iter())
            .zip(phis.par_iter())
            .for_each_init(
                || ColScratch::new(nlevi, intyp == 3),
                |scratch, ((((col_in, mut col_out), &ps), &tb), &ph)| {
                    let src = col_in;
                    interp_hybrid_column(
                        &src,
                        &mut col_out,
                        &scaled_a_mb,
                        hbcofb,
                        &plevo_mb,
                        &plevo_ll,
                        intyp,
                        ps,
                        rule,
                        kx,
                        Some(EcmwfParams {
                            varflg,
                            tbot: tb,
                            phis: ph,
                        }),
                        scratch,
                    );
                },
            );
    } else {
        let mut scratch = ColScratch::new(nlevi, intyp == 3);
        for j in 0..ncol {
            let src = &dati[j * nlevi..(j + 1) * nlevi];
            let mut col_out = &mut dato[j * nlevo..(j + 1) * nlevo];
            interp_hybrid_column(
                &src,
                &mut col_out,
                &scaled_a_mb,
                hbcofb,
                &plevo_mb,
                &plevo_ll,
                intyp,
                psfc[j],
                rule,
                kx,
                Some(EcmwfParams {
                    varflg,
                    tbot: tbot[j],
                    phis: phis[j],
                }),
                &mut scratch,
            );
        }
    }
    Ok(())
}

trait F64OutSlot: Send {
    fn put(&mut self, val: f64);
}

impl F64OutSlot for f64 {
    #[inline(always)]
    fn put(&mut self, val: f64) {
        *self = val;
    }
}

impl F64OutSlot for MaybeUninit<f64> {
    #[inline(always)]
    fn put(&mut self, val: f64) {
        self.write(val);
    }
}

#[allow(clippy::too_many_arguments)]
fn delta_pressure_hybrid_pa_impl<S: F64OutSlot>(
    psfc: &[f64],
    dph: &mut [S],
    hbcofa: &[f64],
    hbcofb: &[f64],
    p0: f64,
    ncol: usize,
    nlev: usize,
    nlevo: usize,
) -> Result<(), String> {
    if nlev == 0 || nlevo != nlev - 1 {
        return Err("delta_pressure_hybrid requires nlev >= 1 and nlevo == nlev - 1".to_string());
    }
    if psfc.len() != ncol
        || hbcofa.len() != nlev
        || hbcofb.len() != nlev
        || dph.len() != nlevo * ncol
    {
        return Err("delta_pressure_hybrid input shapes are inconsistent".to_string());
    }
    if ncol == 0 || nlevo == 0 {
        return Ok(());
    }

    let p0_delta_a: Vec<f64> = (0..nlevo).map(|k| p0 * (hbcofa[k] - hbcofa[k + 1])).collect();
    let delta_b: Vec<f64> = (0..nlevo).map(|k| hbcofb[k] - hbcofb[k + 1]).collect();
    let cols_per_block = (32_768 / nlevo.max(1)).clamp(16, 512);

    let write_block = |(block_out, ps_chunk): (&mut [S], &[f64])| {
        for (col_out, &ps) in block_out.chunks_exact_mut(nlevo).zip(ps_chunk.iter()) {
            for ((dst, &da), &db) in col_out
                .iter_mut()
                .zip(p0_delta_a.iter())
                .zip(delta_b.iter())
            {
                dst.put((da + db * ps).abs());
            }
        }
    };

    if ncol >= 2 && ncol * nlevo >= PAR_WORK_THRESHOLD {
        dph.par_chunks_mut(cols_per_block * nlevo)
            .zip(psfc.par_chunks(cols_per_block))
            .for_each(write_block);
    } else {
        for pair in dph
            .chunks_mut(cols_per_block * nlevo)
            .zip(psfc.chunks(cols_per_block))
        {
            write_block(pair);
        }
    }
    Ok(())
}

/// Compute hybrid pressure layer thickness `(nlevo, ncol)` in Fortran column-major order.
#[allow(clippy::too_many_arguments)]
pub fn delta_pressure_hybrid_pa(
    psfc: &[f64],
    dph: &mut [f64],
    hbcofa: &[f64],
    hbcofb: &[f64],
    p0: f64,
    ncol: usize,
    nlev: usize,
    nlevo: usize,
) -> Result<(), String> {
    delta_pressure_hybrid_pa_impl(psfc, dph, hbcofa, hbcofb, p0, ncol, nlev, nlevo)
}

/// Compute hybrid pressure layer thickness `(nlevo, ncol)` directly into uninitialized memory.
///
/// When `Ok(())` is returned, every element of `dph` has been initialized.
#[allow(clippy::too_many_arguments)]
pub fn delta_pressure_hybrid_pa_uninit(
    psfc: &[f64],
    dph: &mut [MaybeUninit<f64>],
    hbcofa: &[f64],
    hbcofb: &[f64],
    p0: f64,
    ncol: usize,
    nlev: usize,
    nlevo: usize,
) -> Result<(), String> {
    delta_pressure_hybrid_pa_impl(psfc, dph, hbcofa, hbcofb, p0, ncol, nlev, nlevo)
}

fn pressure_at_hybrid_levels_pa_impl<S: F64OutSlot>(
    psfc: &[f64],
    pressure: &mut [S],
    hbcofa: &[f64],
    hbcofb: &[f64],
    p0: f64,
    ncol: usize,
    nlev: usize,
) -> Result<(), String> {
    if psfc.len() != ncol
        || hbcofa.len() != nlev
        || hbcofb.len() != nlev
        || pressure.len() != nlev * ncol
    {
        return Err("pressure_at_hybrid_levels input shapes are inconsistent".to_string());
    }
    if ncol == 0 || nlev == 0 {
        return Ok(());
    }

    let scaled_a: Vec<f64> = hbcofa.iter().map(|&a| p0 * a).collect();
    let cols_per_block = (32_768 / nlev.max(1)).clamp(16, 512);

    let write_block = |(block_out, ps_chunk): (&mut [S], &[f64])| {
        for (col_out, &ps) in block_out.chunks_exact_mut(nlev).zip(ps_chunk.iter()) {
            for ((dst, &sa), &hb) in col_out
                .iter_mut()
                .zip(scaled_a.iter())
                .zip(hbcofb.iter())
            {
                dst.put(sa + hb * ps);
            }
        }
    };

    if ncol >= 2 && ncol * nlev >= PAR_WORK_THRESHOLD {
        pressure
            .par_chunks_mut(cols_per_block * nlev)
            .zip(psfc.par_chunks(cols_per_block))
            .for_each(write_block);
    } else {
        for pair in pressure
            .chunks_mut(cols_per_block * nlev)
            .zip(psfc.chunks(cols_per_block))
        {
            write_block(pair);
        }
    }
    Ok(())
}

/// Compute pressure at hybrid levels `(nlev, ncol)` in Fortran column-major order.
pub fn pressure_at_hybrid_levels_pa(
    psfc: &[f64],
    pressure: &mut [f64],
    hbcofa: &[f64],
    hbcofb: &[f64],
    p0: f64,
    ncol: usize,
    nlev: usize,
) -> Result<(), String> {
    pressure_at_hybrid_levels_pa_impl(psfc, pressure, hbcofa, hbcofb, p0, ncol, nlev)
}

/// Compute pressure at hybrid levels `(nlev, ncol)` directly into uninitialized memory.
///
/// When `Ok(())` is returned, every element of `pressure` has been initialized.
pub fn pressure_at_hybrid_levels_pa_uninit(
    psfc: &[f64],
    pressure: &mut [MaybeUninit<f64>],
    hbcofa: &[f64],
    hbcofb: &[f64],
    p0: f64,
    ncol: usize,
    nlev: usize,
) -> Result<(), String> {
    pressure_at_hybrid_levels_pa_impl(psfc, pressure, hbcofa, hbcofb, p0, ncol, nlev)
}

/// Compute geopotential height on hybrid levels in flat C-order `(nouter, nlev, ninner)`.
#[allow(clippy::too_many_arguments)]
pub fn geopotential_height_hybrid_corder_pa(
    temp_flat: &[f64],
    q_flat: &[f64],
    z3_flat: &mut [f64],
    psfc: &[f64],
    phis: &[f64],
    hyai: &[f64],
    hybi: &[f64],
    p0: f64,
    nouter: usize,
    nlev: usize,
    ninner: usize,
) -> Result<(), String> {
    if nlev == 0 {
        return Err("geopotential_height_hybrid_corder requires nlev >= 1".to_string());
    }
    let total = nouter * nlev * ninner;
    let cols = nouter * ninner;
    if temp_flat.len() != total
        || q_flat.len() != total
        || z3_flat.len() != total
        || psfc.len() != cols
        || phis.len() != cols
        || hyai.len() != nlev + 1
        || hybi.len() != nlev + 1
    {
        return Err("geopotential_height_hybrid_corder input shapes are inconsistent".to_string());
    }
    geopotential_height_hybrid_nd(
        temp_flat,
        q_flat,
        FloatSlice::F64(psfc),
        FloatSlice::F64(phis),
        hyai,
        hybi,
        p0,
        nouter,
        nlev,
        ninner,
        false,
        DEFAULT_GRAVITY,
        z3_flat,
    )
}

#[allow(clippy::too_many_arguments)]
fn sigma2hybrid_column<S: ColumnSource, D: ColumnSink>(
    src: &S,
    sink: &mut D,
    sigmai: &[f64],
    is_ascending: bool,
    sigmao_col: impl Fn(usize) -> f64,
    nlevo: usize,
    intyp: i32,
    spvl: f64,
) {
    let nlevi = sigmai.len();
    if nlevi < 2 || !(1..=3).contains(&intyp) {
        sink.fill_missing(nlevo, spvl);
        return;
    }

    for k in 0..nlevo {
        let sout = sigmao_col(k);
        if !sout.is_finite() {
            sink.set_missing(k, spvl);
            continue;
        }
        let out_of_bounds = if is_ascending {
            sout < sigmai[0] || sout > sigmai[nlevi - 1]
        } else {
            sout > sigmai[0] || sout < sigmai[nlevi - 1]
        };
        if out_of_bounds {
            sink.set_missing(k, spvl);
            continue;
        }
        let Some(kp) = locate_bracketing_level_ordered(sout, sigmai, is_ascending) else {
            sink.set_missing(k, spvl);
            continue;
        };
        if intyp == 2 && (sout <= 0.0 || sigmai[kp] <= 0.0 || sigmai[kp + 1] <= 0.0) {
            sink.set_missing(k, spvl);
            continue;
        }
        let d_lo = src.get_f64(kp);
        let d_hi = src.get_f64(kp + 1);
        let val = match intyp {
            1 => interpolate_linear(d_lo, d_hi, sout, sigmai[kp], sigmai[kp + 1]),
            2 => interpolate_log(d_lo, d_hi, sout, sigmai[kp], sigmai[kp + 1]),
            3 => interpolate_loglog_precomputed(
                d_lo,
                d_hi,
                double_log_pressure(sout),
                double_log_pressure(sigmai[kp]),
                double_log_pressure(sigmai[kp + 1]) - double_log_pressure(sigmai[kp]),
            ),
            _ => unreachable!(),
        };
        sink.set_f64(k, val);
    }
}

/// Interpolate from sigma coordinates to hybrid coordinates in 2D Fortran column-major order.
#[allow(clippy::too_many_arguments)]
pub fn sigma2hybrid_nodes(
    dati: &[f64],
    dato: &mut [f64],
    sigmai: &[f64],
    sigmao: &[f64],
    intyp: i32,
    spvl: f64,
    nlevi: usize,
    ncol: usize,
    nlevo: usize,
) -> Result<(), String> {
    if dati.len() != nlevi * ncol
        || dato.len() != nlevo * ncol
        || sigmai.len() != nlevi
        || sigmao.len() != nlevo * ncol
    {
        return Err("sigma2hybrid input shapes are inconsistent".to_string());
    }
    if ncol == 0 || nlevo == 0 {
        return Ok(());
    }
    if nlevi < 2 || !(1..=3).contains(&intyp) {
        dato.fill(spvl);
        return Ok(());
    }
    let is_ascending = levels_ascending(sigmai);

    if ncol >= 2 && ncol * nlevo.max(nlevi) >= PAR_WORK_THRESHOLD {
        dati.par_chunks(nlevi)
            .zip(dato.par_chunks_mut(nlevo))
            .zip(sigmao.par_chunks(nlevo))
            .for_each(|((col_in, mut col_out), sig_col)| {
                let src = col_in;
                sigma2hybrid_column(
                    &src,
                    &mut col_out,
                    sigmai,
                    is_ascending,
                    |k| sig_col[k],
                    nlevo,
                    intyp,
                    spvl,
                );
            });
    } else {
        for j in 0..ncol {
            let src = &dati[j * nlevi..(j + 1) * nlevi];
            let mut col_out = &mut dato[j * nlevo..(j + 1) * nlevo];
            let sig_col = &sigmao[j * nlevo..(j + 1) * nlevo];
            sigma2hybrid_column(
                &src,
                &mut col_out,
                sigmai,
                is_ascending,
                |k| sig_col[k],
                nlevo,
                intyp,
                spvl,
            );
        }
    }
    Ok(())
}

/// Interpolate from sigma coordinates to hybrid coordinates in flat C-order `(nouter, nlevi, ninner)`.
#[allow(clippy::too_many_arguments)]
pub fn sigma2hybrid_nodes_corder(
    dati_flat: &[f64],
    dato_flat: &mut [f64],
    sigmai: &[f64],
    hyam: &[f64],
    hybm: &[f64],
    p0: f64,
    psfc: &[f64],
    intyp: i32,
    spvl: f64,
    nouter: usize,
    nlevi: usize,
    ninner: usize,
    nlevo: usize,
) -> Result<(), String> {
    if dati_flat.len() != nouter * nlevi * ninner
        || dato_flat.len() != nouter * nlevo * ninner
        || sigmai.len() != nlevi
        || hyam.len() != nlevo
        || hybm.len() != nlevo
        || psfc.len() != nouter * ninner
    {
        return Err("sigma2hybrid_corder input shapes are inconsistent".to_string());
    }
    if nouter == 0 || ninner == 0 || nlevo == 0 {
        return Ok(());
    }
    if nlevi < 2 {
        dato_flat.fill(spvl);
        return Ok(());
    }
    let is_ascending = levels_ascending(sigmai);
    let scaled_a: Vec<f64> = hyam.iter().map(|&a| a * p0).collect();

    let in_plane = nlevi * ninner;
    let out_plane = nlevo * ninner;
    let total_work = nouter * ninner * nlevo.max(nlevi);

    let run_outer = |outer_in: &[f64], outer_out: &mut [f64], outer_ps: &[f64]| {
        if ninner == 1 {
            let mut col_out = outer_out;
            sigma2hybrid_column(
                &outer_in,
                &mut col_out,
                sigmai,
                is_ascending,
                |k| scaled_a[k] / outer_ps[0] + hybm[k],
                nlevo,
                intyp,
                spvl,
            );
        } else {
            for inner in 0..ninner {
                let ps = outer_ps[inner];
                let src = StridedCol {
                    slice: outer_in,
                    base: inner,
                    stride: ninner,
                    len: nlevi,
                };
                let mut sink = StridedSink {
                    slice: outer_out,
                    base: inner,
                    stride: ninner,
                };
                sigma2hybrid_column(
                    &src,
                    &mut sink,
                    sigmai,
                    is_ascending,
                    |k| scaled_a[k] / ps + hybm[k],
                    nlevo,
                    intyp,
                    spvl,
                );
            }
        }
    };

    if nouter >= 2 && total_work >= PAR_WORK_THRESHOLD {
        dati_flat
            .par_chunks(in_plane)
            .zip(dato_flat.par_chunks_mut(out_plane))
            .zip(psfc.par_chunks(ninner))
            .for_each(|((oi, oo), op)| run_outer(oi, oo, op));
    } else {
        for ((oi, oo), op) in dati_flat
            .chunks(in_plane)
            .zip(dato_flat.chunks_mut(out_plane))
            .zip(psfc.chunks(ninner))
        {
            run_outer(oi, oo, op);
        }
    }
    Ok(())
}

/// Interpolate hybrid levels to pressure levels in flat C-order `(nouter, nlevi, ninner)`.
#[allow(clippy::too_many_arguments)]
pub fn vinth2p_nodes_corder_pa(
    dati_flat: &[f64],
    dato_flat: &mut [f64],
    hbcofa: &[f64],
    hbcofb: &[f64],
    p0: f64,
    plevo: &[f64],
    intyp: i32,
    psfc: &[f64],
    spvl: f64,
    kxtrp: i32,
    nouter: usize,
    nlevi: usize,
    ninner: usize,
) -> Result<(), String> {
    let nlevo = plevo.len();
    if hbcofa.len() != nlevi
        || hbcofb.len() != nlevi
        || psfc.len() != nouter * ninner
        || dati_flat.len() != nouter * nlevi * ninner
        || dato_flat.len() != nouter * nlevo * ninner
    {
        return Err("vinth2p_nodes_corder input shapes are inconsistent".to_string());
    }
    interp_hybrid_to_pressure_core(
        dati_flat,
        FloatSlice::F64(psfc),
        hbcofa,
        hbcofb,
        plevo,
        p0,
        intyp,
        kxtrp != 0,
        MissingRule::ExactSpvl(spvl),
        false,
        None,
        None,
        0,
        nouter,
        nlevi,
        ninner,
        dato_flat,
    )
}

/// Interpolate hybrid levels to pressure levels with ECMWF extrapolation in flat C-order
/// `(nouter, nlevi, ninner)`.
#[allow(clippy::too_many_arguments)]
pub fn vinth2p_ecmwf_nodes_corder_pa(
    dati_flat: &[f64],
    dato_flat: &mut [f64],
    hbcofa: &[f64],
    hbcofb: &[f64],
    p0: f64,
    plevo: &[f64],
    intyp: i32,
    psfc: &[f64],
    spvl: f64,
    kxtrp: i32,
    nouter: usize,
    nlevi: usize,
    ninner: usize,
    varflg: i32,
    tbot: &[f64],
    phis: &[f64],
) -> Result<(), String> {
    let nlevo = plevo.len();
    let cols = nouter * ninner;
    if hbcofa.len() != nlevi
        || hbcofb.len() != nlevi
        || psfc.len() != cols
        || tbot.len() != cols
        || phis.len() != cols
        || dati_flat.len() != nouter * nlevi * ninner
        || dato_flat.len() != nouter * nlevo * ninner
    {
        return Err("vinth2p_ecmwf_nodes_corder input shapes are inconsistent".to_string());
    }
    interp_hybrid_to_pressure_core(
        dati_flat,
        FloatSlice::F64(psfc),
        hbcofa,
        hbcofb,
        plevo,
        p0,
        intyp,
        kxtrp != 0,
        MissingRule::ExactSpvl(spvl),
        true,
        Some(FloatSlice::F64(tbot)),
        Some(FloatSlice::F64(phis)),
        varflg,
        nouter,
        nlevi,
        ninner,
        dato_flat,
    )
}
