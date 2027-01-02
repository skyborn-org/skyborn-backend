// Legacy 14 Kernel Implementations (exact parity with vinth2p_kernels.f90)

use std::mem::MaybeUninit;

use skyborn_core::fast_math::{fast_ln_f64_hp, fast_ln_f64_hp_slice};
use skyborn_core::parallel::{
    current_num_threads, par_for_each_index, par_for_each_init, DisjointChunksMut,
};
use skyborn_core::PAR_WORK_THRESHOLD;

use super::geopotential_height_hybrid_nd;
use super::nd::interp_hybrid_to_pressure_core;
use super::{
    double_log_pressure, interp_hybrid_column_with_bufs, interpolate_linear, interpolate_log,
    interpolate_loglog_precomputed, levels_ascending, precompute_ln_slice,
    prepare_hybrid_pressure_vectors, ColScratch, ColumnSink, ColumnSource, EcmwfParams, F64OutSlot,
    FloatSlice, MissingRule, OutputOrder, PreparedHybridLevels, StridedCol, DEFAULT_GRAVITY,
};

const STACK_NLEVI_CAP: usize = 256;

struct SlotSliceSink<'a, S>(&'a mut [S]);

impl<'a, S: F64OutSlot> ColumnSink for SlotSliceSink<'a, S> {
    #[inline(always)]
    fn set_f64(&mut self, k: usize, val: f64) {
        self.0[k].put(val);
    }

    #[inline(always)]
    fn set_missing(&mut self, k: usize, missing_val: f64) {
        self.0[k].put(missing_val);
    }

    #[inline(always)]
    fn fill_missing(&mut self, nlevo: usize, missing_val: f64) {
        for slot in &mut self.0[..nlevo] {
            slot.put(missing_val);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_nodes_block<S: F64OutSlot>(
    block_in: &[f64],
    block_out: &mut [S],
    ps_chunk: &[f64],
    tbot_chunk: Option<&[f64]>,
    phis_chunk: Option<&[f64]>,
    varflg: i32,
    prep: &PreparedHybridLevels,
    hbcofb: &[f64],
    intyp: i32,
    rule: MissingRule,
    kx: bool,
    nlevi: usize,
    nlevo: usize,
    scratch: &mut ColScratch,
) {
    let precompute_ln = intyp == 2 && nlevi <= 2 * nlevo + 8;
    if nlevi <= STACK_NLEVI_CAP {
        let mut plevi_stack = [0.0_f64; STACK_NLEVI_CAP];
        let mut plevi_ln_stack = [0.0_f64; STACK_NLEVI_CAP];
        let mut plevi_ll_stack = [0.0_f64; STACK_NLEVI_CAP];
        let plevi_ln_slice: &mut [f64] = if precompute_ln {
            &mut plevi_ln_stack[..nlevi]
        } else {
            &mut []
        };
        let plevi_ll_slice: &mut [f64] = if intyp == 3 {
            &mut plevi_ll_stack[..nlevi]
        } else {
            &mut []
        };
        for (idx, ((col_in, col_out), &ps)) in block_in
            .chunks_exact(nlevi)
            .zip(block_out.chunks_exact_mut(nlevo))
            .zip(ps_chunk.iter())
            .enumerate()
        {
            let ecmwf = match (tbot_chunk, phis_chunk) {
                (Some(tb), Some(ph)) => Some(EcmwfParams {
                    varflg,
                    tbot: tb[idx],
                    phis: ph[idx],
                }),
                _ => None,
            };
            let src = col_in;
            let mut sink = SlotSliceSink(col_out);
            interp_hybrid_column_with_bufs(
                &src,
                &mut sink,
                prep,
                hbcofb,
                intyp,
                ps,
                rule,
                kx,
                ecmwf,
                &mut plevi_stack[..nlevi],
                plevi_ln_slice,
                plevi_ll_slice,
            );
        }
    } else {
        for (idx, ((col_in, col_out), &ps)) in block_in
            .chunks_exact(nlevi)
            .zip(block_out.chunks_exact_mut(nlevo))
            .zip(ps_chunk.iter())
            .enumerate()
        {
            let ecmwf = match (tbot_chunk, phis_chunk) {
                (Some(tb), Some(ph)) => Some(EcmwfParams {
                    varflg,
                    tbot: tb[idx],
                    phis: ph[idx],
                }),
                _ => None,
            };
            let src = col_in;
            let mut sink = SlotSliceSink(col_out);
            interp_hybrid_column_with_bufs(
                &src,
                &mut sink,
                prep,
                hbcofb,
                intyp,
                ps,
                rule,
                kx,
                ecmwf,
                &mut scratch.plevi[..nlevi],
                &mut scratch.plevi_ln,
                &mut scratch.plevi_ll,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn vinth2p_nodes_pa_impl<S: F64OutSlot>(
    dati: &[f64],
    dato: &mut [S],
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
        for slot in dato.iter_mut() {
            slot.put(spvl);
        }
        return Ok(());
    }
    let prep = prepare_hybrid_pressure_vectors(hbcofa, hbcofb, p0, plevo, intyp)?;
    let kx = kxtrp != 0;
    let rule = MissingRule::ExactSpvl(spvl);
    let precompute_ln = intyp == 2 && nlevi <= 2 * nlevo + 8;

    if ncol >= 2 && ncol * nlevo.max(nlevi) >= PAR_WORK_THRESHOLD {
        let cols_per_block = ncol.div_ceil(current_num_threads() * 4).clamp(64, 512);
        let out_ch = DisjointChunksMut::new(dato, cols_per_block * nlevo);
        par_for_each_init(
            out_ch.len(),
            || {
                if nlevi > STACK_NLEVI_CAP {
                    ColScratch::new(nlevi, intyp, precompute_ln)
                } else {
                    ColScratch::new(0, 1, false)
                }
            },
            |scratch, bi| {
                let block_out = out_ch.take(bi);
                let col0 = bi * cols_per_block;
                let ncols_b = block_out.len() / nlevo;
                let block_in = &dati[col0 * nlevi..(col0 + ncols_b) * nlevi];
                let ps_chunk = &psfc[col0..col0 + ncols_b];
                run_nodes_block(
                    block_in, block_out, ps_chunk, None, None, 0, &prep, hbcofb, intyp, rule, kx,
                    nlevi, nlevo, scratch,
                );
            },
        );
    } else {
        let mut scratch = if nlevi > STACK_NLEVI_CAP {
            ColScratch::new(nlevi, intyp, precompute_ln)
        } else {
            ColScratch::new(0, 1, false)
        };
        run_nodes_block(
            dati,
            dato,
            psfc,
            None,
            None,
            0,
            &prep,
            hbcofb,
            intyp,
            rule,
            kx,
            nlevi,
            nlevo,
            &mut scratch,
        );
    }
    Ok(())
}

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
    vinth2p_nodes_pa_impl(
        dati, dato, hbcofa, hbcofb, p0, plevo, intyp, psfc, spvl, kxtrp, nlevi, ncol,
    )
}

/// Interpolate hybrid model levels to pressure levels directly into uninitialized F-order memory.
///
/// When `Ok(())` is returned, every element of `dato` has been initialized.
#[allow(clippy::too_many_arguments)]
pub fn vinth2p_nodes_pa_uninit(
    dati: &[f64],
    dato: &mut [MaybeUninit<f64>],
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
    vinth2p_nodes_pa_impl(
        dati, dato, hbcofa, hbcofb, p0, plevo, intyp, psfc, spvl, kxtrp, nlevi, ncol,
    )
}

/// Interpolate C-order `(nlevi, ncol)` `dati` directly into uninitialized F-order `(nlevo, ncol)`
/// `dato` without allocating or transposing `dati`.
#[allow(clippy::too_many_arguments)]
pub fn vinth2p_nodes_pa_c_in_uninit(
    dati_c: &[f64],
    dato_f: &mut [MaybeUninit<f64>],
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
        || dati_c.len() != nlevi * ncol
        || dato_f.len() != nlevo * ncol
    {
        return Err("vinth2p_nodes_pa input shapes are inconsistent".to_string());
    }
    if ncol == 0 || nlevo == 0 {
        return Ok(());
    }
    if nlevi < 2 || !(1..=3).contains(&intyp) {
        for slot in dato_f.iter_mut() {
            slot.write(spvl);
        }
        return Ok(());
    }

    let prep = prepare_hybrid_pressure_vectors(hbcofa, hbcofb, p0, plevo, intyp)?;
    let kx = kxtrp != 0;
    let rule = MissingRule::ExactSpvl(spvl);
    let precompute_ln = intyp == 2 && nlevi <= 2 * nlevo + 8;

    const STRIP_W: usize = 32;
    let run_strip = |col_start: usize,
                     w: usize,
                     out_chunk: &mut [MaybeUninit<f64>],
                     scratch: &mut (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)| {
        let (plevi_buf, plevi_ln_buf, plevi_ll_buf, data_buf) = scratch;
        // Load C-order strip into L1 buffer `[lane * nlevi + k]`? No: load `[k * w + lane]` unit-stride,
        // or transpose inside L1! Wait: `[k * w + lane]` is unit-stride for load AND `plevi` SIMD!
        let mut missing_any = false;
        let mut ps_mb = [0.0_f64; STRIP_W];
        for lane in 0..w {
            let ps = psfc[col_start + lane];
            if rule.ps_is_missing(ps) {
                missing_any = true;
            }
            ps_mb[lane] = ps * 0.01;
        }
        for k in 0..nlevi {
            let row = &dati_c[k * ncol + col_start..k * ncol + col_start + w];
            data_buf[k * w..k * w + w].copy_from_slice(row);
            let sa = prep.scaled_a_mb[k];
            let hb = hbcofb[k];
            let p_row = &mut plevi_buf[k * w..k * w + w];
            for lane in 0..w {
                p_row[lane] = sa + hb * ps_mb[lane];
            }
        }
        if intyp == 2 && precompute_ln {
            let top = prep.pure_top_count.min(nlevi);
            for (k, &ln_val) in prep.pure_pressure_ln[..top].iter().enumerate() {
                plevi_ln_buf[k * w..(k + 1) * w].fill(ln_val);
            }
            let start = top * w;
            if start < nlevi * w {
                precompute_ln_slice(
                    &plevi_buf[start..nlevi * w],
                    &mut plevi_ln_buf[start..nlevi * w],
                );
            }
        } else if intyp == 3 {
            for (dst, &p) in plevi_ll_buf[..nlevi * w]
                .iter_mut()
                .zip(plevi_buf[..nlevi * w].iter())
            {
                *dst = double_log_pressure(p);
            }
        }

        // Write F-order columns from L1 strip (each column `lane` writes contiguous `nlevo` slots).
        for lane in 0..w {
            let col_out = &mut out_chunk[lane * nlevo..(lane + 1) * nlevo];
            if missing_any && rule.ps_is_missing(psfc[col_start + lane]) {
                for slot in col_out {
                    slot.write(spvl);
                }
                continue;
            }
            let src = StridedCol {
                slice: &data_buf[..nlevi * w],
                base: lane,
                stride: w,
                len: nlevi,
            };
            let p_first = plevi_buf[lane];
            let p_last = plevi_buf[(nlevi - 1) * w + lane];
            let is_asc = p_first <= p_last;
            let bottom_idx = if is_asc { nlevi - 1 } else { 0 };
            let bottom_pair_idx = if is_asc { nlevi - 2 } else { 0 };
            let bottom_pressure = plevi_buf[bottom_idx * w + lane];
            let max_kp = nlevi - 2;
            let mut kp_hint = match (is_asc, prep.order) {
                (true, OutputOrder::Descending) | (false, OutputOrder::Ascending) => max_kp,
                _ => 0,
            };

            for k in 0..nlevo {
                let p_out = prep.plevo_mb[k];
                if p_out > bottom_pressure {
                    if !kx {
                        col_out[k].write(spvl);
                        continue;
                    }
                    let kp = bottom_pair_idx;
                    let d_lo = src.slice[kp * w + lane];
                    let d_hi = src.slice[(kp + 1) * w + lane];
                    let val = match intyp {
                        1 => interpolate_linear(
                            d_lo,
                            d_hi,
                            p_out,
                            plevi_buf[kp * w + lane],
                            plevi_buf[(kp + 1) * w + lane],
                        ),
                        2 => {
                            if precompute_ln {
                                let ln_lo = plevi_ln_buf[kp * w + lane];
                                let ln_hi = plevi_ln_buf[(kp + 1) * w + lane];
                                d_lo + (d_hi - d_lo) * (prep.plevo_ln[k] - ln_lo) / (ln_hi - ln_lo)
                            } else {
                                interpolate_log(
                                    d_lo,
                                    d_hi,
                                    p_out,
                                    plevi_buf[kp * w + lane],
                                    plevi_buf[(kp + 1) * w + lane],
                                )
                            }
                        }
                        3 => {
                            let ll_lo = plevi_ll_buf[kp * w + lane];
                            let ll_hi = plevi_ll_buf[(kp + 1) * w + lane];
                            interpolate_loglog_precomputed(
                                d_lo,
                                d_hi,
                                prep.plevo_ll[k],
                                ll_lo,
                                ll_hi - ll_lo,
                            )
                        }
                        _ => unreachable!(),
                    };
                    col_out[k].write(val);
                } else {
                    let kp = match (is_asc, prep.order) {
                        (true, OutputOrder::Descending) => {
                            while kp_hint > 0 && p_out <= plevi_buf[kp_hint * w + lane] {
                                kp_hint -= 1;
                            }
                            kp_hint
                        }
                        (true, OutputOrder::Ascending) => {
                            while kp_hint < max_kp && p_out > plevi_buf[(kp_hint + 1) * w + lane] {
                                kp_hint += 1;
                            }
                            kp_hint
                        }
                        (false, OutputOrder::Descending) => {
                            while kp_hint < max_kp && p_out < plevi_buf[(kp_hint + 1) * w + lane] {
                                kp_hint += 1;
                            }
                            kp_hint
                        }
                        (false, OutputOrder::Ascending) => {
                            while kp_hint > 0 && p_out >= plevi_buf[kp_hint * w + lane] {
                                kp_hint -= 1;
                            }
                            kp_hint
                        }
                        (_, OutputOrder::Unordered) => {
                            let mut lo = 0usize;
                            let mut hi = max_kp;
                            if is_asc {
                                if p_out <= plevi_buf[lane] {
                                    0
                                } else if p_out >= plevi_buf[max_kp * w + lane] {
                                    max_kp
                                } else {
                                    while lo < hi {
                                        let mid = lo + (hi - lo) / 2;
                                        if p_out <= plevi_buf[(mid + 1) * w + lane] {
                                            hi = mid;
                                        } else {
                                            lo = mid + 1;
                                        }
                                    }
                                    lo
                                }
                            } else if p_out >= plevi_buf[lane] {
                                0
                            } else if p_out <= plevi_buf[max_kp * w + lane] {
                                max_kp
                            } else {
                                while lo < hi {
                                    let mid = lo + (hi - lo) / 2;
                                    if p_out >= plevi_buf[(mid + 1) * w + lane] {
                                        hi = mid;
                                    } else {
                                        lo = mid + 1;
                                    }
                                }
                                lo
                            }
                        }
                    };
                    let d_lo = src.slice[kp * w + lane];
                    let d_hi = src.slice[(kp + 1) * w + lane];
                    let val = match intyp {
                        1 => interpolate_linear(
                            d_lo,
                            d_hi,
                            p_out,
                            plevi_buf[kp * w + lane],
                            plevi_buf[(kp + 1) * w + lane],
                        ),
                        2 => {
                            if precompute_ln {
                                let ln_lo = plevi_ln_buf[kp * w + lane];
                                let ln_hi = plevi_ln_buf[(kp + 1) * w + lane];
                                d_lo + (d_hi - d_lo) * (prep.plevo_ln[k] - ln_lo) / (ln_hi - ln_lo)
                            } else {
                                interpolate_log(
                                    d_lo,
                                    d_hi,
                                    p_out,
                                    plevi_buf[kp * w + lane],
                                    plevi_buf[(kp + 1) * w + lane],
                                )
                            }
                        }
                        3 => {
                            let ll_lo = plevi_ll_buf[kp * w + lane];
                            let ll_hi = plevi_ll_buf[(kp + 1) * w + lane];
                            interpolate_loglog_precomputed(
                                d_lo,
                                d_hi,
                                prep.plevo_ll[k],
                                ll_lo,
                                ll_hi - ll_lo,
                            )
                        }
                        _ => unreachable!(),
                    };
                    col_out[k].write(val);
                }
            }
        }
    };

    let make_scratch = || {
        (
            vec![0.0_f64; nlevi * STRIP_W],
            if precompute_ln {
                vec![0.0_f64; nlevi * STRIP_W]
            } else {
                Vec::new()
            },
            if intyp == 3 {
                vec![0.0_f64; nlevi * STRIP_W]
            } else {
                Vec::new()
            },
            vec![0.0_f64; nlevi * STRIP_W],
        )
    };

    if ncol >= 2 && ncol * nlevo.max(nlevi) >= PAR_WORK_THRESHOLD {
        let out_ch = DisjointChunksMut::new(dato_f, STRIP_W * nlevo);
        par_for_each_init(out_ch.len(), make_scratch, |scratch, strip_idx| {
            let out_chunk = out_ch.take(strip_idx);
            let col_start = strip_idx * STRIP_W;
            let w = out_chunk.len() / nlevo;
            run_strip(col_start, w, out_chunk, scratch);
        });
    } else {
        let mut scratch = make_scratch();
        for (strip_idx, out_chunk) in dato_f.chunks_mut(STRIP_W * nlevo).enumerate() {
            let col_start = strip_idx * STRIP_W;
            let w = out_chunk.len() / nlevo;
            run_strip(col_start, w, out_chunk, &mut scratch);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn vinth2p_ecmwf_nodes_pa_impl<S: F64OutSlot>(
    dati: &[f64],
    dato: &mut [S],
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
        for slot in dato.iter_mut() {
            slot.put(spvl);
        }
        return Ok(());
    }
    let prep = prepare_hybrid_pressure_vectors(hbcofa, hbcofb, p0, plevo, intyp)?;
    let kx = kxtrp != 0;
    let rule = MissingRule::ExactSpvl(spvl);
    let precompute_ln = intyp == 2 && nlevi <= 2 * nlevo + 8;

    if ncol >= 2 && ncol * nlevo.max(nlevi) >= PAR_WORK_THRESHOLD {
        let cols_per_block = ncol.div_ceil(current_num_threads() * 4).clamp(64, 512);
        let out_ch = DisjointChunksMut::new(dato, cols_per_block * nlevo);
        par_for_each_init(
            out_ch.len(),
            || {
                if nlevi > STACK_NLEVI_CAP {
                    ColScratch::new(nlevi, intyp, precompute_ln)
                } else {
                    ColScratch::new(0, 1, false)
                }
            },
            |scratch, bi| {
                let block_out = out_ch.take(bi);
                let col0 = bi * cols_per_block;
                let ncols_b = block_out.len() / nlevo;
                let block_in = &dati[col0 * nlevi..(col0 + ncols_b) * nlevi];
                let ps_c = &psfc[col0..col0 + ncols_b];
                let tb_c = &tbot[col0..col0 + ncols_b];
                let ph_c = &phis[col0..col0 + ncols_b];
                run_nodes_block(
                    block_in,
                    block_out,
                    ps_c,
                    Some(tb_c),
                    Some(ph_c),
                    varflg,
                    &prep,
                    hbcofb,
                    intyp,
                    rule,
                    kx,
                    nlevi,
                    nlevo,
                    scratch,
                );
            },
        );
    } else {
        let mut scratch = if nlevi > STACK_NLEVI_CAP {
            ColScratch::new(nlevi, intyp, precompute_ln)
        } else {
            ColScratch::new(0, 1, false)
        };
        run_nodes_block(
            dati,
            dato,
            psfc,
            Some(tbot),
            Some(phis),
            varflg,
            &prep,
            hbcofb,
            intyp,
            rule,
            kx,
            nlevi,
            nlevo,
            &mut scratch,
        );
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
    vinth2p_ecmwf_nodes_pa_impl(
        dati, dato, hbcofa, hbcofb, p0, plevo, intyp, psfc, spvl, kxtrp, varflg, tbot, phis, nlevi,
        ncol,
    )
}

/// Interpolate hybrid model levels to pressure levels with ECMWF extrapolation directly into
/// uninitialized F-order memory.
#[allow(clippy::too_many_arguments)]
pub fn vinth2p_ecmwf_nodes_pa_uninit(
    dati: &[f64],
    dato: &mut [MaybeUninit<f64>],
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
    vinth2p_ecmwf_nodes_pa_impl(
        dati, dato, hbcofa, hbcofb, p0, plevo, intyp, psfc, spvl, kxtrp, varflg, tbot, phis, nlevi,
        ncol,
    )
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

    let p0_delta_a_vec;
    let delta_b_vec;
    let mut p0_delta_a_stack = [0.0_f64; 64];
    let mut delta_b_stack = [0.0_f64; 64];
    let (p0_delta_a, delta_b): (&[f64], &[f64]) = if nlevo <= 64 {
        for k in 0..nlevo {
            p0_delta_a_stack[k] = p0 * (hbcofa[k] - hbcofa[k + 1]);
            delta_b_stack[k] = hbcofb[k] - hbcofb[k + 1];
        }
        (&p0_delta_a_stack[..nlevo], &delta_b_stack[..nlevo])
    } else {
        p0_delta_a_vec = (0..nlevo)
            .map(|k| p0 * (hbcofa[k] - hbcofa[k + 1]))
            .collect::<Vec<_>>();
        delta_b_vec = (0..nlevo)
            .map(|k| hbcofb[k] - hbcofb[k + 1])
            .collect::<Vec<_>>();
        (&p0_delta_a_vec, &delta_b_vec)
    };

    let write_block = |(block_out, ps_chunk): (&mut [S], &[f64])| {
        for (col_out, &ps) in block_out.chunks_exact_mut(nlevo).zip(ps_chunk.iter()) {
            for ((dst, &da), &db) in col_out
                .iter_mut()
                .zip(p0_delta_a.iter())
                .zip(delta_b.iter())
            {
                dst.put(ps.mul_add(db, da).abs());
            }
        }
    };

    if ncol >= 2 && ncol * nlevo >= 65_536 {
        let n_threads = current_num_threads().min(8);
        let cols_per_block = ncol.div_ceil(n_threads).max(512);
        let dph_ch = DisjointChunksMut::new(dph, cols_per_block * nlevo);
        par_for_each_index(dph_ch.len(), &|bi| {
            let block = dph_ch.take(bi);
            let col0 = bi * cols_per_block;
            let ncols_b = block.len() / nlevo;
            write_block((block, &psfc[col0..col0 + ncols_b]));
        });
    } else {
        write_block((dph, psfc));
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
            for ((dst, &sa), &hb) in col_out.iter_mut().zip(scaled_a.iter()).zip(hbcofb.iter()) {
                dst.put(sa + hb * ps);
            }
        }
    };

    if ncol >= 2 && ncol * nlev >= PAR_WORK_THRESHOLD {
        let p_ch = DisjointChunksMut::new(pressure, cols_per_block * nlev);
        par_for_each_index(p_ch.len(), &|bi| {
            let block = p_ch.take(bi);
            let col0 = bi * cols_per_block;
            let ncols_b = block.len() / nlev;
            write_block((block, &psfc[col0..col0 + ncols_b]));
        });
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

const SIGMA_STRIP_W: usize = 32;

#[derive(Clone, Copy)]
struct DisjointF64Ptr(*mut f64);

// SAFETY: Callers partition `(outer, j0..j0+w)` disjointly across tasks.
unsafe impl Send for DisjointF64Ptr {}
// SAFETY: Same disjoint invariant as `Send`.
unsafe impl Sync for DisjointF64Ptr {}

struct PreparedSigmaLevels {
    is_ascending: bool,
    s_min: f64,
    s_max: f64,
    inv_dsig: Vec<f64>,
    sigmai_ln: Vec<f64>,
    inv_dln_sig: Vec<f64>,
    sigmai_dlog: Vec<f64>,
    inv_ddlog_sig: Vec<f64>,
}

impl PreparedSigmaLevels {
    fn new(sigmai: &[f64], intyp: i32) -> Self {
        let nlevi = sigmai.len();
        let is_ascending = levels_ascending(sigmai);
        let (s_min, s_max) = if is_ascending {
            (sigmai[0], sigmai[nlevi - 1])
        } else {
            (sigmai[nlevi - 1], sigmai[0])
        };
        let mut inv_dsig = Vec::new();
        let mut sigmai_ln = Vec::new();
        let mut inv_dln_sig = Vec::new();
        let mut sigmai_dlog = Vec::new();
        let mut inv_ddlog_sig = Vec::new();
        match intyp {
            1 => {
                inv_dsig = sigmai.windows(2).map(|w| 1.0 / (w[1] - w[0])).collect();
            }
            2 => {
                sigmai_ln = sigmai
                    .iter()
                    .map(|&s| if s > 0.0 { fast_ln_f64_hp(s) } else { f64::NAN })
                    .collect();
                inv_dln_sig = sigmai_ln.windows(2).map(|w| 1.0 / (w[1] - w[0])).collect();
            }
            3 => {
                sigmai_dlog = sigmai.iter().map(|&s| double_log_pressure(s)).collect();
                inv_ddlog_sig = sigmai_dlog
                    .windows(2)
                    .map(|w| 1.0 / (w[1] - w[0]))
                    .collect();
            }
            _ => {}
        }
        Self {
            is_ascending,
            s_min,
            s_max,
            inv_dsig,
            sigmai_ln,
            inv_dln_sig,
            sigmai_dlog,
            inv_ddlog_sig,
        }
    }
}

#[inline(always)]
fn locate_sigma_bracket_hint(
    sout: f64,
    sigmai: &[f64],
    is_ascending: bool,
    kp_hint: &mut usize,
) -> usize {
    let max_kp = sigmai.len() - 2;
    let mut kp = (*kp_hint).min(max_kp);
    if is_ascending {
        if sout <= sigmai[0] {
            *kp_hint = 0;
            return 0;
        }
        if sout >= sigmai[max_kp] {
            *kp_hint = max_kp;
            return max_kp;
        }
        while kp > 0 && sout <= sigmai[kp] {
            kp -= 1;
        }
        while kp < max_kp && sout > sigmai[kp + 1] {
            kp += 1;
        }
    } else {
        if sout >= sigmai[0] {
            *kp_hint = 0;
            return 0;
        }
        if sout <= sigmai[max_kp] {
            *kp_hint = max_kp;
            return max_kp;
        }
        while kp > 0 && sout >= sigmai[kp] {
            kp -= 1;
        }
        while kp < max_kp && sout < sigmai[kp + 1] {
            kp += 1;
        }
    }
    *kp_hint = kp;
    kp
}

#[allow(clippy::too_many_arguments)]
fn sigma2hybrid_column<S: ColumnSource, D: ColumnSink>(
    src: &S,
    sink: &mut D,
    sigmai: &[f64],
    prep: &PreparedSigmaLevels,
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

    let is_ascending = prep.is_ascending;
    let s_min = prep.s_min;
    let s_max = prep.s_max;
    let mut kp_hint = 0usize;

    for k in 0..nlevo {
        let sout = sigmao_col(k);
        if !sout.is_finite() || sout < s_min || sout > s_max {
            sink.set_missing(k, spvl);
            continue;
        }
        let kp = locate_sigma_bracket_hint(sout, sigmai, is_ascending, &mut kp_hint);
        if intyp == 2 && (sout <= 0.0 || sigmai[kp] <= 0.0 || sigmai[kp + 1] <= 0.0) {
            sink.set_missing(k, spvl);
            continue;
        }
        let d_lo = src.get_f64(kp);
        let d_hi = src.get_f64(kp + 1);
        let val = match intyp {
            1 => d_lo + (d_hi - d_lo) * ((sout - sigmai[kp]) * prep.inv_dsig[kp]),
            2 => {
                d_lo + (d_hi - d_lo)
                    * ((fast_ln_f64_hp(sout) - prep.sigmai_ln[kp]) * prep.inv_dln_sig[kp])
            }
            3 => {
                d_lo + (d_hi - d_lo)
                    * ((double_log_pressure(sout) - prep.sigmai_dlog[kp]) * prep.inv_ddlog_sig[kp])
            }
            _ => unreachable!(),
        };
        sink.set_f64(k, val);
    }
}

#[allow(clippy::too_many_arguments)]
fn sigma2hybrid_nodes_impl<S: F64OutSlot>(
    dati: &[f64],
    dato: &mut [S],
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
        for slot in dato.iter_mut() {
            slot.put(spvl);
        }
        return Ok(());
    }
    let prep = PreparedSigmaLevels::new(sigmai, intyp);

    if ncol >= 2 && ncol * nlevo.max(nlevi) >= PAR_WORK_THRESHOLD {
        let cols_per_block = ncol.div_ceil(current_num_threads() * 4).clamp(64, 512);
        let out_ch = DisjointChunksMut::new(dato, cols_per_block * nlevo);
        par_for_each_index(out_ch.len(), &|bi| {
            let block_out = out_ch.take(bi);
            let col0 = bi * cols_per_block;
            let ncols_b = block_out.len() / nlevo;
            let block_in = &dati[col0 * nlevi..(col0 + ncols_b) * nlevi];
            let block_sig = &sigmao[col0 * nlevo..(col0 + ncols_b) * nlevo];
            for ((col_in, col_out), sig_col) in block_in
                .chunks_exact(nlevi)
                .zip(block_out.chunks_exact_mut(nlevo))
                .zip(block_sig.chunks_exact(nlevo))
            {
                let src = col_in;
                let mut sink = SlotSliceSink(col_out);
                sigma2hybrid_column(
                    &src,
                    &mut sink,
                    sigmai,
                    &prep,
                    |k| sig_col[k],
                    nlevo,
                    intyp,
                    spvl,
                );
            }
        });
    } else {
        for j in 0..ncol {
            let src = &dati[j * nlevi..(j + 1) * nlevi];
            let mut sink = SlotSliceSink(&mut dato[j * nlevo..(j + 1) * nlevo]);
            let sig_col = &sigmao[j * nlevo..(j + 1) * nlevo];
            sigma2hybrid_column(
                &src,
                &mut sink,
                sigmai,
                &prep,
                |k| sig_col[k],
                nlevo,
                intyp,
                spvl,
            );
        }
    }
    Ok(())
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
    sigma2hybrid_nodes_impl(dati, dato, sigmai, sigmao, intyp, spvl, nlevi, ncol, nlevo)
}

/// Interpolate from sigma coordinates to hybrid coordinates directly into uninitialized memory.
#[allow(clippy::too_many_arguments)]
pub fn sigma2hybrid_nodes_uninit(
    dati: &[f64],
    dato: &mut [MaybeUninit<f64>],
    sigmai: &[f64],
    sigmao: &[f64],
    intyp: i32,
    spvl: f64,
    nlevi: usize,
    ncol: usize,
    nlevo: usize,
) -> Result<(), String> {
    sigma2hybrid_nodes_impl(dati, dato, sigmai, sigmao, intyp, spvl, nlevi, ncol, nlevo)
}

struct SigmaStripScratch {
    data_tile: Vec<f64>,
    out_tile: Vec<f64>,
}

impl SigmaStripScratch {
    fn new(nlevi: usize, nlevo: usize) -> Self {
        Self {
            data_tile: vec![0.0; nlevi * SIGMA_STRIP_W],
            out_tile: vec![0.0; nlevo * SIGMA_STRIP_W],
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_sigma2hybrid_c_strip(
    data_plane: &[f64],
    ps_plane: &[f64],
    sigmai: &[f64],
    prep: &PreparedSigmaLevels,
    scaled_a: &[f64],
    hybm: &[f64],
    intyp: i32,
    spvl: f64,
    outer: usize,
    j0: usize,
    w: usize,
    nlevi: usize,
    nlevo: usize,
    ninner: usize,
    out_ptr: DisjointF64Ptr,
    scratch: &mut SigmaStripScratch,
) {
    let out_plane = nlevo * ninner;
    let out_base = outer * out_plane + j0;
    let data_tile = &mut scratch.data_tile[..nlevi * w];
    for k in 0..nlevi {
        data_tile[k * w..k * w + w]
            .copy_from_slice(&data_plane[k * ninner + j0..k * ninner + j0 + w]);
    }

    let mut inv_ps = [0.0_f64; SIGMA_STRIP_W];
    for (lane, slot) in inv_ps.iter_mut().enumerate().take(w) {
        *slot = 1.0 / ps_plane[j0 + lane];
    }

    let is_ascending = prep.is_ascending;
    let s_min = prep.s_min;
    let s_max = prep.s_max;
    let mut kp_lanes = [0usize; SIGMA_STRIP_W];
    let mut sout_row = [0.0_f64; SIGMA_STRIP_W];
    let mut sout_ln = [0.0_f64; SIGMA_STRIP_W];
    let out_tile = &mut scratch.out_tile[..nlevo * w];

    for k_out in 0..nlevo {
        let sa = scaled_a[k_out];
        let hb = hybm[k_out];
        let mut all_valid = true;
        for lane in 0..w {
            let sout = sa.mul_add(inv_ps[lane], hb);
            sout_row[lane] = sout;
            if !sout.is_finite() || sout < s_min || sout > s_max || (intyp == 2 && sout <= 0.0) {
                all_valid = false;
            }
        }
        let out_row = &mut out_tile[k_out * w..k_out * w + w];

        if all_valid {
            for (lane, &sout) in sout_row.iter().enumerate().take(w) {
                locate_sigma_bracket_hint(sout, sigmai, is_ascending, &mut kp_lanes[lane]);
            }
            let kp0 = kp_lanes[0];
            let uniform = kp_lanes[..w].iter().all(|&kp| kp == kp0);
            if uniform
                && (intyp != 2 || (sigmai[kp0] > 0.0 && sigmai[kp0 + 1] > 0.0))
                && (intyp == 1 || intyp == 2)
            {
                let d_lo_row = &data_tile[kp0 * w..kp0 * w + w];
                let d_hi_row = &data_tile[(kp0 + 1) * w..(kp0 + 1) * w + w];
                if intyp == 1 {
                    let s_lo = sigmai[kp0];
                    let inv_ds = prep.inv_dsig[kp0];
                    for lane in 0..w {
                        let d_lo = d_lo_row[lane];
                        let t = (sout_row[lane] - s_lo) * inv_ds;
                        out_row[lane] = (d_hi_row[lane] - d_lo).mul_add(t, d_lo);
                    }
                } else {
                    fast_ln_f64_hp_slice(&sout_row[..w], &mut sout_ln[..w]);
                    let ln_lo = prep.sigmai_ln[kp0];
                    let inv_dln = prep.inv_dln_sig[kp0];
                    for lane in 0..w {
                        let d_lo = d_lo_row[lane];
                        let t = (sout_ln[lane] - ln_lo) * inv_dln;
                        out_row[lane] = (d_hi_row[lane] - d_lo).mul_add(t, d_lo);
                    }
                }
                continue;
            }
        }

        for lane in 0..w {
            let sout = sout_row[lane];
            if !sout.is_finite() || sout < s_min || sout > s_max {
                out_row[lane] = spvl;
                continue;
            }
            let kp = locate_sigma_bracket_hint(sout, sigmai, is_ascending, &mut kp_lanes[lane]);
            if intyp == 2 && (sout <= 0.0 || sigmai[kp] <= 0.0 || sigmai[kp + 1] <= 0.0) {
                out_row[lane] = spvl;
                continue;
            }
            let d_lo = data_tile[kp * w + lane];
            let d_hi = data_tile[(kp + 1) * w + lane];
            out_row[lane] = match intyp {
                1 => d_lo + (d_hi - d_lo) * ((sout - sigmai[kp]) * prep.inv_dsig[kp]),
                2 => {
                    d_lo + (d_hi - d_lo)
                        * ((fast_ln_f64_hp(sout) - prep.sigmai_ln[kp]) * prep.inv_dln_sig[kp])
                }
                3 => {
                    d_lo + (d_hi - d_lo)
                        * ((double_log_pressure(sout) - prep.sigmai_dlog[kp])
                            * prep.inv_ddlog_sig[kp])
                }
                _ => unreachable!(),
            };
        }
    }

    for (k_out, src_row) in out_tile.chunks_exact(w).enumerate().take(nlevo) {
        let dst_off = out_base + k_out * ninner;
        // SAFETY: `(outer, j0..j0+w)` is disjoint across all tasks and `k_out < nlevo`.
        unsafe {
            std::ptr::copy_nonoverlapping(src_row.as_ptr(), out_ptr.0.add(dst_off), w);
        }
    }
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
    if nlevi < 2 || !(1..=3).contains(&intyp) {
        dato_flat.fill(spvl);
        return Ok(());
    }

    let prep = PreparedSigmaLevels::new(sigmai, intyp);
    let scaled_a: Vec<f64> = hyam.iter().map(|&a| a * p0).collect();
    let in_plane = nlevi * ninner;
    let total_work = nouter * ninner * nlevo.max(nlevi);
    let parallel = nouter * ninner >= 2 && total_work >= PAR_WORK_THRESHOLD;

    if ninner == 1 {
        if parallel {
            let out_ch = DisjointChunksMut::new(dato_flat, nlevo);
            par_for_each_index(out_ch.len(), &|o_idx| {
                let oi = &dati_flat[o_idx * in_plane..(o_idx + 1) * in_plane];
                let mut col_out = out_ch.take(o_idx);
                let inv_ps = 1.0 / psfc[o_idx];
                sigma2hybrid_column(
                    &oi,
                    &mut col_out,
                    sigmai,
                    &prep,
                    |k| scaled_a[k].mul_add(inv_ps, hybm[k]),
                    nlevo,
                    intyp,
                    spvl,
                );
            });
        } else {
            for ((oi, oo), op) in dati_flat
                .chunks(in_plane)
                .zip(dato_flat.chunks_mut(nlevo))
                .zip(psfc.chunks(1))
            {
                let inv_ps = 1.0 / op[0];
                let mut col_out = oo;
                sigma2hybrid_column(
                    &oi,
                    &mut col_out,
                    sigmai,
                    &prep,
                    |k| scaled_a[k].mul_add(inv_ps, hybm[k]),
                    nlevo,
                    intyp,
                    spvl,
                );
            }
        }
        return Ok(());
    }

    let strips_per_outer = ninner.div_ceil(SIGMA_STRIP_W);
    let total_strips = nouter * strips_per_outer;
    let out_ptr = DisjointF64Ptr(dato_flat.as_mut_ptr());

    if parallel {
        par_for_each_init(
            total_strips,
            || SigmaStripScratch::new(nlevi, nlevo),
            |scratch, strip_id| {
                let outer = strip_id / strips_per_outer;
                let tile = strip_id % strips_per_outer;
                let j0 = tile * SIGMA_STRIP_W;
                let w = (ninner - j0).min(SIGMA_STRIP_W);
                let in_off = outer * in_plane;
                let ps_off = outer * ninner;
                run_sigma2hybrid_c_strip(
                    &dati_flat[in_off..in_off + in_plane],
                    &psfc[ps_off..ps_off + ninner],
                    sigmai,
                    &prep,
                    &scaled_a,
                    hybm,
                    intyp,
                    spvl,
                    outer,
                    j0,
                    w,
                    nlevi,
                    nlevo,
                    ninner,
                    out_ptr,
                    scratch,
                );
            },
        );
    } else {
        let mut scratch = SigmaStripScratch::new(nlevi, nlevo);
        for strip_id in 0..total_strips {
            let outer = strip_id / strips_per_outer;
            let tile = strip_id % strips_per_outer;
            let j0 = tile * SIGMA_STRIP_W;
            let w = (ninner - j0).min(SIGMA_STRIP_W);
            let in_off = outer * in_plane;
            let ps_off = outer * ninner;
            run_sigma2hybrid_c_strip(
                &dati_flat[in_off..in_off + in_plane],
                &psfc[ps_off..ps_off + ninner],
                sigmai,
                &prep,
                &scaled_a,
                hybm,
                intyp,
                spvl,
                outer,
                j0,
                w,
                nlevi,
                nlevo,
                ninner,
                out_ptr,
                &mut scratch,
            );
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
