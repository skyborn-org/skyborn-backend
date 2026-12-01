// Modern Zero-Transpose ND Kernels (`f32` / `f64` I/O, `f64` internal precision)

use rayon::prelude::*;
use skyborn_core::{BackendFloat, PAR_WORK_THRESHOLD};

use super::{
    interp_hybrid_column, prepare_hybrid_pressure_vectors, ColScratch, ColumnSink, ColumnSource,
    EcmwfParams, FloatSlice, MissingRule, ReductionKind, StridedCol, StridedSink, RD_GEO,
    TV_Q_COEFF,
};

/// Wrapper allowing parallel disjoint writes across `(outer, inner)` tiles.
struct DisjointMutPtr<T>(*mut T);

// SAFETY: Callers partition `(outer, inner)` column indices disjointly across tasks, and
// `(outer, k, inner) -> outer * (nlev * ninner) + k * ninner + inner` is injective.
unsafe impl<T: Send> Send for DisjointMutPtr<T> {}
// SAFETY: Same disjoint-index invariant as `Send`.
unsafe impl<T: Send> Sync for DisjointMutPtr<T> {}

impl<T> Copy for DisjointMutPtr<T> {}
impl<T> Clone for DisjointMutPtr<T> {
    fn clone(&self) -> Self {
        *self
    }
}

struct DisjointStridedSink<T> {
    ptr: DisjointMutPtr<T>,
    base: usize,
    stride: usize,
}

impl<T: BackendFloat> ColumnSink for DisjointStridedSink<T> {
    #[inline(always)]
    fn set_f64(&mut self, k: usize, val: f64) {
        // SAFETY: `(base, k, stride)` belongs exclusively to the current task's `(outer, inner)` pair.
        unsafe {
            *self.ptr.0.add(self.base + k * self.stride) = T::from_f64(val);
        }
    }

    #[inline(always)]
    fn set_missing(&mut self, k: usize, missing_val: f64) {
        // SAFETY: Same disjoint `(outer, inner)` ownership invariant.
        unsafe {
            *self.ptr.0.add(self.base + k * self.stride) = T::from_f64(missing_val);
        }
    }

    #[inline(always)]
    fn fill_missing(&mut self, nlevo: usize, missing_val: f64) {
        let fill = T::from_f64(missing_val);
        let mut idx = self.base;
        for _ in 0..nlevo {
            // SAFETY: Same disjoint `(outer, inner)` ownership invariant.
            unsafe {
                *self.ptr.0.add(idx) = fill;
            }
            idx += self.stride;
        }
    }
}

struct ReduceSink<'a> {
    sum: &'a mut [f64],
    count: &'a mut [usize],
    spvl: Option<f64>,
}

impl<'a> ColumnSink for ReduceSink<'a> {
    #[inline(always)]
    fn set_f64(&mut self, k: usize, val: f64) {
        if !val.is_nan()
            && match self.spvl {
                Some(s) if !s.is_nan() => val != s,
                _ => true,
            }
        {
            self.sum[k] += val;
            self.count[k] += 1;
        }
    }

    #[inline(always)]
    fn set_missing(&mut self, _k: usize, _missing_val: f64) {}

    #[inline(always)]
    fn fill_missing(&mut self, _nlevo: usize, _missing_val: f64) {}
}

#[inline(always)]
fn geopotential_column_core<S: ColumnSource, D: ColumnSink>(
    t_col: &S,
    q_col: &S,
    out_col: &mut D,
    psfc: f64,
    phis: f64,
    scaled_a: &[f64],
    hybi: &[f64],
    return_geopotential: bool,
    gravity: f64,
) {
    let nlev = t_col.len();
    let mut p_lower = scaled_a[nlev] + hybi[nlev] * psfc;
    let mut phi_half = phis;

    for k in (0..nlev).rev() {
        let p_upper = scaled_a[k] + hybi[k] * psfc;
        let (dlog_p, alpha_full) = if k == 0 && p_upper <= 0.0 {
            ((p_lower / 0.1).ln(), 2.0_f64.ln())
        } else {
            let dlp = (p_lower / p_upper).ln();
            let af = 1.0 - (p_upper / (p_lower - p_upper)) * dlp;
            (dlp, af)
        };
        let tv_level = RD_GEO * t_col.get_f64(k) * (1.0 + TV_Q_COEFF * q_col.get_f64(k));
        let phi_full = phi_half + tv_level * alpha_full;
        let out_val = if return_geopotential {
            phi_full
        } else {
            phi_full / gravity
        };
        out_col.set_f64(k, out_val);
        phi_half += tv_level * dlog_p;
        p_lower = p_upper;
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn hydrostatic_column_core<S: ColumnSource, D: ColumnSink>(
    t_col: &S,
    q_col: &S,
    dp_col: &mut D,
    z_col: &mut D,
    psfc: f64,
    phis: f64,
    scaled_a: &[f64],
    hybi: &[f64],
    p0_delta_a: &[f64],
    delta_b: &[f64],
    return_geopotential: bool,
    gravity: f64,
) {
    let nlev = t_col.len();
    let mut p_lower = scaled_a[nlev] + hybi[nlev] * psfc;
    let mut phi_half = phis;

    for k in (0..nlev).rev() {
        let p_upper = scaled_a[k] + hybi[k] * psfc;
        let (dlog_p, alpha_full) = if k == 0 && p_upper <= 0.0 {
            ((p_lower / 0.1).ln(), 2.0_f64.ln())
        } else {
            let dlp = (p_lower / p_upper).ln();
            let af = 1.0 - (p_upper / (p_lower - p_upper)) * dlp;
            (dlp, af)
        };
        let tv_level = RD_GEO * t_col.get_f64(k) * (1.0 + TV_Q_COEFF * q_col.get_f64(k));
        let phi_full = phi_half + tv_level * alpha_full;
        let z_val = if return_geopotential {
            phi_full
        } else {
            phi_full / gravity
        };
        dp_col.set_f64(k, (p0_delta_a[k] + delta_b[k] * psfc).abs());
        z_col.set_f64(k, z_val);
        phi_half += tv_level * dlog_p;
        p_lower = p_upper;
    }
}

/// Compute hybrid-layer pressure thickness in C-order `(nouter, nlevo, ninner)` where
/// `nlevo = hyai.len() - 1` and `ps` has length `nouter * ninner`.
///
/// Works for any `lev_axis` without transposing:
/// - `lev_axis = 0`: `nouter = 1, ninner = ps.len()`
/// - `lev_axis = -1`: `nouter = ps.len(), ninner = 1`
#[allow(clippy::too_many_arguments)]
pub fn delta_pressure_hybrid_nd<TP: BackendFloat, TOut: BackendFloat>(
    ps: &[TP],
    hyai: &[f64],
    hybi: &[f64],
    p0: f64,
    nouter: usize,
    ninner: usize,
    out: &mut [TOut],
) -> Result<(), String> {
    if hyai.len() != hybi.len() {
        return Err("hyai and hybi must have the same length".to_string());
    }
    if hyai.len() < 2 {
        return Err("hyai and hybi must have at least 2 interface levels".to_string());
    }
    let nlevo = hyai.len() - 1;
    let cols = nouter * ninner;
    if ps.len() != cols {
        return Err(format!(
            "ps length {} does not match nouter * ninner ({cols})",
            ps.len()
        ));
    }
    if out.len() != nlevo * cols {
        return Err(format!(
            "out length {} does not match nlevo * nouter * ninner ({})",
            out.len(),
            nlevo * cols
        ));
    }
    if cols == 0 {
        return Ok(());
    }

    let p0_delta_a: Vec<f64> = (0..nlevo).map(|k| p0 * (hyai[k] - hyai[k + 1])).collect();
    let delta_b: Vec<f64> = (0..nlevo).map(|k| hybi[k] - hybi[k + 1]).collect();
    let total_work = nlevo * cols;

    if ninner == 1 {
        // Sequential unit-stride columns (`lev_axis = -1`): each column is contiguous `nlevo`.
        if nouter >= 2 && total_work >= PAR_WORK_THRESHOLD {
            out.par_chunks_mut(nlevo)
                .zip(ps.par_iter())
                .for_each(|(col_out, &ps_val)| {
                    let ps_f = ps_val.to_f64();
                    for k in 0..nlevo {
                        col_out[k] = TOut::from_f64((p0_delta_a[k] + delta_b[k] * ps_f).abs());
                    }
                });
        } else {
            for (col_out, &ps_val) in out.chunks_mut(nlevo).zip(ps.iter()) {
                let ps_f = ps_val.to_f64();
                for k in 0..nlevo {
                    col_out[k] = TOut::from_f64((p0_delta_a[k] + delta_b[k] * ps_f).abs());
                }
            }
        }
    } else if nouter == 1 {
        // `lev_axis = 0`: each level `k` is a contiguous slice of length `ninner`.
        if nlevo >= 2 && total_work >= PAR_WORK_THRESHOLD {
            out.par_chunks_mut(ninner)
                .enumerate()
                .for_each(|(k, row_out)| {
                    let da = p0_delta_a[k];
                    let db = delta_b[k];
                    for (dst, &ps_val) in row_out.iter_mut().zip(ps.iter()) {
                        *dst = TOut::from_f64((da + db * ps_val.to_f64()).abs());
                    }
                });
        } else {
            for (k, row_out) in out.chunks_mut(ninner).enumerate() {
                let da = p0_delta_a[k];
                let db = delta_b[k];
                for (dst, &ps_val) in row_out.iter_mut().zip(ps.iter()) {
                    *dst = TOut::from_f64((da + db * ps_val.to_f64()).abs());
                }
            }
        }
    } else {
        // General middle `lev_axis`: `(nouter, nlevo, ninner)`.
        let out_plane = nlevo * ninner;
        let run_outer = |(plane_out, plane_ps): (&mut [TOut], &[TP])| {
            for k in 0..nlevo {
                let da = p0_delta_a[k];
                let db = delta_b[k];
                let row = &mut plane_out[k * ninner..(k + 1) * ninner];
                for (dst, &ps_val) in row.iter_mut().zip(plane_ps.iter()) {
                    *dst = TOut::from_f64((da + db * ps_val.to_f64()).abs());
                }
            }
        };
        if total_work >= PAR_WORK_THRESHOLD {
            out.par_chunks_mut(out_plane)
                .zip(ps.par_chunks(ninner))
                .for_each(run_outer);
        } else {
            for pair in out.chunks_mut(out_plane).zip(ps.chunks(ninner)) {
                run_outer(pair);
            }
        }
    }

    Ok(())
}

/// Compute geopotential height (or geopotential when `return_geopotential = true`) on hybrid
/// model levels for arbitrary `(nouter, nlev, ninner)` C-order arrays without transposing.
#[allow(clippy::too_many_arguments)]
pub fn geopotential_height_hybrid_nd<TIn: BackendFloat, TOut: BackendFloat>(
    t: &[TIn],
    q: &[TIn],
    ps: FloatSlice<'_>,
    phis: FloatSlice<'_>,
    hyai: &[f64],
    hybi: &[f64],
    p0: f64,
    nouter: usize,
    nlev: usize,
    ninner: usize,
    return_geopotential: bool,
    gravity: f64,
    out: &mut [TOut],
) -> Result<(), String> {
    if nlev == 0 {
        return Err("geopotential_height_hybrid_nd requires nlev >= 1".to_string());
    }
    if !return_geopotential && (!gravity.is_finite() || gravity <= 0.0) {
        return Err("gravity must be a finite positive scalar".to_string());
    }
    if hyai.len() != nlev + 1 || hybi.len() != nlev + 1 {
        return Err("hyai and hybi must have length nlev + 1".to_string());
    }
    let total = nouter * nlev * ninner;
    let cols = nouter * ninner;
    if t.len() != total
        || q.len() != total
        || out.len() != total
        || ps.len() != cols
        || phis.len() != cols
    {
        return Err("geopotential_height_hybrid_nd input shapes are inconsistent".to_string());
    }
    if cols == 0 {
        return Ok(());
    }

    let scaled_a: Vec<f64> = hyai.iter().map(|&a| a * p0).collect();

    if ninner == 1 {
        if nouter >= 2 && total >= PAR_WORK_THRESHOLD {
            t.par_chunks(nlev)
                .zip(q.par_chunks(nlev))
                .zip(out.par_chunks_mut(nlev))
                .enumerate()
                .for_each(|(col, ((t_col, q_col), mut out_col))| {
                    geopotential_column_core(
                        &t_col,
                        &q_col,
                        &mut out_col,
                        ps.get_f64(col),
                        phis.get_f64(col),
                        &scaled_a,
                        hybi,
                        return_geopotential,
                        gravity,
                    );
                });
        } else {
            for col in 0..nouter {
                let t_col = &t[col * nlev..(col + 1) * nlev];
                let q_col = &q[col * nlev..(col + 1) * nlev];
                let mut out_col = &mut out[col * nlev..(col + 1) * nlev];
                geopotential_column_core(
                    &t_col,
                    &q_col,
                    &mut out_col,
                    ps.get_f64(col),
                    phis.get_f64(col),
                    &scaled_a,
                    hybi,
                    return_geopotential,
                    gravity,
                );
            }
        }
    } else {
        let plane = nlev * ninner;
        let run_outer = |(outer, ((t_plane, q_plane), out_plane)): (
            usize,
            ((&[TIn], &[TIn]), &mut [TOut]),
        )| {
            let col_base = outer * ninner;
            for inner in 0..ninner {
                let col_idx = col_base + inner;
                let t_col = StridedCol {
                    slice: t_plane,
                    base: inner,
                    stride: ninner,
                    len: nlev,
                };
                let q_col = StridedCol {
                    slice: q_plane,
                    base: inner,
                    stride: ninner,
                    len: nlev,
                };
                let mut out_col = StridedSink {
                    slice: out_plane,
                    base: inner,
                    stride: ninner,
                };
                geopotential_column_core(
                    &t_col,
                    &q_col,
                    &mut out_col,
                    ps.get_f64(col_idx),
                    phis.get_f64(col_idx),
                    &scaled_a,
                    hybi,
                    return_geopotential,
                    gravity,
                );
            }
        };

        if nouter >= 8 && total >= PAR_WORK_THRESHOLD {
            t.par_chunks(plane)
                .zip(q.par_chunks(plane))
                .zip(out.par_chunks_mut(plane))
                .enumerate()
                .for_each(run_outer);
        } else if nouter * ninner >= 2 && total >= PAR_WORK_THRESHOLD {
            const INNER_TILE: usize = 64;
            let n_tiles = ninner.div_ceil(INNER_TILE);
            let out_ptr = DisjointMutPtr(out.as_mut_ptr());
            (0..nouter * n_tiles).into_par_iter().for_each(|task_id| {
                let outer = task_id / n_tiles;
                let tile = task_id % n_tiles;
                let inner_start = tile * INNER_TILE;
                let inner_end = (inner_start + INNER_TILE).min(ninner);
                let plane_off = outer * plane;
                let t_plane = &t[plane_off..plane_off + plane];
                let q_plane = &q[plane_off..plane_off + plane];
                let col_base = outer * ninner;
                for inner in inner_start..inner_end {
                    let col_idx = col_base + inner;
                    let t_col = StridedCol {
                        slice: t_plane,
                        base: inner,
                        stride: ninner,
                        len: nlev,
                    };
                    let q_col = StridedCol {
                        slice: q_plane,
                        base: inner,
                        stride: ninner,
                        len: nlev,
                    };
                    let mut out_col = DisjointStridedSink {
                        ptr: out_ptr,
                        base: plane_off + inner,
                        stride: ninner,
                    };
                    geopotential_column_core(
                        &t_col,
                        &q_col,
                        &mut out_col,
                        ps.get_f64(col_idx),
                        phis.get_f64(col_idx),
                        &scaled_a,
                        hybi,
                        return_geopotential,
                        gravity,
                    );
                }
            });
        } else {
            for item in t
                .chunks(plane)
                .zip(q.chunks(plane))
                .zip(out.chunks_mut(plane))
                .enumerate()
            {
                run_outer(item);
            }
        }
    }

    Ok(())
}

/// Fused single-pass hydrostatic kernel returning both layer thickness (`delta_p_out`)
/// and geopotential height / geopotential (`z_or_phi_out`) for `(nouter, nlev, ninner)`.
#[allow(clippy::too_many_arguments)]
pub fn hybrid_hydrostatic_nd<TIn: BackendFloat, TOut: BackendFloat>(
    t: &[TIn],
    q: &[TIn],
    ps: FloatSlice<'_>,
    phis: FloatSlice<'_>,
    hyai: &[f64],
    hybi: &[f64],
    p0: f64,
    nouter: usize,
    nlev: usize,
    ninner: usize,
    return_geopotential: bool,
    gravity: f64,
    delta_p_out: &mut [TOut],
    z_or_phi_out: &mut [TOut],
) -> Result<(), String> {
    if nlev == 0 {
        return Err("hybrid_hydrostatic_nd requires nlev >= 1".to_string());
    }
    if !return_geopotential && (!gravity.is_finite() || gravity <= 0.0) {
        return Err("gravity must be a finite positive scalar".to_string());
    }
    if hyai.len() != nlev + 1 || hybi.len() != nlev + 1 {
        return Err("hyai and hybi must have length nlev + 1".to_string());
    }
    let total = nouter * nlev * ninner;
    let cols = nouter * ninner;
    if t.len() != total
        || q.len() != total
        || delta_p_out.len() != total
        || z_or_phi_out.len() != total
        || ps.len() != cols
        || phis.len() != cols
    {
        return Err("hybrid_hydrostatic_nd input shapes are inconsistent".to_string());
    }
    if cols == 0 {
        return Ok(());
    }

    let scaled_a: Vec<f64> = hyai.iter().map(|&a| a * p0).collect();
    let p0_delta_a: Vec<f64> = (0..nlev).map(|k| p0 * (hyai[k] - hyai[k + 1])).collect();
    let delta_b: Vec<f64> = (0..nlev).map(|k| hybi[k] - hybi[k + 1]).collect();

    if ninner == 1 {
        if nouter >= 2 && total >= PAR_WORK_THRESHOLD {
            t.par_chunks(nlev)
                .zip(q.par_chunks(nlev))
                .zip(delta_p_out.par_chunks_mut(nlev))
                .zip(z_or_phi_out.par_chunks_mut(nlev))
                .enumerate()
                .for_each(|(col, (((t_col, q_col), mut dp_col), mut z_col))| {
                    hydrostatic_column_core(
                        &t_col,
                        &q_col,
                        &mut dp_col,
                        &mut z_col,
                        ps.get_f64(col),
                        phis.get_f64(col),
                        &scaled_a,
                        hybi,
                        &p0_delta_a,
                        &delta_b,
                        return_geopotential,
                        gravity,
                    );
                });
        } else {
            for col in 0..nouter {
                let t_col = &t[col * nlev..(col + 1) * nlev];
                let q_col = &q[col * nlev..(col + 1) * nlev];
                let mut dp_col = &mut delta_p_out[col * nlev..(col + 1) * nlev];
                let mut z_col = &mut z_or_phi_out[col * nlev..(col + 1) * nlev];
                hydrostatic_column_core(
                    &t_col,
                    &q_col,
                    &mut dp_col,
                    &mut z_col,
                    ps.get_f64(col),
                    phis.get_f64(col),
                    &scaled_a,
                    hybi,
                    &p0_delta_a,
                    &delta_b,
                    return_geopotential,
                    gravity,
                );
            }
        }
    } else {
        let plane = nlev * ninner;
        let run_outer = |(outer, (((t_plane, q_plane), dp_plane), z_plane)): (
            usize,
            (((&[TIn], &[TIn]), &mut [TOut]), &mut [TOut]),
        )| {
            let col_base = outer * ninner;
            for inner in 0..ninner {
                let col_idx = col_base + inner;
                let t_col = StridedCol {
                    slice: t_plane,
                    base: inner,
                    stride: ninner,
                    len: nlev,
                };
                let q_col = StridedCol {
                    slice: q_plane,
                    base: inner,
                    stride: ninner,
                    len: nlev,
                };
                let mut dp_col = StridedSink {
                    slice: dp_plane,
                    base: inner,
                    stride: ninner,
                };
                let mut z_col = StridedSink {
                    slice: z_plane,
                    base: inner,
                    stride: ninner,
                };
                hydrostatic_column_core(
                    &t_col,
                    &q_col,
                    &mut dp_col,
                    &mut z_col,
                    ps.get_f64(col_idx),
                    phis.get_f64(col_idx),
                    &scaled_a,
                    hybi,
                    &p0_delta_a,
                    &delta_b,
                    return_geopotential,
                    gravity,
                );
            }
        };

        if nouter >= 8 && total >= PAR_WORK_THRESHOLD {
            t.par_chunks(plane)
                .zip(q.par_chunks(plane))
                .zip(delta_p_out.par_chunks_mut(plane))
                .zip(z_or_phi_out.par_chunks_mut(plane))
                .enumerate()
                .for_each(run_outer);
        } else if nouter * ninner >= 2 && total >= PAR_WORK_THRESHOLD {
            const INNER_TILE: usize = 64;
            let n_tiles = ninner.div_ceil(INNER_TILE);
            let dp_ptr = DisjointMutPtr(delta_p_out.as_mut_ptr());
            let z_ptr = DisjointMutPtr(z_or_phi_out.as_mut_ptr());
            (0..nouter * n_tiles).into_par_iter().for_each(|task_id| {
                let outer = task_id / n_tiles;
                let tile = task_id % n_tiles;
                let inner_start = tile * INNER_TILE;
                let inner_end = (inner_start + INNER_TILE).min(ninner);
                let plane_off = outer * plane;
                let t_plane = &t[plane_off..plane_off + plane];
                let q_plane = &q[plane_off..plane_off + plane];
                let col_base = outer * ninner;
                for inner in inner_start..inner_end {
                    let col_idx = col_base + inner;
                    let t_col = StridedCol {
                        slice: t_plane,
                        base: inner,
                        stride: ninner,
                        len: nlev,
                    };
                    let q_col = StridedCol {
                        slice: q_plane,
                        base: inner,
                        stride: ninner,
                        len: nlev,
                    };
                    let mut dp_col = DisjointStridedSink {
                        ptr: dp_ptr,
                        base: plane_off + inner,
                        stride: ninner,
                    };
                    let mut z_col = DisjointStridedSink {
                        ptr: z_ptr,
                        base: plane_off + inner,
                        stride: ninner,
                    };
                    hydrostatic_column_core(
                        &t_col,
                        &q_col,
                        &mut dp_col,
                        &mut z_col,
                        ps.get_f64(col_idx),
                        phis.get_f64(col_idx),
                        &scaled_a,
                        hybi,
                        &p0_delta_a,
                        &delta_b,
                        return_geopotential,
                        gravity,
                    );
                }
            });
        } else {
            for item in t
                .chunks(plane)
                .zip(q.chunks(plane))
                .zip(delta_p_out.chunks_mut(plane))
                .zip(z_or_phi_out.chunks_mut(plane))
                .enumerate()
            {
                run_outer(item);
            }
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn interp_hybrid_to_pressure_core<TIn: BackendFloat, TOut: BackendFloat>(
    data: &[TIn],
    ps: FloatSlice<'_>,
    hyam: &[f64],
    hybm: &[f64],
    new_levels: &[f64],
    p0: f64,
    intyp: i32,
    kxtrp: bool,
    missing_rule: MissingRule,
    ecmwf: bool,
    tbot: Option<FloatSlice<'_>>,
    phis: Option<FloatSlice<'_>>,
    varflg: i32,
    nouter: usize,
    nlevi: usize,
    ninner: usize,
    out: &mut [TOut],
) -> Result<(), String> {
    let nlevo = new_levels.len();
    let cols = nouter * ninner;
    if hyam.len() != nlevi || hybm.len() != nlevi {
        return Err("hyam and hybm must match data vertical axis length".to_string());
    }
    if ps.len() != cols
        || data.len() != nouter * nlevi * ninner
        || out.len() != nouter * nlevo * ninner
    {
        return Err("interp_hybrid_to_pressure input shapes are inconsistent".to_string());
    }
    if ecmwf && kxtrp && varflg != 0 {
        match (tbot, phis) {
            (Some(tb), Some(ph)) if tb.len() == cols && ph.len() == cols => {}
            _ => {
                return Err(
                    "ecmwf extrapolation with varflg != 0 requires matching tbot and phis arrays"
                        .to_string(),
                );
            }
        }
    }
    if cols == 0 || nlevo == 0 {
        return Ok(());
    }
    if nlevi < 2 || !(1..=3).contains(&intyp) {
        out.fill(TOut::from_f64(missing_rule.missing_value()));
        return Ok(());
    }

    let (scaled_a_mb, plevo_mb, plevo_ll) =
        prepare_hybrid_pressure_vectors(hyam, hybm, p0, new_levels, intyp)?;
    let total_work = cols * nlevo.max(nlevi);
    let ecmwf_col = |col_idx: usize| -> Option<EcmwfParams> {
        if !ecmwf {
            None
        } else if kxtrp && varflg != 0 {
            Some(EcmwfParams {
                varflg,
                tbot: tbot.expect("validated").get_f64(col_idx),
                phis: phis.expect("validated").get_f64(col_idx),
            })
        } else {
            Some(EcmwfParams {
                varflg,
                tbot: 0.0,
                phis: 0.0,
            })
        }
    };

    if ninner == 1 {
        if nouter >= 2 && total_work >= PAR_WORK_THRESHOLD {
            data.par_chunks(nlevi)
                .zip(out.par_chunks_mut(nlevo))
                .enumerate()
                .for_each_init(
                    || ColScratch::new(nlevi, intyp == 3),
                    |scratch, (col, (col_in, mut col_out))| {
                        let src = col_in;
                        interp_hybrid_column(
                            &src,
                            &mut col_out,
                            &scaled_a_mb,
                            hybm,
                            &plevo_mb,
                            &plevo_ll,
                            intyp,
                            ps.get_f64(col),
                            missing_rule,
                            kxtrp,
                            ecmwf_col(col),
                            scratch,
                        );
                    },
                );
        } else {
            let mut scratch = ColScratch::new(nlevi, intyp == 3);
            for col in 0..nouter {
                let src = &data[col * nlevi..(col + 1) * nlevi];
                let mut col_out = &mut out[col * nlevo..(col + 1) * nlevo];
                interp_hybrid_column(
                    &src,
                    &mut col_out,
                    &scaled_a_mb,
                    hybm,
                    &plevo_mb,
                    &plevo_ll,
                    intyp,
                    ps.get_f64(col),
                    missing_rule,
                    kxtrp,
                    ecmwf_col(col),
                    &mut scratch,
                );
            }
        }
    } else {
        let in_plane = nlevi * ninner;
        let out_plane = nlevo * ninner;
        let run_outer =
            |scratch: &mut ColScratch, (outer, (plane_in, plane_out)): (usize, (&[TIn], &mut [TOut]))| {
                let col_base = outer * ninner;
                for inner in 0..ninner {
                    let col_idx = col_base + inner;
                    let src = StridedCol {
                        slice: plane_in,
                        base: inner,
                        stride: ninner,
                        len: nlevi,
                    };
                    let mut sink = StridedSink {
                        slice: plane_out,
                        base: inner,
                        stride: ninner,
                    };
                    interp_hybrid_column(
                        &src,
                        &mut sink,
                        &scaled_a_mb,
                        hybm,
                        &plevo_mb,
                        &plevo_ll,
                        intyp,
                        ps.get_f64(col_idx),
                        missing_rule,
                        kxtrp,
                        ecmwf_col(col_idx),
                        scratch,
                    );
                }
            };

        if nouter >= 2 && total_work >= PAR_WORK_THRESHOLD {
            data.par_chunks(in_plane)
                .zip(out.par_chunks_mut(out_plane))
                .enumerate()
                .for_each_init(|| ColScratch::new(nlevi, intyp == 3), run_outer);
        } else {
            let mut scratch = ColScratch::new(nlevi, intyp == 3);
            for item in data.chunks(in_plane).zip(out.chunks_mut(out_plane)).enumerate() {
                run_outer(&mut scratch, item);
            }
        }
    }

    Ok(())
}

/// Interpolate hybrid levels to pressure levels for arbitrary `(nouter, nlevi, ninner)`
/// C-order `f32`/`f64` arrays without transposing.
#[allow(clippy::too_many_arguments)]
pub fn interp_hybrid_to_pressure_nd<TIn: BackendFloat, TOut: BackendFloat>(
    data: &[TIn],
    ps: FloatSlice<'_>,
    hyam: &[f64],
    hybm: &[f64],
    new_levels: &[f64],
    p0: f64,
    intyp: i32,
    kxtrp: bool,
    spvl: Option<f64>,
    ecmwf: bool,
    tbot: Option<FloatSlice<'_>>,
    phis: Option<FloatSlice<'_>>,
    varflg: i32,
    nouter: usize,
    nlevi: usize,
    ninner: usize,
    out: &mut [TOut],
) -> Result<(), String> {
    interp_hybrid_to_pressure_core(
        data,
        ps,
        hyam,
        hybm,
        new_levels,
        p0,
        intyp,
        kxtrp,
        MissingRule::OptionalSpvl(spvl),
        ecmwf,
        tbot,
        phis,
        varflg,
        nouter,
        nlevi,
        ninner,
        out,
    )
}

fn c_strides(shape: &[usize]) -> Vec<usize> {
    let ndim = shape.len();
    let mut strides = vec![1usize; ndim];
    for i in (0..ndim.saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    strides
}

/// Streaming hybrid-to-pressure interpolation fused with NaN-aware `sum` or `mean` along
/// `reduce_axis`, without materializing the full intermediate pressure-level array.
///
/// `shape` is the input `data` shape; `lev_axis` and `reduce_axis` must be distinct normalized
/// axes in `0..shape.len()`. `ps` must be C-contiguous matching `shape` with `lev_axis` removed.
/// `out` must have length matching `shape` with `lev_axis` replaced by `new_levels.len()` and
/// `reduce_axis` removed. When all reduced samples at a target pressure level are missing (`count == 0`),
/// the output value is `NaN` (or `spvl` if specified).
#[allow(clippy::too_many_arguments)]
pub fn interp_hybrid_to_pressure_reduce_nd<TIn: BackendFloat>(
    data: &[TIn],
    ps: FloatSlice<'_>,
    hyam: &[f64],
    hybm: &[f64],
    new_levels: &[f64],
    p0: f64,
    shape: &[usize],
    lev_axis: usize,
    reduce_axis: usize,
    reduction: ReductionKind,
    intyp: i32,
    kxtrp: bool,
    spvl: Option<f64>,
    out: &mut [TIn],
) -> Result<(), String> {
    let ndim = shape.len();
    if ndim < 2 {
        return Err("interp_hybrid_to_pressure_reduce_nd requires ndim >= 2".to_string());
    }
    if lev_axis >= ndim || reduce_axis >= ndim || lev_axis == reduce_axis {
        return Err(
            "interp_hybrid_to_pressure_reduce_nd requires distinct valid lev_axis and reduce_axis"
                .to_string(),
        );
    }

    let nlevi = shape[lev_axis];
    let nlevo = new_levels.len();
    let nred = shape[reduce_axis];
    if hyam.len() != nlevi || hybm.len() != nlevi {
        return Err("hyam and hybm must match data vertical axis length".to_string());
    }

    let total_in: usize = shape.iter().product();
    if data.len() != total_in {
        return Err("data length does not match shape".to_string());
    }

    let mut ps_shape = Vec::with_capacity(ndim - 1);
    let mut ps_axis_map = vec![0usize; ndim];
    for (ax, &dim) in shape.iter().enumerate() {
        if ax != lev_axis {
            ps_axis_map[ax] = ps_shape.len();
            ps_shape.push(dim);
        }
    }
    let ps_total: usize = ps_shape.iter().product();
    if ps.len() != ps_total {
        return Err("ps length does not match shape without lev_axis".to_string());
    }

    let mut out_shape = Vec::with_capacity(ndim - 1);
    let mut out_axis_map = vec![0usize; ndim];
    for (ax, &dim) in shape.iter().enumerate() {
        if ax == reduce_axis {
            continue;
        }
        out_axis_map[ax] = out_shape.len();
        if ax == lev_axis {
            out_shape.push(nlevo);
        } else {
            out_shape.push(dim);
        }
    }
    let out_total: usize = out_shape.iter().product();
    if out.len() != out_total {
        return Err("out length does not match expected reduced shape".to_string());
    }
    if out_total == 0 {
        return Ok(());
    }

    let rule = MissingRule::OptionalSpvl(spvl);
    let missing_fill = TIn::from_f64(rule.missing_value());
    if nred == 0 || nlevi < 2 || !(1..=3).contains(&intyp) {
        out.fill(missing_fill);
        return Ok(());
    }

    let (scaled_a_mb, plevo_mb, plevo_ll) =
        prepare_hybrid_pressure_vectors(hyam, hybm, p0, new_levels, intyp)?;

    let data_strides = c_strides(shape);
    let ps_strides = c_strides(&ps_shape);
    let out_strides = c_strides(&out_shape);

    let lev_stride = data_strides[lev_axis];
    let red_stride = data_strides[reduce_axis];
    let ps_red_stride = ps_strides[ps_axis_map[reduce_axis]];
    let out_lev_stride = out_strides[out_axis_map[lev_axis]];

    let mut other_dims = Vec::with_capacity(ndim - 2);
    let mut other_data_strides = Vec::with_capacity(ndim - 2);
    let mut other_ps_strides = Vec::with_capacity(ndim - 2);
    let mut other_out_strides = Vec::with_capacity(ndim - 2);
    for ax in 0..ndim {
        if ax != lev_axis && ax != reduce_axis {
            other_dims.push(shape[ax]);
            other_data_strides.push(data_strides[ax]);
            other_ps_strides.push(ps_strides[ps_axis_map[ax]]);
            other_out_strides.push(out_strides[out_axis_map[ax]]);
        }
    }

    let n_other: usize = other_dims.iter().product();
    let total_work = n_other * nred * nlevo.max(nlevi);

    struct ReduceScratch {
        col: ColScratch,
        sum: Vec<f64>,
        count: Vec<usize>,
    }

    let make_scratch = || ReduceScratch {
        col: ColScratch::new(nlevi, intyp == 3),
        sum: vec![0.0; nlevo],
        count: vec![0usize; nlevo],
    };

    let compute_other_idx = |other_idx: usize, scratch: &mut ReduceScratch, out_col: &mut [TIn]| {
        let mut rem = other_idx;
        let mut base_data = 0usize;
        let mut base_ps = 0usize;
        for d_i in (0..other_dims.len()).rev() {
            let dim = other_dims[d_i];
            let coord = rem % dim;
            rem /= dim;
            base_data += coord * other_data_strides[d_i];
            base_ps += coord * other_ps_strides[d_i];
        }

        scratch.sum.fill(0.0);
        scratch.count.fill(0);

        for r in 0..nred {
            let col_data_base = base_data + r * red_stride;
            let ps_val = ps.get_f64(base_ps + r * ps_red_stride);
            let mut sink = ReduceSink {
                sum: &mut scratch.sum,
                count: &mut scratch.count,
                spvl,
            };
            if lev_stride == 1 {
                let src = &data[col_data_base..col_data_base + nlevi];
                interp_hybrid_column(
                    &src,
                    &mut sink,
                    &scaled_a_mb,
                    hybm,
                    &plevo_mb,
                    &plevo_ll,
                    intyp,
                    ps_val,
                    rule,
                    kxtrp,
                    None,
                    &mut scratch.col,
                );
            } else {
                let src = StridedCol {
                    slice: data,
                    base: col_data_base,
                    stride: lev_stride,
                    len: nlevi,
                };
                interp_hybrid_column(
                    &src,
                    &mut sink,
                    &scaled_a_mb,
                    hybm,
                    &plevo_mb,
                    &plevo_ll,
                    intyp,
                    ps_val,
                    rule,
                    kxtrp,
                    None,
                    &mut scratch.col,
                );
            }
        }

        match reduction {
            ReductionKind::Sum => {
                for k in 0..nlevo {
                    out_col[k] = if scratch.count[k] == 0 {
                        missing_fill
                    } else {
                        TIn::from_f64(scratch.sum[k])
                    };
                }
            }
            ReductionKind::Mean => {
                for k in 0..nlevo {
                    out_col[k] = if scratch.count[k] == 0 {
                        missing_fill
                    } else {
                        TIn::from_f64(scratch.sum[k] / (scratch.count[k] as f64))
                    };
                }
            }
        }
    };

    if out_lev_stride == 1 {
        // Fast zero-scatter path (`lev_axis` is the trailing non-reduced axis, e.g. ERA5 `lev_axis = -1`).
        if n_other >= 2 && total_work >= PAR_WORK_THRESHOLD {
            out.par_chunks_mut(nlevo)
                .enumerate()
                .for_each_init(make_scratch, |scratch, (other_idx, out_col)| {
                    compute_other_idx(other_idx, scratch, out_col);
                });
        } else {
            let mut scratch = make_scratch();
            for (other_idx, out_col) in out.chunks_mut(nlevo).enumerate() {
                compute_other_idx(other_idx, &mut scratch, out_col);
            }
        }
    } else {
        // General path when `lev_axis` is not trailing in `out_shape`:
        // compute reduced columns `(n_other, nlevo)` in parallel and scatter into `out_shape`.
        let mut tmp = vec![missing_fill; out_total];
        if n_other >= 2 && total_work >= PAR_WORK_THRESHOLD {
            tmp.par_chunks_mut(nlevo)
                .enumerate()
                .for_each_init(make_scratch, |scratch, (other_idx, out_col)| {
                    compute_other_idx(other_idx, scratch, out_col);
                });
        } else {
            let mut scratch = make_scratch();
            for (other_idx, out_col) in tmp.chunks_mut(nlevo).enumerate() {
                compute_other_idx(other_idx, &mut scratch, out_col);
            }
        }
        for other_idx in 0..n_other {
            let mut rem = other_idx;
            let mut base_out = 0usize;
            for d_i in (0..other_dims.len()).rev() {
                let dim = other_dims[d_i];
                let coord = rem % dim;
                rem /= dim;
                base_out += coord * other_out_strides[d_i];
            }
            let src_col = &tmp[other_idx * nlevo..(other_idx + 1) * nlevo];
            for k in 0..nlevo {
                out[base_out + k * out_lev_stride] = src_col[k];
            }
        }
    }

    Ok(())
}
