// Modern Zero-Transpose ND Kernels (`f32` / `f64` I/O, `f64` internal precision)

use std::mem::MaybeUninit;

use skyborn_core::fast_math::fast_ln_f64_hp;
use skyborn_core::parallel::{par_for_each_index, par_for_each_init, DisjointChunksMut};
use skyborn_core::{BackendFloat, PAR_WORK_THRESHOLD};

use super::{
    double_log_pressure, extrapolate_geopotential, extrapolate_temperature,
    interp_hybrid_column_with_bufs, interpolate_linear, interpolate_log,
    interpolate_loglog_precomputed, precompute_ln_slice, prepare_hybrid_pressure_vectors,
    ColScratch, ColumnSink, ColumnSource, EcmwfParams, FloatSlice, MissingRule, OutSlot,
    OutputOrder, PreparedHybridLevels, ReductionKind, StridedCol, RD_GEO, TV_Q_COEFF,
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

struct OutSlotSliceSink<'a, T, S> {
    slice: &'a mut [S],
    _marker: std::marker::PhantomData<T>,
}

impl<'a, T: BackendFloat, S: OutSlot<T>> ColumnSink for OutSlotSliceSink<'a, T, S> {
    #[inline(always)]
    fn set_f64(&mut self, k: usize, val: f64) {
        self.slice[k].put_f64(val);
    }

    #[inline(always)]
    fn set_missing(&mut self, k: usize, missing_val: f64) {
        self.slice[k].put_f64(missing_val);
    }

    #[inline(always)]
    fn fill_missing(&mut self, nlevo: usize, missing_val: f64) {
        let fill = T::from_f64(missing_val);
        for slot in &mut self.slice[..nlevo] {
            slot.put_val(fill);
        }
    }
}

struct OutSlotStridedSink<'a, T, S> {
    slice: &'a mut [S],
    base: usize,
    stride: usize,
    _marker: std::marker::PhantomData<T>,
}

impl<'a, T: BackendFloat, S: OutSlot<T>> ColumnSink for OutSlotStridedSink<'a, T, S> {
    #[inline(always)]
    fn set_f64(&mut self, k: usize, val: f64) {
        self.slice[self.base + k * self.stride].put_f64(val);
    }

    #[inline(always)]
    fn set_missing(&mut self, k: usize, missing_val: f64) {
        self.slice[self.base + k * self.stride].put_f64(missing_val);
    }

    #[inline(always)]
    fn fill_missing(&mut self, nlevo: usize, missing_val: f64) {
        let fill = T::from_f64(missing_val);
        let mut idx = self.base;
        for _ in 0..nlevo {
            self.slice[idx].put_val(fill);
            idx += self.stride;
        }
    }
}

struct DisjointStridedSink<T, S> {
    ptr: DisjointMutPtr<S>,
    base: usize,
    stride: usize,
    _marker: std::marker::PhantomData<T>,
}

impl<T: BackendFloat, S: OutSlot<T>> ColumnSink for DisjointStridedSink<T, S> {
    #[inline(always)]
    fn set_f64(&mut self, k: usize, val: f64) {
        // SAFETY: `(base, k, stride)` belongs exclusively to the current task's `(outer, inner)` pair.
        unsafe {
            (*self.ptr.0.add(self.base + k * self.stride)).put_f64(val);
        }
    }

    #[inline(always)]
    fn set_missing(&mut self, k: usize, missing_val: f64) {
        // SAFETY: Same disjoint `(outer, inner)` ownership invariant.
        unsafe {
            (*self.ptr.0.add(self.base + k * self.stride)).put_f64(missing_val);
        }
    }

    #[inline(always)]
    fn fill_missing(&mut self, nlevo: usize, missing_val: f64) {
        let fill = T::from_f64(missing_val);
        let mut idx = self.base;
        for _ in 0..nlevo {
            // SAFETY: Same disjoint `(outer, inner)` ownership invariant.
            unsafe {
                (*self.ptr.0.add(idx)).put_val(fill);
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
#[allow(clippy::too_many_arguments)]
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

    let ln2 = fast_ln_f64_hp(2.0);
    for k in (0..nlev).rev() {
        let p_upper = scaled_a[k] + hybi[k] * psfc;
        let (dlog_p, alpha_full) = if k == 0 && p_upper <= 0.0 {
            (fast_ln_f64_hp(p_lower / 0.1), ln2)
        } else {
            let dlp = fast_ln_f64_hp(p_lower / p_upper);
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

    let ln2 = fast_ln_f64_hp(2.0);
    for k in (0..nlev).rev() {
        let p_upper = scaled_a[k] + hybi[k] * psfc;
        let (dlog_p, alpha_full) = if k == 0 && p_upper <= 0.0 {
            (fast_ln_f64_hp(p_lower / 0.1), ln2)
        } else {
            let dlp = fast_ln_f64_hp(p_lower / p_upper);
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

#[allow(clippy::too_many_arguments)]
fn delta_pressure_hybrid_nd_impl<TP: BackendFloat, TOut: BackendFloat, S: OutSlot<TOut>>(
    ps: &[TP],
    hyai: &[f64],
    hybi: &[f64],
    p0: f64,
    nouter: usize,
    ninner: usize,
    out: &mut [S],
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
        if nouter >= 2 && total_work >= PAR_WORK_THRESHOLD {
            let out_ch = DisjointChunksMut::new(out, nlevo);
            par_for_each_index(out_ch.len(), &|col| {
                let col_out = out_ch.take(col);
                let ps_f = ps[col].to_f64();
                for k in 0..nlevo {
                    col_out[k].put_f64((p0_delta_a[k] + delta_b[k] * ps_f).abs());
                }
            });
        } else {
            for (col_out, &ps_val) in out.chunks_mut(nlevo).zip(ps.iter()) {
                let ps_f = ps_val.to_f64();
                for k in 0..nlevo {
                    col_out[k].put_f64((p0_delta_a[k] + delta_b[k] * ps_f).abs());
                }
            }
        }
    } else if nouter == 1 {
        if nlevo >= 2 && total_work >= PAR_WORK_THRESHOLD {
            let out_ch = DisjointChunksMut::new(out, ninner);
            par_for_each_index(out_ch.len(), &|k| {
                let row_out = out_ch.take(k);
                let da = p0_delta_a[k];
                let db = delta_b[k];
                for (dst, &ps_val) in row_out.iter_mut().zip(ps.iter()) {
                    dst.put_f64((da + db * ps_val.to_f64()).abs());
                }
            });
        } else {
            for (k, row_out) in out.chunks_mut(ninner).enumerate() {
                let da = p0_delta_a[k];
                let db = delta_b[k];
                for (dst, &ps_val) in row_out.iter_mut().zip(ps.iter()) {
                    dst.put_f64((da + db * ps_val.to_f64()).abs());
                }
            }
        }
    } else {
        let out_plane = nlevo * ninner;
        let run_outer = |(plane_out, plane_ps): (&mut [S], &[TP])| {
            for k in 0..nlevo {
                let da = p0_delta_a[k];
                let db = delta_b[k];
                let row = &mut plane_out[k * ninner..(k + 1) * ninner];
                for (dst, &ps_val) in row.iter_mut().zip(plane_ps.iter()) {
                    dst.put_f64((da + db * ps_val.to_f64()).abs());
                }
            }
        };
        if total_work >= PAR_WORK_THRESHOLD {
            let out_ch = DisjointChunksMut::new(out, out_plane);
            par_for_each_index(out_ch.len(), &|o_idx| {
                run_outer((
                    out_ch.take(o_idx),
                    &ps[o_idx * ninner..(o_idx + 1) * ninner],
                ));
            });
        } else {
            for pair in out.chunks_mut(out_plane).zip(ps.chunks(ninner)) {
                run_outer(pair);
            }
        }
    }

    Ok(())
}

/// Compute hybrid-layer pressure thickness in C-order `(nouter, nlevo, ninner)` where
/// `nlevo = hyai.len() - 1` and `ps` has length `nouter * ninner`.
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
    delta_pressure_hybrid_nd_impl(ps, hyai, hybi, p0, nouter, ninner, out)
}

/// Compute hybrid-layer pressure thickness directly into uninitialized C-order memory.
#[allow(clippy::too_many_arguments)]
pub fn delta_pressure_hybrid_nd_uninit<TP: BackendFloat, TOut: BackendFloat>(
    ps: &[TP],
    hyai: &[f64],
    hybi: &[f64],
    p0: f64,
    nouter: usize,
    ninner: usize,
    out: &mut [MaybeUninit<TOut>],
) -> Result<(), String> {
    delta_pressure_hybrid_nd_impl::<TP, TOut, MaybeUninit<TOut>>(
        ps, hyai, hybi, p0, nouter, ninner, out,
    )
}

#[allow(clippy::too_many_arguments)]
fn geopotential_height_hybrid_nd_impl<TIn: BackendFloat, TOut: BackendFloat, S: OutSlot<TOut>>(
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
    out: &mut [S],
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
            let out_ch = DisjointChunksMut::new(out, nlev);
            par_for_each_index(out_ch.len(), &|col| {
                let mut sink = OutSlotSliceSink::<TOut, S> {
                    slice: out_ch.take(col),
                    _marker: std::marker::PhantomData,
                };
                geopotential_column_core(
                    &&t[col * nlev..(col + 1) * nlev],
                    &&q[col * nlev..(col + 1) * nlev],
                    &mut sink,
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
                let mut sink = OutSlotSliceSink::<TOut, S> {
                    slice: &mut out[col * nlev..(col + 1) * nlev],
                    _marker: std::marker::PhantomData,
                };
                geopotential_column_core(
                    &t_col,
                    &q_col,
                    &mut sink,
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
        #[allow(clippy::type_complexity)]
        let run_outer =
            |(outer, ((t_plane, q_plane), out_plane)): (usize, ((&[TIn], &[TIn]), &mut [S]))| {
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
                    let mut out_col = OutSlotStridedSink::<TOut, S> {
                        slice: out_plane,
                        base: inner,
                        stride: ninner,
                        _marker: std::marker::PhantomData,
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
            let out_ch = DisjointChunksMut::new(out, plane);
            par_for_each_index(out_ch.len(), &|outer| {
                let off = outer * plane;
                run_outer((
                    outer,
                    (
                        (&t[off..off + plane], &q[off..off + plane]),
                        out_ch.take(outer),
                    ),
                ));
            });
        } else if nouter * ninner >= 2 && total >= PAR_WORK_THRESHOLD {
            const INNER_TILE: usize = 64;
            let n_tiles = ninner.div_ceil(INNER_TILE);
            let out_ptr = DisjointMutPtr(out.as_mut_ptr());
            par_for_each_index(nouter * n_tiles, &|task_id| {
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
                    let mut out_col = DisjointStridedSink::<TOut, S> {
                        ptr: out_ptr,
                        base: plane_off + inner,
                        stride: ninner,
                        _marker: std::marker::PhantomData,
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
    geopotential_height_hybrid_nd_impl(
        t,
        q,
        ps,
        phis,
        hyai,
        hybi,
        p0,
        nouter,
        nlev,
        ninner,
        return_geopotential,
        gravity,
        out,
    )
}

/// Compute geopotential height (or geopotential) directly into uninitialized C-order memory.
#[allow(clippy::too_many_arguments)]
pub fn geopotential_height_hybrid_nd_uninit<TIn: BackendFloat, TOut: BackendFloat>(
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
    out: &mut [MaybeUninit<TOut>],
) -> Result<(), String> {
    geopotential_height_hybrid_nd_impl::<TIn, TOut, MaybeUninit<TOut>>(
        t,
        q,
        ps,
        phis,
        hyai,
        hybi,
        p0,
        nouter,
        nlev,
        ninner,
        return_geopotential,
        gravity,
        out,
    )
}

#[allow(clippy::too_many_arguments)]
fn hybrid_hydrostatic_nd_impl<TIn: BackendFloat, TOut: BackendFloat, S: OutSlot<TOut>>(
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
    delta_p_out: &mut [S],
    z_or_phi_out: &mut [S],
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
            let dp_ch = DisjointChunksMut::new(delta_p_out, nlev);
            let z_ch = DisjointChunksMut::new(z_or_phi_out, nlev);
            par_for_each_index(dp_ch.len(), &|col| {
                let mut dp_sink = OutSlotSliceSink::<TOut, S> {
                    slice: dp_ch.take(col),
                    _marker: std::marker::PhantomData,
                };
                let mut z_sink = OutSlotSliceSink::<TOut, S> {
                    slice: z_ch.take(col),
                    _marker: std::marker::PhantomData,
                };
                hydrostatic_column_core(
                    &&t[col * nlev..(col + 1) * nlev],
                    &&q[col * nlev..(col + 1) * nlev],
                    &mut dp_sink,
                    &mut z_sink,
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
                let mut dp_sink = OutSlotSliceSink::<TOut, S> {
                    slice: &mut delta_p_out[col * nlev..(col + 1) * nlev],
                    _marker: std::marker::PhantomData,
                };
                let mut z_sink = OutSlotSliceSink::<TOut, S> {
                    slice: &mut z_or_phi_out[col * nlev..(col + 1) * nlev],
                    _marker: std::marker::PhantomData,
                };
                hydrostatic_column_core(
                    &t_col,
                    &q_col,
                    &mut dp_sink,
                    &mut z_sink,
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
        #[allow(clippy::type_complexity)]
        let run_outer = |(outer, (((t_plane, q_plane), dp_plane), z_plane)): (
            usize,
            (((&[TIn], &[TIn]), &mut [S]), &mut [S]),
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
                let mut dp_col = OutSlotStridedSink::<TOut, S> {
                    slice: dp_plane,
                    base: inner,
                    stride: ninner,
                    _marker: std::marker::PhantomData,
                };
                let mut z_col = OutSlotStridedSink::<TOut, S> {
                    slice: z_plane,
                    base: inner,
                    stride: ninner,
                    _marker: std::marker::PhantomData,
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
            let dp_ch = DisjointChunksMut::new(delta_p_out, plane);
            let z_ch = DisjointChunksMut::new(z_or_phi_out, plane);
            par_for_each_index(dp_ch.len(), &|outer| {
                let off = outer * plane;
                run_outer((
                    outer,
                    (
                        (
                            (&t[off..off + plane], &q[off..off + plane]),
                            dp_ch.take(outer),
                        ),
                        z_ch.take(outer),
                    ),
                ));
            });
        } else if nouter * ninner >= 2 && total >= PAR_WORK_THRESHOLD {
            const INNER_TILE: usize = 64;
            let n_tiles = ninner.div_ceil(INNER_TILE);
            let dp_ptr = DisjointMutPtr(delta_p_out.as_mut_ptr());
            let z_ptr = DisjointMutPtr(z_or_phi_out.as_mut_ptr());
            par_for_each_index(nouter * n_tiles, &|task_id| {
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
                    let mut dp_col = DisjointStridedSink::<TOut, S> {
                        ptr: dp_ptr,
                        base: plane_off + inner,
                        stride: ninner,
                        _marker: std::marker::PhantomData,
                    };
                    let mut z_col = DisjointStridedSink::<TOut, S> {
                        ptr: z_ptr,
                        base: plane_off + inner,
                        stride: ninner,
                        _marker: std::marker::PhantomData,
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
    hybrid_hydrostatic_nd_impl(
        t,
        q,
        ps,
        phis,
        hyai,
        hybi,
        p0,
        nouter,
        nlev,
        ninner,
        return_geopotential,
        gravity,
        delta_p_out,
        z_or_phi_out,
    )
}

/// Fused single-pass hydrostatic kernel writing directly into uninitialized C-order memory.
#[allow(clippy::too_many_arguments)]
pub fn hybrid_hydrostatic_nd_uninit<TIn: BackendFloat, TOut: BackendFloat>(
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
    delta_p_out: &mut [MaybeUninit<TOut>],
    z_or_phi_out: &mut [MaybeUninit<TOut>],
) -> Result<(), String> {
    hybrid_hydrostatic_nd_impl::<TIn, TOut, MaybeUninit<TOut>>(
        t,
        q,
        ps,
        phis,
        hyai,
        hybi,
        p0,
        nouter,
        nlev,
        ninner,
        return_geopotential,
        gravity,
        delta_p_out,
        z_or_phi_out,
    )
}

const STACK_NLEVI_CAP: usize = 256;
const STRIP_W: usize = 32;

struct StripScratch {
    plevi: Vec<f64>,
    plevi_ln: Vec<f64>,
    plevi_ll: Vec<f64>,
    data_tile: Vec<f64>,
    out_tile: Vec<f64>,
    col: ColScratch,
}

impl StripScratch {
    fn new(nlevi: usize, nlevo: usize, intyp: i32, precompute_ln: bool) -> Self {
        let cap = nlevi * STRIP_W;
        Self {
            plevi: vec![0.0; cap],
            plevi_ln: if intyp == 2 && precompute_ln {
                vec![0.0; cap]
            } else {
                Vec::new()
            },
            plevi_ll: if intyp == 3 {
                vec![0.0; cap]
            } else {
                Vec::new()
            },
            data_tile: vec![0.0; cap],
            out_tile: vec![0.0; nlevo * STRIP_W],
            col: ColScratch::new(nlevi, intyp, precompute_ln),
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn eval_strip_uniform_kp(
    intyp: i32,
    kp: usize,
    w: usize,
    p_out: f64,
    p_out_ln: f64,
    p_out_ll: f64,
    data_tile: &[f64],
    plevi: &[f64],
    plevi_ln: &[f64],
    plevi_ll: &[f64],
    out_row: &mut [f64],
) {
    let d0 = &data_tile[kp * w..kp * w + w];
    let d1 = &data_tile[(kp + 1) * w..(kp + 1) * w + w];
    match intyp {
        1 => {
            let p0 = &plevi[kp * w..kp * w + w];
            let p1 = &plevi[(kp + 1) * w..(kp + 1) * w + w];
            for lane in 0..w {
                out_row[lane] =
                    d0[lane] + (d1[lane] - d0[lane]) * (p_out - p0[lane]) / (p1[lane] - p0[lane]);
            }
        }
        2 => {
            if !plevi_ln.is_empty() {
                let l0 = &plevi_ln[kp * w..kp * w + w];
                let l1 = &plevi_ln[(kp + 1) * w..(kp + 1) * w + w];
                for lane in 0..w {
                    out_row[lane] = d0[lane]
                        + (d1[lane] - d0[lane]) * (p_out_ln - l0[lane]) / (l1[lane] - l0[lane]);
                }
            } else {
                let p0 = &plevi[kp * w..kp * w + w];
                let p1 = &plevi[(kp + 1) * w..(kp + 1) * w + w];
                for lane in 0..w {
                    out_row[lane] = interpolate_log(d0[lane], d1[lane], p_out, p0[lane], p1[lane]);
                }
            }
        }
        3 => {
            let ll0 = &plevi_ll[kp * w..kp * w + w];
            let ll1 = &plevi_ll[(kp + 1) * w..(kp + 1) * w + w];
            for lane in 0..w {
                out_row[lane] = interpolate_loglog_precomputed(
                    d0[lane],
                    d1[lane],
                    p_out_ll,
                    ll0[lane],
                    ll1[lane] - ll0[lane],
                );
            }
        }
        _ => unreachable!(),
    }
}

#[inline(always)]
fn locate_bracket_strided(
    p_out: f64,
    plevi: &[f64],
    lane: usize,
    stride: usize,
    nlevi: usize,
    is_asc: bool,
) -> usize {
    let max_kp = nlevi - 2;
    let mut lo = 0usize;
    let mut hi = max_kp;
    if is_asc {
        if p_out <= plevi[lane] {
            return 0;
        }
        if p_out >= plevi[max_kp * stride + lane] {
            return max_kp;
        }
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if p_out <= plevi[(mid + 1) * stride + lane] {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        lo
    } else {
        if p_out >= plevi[lane] {
            return 0;
        }
        if p_out <= plevi[max_kp * stride + lane] {
            return max_kp;
        }
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if p_out >= plevi[(mid + 1) * stride + lane] {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        lo
    }
}

#[allow(clippy::too_many_arguments)]
fn run_c_strip<TIn: BackendFloat, TOut: BackendFloat, S: OutSlot<TOut>>(
    data: &[TIn],
    ps: FloatSlice<'_>,
    prep: &PreparedHybridLevels,
    hybm: &[f64],
    intyp: i32,
    kxtrp: bool,
    missing_rule: MissingRule,
    ecmwf: bool,
    tbot: Option<FloatSlice<'_>>,
    phis: Option<FloatSlice<'_>>,
    varflg: i32,
    outer: usize,
    j0: usize,
    w: usize,
    nlevi: usize,
    ninner: usize,
    out_ptr: DisjointMutPtr<S>,
    scratch: &mut StripScratch,
) {
    let nlevo = prep.plevo_mb.len();
    let in_plane = nlevi * ninner;
    let out_plane = nlevo * ninner;
    let col_base = outer * ninner + j0;
    let in_base = outer * in_plane + j0;
    let out_base = outer * out_plane + j0;

    let mut missing_any = false;
    let mut ps_mb = [0.0_f64; STRIP_W];
    for (lane, slot) in ps_mb.iter_mut().enumerate().take(w) {
        let pv = ps.get_f64(col_base + lane);
        if missing_rule.ps_is_missing(pv) {
            missing_any = true;
        }
        *slot = pv * 0.01;
    }

    if !missing_any {
        let plevi = &mut scratch.plevi[..nlevi * w];
        let data_tile = &mut scratch.data_tile[..nlevi * w];
        for k in 0..nlevi {
            let src_row = &data[in_base + k * ninner..in_base + k * ninner + w];
            let dst_row = &mut data_tile[k * w..k * w + w];
            for lane in 0..w {
                dst_row[lane] = src_row[lane].to_f64();
            }
            let sa = prep.scaled_a_mb[k];
            let hb = hybm[k];
            let p_row = &mut plevi[k * w..k * w + w];
            for lane in 0..w {
                p_row[lane] = sa + hb * ps_mb[lane];
            }
        }

        let top_off = 0usize;
        let bot_off = (nlevi - 1) * w;
        let all_asc = (0..w).all(|l| plevi[top_off + l] <= plevi[bot_off + l]);
        let all_desc = !all_asc && (0..w).all(|l| plevi[top_off + l] >= plevi[bot_off + l]);

        if all_asc || all_desc {
            let is_asc = all_asc;
            let bottom_idx = if is_asc { nlevi - 1 } else { 0 };
            let bottom_pair_idx = if is_asc { nlevi - 2 } else { 0 };
            let max_kp = nlevi - 2;

            let plevi_ln = if intyp == 2 && !scratch.plevi_ln.is_empty() {
                let ln_slice = &mut scratch.plevi_ln[..nlevi * w];
                let top = prep.pure_top_count.min(nlevi);
                for (k, &ln_val) in prep.pure_pressure_ln[..top].iter().enumerate() {
                    ln_slice[k * w..(k + 1) * w].fill(ln_val);
                }
                let start = top * w;
                if start < nlevi * w {
                    precompute_ln_slice(&plevi[start..nlevi * w], &mut ln_slice[start..nlevi * w]);
                }
                ln_slice as &[f64]
            } else {
                &[]
            };
            let plevi_ll = if intyp == 3 {
                let ll_slice = &mut scratch.plevi_ll[..nlevi * w];
                for (dst, &p) in ll_slice.iter_mut().zip(plevi.iter()) {
                    *dst = double_log_pressure(p);
                }
                ll_slice as &[f64]
            } else {
                &[]
            };

            let bot_row = &plevi[bottom_idx * w..bottom_idx * w + w];
            let mut bot_min = f64::INFINITY;
            let mut bot_max = f64::NEG_INFINITY;
            for &b in bot_row {
                if b < bot_min {
                    bot_min = b;
                }
                if b > bot_max {
                    bot_max = b;
                }
            }

            let missing_val = missing_rule.missing_value();
            let out_tile = &mut scratch.out_tile[..nlevo * w];
            let init_kp = match (is_asc, prep.order) {
                (true, OutputOrder::Descending) | (false, OutputOrder::Ascending) => max_kp,
                _ => 0,
            };
            let mut kp_lanes = [init_kp; STRIP_W];

            for k_out in 0..nlevo {
                let p_out = prep.plevo_mb[k_out];
                let p_out_ln = if intyp == 2 {
                    prep.plevo_ln[k_out]
                } else {
                    0.0
                };
                let p_out_ll = if intyp == 3 {
                    prep.plevo_ll[k_out]
                } else {
                    0.0
                };
                let out_row = &mut out_tile[k_out * w..k_out * w + w];

                if p_out > bot_max {
                    if !kxtrp {
                        out_row.fill(missing_val);
                    } else if ecmwf {
                        let bot_vals = &data_tile[bottom_idx * w..bottom_idx * w + w];
                        match varflg {
                            1 => {
                                let ph = phis;
                                for lane in 0..w {
                                    out_row[lane] = extrapolate_temperature(
                                        bot_vals[lane],
                                        bot_row[lane],
                                        p_out,
                                        ps_mb[lane],
                                        ph.map_or(0.0, |p| p.get_f64(col_base + lane)),
                                    );
                                }
                            }
                            -1 => {
                                let tb = tbot;
                                let ph = phis;
                                for lane in 0..w {
                                    out_row[lane] = extrapolate_geopotential(
                                        tb.map_or(0.0, |t| t.get_f64(col_base + lane)),
                                        bot_row[lane],
                                        p_out,
                                        ps_mb[lane],
                                        ph.map_or(0.0, |p| p.get_f64(col_base + lane)),
                                    );
                                }
                            }
                            _ => out_row.copy_from_slice(bot_vals),
                        }
                    } else {
                        eval_strip_uniform_kp(
                            intyp,
                            bottom_pair_idx,
                            w,
                            p_out,
                            p_out_ln,
                            p_out_ll,
                            data_tile,
                            plevi,
                            plevi_ln,
                            plevi_ll,
                            out_row,
                        );
                    }
                    continue;
                }

                if p_out <= bot_min {
                    match (is_asc, prep.order) {
                        (true, OutputOrder::Descending) => {
                            for lane in 0..w {
                                let mut kp = kp_lanes[lane];
                                while kp > 0 && p_out <= plevi[kp * w + lane] {
                                    kp -= 1;
                                }
                                kp_lanes[lane] = kp;
                            }
                        }
                        (true, OutputOrder::Ascending) => {
                            for lane in 0..w {
                                let mut kp = kp_lanes[lane];
                                while kp < max_kp && p_out > plevi[(kp + 1) * w + lane] {
                                    kp += 1;
                                }
                                kp_lanes[lane] = kp;
                            }
                        }
                        (false, OutputOrder::Descending) => {
                            for lane in 0..w {
                                let mut kp = kp_lanes[lane];
                                while kp < max_kp && p_out < plevi[(kp + 1) * w + lane] {
                                    kp += 1;
                                }
                                kp_lanes[lane] = kp;
                            }
                        }
                        (false, OutputOrder::Ascending) => {
                            for lane in 0..w {
                                let mut kp = kp_lanes[lane];
                                while kp > 0 && p_out >= plevi[kp * w + lane] {
                                    kp -= 1;
                                }
                                kp_lanes[lane] = kp;
                            }
                        }
                        (_, OutputOrder::Unordered) => {
                            for (lane, kp_slot) in kp_lanes.iter_mut().enumerate().take(w) {
                                *kp_slot =
                                    locate_bracket_strided(p_out, plevi, lane, w, nlevi, is_asc);
                            }
                        }
                    }

                    let kp0 = kp_lanes[0];
                    if kp_lanes[..w].iter().all(|&kp| kp == kp0) {
                        eval_strip_uniform_kp(
                            intyp, kp0, w, p_out, p_out_ln, p_out_ll, data_tile, plevi, plevi_ln,
                            plevi_ll, out_row,
                        );
                    } else {
                        match intyp {
                            1 => {
                                for lane in 0..w {
                                    let kp = kp_lanes[lane];
                                    let d_lo = data_tile[kp * w + lane];
                                    let d_hi = data_tile[(kp + 1) * w + lane];
                                    let p_lo = plevi[kp * w + lane];
                                    let p_hi = plevi[(kp + 1) * w + lane];
                                    out_row[lane] =
                                        (d_hi - d_lo).mul_add((p_out - p_lo) / (p_hi - p_lo), d_lo);
                                }
                            }
                            2 if !plevi_ln.is_empty() => {
                                for lane in 0..w {
                                    let kp = kp_lanes[lane];
                                    let d_lo = data_tile[kp * w + lane];
                                    let d_hi = data_tile[(kp + 1) * w + lane];
                                    let l0 = plevi_ln[kp * w + lane];
                                    let l1 = plevi_ln[(kp + 1) * w + lane];
                                    out_row[lane] =
                                        (d_hi - d_lo).mul_add((p_out_ln - l0) / (l1 - l0), d_lo);
                                }
                            }
                            2 => {
                                for lane in 0..w {
                                    let kp = kp_lanes[lane];
                                    let d_lo = data_tile[kp * w + lane];
                                    let d_hi = data_tile[(kp + 1) * w + lane];
                                    out_row[lane] = interpolate_log(
                                        d_lo,
                                        d_hi,
                                        p_out,
                                        plevi[kp * w + lane],
                                        plevi[(kp + 1) * w + lane],
                                    );
                                }
                            }
                            3 => {
                                for lane in 0..w {
                                    let kp = kp_lanes[lane];
                                    let d_lo = data_tile[kp * w + lane];
                                    let d_hi = data_tile[(kp + 1) * w + lane];
                                    let ll0 = plevi_ll[kp * w + lane];
                                    out_row[lane] = interpolate_loglog_precomputed(
                                        d_lo,
                                        d_hi,
                                        p_out_ll,
                                        ll0,
                                        plevi_ll[(kp + 1) * w + lane] - ll0,
                                    );
                                }
                            }
                            _ => unreachable!(),
                        }
                    }
                    continue;
                }

                // Mixed surface crossing (`bot_min < p_out <= bot_max`).
                for lane in 0..w {
                    if p_out > bot_row[lane] {
                        if !kxtrp {
                            out_row[lane] = missing_val;
                        } else if ecmwf {
                            out_row[lane] = match varflg {
                                1 => extrapolate_temperature(
                                    data_tile[bottom_idx * w + lane],
                                    bot_row[lane],
                                    p_out,
                                    ps_mb[lane],
                                    phis.map_or(0.0, |p| p.get_f64(col_base + lane)),
                                ),
                                -1 => extrapolate_geopotential(
                                    tbot.map_or(0.0, |t| t.get_f64(col_base + lane)),
                                    bot_row[lane],
                                    p_out,
                                    ps_mb[lane],
                                    phis.map_or(0.0, |p| p.get_f64(col_base + lane)),
                                ),
                                _ => data_tile[bottom_idx * w + lane],
                            };
                        } else {
                            let kp = bottom_pair_idx;
                            let d_lo = data_tile[kp * w + lane];
                            let d_hi = data_tile[(kp + 1) * w + lane];
                            out_row[lane] = match intyp {
                                1 => interpolate_linear(
                                    d_lo,
                                    d_hi,
                                    p_out,
                                    plevi[kp * w + lane],
                                    plevi[(kp + 1) * w + lane],
                                ),
                                2 => {
                                    if !plevi_ln.is_empty() {
                                        let l0 = plevi_ln[kp * w + lane];
                                        let l1 = plevi_ln[(kp + 1) * w + lane];
                                        d_lo + (d_hi - d_lo) * (p_out_ln - l0) / (l1 - l0)
                                    } else {
                                        interpolate_log(
                                            d_lo,
                                            d_hi,
                                            p_out,
                                            plevi[kp * w + lane],
                                            plevi[(kp + 1) * w + lane],
                                        )
                                    }
                                }
                                3 => interpolate_loglog_precomputed(
                                    d_lo,
                                    d_hi,
                                    p_out_ll,
                                    plevi_ll[kp * w + lane],
                                    plevi_ll[(kp + 1) * w + lane] - plevi_ll[kp * w + lane],
                                ),
                                _ => unreachable!(),
                            };
                        }
                    } else {
                        let mut kp = kp_lanes[lane];
                        match (is_asc, prep.order) {
                            (true, OutputOrder::Descending) => {
                                while kp > 0 && p_out <= plevi[kp * w + lane] {
                                    kp -= 1;
                                }
                            }
                            (true, OutputOrder::Ascending) => {
                                while kp < max_kp && p_out > plevi[(kp + 1) * w + lane] {
                                    kp += 1;
                                }
                            }
                            (false, OutputOrder::Descending) => {
                                while kp < max_kp && p_out < plevi[(kp + 1) * w + lane] {
                                    kp += 1;
                                }
                            }
                            (false, OutputOrder::Ascending) => {
                                while kp > 0 && p_out >= plevi[kp * w + lane] {
                                    kp -= 1;
                                }
                            }
                            (_, OutputOrder::Unordered) => {
                                kp = locate_bracket_strided(p_out, plevi, lane, w, nlevi, is_asc);
                            }
                        }
                        kp_lanes[lane] = kp;
                        let d_lo = data_tile[kp * w + lane];
                        let d_hi = data_tile[(kp + 1) * w + lane];
                        out_row[lane] = match intyp {
                            1 => interpolate_linear(
                                d_lo,
                                d_hi,
                                p_out,
                                plevi[kp * w + lane],
                                plevi[(kp + 1) * w + lane],
                            ),
                            2 => {
                                if !plevi_ln.is_empty() {
                                    let l0 = plevi_ln[kp * w + lane];
                                    let l1 = plevi_ln[(kp + 1) * w + lane];
                                    d_lo + (d_hi - d_lo) * (p_out_ln - l0) / (l1 - l0)
                                } else {
                                    interpolate_log(
                                        d_lo,
                                        d_hi,
                                        p_out,
                                        plevi[kp * w + lane],
                                        plevi[(kp + 1) * w + lane],
                                    )
                                }
                            }
                            3 => interpolate_loglog_precomputed(
                                d_lo,
                                d_hi,
                                p_out_ll,
                                plevi_ll[kp * w + lane],
                                plevi_ll[(kp + 1) * w + lane] - plevi_ll[kp * w + lane],
                            ),
                            _ => unreachable!(),
                        };
                    }
                }
            }

            for (k_out, src_row) in out_tile.chunks_exact(w).enumerate().take(nlevo) {
                let dst_off = out_base + k_out * ninner;
                for (lane, &val) in src_row.iter().enumerate() {
                    // SAFETY: `(outer, j0..j0+w)` is disjoint across all tasks, and `k_out < nlevo`.
                    unsafe {
                        (*out_ptr.0.add(dst_off + lane)).put_f64(val);
                    }
                }
            }
            return;
        }
    }

    // Fallback: ecmwf, missing ps, or mixed level monotonicity.
    let plane_in = &data[outer * in_plane..(outer + 1) * in_plane];
    for lane in 0..w {
        let inner = j0 + lane;
        let col_idx = col_base + lane;
        let src = StridedCol {
            slice: plane_in,
            base: inner,
            stride: ninner,
            len: nlevi,
        };
        let mut sink = DisjointStridedSink::<TOut, S> {
            ptr: out_ptr,
            base: outer * out_plane + inner,
            stride: ninner,
            _marker: std::marker::PhantomData,
        };
        let ep = if !ecmwf {
            None
        } else if kxtrp && varflg != 0 {
            Some(EcmwfParams {
                varflg,
                tbot: tbot.map_or(0.0, |t| t.get_f64(col_idx)),
                phis: phis.map_or(0.0, |p| p.get_f64(col_idx)),
            })
        } else {
            Some(EcmwfParams {
                varflg,
                tbot: 0.0,
                phis: 0.0,
            })
        };
        interp_hybrid_column_with_bufs(
            &src,
            &mut sink,
            prep,
            hybm,
            intyp,
            ps.get_f64(col_idx),
            missing_rule,
            kxtrp,
            ep,
            &mut scratch.col.plevi[..nlevi],
            &mut scratch.col.plevi_ln,
            &mut scratch.col.plevi_ll,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn interp_hybrid_to_pressure_core<
    TIn: BackendFloat,
    TOut: BackendFloat,
    S: OutSlot<TOut>,
>(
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
    out: &mut [S],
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
        let fill = TOut::from_f64(missing_rule.missing_value());
        for slot in out.iter_mut() {
            slot.put_val(fill);
        }
        return Ok(());
    }

    let prep = prepare_hybrid_pressure_vectors(hyam, hybm, p0, new_levels, intyp)?;
    let total_work = cols * nlevo.max(nlevi);
    let precompute_ln = intyp == 2 && nlevi <= 2 * nlevo + 8;
    let ecmwf_col = |col_idx: usize| -> Option<EcmwfParams> {
        if !ecmwf {
            None
        } else if kxtrp && varflg != 0 {
            Some(EcmwfParams {
                varflg,
                tbot: tbot.map_or(0.0, |t| t.get_f64(col_idx)),
                phis: phis.map_or(0.0, |p| p.get_f64(col_idx)),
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
        let run_block =
            |col_start: usize, block_in: &[TIn], block_out: &mut [S], scratch: &mut ColScratch| {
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
                    for (i, (col_in, col_out)) in block_in
                        .chunks_exact(nlevi)
                        .zip(block_out.chunks_exact_mut(nlevo))
                        .enumerate()
                    {
                        let col = col_start + i;
                        let src = col_in;
                        let mut sink = OutSlotSliceSink::<TOut, S> {
                            slice: col_out,
                            _marker: std::marker::PhantomData,
                        };
                        interp_hybrid_column_with_bufs(
                            &src,
                            &mut sink,
                            &prep,
                            hybm,
                            intyp,
                            ps.get_f64(col),
                            missing_rule,
                            kxtrp,
                            ecmwf_col(col),
                            &mut plevi_stack[..nlevi],
                            plevi_ln_slice,
                            plevi_ll_slice,
                        );
                    }
                } else {
                    for (i, (col_in, col_out)) in block_in
                        .chunks_exact(nlevi)
                        .zip(block_out.chunks_exact_mut(nlevo))
                        .enumerate()
                    {
                        let col = col_start + i;
                        let src = col_in;
                        let mut sink = OutSlotSliceSink::<TOut, S> {
                            slice: col_out,
                            _marker: std::marker::PhantomData,
                        };
                        interp_hybrid_column_with_bufs(
                            &src,
                            &mut sink,
                            &prep,
                            hybm,
                            intyp,
                            ps.get_f64(col),
                            missing_rule,
                            kxtrp,
                            ecmwf_col(col),
                            &mut scratch.plevi[..nlevi],
                            &mut scratch.plevi_ln,
                            &mut scratch.plevi_ll,
                        );
                    }
                }
            };

        if nouter >= 2 && total_work >= PAR_WORK_THRESHOLD {
            let cols_per_block = (8_192 / nlevi.max(1)).clamp(32, 256);
            let out_ch = DisjointChunksMut::new(out, cols_per_block * nlevo);
            par_for_each_init(
                out_ch.len(),
                || {
                    if nlevi > STACK_NLEVI_CAP {
                        ColScratch::new(nlevi, intyp, precompute_ln)
                    } else {
                        ColScratch::new(0, 1, false)
                    }
                },
                |scratch, block_idx| {
                    let block_out = out_ch.take(block_idx);
                    let col0 = block_idx * cols_per_block;
                    let n_cols = block_out.len() / nlevo;
                    let block_in = &data[col0 * nlevi..(col0 + n_cols) * nlevi];
                    run_block(col0, block_in, block_out, scratch);
                },
            );
        } else {
            let mut scratch = if nlevi > STACK_NLEVI_CAP {
                ColScratch::new(nlevi, intyp, precompute_ln)
            } else {
                ColScratch::new(0, 1, false)
            };
            run_block(0, data, out, &mut scratch);
        }
    } else {
        let n_tiles = ninner.div_ceil(STRIP_W);
        let total_tasks = nouter * n_tiles;
        let out_ptr = DisjointMutPtr(out.as_mut_ptr());
        if total_tasks >= 2 && total_work >= PAR_WORK_THRESHOLD {
            par_for_each_init(
                total_tasks,
                || StripScratch::new(nlevi, nlevo, intyp, precompute_ln),
                |scratch, task_id| {
                    let outer = task_id / n_tiles;
                    let tile = task_id % n_tiles;
                    let j0 = tile * STRIP_W;
                    let w = (ninner - j0).min(STRIP_W);
                    run_c_strip(
                        data,
                        ps,
                        &prep,
                        hybm,
                        intyp,
                        kxtrp,
                        missing_rule,
                        ecmwf,
                        tbot,
                        phis,
                        varflg,
                        outer,
                        j0,
                        w,
                        nlevi,
                        ninner,
                        out_ptr,
                        scratch,
                    );
                },
            );
        } else {
            let mut scratch = StripScratch::new(nlevi, nlevo, intyp, precompute_ln);
            for task_id in 0..total_tasks {
                let outer = task_id / n_tiles;
                let tile = task_id % n_tiles;
                let j0 = tile * STRIP_W;
                let w = (ninner - j0).min(STRIP_W);
                run_c_strip(
                    data,
                    ps,
                    &prep,
                    hybm,
                    intyp,
                    kxtrp,
                    missing_rule,
                    ecmwf,
                    tbot,
                    phis,
                    varflg,
                    outer,
                    j0,
                    w,
                    nlevi,
                    ninner,
                    out_ptr,
                    &mut scratch,
                );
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

/// Interpolate hybrid levels to pressure levels directly into uninitialized C-order memory.
#[allow(clippy::too_many_arguments)]
pub fn interp_hybrid_to_pressure_nd_uninit<TIn: BackendFloat, TOut: BackendFloat>(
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
    out: &mut [MaybeUninit<TOut>],
) -> Result<(), String> {
    interp_hybrid_to_pressure_core::<TIn, TOut, MaybeUninit<TOut>>(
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

#[allow(clippy::too_many_arguments)]
fn interp_hybrid_to_pressure_reduce_nd_impl<TIn: BackendFloat, S: OutSlot<TIn>>(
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
    out: &mut [S],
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
        for slot in out.iter_mut() {
            slot.put_val(missing_fill);
        }
        return Ok(());
    }

    let prep = prepare_hybrid_pressure_vectors(hyam, hybm, p0, new_levels, intyp)?;
    let precompute_ln = intyp == 2 && nlevi <= 2 * nlevo + 8;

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
        col: ColScratch::new(nlevi, intyp, precompute_ln),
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
                interp_hybrid_column_with_bufs(
                    &src,
                    &mut sink,
                    &prep,
                    hybm,
                    intyp,
                    ps_val,
                    rule,
                    kxtrp,
                    None,
                    &mut scratch.col.plevi[..nlevi],
                    &mut scratch.col.plevi_ln,
                    &mut scratch.col.plevi_ll,
                );
            } else {
                let src = StridedCol {
                    slice: data,
                    base: col_data_base,
                    stride: lev_stride,
                    len: nlevi,
                };
                interp_hybrid_column_with_bufs(
                    &src,
                    &mut sink,
                    &prep,
                    hybm,
                    intyp,
                    ps_val,
                    rule,
                    kxtrp,
                    None,
                    &mut scratch.col.plevi[..nlevi],
                    &mut scratch.col.plevi_ln,
                    &mut scratch.col.plevi_ll,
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
        let mut tmp = vec![missing_fill; out_total];
        if n_other >= 2 && total_work >= PAR_WORK_THRESHOLD {
            let tmp_ch = DisjointChunksMut::new(&mut tmp, nlevo);
            par_for_each_init(tmp_ch.len(), make_scratch, |scratch, other_idx| {
                compute_other_idx(other_idx, scratch, tmp_ch.take(other_idx));
            });
        } else {
            let mut scratch = make_scratch();
            for (other_idx, out_col) in tmp.chunks_mut(nlevo).enumerate() {
                compute_other_idx(other_idx, &mut scratch, out_col);
            }
        }
        for (dst, &val) in out.iter_mut().zip(tmp.iter()) {
            dst.put_val(val);
        }
    } else {
        let mut tmp = vec![missing_fill; out_total];
        if n_other >= 2 && total_work >= PAR_WORK_THRESHOLD {
            let tmp_ch = DisjointChunksMut::new(&mut tmp, nlevo);
            par_for_each_init(tmp_ch.len(), make_scratch, |scratch, other_idx| {
                compute_other_idx(other_idx, scratch, tmp_ch.take(other_idx));
            });
        } else {
            let mut scratch = make_scratch();
            for (other_idx, out_col) in tmp.chunks_mut(nlevo).enumerate() {
                compute_other_idx(other_idx, &mut scratch, out_col);
            }
        }
        for slot in out.iter_mut() {
            slot.put_val(missing_fill);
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
                out[base_out + k * out_lev_stride].put_val(src_col[k]);
            }
        }
    }

    Ok(())
}

/// Streaming hybrid-to-pressure interpolation fused with NaN-aware `sum` or `mean` along
/// `reduce_axis`, without materializing the full intermediate pressure-level array.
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
    interp_hybrid_to_pressure_reduce_nd_impl(
        data,
        ps,
        hyam,
        hybm,
        new_levels,
        p0,
        shape,
        lev_axis,
        reduce_axis,
        reduction,
        intyp,
        kxtrp,
        spvl,
        out,
    )
}

/// Streaming hybrid-to-pressure reduction writing directly into uninitialized C-order memory.
#[allow(clippy::too_many_arguments)]
pub fn interp_hybrid_to_pressure_reduce_nd_uninit<TIn: BackendFloat>(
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
    out: &mut [MaybeUninit<TIn>],
) -> Result<(), String> {
    interp_hybrid_to_pressure_reduce_nd_impl::<TIn, MaybeUninit<TIn>>(
        data,
        ps,
        hyam,
        hybm,
        new_levels,
        p0,
        shape,
        lev_axis,
        reduce_axis,
        reduction,
        intyp,
        kxtrp,
        spvl,
        out,
    )
}
