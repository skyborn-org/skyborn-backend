//! Pure-Rust isentropic vertical interpolation kernels (`isentropic`).
//!
//! Provides both:
//! - [`dinterp_to_isentropic_corder_into`]: exact legacy parity with `isentropic_kernels.f90`
//!   parallelized across columns with `rayon`.
//! - [`interp_isentropic_corder`] / [`interp_isentropic_corder_1d_pressure`] / [`IsentropicScratch`]:
//!   universal `f32`/`f64`, arbitrary `lev_axis`, `rayon`-parallel kernels with internal `f64` math
//!   and `NaN` / custom `spvl` missing-value handling.

use crate::int2p::MissingSpec;
use skyborn_core::fast_math::{
    fast_exp_f64_hp, fast_exp_f64_hp_x8, fast_ln_f64_hp, fast_ln_f64_hp_x4,
};
use skyborn_core::parallel::{par_for_each_init, DisjointChunksMut};
use skyborn_core::{BackendFloat, PAR_WORK_THRESHOLD};
use std::cmp::Ordering;

/// Reusable thread-local scratch workspace for sorting `(theta, value)` pairs along one column.
#[derive(Clone, Debug, Default)]
pub struct IsentropicScratch {
    /// Valid `(potential_temperature, field_value)` pairs along a vertical column.
    pub pairs: Vec<(f64, f64)>,
}

impl IsentropicScratch {
    /// Creates scratch storage pre-sized for profiles of length `nlev`.
    pub fn with_capacity(nlev: usize) -> Self {
        Self {
            pairs: Vec::with_capacity(nlev),
        }
    }
}

/// Wrapper allowing parallel disjoint writes to a shared output slice across column indices.
struct DisjointMutPtr<T>(*mut T);

// SAFETY: Callers partition `(outer, inner)` column indices disjointly across tasks, and the
// mapping `(outer, k, inner) -> outer * (ntheta * ninner) + k * ninner + inner` is injective.
unsafe impl<T: Send> Send for DisjointMutPtr<T> {}
// SAFETY: Same disjoint-index invariant as `Send`.
unsafe impl<T: Send> Sync for DisjointMutPtr<T> {}

impl<T> Copy for DisjointMutPtr<T> {}
impl<T> Clone for DisjointMutPtr<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> DisjointMutPtr<T> {
    /// # Safety
    /// Caller must ensure `offset` is in bounds and disjoint across concurrent threads.
    #[inline]
    unsafe fn write_at(self, offset: usize, val: T) {
        // SAFETY: Caller guarantees `offset` is in bounds and disjoint across threads.
        unsafe {
            *self.0.add(offset) = val;
        }
    }
}

#[inline]
fn valid_value_legacy(value: f64, spvl: f64) -> bool {
    !value.is_nan() && (spvl.is_nan() || value != spvl)
}

#[inline]
fn sort_pairs_stable(pairs: &mut [(f64, f64)]) {
    let n = pairs.len();
    if n < 2 || pairs.windows(2).all(|w| w[0].0 <= w[1].0) {
        return;
    }
    if n <= 64 {
        // Stable insertion sort matching `sort_pairs` in `isentropic_kernels.f90` with zero heap allocation.
        for i in 1..n {
            let key = pairs[i];
            let mut j = i;
            while j > 0 && pairs[j - 1].0 > key.0 {
                pairs[j] = pairs[j - 1];
                j -= 1;
            }
            pairs[j] = key;
        }
    } else {
        pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));
    }
}

#[inline(always)]
fn theta_is_non_decreasing(theta_levels: &[f64]) -> bool {
    theta_levels
        .windows(2)
        .all(|w| w[0].is_finite() && w[1].is_finite() && w[1] >= w[0])
}

#[inline(always)]
fn fast_exner_inv(p: f64, p0: f64, kappa: f64) -> f64 {
    if p0 > 0.0 && p0.is_finite() {
        fast_exp_f64_hp(kappa * fast_ln_f64_hp(p0 / p))
    } else {
        (p0 / p).powf(kappa)
    }
}

#[inline(always)]
fn fast_exner_inv_pre_ln(p: f64, ln_p0: f64, kappa: f64) -> f64 {
    fast_exp_f64_hp(kappa * (ln_p0 - fast_ln_f64_hp(p)))
}

#[inline]
fn interp_sorted_pairs_at(pairs: &[(f64, f64)], target: f64, pos: usize, spvl: f64) -> f64 {
    let nvalid = pairs.len();
    if pos < nvalid && pairs[pos].0 == target {
        return pairs[pos].1;
    }
    if pos == 0 || pos >= nvalid {
        return spvl;
    }
    let (x0, y0) = pairs[pos - 1];
    let (x1, y1) = pairs[pos];
    if x1 == x0 {
        y0
    } else {
        y0 + (y1 - y0) * (target - x0) / (x1 - x0)
    }
}

#[inline]
fn interp_sorted_pairs(pairs: &[(f64, f64)], target: f64, kxtrp: bool, spvl: f64) -> f64 {
    let nvalid = pairs.len();
    if nvalid < 2 || !target.is_finite() {
        return spvl;
    }
    if target < pairs[0].0 {
        return if kxtrp { pairs[0].1 } else { spvl };
    }
    if target > pairs[nvalid - 1].0 {
        return if kxtrp { pairs[nvalid - 1].1 } else { spvl };
    }

    let pos = pairs.partition_point(|&(theta, _)| theta < target);
    interp_sorted_pairs_at(pairs, target, pos, spvl)
}

#[inline]
fn eval_sorted_targets_legacy(
    pairs: &[(f64, f64)],
    theta_levels: &[f64],
    theta_mono: bool,
    kxtrp: bool,
    spvl: f64,
    mut write_at: impl FnMut(usize, f64),
) {
    let nvalid = pairs.len();
    if theta_mono {
        let th_min = pairs[0].0;
        let th_max = pairs[nvalid - 1].0;
        let mut pos = 0usize;
        for (out_k, &target) in theta_levels.iter().enumerate() {
            if !target.is_finite() {
                write_at(out_k, spvl);
                continue;
            }
            if target < th_min {
                write_at(out_k, if kxtrp { pairs[0].1 } else { spvl });
                continue;
            }
            if target > th_max {
                write_at(out_k, if kxtrp { pairs[nvalid - 1].1 } else { spvl });
                continue;
            }
            while pos < nvalid && pairs[pos].0 < target {
                pos += 1;
            }
            write_at(out_k, interp_sorted_pairs_at(pairs, target, pos, spvl));
        }
    } else {
        for (out_k, &target) in theta_levels.iter().enumerate() {
            write_at(out_k, interp_sorted_pairs(pairs, target, kxtrp, spvl));
        }
    }
}

#[inline]
fn eval_sorted_targets_typed<O: BackendFloat>(
    pairs: &[(f64, f64)],
    theta_levels: &[f64],
    theta_mono: bool,
    extrapolate: bool,
    out_fill: O,
    out_fill_f64: f64,
    mut write_at: impl FnMut(usize, O),
) {
    let mut emit = |out_k: usize, val: f64| {
        write_at(
            out_k,
            if val.is_finite() {
                O::from_f64(val)
            } else {
                out_fill
            },
        );
    };
    if theta_mono {
        let nvalid = pairs.len();
        let th_min = pairs[0].0;
        let th_max = pairs[nvalid - 1].0;
        let mut pos = 0usize;
        for (out_k, &target) in theta_levels.iter().enumerate() {
            if !target.is_finite() {
                emit(out_k, out_fill_f64);
                continue;
            }
            if target < th_min {
                emit(
                    out_k,
                    if extrapolate {
                        pairs[0].1
                    } else {
                        out_fill_f64
                    },
                );
                continue;
            }
            if target > th_max {
                emit(
                    out_k,
                    if extrapolate {
                        pairs[nvalid - 1].1
                    } else {
                        out_fill_f64
                    },
                );
                continue;
            }
            while pos < nvalid && pairs[pos].0 < target {
                pos += 1;
            }
            emit(
                out_k,
                interp_sorted_pairs_at(pairs, target, pos, out_fill_f64),
            );
        }
    } else {
        for (out_k, &target) in theta_levels.iter().enumerate() {
            let val = interp_sorted_pairs(pairs, target, extrapolate, out_fill_f64);
            emit(out_k, val);
        }
    }
}

const STRIP_W: usize = 32;

struct IsentropicStripScratch {
    counts: [usize; STRIP_W],
    pairs: Vec<(f64, f64)>,
    out_buf: Vec<f64>,
}

impl IsentropicStripScratch {
    fn with_capacity(nlev: usize, ntheta: usize) -> Self {
        Self {
            counts: [0; STRIP_W],
            pairs: vec![(0.0, 0.0); STRIP_W * nlev],
            out_buf: vec![0.0; STRIP_W * ntheta],
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_isentropic_column_legacy(
    data_col: impl Iterator<Item = (f64, f64, f64)>,
    theta_levels: &[f64],
    theta_mono: bool,
    p0: f64,
    kappa: f64,
    spvl: f64,
    kxtrp: bool,
    scratch: &mut IsentropicScratch,
    mut write_at: impl FnMut(usize, f64),
) {
    scratch.pairs.clear();
    for (d, t, p) in data_col {
        if valid_value_legacy(d, spvl)
            && valid_value_legacy(t, spvl)
            && valid_value_legacy(p, spvl)
            && p > 0.0
        {
            let theta = t * fast_exner_inv(p, p0, kappa);
            if !theta.is_nan() {
                scratch.pairs.push((theta, d));
            }
        }
    }

    let ntheta = theta_levels.len();
    if scratch.pairs.len() < 2 {
        for out_k in 0..ntheta {
            write_at(out_k, spvl);
        }
        return;
    }

    sort_pairs_stable(&mut scratch.pairs);
    eval_sorted_targets_legacy(
        &scratch.pairs,
        theta_levels,
        theta_mono,
        kxtrp,
        spvl,
        write_at,
    );
}

/// Evaluates one ND isentropic column with modern `NaN` / custom `spvl` missingness handling.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn interp_isentropic_profile_from_iter<D, T, P, O>(
    data_temp_pres: impl Iterator<Item = (D, T, P)>,
    theta_levels: &[f64],
    p0: f64,
    kappa: f64,
    extrapolate: bool,
    missing: MissingSpec,
    scratch: &mut IsentropicScratch,
    mut write_at: impl FnMut(usize, O),
) where
    D: BackendFloat,
    T: BackendFloat,
    P: BackendFloat,
    O: BackendFloat,
{
    scratch.pairs.clear();
    for (d, t, p) in data_temp_pres {
        if !missing.is_missing(d) && !missing.is_missing(t) && !missing.is_missing(p) {
            let p_f = p.to_f64();
            if p_f > 0.0 {
                let theta = t.to_f64() * fast_exner_inv(p_f, p0, kappa);
                if theta.is_finite() {
                    scratch.pairs.push((theta, d.to_f64()));
                }
            }
        }
    }

    let out_fill = missing.out_fill::<O>();
    let ntheta = theta_levels.len();
    if scratch.pairs.len() < 2 {
        for out_k in 0..ntheta {
            write_at(out_k, out_fill);
        }
        return;
    }

    sort_pairs_stable(&mut scratch.pairs);
    let out_fill_f64 = out_fill.to_f64();
    let theta_mono = theta_is_non_decreasing(theta_levels);
    eval_sorted_targets_typed(
        &scratch.pairs,
        theta_levels,
        theta_mono,
        extrapolate,
        out_fill,
        out_fill_f64,
        write_at,
    );
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_isentropic_strip_legacy(
    d_slice: &[f64],
    t_slice: &[f64],
    p_slice: &[f64],
    nlev: usize,
    ninner: usize,
    c0: usize,
    w: usize,
    theta_levels: &[f64],
    theta_mono: bool,
    p0: f64,
    kappa: f64,
    spvl: f64,
    extrap: bool,
    scratch: &mut IsentropicStripScratch,
    mut write_row: impl FnMut(usize, &[f64]),
) {
    let ntheta = theta_levels.len();
    let ln_p0 = if p0 > 0.0 && p0.is_finite() {
        Some(fast_ln_f64_hp(p0))
    } else {
        None
    };
    scratch.counts[..w].fill(0);
    let mut exps = [0.0_f64; STRIP_W];
    for k in 0..nlev {
        let base = k * ninner + c0;
        let d_row = &d_slice[base..base + w];
        let t_row = &t_slice[base..base + w];
        let p_row = &p_slice[base..base + w];
        if let Some(lp0) = ln_p0 {
            let all_ok = if spvl.is_nan() {
                (0..w).all(|l| {
                    d_row[l].is_finite()
                        && t_row[l].is_finite()
                        && p_row[l].is_finite()
                        && p_row[l] > 0.0
                })
            } else {
                (0..w).all(|l| {
                    valid_value_legacy(d_row[l], spvl)
                        && valid_value_legacy(t_row[l], spvl)
                        && valid_value_legacy(p_row[l], spvl)
                        && p_row[l] > 0.0
                })
            };
            if all_ok {
                let mut l0 = 0usize;
                while l0 + 8 <= w {
                    let ln0 =
                        fast_ln_f64_hp_x4([p_row[l0], p_row[l0 + 1], p_row[l0 + 2], p_row[l0 + 3]]);
                    let ln1 = fast_ln_f64_hp_x4([
                        p_row[l0 + 4],
                        p_row[l0 + 5],
                        p_row[l0 + 6],
                        p_row[l0 + 7],
                    ]);
                    let args = [
                        kappa * (lp0 - ln0[0]),
                        kappa * (lp0 - ln0[1]),
                        kappa * (lp0 - ln0[2]),
                        kappa * (lp0 - ln0[3]),
                        kappa * (lp0 - ln1[0]),
                        kappa * (lp0 - ln1[1]),
                        kappa * (lp0 - ln1[2]),
                        kappa * (lp0 - ln1[3]),
                    ];
                    let facs = fast_exp_f64_hp_x8(args);
                    exps[l0..l0 + 8].copy_from_slice(&facs);
                    l0 += 8;
                }
                while l0 < w {
                    exps[l0] = fast_exner_inv_pre_ln(p_row[l0], lp0, kappa);
                    l0 += 1;
                }
                for lane in 0..w {
                    let theta = t_row[lane] * exps[lane];
                    if !theta.is_nan() {
                        let pos = scratch.counts[lane];
                        scratch.pairs[lane * nlev + pos] = (theta, d_row[lane]);
                        scratch.counts[lane] = pos + 1;
                    }
                }
                continue;
            }
        }
        for lane in 0..w {
            let d = d_row[lane];
            let t = t_row[lane];
            let p = p_row[lane];
            if valid_value_legacy(d, spvl)
                && valid_value_legacy(t, spvl)
                && valid_value_legacy(p, spvl)
                && p > 0.0
            {
                let theta = match ln_p0 {
                    Some(lp0) => t * fast_exner_inv_pre_ln(p, lp0, kappa),
                    None => t * fast_exner_inv(p, p0, kappa),
                };
                if !theta.is_nan() {
                    let pos = scratch.counts[lane];
                    scratch.pairs[lane * nlev + pos] = (theta, d);
                    scratch.counts[lane] = pos + 1;
                }
            }
        }
    }

    for lane in 0..w {
        let cnt = scratch.counts[lane];
        let out_col = &mut scratch.out_buf[lane * ntheta..(lane + 1) * ntheta];
        if cnt < 2 {
            out_col.fill(spvl);
            continue;
        }
        let pairs = &mut scratch.pairs[lane * nlev..lane * nlev + cnt];
        sort_pairs_stable(pairs);
        eval_sorted_targets_legacy(pairs, theta_levels, theta_mono, extrap, spvl, |k, v| {
            out_col[k] = v;
        });
    }

    let mut row_tmp = [0.0_f64; STRIP_W];
    for k in 0..ntheta {
        for lane in 0..w {
            row_tmp[lane] = scratch.out_buf[lane * ntheta + k];
        }
        write_row(k, &row_tmp[..w]);
    }
}

/// Legacy C-order in-place isentropic interpolation kernel matching `isentropic_kernels.f90`.
///
/// Parallelizes across independent vertical columns using `rayon` when total work exceeds
/// [`PAR_WORK_THRESHOLD`].
#[allow(clippy::too_many_arguments)]
pub fn dinterp_to_isentropic_corder_into(
    data_flat: &[f64],
    temp_flat: &[f64],
    pressure_flat: &[f64],
    theta_levels: &[f64],
    output_flat: &mut [f64],
    p0: f64,
    kappa: f64,
    spvl: f64,
    kxtrp: i32,
    nouter: usize,
    nlev: usize,
    ninner: usize,
) -> Result<(), String> {
    let ntheta = theta_levels.len();
    let in_expected = nouter
        .checked_mul(nlev)
        .and_then(|v| v.checked_mul(ninner))
        .ok_or_else(|| "input buffer size overflow".to_string())?;
    let out_expected = nouter
        .checked_mul(ntheta)
        .and_then(|v| v.checked_mul(ninner))
        .ok_or_else(|| "output buffer size overflow".to_string())?;

    if data_flat.len() != in_expected
        || temp_flat.len() != in_expected
        || pressure_flat.len() != in_expected
    {
        return Err("input flat buffers must have length nouter*nlev*ninner".to_string());
    }
    if output_flat.len() != out_expected {
        return Err("output_flat must have length nouter*ntheta*ninner".to_string());
    }

    let total_cols = nouter * ninner;
    if total_cols == 0 || ntheta == 0 {
        return Ok(());
    }
    if nlev < 2 {
        output_flat.fill(spvl);
        return Ok(());
    }

    let extrap = kxtrp != 0;
    let theta_mono = theta_is_non_decreasing(theta_levels);
    let par = total_cols >= 2 && total_cols * (nlev + ntheta) >= PAR_WORK_THRESHOLD;
    let in_plane = nlev * ninner;
    let out_plane = ntheta * ninner;

    if par && ninner == 1 {
        let out_ch = DisjointChunksMut::new(output_flat, ntheta);
        par_for_each_init(
            out_ch.len(),
            || IsentropicScratch::with_capacity(nlev),
            |scratch, col_idx| {
                let d_col = &data_flat[col_idx * nlev..(col_idx + 1) * nlev];
                let t_col = &temp_flat[col_idx * nlev..(col_idx + 1) * nlev];
                let p_col = &pressure_flat[col_idx * nlev..(col_idx + 1) * nlev];
                let out_col = out_ch.take(col_idx);
                eval_isentropic_column_legacy(
                    d_col
                        .iter()
                        .copied()
                        .zip(t_col.iter().copied())
                        .zip(p_col.iter().copied())
                        .map(|((d, t), p)| (d, t, p)),
                    theta_levels,
                    theta_mono,
                    p0,
                    kappa,
                    spvl,
                    extrap,
                    scratch,
                    |k, v| out_col[k] = v,
                );
            },
        );
    } else if ninner >= 4 && par {
        let strips_per_outer = ninner.div_ceil(STRIP_W);
        let total_strips = nouter * strips_per_outer;
        let out_ptr = DisjointMutPtr(output_flat.as_mut_ptr());
        par_for_each_init(
            total_strips,
            || IsentropicStripScratch::with_capacity(nlev, ntheta),
            |scratch, strip_id| {
                let outer = strip_id / strips_per_outer;
                let tile = strip_id % strips_per_outer;
                let c0 = tile * STRIP_W;
                let w = (ninner - c0).min(STRIP_W);
                let in_off = outer * in_plane;
                let out_off = outer * out_plane + c0;
                eval_isentropic_strip_legacy(
                    &data_flat[in_off..in_off + in_plane],
                    &temp_flat[in_off..in_off + in_plane],
                    &pressure_flat[in_off..in_off + in_plane],
                    nlev,
                    ninner,
                    c0,
                    w,
                    theta_levels,
                    theta_mono,
                    p0,
                    kappa,
                    spvl,
                    extrap,
                    scratch,
                    |k, row| {
                        let dst_off = out_off + k * ninner;
                        for (lane, &val) in row.iter().enumerate() {
                            // SAFETY: `(outer, c0..c0+w)` writes disjointly across threads.
                            unsafe {
                                out_ptr.write_at(dst_off + lane, val);
                            }
                        }
                    },
                );
            },
        );
    } else if par && nouter >= 16 {
        let out_ch = DisjointChunksMut::new(output_flat, out_plane);
        par_for_each_init(
            out_ch.len(),
            || IsentropicScratch::with_capacity(nlev),
            |scratch, o_idx| {
                let d_slice = &data_flat[o_idx * in_plane..(o_idx + 1) * in_plane];
                let t_slice = &temp_flat[o_idx * in_plane..(o_idx + 1) * in_plane];
                let p_slice = &pressure_flat[o_idx * in_plane..(o_idx + 1) * in_plane];
                let out_slice = out_ch.take(o_idx);
                for inner in 0..ninner {
                    eval_isentropic_column_legacy(
                        (0..nlev).map(|k| {
                            let idx = k * ninner + inner;
                            (d_slice[idx], t_slice[idx], p_slice[idx])
                        }),
                        theta_levels,
                        theta_mono,
                        p0,
                        kappa,
                        spvl,
                        extrap,
                        scratch,
                        |k, v| out_slice[k * ninner + inner] = v,
                    );
                }
            },
        );
    } else if par {
        let out_ptr = DisjointMutPtr(output_flat.as_mut_ptr());
        const TILE: usize = 64;
        let ntiles = total_cols.div_ceil(TILE);
        par_for_each_init(
            ntiles,
            || IsentropicScratch::with_capacity(nlev),
            |scratch, tile_idx| {
                let col_start = tile_idx * TILE;
                let col_end = (col_start + TILE).min(total_cols);
                for col_idx in col_start..col_end {
                    let outer = col_idx / ninner;
                    let inner = col_idx % ninner;
                    let in_base = outer * in_plane + inner;
                    let out_base = outer * out_plane + inner;
                    eval_isentropic_column_legacy(
                        (0..nlev).map(|k| {
                            let idx = in_base + k * ninner;
                            (data_flat[idx], temp_flat[idx], pressure_flat[idx])
                        }),
                        theta_levels,
                        theta_mono,
                        p0,
                        kappa,
                        spvl,
                        extrap,
                        scratch,
                        |k, v| {
                            // SAFETY: `outer < nouter`, `k < ntheta`, `inner < ninner`, and each
                            // `col_idx` maps injectively to `(outer, inner)` across threads.
                            unsafe {
                                out_ptr.write_at(out_base + k * ninner, v);
                            }
                        },
                    );
                }
            },
        );
    } else if ninner >= 4 {
        let mut scratch = IsentropicStripScratch::with_capacity(nlev, ntheta);
        for outer in 0..nouter {
            let in_off = outer * in_plane;
            let out_off = outer * out_plane;
            let d_slice = &data_flat[in_off..in_off + in_plane];
            let t_slice = &temp_flat[in_off..in_off + in_plane];
            let p_slice = &pressure_flat[in_off..in_off + in_plane];
            let out_slice = &mut output_flat[out_off..out_off + out_plane];
            let mut c0 = 0usize;
            while c0 < ninner {
                let w = (ninner - c0).min(STRIP_W);
                eval_isentropic_strip_legacy(
                    d_slice,
                    t_slice,
                    p_slice,
                    nlev,
                    ninner,
                    c0,
                    w,
                    theta_levels,
                    theta_mono,
                    p0,
                    kappa,
                    spvl,
                    extrap,
                    &mut scratch,
                    |k, row| {
                        out_slice[k * ninner + c0..k * ninner + c0 + w].copy_from_slice(row);
                    },
                );
                c0 += STRIP_W;
            }
        }
    } else {
        let mut scratch = IsentropicScratch::with_capacity(nlev);
        for outer in 0..nouter {
            let in_base = outer * in_plane;
            let out_base = outer * out_plane;
            for inner in 0..ninner {
                eval_isentropic_column_legacy(
                    (0..nlev).map(|k| {
                        let idx = in_base + k * ninner + inner;
                        (data_flat[idx], temp_flat[idx], pressure_flat[idx])
                    }),
                    theta_levels,
                    theta_mono,
                    p0,
                    kappa,
                    spvl,
                    extrap,
                    &mut scratch,
                    |k, v| output_flat[out_base + k * ninner + inner] = v,
                );
            }
        }
    }

    Ok(())
}

/// Modern C-order N-D isentropic interpolation with full ND `data`, `temperature`, and `pressure`.
#[allow(clippy::too_many_arguments)]
pub fn interp_isentropic_corder<D, T, P, O>(
    data: &[D],
    temperature: &[T],
    pressure: &[P],
    theta_levels: &[f64],
    nouter: usize,
    nlev: usize,
    ninner: usize,
    p0: f64,
    kappa: f64,
    extrapolate: bool,
    missing: MissingSpec,
    out: &mut [O],
) -> Result<(), String>
where
    D: BackendFloat,
    T: BackendFloat,
    P: BackendFloat,
    O: BackendFloat,
{
    let ntheta = theta_levels.len();
    let in_expected = nouter
        .checked_mul(nlev)
        .and_then(|v| v.checked_mul(ninner))
        .ok_or_else(|| "input buffer size overflow".to_string())?;
    let out_expected = nouter
        .checked_mul(ntheta)
        .and_then(|v| v.checked_mul(ninner))
        .ok_or_else(|| "output buffer size overflow".to_string())?;
    if data.len() != in_expected
        || temperature.len() != in_expected
        || pressure.len() != in_expected
    {
        return Err("input arrays must match nouter * nlev * ninner".to_string());
    }
    if out.len() != out_expected {
        return Err("out buffer must match nouter * ntheta * ninner".to_string());
    }

    let total_cols = nouter * ninner;
    if total_cols == 0 || ntheta == 0 {
        return Ok(());
    }
    let out_fill = missing.out_fill::<O>();
    if nlev < 2 {
        out.fill(out_fill);
        return Ok(());
    }

    let par = total_cols >= 2 && total_cols * (nlev + ntheta) >= PAR_WORK_THRESHOLD;
    let in_plane = nlev * ninner;
    let out_plane = ntheta * ninner;

    if par && ninner == 1 {
        let out_ch = DisjointChunksMut::new(out, ntheta);
        par_for_each_init(
            out_ch.len(),
            || IsentropicScratch::with_capacity(nlev),
            |scratch, col_idx| {
                let d_col = &data[col_idx * nlev..(col_idx + 1) * nlev];
                let t_col = &temperature[col_idx * nlev..(col_idx + 1) * nlev];
                let p_col = &pressure[col_idx * nlev..(col_idx + 1) * nlev];
                let out_col = out_ch.take(col_idx);
                interp_isentropic_profile_from_iter(
                    d_col
                        .iter()
                        .copied()
                        .zip(t_col.iter().copied())
                        .zip(p_col.iter().copied())
                        .map(|((d, t), p)| (d, t, p)),
                    theta_levels,
                    p0,
                    kappa,
                    extrapolate,
                    missing,
                    scratch,
                    |k, v| out_col[k] = v,
                );
            },
        );
    } else if par && nouter >= 16 {
        let out_ch = DisjointChunksMut::new(out, out_plane);
        par_for_each_init(
            out_ch.len(),
            || IsentropicScratch::with_capacity(nlev),
            |scratch, o_idx| {
                let d_slice = &data[o_idx * in_plane..(o_idx + 1) * in_plane];
                let t_slice = &temperature[o_idx * in_plane..(o_idx + 1) * in_plane];
                let p_slice = &pressure[o_idx * in_plane..(o_idx + 1) * in_plane];
                let out_slice = out_ch.take(o_idx);
                for inner in 0..ninner {
                    interp_isentropic_profile_from_iter(
                        (0..nlev).map(|k| {
                            let idx = k * ninner + inner;
                            (d_slice[idx], t_slice[idx], p_slice[idx])
                        }),
                        theta_levels,
                        p0,
                        kappa,
                        extrapolate,
                        missing,
                        scratch,
                        |k, v| out_slice[k * ninner + inner] = v,
                    );
                }
            },
        );
    } else if par {
        let out_ptr = DisjointMutPtr(out.as_mut_ptr());
        const TILE: usize = 64;
        let ntiles = total_cols.div_ceil(TILE);
        par_for_each_init(
            ntiles,
            || IsentropicScratch::with_capacity(nlev),
            |scratch, tile_idx| {
                let col_start = tile_idx * TILE;
                let col_end = (col_start + TILE).min(total_cols);
                for col_idx in col_start..col_end {
                    let outer = col_idx / ninner;
                    let inner = col_idx % ninner;
                    let in_base = outer * in_plane + inner;
                    let out_base = outer * out_plane + inner;
                    interp_isentropic_profile_from_iter(
                        (0..nlev).map(|k| {
                            let idx = in_base + k * ninner;
                            (data[idx], temperature[idx], pressure[idx])
                        }),
                        theta_levels,
                        p0,
                        kappa,
                        extrapolate,
                        missing,
                        scratch,
                        |k, v| {
                            // SAFETY: `outer < nouter`, `k < ntheta`, `inner < ninner`, and each
                            // `col_idx` maps injectively to `(outer, inner)` across threads.
                            unsafe {
                                out_ptr.write_at(out_base + k * ninner, v);
                            }
                        },
                    );
                }
            },
        );
    } else {
        let mut scratch = IsentropicScratch::with_capacity(nlev);
        for outer in 0..nouter {
            let in_base = outer * in_plane;
            let out_base = outer * out_plane;
            for inner in 0..ninner {
                interp_isentropic_profile_from_iter(
                    (0..nlev).map(|k| {
                        let idx = in_base + k * ninner + inner;
                        (data[idx], temperature[idx], pressure[idx])
                    }),
                    theta_levels,
                    p0,
                    kappa,
                    extrapolate,
                    missing,
                    &mut scratch,
                    |k, v| out[out_base + k * ninner + inner] = v,
                );
            }
        }
    }

    Ok(())
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_isentropic_1d_pres_col<D: BackendFloat, T: BackendFloat, O: BackendFloat>(
    exner_factors: &[Option<f64>],
    theta_levels: &[f64],
    theta_mono: bool,
    extrapolate: bool,
    missing: MissingSpec,
    out_fill: O,
    scratch: &mut IsentropicScratch,
    d_at: impl Fn(usize) -> D,
    t_at: impl Fn(usize) -> T,
    mut write_at: impl FnMut(usize, O),
) {
    scratch.pairs.clear();
    for (k, &fac_opt) in exner_factors.iter().enumerate() {
        if let Some(fac) = fac_opt {
            let d = d_at(k);
            let t = t_at(k);
            if !missing.is_missing(d) && !missing.is_missing(t) {
                let theta = t.to_f64() * fac;
                if theta.is_finite() {
                    scratch.pairs.push((theta, d.to_f64()));
                }
            }
        }
    }
    let ntheta = theta_levels.len();
    if scratch.pairs.len() < 2 {
        for out_k in 0..ntheta {
            write_at(out_k, out_fill);
        }
        return;
    }
    sort_pairs_stable(&mut scratch.pairs);
    let out_fill_f64 = out_fill.to_f64();
    eval_sorted_targets_typed(
        &scratch.pairs,
        theta_levels,
        theta_mono,
        extrapolate,
        out_fill,
        out_fill_f64,
        write_at,
    );
}

/// Modern C-order N-D isentropic interpolation with a 1D `pressure` vector (`len == nlev`).
#[allow(clippy::too_many_arguments)]
pub fn interp_isentropic_corder_1d_pressure<D, T, P, O>(
    data: &[D],
    temperature: &[T],
    pressure_1d: &[P],
    theta_levels: &[f64],
    nouter: usize,
    nlev: usize,
    ninner: usize,
    p0: f64,
    kappa: f64,
    extrapolate: bool,
    missing: MissingSpec,
    out: &mut [O],
) -> Result<(), String>
where
    D: BackendFloat,
    T: BackendFloat,
    P: BackendFloat,
    O: BackendFloat,
{
    if pressure_1d.len() != nlev {
        return Err("1D pressure length must match nlev".to_string());
    }
    let ntheta = theta_levels.len();
    let in_expected = nouter
        .checked_mul(nlev)
        .and_then(|v| v.checked_mul(ninner))
        .ok_or_else(|| "input buffer size overflow".to_string())?;
    let out_expected = nouter
        .checked_mul(ntheta)
        .and_then(|v| v.checked_mul(ninner))
        .ok_or_else(|| "output buffer size overflow".to_string())?;
    if data.len() != in_expected || temperature.len() != in_expected {
        return Err("data and temperature must match nouter * nlev * ninner".to_string());
    }
    if out.len() != out_expected {
        return Err("out buffer must match nouter * ntheta * ninner".to_string());
    }

    let total_cols = nouter * ninner;
    if total_cols == 0 || ntheta == 0 {
        return Ok(());
    }
    let out_fill = missing.out_fill::<O>();
    if nlev < 2 {
        out.fill(out_fill);
        return Ok(());
    }

    // Precompute `(p0 / p)^kappa` once across all columns for valid positive pressure levels.
    let theta_mono = theta_is_non_decreasing(theta_levels);
    let exner_factors: Vec<Option<f64>> = pressure_1d
        .iter()
        .map(|&p| {
            if missing.is_missing(p) {
                None
            } else {
                let pf = p.to_f64();
                if pf > 0.0 {
                    let fac = fast_exner_inv(pf, p0, kappa);
                    if fac.is_finite() {
                        Some(fac)
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
        })
        .collect();

    let par = total_cols >= 2 && total_cols * (nlev + ntheta) >= PAR_WORK_THRESHOLD;
    let in_plane = nlev * ninner;
    let out_plane = ntheta * ninner;

    if par && ninner == 1 {
        let out_ch = DisjointChunksMut::new(out, ntheta);
        par_for_each_init(
            out_ch.len(),
            || IsentropicScratch::with_capacity(nlev),
            |scratch, col_idx| {
                let d_col = &data[col_idx * nlev..(col_idx + 1) * nlev];
                let t_col = &temperature[col_idx * nlev..(col_idx + 1) * nlev];
                let out_col = out_ch.take(col_idx);
                eval_isentropic_1d_pres_col(
                    &exner_factors,
                    theta_levels,
                    theta_mono,
                    extrapolate,
                    missing,
                    out_fill,
                    scratch,
                    |k| d_col[k],
                    |k| t_col[k],
                    |k, v| out_col[k] = v,
                );
            },
        );
    } else if par && nouter >= 16 {
        let out_ch = DisjointChunksMut::new(out, out_plane);
        par_for_each_init(
            out_ch.len(),
            || IsentropicScratch::with_capacity(nlev),
            |scratch, o_idx| {
                let d_slice = &data[o_idx * in_plane..(o_idx + 1) * in_plane];
                let t_slice = &temperature[o_idx * in_plane..(o_idx + 1) * in_plane];
                let out_slice = out_ch.take(o_idx);
                for inner in 0..ninner {
                    eval_isentropic_1d_pres_col(
                        &exner_factors,
                        theta_levels,
                        theta_mono,
                        extrapolate,
                        missing,
                        out_fill,
                        scratch,
                        |k| d_slice[k * ninner + inner],
                        |k| t_slice[k * ninner + inner],
                        |k, v| out_slice[k * ninner + inner] = v,
                    );
                }
            },
        );
    } else if par {
        let out_ptr = DisjointMutPtr(out.as_mut_ptr());
        const TILE: usize = 64;
        let ntiles = total_cols.div_ceil(TILE);
        par_for_each_init(
            ntiles,
            || IsentropicScratch::with_capacity(nlev),
            |scratch, tile_idx| {
                let col_start = tile_idx * TILE;
                let col_end = (col_start + TILE).min(total_cols);
                for col_idx in col_start..col_end {
                    let outer = col_idx / ninner;
                    let inner = col_idx % ninner;
                    let in_base = outer * in_plane + inner;
                    let out_base = outer * out_plane + inner;
                    eval_isentropic_1d_pres_col(
                        &exner_factors,
                        theta_levels,
                        theta_mono,
                        extrapolate,
                        missing,
                        out_fill,
                        scratch,
                        |k| data[in_base + k * ninner],
                        |k| temperature[in_base + k * ninner],
                        |k, v| {
                            // SAFETY: `outer < nouter`, `k < ntheta`, `inner < ninner`, and each
                            // `col_idx` maps injectively to `(outer, inner)` across threads.
                            unsafe {
                                out_ptr.write_at(out_base + k * ninner, v);
                            }
                        },
                    );
                }
            },
        );
    } else {
        let mut scratch = IsentropicScratch::with_capacity(nlev);
        for outer in 0..nouter {
            let in_base = outer * in_plane;
            let out_base = outer * out_plane;
            for inner in 0..ninner {
                eval_isentropic_1d_pres_col(
                    &exner_factors,
                    theta_levels,
                    theta_mono,
                    extrapolate,
                    missing,
                    out_fill,
                    &mut scratch,
                    |k| data[in_base + k * ninner + inner],
                    |k| temperature[in_base + k * ninner + inner],
                    |k, v| out[out_base + k * ninner + inner] = v,
                );
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_isentropic_corder_parity_and_extrap() {
        let p0 = 100000.0;
        let kappa = 0.2854;
        let spvl = -9.96921e36;
        let nouter = 2;
        let nlev = 4;
        let ninner = 2;
        let pres_1d = [20000.0, 50000.0, 85000.0, 100000.0];
        let temp_1d = [215.0, 255.0, 285.0, 298.0];
        let theta_levels = [290.0, 310.0, 340.0, 400.0];

        let mut data = vec![0.0; nouter * nlev * ninner];
        let mut temp = vec![0.0; nouter * nlev * ninner];
        let mut pres = vec![0.0; nouter * nlev * ninner];
        for o in 0..nouter {
            for k in 0..nlev {
                for i in 0..ninner {
                    let idx = o * nlev * ninner + k * ninner + i;
                    data[idx] = 10.0 + (k as f64) * 5.0 + (o as f64) + (i as f64) * 0.5;
                    temp[idx] = temp_1d[k] + (o as f64) * 2.0;
                    pres[idx] = pres_1d[k];
                }
            }
        }
        // Inject one missing level in column (o=0, i=1)
        data[ninner + 1] = spvl;

        let mut out_no_extrap = vec![0.0; nouter * theta_levels.len() * ninner];
        dinterp_to_isentropic_corder_into(
            &data,
            &temp,
            &pres,
            &theta_levels,
            &mut out_no_extrap,
            p0,
            kappa,
            spvl,
            0,
            nouter,
            nlev,
            ninner,
        )
        .unwrap();
        // 290 K is below surface theta (298 K) -> spvl when kxtrp=0
        assert_eq!(out_no_extrap[0], spvl);

        let mut out_extrap = vec![0.0; nouter * theta_levels.len() * ninner];
        dinterp_to_isentropic_corder_into(
            &data,
            &temp,
            &pres,
            &theta_levels,
            &mut out_extrap,
            p0,
            kappa,
            spvl,
            1,
            nouter,
            nlev,
            ninner,
        )
        .unwrap();
        assert!((out_extrap[0] - 25.0).abs() < 1e-13);

        // Verify modern ND matches legacy for non-missing columns
        let mut out_nd = vec![0.0; nouter * theta_levels.len() * ninner];
        interp_isentropic_corder(
            &data,
            &temp,
            &pres,
            &theta_levels,
            nouter,
            nlev,
            ninner,
            p0,
            kappa,
            true,
            MissingSpec { spvl: Some(spvl) },
            &mut out_nd,
        )
        .unwrap();
        for (&a, &b) in out_extrap.iter().zip(out_nd.iter()) {
            assert!((a - b).abs() < 1e-13);
        }
    }

    #[test]
    fn nd_1d_pressure_matches_full_nd_f32() {
        let p0 = 100000.0;
        let kappa = 0.2854;
        let pres_1d = [100000.0_f32, 85000.0, 50000.0, 20000.0];
        let theta_levels = [305.0, 325.0, 350.0];
        let nouter = 2;
        let nlev = 4;
        let ninner = 3;
        let mut data = vec![0.0_f32; nouter * nlev * ninner];
        let mut temp = vec![0.0_f32; nouter * nlev * ninner];
        let mut pres_nd = vec![0.0_f32; nouter * nlev * ninner];
        for o in 0..nouter {
            for (k, &p_val) in pres_1d.iter().enumerate().take(nlev) {
                for i in 0..ninner {
                    let idx = o * nlev * ninner + k * ninner + i;
                    data[idx] = (100 + k * 10 + o + i) as f32;
                    temp[idx] = (300.0 - (k as f32) * 24.0) + (i as f32);
                    pres_nd[idx] = p_val;
                }
            }
        }
        data[2] = f32::NAN;

        let mut out_1d = vec![0.0_f32; nouter * theta_levels.len() * ninner];
        let mut out_nd = vec![0.0_f32; nouter * theta_levels.len() * ninner];
        interp_isentropic_corder_1d_pressure(
            &data,
            &temp,
            &pres_1d,
            &theta_levels,
            nouter,
            nlev,
            ninner,
            p0,
            kappa,
            false,
            MissingSpec::default(),
            &mut out_1d,
        )
        .unwrap();
        interp_isentropic_corder(
            &data,
            &temp,
            &pres_nd,
            &theta_levels,
            nouter,
            nlev,
            ninner,
            p0,
            kappa,
            false,
            MissingSpec::default(),
            &mut out_nd,
        )
        .unwrap();

        for (&a, &b) in out_1d.iter().zip(out_nd.iter()) {
            if a.is_nan() {
                assert!(b.is_nan());
            } else {
                assert!((a - b).abs() < 1e-5);
            }
        }
    }
}
