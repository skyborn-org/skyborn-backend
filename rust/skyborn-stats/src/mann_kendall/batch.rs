//! Rayon batch dispatch, L1 cache column tiling, and NaN-compressed v1/v2 fast paths.

use skyborn_core::parallel::{par_for_each_init, par_try_for_each_init, DisjointChunksMut};

use super::autocorr::{
    hamed_rao_variance_with_slope_lag, modified_variance_with_slope_lag, pre_whiten_stats_series,
    trend_free_pre_whiten_stats_series, MkWorkScratch,
};
use super::grouped::{
    correlated_grouped_stats_series, eval_grouped_v2_series, GroupedCorrScratch, GroupedV2Scratch,
};
use super::partial::{
    eval_partial_v2_series, partial_stats_series, PartialScratch, PartialV2Scratch,
    PrecomputedCovStats,
};
use super::score::{compute_s_and_base_var, compute_s_ranks_and_ties};
use super::seasonal::{eval_correlated_seasonal_v2_series, eval_seasonal_v2_series};
use super::slope::{
    grouped_sen_slope_series, linregress_uniform_x, sen_slope_fast, theil_std_error_uniform_x,
    SenScratch,
};
use super::{
    build_inv_lag, checked_matrix_len, coarse_chunk_cols, compute_grouped_slope_count,
    mk_grouped_v2_work_estimate, mk_partial_v2_work_estimate, mk_v2_work_estimate,
    normal_two_tailed_p, should_parallelize, validate_paired_batch, validate_single_batch,
    z_from_s_var, CovariateInput, FloatSlice, MannKendallError, Matrix2D, MkBatchOutput,
    PartialBatchOutput, Tensor3D, TILE_COLS,
};

// ============================================================================
// Public v1 Batch Entry Points (100% ABI & Behavioral Compatibility)
// ============================================================================

/// Compute the Mann-Kendall `S` score and variance for a Fortran-order `data(ntime, nseries)` batch.
///
/// When `modified` is `false`, computes the standard tie-corrected Mann-Kendall variance.
/// When `modified` is `true`, computes the Yue-Wang lag-unlimited autocorrelation-corrected variance.
pub fn mk_score_var_batch(
    data: &[f64],
    ntime: usize,
    nseries: usize,
    modified: bool,
    s_values: &mut [f64],
    var_values: &mut [f64],
) -> Result<(), MannKendallError> {
    let total = validate_single_batch(data, ntime, nseries, &[s_values, var_values])?;
    if nseries == 0 {
        return Ok(());
    }
    if ntime <= 1 {
        s_values.fill(0.0);
        var_values.fill(0.0);
        return Ok(());
    }

    let inv_lag = if modified {
        build_inv_lag(ntime)
    } else {
        Vec::new()
    };

    let run_col = |col: &[f64], s_out: &mut f64, var_out: &mut f64, sc: &mut MkWorkScratch| {
        let (s, base_var) = compute_s_and_base_var(col, &mut sc.sorted, &mut sc.sort_tmp);
        *s_out = s;
        if modified {
            let slope = sen_slope_fast(col, &inv_lag, &mut sc.sen);
            *var_out = modified_variance_with_slope_lag(
                col,
                base_var,
                slope,
                (ntime - 1) as i32,
                &mut sc.centered,
                &mut sc.detrended,
                &mut sc.acov,
                &mut sc.fft,
            );
        } else {
            *var_out = base_var;
        }
    };

    let work_est = if modified {
        nseries.saturating_mul(ntime).saturating_mul(ntime.min(512)) / 2
    } else {
        nseries
            .saturating_mul(ntime)
            .saturating_mul(ntime.max(2).ilog2() as usize)
    };

    if should_parallelize(nseries, work_est) {
        let chunk_cols = coarse_chunk_cols(nseries);
        let src = &data[..total];
        let s_chunks = DisjointChunksMut::new(s_values, chunk_cols);
        let v_chunks = DisjointChunksMut::new(var_values, chunk_cols);
        par_for_each_init(
            s_chunks.len(),
            || MkWorkScratch::new(ntime),
            |sc, ci| {
                let col0 = ci * chunk_cols;
                let s_chunk = s_chunks.take(ci);
                let v_chunk = v_chunks.take(ci);
                let d_chunk = &src[col0 * ntime..(col0 + s_chunk.len()) * ntime];
                for ((col, s_out), var_out) in d_chunk
                    .chunks_exact(ntime)
                    .zip(s_chunk.iter_mut())
                    .zip(v_chunk.iter_mut())
                {
                    run_col(col, s_out, var_out, sc);
                }
            },
        );
    } else {
        let mut sc = MkWorkScratch::new(ntime);
        for ((col, s_out), var_out) in data[..total]
            .chunks_exact(ntime)
            .zip(s_values.iter_mut())
            .zip(var_values.iter_mut())
        {
            run_col(col, s_out, var_out, &mut sc);
        }
    }
    Ok(())
}

/// Compute the exact Sen / Theil-Sen slope for each column of Fortran-order `data(ntime, nseries)`.
///
/// Columns with fewer than 2 time steps receive `f64::NAN`.
pub fn sen_slope_batch(
    data: &[f64],
    ntime: usize,
    nseries: usize,
    slopes: &mut [f64],
) -> Result<(), MannKendallError> {
    let total = validate_single_batch(data, ntime, nseries, &[slopes])?;
    if nseries == 0 {
        return Ok(());
    }
    if ntime < 2 {
        slopes.fill(f64::NAN);
        return Ok(());
    }

    let inv_lag = build_inv_lag(ntime);
    let work_est = nseries.saturating_mul(ntime).saturating_mul(ntime.min(512)) / 2;

    if should_parallelize(nseries, work_est) {
        let chunk_cols = coarse_chunk_cols(nseries);
        let src = &data[..total];
        let out_chunks = DisjointChunksMut::new(slopes, chunk_cols);
        par_for_each_init(out_chunks.len(), SenScratch::default, |sc, ci| {
            let col0 = ci * chunk_cols;
            let out_chunk = out_chunks.take(ci);
            let d_chunk = &src[col0 * ntime..(col0 + out_chunk.len()) * ntime];
            for (col, out) in d_chunk.chunks_exact(ntime).zip(out_chunk.iter_mut()) {
                *out = sen_slope_fast(col, &inv_lag, sc);
            }
        });
    } else {
        let mut sc = SenScratch::default();
        for (col, out) in data[..total].chunks_exact(ntime).zip(slopes.iter_mut()) {
            *out = sen_slope_fast(col, &inv_lag, &mut sc);
        }
    }
    Ok(())
}

/// Compute the exact grouped Sen / Theil-Sen slope for each column of Fortran-order
/// `data(ntime, nseries)` split into `period` interleaved groups.
///
/// Columns with fewer than 2 within-group pairs (or `period <= 0`) receive `f64::NAN`.
pub fn grouped_sen_slope_batch(
    data: &[f64],
    ntime: usize,
    nseries: usize,
    period: i32,
    slopes: &mut [f64],
) -> Result<(), MannKendallError> {
    let total = validate_single_batch(data, ntime, nseries, &[slopes])?;
    if nseries == 0 {
        return Ok(());
    }
    let nslopes = compute_grouped_slope_count(ntime, period);
    if nslopes == 0 {
        slopes.fill(f64::NAN);
        return Ok(());
    }

    let max_group_size = 1 + (ntime - 1) / (period as usize);
    let inv_lag = build_inv_lag(max_group_size);
    let work_est = nseries.saturating_mul(nslopes.min(ntime * 256));

    if should_parallelize(nseries, work_est) {
        let chunk_cols = coarse_chunk_cols(nseries);
        let src = &data[..total];
        let out_chunks = DisjointChunksMut::new(slopes, chunk_cols);
        par_for_each_init(out_chunks.len(), SenScratch::default, |sc, ci| {
            let col0 = ci * chunk_cols;
            let out_chunk = out_chunks.take(ci);
            let d_chunk = &src[col0 * ntime..(col0 + out_chunk.len()) * ntime];
            for (col, out) in d_chunk.chunks_exact(ntime).zip(out_chunk.iter_mut()) {
                *out = grouped_sen_slope_series(col, period, &inv_lag, sc);
            }
        });
    } else {
        let mut sc = SenScratch::default();
        for (col, out) in data[..total].chunks_exact(ntime).zip(slopes.iter_mut()) {
            *out = grouped_sen_slope_series(col, period, &inv_lag, &mut sc);
        }
    }
    Ok(())
}

/// Compute correlated grouped Mann-Kendall `S` statistics, multivariate variances, and the
/// common Kendall tau denominator for a Fortran-order `data(ntime, nseries)` batch.
pub fn grouped_correlated_stats_batch(
    data: &[f64],
    ntime: usize,
    nseries: usize,
    period: i32,
    s_values: &mut [f64],
    var_values: &mut [f64],
) -> Result<f64, MannKendallError> {
    let total = validate_single_batch(data, ntime, nseries, &[s_values, var_values])?;
    if nseries == 0 {
        return Ok(0.0);
    }
    if period <= 0 {
        s_values.fill(0.0);
        var_values.fill(0.0);
        return Ok(0.0);
    }
    let p = period as usize;
    let ncycles = ntime / p;
    if ncycles == 0 {
        s_values.fill(0.0);
        var_values.fill(0.0);
        return Ok(0.0);
    }

    let common_denom = if ncycles > 1 {
        (p as f64) * 0.5 * ((ncycles * (ncycles - 1)) as f64)
    } else {
        0.0
    };

    let work_est = nseries.saturating_mul(ntime).saturating_mul(p);
    if should_parallelize(nseries, work_est) {
        let chunk_cols = coarse_chunk_cols(nseries);
        let src = &data[..total];
        let s_chunks = DisjointChunksMut::new(s_values, chunk_cols);
        let v_chunks = DisjointChunksMut::new(var_values, chunk_cols);
        par_for_each_init(
            s_chunks.len(),
            || GroupedCorrScratch::new(ncycles, p),
            |sc, ci| {
                let col0 = ci * chunk_cols;
                let s_chunk = s_chunks.take(ci);
                let v_chunk = v_chunks.take(ci);
                let d_chunk = &src[col0 * ntime..(col0 + s_chunk.len()) * ntime];
                for ((col, s_out), var_out) in d_chunk
                    .chunks_exact(ntime)
                    .zip(s_chunk.iter_mut())
                    .zip(v_chunk.iter_mut())
                {
                    let (s, v, _) = correlated_grouped_stats_series(col, period, sc);
                    *s_out = s;
                    *var_out = v;
                }
            },
        );
    } else {
        let mut sc = GroupedCorrScratch::new(ncycles, p);
        for ((col, s_out), var_out) in data[..total]
            .chunks_exact(ntime)
            .zip(s_values.iter_mut())
            .zip(var_values.iter_mut())
        {
            let (s, v, _) = correlated_grouped_stats_series(col, period, &mut sc);
            *s_out = s;
            *var_out = v;
        }
    }
    Ok(common_denom)
}

/// Compute partial Mann-Kendall `S`, variance, and response Kendall tau for paired
/// Fortran-order `response(ntime, nseries)` and `covariate(ntime, nseries)` batches.
pub fn partial_stats_batch(
    response: &[f64],
    covariate: &[f64],
    ntime: usize,
    nseries: usize,
    s_values: &mut [f64],
    var_values: &mut [f64],
    tau_values: &mut [f64],
) -> Result<(), MannKendallError> {
    let total = validate_paired_batch(
        response,
        covariate,
        ntime,
        nseries,
        &[s_values, var_values, tau_values],
    )?;
    if nseries == 0 {
        return Ok(());
    }
    if ntime < 3 {
        s_values.fill(0.0);
        var_values.fill(0.0);
        tau_values.fill(0.0);
        return Ok(());
    }

    let work_est = nseries
        .saturating_mul(ntime)
        .saturating_mul(ntime.max(2).ilog2() as usize);

    if should_parallelize(nseries, work_est) {
        let chunk_cols = coarse_chunk_cols(nseries);
        let rx_src = &response[..total];
        let ry_src = &covariate[..total];
        let s_chunks = DisjointChunksMut::new(s_values, chunk_cols);
        let v_chunks = DisjointChunksMut::new(var_values, chunk_cols);
        let t_chunks = DisjointChunksMut::new(tau_values, chunk_cols);
        par_for_each_init(
            s_chunks.len(),
            || PartialScratch::new(ntime),
            |sc, ci| {
                let col0 = ci * chunk_cols;
                let s_ch = s_chunks.take(ci);
                let v_ch = v_chunks.take(ci);
                let t_ch = t_chunks.take(ci);
                let span = col0 * ntime..(col0 + s_ch.len()) * ntime;
                for ((((rx, ry), s_out), var_out), tau_out) in rx_src[span.clone()]
                    .chunks_exact(ntime)
                    .zip(ry_src[span].chunks_exact(ntime))
                    .zip(s_ch.iter_mut())
                    .zip(v_ch.iter_mut())
                    .zip(t_ch.iter_mut())
                {
                    let (s, v, tau) = partial_stats_series(rx, ry, sc);
                    *s_out = s;
                    *var_out = v;
                    *tau_out = tau;
                }
            },
        );
    } else {
        let mut sc = PartialScratch::new(ntime);
        for ((((rx, ry), s_out), var_out), tau_out) in response[..total]
            .chunks_exact(ntime)
            .zip(covariate[..total].chunks_exact(ntime))
            .zip(s_values.iter_mut())
            .zip(var_values.iter_mut())
            .zip(tau_values.iter_mut())
        {
            let (s, v, tau) = partial_stats_series(rx, ry, &mut sc);
            *s_out = s;
            *var_out = v;
            *tau_out = tau;
        }
    }
    Ok(())
}

/// Compute partial Mann-Kendall `S`, variance, response Kendall tau, and exact response
/// Sen slopes for paired Fortran-order `response(ntime, nseries)` and `covariate(ntime, nseries)`.
#[allow(clippy::too_many_arguments)]
pub fn partial_stats_sen_batch(
    response: &[f64],
    covariate: &[f64],
    ntime: usize,
    nseries: usize,
    s_values: &mut [f64],
    var_values: &mut [f64],
    tau_values: &mut [f64],
    slopes: &mut [f64],
) -> Result<(), MannKendallError> {
    let total = validate_paired_batch(
        response,
        covariate,
        ntime,
        nseries,
        &[s_values, var_values, tau_values, slopes],
    )?;
    if nseries == 0 {
        return Ok(());
    }
    if ntime < 2 {
        s_values.fill(0.0);
        var_values.fill(0.0);
        tau_values.fill(0.0);
        slopes.fill(f64::NAN);
        return Ok(());
    }

    let inv_lag = build_inv_lag(ntime);
    let work_est = nseries.saturating_mul(ntime).saturating_mul(ntime.min(512)) / 2;

    let run_col = |rx: &[f64],
                   ry: &[f64],
                   s_out: &mut f64,
                   var_out: &mut f64,
                   tau_out: &mut f64,
                   slope_out: &mut f64,
                   sc: &mut PartialScratch| {
        let (s, v, tau) = partial_stats_series(rx, ry, sc);
        *s_out = s;
        *var_out = v;
        *tau_out = tau;
        *slope_out = sen_slope_fast(rx, &inv_lag, &mut sc.sen);
    };

    if should_parallelize(nseries, work_est) {
        let chunk_cols = coarse_chunk_cols(nseries);
        let rx_src = &response[..total];
        let ry_src = &covariate[..total];
        let s_chunks = DisjointChunksMut::new(s_values, chunk_cols);
        let v_chunks = DisjointChunksMut::new(var_values, chunk_cols);
        let t_chunks = DisjointChunksMut::new(tau_values, chunk_cols);
        let sl_chunks = DisjointChunksMut::new(slopes, chunk_cols);
        par_for_each_init(
            s_chunks.len(),
            || PartialScratch::new(ntime),
            |sc, ci| {
                let col0 = ci * chunk_cols;
                let s_ch = s_chunks.take(ci);
                let v_ch = v_chunks.take(ci);
                let t_ch = t_chunks.take(ci);
                let sl_ch = sl_chunks.take(ci);
                let span = col0 * ntime..(col0 + s_ch.len()) * ntime;
                for (((((rx, ry), s_out), var_out), tau_out), slope_out) in rx_src[span.clone()]
                    .chunks_exact(ntime)
                    .zip(ry_src[span].chunks_exact(ntime))
                    .zip(s_ch.iter_mut())
                    .zip(v_ch.iter_mut())
                    .zip(t_ch.iter_mut())
                    .zip(sl_ch.iter_mut())
                {
                    run_col(rx, ry, s_out, var_out, tau_out, slope_out, sc);
                }
            },
        );
    } else {
        let mut sc = PartialScratch::new(ntime);
        for (((((rx, ry), s_out), var_out), tau_out), slope_out) in response[..total]
            .chunks_exact(ntime)
            .zip(covariate[..total].chunks_exact(ntime))
            .zip(s_values.iter_mut())
            .zip(var_values.iter_mut())
            .zip(tau_values.iter_mut())
            .zip(slopes.iter_mut())
        {
            run_col(rx, ry, s_out, var_out, tau_out, slope_out, &mut sc);
        }
    }
    Ok(())
}

/// Single-pass `(S, base_var)` via merge-sort inversion count + branchless `sen_slope_fast`.
#[inline]
fn compute_s_slope_base_var(
    col: &[f64],
    inv_lag: &[f64],
    sc: &mut MkWorkScratch,
) -> (f64, f64, f64) {
    let n = col.len();
    sc.ensure_len(n);
    let (s, bv) = compute_s_and_base_var(col, &mut sc.sorted[..n], &mut sc.sort_tmp[..n]);
    let sl = sen_slope_fast(col, inv_lag, &mut sc.sen);
    (s, sl, bv)
}

#[allow(clippy::too_many_arguments)]
fn run_score_var_sen_with_var<F>(
    data: &[f64],
    ntime: usize,
    nseries: usize,
    var_under_2: f64,
    s_values: &mut [f64],
    var_values: &mut [f64],
    slopes: &mut [f64],
    var_fn: F,
) -> Result<(), MannKendallError>
where
    F: Fn(&[f64], f64, f64, &mut MkWorkScratch) -> f64 + Sync,
{
    let total = validate_single_batch(data, ntime, nseries, &[s_values, var_values, slopes])?;
    if nseries == 0 {
        return Ok(());
    }
    if ntime < 2 {
        s_values.fill(0.0);
        var_values.fill(var_under_2);
        slopes.fill(f64::NAN);
        return Ok(());
    }

    let inv_lag = build_inv_lag(ntime);
    let work_est = nseries.saturating_mul(ntime).saturating_mul(ntime.min(512)) / 2;

    if should_parallelize(nseries, work_est) {
        let chunk_cols = coarse_chunk_cols(nseries);
        let src = &data[..total];
        let s_chunks = DisjointChunksMut::new(s_values, chunk_cols);
        let v_chunks = DisjointChunksMut::new(var_values, chunk_cols);
        let sl_chunks = DisjointChunksMut::new(slopes, chunk_cols);
        par_for_each_init(
            s_chunks.len(),
            || MkWorkScratch::new(ntime),
            |sc, ci| {
                let col0 = ci * chunk_cols;
                let s_ch = s_chunks.take(ci);
                let v_ch = v_chunks.take(ci);
                let sl_ch = sl_chunks.take(ci);
                let d_ch = &src[col0 * ntime..(col0 + s_ch.len()) * ntime];
                for (((col, s_out), var_out), slope_out) in d_ch
                    .chunks_exact(ntime)
                    .zip(s_ch.iter_mut())
                    .zip(v_ch.iter_mut())
                    .zip(sl_ch.iter_mut())
                {
                    let (s, slope, base_var) = compute_s_slope_base_var(col, &inv_lag, sc);
                    *s_out = s;
                    *slope_out = slope;
                    *var_out = var_fn(col, base_var, slope, sc);
                }
            },
        );
    } else {
        let mut sc = MkWorkScratch::new(ntime);
        for (((col, s_out), var_out), slope_out) in data[..total]
            .chunks_exact(ntime)
            .zip(s_values.iter_mut())
            .zip(var_values.iter_mut())
            .zip(slopes.iter_mut())
        {
            let (s, slope, base_var) = compute_s_slope_base_var(col, &inv_lag, &mut sc);
            *s_out = s;
            *slope_out = slope;
            *var_out = var_fn(col, base_var, slope, &mut sc);
        }
    }
    Ok(())
}

/// Compute Mann-Kendall `S`, variance, and exact Sen slope in one pass for a Fortran-order
/// `data(ntime, nseries)` batch.
pub fn mk_score_var_sen_batch(
    data: &[f64],
    ntime: usize,
    nseries: usize,
    modified: bool,
    s_values: &mut [f64],
    var_values: &mut [f64],
    slopes: &mut [f64],
) -> Result<(), MannKendallError> {
    run_score_var_sen_with_var(
        data,
        ntime,
        nseries,
        0.0,
        s_values,
        var_values,
        slopes,
        |col, base_var, slope, sc| {
            if modified {
                modified_variance_with_slope_lag(
                    col,
                    base_var,
                    slope,
                    (ntime - 1) as i32,
                    &mut sc.centered,
                    &mut sc.detrended,
                    &mut sc.acov,
                    &mut sc.fft,
                )
            } else {
                base_var
            }
        },
    )
}

/// Compute lag-limited Yue-Wang Mann-Kendall `S`, modified variance, and exact Sen slope
/// for a Fortran-order `data(ntime, nseries)` batch.
pub fn mk_yue_wang_score_var_sen_batch(
    data: &[f64],
    ntime: usize,
    nseries: usize,
    lag: i32,
    s_values: &mut [f64],
    var_values: &mut [f64],
    slopes: &mut [f64],
) -> Result<(), MannKendallError> {
    run_score_var_sen_with_var(
        data,
        ntime,
        nseries,
        if lag <= 0 { 0.0 } else { f64::NAN },
        s_values,
        var_values,
        slopes,
        |col, base_var, slope, sc| {
            modified_variance_with_slope_lag(
                col,
                base_var,
                slope,
                lag,
                &mut sc.centered,
                &mut sc.detrended,
                &mut sc.acov,
                &mut sc.fft,
            )
        },
    )
}

/// Compute Hamed-Rao Mann-Kendall `S`, rank-autocorrelation modified variance, and exact Sen
/// slope for a Fortran-order `data(ntime, nseries)` batch.
#[allow(clippy::too_many_arguments)]
pub fn mk_hamed_rao_score_var_sen_batch(
    data: &[f64],
    ntime: usize,
    nseries: usize,
    interval: f64,
    lag: i32,
    s_values: &mut [f64],
    var_values: &mut [f64],
    slopes: &mut [f64],
) -> Result<(), MannKendallError> {
    run_score_var_sen_with_var(
        data,
        ntime,
        nseries,
        0.0,
        s_values,
        var_values,
        slopes,
        |col, base_var, slope, sc| {
            hamed_rao_variance_with_slope_lag(
                col,
                base_var,
                slope,
                interval,
                lag,
                &mut sc.indices,
                &mut sc.ranks,
                &mut sc.centered,
                &mut sc.acov,
                &mut sc.fft,
            )
        },
    )
}

// ============================================================================
// Tiled L1 Gathering & Fused v2 Batch Kernels
// ============================================================================

#[inline]
fn effective_tile_cols(span: usize) -> usize {
    if span > 4096 {
        4
    } else if span > 1024 {
        8
    } else {
        TILE_COLS
    }
}

fn gather_tile_2d(mat: &Matrix2D<'_>, c0: usize, c1: usize, buf: &mut Vec<f64>) {
    let ntime = mat.ntime;
    let width = c1 - c0;
    let needed = width * ntime;
    if buf.len() < needed {
        buf.resize(needed, 0.0);
    }
    if mat.col_stride == 1 {
        let base_off = mat.offset as isize + c0 as isize;
        match mat.data {
            FloatSlice::F64(s) => {
                for t in 0..ntime {
                    let row_start = (base_off + (t as isize) * mat.row_stride) as usize;
                    let row = &s[row_start..row_start + width];
                    for c in 0..width {
                        buf[c * ntime + t] = row[c];
                    }
                }
            }
            FloatSlice::F32(s) => {
                for t in 0..ntime {
                    let row_start = (base_off + (t as isize) * mat.row_stride) as usize;
                    let row = &s[row_start..row_start + width];
                    for c in 0..width {
                        buf[c * ntime + t] = row[c] as f64;
                    }
                }
            }
        }
    } else {
        for c in 0..width {
            let dst = &mut buf[c * ntime..(c + 1) * ntime];
            for (t, slot) in dst.iter_mut().enumerate() {
                *slot = mat.read(t, c0 + c);
            }
        }
    }
}

fn gather_tile_3d_interleaved(tensor: &Tensor3D<'_>, c0: usize, c1: usize, buf: &mut Vec<f64>) {
    let ntime = tensor.ntime;
    let ngroups = tensor.ngroups;
    let width = c1 - c0;
    let stride_s = ntime * ngroups;
    let needed = width * stride_s;
    if buf.len() < needed {
        buf.resize(needed, 0.0);
    }
    if tensor.series_stride == 1 {
        let base_off = tensor.offset as isize + c0 as isize;
        match tensor.data {
            FloatSlice::F64(s) => {
                for t in 0..ntime {
                    for g in 0..ngroups {
                        let start = (base_off
                            + (t as isize) * tensor.time_stride
                            + (g as isize) * tensor.group_stride)
                            as usize;
                        let row = &s[start..start + width];
                        let out_idx = t * ngroups + g;
                        for c in 0..width {
                            buf[c * stride_s + out_idx] = row[c];
                        }
                    }
                }
            }
            FloatSlice::F32(s) => {
                for t in 0..ntime {
                    for g in 0..ngroups {
                        let start = (base_off
                            + (t as isize) * tensor.time_stride
                            + (g as isize) * tensor.group_stride)
                            as usize;
                        let row = &s[start..start + width];
                        let out_idx = t * ngroups + g;
                        for c in 0..width {
                            buf[c * stride_s + out_idx] = row[c] as f64;
                        }
                    }
                }
            }
        }
    } else {
        for c in 0..width {
            let dst = &mut buf[c * stride_s..(c + 1) * stride_s];
            for t in 0..ntime {
                for g in 0..ngroups {
                    dst[t * ngroups + g] = tensor.read(t, g, c0 + c);
                }
            }
        }
    }
}

pub(super) struct MkV2Scratch {
    pub(super) mk: MkWorkScratch,
    pub(super) grouped_corr: GroupedCorrScratch,
    tile_buf: Vec<f64>,
    clean_y: Vec<f64>,
    pub(super) clean_idx: Vec<f64>,
    pub(super) season_y: Vec<f64>,
    pub(super) season_t: Vec<f64>,
    pub(super) season_offsets: Vec<usize>,
    pub(super) slopes_tmp: Vec<f64>,
    pub(super) ws: Vec<f64>,
}

impl MkV2Scratch {
    pub(super) fn new(ntime: usize, period: usize) -> Self {
        let p = period.max(1);
        let ncycles = (ntime / p).max(1);
        Self {
            mk: MkWorkScratch::new(ntime),
            grouped_corr: GroupedCorrScratch::new(ncycles, p),
            tile_buf: Vec::new(),
            clean_y: Vec::with_capacity(ntime),
            clean_idx: Vec::with_capacity(ntime),
            season_y: Vec::with_capacity(ntime),
            season_t: Vec::with_capacity(ntime),
            season_offsets: Vec::with_capacity(p + 1),
            slopes_tmp: Vec::new(),
            ws: vec![0.0; ntime],
        }
    }
}

#[inline]
fn resolve_lag_limit(
    n_valid: usize,
    lag: i32,
    is_clean: bool,
) -> Result<Option<i32>, MannKendallError> {
    if lag == -1 {
        Ok(Some((n_valid.saturating_sub(1)) as i32))
    } else if lag < -1 {
        Ok(Some(0))
    } else if (lag as usize) >= n_valid {
        if is_clean {
            Err(MannKendallError::LagOutOfBounds)
        } else {
            Ok(None)
        }
    } else {
        Ok(Some(lag))
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_mk_v2_series(
    raw_col: &[f64],
    test_kind: i32,
    method_kind: i32,
    z_crit: f64,
    period: usize,
    lag: i32,
    inv_lag: &[f64],
    sc: &mut MkV2Scratch,
) -> Result<(f64, bool, f64, f64, f64, f64), MannKendallError> {
    let ntime = raw_col.len();
    sc.clean_y.clear();
    sc.clean_idx.clear();
    for (t, &v) in raw_col.iter().enumerate() {
        if v.is_finite() {
            sc.clean_y.push(v);
            sc.clean_idx.push(t as f64);
        }
    }
    let n_valid = sc.clean_y.len();
    if n_valid < 3 {
        return Ok((f64::NAN, false, f64::NAN, f64::NAN, f64::NAN, f64::NAN));
    }
    let is_clean = n_valid == ntime;
    let y: &[f64] = if is_clean { raw_col } else { &sc.clean_y };
    let n = y.len();

    match test_kind {
        0..=4 => {
            sc.mk.ensure_len(n);
            let (slope, std_error) = if method_kind == 0 {
                let sl = sen_slope_fast(y, inv_lag, &mut sc.mk.sen);
                let se = theil_std_error_uniform_x(y, sl, &mut sc.ws[..n], &mut sc.slopes_tmp);
                (sl, se)
            } else {
                let (sl, _, se) = linregress_uniform_x(y, 1.0, 1.0);
                (sl, se)
            };

            let (s, var_s, stat_n) = match test_kind {
                0 => {
                    let (s, bv) =
                        compute_s_and_base_var(y, &mut sc.mk.sorted[..n], &mut sc.mk.sort_tmp[..n]);
                    (s, bv, n)
                }
                1 => {
                    let Some(eff_lag) = resolve_lag_limit(n, lag, is_clean)? else {
                        return Ok((f64::NAN, false, f64::NAN, f64::NAN, f64::NAN, f64::NAN));
                    };
                    let (s, bv) =
                        compute_s_and_base_var(y, &mut sc.mk.sorted[..n], &mut sc.mk.sort_tmp[..n]);
                    let corr_slope = if method_kind == 0 {
                        slope
                    } else {
                        sen_slope_fast(y, inv_lag, &mut sc.mk.sen)
                    };
                    let var_mod = modified_variance_with_slope_lag(
                        y,
                        bv,
                        corr_slope,
                        eff_lag,
                        &mut sc.mk.centered[..n],
                        &mut sc.mk.detrended[..n],
                        &mut sc.mk.acov,
                        &mut sc.mk.fft,
                    );
                    (s, var_mod, n)
                }
                2 => {
                    let Some(eff_lag) = resolve_lag_limit(n, lag, is_clean)? else {
                        return Ok((f64::NAN, false, f64::NAN, f64::NAN, f64::NAN, f64::NAN));
                    };
                    let (s, bv) =
                        compute_s_and_base_var(y, &mut sc.mk.sorted[..n], &mut sc.mk.sort_tmp[..n]);
                    let corr_slope = if method_kind == 0 {
                        slope
                    } else {
                        sen_slope_fast(y, inv_lag, &mut sc.mk.sen)
                    };
                    let interval = z_crit / (n as f64).sqrt();
                    let var_hr = hamed_rao_variance_with_slope_lag(
                        y,
                        bv,
                        corr_slope,
                        interval,
                        eff_lag,
                        &mut sc.mk.indices[..n],
                        &mut sc.mk.ranks[..n],
                        &mut sc.mk.centered[..n],
                        &mut sc.mk.acov,
                        &mut sc.mk.fft,
                    );
                    (s, var_hr, n)
                }
                3 => {
                    let (s, v) = pre_whiten_stats_series(y, &mut sc.mk);
                    (s, v, n - 1)
                }
                4 => {
                    let (s, v) = trend_free_pre_whiten_stats_series(y, slope, &mut sc.mk);
                    (s, v, n - 1)
                }
                _ => unreachable!(),
            };

            let z = z_from_s_var(s, var_s, true);
            let p = normal_two_tailed_p(z);
            let h = z.abs() > z_crit;
            let tau = s / (0.5 * (stat_n as f64) * ((stat_n - 1) as f64));
            Ok((slope, h, p, z, tau, std_error))
        }
        5 => {
            let clean_y = std::mem::take(&mut sc.clean_y);
            let res = eval_seasonal_v2_series(
                raw_col,
                &clean_y,
                is_clean,
                method_kind,
                z_crit,
                period,
                inv_lag,
                sc,
            );
            sc.clean_y = clean_y;
            Ok(res)
        }
        6 => {
            if is_clean {
                Ok(eval_correlated_seasonal_v2_series(
                    raw_col,
                    true,
                    method_kind,
                    z_crit,
                    period,
                    inv_lag,
                    sc,
                ))
            } else {
                let clean_y = std::mem::take(&mut sc.clean_y);
                let res = eval_correlated_seasonal_v2_series(
                    &clean_y,
                    false,
                    method_kind,
                    z_crit,
                    period,
                    inv_lag,
                    sc,
                );
                sc.clean_y = clean_y;
                Ok(res)
            }
        }
        _ => Err(MannKendallError::InvalidTestKind),
    }
}

/// Fused zero-copy v2 Mann-Kendall batch kernel for all 7 non-grouped test families.
///
/// Supports `f64`/`f32` inputs in C-order, Fortran-order, or arbitrary strided 2D `(ntime, nseries)`
/// layouts, performing L1 column tiling, in-kernel NaN compression, pure-Rust radix-2 FFT
/// autocorrelation, and full-precision Cody `erfc` p-values without intermediate Python copies.
///
/// `test_kind` mapping:
/// - `0`: `original`
/// - `1`: `yue_wang`
/// - `2`: `hamed_rao`
/// - `3`: `pre_whitening`
/// - `4`: `trend_free_pre_whitening`
/// - `5`: `seasonal`
/// - `6`: `correlated_seasonal`
///
/// `method_kind`: `0` (`theilslopes`) or `1` (`linregress`).
/// `lag`: `-1` selects all available lags (`n_valid - 1`), `>= 0` sets explicit max lag.
pub fn mk_batch_v2(
    data: Matrix2D<'_>,
    test_kind: i32,
    method_kind: i32,
    z_crit: f64,
    period: i32,
    lag: i32,
    out: MkBatchOutput<'_>,
) -> Result<(), MannKendallError> {
    if !(0..=6).contains(&test_kind) {
        return Err(MannKendallError::InvalidTestKind);
    }
    if method_kind != 0 && method_kind != 1 {
        return Err(MannKendallError::InvalidMethodKind);
    }
    if (test_kind == 5 || test_kind == 6) && period <= 0 {
        return Err(MannKendallError::InvalidPeriod);
    }
    data.validate()?;
    let ntime = data.ntime;
    let nseries = data.nseries;
    if out.trend.len() != nseries
        || out.h.len() != nseries
        || out.p.len() != nseries
        || out.z.len() != nseries
        || out.tau.len() != nseries
        || out.std_error.len() != nseries
    {
        return Err(MannKendallError::OutputLengthMismatch);
    }
    if nseries == 0 {
        return Ok(());
    }
    if ntime < 3 {
        out.trend.fill(f64::NAN);
        out.h.fill(false);
        out.p.fill(f64::NAN);
        out.z.fill(f64::NAN);
        out.tau.fill(f64::NAN);
        out.std_error.fill(f64::NAN);
        return Ok(());
    }

    let eff_period = if test_kind == 5 || test_kind == 6 {
        period as usize
    } else {
        1
    };
    let max_inv_len = if test_kind == 5 || test_kind == 6 {
        1 + (ntime - 1) / eff_period
    } else {
        ntime
    };
    let inv_lag = build_inv_lag(max_inv_len);

    let tile_cols = effective_tile_cols(ntime);
    let work_est = mk_v2_work_estimate(ntime, nseries, test_kind, method_kind);

    let process_tile = |c0: usize,
                        tr: &mut [f64],
                        hh: &mut [bool],
                        pp: &mut [f64],
                        zz: &mut [f64],
                        tt: &mut [f64],
                        se: &mut [f64],
                        sc: &mut MkV2Scratch|
     -> Result<(), MannKendallError> {
        let width = tr.len();
        if data.f64_col_direct(c0).is_some() {
            for c in 0..width {
                if let Some(col) = data.f64_col_direct(c0 + c) {
                    let (sl, h_v, p_v, z_v, t_v, se_v) = eval_mk_v2_series(
                        col,
                        test_kind,
                        method_kind,
                        z_crit,
                        eff_period,
                        lag,
                        &inv_lag,
                        sc,
                    )?;
                    tr[c] = sl;
                    hh[c] = h_v;
                    pp[c] = p_v;
                    zz[c] = z_v;
                    tt[c] = t_v;
                    se[c] = se_v;
                }
            }
        } else {
            gather_tile_2d(&data, c0, c0 + width, &mut sc.tile_buf);
            let tile_buf = std::mem::take(&mut sc.tile_buf);
            for c in 0..width {
                let col = &tile_buf[c * ntime..(c + 1) * ntime];
                let res = eval_mk_v2_series(
                    col,
                    test_kind,
                    method_kind,
                    z_crit,
                    eff_period,
                    lag,
                    &inv_lag,
                    sc,
                );
                match res {
                    Ok((sl, h_v, p_v, z_v, t_v, se_v)) => {
                        tr[c] = sl;
                        hh[c] = h_v;
                        pp[c] = p_v;
                        zz[c] = z_v;
                        tt[c] = t_v;
                        se[c] = se_v;
                    }
                    Err(e) => {
                        sc.tile_buf = tile_buf;
                        return Err(e);
                    }
                }
            }
            sc.tile_buf = tile_buf;
        }
        Ok(())
    };

    if should_parallelize(nseries, work_est) {
        let par_cols = coarse_chunk_cols(nseries).max(tile_cols);
        let tr_c = DisjointChunksMut::new(out.trend, par_cols);
        let hh_c = DisjointChunksMut::new(out.h, par_cols);
        let pp_c = DisjointChunksMut::new(out.p, par_cols);
        let zz_c = DisjointChunksMut::new(out.z, par_cols);
        let tt_c = DisjointChunksMut::new(out.tau, par_cols);
        let se_c = DisjointChunksMut::new(out.std_error, par_cols);
        par_try_for_each_init(
            tr_c.len(),
            || MkV2Scratch::new(ntime, eff_period),
            |sc, chunk_idx| {
                let tr = tr_c.take(chunk_idx);
                let hh = hh_c.take(chunk_idx);
                let pp = pp_c.take(chunk_idx);
                let zz = zz_c.take(chunk_idx);
                let tt = tt_c.take(chunk_idx);
                let se = se_c.take(chunk_idx);
                let base = chunk_idx * par_cols;
                let mut off = 0usize;
                while off < tr.len() {
                    let end = (off + tile_cols).min(tr.len());
                    process_tile(
                        base + off,
                        &mut tr[off..end],
                        &mut hh[off..end],
                        &mut pp[off..end],
                        &mut zz[off..end],
                        &mut tt[off..end],
                        &mut se[off..end],
                        sc,
                    )?;
                    off = end;
                }
                Ok(())
            },
        )?;
    } else {
        let mut sc = MkV2Scratch::new(ntime, eff_period);
        let mut off = 0usize;
        while off < nseries {
            let end = (off + tile_cols).min(nseries);
            process_tile(
                off,
                &mut out.trend[off..end],
                &mut out.h[off..end],
                &mut out.p[off..end],
                &mut out.z[off..end],
                &mut out.tau[off..end],
                &mut out.std_error[off..end],
                &mut sc,
            )?;
            off = end;
        }
    }

    Ok(())
}

/// Fused zero-copy v2 grouped Mann-Kendall batch kernel for 3D `(ntime, ngroups, nseries)` inputs.
///
/// `test_kind`: `0` (`multivariate` / `regional`), `1` (`correlated_multivariate`).
/// `method_kind`: `0` (`theilslopes`) or `1` (`linregress`).
pub fn mk_grouped_batch_v2(
    data: Tensor3D<'_>,
    test_kind: i32,
    method_kind: i32,
    z_crit: f64,
    out: MkBatchOutput<'_>,
) -> Result<(), MannKendallError> {
    if test_kind != 0 && test_kind != 1 {
        return Err(MannKendallError::InvalidTestKind);
    }
    if method_kind != 0 && method_kind != 1 {
        return Err(MannKendallError::InvalidMethodKind);
    }
    data.validate()?;
    let ntime = data.ntime;
    let ngroups = data.ngroups;
    let nseries = data.nseries;
    if out.trend.len() != nseries
        || out.h.len() != nseries
        || out.p.len() != nseries
        || out.z.len() != nseries
        || out.tau.len() != nseries
        || out.std_error.len() != nseries
    {
        return Err(MannKendallError::OutputLengthMismatch);
    }
    if nseries == 0 {
        return Ok(());
    }
    let total_per_series = checked_matrix_len(ntime, ngroups)?;
    if total_per_series < 3 {
        out.trend.fill(f64::NAN);
        out.h.fill(false);
        out.p.fill(f64::NAN);
        out.z.fill(f64::NAN);
        out.tau.fill(f64::NAN);
        out.std_error.fill(f64::NAN);
        return Ok(());
    }

    let inv_lag = build_inv_lag(ntime);
    let tile_cols = effective_tile_cols(total_per_series);
    let work_est = mk_grouped_v2_work_estimate(ntime, ngroups, nseries, test_kind, method_kind);

    let process_tile = |c0: usize,
                        tr: &mut [f64],
                        hh: &mut [bool],
                        pp: &mut [f64],
                        zz: &mut [f64],
                        tt: &mut [f64],
                        se: &mut [f64],
                        sc: &mut GroupedV2Scratch| {
        let width = tr.len();
        gather_tile_3d_interleaved(&data, c0, c0 + width, &mut sc.tile_buf);
        let tile_buf = std::mem::take(&mut sc.tile_buf);
        for c in 0..width {
            let interleaved = &tile_buf[c * total_per_series..(c + 1) * total_per_series];
            let (sl, h_v, p_v, z_v, t_v, se_v) = eval_grouped_v2_series(
                interleaved,
                ntime,
                ngroups,
                test_kind,
                method_kind,
                z_crit,
                &inv_lag,
                sc,
            );
            tr[c] = sl;
            hh[c] = h_v;
            pp[c] = p_v;
            zz[c] = z_v;
            tt[c] = t_v;
            se[c] = se_v;
        }
        sc.tile_buf = tile_buf;
    };

    if should_parallelize(nseries, work_est) {
        let par_cols = coarse_chunk_cols(nseries).max(tile_cols);
        let tr_c = DisjointChunksMut::new(out.trend, par_cols);
        let hh_c = DisjointChunksMut::new(out.h, par_cols);
        let pp_c = DisjointChunksMut::new(out.p, par_cols);
        let zz_c = DisjointChunksMut::new(out.z, par_cols);
        let tt_c = DisjointChunksMut::new(out.tau, par_cols);
        let se_c = DisjointChunksMut::new(out.std_error, par_cols);
        par_for_each_init(
            tr_c.len(),
            || GroupedV2Scratch::new(ntime, ngroups),
            |sc, chunk_idx| {
                let tr = tr_c.take(chunk_idx);
                let hh = hh_c.take(chunk_idx);
                let pp = pp_c.take(chunk_idx);
                let zz = zz_c.take(chunk_idx);
                let tt = tt_c.take(chunk_idx);
                let se = se_c.take(chunk_idx);
                let base = chunk_idx * par_cols;
                let mut off = 0usize;
                while off < tr.len() {
                    let end = (off + tile_cols).min(tr.len());
                    process_tile(
                        base + off,
                        &mut tr[off..end],
                        &mut hh[off..end],
                        &mut pp[off..end],
                        &mut zz[off..end],
                        &mut tt[off..end],
                        &mut se[off..end],
                        sc,
                    );
                    off = end;
                }
            },
        );
    } else {
        let mut sc = GroupedV2Scratch::new(ntime, ngroups);
        let mut off = 0usize;
        while off < nseries {
            let end = (off + tile_cols).min(nseries);
            process_tile(
                off,
                &mut out.trend[off..end],
                &mut out.h[off..end],
                &mut out.p[off..end],
                &mut out.z[off..end],
                &mut out.tau[off..end],
                &mut out.std_error[off..end],
                &mut sc,
            );
            off = end;
        }
    }

    Ok(())
}

/// Fused zero-copy v2 partial Mann-Kendall batch kernel supporting 1D shared or 2D paired covariates.
///
/// `method_kind`: `0` (`theilslopes`) or `1` (`linregress`).
pub fn mk_partial_batch_v2(
    response: Matrix2D<'_>,
    covariate: CovariateInput<'_>,
    method_kind: i32,
    z_crit: f64,
    out: PartialBatchOutput<'_>,
) -> Result<(), MannKendallError> {
    if method_kind != 0 && method_kind != 1 {
        return Err(MannKendallError::InvalidMethodKind);
    }
    response.validate()?;
    let ntime = response.ntime;
    let nseries = response.nseries;

    match covariate {
        CovariateInput::Shared1D(s1) => {
            s1.validate()?;
            if s1.len != ntime {
                return Err(MannKendallError::CovariateShapeMismatch);
            }
        }
        CovariateInput::Paired2D(m2) => {
            m2.validate()?;
            if m2.ntime != ntime || m2.nseries != nseries {
                return Err(MannKendallError::CovariateShapeMismatch);
            }
        }
    }

    if out.trend.len() != nseries
        || out.h.len() != nseries
        || out.p.len() != nseries
        || out.z.len() != nseries
        || out.tau.len() != nseries
        || out.s.len() != nseries
        || out.var_s.len() != nseries
        || out.intercept.len() != nseries
        || out.std_error.len() != nseries
        || out.n.len() != nseries
        || out.n_dropped.len() != nseries
    {
        return Err(MannKendallError::OutputLengthMismatch);
    }

    if nseries == 0 {
        return Ok(());
    }
    if ntime < 3 {
        out.trend.fill(f64::NAN);
        out.h.fill(false);
        out.p.fill(f64::NAN);
        out.z.fill(f64::NAN);
        out.tau.fill(f64::NAN);
        out.s.fill(f64::NAN);
        out.var_s.fill(f64::NAN);
        out.intercept.fill(f64::NAN);
        out.std_error.fill(f64::NAN);
        // Compute exact joint-valid count even when ntime < 3.
        for c in 0..nseries {
            let mut n_val = 0usize;
            for t in 0..ntime {
                let vx = response.read(t, c);
                let vy = match covariate {
                    CovariateInput::Shared1D(s1) => s1.read(t),
                    CovariateInput::Paired2D(m2) => m2.read(t, c),
                };
                if vx.is_finite() && vy.is_finite() {
                    n_val += 1;
                }
            }
            out.n[c] = n_val as f64;
            out.n_dropped[c] = (ntime - n_val) as f64;
        }
        return Ok(());
    }

    let pre_cov: Option<PrecomputedCovStats> = match covariate {
        CovariateInput::Shared1D(s1) => {
            let mut y = Vec::with_capacity(ntime);
            for t in 0..ntime {
                y.push(s1.read(t));
            }
            if y.iter().all(|v| v.is_finite()) {
                let mut indices = vec![0usize; ntime];
                let mut idx_tmp = vec![0usize; ntime];
                let mut rank_y = vec![0.0_f64; ntime];
                let (y_score, _) =
                    compute_s_ranks_and_ties(&y, &mut indices, &mut idx_tmp, &mut rank_y);
                Some(PrecomputedCovStats { y, y_score, rank_y })
            } else {
                Some(PrecomputedCovStats {
                    y,
                    y_score: 0.0,
                    rank_y: Vec::new(),
                })
            }
        }
        CovariateInput::Paired2D(_) => None,
    };
    let pre_cov_clean = pre_cov.as_ref().filter(|pc| !pc.rank_y.is_empty());

    let inv_lag = build_inv_lag(ntime);
    let tile_cols = effective_tile_cols(ntime);
    let work_est = mk_partial_v2_work_estimate(ntime, nseries, method_kind);

    let process_tile = |c0: usize,
                        tr: &mut [f64],
                        hh: &mut [bool],
                        pp: &mut [f64],
                        zz: &mut [f64],
                        tt: &mut [f64],
                        ss: &mut [f64],
                        vv: &mut [f64],
                        ii: &mut [f64],
                        se: &mut [f64],
                        nn: &mut [f64],
                        nd: &mut [f64],
                        sc: &mut PartialV2Scratch| {
        let width = tr.len();
        let rx_direct = response.f64_col_direct(c0).is_some();
        if !rx_direct {
            gather_tile_2d(&response, c0, c0 + width, &mut sc.tile_resp);
        }
        let cov_mat = match covariate {
            CovariateInput::Paired2D(m2) => {
                if m2.f64_col_direct(c0).is_none() {
                    gather_tile_2d(&m2, c0, c0 + width, &mut sc.tile_cov);
                }
                Some(m2)
            }
            CovariateInput::Shared1D(_) => None,
        };

        let tile_resp = std::mem::take(&mut sc.tile_resp);
        let tile_cov = std::mem::take(&mut sc.tile_cov);

        for c in 0..width {
            let rx: &[f64] = if rx_direct {
                if let Some(col) = response.f64_col_direct(c0 + c) {
                    col
                } else {
                    &tile_resp[c * ntime..(c + 1) * ntime]
                }
            } else {
                &tile_resp[c * ntime..(c + 1) * ntime]
            };
            let ry: &[f64] = if let Some(pc) = &pre_cov {
                &pc.y
            } else if let Some(m2) = cov_mat {
                if let Some(col) = m2.f64_col_direct(c0 + c) {
                    col
                } else {
                    &tile_cov[c * ntime..(c + 1) * ntime]
                }
            } else {
                &[]
            };
            let (tr_v, h_v, p_v, z_v, t_v, s_v, v_v, i_v, se_v, n_v, nd_v) =
                eval_partial_v2_series(rx, ry, pre_cov_clean, method_kind, z_crit, &inv_lag, sc);
            tr[c] = tr_v;
            hh[c] = h_v;
            pp[c] = p_v;
            zz[c] = z_v;
            tt[c] = t_v;
            ss[c] = s_v;
            vv[c] = v_v;
            ii[c] = i_v;
            se[c] = se_v;
            nn[c] = n_v;
            nd[c] = nd_v;
        }

        sc.tile_resp = tile_resp;
        sc.tile_cov = tile_cov;
    };

    if should_parallelize(nseries, work_est) {
        let par_cols = coarse_chunk_cols(nseries).max(tile_cols);
        let tr_c = DisjointChunksMut::new(out.trend, par_cols);
        let hh_c = DisjointChunksMut::new(out.h, par_cols);
        let pp_c = DisjointChunksMut::new(out.p, par_cols);
        let zz_c = DisjointChunksMut::new(out.z, par_cols);
        let tt_c = DisjointChunksMut::new(out.tau, par_cols);
        let ss_c = DisjointChunksMut::new(out.s, par_cols);
        let vv_c = DisjointChunksMut::new(out.var_s, par_cols);
        let ii_c = DisjointChunksMut::new(out.intercept, par_cols);
        let se_c = DisjointChunksMut::new(out.std_error, par_cols);
        let nn_c = DisjointChunksMut::new(out.n, par_cols);
        let nd_c = DisjointChunksMut::new(out.n_dropped, par_cols);
        par_for_each_init(
            tr_c.len(),
            || PartialV2Scratch::new(ntime),
            |sc, chunk_idx| {
                let tr = tr_c.take(chunk_idx);
                let hh = hh_c.take(chunk_idx);
                let pp = pp_c.take(chunk_idx);
                let zz = zz_c.take(chunk_idx);
                let tt = tt_c.take(chunk_idx);
                let ss = ss_c.take(chunk_idx);
                let vv = vv_c.take(chunk_idx);
                let ii = ii_c.take(chunk_idx);
                let se = se_c.take(chunk_idx);
                let nn = nn_c.take(chunk_idx);
                let nd = nd_c.take(chunk_idx);
                let base = chunk_idx * par_cols;
                let mut off = 0usize;
                while off < tr.len() {
                    let end = (off + tile_cols).min(tr.len());
                    process_tile(
                        base + off,
                        &mut tr[off..end],
                        &mut hh[off..end],
                        &mut pp[off..end],
                        &mut zz[off..end],
                        &mut tt[off..end],
                        &mut ss[off..end],
                        &mut vv[off..end],
                        &mut ii[off..end],
                        &mut se[off..end],
                        &mut nn[off..end],
                        &mut nd[off..end],
                        sc,
                    );
                    off = end;
                }
            },
        );
    } else {
        let mut sc = PartialV2Scratch::new(ntime);
        let mut off = 0usize;
        while off < nseries {
            let end = (off + tile_cols).min(nseries);
            process_tile(
                off,
                &mut out.trend[off..end],
                &mut out.h[off..end],
                &mut out.p[off..end],
                &mut out.z[off..end],
                &mut out.tau[off..end],
                &mut out.s[off..end],
                &mut out.var_s[off..end],
                &mut out.intercept[off..end],
                &mut out.std_error[off..end],
                &mut out.n[off..end],
                &mut out.n_dropped[off..end],
                &mut sc,
            );
            off = end;
        }
    }

    Ok(())
}
