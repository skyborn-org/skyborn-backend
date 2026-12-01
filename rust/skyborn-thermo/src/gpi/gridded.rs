use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicI32, Ordering};

use rayon::prelude::*;
use skyborn_core::PAR_WORK_THRESHOLD;

use super::pcmin::{calculate_pi_core_from_scratch, PiScratch};
use super::{
    PiDiagnosticsResult, CKCD_SOLVER, GPI_WORK_FACTOR, KG_TO_G, K_TO_C, PA_TO_MB, UNDEF,
};

const COL_BLOCK: usize = 64;

/// Container for the five optional 2D/3D diagnostic output buffers.
struct DiagOutSlices<'a> {
    outflow_temp: &'a mut [MaybeUninit<f32>],
    outflow_level: &'a mut [MaybeUninit<f32>],
    lnpi: &'a mut [MaybeUninit<f32>],
    lneff: &'a mut [MaybeUninit<f32>],
    lndiseq: &'a mut [MaybeUninit<f32>],
}

#[inline]
fn is_missing_f32(val: f32) -> bool {
    val == UNDEF || val.is_nan()
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn write_undef_point(
    idx: usize,
    min_pressure: &mut [MaybeUninit<f32>],
    max_wind: &mut [MaybeUninit<f32>],
    diag: Option<&mut DiagOutSlices<'_>>,
) {
    min_pressure[idx].write(UNDEF);
    max_wind[idx].write(UNDEF);
    if let Some(d) = diag {
        d.outflow_temp[idx].write(UNDEF);
        d.outflow_level[idx].write(UNDEF);
        d.lnpi[idx].write(UNDEF);
        d.lneff[idx].write(UNDEF);
        d.lndiseq[idx].write(UNDEF);
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_point_3d(
    sst: f32,
    psl: f32,
    pressure_levels: &[f32],
    temp_col: &[f32],
    mixr_col: &[f32],
    num_levels: usize,
    has_missing: bool,
    outflow_source_flag: i32,
    ckcd_value: f32,
    scratch: &mut PiScratch,
) -> Option<PiDiagnosticsResult> {
    if has_missing && (is_missing_f32(sst) || is_missing_f32(psl)) {
        return None;
    }
    let psl_mb = psl * PA_TO_MB;
    let sst_celsius = sst + K_TO_C;
    if sst_celsius <= 5.0_f32 || (has_missing && sst_celsius.is_nan()) {
        return None;
    }

    let valid_start = if has_missing {
        let mut start = num_levels;
        for k in 0..num_levels {
            let t = temp_col[k];
            let q = mixr_col[k];
            if !is_missing_f32(t) && !is_missing_f32(q) {
                if k < start {
                    start = k;
                }
                scratch.temp_celsius[k] = t + K_TO_C;
                scratch.mixing_ratio_gkg[k] = q * KG_TO_G;
            } else {
                scratch.temp_celsius[k] = UNDEF;
                scratch.mixing_ratio_gkg[k] = UNDEF;
            }
        }
        if start >= num_levels {
            return None;
        }
        start
    } else {
        for k in 0..num_levels {
            scratch.temp_celsius[k] = temp_col[k] + K_TO_C;
            scratch.mixing_ratio_gkg[k] = mixr_col[k] * KG_TO_G;
        }
        0
    };

    Some(calculate_pi_core_from_scratch(
        sst_celsius,
        psl_mb,
        &pressure_levels[valid_start..],
        valid_start,
        num_levels,
        outflow_source_flag,
        ckcd_value,
        scratch,
    ))
}

#[allow(clippy::too_many_arguments)]
fn eval_point_4d(
    sst: f32,
    psl: f32,
    pressure_levels: &[f32],
    temp_in: &[f32],
    mixing_ratio_in: &[f32],
    base_idx: usize,
    num_times: usize,
    num_levels: usize,
    has_missing: bool,
    outflow_source_flag: i32,
    ckcd_value: f32,
    scratch: &mut PiScratch,
) -> Option<PiDiagnosticsResult> {
    if has_missing && (is_missing_f32(sst) || is_missing_f32(psl)) {
        return None;
    }
    let psl_mb = psl * PA_TO_MB;
    let sst_celsius = sst + K_TO_C;
    if sst_celsius <= 5.0_f32 || (has_missing && sst_celsius.is_nan()) {
        return None;
    }

    let valid_start = if has_missing {
        let mut start = num_levels;
        for k in 0..num_levels {
            let offset = base_idx + k * num_times;
            let t = temp_in[offset];
            let q = mixing_ratio_in[offset];
            if !is_missing_f32(t) && !is_missing_f32(q) {
                if k < start {
                    start = k;
                }
                scratch.temp_celsius[k] = t + K_TO_C;
                scratch.mixing_ratio_gkg[k] = q * KG_TO_G;
            } else {
                scratch.temp_celsius[k] = UNDEF;
                scratch.mixing_ratio_gkg[k] = UNDEF;
            }
        }
        if start >= num_levels {
            return None;
        }
        start
    } else {
        for k in 0..num_levels {
            let offset = base_idx + k * num_times;
            scratch.temp_celsius[k] = temp_in[offset] + K_TO_C;
            scratch.mixing_ratio_gkg[k] = mixing_ratio_in[offset] * KG_TO_G;
        }
        0
    };

    Some(calculate_pi_core_from_scratch(
        sst_celsius,
        psl_mb,
        &pressure_levels[valid_start..],
        valid_start,
        num_levels,
        outflow_source_flag,
        ckcd_value,
        scratch,
    ))
}

#[allow(clippy::too_many_arguments)]
fn process_3d_chunk(
    sst_chunk: &[f32],
    psl_chunk: &[f32],
    pressure_levels: &[f32],
    temp_chunk: &[f32],
    mixr_chunk: &[f32],
    num_levels: usize,
    has_missing: bool,
    outflow_source_flag: i32,
    ckcd_value: f32,
    p_chunk: &mut [MaybeUninit<f32>],
    w_chunk: &mut [MaybeUninit<f32>],
    mut diag: Option<&mut DiagOutSlices<'_>>,
    scratch: &mut PiScratch,
) -> i32 {
    let mut worst_flag = -1_i32;
    for i in 0..sst_chunk.len() {
        let t_col = &temp_chunk[i * num_levels..(i + 1) * num_levels];
        let q_col = &mixr_chunk[i * num_levels..(i + 1) * num_levels];
        match eval_point_3d(
            sst_chunk[i],
            psl_chunk[i],
            pressure_levels,
            t_col,
            q_col,
            num_levels,
            has_missing,
            outflow_source_flag,
            ckcd_value,
            scratch,
        ) {
            Some(res) => {
                p_chunk[i].write(res.min_pressure);
                w_chunk[i].write(res.max_wind);
                if let Some(ref mut d) = diag {
                    d.outflow_temp[i].write(res.outflow_temp);
                    d.outflow_level[i].write(res.outflow_level);
                    d.lnpi[i].write(res.lnpi);
                    d.lneff[i].write(res.lneff);
                    d.lndiseq[i].write(res.lndiseq);
                }
                if res.error_flag != 1 {
                    worst_flag = worst_flag.max(res.error_flag);
                }
            }
            None => write_undef_point(i, p_chunk, w_chunk, diag.as_deref_mut()),
        }
    }
    worst_flag
}

#[allow(clippy::too_many_arguments)]
fn process_4d_chunk(
    start_idx: usize,
    sst_chunk: &[f32],
    psl_chunk: &[f32],
    pressure_levels: &[f32],
    temp_in: &[f32],
    mixing_ratio_in: &[f32],
    num_times: usize,
    num_levels: usize,
    has_missing: bool,
    outflow_source_flag: i32,
    ckcd_value: f32,
    p_chunk: &mut [MaybeUninit<f32>],
    w_chunk: &mut [MaybeUninit<f32>],
    mut diag: Option<&mut DiagOutSlices<'_>>,
    scratch: &mut PiScratch,
) -> i32 {
    let mut worst_flag = -1_i32;
    let mut col = start_idx / num_times;
    let mut t = start_idx % num_times;
    let col_stride = num_levels * num_times;

    for i in 0..sst_chunk.len() {
        let base_idx = col * col_stride + t;
        match eval_point_4d(
            sst_chunk[i],
            psl_chunk[i],
            pressure_levels,
            temp_in,
            mixing_ratio_in,
            base_idx,
            num_times,
            num_levels,
            has_missing,
            outflow_source_flag,
            ckcd_value,
            scratch,
        ) {
            Some(res) => {
                p_chunk[i].write(res.min_pressure);
                w_chunk[i].write(res.max_wind);
                if let Some(ref mut d) = diag {
                    d.outflow_temp[i].write(res.outflow_temp);
                    d.outflow_level[i].write(res.outflow_level);
                    d.lnpi[i].write(res.lnpi);
                    d.lneff[i].write(res.lneff);
                    d.lndiseq[i].write(res.lndiseq);
                }
                if res.error_flag != 1 {
                    worst_flag = worst_flag.max(res.error_flag);
                }
            }
            None => write_undef_point(i, p_chunk, w_chunk, diag.as_deref_mut()),
        }
        t += 1;
        if t == num_times {
            t = 0;
            col += 1;
        }
    }
    worst_flag
}

#[allow(clippy::too_many_arguments)]
fn run_gridded_3d_impl(
    sst_in: &[f32],
    psl_in: &[f32],
    pressure_levels: &[f32],
    temp_in: &[f32],
    mixing_ratio_in: &[f32],
    nlat: usize,
    nlon: usize,
    num_levels: usize,
    has_missing: bool,
    outflow_source_flag: i32,
    ckcd_value: f32,
    min_pressure: &mut [MaybeUninit<f32>],
    max_wind: &mut [MaybeUninit<f32>],
    mut diag: Option<DiagOutSlices<'_>>,
) -> Result<i32, String> {
    if num_levels == 0 || pressure_levels.len() != num_levels {
        return Err("pressure_levels must be non-empty and match num_levels".to_string());
    }
    let n_cols = nlat
        .checked_mul(nlon)
        .ok_or_else(|| "grid size overflow".to_string())?;
    let n_3d = n_cols
        .checked_mul(num_levels)
        .ok_or_else(|| "3D array size overflow".to_string())?;
    if sst_in.len() != n_cols
        || psl_in.len() != n_cols
        || temp_in.len() != n_3d
        || mixing_ratio_in.len() != n_3d
        || min_pressure.len() != n_cols
        || max_wind.len() != n_cols
    {
        return Err("input/output slice lengths do not match (nlat, nlon, num_levels)".to_string());
    }
    if let Some(ref d) = diag {
        if d.outflow_temp.len() != n_cols
            || d.outflow_level.len() != n_cols
            || d.lnpi.len() != n_cols
            || d.lneff.len() != n_cols
            || d.lndiseq.len() != n_cols
        {
            return Err("diagnostic output slice lengths do not match (nlat, nlon)".to_string());
        }
    }
    if n_cols == 0 {
        return Ok(1);
    }

    let par = n_cols >= 2
        && n_cols
            .saturating_mul(num_levels)
            .saturating_mul(GPI_WORK_FACTOR)
            >= PAR_WORK_THRESHOLD;

    if !par {
        let mut scratch = PiScratch::new(num_levels);
        let worst = process_3d_chunk(
            sst_in,
            psl_in,
            pressure_levels,
            temp_in,
            mixing_ratio_in,
            num_levels,
            has_missing,
            outflow_source_flag,
            ckcd_value,
            min_pressure,
            max_wind,
            diag.as_mut(),
            &mut scratch,
        );
        return Ok(if worst >= 0 { worst } else { 1 });
    }

    let worst_flag = AtomicI32::new(-1);
    if let Some(d) = diag {
        min_pressure
            .par_chunks_mut(COL_BLOCK)
            .zip(max_wind.par_chunks_mut(COL_BLOCK))
            .zip(d.outflow_temp.par_chunks_mut(COL_BLOCK))
            .zip(d.outflow_level.par_chunks_mut(COL_BLOCK))
            .zip(d.lnpi.par_chunks_mut(COL_BLOCK))
            .zip(d.lneff.par_chunks_mut(COL_BLOCK))
            .zip(d.lndiseq.par_chunks_mut(COL_BLOCK))
            .enumerate()
            .for_each_init(
                || PiScratch::new(num_levels),
                |scratch, (chunk_idx, ((((((p_c, w_c), t0_c), otl_c), lnpi_c), lneff_c), lndiseq_c))| {
                    let start = chunk_idx * COL_BLOCK;
                    let end = start + p_c.len();
                    let mut chunk_diag = DiagOutSlices {
                        outflow_temp: t0_c,
                        outflow_level: otl_c,
                        lnpi: lnpi_c,
                        lneff: lneff_c,
                        lndiseq: lndiseq_c,
                    };
                    let local_worst = process_3d_chunk(
                        &sst_in[start..end],
                        &psl_in[start..end],
                        pressure_levels,
                        &temp_in[start * num_levels..end * num_levels],
                        &mixing_ratio_in[start * num_levels..end * num_levels],
                        num_levels,
                        has_missing,
                        outflow_source_flag,
                        ckcd_value,
                        p_c,
                        w_c,
                        Some(&mut chunk_diag),
                        scratch,
                    );
                    if local_worst >= 0 {
                        worst_flag.fetch_max(local_worst, Ordering::Relaxed);
                    }
                },
            );
    } else {
        min_pressure
            .par_chunks_mut(COL_BLOCK)
            .zip(max_wind.par_chunks_mut(COL_BLOCK))
            .enumerate()
            .for_each_init(
                || PiScratch::new(num_levels),
                |scratch, (chunk_idx, (p_c, w_c))| {
                    let start = chunk_idx * COL_BLOCK;
                    let end = start + p_c.len();
                    let local_worst = process_3d_chunk(
                        &sst_in[start..end],
                        &psl_in[start..end],
                        pressure_levels,
                        &temp_in[start * num_levels..end * num_levels],
                        &mixing_ratio_in[start * num_levels..end * num_levels],
                        num_levels,
                        has_missing,
                        outflow_source_flag,
                        ckcd_value,
                        p_c,
                        w_c,
                        None,
                        scratch,
                    );
                    if local_worst >= 0 {
                        worst_flag.fetch_max(local_worst, Ordering::Relaxed);
                    }
                },
            );
    }

    let worst = worst_flag.load(Ordering::Relaxed);
    Ok(if worst >= 0 { worst } else { 1 })
}

#[allow(clippy::too_many_arguments)]
fn run_gridded_4d_impl(
    sst_in: &[f32],
    psl_in: &[f32],
    pressure_levels: &[f32],
    temp_in: &[f32],
    mixing_ratio_in: &[f32],
    nlat: usize,
    nlon: usize,
    num_levels: usize,
    num_times: usize,
    has_missing: bool,
    outflow_source_flag: i32,
    ckcd_value: f32,
    min_pressure: &mut [MaybeUninit<f32>],
    max_wind: &mut [MaybeUninit<f32>],
    mut diag: Option<DiagOutSlices<'_>>,
) -> Result<i32, String> {
    if num_levels == 0 || pressure_levels.len() != num_levels {
        return Err("pressure_levels must be non-empty and match num_levels".to_string());
    }
    let n_surf = num_times
        .checked_mul(nlat)
        .and_then(|v| v.checked_mul(nlon))
        .ok_or_else(|| "4D surface array size overflow".to_string())?;
    let n_4d = n_surf
        .checked_mul(num_levels)
        .ok_or_else(|| "4D array size overflow".to_string())?;
    if sst_in.len() != n_surf
        || psl_in.len() != n_surf
        || temp_in.len() != n_4d
        || mixing_ratio_in.len() != n_4d
        || min_pressure.len() != n_surf
        || max_wind.len() != n_surf
    {
        return Err(
            "input/output slice lengths do not match (num_times, num_levels, nlat, nlon)"
                .to_string(),
        );
    }
    if let Some(ref d) = diag {
        if d.outflow_temp.len() != n_surf
            || d.outflow_level.len() != n_surf
            || d.lnpi.len() != n_surf
            || d.lneff.len() != n_surf
            || d.lndiseq.len() != n_surf
        {
            return Err(
                "diagnostic output slice lengths do not match (num_times, nlat, nlon)".to_string(),
            );
        }
    }
    if n_surf == 0 {
        return Ok(1);
    }

    let par = n_surf >= 2
        && n_surf
            .saturating_mul(num_levels)
            .saturating_mul(GPI_WORK_FACTOR)
            >= PAR_WORK_THRESHOLD;

    if !par {
        let mut scratch = PiScratch::new(num_levels);
        let worst = process_4d_chunk(
            0,
            sst_in,
            psl_in,
            pressure_levels,
            temp_in,
            mixing_ratio_in,
            num_times,
            num_levels,
            has_missing,
            outflow_source_flag,
            ckcd_value,
            min_pressure,
            max_wind,
            diag.as_mut(),
            &mut scratch,
        );
        return Ok(if worst >= 0 { worst } else { 1 });
    }

    let worst_flag = AtomicI32::new(-1);
    if let Some(d) = diag {
        min_pressure
            .par_chunks_mut(COL_BLOCK)
            .zip(max_wind.par_chunks_mut(COL_BLOCK))
            .zip(d.outflow_temp.par_chunks_mut(COL_BLOCK))
            .zip(d.outflow_level.par_chunks_mut(COL_BLOCK))
            .zip(d.lnpi.par_chunks_mut(COL_BLOCK))
            .zip(d.lneff.par_chunks_mut(COL_BLOCK))
            .zip(d.lndiseq.par_chunks_mut(COL_BLOCK))
            .enumerate()
            .for_each_init(
                || PiScratch::new(num_levels),
                |scratch, (chunk_idx, ((((((p_c, w_c), t0_c), otl_c), lnpi_c), lneff_c), lndiseq_c))| {
                    let start = chunk_idx * COL_BLOCK;
                    let end = start + p_c.len();
                    let mut chunk_diag = DiagOutSlices {
                        outflow_temp: t0_c,
                        outflow_level: otl_c,
                        lnpi: lnpi_c,
                        lneff: lneff_c,
                        lndiseq: lndiseq_c,
                    };
                    let local_worst = process_4d_chunk(
                        start,
                        &sst_in[start..end],
                        &psl_in[start..end],
                        pressure_levels,
                        temp_in,
                        mixing_ratio_in,
                        num_times,
                        num_levels,
                        has_missing,
                        outflow_source_flag,
                        ckcd_value,
                        p_c,
                        w_c,
                        Some(&mut chunk_diag),
                        scratch,
                    );
                    if local_worst >= 0 {
                        worst_flag.fetch_max(local_worst, Ordering::Relaxed);
                    }
                },
            );
    } else {
        min_pressure
            .par_chunks_mut(COL_BLOCK)
            .zip(max_wind.par_chunks_mut(COL_BLOCK))
            .enumerate()
            .for_each_init(
                || PiScratch::new(num_levels),
                |scratch, (chunk_idx, (p_c, w_c))| {
                    let start = chunk_idx * COL_BLOCK;
                    let end = start + p_c.len();
                    let local_worst = process_4d_chunk(
                        start,
                        &sst_in[start..end],
                        &psl_in[start..end],
                        pressure_levels,
                        temp_in,
                        mixing_ratio_in,
                        num_times,
                        num_levels,
                        has_missing,
                        outflow_source_flag,
                        ckcd_value,
                        p_c,
                        w_c,
                        None,
                        scratch,
                    );
                    if local_worst >= 0 {
                        worst_flag.fetch_max(local_worst, Ordering::Relaxed);
                    }
                },
            );
    }

    let worst = worst_flag.load(Ordering::Relaxed);
    Ok(if worst >= 0 { worst } else { 1 })
}

/// Compute 3D gridded PI directly into uninitialized Fortran-order output slices.
///
/// # Errors
/// Returns an error string if input or output dimensions are inconsistent.
#[allow(clippy::too_many_arguments)]
pub fn calculate_pi_gridded_data_uninit(
    sst_in: &[f32],
    psl_in: &[f32],
    pressure_levels: &[f32],
    temp_in: &[f32],
    mixing_ratio_in: &[f32],
    nlat: usize,
    nlon: usize,
    num_levels: usize,
    min_pressure: &mut [MaybeUninit<f32>],
    max_wind: &mut [MaybeUninit<f32>],
) -> Result<i32, String> {
    run_gridded_3d_impl(
        sst_in,
        psl_in,
        pressure_levels,
        temp_in,
        mixing_ratio_in,
        nlat,
        nlon,
        num_levels,
        false,
        0,
        CKCD_SOLVER,
        min_pressure,
        max_wind,
        None,
    )
}

/// Compute 3D gridded PI with missing-value handling directly into uninitialized slices.
///
/// # Errors
/// Returns an error string if input or output dimensions are inconsistent.
#[allow(clippy::too_many_arguments)]
pub fn calculate_pi_gridded_with_missing_uninit(
    sst_in: &[f32],
    psl_in: &[f32],
    pressure_levels: &[f32],
    temp_in: &[f32],
    mixing_ratio_in: &[f32],
    nlat: usize,
    nlon: usize,
    num_levels: usize,
    min_pressure: &mut [MaybeUninit<f32>],
    max_wind: &mut [MaybeUninit<f32>],
) -> Result<i32, String> {
    run_gridded_3d_impl(
        sst_in,
        psl_in,
        pressure_levels,
        temp_in,
        mixing_ratio_in,
        nlat,
        nlon,
        num_levels,
        true,
        0,
        CKCD_SOLVER,
        min_pressure,
        max_wind,
        None,
    )
}

/// Compute 3D gridded PI + diagnostics directly into uninitialized Fortran-order slices.
///
/// Returns `(error_flag, lnckcd)`.
///
/// # Errors
/// Returns an error string if input or output dimensions are inconsistent.
#[allow(clippy::too_many_arguments)]
pub fn calculate_pi_gridded_diagnostics_uninit(
    sst_in: &[f32],
    psl_in: &[f32],
    pressure_levels: &[f32],
    temp_in: &[f32],
    mixing_ratio_in: &[f32],
    nlat: usize,
    nlon: usize,
    num_levels: usize,
    outflow_source_flag: i32,
    ckcd_in: f32,
    min_pressure: &mut [MaybeUninit<f32>],
    max_wind: &mut [MaybeUninit<f32>],
    outflow_temp: &mut [MaybeUninit<f32>],
    outflow_level: &mut [MaybeUninit<f32>],
    lnpi: &mut [MaybeUninit<f32>],
    lneff: &mut [MaybeUninit<f32>],
    lndiseq: &mut [MaybeUninit<f32>],
) -> Result<(i32, f32), String> {
    let ckcd_value = if ckcd_in > 0.0_f32 {
        ckcd_in
    } else {
        CKCD_SOLVER
    };
    let lnckcd = if ckcd_value > 0.0_f32 {
        ckcd_value.ln()
    } else {
        UNDEF
    };
    let err = run_gridded_3d_impl(
        sst_in,
        psl_in,
        pressure_levels,
        temp_in,
        mixing_ratio_in,
        nlat,
        nlon,
        num_levels,
        false,
        outflow_source_flag,
        ckcd_value,
        min_pressure,
        max_wind,
        Some(DiagOutSlices {
            outflow_temp,
            outflow_level,
            lnpi,
            lneff,
            lndiseq,
        }),
    )?;
    Ok((err, lnckcd))
}

/// Compute 3D gridded PI + diagnostics with missing-value handling into uninitialized slices.
///
/// Returns `(error_flag, lnckcd)`.
///
/// # Errors
/// Returns an error string if input or output dimensions are inconsistent.
#[allow(clippy::too_many_arguments)]
pub fn calculate_pi_gridded_diagnostics_with_missing_uninit(
    sst_in: &[f32],
    psl_in: &[f32],
    pressure_levels: &[f32],
    temp_in: &[f32],
    mixing_ratio_in: &[f32],
    nlat: usize,
    nlon: usize,
    num_levels: usize,
    outflow_source_flag: i32,
    ckcd_in: f32,
    min_pressure: &mut [MaybeUninit<f32>],
    max_wind: &mut [MaybeUninit<f32>],
    outflow_temp: &mut [MaybeUninit<f32>],
    outflow_level: &mut [MaybeUninit<f32>],
    lnpi: &mut [MaybeUninit<f32>],
    lneff: &mut [MaybeUninit<f32>],
    lndiseq: &mut [MaybeUninit<f32>],
) -> Result<(i32, f32), String> {
    let lnckcd = if ckcd_in > 0.0_f32 {
        ckcd_in.ln()
    } else {
        UNDEF
    };
    let err = run_gridded_3d_impl(
        sst_in,
        psl_in,
        pressure_levels,
        temp_in,
        mixing_ratio_in,
        nlat,
        nlon,
        num_levels,
        true,
        outflow_source_flag,
        ckcd_in,
        min_pressure,
        max_wind,
        Some(DiagOutSlices {
            outflow_temp,
            outflow_level,
            lnpi,
            lneff,
            lndiseq,
        }),
    )?;
    Ok((err, lnckcd))
}

/// Compute 4D time-varying PI directly into uninitialized Fortran-order output slices.
///
/// # Errors
/// Returns an error string if input or output dimensions are inconsistent.
#[allow(clippy::too_many_arguments)]
pub fn calculate_pi_4d_data_uninit(
    sst_in: &[f32],
    psl_in: &[f32],
    pressure_levels: &[f32],
    temp_in: &[f32],
    mixing_ratio_in: &[f32],
    nlat: usize,
    nlon: usize,
    num_levels: usize,
    num_times: usize,
    min_pressure: &mut [MaybeUninit<f32>],
    max_wind: &mut [MaybeUninit<f32>],
) -> Result<i32, String> {
    run_gridded_4d_impl(
        sst_in,
        psl_in,
        pressure_levels,
        temp_in,
        mixing_ratio_in,
        nlat,
        nlon,
        num_levels,
        num_times,
        false,
        0,
        CKCD_SOLVER,
        min_pressure,
        max_wind,
        None,
    )
}

/// Compute 4D time-varying PI with missing-value handling into uninitialized slices.
///
/// # Errors
/// Returns an error string if input or output dimensions are inconsistent.
#[allow(clippy::too_many_arguments)]
pub fn calculate_pi_4d_with_missing_uninit(
    sst_in: &[f32],
    psl_in: &[f32],
    pressure_levels: &[f32],
    temp_in: &[f32],
    mixing_ratio_in: &[f32],
    nlat: usize,
    nlon: usize,
    num_levels: usize,
    num_times: usize,
    min_pressure: &mut [MaybeUninit<f32>],
    max_wind: &mut [MaybeUninit<f32>],
) -> Result<i32, String> {
    run_gridded_4d_impl(
        sst_in,
        psl_in,
        pressure_levels,
        temp_in,
        mixing_ratio_in,
        nlat,
        nlon,
        num_levels,
        num_times,
        true,
        0,
        CKCD_SOLVER,
        min_pressure,
        max_wind,
        None,
    )
}

/// Compute 4D time-varying PI + diagnostics directly into uninitialized slices.
///
/// Returns `(error_flag, lnckcd)`.
///
/// # Errors
/// Returns an error string if input or output dimensions are inconsistent.
#[allow(clippy::too_many_arguments)]
pub fn calculate_pi_4d_diagnostics_uninit(
    sst_in: &[f32],
    psl_in: &[f32],
    pressure_levels: &[f32],
    temp_in: &[f32],
    mixing_ratio_in: &[f32],
    nlat: usize,
    nlon: usize,
    num_levels: usize,
    num_times: usize,
    outflow_source_flag: i32,
    ckcd_in: f32,
    min_pressure: &mut [MaybeUninit<f32>],
    max_wind: &mut [MaybeUninit<f32>],
    outflow_temp: &mut [MaybeUninit<f32>],
    outflow_level: &mut [MaybeUninit<f32>],
    lnpi: &mut [MaybeUninit<f32>],
    lneff: &mut [MaybeUninit<f32>],
    lndiseq: &mut [MaybeUninit<f32>],
) -> Result<(i32, f32), String> {
    let lnckcd = if ckcd_in > 0.0_f32 {
        ckcd_in.ln()
    } else {
        UNDEF
    };
    let err = run_gridded_4d_impl(
        sst_in,
        psl_in,
        pressure_levels,
        temp_in,
        mixing_ratio_in,
        nlat,
        nlon,
        num_levels,
        num_times,
        false,
        outflow_source_flag,
        ckcd_in,
        min_pressure,
        max_wind,
        Some(DiagOutSlices {
            outflow_temp,
            outflow_level,
            lnpi,
            lneff,
            lndiseq,
        }),
    )?;
    Ok((err, lnckcd))
}

/// Compute 4D time-varying PI + diagnostics with missing-value handling into uninitialized slices.
///
/// Returns `(error_flag, lnckcd)`.
///
/// # Errors
/// Returns an error string if input or output dimensions are inconsistent.
#[allow(clippy::too_many_arguments)]
pub fn calculate_pi_4d_diagnostics_with_missing_uninit(
    sst_in: &[f32],
    psl_in: &[f32],
    pressure_levels: &[f32],
    temp_in: &[f32],
    mixing_ratio_in: &[f32],
    nlat: usize,
    nlon: usize,
    num_levels: usize,
    num_times: usize,
    outflow_source_flag: i32,
    ckcd_in: f32,
    min_pressure: &mut [MaybeUninit<f32>],
    max_wind: &mut [MaybeUninit<f32>],
    outflow_temp: &mut [MaybeUninit<f32>],
    outflow_level: &mut [MaybeUninit<f32>],
    lnpi: &mut [MaybeUninit<f32>],
    lneff: &mut [MaybeUninit<f32>],
    lndiseq: &mut [MaybeUninit<f32>],
) -> Result<(i32, f32), String> {
    let lnckcd = if ckcd_in > 0.0_f32 {
        ckcd_in.ln()
    } else {
        UNDEF
    };
    let err = run_gridded_4d_impl(
        sst_in,
        psl_in,
        pressure_levels,
        temp_in,
        mixing_ratio_in,
        nlat,
        nlon,
        num_levels,
        num_times,
        true,
        outflow_source_flag,
        ckcd_in,
        min_pressure,
        max_wind,
        Some(DiagOutSlices {
            outflow_temp,
            outflow_level,
            lnpi,
            lneff,
            lndiseq,
        }),
    )?;
    Ok((err, lnckcd))
}

#[inline]
fn as_uninit_mut(slice: &mut [f32]) -> &mut [MaybeUninit<f32>] {
    // SAFETY: `MaybeUninit<f32>` is `#[repr(transparent)]` over `f32`, and the
    // `_uninit` kernels only write initialized `f32` values into every slot.
    unsafe { &mut *(slice as *mut [f32] as *mut [MaybeUninit<f32>]) }
}

/// Compute 3D gridded PI into pre-allocated initialized Fortran-order slices.
///
/// # Errors
/// Returns an error string if input or output dimensions are inconsistent.
#[allow(clippy::too_many_arguments)]
pub fn calculate_pi_gridded_data_into(
    sst_in: &[f32],
    psl_in: &[f32],
    pressure_levels: &[f32],
    temp_in: &[f32],
    mixing_ratio_in: &[f32],
    nlat: usize,
    nlon: usize,
    num_levels: usize,
    min_pressure: &mut [f32],
    max_wind: &mut [f32],
) -> Result<i32, String> {
    calculate_pi_gridded_data_uninit(
        sst_in,
        psl_in,
        pressure_levels,
        temp_in,
        mixing_ratio_in,
        nlat,
        nlon,
        num_levels,
        as_uninit_mut(min_pressure),
        as_uninit_mut(max_wind),
    )
}

/// Compute 3D gridded PI with missing-value handling into initialized slices.
///
/// # Errors
/// Returns an error string if input or output dimensions are inconsistent.
#[allow(clippy::too_many_arguments)]
pub fn calculate_pi_gridded_with_missing_into(
    sst_in: &[f32],
    psl_in: &[f32],
    pressure_levels: &[f32],
    temp_in: &[f32],
    mixing_ratio_in: &[f32],
    nlat: usize,
    nlon: usize,
    num_levels: usize,
    min_pressure: &mut [f32],
    max_wind: &mut [f32],
) -> Result<i32, String> {
    calculate_pi_gridded_with_missing_uninit(
        sst_in,
        psl_in,
        pressure_levels,
        temp_in,
        mixing_ratio_in,
        nlat,
        nlon,
        num_levels,
        as_uninit_mut(min_pressure),
        as_uninit_mut(max_wind),
    )
}

/// Compute 3D gridded PI + diagnostics into initialized Fortran-order slices.
///
/// # Errors
/// Returns an error string if input or output dimensions are inconsistent.
#[allow(clippy::too_many_arguments)]
pub fn calculate_pi_gridded_diagnostics_into(
    sst_in: &[f32],
    psl_in: &[f32],
    pressure_levels: &[f32],
    temp_in: &[f32],
    mixing_ratio_in: &[f32],
    nlat: usize,
    nlon: usize,
    num_levels: usize,
    outflow_source_flag: i32,
    ckcd_in: f32,
    min_pressure: &mut [f32],
    max_wind: &mut [f32],
    outflow_temp: &mut [f32],
    outflow_level: &mut [f32],
    lnpi: &mut [f32],
    lneff: &mut [f32],
    lndiseq: &mut [f32],
) -> Result<(i32, f32), String> {
    calculate_pi_gridded_diagnostics_uninit(
        sst_in,
        psl_in,
        pressure_levels,
        temp_in,
        mixing_ratio_in,
        nlat,
        nlon,
        num_levels,
        outflow_source_flag,
        ckcd_in,
        as_uninit_mut(min_pressure),
        as_uninit_mut(max_wind),
        as_uninit_mut(outflow_temp),
        as_uninit_mut(outflow_level),
        as_uninit_mut(lnpi),
        as_uninit_mut(lneff),
        as_uninit_mut(lndiseq),
    )
}

/// Compute 3D gridded PI + diagnostics with missing values into initialized slices.
///
/// # Errors
/// Returns an error string if input or output dimensions are inconsistent.
#[allow(clippy::too_many_arguments)]
pub fn calculate_pi_gridded_diagnostics_with_missing_into(
    sst_in: &[f32],
    psl_in: &[f32],
    pressure_levels: &[f32],
    temp_in: &[f32],
    mixing_ratio_in: &[f32],
    nlat: usize,
    nlon: usize,
    num_levels: usize,
    outflow_source_flag: i32,
    ckcd_in: f32,
    min_pressure: &mut [f32],
    max_wind: &mut [f32],
    outflow_temp: &mut [f32],
    outflow_level: &mut [f32],
    lnpi: &mut [f32],
    lneff: &mut [f32],
    lndiseq: &mut [f32],
) -> Result<(i32, f32), String> {
    calculate_pi_gridded_diagnostics_with_missing_uninit(
        sst_in,
        psl_in,
        pressure_levels,
        temp_in,
        mixing_ratio_in,
        nlat,
        nlon,
        num_levels,
        outflow_source_flag,
        ckcd_in,
        as_uninit_mut(min_pressure),
        as_uninit_mut(max_wind),
        as_uninit_mut(outflow_temp),
        as_uninit_mut(outflow_level),
        as_uninit_mut(lnpi),
        as_uninit_mut(lneff),
        as_uninit_mut(lndiseq),
    )
}

/// Compute 4D time-varying PI into initialized Fortran-order slices.
///
/// # Errors
/// Returns an error string if input or output dimensions are inconsistent.
#[allow(clippy::too_many_arguments)]
pub fn calculate_pi_4d_data_into(
    sst_in: &[f32],
    psl_in: &[f32],
    pressure_levels: &[f32],
    temp_in: &[f32],
    mixing_ratio_in: &[f32],
    nlat: usize,
    nlon: usize,
    num_levels: usize,
    num_times: usize,
    min_pressure: &mut [f32],
    max_wind: &mut [f32],
) -> Result<i32, String> {
    calculate_pi_4d_data_uninit(
        sst_in,
        psl_in,
        pressure_levels,
        temp_in,
        mixing_ratio_in,
        nlat,
        nlon,
        num_levels,
        num_times,
        as_uninit_mut(min_pressure),
        as_uninit_mut(max_wind),
    )
}

/// Compute 4D time-varying PI with missing values into initialized slices.
///
/// # Errors
/// Returns an error string if input or output dimensions are inconsistent.
#[allow(clippy::too_many_arguments)]
pub fn calculate_pi_4d_with_missing_into(
    sst_in: &[f32],
    psl_in: &[f32],
    pressure_levels: &[f32],
    temp_in: &[f32],
    mixing_ratio_in: &[f32],
    nlat: usize,
    nlon: usize,
    num_levels: usize,
    num_times: usize,
    min_pressure: &mut [f32],
    max_wind: &mut [f32],
) -> Result<i32, String> {
    calculate_pi_4d_with_missing_uninit(
        sst_in,
        psl_in,
        pressure_levels,
        temp_in,
        mixing_ratio_in,
        nlat,
        nlon,
        num_levels,
        num_times,
        as_uninit_mut(min_pressure),
        as_uninit_mut(max_wind),
    )
}

/// Compute 4D time-varying PI + diagnostics into initialized Fortran-order slices.
///
/// # Errors
/// Returns an error string if input or output dimensions are inconsistent.
#[allow(clippy::too_many_arguments)]
pub fn calculate_pi_4d_diagnostics_into(
    sst_in: &[f32],
    psl_in: &[f32],
    pressure_levels: &[f32],
    temp_in: &[f32],
    mixing_ratio_in: &[f32],
    nlat: usize,
    nlon: usize,
    num_levels: usize,
    num_times: usize,
    outflow_source_flag: i32,
    ckcd_in: f32,
    min_pressure: &mut [f32],
    max_wind: &mut [f32],
    outflow_temp: &mut [f32],
    outflow_level: &mut [f32],
    lnpi: &mut [f32],
    lneff: &mut [f32],
    lndiseq: &mut [f32],
) -> Result<(i32, f32), String> {
    calculate_pi_4d_diagnostics_uninit(
        sst_in,
        psl_in,
        pressure_levels,
        temp_in,
        mixing_ratio_in,
        nlat,
        nlon,
        num_levels,
        num_times,
        outflow_source_flag,
        ckcd_in,
        as_uninit_mut(min_pressure),
        as_uninit_mut(max_wind),
        as_uninit_mut(outflow_temp),
        as_uninit_mut(outflow_level),
        as_uninit_mut(lnpi),
        as_uninit_mut(lneff),
        as_uninit_mut(lndiseq),
    )
}

/// Compute 4D time-varying PI + diagnostics with missing values into initialized slices.
///
/// # Errors
/// Returns an error string if input or output dimensions are inconsistent.
#[allow(clippy::too_many_arguments)]
pub fn calculate_pi_4d_diagnostics_with_missing_into(
    sst_in: &[f32],
    psl_in: &[f32],
    pressure_levels: &[f32],
    temp_in: &[f32],
    mixing_ratio_in: &[f32],
    nlat: usize,
    nlon: usize,
    num_levels: usize,
    num_times: usize,
    outflow_source_flag: i32,
    ckcd_in: f32,
    min_pressure: &mut [f32],
    max_wind: &mut [f32],
    outflow_temp: &mut [f32],
    outflow_level: &mut [f32],
    lnpi: &mut [f32],
    lneff: &mut [f32],
    lndiseq: &mut [f32],
) -> Result<(i32, f32), String> {
    calculate_pi_4d_diagnostics_with_missing_uninit(
        sst_in,
        psl_in,
        pressure_levels,
        temp_in,
        mixing_ratio_in,
        nlat,
        nlon,
        num_levels,
        num_times,
        outflow_source_flag,
        ckcd_in,
        as_uninit_mut(min_pressure),
        as_uninit_mut(max_wind),
        as_uninit_mut(outflow_temp),
        as_uninit_mut(outflow_level),
        as_uninit_mut(lnpi),
        as_uninit_mut(lneff),
        as_uninit_mut(lndiseq),
    )
}
