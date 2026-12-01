use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicI32, Ordering};

use rayon::prelude::*;
use skyborn_core::PAR_WORK_THRESHOLD;

use super::pcmin::{
    calculate_pi_core_precomputed, finalize_env_es, write_env_raw, PiScratch, PrecomputedLevels,
};
use super::{
    PiDiagnosticsResult, CKCD_SOLVER, GPI_WORK_FACTOR, K_TO_C, PA_TO_MB, UNDEF,
};

/// Container for the five optional 2D/3D diagnostic output buffers.
struct DiagOutSlices<'a> {
    outflow_temp: &'a mut [MaybeUninit<f32>],
    outflow_level: &'a mut [MaybeUninit<f32>],
    lnpi: &'a mut [MaybeUninit<f32>],
    lneff: &'a mut [MaybeUninit<f32>],
    lndiseq: &'a mut [MaybeUninit<f32>],
}

/// Abstract memory layout addressing for gridded F-order and C-order 3D/4D arrays with division-free chunk stepping.
trait GridColumnLayout: Copy + Sync {
    type Cursor;
    fn init_cursor(self, start_idx: usize) -> Self::Cursor;
    fn step_cursor(self, cursor: &mut Self::Cursor) -> (usize, usize);
}

#[derive(Clone, Copy)]
struct Layout3DF {
    num_levels: usize,
}

impl GridColumnLayout for Layout3DF {
    type Cursor = usize;

    #[inline(always)]
    fn init_cursor(self, start_idx: usize) -> usize {
        start_idx * self.num_levels
    }

    #[inline(always)]
    fn step_cursor(self, base: &mut usize) -> (usize, usize) {
        let cur = *base;
        *base = cur + self.num_levels;
        (cur, 1)
    }
}

#[derive(Clone, Copy)]
struct Layout3DC {
    n_plane: usize,
}

impl GridColumnLayout for Layout3DC {
    type Cursor = usize;

    #[inline(always)]
    fn init_cursor(self, start_idx: usize) -> usize {
        start_idx
    }

    #[inline(always)]
    fn step_cursor(self, idx: &mut usize) -> (usize, usize) {
        let cur = *idx;
        *idx = cur + 1;
        (cur, self.n_plane)
    }
}

#[derive(Clone, Copy)]
struct Layout4DF {
    col_stride: usize,
    num_times: usize,
}

impl GridColumnLayout for Layout4DF {
    type Cursor = (usize, usize); // (col_base, t)

    #[inline(always)]
    fn init_cursor(self, start_idx: usize) -> (usize, usize) {
        let col = start_idx / self.num_times;
        let t = start_idx % self.num_times;
        (col * self.col_stride, t)
    }

    #[inline(always)]
    fn step_cursor(self, cursor: &mut (usize, usize)) -> (usize, usize) {
        let (col_base, t) = *cursor;
        let next_t = t + 1;
        if next_t == self.num_times {
            *cursor = (col_base + self.col_stride, 0);
        } else {
            cursor.1 = next_t;
        }
        (col_base + t, self.num_times)
    }
}

#[derive(Clone, Copy)]
struct Layout4DC {
    time_stride: usize,
    n_plane: usize,
}

impl GridColumnLayout for Layout4DC {
    type Cursor = (usize, usize); // (time_base, pt)

    #[inline(always)]
    fn init_cursor(self, start_idx: usize) -> (usize, usize) {
        let t = start_idx / self.n_plane;
        let pt = start_idx % self.n_plane;
        (t * self.time_stride, pt)
    }

    #[inline(always)]
    fn step_cursor(self, cursor: &mut (usize, usize)) -> (usize, usize) {
        let (time_base, pt) = *cursor;
        let next_pt = pt + 1;
        if next_pt == self.n_plane {
            *cursor = (time_base + self.time_stride, 0);
        } else {
            cursor.1 = next_pt;
        }
        (time_base + pt, self.n_plane)
    }
}

#[inline(always)]
fn is_missing_f32(val: f32) -> bool {
    val == UNDEF || val.is_nan()
}

#[inline(always)]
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
#[inline(always)]
fn eval_point<const HAS_MISSING: bool, const COMPUTE_DIAG: bool>(
    base: usize,
    stride: usize,
    sst: f32,
    psl: f32,
    precomp: &PrecomputedLevels<'_>,
    temp_in: &[f32],
    mixing_ratio_in: &[f32],
    num_levels: usize,
    outflow_source_flag: i32,
    ckcd_value: f32,
    scratch: &mut PiScratch,
) -> Option<PiDiagnosticsResult> {
    if HAS_MISSING && (is_missing_f32(sst) || is_missing_f32(psl)) {
        return None;
    }
    let sst_celsius = sst + K_TO_C;
    if sst_celsius <= 5.0_f32 || (HAS_MISSING && sst_celsius.is_nan()) {
        return None;
    }
    let psl_mb = psl * PA_TO_MB;

    if HAS_MISSING {
        let mut valid_start = num_levels;
        for k in 0..num_levels {
            let offset = base + k * stride;
            let t = temp_in[offset];
            let q = mixing_ratio_in[offset];
            if !is_missing_f32(t) && !is_missing_f32(q) {
                valid_start = k;
                break;
            }
        }
        if valid_start >= num_levels {
            return None;
        }
        let eff = precomp.effective_len_from(valid_start);
        let first_offset = base + valid_start * stride;
        let t0 = temp_in[first_offset];
        let q0 = mixing_ratio_in[first_offset].max(0.0_f32);
        for i in 0..eff {
            let offset = base + (valid_start + i) * stride;
            let t = temp_in[offset];
            let q = mixing_ratio_in[offset];
            if !is_missing_f32(t) && !is_missing_f32(q) {
                write_env_raw(scratch, i, t, q);
            } else {
                write_env_raw(scratch, i, UNDEF, UNDEF);
            }
        }
        finalize_env_es(scratch, eff);
        Some(calculate_pi_core_precomputed::<COMPUTE_DIAG>(
            sst_celsius,
            psl_mb,
            precomp,
            valid_start,
            eff,
            t0,
            q0,
            outflow_source_flag,
            ckcd_value,
            scratch,
        ))
    } else {
        let eff = precomp.effective_num_points_full;
        let t0 = temp_in[base];
        let q0 = mixing_ratio_in[base].max(0.0_f32);
        if stride == 1 {
            let t_slice = &temp_in[base..base + eff];
            let q_slice = &mixing_ratio_in[base..base + eff];
            for i in 0..eff {
                write_env_raw(scratch, i, t_slice[i], q_slice[i]);
            }
        } else {
            let mut offset = base;
            for i in 0..eff {
                write_env_raw(scratch, i, temp_in[offset], mixing_ratio_in[offset]);
                offset += stride;
            }
        }
        finalize_env_es(scratch, eff);
        Some(calculate_pi_core_precomputed::<COMPUTE_DIAG>(
            sst_celsius,
            psl_mb,
            precomp,
            0,
            eff,
            t0,
            q0,
            outflow_source_flag,
            ckcd_value,
            scratch,
        ))
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn process_chunk<L: GridColumnLayout, const HAS_MISSING: bool, const COMPUTE_DIAG: bool>(
    layout: L,
    start_idx: usize,
    sst_chunk: &[f32],
    psl_chunk: &[f32],
    precomp: &PrecomputedLevels<'_>,
    temp_in: &[f32],
    mixing_ratio_in: &[f32],
    num_levels: usize,
    outflow_source_flag: i32,
    ckcd_value: f32,
    p_chunk: &mut [MaybeUninit<f32>],
    w_chunk: &mut [MaybeUninit<f32>],
    mut diag: Option<&mut DiagOutSlices<'_>>,
    scratch: &mut PiScratch,
) -> i32 {
    let mut worst_flag = -1_i32;
    let mut cursor = layout.init_cursor(start_idx);
    for i in 0..sst_chunk.len() {
        let (base, stride) = layout.step_cursor(&mut cursor);
        match eval_point::<HAS_MISSING, COMPUTE_DIAG>(
            base,
            stride,
            sst_chunk[i],
            psl_chunk[i],
            precomp,
            temp_in,
            mixing_ratio_in,
            num_levels,
            outflow_source_flag,
            ckcd_value,
            scratch,
        ) {
            Some(res) => {
                p_chunk[i].write(res.min_pressure);
                w_chunk[i].write(res.max_wind);
                if COMPUTE_DIAG {
                    if let Some(ref mut d) = diag {
                        d.outflow_temp[i].write(res.outflow_temp);
                        d.outflow_level[i].write(res.outflow_level);
                        d.lnpi[i].write(res.lnpi);
                        d.lneff[i].write(res.lneff);
                        d.lndiseq[i].write(res.lndiseq);
                    }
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
fn dispatch_grid_mode<L: GridColumnLayout, const HAS_MISSING: bool, const COMPUTE_DIAG: bool>(
    layout: L,
    sst_in: &[f32],
    psl_in: &[f32],
    precomp: &PrecomputedLevels<'_>,
    temp_in: &[f32],
    mixing_ratio_in: &[f32],
    num_levels: usize,
    outflow_source_flag: i32,
    ckcd_value: f32,
    min_pressure: &mut [MaybeUninit<f32>],
    max_wind: &mut [MaybeUninit<f32>],
    mut diag: Option<DiagOutSlices<'_>>,
) -> i32 {
    let n_points = sst_in.len();
    let par = n_points >= 2
        && n_points
            .saturating_mul(precomp.effective_num_points_full)
            .saturating_mul(GPI_WORK_FACTOR)
            >= PAR_WORK_THRESHOLD;

    if !par {
        let mut scratch = PiScratch::new(precomp.effective_num_points_full);
        let worst = process_chunk::<L, HAS_MISSING, COMPUTE_DIAG>(
            layout,
            0,
            sst_in,
            psl_in,
            precomp,
            temp_in,
            mixing_ratio_in,
            num_levels,
            outflow_source_flag,
            ckcd_value,
            min_pressure,
            max_wind,
            diag.as_mut(),
            &mut scratch,
        );
        return if worst >= 0 { worst } else { 1 };
    }

    let n_threads = rayon::current_num_threads().max(1);
    let chunk_size = (n_points / (n_threads * 8)).clamp(16, 64);
    let worst_flag = AtomicI32::new(-1);

    if let Some(d) = diag {
        min_pressure
            .par_chunks_mut(chunk_size)
            .zip(max_wind.par_chunks_mut(chunk_size))
            .zip(d.outflow_temp.par_chunks_mut(chunk_size))
            .zip(d.outflow_level.par_chunks_mut(chunk_size))
            .zip(d.lnpi.par_chunks_mut(chunk_size))
            .zip(d.lneff.par_chunks_mut(chunk_size))
            .zip(d.lndiseq.par_chunks_mut(chunk_size))
            .enumerate()
            .for_each_init(
                || PiScratch::new(precomp.effective_num_points_full),
                |scratch,
                 (chunk_idx, ((((((p_c, w_c), t0_c), otl_c), lnpi_c), lneff_c), lndiseq_c))| {
                    let start = chunk_idx * chunk_size;
                    let end = start + p_c.len();
                    let mut chunk_diag = DiagOutSlices {
                        outflow_temp: t0_c,
                        outflow_level: otl_c,
                        lnpi: lnpi_c,
                        lneff: lneff_c,
                        lndiseq: lndiseq_c,
                    };
                    let local_worst = process_chunk::<L, HAS_MISSING, COMPUTE_DIAG>(
                        layout,
                        start,
                        &sst_in[start..end],
                        &psl_in[start..end],
                        precomp,
                        temp_in,
                        mixing_ratio_in,
                        num_levels,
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
            .par_chunks_mut(chunk_size)
            .zip(max_wind.par_chunks_mut(chunk_size))
            .enumerate()
            .for_each_init(
                || PiScratch::new(precomp.effective_num_points_full),
                |scratch, (chunk_idx, (p_c, w_c))| {
                    let start = chunk_idx * chunk_size;
                    let end = start + p_c.len();
                    let local_worst = process_chunk::<L, HAS_MISSING, COMPUTE_DIAG>(
                        layout,
                        start,
                        &sst_in[start..end],
                        &psl_in[start..end],
                        precomp,
                        temp_in,
                        mixing_ratio_in,
                        num_levels,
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
    if worst >= 0 {
        worst
    } else {
        1
    }
}

#[allow(clippy::too_many_arguments)]
fn run_with_layout<L: GridColumnLayout>(
    layout: L,
    n_points: usize,
    n_total: usize,
    pressure_levels: &[f32],
    sst_in: &[f32],
    psl_in: &[f32],
    temp_in: &[f32],
    mixing_ratio_in: &[f32],
    num_levels: usize,
    has_missing: bool,
    outflow_source_flag: i32,
    ckcd_value: f32,
    min_pressure: &mut [MaybeUninit<f32>],
    max_wind: &mut [MaybeUninit<f32>],
    diag: Option<DiagOutSlices<'_>>,
    shape_err: &'static str,
    diag_err: &'static str,
) -> Result<i32, String> {
    if num_levels == 0 || pressure_levels.len() != num_levels {
        return Err("pressure_levels must be non-empty and match num_levels".to_string());
    }
    if sst_in.len() != n_points
        || psl_in.len() != n_points
        || temp_in.len() != n_total
        || mixing_ratio_in.len() != n_total
        || min_pressure.len() != n_points
        || max_wind.len() != n_points
    {
        return Err(shape_err.to_string());
    }
    if let Some(ref d) = diag {
        if d.outflow_temp.len() != n_points
            || d.outflow_level.len() != n_points
            || d.lnpi.len() != n_points
            || d.lneff.len() != n_points
            || d.lndiseq.len() != n_points
        {
            return Err(diag_err.to_string());
        }
    }
    if n_points == 0 {
        return Ok(1);
    }

    let precomp = PrecomputedLevels::new(pressure_levels);
    let err = match (has_missing, diag.is_some()) {
        (false, false) => dispatch_grid_mode::<L, false, false>(
            layout,
            sst_in,
            psl_in,
            &precomp,
            temp_in,
            mixing_ratio_in,
            num_levels,
            outflow_source_flag,
            ckcd_value,
            min_pressure,
            max_wind,
            diag,
        ),
        (true, false) => dispatch_grid_mode::<L, true, false>(
            layout,
            sst_in,
            psl_in,
            &precomp,
            temp_in,
            mixing_ratio_in,
            num_levels,
            outflow_source_flag,
            ckcd_value,
            min_pressure,
            max_wind,
            diag,
        ),
        (false, true) => dispatch_grid_mode::<L, false, true>(
            layout,
            sst_in,
            psl_in,
            &precomp,
            temp_in,
            mixing_ratio_in,
            num_levels,
            outflow_source_flag,
            ckcd_value,
            min_pressure,
            max_wind,
            diag,
        ),
        (true, true) => dispatch_grid_mode::<L, true, true>(
            layout,
            sst_in,
            psl_in,
            &precomp,
            temp_in,
            mixing_ratio_in,
            num_levels,
            outflow_source_flag,
            ckcd_value,
            min_pressure,
            max_wind,
            diag,
        ),
    };
    Ok(err)
}

#[allow(clippy::too_many_arguments)]
fn run_gridded_3d_f(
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
    diag: Option<DiagOutSlices<'_>>,
) -> Result<i32, String> {
    let n_cols = nlat
        .checked_mul(nlon)
        .ok_or_else(|| "grid size overflow".to_string())?;
    let n_3d = n_cols
        .checked_mul(num_levels)
        .ok_or_else(|| "3D array size overflow".to_string())?;
    run_with_layout(
        Layout3DF { num_levels },
        n_cols,
        n_3d,
        pressure_levels,
        sst_in,
        psl_in,
        temp_in,
        mixing_ratio_in,
        num_levels,
        has_missing,
        outflow_source_flag,
        ckcd_value,
        min_pressure,
        max_wind,
        diag,
        "input/output slice lengths do not match (nlat, nlon, num_levels)",
        "diagnostic output slice lengths do not match (nlat, nlon)",
    )
}

#[allow(clippy::too_many_arguments)]
fn run_gridded_3d_c(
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
    diag: Option<DiagOutSlices<'_>>,
) -> Result<i32, String> {
    let n_plane = nlat
        .checked_mul(nlon)
        .ok_or_else(|| "grid size overflow".to_string())?;
    let n_3d = n_plane
        .checked_mul(num_levels)
        .ok_or_else(|| "3D array size overflow".to_string())?;
    run_with_layout(
        Layout3DC { n_plane },
        n_plane,
        n_3d,
        pressure_levels,
        sst_in,
        psl_in,
        temp_in,
        mixing_ratio_in,
        num_levels,
        has_missing,
        outflow_source_flag,
        ckcd_value,
        min_pressure,
        max_wind,
        diag,
        "input/output slice lengths do not match (nlat, nlon, num_levels)",
        "diagnostic output slice lengths do not match (nlat, nlon)",
    )
}

#[allow(clippy::too_many_arguments)]
fn run_gridded_4d_f(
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
    diag: Option<DiagOutSlices<'_>>,
) -> Result<i32, String> {
    let n_surf = num_times
        .checked_mul(nlat)
        .and_then(|v| v.checked_mul(nlon))
        .ok_or_else(|| "4D surface array size overflow".to_string())?;
    let n_4d = n_surf
        .checked_mul(num_levels)
        .ok_or_else(|| "4D array size overflow".to_string())?;
    let col_stride = num_levels
        .checked_mul(num_times)
        .ok_or_else(|| "4D stride overflow".to_string())?;
    run_with_layout(
        Layout4DF {
            col_stride,
            num_times,
        },
        n_surf,
        n_4d,
        pressure_levels,
        sst_in,
        psl_in,
        temp_in,
        mixing_ratio_in,
        num_levels,
        has_missing,
        outflow_source_flag,
        ckcd_value,
        min_pressure,
        max_wind,
        diag,
        "input/output slice lengths do not match (num_times, num_levels, nlat, nlon)",
        "diagnostic output slice lengths do not match (num_times, nlat, nlon)",
    )
}

#[allow(clippy::too_many_arguments)]
fn run_gridded_4d_c(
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
    diag: Option<DiagOutSlices<'_>>,
) -> Result<i32, String> {
    let n_plane = nlat
        .checked_mul(nlon)
        .ok_or_else(|| "4D plane size overflow".to_string())?;
    let n_surf = num_times
        .checked_mul(n_plane)
        .ok_or_else(|| "4D surface array size overflow".to_string())?;
    let time_stride = num_levels
        .checked_mul(n_plane)
        .ok_or_else(|| "4D stride overflow".to_string())?;
    let n_4d = n_surf
        .checked_mul(num_levels)
        .ok_or_else(|| "4D array size overflow".to_string())?;
    run_with_layout(
        Layout4DC {
            time_stride,
            n_plane,
        },
        n_surf,
        n_4d,
        pressure_levels,
        sst_in,
        psl_in,
        temp_in,
        mixing_ratio_in,
        num_levels,
        has_missing,
        outflow_source_flag,
        ckcd_value,
        min_pressure,
        max_wind,
        diag,
        "input/output slice lengths do not match (num_times, num_levels, nlat, nlon)",
        "diagnostic output slice lengths do not match (num_times, nlat, nlon)",
    )
}

// ============================================================================
// Public F-order Entrypoints (backward-compatible)
// ============================================================================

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
    run_gridded_3d_f(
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
    run_gridded_3d_f(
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
    let err = run_gridded_3d_f(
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
    let err = run_gridded_3d_f(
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
    run_gridded_4d_f(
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
    run_gridded_4d_f(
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
    let err = run_gridded_4d_f(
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
    let err = run_gridded_4d_f(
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

// ============================================================================
// Public Zero-Copy C-order Entrypoints (3D `(k, lat, lon)` / 4D `(t, k, lat, lon)`)
// ============================================================================

/// Compute 3D gridded PI directly on C-contiguous arrays `(num_levels, nlat, nlon)` into C-order slices.
///
/// # Errors
/// Returns an error string if input or output dimensions are inconsistent.
#[allow(clippy::too_many_arguments)]
pub fn calculate_pi_gridded_data_c_uninit(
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
    run_gridded_3d_c(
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

/// Compute 3D gridded PI with missing values directly on C-contiguous arrays into C-order slices.
///
/// # Errors
/// Returns an error string if input or output dimensions are inconsistent.
#[allow(clippy::too_many_arguments)]
pub fn calculate_pi_gridded_with_missing_c_uninit(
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
    run_gridded_3d_c(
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

/// Compute 3D gridded PI + diagnostics directly on C-contiguous arrays into C-order slices.
///
/// # Errors
/// Returns an error string if input or output dimensions are inconsistent.
#[allow(clippy::too_many_arguments)]
pub fn calculate_pi_gridded_diagnostics_c_uninit(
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
    let err = run_gridded_3d_c(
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

/// Compute 3D gridded PI + diagnostics with missing values on C-contiguous arrays into C-order slices.
///
/// # Errors
/// Returns an error string if input or output dimensions are inconsistent.
#[allow(clippy::too_many_arguments)]
pub fn calculate_pi_gridded_diagnostics_with_missing_c_uninit(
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
    let err = run_gridded_3d_c(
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

/// Compute 4D gridded PI directly on C-contiguous arrays `(num_times, num_levels, nlat, nlon)` into C-order slices.
///
/// # Errors
/// Returns an error string if input or output dimensions are inconsistent.
#[allow(clippy::too_many_arguments)]
pub fn calculate_pi_4d_data_c_uninit(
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
    run_gridded_4d_c(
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

/// Compute 4D gridded PI with missing values on C-contiguous arrays into C-order slices.
///
/// # Errors
/// Returns an error string if input or output dimensions are inconsistent.
#[allow(clippy::too_many_arguments)]
pub fn calculate_pi_4d_with_missing_c_uninit(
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
    run_gridded_4d_c(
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

/// Compute 4D gridded PI + diagnostics directly on C-contiguous arrays into C-order slices.
///
/// # Errors
/// Returns an error string if input or output dimensions are inconsistent.
#[allow(clippy::too_many_arguments)]
pub fn calculate_pi_4d_diagnostics_c_uninit(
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
    let err = run_gridded_4d_c(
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

/// Compute 4D gridded PI + diagnostics with missing values on C-contiguous arrays into C-order slices.
///
/// # Errors
/// Returns an error string if input or output dimensions are inconsistent.
#[allow(clippy::too_many_arguments)]
pub fn calculate_pi_4d_diagnostics_with_missing_c_uninit(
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
    let err = run_gridded_4d_c(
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

// ============================================================================
// Legacy `_into` wrappers
// ============================================================================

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
