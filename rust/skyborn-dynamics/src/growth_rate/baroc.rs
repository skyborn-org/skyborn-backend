//! Baroclinic Eady normal-mode growth-rate kernels (1D and batched parallel profiles).

use std::f64::consts::PI;
use std::mem::MaybeUninit;

use skyborn_core::parallel::{par_try_for_each_init, DisjointChunksMut};
use skyborn_core::PAR_WORK_THRESHOLD;

use super::barot::{apply_centered_running_mean_unchecked, PreparedSourcePressure};
use super::{
    max_non_nan, solve_wavenumber_spectrum, try_resize_vec, validate_wavenumber_count,
    Baroc1dScratch, BarocProfileScratch, OutSlot, ProfileMatrixView, GAS_CONSTANT_DRY, KAPPA,
    REFERENCE_PRESSURE_PA, WAVENUMBER_STEP,
};

pub(super) fn finalize_baroc_growth_with_scratch(
    growth: &[f64],
    smooth_window: i32,
    growth_used: &mut [f64],
) -> (f64, i32) {
    apply_centered_running_mean_unchecked(growth, smooth_window, growth_used);

    let mut last_turn: Option<usize> = None;
    for i in 0..growth_used.len().saturating_sub(1) {
        let g0 = growth_used[i];
        let g1 = growth_used[i + 1];
        if g0.is_nan() || g1.is_nan() {
            continue;
        }
        if g0 - g1 > 0.0 {
            last_turn = Some(i);
        }
    }

    let Some(lt) = last_turn else {
        return (f64::NAN, 300);
    };

    match max_non_nan(&growth_used[..=lt + 1]) {
        Some(v) => (v, 0),
        None => (f64::NAN, 301),
    }
}

#[allow(clippy::too_many_arguments)]
fn dbaroc_growth_rate_1d_impl(
    u: &[f64],
    theta: &[f64],
    pressure: &[f64],
    temperature: &[f64],
    f_cor: f64,
    beta: f64,
    smooth_window: i32,
    wavenumber_mode: i32,
    wavenumber_count: i32,
    zonal_length: f64,
    scratch: &mut Baroc1dScratch,
    allow_k_par: bool,
) -> Result<(f64, i32), String> {
    let nlev = u.len();
    if nlev < 3 {
        return Ok((f64::NAN, 1));
    }
    if smooth_window < 1 {
        return Ok((f64::NAN, 2));
    }
    if wavenumber_count < 2 {
        return Ok((f64::NAN, 3));
    }
    validate_wavenumber_count(wavenumber_count)?;
    if wavenumber_mode != 1 && wavenumber_mode != 2 {
        return Ok((f64::NAN, 4));
    }
    if wavenumber_mode == 2 && zonal_length <= 0.0 {
        return Ok((f64::NAN, 5));
    }

    let nw = usize::try_from(wavenumber_count).unwrap_or(0);
    let off = nlev - 1;
    try_resize_vec(&mut scratch.dz1, off, 0.0, "Baroc1dScratch::dz1")?;
    try_resize_vec(&mut scratch.dz2, nlev, 0.0, "Baroc1dScratch::dz2")?;
    try_resize_vec(&mut scratch.rho, nlev, 0.0, "Baroc1dScratch::rho")?;
    try_resize_vec(&mut scratch.nz, off, 0.0, "Baroc1dScratch::nz")?;
    try_resize_vec(
        &mut scratch.a_diag_linear,
        nlev,
        0.0,
        "Baroc1dScratch::a_diag_linear",
    )?;
    try_resize_vec(
        &mut scratch.a_lower_coeff,
        off,
        0.0,
        "Baroc1dScratch::a_lower_coeff",
    )?;
    try_resize_vec(
        &mut scratch.a_upper_coeff,
        off,
        0.0,
        "Baroc1dScratch::a_upper_coeff",
    )?;
    try_resize_vec(
        &mut scratch.b_diag_base,
        nlev,
        0.0,
        "Baroc1dScratch::b_diag_base",
    )?;
    try_resize_vec(
        &mut scratch.b_lower_coeff,
        off,
        0.0,
        "Baroc1dScratch::b_lower_coeff",
    )?;
    try_resize_vec(
        &mut scratch.b_upper_coeff,
        off,
        0.0,
        "Baroc1dScratch::b_upper_coeff",
    )?;
    try_resize_vec(&mut scratch.growth, nw, f64::NAN, "Baroc1dScratch::growth")?;
    try_resize_vec(
        &mut scratch.growth_smoothed,
        nw,
        0.0,
        "Baroc1dScratch::growth_smoothed",
    )?;

    for i in 0..off {
        scratch.dz1[i] = (pressure[i + 1] + pressure[i]) * 0.5;
    }
    scratch.dz2[0] = pressure[1] - pressure[0];
    for i in 1..off {
        scratch.dz2[i] = scratch.dz1[i] - scratch.dz1[i - 1];
    }
    scratch.dz2[off] = pressure[off] - pressure[off - 1];

    let f2 = f_cor * f_cor;
    for i in 0..nlev {
        scratch.rho[i] = pressure[i] / (GAS_CONSTANT_DRY * temperature[i]);
    }
    for i in 0..off {
        scratch.nz[i] = -((theta[i + 1] - theta[i]) / (scratch.rho[i] * theta[i]));
    }

    let dz2 = &scratch.dz2;
    let inv_nz = &mut scratch.rho; // Reuse `rho[..off]` for `1.0 / nz[i]`
    for i in 0..off {
        inv_nz[i] = 1.0 / scratch.nz[i];
    }

    let f2_d0 = f2 / dz2[0];
    let inv_nz0 = inv_nz[0];
    scratch.a_diag_linear[0] = beta + u[0] * f2_d0 * (-inv_nz0) - f2_d0 * ((u[1] - u[0]) * inv_nz0);
    scratch.b_diag_base[0] = f2_d0 * (-inv_nz0);
    scratch.a_upper_coeff[0] = u[0] * f2_d0 * inv_nz0;
    scratch.b_upper_coeff[0] = f2_d0 * inv_nz0;

    for n in 1..off {
        let f2_dn = f2 / dz2[n];
        let inv_nzm = inv_nz[n - 1];
        let inv_nzp = inv_nz[n];
        scratch.a_lower_coeff[n - 1] = u[n] * f2_dn * inv_nzm;
        scratch.a_upper_coeff[n] = u[n] * f2_dn * inv_nzp;
        scratch.a_diag_linear[n] = beta + u[n] * f2_dn * (-inv_nzm - inv_nzp)
            - f2_dn * (((u[n - 1] - u[n]) * inv_nzm) - ((u[n] - u[n + 1]) * inv_nzp));
        scratch.b_lower_coeff[n - 1] = f2_dn * inv_nzm;
        scratch.b_upper_coeff[n] = f2_dn * inv_nzp;
        scratch.b_diag_base[n] = f2_dn * (-inv_nzm - inv_nzp);
    }

    let f2_dlast = f2 / dz2[off];
    let inv_nzlast = inv_nz[off - 1];
    scratch.a_lower_coeff[off - 1] = u[off] * f2_dlast * inv_nzlast;
    scratch.b_lower_coeff[off - 1] = f2_dlast * inv_nzlast;
    scratch.a_diag_linear[off] =
        beta + u[off] * f2_dlast * (-inv_nzlast) - f2_dlast * ((u[off - 1] - u[off]) * inv_nzlast);
    scratch.b_diag_base[off] = f2_dlast * (-inv_nzlast);

    let wavenumber_factor = if wavenumber_mode == 1 {
        WAVENUMBER_STEP
    } else {
        2.0 * PI / zonal_length
    };

    solve_wavenumber_spectrum(
        nlev,
        u,
        &scratch.a_diag_linear,
        &scratch.a_lower_coeff,
        &scratch.a_upper_coeff,
        &scratch.b_diag_base,
        &scratch.b_lower_coeff,
        &scratch.b_upper_coeff,
        wavenumber_factor,
        &mut scratch.growth[..nw],
        if allow_k_par {
            None
        } else {
            Some(&mut scratch.qz)
        },
    );

    Ok(finalize_baroc_growth_with_scratch(
        &scratch.growth[..nw],
        smooth_window,
        &mut scratch.growth_smoothed[..nw],
    ))
}

/// Computes the Chemke-style baroclinic growth rate for a single vertical profile.
///
/// Returns `(max_growth, ier)` matching `growth_rate_kernels.f90::dbaroc_growth_rate_1d`:
/// `0` on success, `1..=5` on invalid input parameters, `300` when no turning point is found,
/// and `301` when no valid sample remains after smoothing.
#[allow(clippy::too_many_arguments)]
pub fn dbaroc_growth_rate_1d(
    u: &[f64],
    theta: &[f64],
    pressure: &[f64],
    temperature: &[f64],
    f_cor: f64,
    beta: f64,
    smooth_window: i32,
    wavenumber_mode: i32,
    wavenumber_count: i32,
    zonal_length: f64,
) -> Result<(f64, i32), String> {
    let nlev = u.len();
    if theta.len() != nlev || pressure.len() != nlev || temperature.len() != nlev {
        return Err("all 1D inputs must have the same length".to_string());
    }
    validate_wavenumber_count(wavenumber_count)?;
    let nw = if wavenumber_count >= 2 {
        usize::try_from(wavenumber_count).unwrap_or(0)
    } else {
        0
    };
    let mut scratch = Baroc1dScratch::with_capacities(nlev, nw)?;
    dbaroc_growth_rate_1d_impl(
        u,
        theta,
        pressure,
        temperature,
        f_cor,
        beta,
        smooth_window,
        wavenumber_mode,
        wavenumber_count,
        zonal_length,
        &mut scratch,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn solve_one_profile(
    col: usize,
    u_input: &ProfileMatrixView<'_>,
    temperature_input: &ProfileMatrixView<'_>,
    prep_source: &PreparedSourcePressure,
    target_pressure: &ProfileMatrixView<'_>,
    f_cor: f64,
    beta: f64,
    smooth_window: i32,
    wavenumber_mode: i32,
    wavenumber_count: i32,
    zonal_length: f64,
    scratch: &mut BarocProfileScratch,
    allow_k_par: bool,
) -> Result<(f64, i32), String> {
    let nlev_in = u_input.nlev;
    let nlev_out = target_pressure.nlev;

    let u_src: &[f64] = if u_input.is_f_order {
        let off = col * nlev_in;
        &u_input.data[off..off + nlev_in]
    } else {
        u_input.copy_column_into(col, &mut scratch.u_in_col)?;
        &scratch.u_in_col
    };

    let t_src: &[f64] = if temperature_input.is_f_order {
        let off = col * nlev_in;
        &temperature_input.data[off..off + nlev_in]
    } else {
        temperature_input.copy_column_into(col, &mut scratch.t_in_col)?;
        &scratch.t_in_col
    };

    let p_target: &[f64] = if target_pressure.is_f_order {
        let off = col * nlev_out;
        &target_pressure.data[off..off + nlev_out]
    } else {
        target_pressure.copy_column_into(col, &mut scratch.p_target_col)?;
        &scratch.p_target_col
    };

    try_resize_vec(
        &mut scratch.u_solver,
        nlev_out,
        0.0,
        "BarocProfileScratch::u_solver",
    )?;
    try_resize_vec(
        &mut scratch.temperature_solver,
        nlev_out,
        0.0,
        "BarocProfileScratch::temperature_solver",
    )?;
    let interp_err = prep_source.interp_pair_no_extrap(
        u_src,
        t_src,
        p_target,
        &mut scratch.u_solver,
        &mut scratch.temperature_solver,
    );
    if interp_err != 0 {
        return Ok((f64::NAN, 100));
    }

    try_resize_vec(
        &mut scratch.theta_solver,
        nlev_out,
        0.0,
        "BarocProfileScratch::theta_solver",
    )?;
    for idx in 0..nlev_out {
        scratch.theta_solver[idx] =
            scratch.temperature_solver[idx] * (REFERENCE_PRESSURE_PA / p_target[idx]).powf(KAPPA);
    }

    dbaroc_growth_rate_1d_impl(
        &scratch.u_solver,
        &scratch.theta_solver,
        p_target,
        &scratch.temperature_solver,
        f_cor,
        beta,
        smooth_window,
        wavenumber_mode,
        wavenumber_count,
        zonal_length,
        &mut scratch.baroc_1d,
        allow_k_par,
    )
}

#[allow(clippy::too_many_arguments)]
fn dbaroc_growth_rate_profiles_impl<G: OutSlot<f64>, I: OutSlot<i32>>(
    u_input: ProfileMatrixView<'_>,
    temperature_input: ProfileMatrixView<'_>,
    source_pressure: &[f64],
    target_pressure: ProfileMatrixView<'_>,
    f_cor: &[f64],
    beta: &[f64],
    interp_kind: i32,
    smooth_window: i32,
    wavenumber_mode: i32,
    wavenumber_count: i32,
    zonal_length: &[f64],
    growth: &mut [G],
    ier: &mut [I],
) -> Result<(), String> {
    u_input.validate("u_input")?;
    temperature_input.validate("temperature_input")?;
    target_pressure.validate("target_pressure")?;

    let nlev_in = u_input.nlev;
    let nprofile = u_input.nprofile;
    let nlev_out = target_pressure.nlev;

    if temperature_input.nlev != nlev_in || temperature_input.nprofile != nprofile {
        return Err("temperature_input shape must match u_input".to_string());
    }
    if target_pressure.nprofile != nprofile {
        return Err("target_pressure profile dimension must match u_input".to_string());
    }
    if source_pressure.len() != nlev_in {
        return Err("source_pressure length must match nlev_in".to_string());
    }
    if f_cor.len() != nprofile || beta.len() != nprofile || zonal_length.len() != nprofile {
        return Err("f_cor, beta, and zonal_length lengths must match nprofile".to_string());
    }
    if growth.len() != nprofile || ier.len() != nprofile {
        return Err("growth and ier output lengths must match nprofile".to_string());
    }
    validate_wavenumber_count(wavenumber_count)?;

    if nprofile == 0 {
        return Ok(());
    }

    let prep_source = PreparedSourcePressure::new(source_pressure, interp_kind);
    if !prep_source.valid {
        for (g_slot, i_slot) in growth.iter_mut().zip(ier.iter_mut()) {
            g_slot.put(f64::NAN);
            i_slot.put(100);
        }
        return Ok(());
    }

    let nw = if wavenumber_count >= 2 {
        usize::try_from(wavenumber_count).unwrap_or(0)
    } else {
        0
    };
    let work_per_profile = nw
        .max(1)
        .saturating_mul(nlev_out.max(1))
        .saturating_mul(nlev_out.max(1));
    let total_work = nprofile.saturating_mul(work_per_profile);

    if nprofile >= 4 && total_work >= PAR_WORK_THRESHOLD {
        let chunk_cols = (nprofile / 64).clamp(1, 8);
        let g_ch = DisjointChunksMut::new(growth, chunk_cols);
        let i_ch = DisjointChunksMut::new(ier, chunk_cols);
        par_try_for_each_init(
            g_ch.len(),
            || BarocProfileScratch::with_capacities(nlev_in, nlev_out, nw),
            |scratch_res, chunk_idx| -> Result<(), String> {
                let scratch = match scratch_res {
                    Ok(s) => s,
                    Err(err) => return Err(err.clone()),
                };
                let g_chunk = g_ch.take(chunk_idx);
                let i_chunk = i_ch.take(chunk_idx);
                let col_start = chunk_idx * chunk_cols;
                for (local, (g_slot, i_slot)) in
                    g_chunk.iter_mut().zip(i_chunk.iter_mut()).enumerate()
                {
                    let col = col_start + local;
                    let (g, code) = solve_one_profile(
                        col,
                        &u_input,
                        &temperature_input,
                        &prep_source,
                        &target_pressure,
                        f_cor[col],
                        beta[col],
                        smooth_window,
                        wavenumber_mode,
                        wavenumber_count,
                        zonal_length[col],
                        scratch,
                        false,
                    )?;
                    g_slot.put(g);
                    i_slot.put(code);
                }
                Ok(())
            },
        )?;
    } else {
        let mut scratch = BarocProfileScratch::with_capacities(nlev_in, nlev_out, nw)?;
        let allow_k_par = work_per_profile >= PAR_WORK_THRESHOLD;
        for col in 0..nprofile {
            let (g, code) = solve_one_profile(
                col,
                &u_input,
                &temperature_input,
                &prep_source,
                &target_pressure,
                f_cor[col],
                beta[col],
                smooth_window,
                wavenumber_mode,
                wavenumber_count,
                zonal_length[col],
                &mut scratch,
                allow_k_par,
            )?;
            growth[col].put(g);
            ier[col].put(code);
        }
    }

    Ok(())
}

/// Computes Chemke-style baroclinic growth rates for multiple independent atmospheric
/// profiles using Fortran column-major `(nlev, nprofile)` flat input buffers.
#[allow(clippy::too_many_arguments)]
pub fn dbaroc_growth_rate_profiles(
    u_input: &[f64],
    temperature_input: &[f64],
    source_pressure: &[f64],
    target_pressure: &[f64],
    f_cor: &[f64],
    beta: &[f64],
    interp_kind: i32,
    smooth_window: i32,
    wavenumber_mode: i32,
    wavenumber_count: i32,
    zonal_length: &[f64],
    growth: &mut [f64],
    ier: &mut [i32],
    nlev_in: usize,
    nprofile: usize,
    nlev_out: usize,
) -> Result<(), String> {
    dbaroc_growth_rate_profiles_impl(
        ProfileMatrixView::from_f_order(u_input, nlev_in, nprofile),
        ProfileMatrixView::from_f_order(temperature_input, nlev_in, nprofile),
        source_pressure,
        ProfileMatrixView::from_f_order(target_pressure, nlev_out, nprofile),
        f_cor,
        beta,
        interp_kind,
        smooth_window,
        wavenumber_mode,
        wavenumber_count,
        zonal_length,
        growth,
        ier,
    )
}

/// Computes batched baroclinic growth rates directly into uninitialized output buffers
/// with support for both Fortran-order and C-order 2D `(nlev, nprofile)` inputs.
///
/// When `Ok(())` is returned, every element of `growth` and `ier` has been initialized.
#[allow(clippy::too_many_arguments)]
pub fn dbaroc_growth_rate_profiles_layout_uninit(
    u_input: ProfileMatrixView<'_>,
    temperature_input: ProfileMatrixView<'_>,
    source_pressure: &[f64],
    target_pressure: ProfileMatrixView<'_>,
    f_cor: &[f64],
    beta: &[f64],
    interp_kind: i32,
    smooth_window: i32,
    wavenumber_mode: i32,
    wavenumber_count: i32,
    zonal_length: &[f64],
    growth: &mut [MaybeUninit<f64>],
    ier: &mut [MaybeUninit<i32>],
) -> Result<(), String> {
    dbaroc_growth_rate_profiles_impl(
        u_input,
        temperature_input,
        source_pressure,
        target_pressure,
        f_cor,
        beta,
        interp_kind,
        smooth_window,
        wavenumber_mode,
        wavenumber_count,
        zonal_length,
        growth,
        ier,
    )
}
