//! Tropical cyclone potential intensity (PI) and Emanuel CAPE kernels.
//!
//! Pure-Rust implementation matching Kerry Emanuel's `pcmin_2013` /
//! `tropical_cyclone_potential_intensity.f90` algorithm with `f64` internal
//! moist-adiabatic ascent and `f32` outer PI iteration, parallelized across
//! spatial/temporal grid points via `rayon`.

use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicI32, Ordering};

use rayon::prelude::*;
use skyborn_core::PAR_WORK_THRESHOLD;

/// Missing/undefined sentinel value used by the GPI/PI kernels (`-9.99e33`).
pub const UNDEF: f32 = -9.99e33_f32;

const PA_TO_MB: f32 = 0.01_f32;
const K_TO_C: f32 = -273.15_f32;
const KG_TO_G: f32 = 1000.0_f32;

const CKCD_SOLVER: f32 = 0.9_f32;
const SIG: f32 = 0.0_f32;
const B_EXPONENT: f32 = 2.0_f32;
const WIND_REDUCTION_FACTOR: f32 = 0.8_f32;

const ES0_COEFF: f32 = 6.112_f32;
const ES_A: f32 = 17.67_f32;
const ES_B: f32 = 243.5_f32;
const G_TO_DECIMAL: f32 = 0.001_f32;
const C_TO_K: f32 = 273.15_f32;

const RD_F32: f32 = 287.04_f32;
const INV_RD_F32: f32 = 1.0_f32 / RD_F32;
const EPS_CONST: f32 = 0.62197183_f32;
const INV_0622: f32 = 1.6077899_f32;

const PRESSURE_CONVERGENCE: f32 = 0.5_f32;
const MAX_PI_ITERATIONS: i32 = 200;
const MIN_PRESSURE_LIMIT: f32 = 400.0_f32;

const CPD: f64 = 1005.7;
const CL: f64 = 2500.0;
const CPVMCL: f64 = -630.0;
const RV: f64 = 461.5;
const RD: f64 = 287.04;
const EPS: f64 = RD / RV;
const ALV0: f64 = 2.501e6;
const RD_OVER_CPD: f64 = RD / CPD;
const INV_EPS: f64 = 1.0 / EPS;
const INV_RV: f64 = 1.0 / RV;
const MAG_CONST_A: f64 = 17.67;
const MAG_CONST_B: f64 = 243.5;
const MAG_BASE: f64 = 6.112;
const KELVIN_OFFSET: f64 = 273.15;
const TEMP_CONVERGENCE: f64 = 0.001;
const MAX_CAPE_ITERATIONS: i32 = 500;
const MIN_PRESSURE_THRESHOLD: f64 = 50.0;

/// Multiplier reflecting iterative CAPE cost per level when gating Rayon/GIL detach.
pub const GPI_WORK_FACTOR: usize = 8;
const COL_BLOCK: usize = 64;

/// Output of a single-parcel Emanuel CAPE calculation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CapeResult {
    /// Convective available potential energy `[J kg^-1]`.
    pub cape: f32,
    /// Outflow temperature at the level of neutral buoyancy `[K]`.
    pub outflow_temp: f32,
    /// Outflow pressure level at the level of neutral buoyancy `[mb]`.
    pub outflow_level: f32,
    /// Convergence/status flag (`1` = success, `0` = invalid parcel, `2` = non-convergence).
    pub error_flag: i32,
}

/// Output of a single-profile potential intensity calculation without diagnostics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PiProfileResult {
    /// Minimum central pressure `[mb]` (or [`UNDEF`] if uncomputable).
    pub min_pressure: f32,
    /// Maximum sustained surface wind speed `[m s^-1]` (or [`UNDEF`] if uncomputable).
    pub max_wind: f32,
    /// Status flag (`1` = success, `0` = insufficient SST or CAPE input, `2` = non-convergence).
    pub error_flag: i32,
}

/// Output of a potential intensity calculation including logarithmic decomposition diagnostics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PiDiagnosticsResult {
    /// Minimum central pressure `[mb]` (or [`UNDEF`]).
    pub min_pressure: f32,
    /// Maximum sustained surface wind speed `[m s^-1]` (or [`UNDEF`]).
    pub max_wind: f32,
    /// Status flag (`1` = success, `0` = invalid/cold, `2` = non-convergence).
    pub error_flag: i32,
    /// Outflow temperature `[K]` (or [`UNDEF`]).
    pub outflow_temp: f32,
    /// Outflow pressure level `[mb]` (or [`UNDEF`]).
    pub outflow_level: f32,
    /// `ln(V_max^2)` (or [`UNDEF`]).
    pub lnpi: f32,
    /// `ln((SST - T0) / T0)` thermodynamic efficiency term (or [`UNDEF`]).
    pub lneff: f32,
    /// `lnpi - lneff - lnckcd` disequilibrium term (or [`UNDEF`]).
    pub lndiseq: f32,
    /// `ln(Ck / Cd)` (or [`UNDEF`] if `ckcd_in <= 0`).
    pub lnckcd: f32,
}

struct PiScratch {
    temp_celsius: Vec<f32>,
    mixing_ratio_gkg: Vec<f32>,
    temp_kelvin: Vec<f32>,
    mixing_ratio_decimal: Vec<f32>,
    temp_dp: Vec<f64>,
    mixr_dp: Vec<f64>,
    pres_dp: Vec<f64>,
    env_tv: Vec<f64>,
    es_profile: Vec<f64>,
    p_layer_factor: Vec<f64>,
    vtdiff: Vec<f64>,
}

impl PiScratch {
    fn new(num_levels: usize) -> Self {
        Self {
            temp_celsius: vec![0.0_f32; num_levels],
            mixing_ratio_gkg: vec![0.0_f32; num_levels],
            temp_kelvin: vec![0.0_f32; num_levels],
            mixing_ratio_decimal: vec![0.0_f32; num_levels],
            temp_dp: vec![0.0_f64; num_levels],
            mixr_dp: vec![0.0_f64; num_levels],
            pres_dp: vec![0.0_f64; num_levels],
            env_tv: vec![0.0_f64; num_levels],
            es_profile: vec![0.0_f64; num_levels],
            p_layer_factor: vec![0.0_f64; num_levels],
            vtdiff: vec![0.0_f64; num_levels],
        }
    }
}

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

fn prepare_cape_environment(
    temp_profile: &[f32],
    mixing_ratio_profile: &[f32],
    pressure_profile: &[f32],
    num_points: usize,
    scratch: &mut PiScratch,
) {
    scratch.p_layer_factor[0] = 0.0_f64;
    for level in 0..num_points {
        let t_dp = temp_profile[level] as f64;
        let q_dp = mixing_ratio_profile[level] as f64;
        let p_dp = pressure_profile[level] as f64;
        scratch.temp_dp[level] = t_dp;
        scratch.mixr_dp[level] = q_dp;
        scratch.pres_dp[level] = p_dp;
        scratch.env_tv[level] = t_dp * (1.0 + q_dp * INV_EPS) / (1.0 + q_dp);
        let temp_celsius = t_dp - KELVIN_OFFSET;
        scratch.es_profile[level] =
            MAG_BASE * (MAG_CONST_A * temp_celsius / (MAG_CONST_B + temp_celsius)).exp();
    }
    for level in 1..num_points {
        let p_prev = scratch.pres_dp[level - 1];
        let p_curr = scratch.pres_dp[level];
        scratch.p_layer_factor[level] = RD * (p_prev - p_curr) / (p_curr + p_prev);
    }
}

fn cape_from_cached_environment(
    parcel_temp: f32,
    parcel_mixing_ratio: f32,
    parcel_pressure: f32,
    num_points: usize,
    buoyancy_param: f32,
    scratch: &mut PiScratch,
) -> CapeResult {
    let default_outflow_temp = scratch.temp_dp[0] as f32;
    let default_outflow_level = scratch.pres_dp[0] as f32;

    let parcel_temp_dp = parcel_temp as f64;
    let parcel_mixing_ratio_dp = parcel_mixing_ratio as f64;
    let parcel_pressure_dp = parcel_pressure as f64;
    let buoyancy_param_dp = buoyancy_param as f64;

    if parcel_mixing_ratio_dp < 1.0e-6 || parcel_temp_dp < 200.0 {
        return CapeResult {
            cape: 0.0,
            outflow_temp: default_outflow_temp,
            outflow_level: default_outflow_level,
            error_flag: 0,
        };
    }

    let parcel_temp_celsius = parcel_temp_dp - KELVIN_OFFSET;
    let saturation_pressure =
        MAG_BASE * (MAG_CONST_A * parcel_temp_celsius / (MAG_CONST_B + parcel_temp_celsius)).exp();
    let vapor_pressure =
        parcel_mixing_ratio_dp * parcel_pressure_dp / (EPS + parcel_mixing_ratio_dp);
    let relative_humidity = (vapor_pressure / saturation_pressure).min(1.0);
    let mut latent_heat = ALV0 + CPVMCL * parcel_temp_celsius;
    let cpd_plus_rcl = CPD + parcel_mixing_ratio_dp * CL;
    let reversible_entropy = cpd_plus_rcl * parcel_temp_dp.ln()
        - RD * (parcel_pressure_dp - vapor_pressure).ln()
        + latent_heat * parcel_mixing_ratio_dp / parcel_temp_dp
        - parcel_mixing_ratio_dp * RV * relative_humidity.ln();

    let chi = parcel_temp_dp / (1669.0 - 122.0 * relative_humidity - parcel_temp_dp);
    let lifted_condensation_pressure = parcel_pressure_dp * relative_humidity.powf(chi);

    let vtdiff = &mut scratch.vtdiff[..num_points];
    vtdiff.fill(0.0);

    // Dry adiabatic ascent below LCL
    for level in 0..num_points {
        let p = scratch.pres_dp[level];
        if p >= MIN_PRESSURE_THRESHOLD && p >= lifted_condensation_pressure {
            let parcel_temp_lifted = parcel_temp_dp * (p / parcel_pressure_dp).powf(RD_OVER_CPD);
            let parcel_mixing_ratio_lifted = parcel_mixing_ratio_dp;
            let virtual_temp_parcel = parcel_temp_lifted
                * (1.0 + parcel_mixing_ratio_lifted * INV_EPS)
                / (1.0 + parcel_mixing_ratio_lifted);
            vtdiff[level] = virtual_temp_parcel - scratch.env_tv[level];
        }
    }

    // Moist adiabatic ascent above LCL
    for level in 0..num_points {
        let p = scratch.pres_dp[level];
        if p < MIN_PRESSURE_THRESHOLD {
            break;
        }
        if p < lifted_condensation_pressure {
            let mut parcel_temp_lifted = scratch.temp_dp[level];
            let mut saturation_pressure_env = scratch.es_profile[level];
            let mut parcel_mixing_ratio_lifted =
                EPS * saturation_pressure_env / (p - saturation_pressure_env);

            let mut iteration_count = 0;
            let mut converged = false;

            while !converged && iteration_count < MAX_CAPE_ITERATIONS {
                iteration_count += 1;

                latent_heat = ALV0 + CPVMCL * (parcel_temp_lifted - KELVIN_OFFSET);
                let entropy_rate_temp = (CPD
                    + parcel_mixing_ratio_dp * CL
                    + latent_heat * latent_heat * parcel_mixing_ratio_lifted * INV_RV
                        / (parcel_temp_lifted * parcel_temp_lifted))
                    / parcel_temp_lifted;
                let vapor_pressure_parcel =
                    parcel_mixing_ratio_lifted * p / (EPS + parcel_mixing_ratio_lifted);
                let entropy_parcel = (CPD + parcel_mixing_ratio_dp * CL) * parcel_temp_lifted.ln()
                    - RD * (p - vapor_pressure_parcel).ln()
                    + latent_heat * parcel_mixing_ratio_lifted / parcel_temp_lifted;

                let adaptation_param = if iteration_count < 3 { 0.3 } else { 1.0 };
                let temp_new = parcel_temp_lifted
                    + adaptation_param * (reversible_entropy - entropy_parcel) / entropy_rate_temp;

                if (temp_new - parcel_temp_lifted).abs() <= TEMP_CONVERGENCE {
                    converged = true;
                } else {
                    parcel_temp_lifted = temp_new;
                    let temp_celsius = parcel_temp_lifted - KELVIN_OFFSET;
                    saturation_pressure_env =
                        MAG_BASE * (MAG_CONST_A * temp_celsius / (MAG_CONST_B + temp_celsius)).exp();

                    if saturation_pressure_env > (p - 1.0) || !saturation_pressure_env.is_finite() {
                        return CapeResult {
                            cape: 0.0,
                            outflow_temp: default_outflow_temp,
                            outflow_level: default_outflow_level,
                            error_flag: 2,
                        };
                    }

                    parcel_mixing_ratio_lifted =
                        EPS * saturation_pressure_env / (p - saturation_pressure_env);
                }
            }

            if !converged {
                return CapeResult {
                    cape: 0.0,
                    outflow_temp: default_outflow_temp,
                    outflow_level: default_outflow_level,
                    error_flag: 2,
                };
            }

            let mean_mixing_ratio = buoyancy_param_dp * parcel_mixing_ratio_lifted
                + (1.0 - buoyancy_param_dp) * parcel_mixing_ratio_dp;
            let virtual_temp_parcel = parcel_temp_lifted
                * (1.0 + parcel_mixing_ratio_lifted * INV_EPS)
                / (1.0 + mean_mixing_ratio);
            vtdiff[level] = virtual_temp_parcel - scratch.env_tv[level];
        }
    }

    let mut level_neutral_buoyancy = 0usize;
    for level in (0..num_points).rev() {
        if vtdiff[level] > 0.0 {
            level_neutral_buoyancy = level;
            break;
        }
    }

    if level_neutral_buoyancy == 0 {
        return CapeResult {
            cape: 0.0,
            outflow_temp: default_outflow_temp,
            outflow_level: 0.0,
            error_flag: 1,
        };
    }

    let mut positive_area = 0.0_f64;
    let mut negative_area = 0.0_f64;
    for level in 1..=level_neutral_buoyancy {
        let pressure_factor = (vtdiff[level] + vtdiff[level - 1]) * scratch.p_layer_factor[level];
        positive_area += pressure_factor.max(0.0);
        negative_area -= pressure_factor.min(0.0);
    }

    let p0 = scratch.pres_dp[0];
    let pressure_factor = RD * (parcel_pressure_dp - p0) / (parcel_pressure_dp + p0);
    positive_area += pressure_factor * vtdiff[0].max(0.0);
    negative_area -= pressure_factor * vtdiff[0].min(0.0);

    let mut area_above_lnb = 0.0_f64;
    let mut outflow_temp_dp = scratch.temp_dp[level_neutral_buoyancy];
    let mut outflow_level_dp = scratch.pres_dp[level_neutral_buoyancy];

    if level_neutral_buoyancy + 1 < num_points {
        let lnb = level_neutral_buoyancy;
        let p_lnb = scratch.pres_dp[lnb];
        let p_next = scratch.pres_dp[lnb + 1];
        let v_lnb = vtdiff[lnb];
        let v_next = vtdiff[lnb + 1];
        let pressure_lnb = (p_next * v_lnb - p_lnb * v_next) / (v_lnb - v_next);
        area_above_lnb = RD * v_lnb * (p_lnb - pressure_lnb) / (p_lnb + pressure_lnb);
        let temp_lnb = (scratch.temp_dp[lnb] * (pressure_lnb - p_next)
            + scratch.temp_dp[lnb + 1] * (p_lnb - pressure_lnb))
            / (p_lnb - p_next);
        outflow_temp_dp = temp_lnb;
        outflow_level_dp = pressure_lnb;
    }

    let cape_value = (positive_area + area_above_lnb - negative_area).max(0.0) as f32;
    CapeResult {
        cape: cape_value,
        outflow_temp: outflow_temp_dp as f32,
        outflow_level: outflow_level_dp as f32,
        error_flag: 1,
    }
}

/// Compute Emanuel CAPE and outflow level for one parcel and environmental profile.
///
/// Mirrors the Fortran `CAPE` subroutine (`pcmin_2013` formulation).
///
/// # Errors
/// Returns an error string if profile slices differ in length or `num_points` is out of range.
#[allow(clippy::too_many_arguments)]
pub fn cape(
    parcel_temp: f32,
    parcel_mixing_ratio: f32,
    parcel_pressure: f32,
    temp_profile: &[f32],
    mixing_ratio_profile: &[f32],
    pressure_profile: &[f32],
    num_points: usize,
    buoyancy_param: f32,
) -> Result<CapeResult, String> {
    let array_size = temp_profile.len();
    if mixing_ratio_profile.len() != array_size || pressure_profile.len() != array_size {
        return Err("CAPE profile inputs must share the same length".to_string());
    }
    if num_points < 1 || num_points > array_size {
        return Err("num_points must be between 1 and the profile length".to_string());
    }
    let mut scratch = PiScratch::new(num_points);
    prepare_cape_environment(
        temp_profile,
        mixing_ratio_profile,
        pressure_profile,
        num_points,
        &mut scratch,
    );
    Ok(cape_from_cached_environment(
        parcel_temp,
        parcel_mixing_ratio,
        parcel_pressure,
        num_points,
        buoyancy_param,
        &mut scratch,
    ))
}

#[allow(clippy::too_many_arguments)]
fn calculate_pi_core_from_scratch(
    sst_celsius: f32,
    psl_mb: f32,
    pressure_levels: &[f32],
    valid_start: usize,
    num_levels: usize,
    outflow_source_flag: i32,
    ckcd_in: f32,
    scratch: &mut PiScratch,
) -> PiDiagnosticsResult {
    let num_points = num_levels - valid_start;

    let mut outflow_temp = UNDEF;
    let mut outflow_level = UNDEF;
    let mut lnpi = UNDEF;
    let mut lneff = UNDEF;
    let mut lndiseq = UNDEF;
    let mut lnckcd = UNDEF;
    let mut has_valid_lnckcd = false;

    if ckcd_in > 0.0_f32 {
        lnckcd = ckcd_in.ln();
        has_valid_lnckcd = true;
    }

    let sst_kelvin = sst_celsius + C_TO_K;
    let saturation_vapor_pressure =
        ES0_COEFF * (ES_A * sst_celsius / (ES_B + sst_celsius)).exp();

    for i in 0..num_points {
        let src_idx = valid_start + i;
        scratch.mixing_ratio_decimal[i] =
            (scratch.mixing_ratio_gkg[src_idx] * G_TO_DECIMAL).max(0.0_f32);
        scratch.temp_kelvin[i] = scratch.temp_celsius[src_idx] + C_TO_K;
    }

    let mut top_idx = 0usize;
    let mut top_diff = (pressure_levels[0] - 50.0_f32).abs();
    for (i, &p) in pressure_levels.iter().enumerate().take(num_points).skip(1) {
        let level_diff = (p - 50.0_f32).abs();
        if level_diff < top_diff {
            top_diff = level_diff;
            top_idx = i;
        }
    }
    let effective_num_points = top_idx.max(1);

    // Copy temperature/mixing-ratio slices locally only via split borrows or direct helper
    scratch.p_layer_factor[0] = 0.0_f64;
    for level in 0..effective_num_points {
        let t_dp = scratch.temp_kelvin[level] as f64;
        let q_dp = scratch.mixing_ratio_decimal[level] as f64;
        let p_dp = pressure_levels[level] as f64;
        scratch.temp_dp[level] = t_dp;
        scratch.mixr_dp[level] = q_dp;
        scratch.pres_dp[level] = p_dp;
        scratch.env_tv[level] = t_dp * (1.0 + q_dp * INV_EPS) / (1.0 + q_dp);
        let temp_celsius = t_dp - KELVIN_OFFSET;
        scratch.es_profile[level] =
            MAG_BASE * (MAG_CONST_A * temp_celsius / (MAG_CONST_B + temp_celsius)).exp();
    }
    for level in 1..effective_num_points {
        let p_prev = scratch.pres_dp[level - 1];
        let p_curr = scratch.pres_dp[level];
        scratch.p_layer_factor[level] = RD * (p_prev - p_curr) / (p_curr + p_prev);
    }

    let t0 = scratch.temp_kelvin[0];
    let q0 = scratch.mixing_ratio_decimal[0];
    let p0 = pressure_levels[0];

    let max_wind = 0.0_f32;
    let min_pressure = psl_mb;

    let env_cape =
        cape_from_cached_environment(t0, q0, p0, effective_num_points, SIG, scratch);
    if env_cape.error_flag != 1 {
        return PiDiagnosticsResult {
            min_pressure,
            max_wind,
            error_flag: env_cape.error_flag,
            outflow_temp,
            outflow_level,
            lnpi,
            lneff,
            lndiseq,
            lnckcd,
        };
    }
    let cape_environmental = env_cape.cape;

    let mut np = 0_i32;
    let mut pm = 970.0_f32;
    let mut pmold = pm;
    let mut pnew = 0.0_f32;

    let mut cape_max_wind_radius = 0.0_f32;
    let mut cape_saturated = 0.0_f32;
    let mut rat = 0.0_f32;
    let mut tvav = 0.0_f32;

    while (pnew - pmold).abs() > PRESSURE_CONVERGENCE {
        let parcel_pressure = pm.min(1000.0_f32);
        let parcel_mixing_ratio =
            EPS_CONST * q0 * psl_mb / (parcel_pressure * (EPS_CONST + q0) - q0 * psl_mb);

        let mw_cape = cape_from_cached_environment(
            t0,
            parcel_mixing_ratio,
            parcel_pressure,
            effective_num_points,
            SIG,
            scratch,
        );
        if mw_cape.error_flag != 1 {
            return PiDiagnosticsResult {
                min_pressure,
                max_wind,
                error_flag: mw_cape.error_flag,
                outflow_temp,
                outflow_level,
                lnpi,
                lneff,
                lndiseq,
                lnckcd,
            };
        }
        cape_max_wind_radius = mw_cape.cape;

        let saturation_mixing_ratio =
            EPS_CONST * saturation_vapor_pressure / (parcel_pressure - saturation_vapor_pressure);

        let sat_cape = cape_from_cached_environment(
            sst_kelvin,
            saturation_mixing_ratio,
            parcel_pressure,
            effective_num_points,
            SIG,
            scratch,
        );
        if sat_cape.error_flag != 1 {
            return PiDiagnosticsResult {
                min_pressure,
                max_wind,
                error_flag: sat_cape.error_flag,
                outflow_temp,
                outflow_level,
                lnpi,
                lneff,
                lndiseq,
                lnckcd,
            };
        }
        cape_saturated = sat_cape.cape;

        if outflow_source_flag == 1 {
            outflow_temp = mw_cape.outflow_temp;
            outflow_level = mw_cape.outflow_level;
        } else {
            outflow_temp = sat_cape.outflow_temp;
            outflow_level = sat_cape.outflow_level;
        }

        rat = sst_kelvin / outflow_temp;
        let tv0 = t0 * (1.0_f32 + q0 * INV_0622) / (1.0_f32 + q0);
        let tvsst = sst_kelvin * (1.0_f32 + saturation_mixing_ratio * INV_0622)
            / (1.0_f32 + saturation_mixing_ratio);
        tvav = 0.5_f32 * (tv0 + tvsst);
        let mut cat = (cape_max_wind_radius - cape_environmental)
            + 0.5_f32 * CKCD_SOLVER * rat * (cape_saturated - cape_max_wind_radius);
        cat = cat.max(0.0_f32);
        pnew = psl_mb * (-cat * INV_RD_F32 / tvav).exp();
        pmold = pm;
        pm = pnew;
        np += 1;

        if np > MAX_PI_ITERATIONS || pm < MIN_PRESSURE_LIMIT {
            return PiDiagnosticsResult {
                min_pressure: UNDEF,
                max_wind: UNDEF,
                error_flag: 2,
                outflow_temp: UNDEF,
                outflow_level: UNDEF,
                lnpi,
                lneff,
                lndiseq,
                lnckcd,
            };
        }
    }

    let catfac = 0.5_f32 * (1.0_f32 + 1.0_f32 / B_EXPONENT);
    let mut cat = (cape_max_wind_radius - cape_environmental)
        + CKCD_SOLVER * rat * catfac * (cape_saturated - cape_max_wind_radius);
    cat = cat.max(0.0_f32);
    let min_pressure = psl_mb * (-cat * INV_RD_F32 / tvav).exp();
    let fac = (cape_saturated - cape_max_wind_radius).max(0.0_f32);
    let max_wind = WIND_REDUCTION_FACTOR * (CKCD_SOLVER * rat * fac).sqrt();

    let mut has_valid_lnpi = false;
    let mut has_valid_lneff = false;

    if outflow_temp > 0.0_f32 && sst_kelvin > outflow_temp {
        let efficiency = (sst_kelvin - outflow_temp) / outflow_temp;
        if efficiency > 0.0_f32 {
            lneff = efficiency.ln();
            has_valid_lneff = true;
        }
    }

    if max_wind > 0.0_f32 {
        lnpi = 2.0_f32 * max_wind.ln();
        has_valid_lnpi = true;
    }

    if has_valid_lnpi && has_valid_lneff && has_valid_lnckcd {
        lndiseq = lnpi - lneff - lnckcd;
    }

    PiDiagnosticsResult {
        min_pressure,
        max_wind,
        error_flag: 1,
        outflow_temp,
        outflow_level,
        lnpi,
        lneff,
        lndiseq,
        lnckcd,
    }
}

/// Calculate tropical cyclone potential intensity for a single atmospheric profile.
///
/// Matches Fortran `calculate_pi_single_profile`.
///
/// # Errors
/// Returns an error string if slice lengths differ or `actual_levels` is out of range.
pub fn calculate_pi_single_profile(
    sst_in: f32,
    psl_in: f32,
    pressure_levels: &[f32],
    temp_in: &[f32],
    mixing_ratio_in: &[f32],
    actual_levels: usize,
) -> Result<PiProfileResult, String> {
    let num_levels = pressure_levels.len();
    if temp_in.len() != num_levels || mixing_ratio_in.len() != num_levels {
        return Err("profile inputs must share the same length".to_string());
    }
    if actual_levels < 1 || actual_levels > num_levels {
        return Err("actual_levels must be between 1 and the profile length".to_string());
    }

    let psl_mb = psl_in * PA_TO_MB;
    let sst_celsius = sst_in + K_TO_C;
    if sst_celsius <= 5.0_f32 || sst_celsius.is_nan() {
        return Ok(PiProfileResult {
            min_pressure: UNDEF,
            max_wind: UNDEF,
            error_flag: 0,
        });
    }

    let mut scratch = PiScratch::new(actual_levels);
    for k in 0..actual_levels {
        scratch.temp_celsius[k] = temp_in[k] + K_TO_C;
        scratch.mixing_ratio_gkg[k] = mixing_ratio_in[k] * KG_TO_G;
    }
    let res = calculate_pi_core_from_scratch(
        sst_celsius,
        psl_mb,
        pressure_levels,
        0,
        actual_levels,
        0,
        CKCD_SOLVER,
        &mut scratch,
    );
    Ok(PiProfileResult {
        min_pressure: res.min_pressure,
        max_wind: res.max_wind,
        error_flag: res.error_flag,
    })
}

/// Calculate tropical cyclone potential intensity and diagnostics for a single profile.
///
/// Matches Fortran `calculate_pi_profile_diagnostics`.
///
/// # Errors
/// Returns an error string if slice lengths differ or `actual_levels` is out of range.
#[allow(clippy::too_many_arguments)]
pub fn calculate_pi_profile_diagnostics(
    sst_in: f32,
    psl_in: f32,
    pressure_levels: &[f32],
    temp_in: &[f32],
    mixing_ratio_in: &[f32],
    actual_levels: usize,
    outflow_source_flag: i32,
    ckcd_in: f32,
) -> Result<PiDiagnosticsResult, String> {
    let num_levels = pressure_levels.len();
    if temp_in.len() != num_levels || mixing_ratio_in.len() != num_levels {
        return Err("profile inputs must share the same length".to_string());
    }
    if actual_levels < 1 || actual_levels > num_levels {
        return Err("actual_levels must be between 1 and the profile length".to_string());
    }

    let lnckcd = if ckcd_in > 0.0_f32 {
        ckcd_in.ln()
    } else {
        UNDEF
    };
    let levels_to_use = actual_levels.clamp(1, num_levels);
    let psl_mb = psl_in * PA_TO_MB;
    let sst_celsius = sst_in + K_TO_C;

    if sst_celsius <= 5.0_f32 || sst_celsius.is_nan() {
        return Ok(PiDiagnosticsResult {
            min_pressure: UNDEF,
            max_wind: UNDEF,
            error_flag: 0,
            outflow_temp: UNDEF,
            outflow_level: UNDEF,
            lnpi: UNDEF,
            lneff: UNDEF,
            lndiseq: UNDEF,
            lnckcd,
        });
    }

    let mut scratch = PiScratch::new(levels_to_use);
    for k in 0..levels_to_use {
        scratch.temp_celsius[k] = temp_in[k] + K_TO_C;
        scratch.mixing_ratio_gkg[k] = mixing_ratio_in[k] * KG_TO_G;
    }
    Ok(calculate_pi_core_from_scratch(
        sst_celsius,
        psl_mb,
        pressure_levels,
        0,
        levels_to_use,
        outflow_source_flag,
        ckcd_in,
        &mut scratch,
    ))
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

    let par = n_cols >= 2 && n_cols.saturating_mul(num_levels).saturating_mul(GPI_WORK_FACTOR) >= PAR_WORK_THRESHOLD;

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

    let par =
        n_surf >= 2 && n_surf.saturating_mul(num_levels).saturating_mul(GPI_WORK_FACTOR) >= PAR_WORK_THRESHOLD;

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

#[cfg(test)]
mod tests {
    use super::*;

    const REF_PRESSURE: [f32; 31] = [
        1000.0, 975.0, 950.0, 925.0, 900.0, 875.0, 850.0, 825.0, 800.0, 775.0, 750.0, 725.0,
        700.0, 650.0, 600.0, 550.0, 500.0, 450.0, 400.0, 350.0, 300.0, 250.0, 200.0, 150.0,
        100.0, 70.0, 50.0, 40.0, 30.0, 20.0, 10.0,
    ];
    const REF_TEMPERATURE: [f32; 31] = [
        293.88763, 291.75888, 291.1573, 293.55966, 294.65005, 294.286, 293.2548, 291.79144,
        290.23657, 288.49313, 286.61826, 284.711, 282.7347, 278.97507, 275.20212, 271.2525,
        267.10474, 262.72827, 257.18222, 250.52026, 242.07008, 231.6812, 218.98672, 205.27437,
        194.63583, 198.26859, 206.55276, 210.16296, 214.18282, 220.24586, 230.28867,
    ];
    const REF_MIXING_RATIO: [f32; 31] = [
        1.3553351e-02, 1.3145609e-02, 1.1686340e-02, 9.6715530e-03, 9.8413313e-03, 9.4759287e-03,
        9.3629621e-03, 9.3664555e-03, 9.0157352e-03, 8.8141104e-03, 8.6447019e-03, 8.1797363e-03,
        7.4918712e-03, 6.0313386e-03, 4.6655103e-03, 3.5558715e-03, 2.3869141e-03, 1.4301763e-03,
        8.4419337e-04, 4.0377824e-04, 2.0452886e-04, 1.0052809e-04, 4.0650654e-05, 9.5531608e-06,
        3.0853794e-06, 2.7602934e-06, 2.5137867e-06, 2.5053700e-06, 2.5645911e-06, 2.6952043e-06,
        2.8689381e-06,
    ];

    #[test]
    fn test_weak_pi_reference_profile_diagnostics() {
        let diag = calculate_pi_profile_diagnostics(
            296.59235,
            101230.06,
            &REF_PRESSURE,
            &REF_TEMPERATURE,
            &REF_MIXING_RATIO,
            REF_PRESSURE.len(),
            0,
            0.9,
        )
        .unwrap();

        assert_eq!(diag.error_flag, 1);
        assert!((diag.min_pressure - 1011.89518).abs() < 2e-3);
        assert!((diag.max_wind - 5.38697).abs() < 2e-3);
        assert!((diag.outflow_temp - 231.67411).abs() < 2e-3);
        assert!((diag.outflow_level - 249.97206).abs() < 2e-3);
        assert!((diag.lnckcd - 0.9_f32.ln()).abs() < 1e-6);
        assert!((diag.lnpi - (diag.lneff + diag.lndiseq + diag.lnckcd)).abs() < 1e-5);
    }

    #[test]
    fn test_single_profile_and_cold_sst_flag() {
        let p = [1000.0_f32, 850.0, 700.0, 500.0];
        let t = [300.0_f32, 285.0, 270.0, 250.0];
        let q = [0.012_f32, 0.008, 0.005, 0.003];

        let warm = calculate_pi_single_profile(300.0, 101325.0, &p, &t, &q, 4).unwrap();
        assert_eq!(warm.error_flag, 1);
        assert!(warm.min_pressure > 800.0 && warm.min_pressure < 1020.0);
        assert!(warm.max_wind > 0.0);

        let cold = calculate_pi_single_profile(275.0, 101325.0, &p, &t, &q, 4).unwrap();
        assert_eq!(cold.error_flag, 0);
        assert_eq!(cold.min_pressure, UNDEF);
        assert_eq!(cold.max_wind, UNDEF);
    }

    #[test]
    fn test_cape_solver_behavior() {
        let p = [1000.0_f32, 850.0, 700.0, 500.0, 300.0];
        let t = [300.0_f32, 289.0, 277.0, 258.0, 232.0];
        let q = [0.018_f32, 0.011, 0.006, 0.002, 0.0003];

        let res = cape(302.0, 0.020, 1000.0, &t, &q, &p, 5, 0.0).unwrap();
        assert_eq!(res.error_flag, 1);
        assert!(res.cape > 0.0);
        assert!(res.outflow_level > 0.0 && res.outflow_level <= 1000.0);

        // Dry/cold parcel returns error_flag == 0 and cape == 0
        let dry = cape(190.0, 1e-8, 1000.0, &t, &q, &p, 5, 0.0).unwrap();
        assert_eq!(dry.error_flag, 0);
        assert_eq!(dry.cape, 0.0);
    }

    #[test]
    fn test_gridded_3d_cold_and_missing_parity() {
        let nlat = 2;
        let nlon = 3;
        let p = [1000.0_f32, 850.0, 700.0, 500.0];
        let num_levels = p.len();
        let mut sst = vec![300.0_f32; nlat * nlon];
        sst[0] = UNDEF;
        sst[1] = 270.0; // cold
        let psl = vec![101000.0_f32; nlat * nlon];

        let mut temp = vec![0.0_f32; nlat * nlon * num_levels];
        let mut mixr = vec![0.0_f32; nlat * nlon * num_levels];
        let t_prof = [300.0_f32, 285.0, 270.0, 250.0];
        let q_prof = [0.014_f32, 0.009, 0.005, 0.002];
        for col in 0..(nlat * nlon) {
            for k in 0..num_levels {
                temp[col * num_levels + k] = t_prof[k];
                mixr[col * num_levels + k] = q_prof[k];
            }
        }
        // Make column 2 have subsurface UNDEF at surface level 0 -> starts at 850 hPa
        temp[2 * num_levels] = UNDEF;

        let mut min_p = vec![0.0_f32; nlat * nlon];
        let mut max_w = vec![0.0_f32; nlat * nlon];
        let err = calculate_pi_gridded_with_missing_into(
            &sst,
            &psl,
            &p,
            &temp,
            &mixr,
            nlat,
            nlon,
            num_levels,
            &mut min_p,
            &mut max_w,
        )
        .unwrap();
        assert_eq!(err, 1);
        assert_eq!(min_p[0], UNDEF);
        assert_eq!(max_w[0], UNDEF);
        assert_eq!(min_p[1], UNDEF);
        assert_eq!(max_w[1], UNDEF);
        assert!(min_p[2] > 800.0 && min_p[2] < 1020.0);
        assert!(min_p[3] > 800.0 && min_p[3] < 1020.0);

        // All-cold grid still reports error_flag == 1
        let cold_sst = vec![270.0_f32; nlat * nlon];
        let cold_err = calculate_pi_gridded_data_into(
            &cold_sst,
            &psl,
            &p,
            &temp,
            &mixr,
            nlat,
            nlon,
            num_levels,
            &mut min_p,
            &mut max_w,
        )
        .unwrap();
        assert_eq!(cold_err, 1);
        assert!(min_p.iter().all(|&v| v == UNDEF));
    }

    #[test]
    fn test_4d_parallel_matches_single_profile() {
        // Large enough to trigger Rayon parallel path (>= PAR_WORK_THRESHOLD)
        let num_times = 10;
        let nlat = 10;
        let nlon = 10;
        let num_levels = REF_PRESSURE.len();
        let n_surf = num_times * nlat * nlon;

        let mut sst = vec![296.59235_f32; n_surf];
        sst[0] = UNDEF;
        let psl = vec![101230.06_f32; n_surf];
        let mut temp = vec![0.0_f32; n_surf * num_levels];
        let mut mixr = vec![0.0_f32; n_surf * num_levels];
        for col in 0..(nlat * nlon) {
            for k in 0..num_levels {
                for t in 0..num_times {
                    let idx = (col * num_levels + k) * num_times + t;
                    temp[idx] = REF_TEMPERATURE[k];
                    mixr[idx] = REF_MIXING_RATIO[k];
                }
            }
        }

        let mut min_p = vec![0.0_f32; n_surf];
        let mut max_w = vec![0.0_f32; n_surf];
        let mut t0 = vec![0.0_f32; n_surf];
        let mut otl = vec![0.0_f32; n_surf];
        let mut lnpi = vec![0.0_f32; n_surf];
        let mut lneff = vec![0.0_f32; n_surf];
        let mut lndiseq = vec![0.0_f32; n_surf];

        let (err, lnckcd) = calculate_pi_4d_diagnostics_with_missing_into(
            &sst,
            &psl,
            &REF_PRESSURE,
            &temp,
            &mixr,
            nlat,
            nlon,
            num_levels,
            num_times,
            0,
            0.9,
            &mut min_p,
            &mut max_w,
            &mut t0,
            &mut otl,
            &mut lnpi,
            &mut lneff,
            &mut lndiseq,
        )
        .unwrap();

        assert_eq!(err, 1);
        assert!((lnckcd - 0.9_f32.ln()).abs() < 1e-6);
        assert_eq!(min_p[0], UNDEF);
        assert_eq!(max_w[0], UNDEF);
        assert!((min_p[1] - 1011.89518).abs() < 2e-3);
        assert!((max_w[1] - 5.38697).abs() < 2e-3);
        assert!((t0[n_surf - 1] - 231.67411).abs() < 2e-3);
        assert!((otl[n_surf - 1] - 249.97206).abs() < 2e-3);
    }
}
