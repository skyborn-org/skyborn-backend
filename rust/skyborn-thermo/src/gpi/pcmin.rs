use super::{
    CapeResult, PiDiagnosticsResult, PiProfileResult, CKCD_SOLVER, KG_TO_G, K_TO_C, PA_TO_MB,
    UNDEF,
};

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

pub(super) struct PiScratch {
    pub(super) temp_celsius: Vec<f32>,
    pub(super) mixing_ratio_gkg: Vec<f32>,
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
    pub(super) fn new(num_levels: usize) -> Self {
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

    // Emanuel (2017) / tcpyPI 1.5 JMIN fix: start at the lowest profile level at or above parcel_pressure.
    let mut jmin = num_points;
    for level in 0..num_points {
        if scratch.pres_dp[level] <= parcel_pressure_dp {
            jmin = level;
            break;
        }
    }
    if jmin == num_points {
        return CapeResult {
            cape: 0.0,
            outflow_temp: default_outflow_temp,
            outflow_level: 0.0,
            error_flag: 1,
        };
    }

    let vtdiff = &mut scratch.vtdiff[..num_points];
    vtdiff.fill(0.0);

    // Dry adiabatic ascent below LCL
    for level in jmin..num_points {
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
    for level in jmin..num_points {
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

    let mut level_neutral_buoyancy = jmin;
    for level in ((jmin + 1)..num_points).rev() {
        if vtdiff[level] > 0.0 {
            level_neutral_buoyancy = level;
            break;
        }
    }

    if level_neutral_buoyancy == jmin {
        return CapeResult {
            cape: 0.0,
            outflow_temp: default_outflow_temp,
            outflow_level: 0.0,
            error_flag: 1,
        };
    }

    let mut positive_area = 0.0_f64;
    let mut negative_area = 0.0_f64;
    for level in (jmin + 1)..=level_neutral_buoyancy {
        let pressure_factor = (vtdiff[level] + vtdiff[level - 1]) * scratch.p_layer_factor[level];
        positive_area += pressure_factor.max(0.0);
        negative_area -= pressure_factor.min(0.0);
    }

    let pjmin = scratch.pres_dp[jmin];
    let pressure_factor = RD * (parcel_pressure_dp - pjmin) / (parcel_pressure_dp + pjmin);
    positive_area += pressure_factor * vtdiff[jmin].max(0.0);
    negative_area -= pressure_factor * vtdiff[jmin].min(0.0);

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
pub(super) fn calculate_pi_core_from_scratch(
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
