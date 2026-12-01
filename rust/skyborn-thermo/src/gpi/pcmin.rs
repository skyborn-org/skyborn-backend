use super::fast_math::{
    fast_exp_f64, fast_exp_f64x2, fast_exp_f64x4, fast_ln_f64, fast_ln_f64x2, fast_ln_f64x4,
    fast_pow_f64,
};
use super::{CapeResult, PiDiagnosticsResult, PiProfileResult, CKCD_SOLVER, K_TO_C, PA_TO_MB, UNDEF};

const SIG: f32 = 0.0_f32;
const B_EXPONENT: f32 = 2.0_f32;
const WIND_REDUCTION_FACTOR: f32 = 0.8_f32;

const ES0_COEFF: f64 = 6.112;
const ES_A: f64 = 17.67;
const ES_B: f64 = 243.5;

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
pub(super) const INV_EPS: f64 = 1.0 / EPS;
const INV_RV: f64 = 1.0 / RV;
pub(super) const MAG_CONST_A: f64 = 17.67;
pub(super) const MAG_CONST_B: f64 = 243.5;
pub(super) const MAG_BASE: f64 = 6.112;
pub(super) const KELVIN_OFFSET: f64 = 273.15;
const TEMP_CONVERGENCE: f64 = 0.001;
const MAX_CAPE_ITERATIONS: i32 = 500;
const MIN_PRESSURE_THRESHOLD: f64 = 50.0;

const STACK_LEVELS: usize = 64;

/// Fixed-stack / heap-fallback `f64` buffer so standard atmospheric grids (`<= 64` levels) allocate zero heap memory.
#[allow(clippy::large_enum_variant)]
pub(super) enum LevelBuf64 {
    Inline([f64; STACK_LEVELS], usize),
    Heap(Vec<f64>),
}

impl LevelBuf64 {
    #[inline]
    pub(super) fn zeroed(len: usize) -> Self {
        if len <= STACK_LEVELS {
            Self::Inline([0.0_f64; STACK_LEVELS], len)
        } else {
            Self::Heap(vec![0.0_f64; len])
        }
    }

    #[inline(always)]
    pub(super) fn as_slice(&self) -> &[f64] {
        match self {
            Self::Inline(arr, len) => &arr[..*len],
            Self::Heap(vec) => vec.as_slice(),
        }
    }

    #[inline(always)]
    pub(super) fn as_mut_slice(&mut self) -> &mut [f64] {
        match self {
            Self::Inline(arr, len) => &mut arr[..*len],
            Self::Heap(vec) => vec.as_mut_slice(),
        }
    }
}

/// Level-only constants precomputed once per gridded GPI call and shared read-only across Rayon threads.
pub(super) struct PrecomputedLevels<'a> {
    pub(super) pressure_f32: &'a [f32],
    pub(super) pres_dp: LevelBuf64,
    pub(super) p_layer_factor: LevelBuf64,
    pub(super) p_pow_kappa: LevelBuf64,
    pub(super) effective_num_points_full: usize,
    pub(super) is_monotone_decreasing: bool,
}

impl<'a> PrecomputedLevels<'a> {
    pub(super) fn new(pressure_levels: &'a [f32]) -> Self {
        let num_levels = pressure_levels.len();
        let mut pres_dp = LevelBuf64::zeroed(num_levels);
        let mut p_layer_factor = LevelBuf64::zeroed(num_levels);
        let mut p_pow_kappa = LevelBuf64::zeroed(num_levels);
        let mut is_monotone_decreasing = true;

        {
            let pres_s = pres_dp.as_mut_slice();
            let factor_s = p_layer_factor.as_mut_slice();
            let kappa_s = p_pow_kappa.as_mut_slice();
            for level in 0..num_levels {
                let p_dp = pressure_levels[level] as f64;
                pres_s[level] = p_dp;
                kappa_s[level] = if p_dp > 0.0 {
                    fast_pow_f64(p_dp, RD_OVER_CPD)
                } else {
                    0.0
                };
            }
            if num_levels > 0 {
                factor_s[0] = 0.0_f64;
                for level in 1..num_levels {
                    let p_prev = pres_s[level - 1];
                    let p_curr = pres_s[level];
                    if p_prev < p_curr {
                        is_monotone_decreasing = false;
                    }
                    factor_s[level] = RD * (p_prev - p_curr) / (p_curr + p_prev);
                }
            }
        }

        let effective_num_points_full = Self::compute_effective_len(pressure_levels, 0);
        Self {
            pressure_f32: pressure_levels,
            pres_dp,
            p_layer_factor,
            p_pow_kappa,
            effective_num_points_full,
            is_monotone_decreasing,
        }
    }

    #[inline]
    fn compute_effective_len(pressure_levels: &[f32], valid_start: usize) -> usize {
        let sub = &pressure_levels[valid_start..];
        if sub.is_empty() {
            return 1;
        }
        let mut top_idx = 0usize;
        let mut top_diff = (sub[0] - 50.0_f32).abs();
        for (i, &p) in sub.iter().enumerate().skip(1) {
            let level_diff = (p - 50.0_f32).abs();
            if level_diff < top_diff {
                top_diff = level_diff;
                top_idx = i;
            }
        }
        top_idx.max(1)
    }

    #[inline(always)]
    pub(super) fn effective_len_from(&self, valid_start: usize) -> usize {
        if valid_start == 0 {
            self.effective_num_points_full
        } else {
            Self::compute_effective_len(self.pressure_f32, valid_start)
        }
    }
}

/// Reusable per-thread working memory for CAPE & PI evaluation.
pub(super) struct PiScratch {
    pub(super) temp_dp: LevelBuf64,
    pub(super) env_tv: LevelBuf64,
    pub(super) es_profile: LevelBuf64,
    pub(super) vtdiff: LevelBuf64,
}

impl PiScratch {
    pub(super) fn new(num_levels: usize) -> Self {
        Self {
            temp_dp: LevelBuf64::zeroed(num_levels),
            env_tv: LevelBuf64::zeroed(num_levels),
            es_profile: LevelBuf64::zeroed(num_levels),
            vtdiff: LevelBuf64::zeroed(num_levels),
        }
    }
}

/// Stage raw `(T_K, q_kgkg)` into `PiScratch` (`es_profile` temporarily stores the Clausius-Clapeyron exponent argument).
#[inline(always)]
pub(super) fn write_env_raw(scratch: &mut PiScratch, dst_idx: usize, t_k: f32, q_kgkg: f32) {
    let t_dp = t_k as f64;
    let q_dp = q_kgkg.max(0.0_f32) as f64;
    scratch.temp_dp.as_mut_slice()[dst_idx] = t_dp;
    scratch.env_tv.as_mut_slice()[dst_idx] = t_dp * (1.0 + q_dp * INV_EPS) / (1.0 + q_dp);
    let temp_celsius = t_dp - KELVIN_OFFSET;
    scratch.es_profile.as_mut_slice()[dst_idx] =
        MAG_CONST_A * temp_celsius / (MAG_CONST_B + temp_celsius);
}

/// Vectorize the `exp` pass over `es_profile[0..count]` in 4-wide / 2-wide batches.
#[inline(always)]
pub(super) fn finalize_env_es(scratch: &mut PiScratch, count: usize) {
    let es = &mut scratch.es_profile.as_mut_slice()[..count];
    let mut i = 0;
    while i + 4 <= count {
        let e = fast_exp_f64x4([es[i], es[i + 1], es[i + 2], es[i + 3]]);
        es[i] = MAG_BASE * e[0];
        es[i + 1] = MAG_BASE * e[1];
        es[i + 2] = MAG_BASE * e[2];
        es[i + 3] = MAG_BASE * e[3];
        i += 4;
    }
    if i + 2 <= count {
        let e = fast_exp_f64x2([es[i], es[i + 1]]);
        es[i] = MAG_BASE * e[0];
        es[i + 1] = MAG_BASE * e[1];
        i += 2;
    }
    if i < count {
        es[i] = MAG_BASE * fast_exp_f64(es[i]);
    }
}

#[inline]
fn prepare_cape_environment_raw(
    temp_k: &[f32],
    mixr_kgkg: &[f32],
    num_points: usize,
    scratch: &mut PiScratch,
) {
    for level in 0..num_points {
        write_env_raw(scratch, level, temp_k[level], mixr_kgkg[level]);
    }
    finalize_env_es(scratch, num_points);
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn solve_moist_scalar(
    p: f64,
    t_init: f64,
    es_init: f64,
    env_tv_val: f64,
    cpd_plus_rcl: f64,
    reversible_entropy: f64,
    parcel_mixing_ratio_dp: f64,
    buoyancy_param_dp: f64,
) -> Option<f64> {
    let mut parcel_temp_lifted = t_init;
    let mut saturation_pressure_env = es_init;
    let mut p_dry = p - saturation_pressure_env;
    let mut parcel_mixing_ratio_lifted = EPS * saturation_pressure_env / p_dry;

    let mut iteration_count = 0_i32;
    let mut converged = false;

    while !converged && iteration_count < MAX_CAPE_ITERATIONS {
        iteration_count += 1;

        let inv_t = 1.0 / parcel_temp_lifted;
        let latent_heat = ALV0 + CPVMCL * (parcel_temp_lifted - KELVIN_OFFSET);
        let lv_r_inv_t = latent_heat * parcel_mixing_ratio_lifted * inv_t;
        let entropy_rate_temp = (cpd_plus_rcl + latent_heat * lv_r_inv_t * INV_RV * inv_t) * inv_t;
        let entropy_parcel =
            cpd_plus_rcl * fast_ln_f64(parcel_temp_lifted) - RD * fast_ln_f64(p_dry) + lv_r_inv_t;

        let raw_step = (reversible_entropy - entropy_parcel) / entropy_rate_temp;
        let adaptation_param = if iteration_count < 3 { 0.3 } else { 1.0 };
        let step = adaptation_param * raw_step;

        if step.abs() <= TEMP_CONVERGENCE {
            converged = true;
        } else {
            parcel_temp_lifted += step;
            let temp_celsius = parcel_temp_lifted - KELVIN_OFFSET;
            saturation_pressure_env =
                MAG_BASE * fast_exp_f64(MAG_CONST_A * temp_celsius / (MAG_CONST_B + temp_celsius));

            if saturation_pressure_env > (p - 1.0) || !saturation_pressure_env.is_finite() {
                return None;
            }

            p_dry = p - saturation_pressure_env;
            parcel_mixing_ratio_lifted = EPS * saturation_pressure_env / p_dry;
        }
    }

    if !converged {
        return None;
    }

    let mean_mixing_ratio = buoyancy_param_dp * parcel_mixing_ratio_lifted
        + (1.0 - buoyancy_param_dp) * parcel_mixing_ratio_dp;
    let virtual_temp_parcel = parcel_temp_lifted * (1.0 + parcel_mixing_ratio_lifted * INV_EPS)
        / (1.0 + mean_mixing_ratio);
    Some(virtual_temp_parcel - env_tv_val)
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn solve_moist_x2(
    idx: usize,
    pres_dp: &[f64],
    env_temp_dp: &[f64],
    env_tv: &[f64],
    es_profile: &[f64],
    vtdiff: &mut [f64],
    cpd_plus_rcl: f64,
    reversible_entropy: f64,
    parcel_mixing_ratio_dp: f64,
    buoyancy_param_dp: f64,
) -> bool {
    let p = [pres_dp[idx], pres_dp[idx + 1]];
    let mut t = [env_temp_dp[idx], env_temp_dp[idx + 1]];
    let mut es = [es_profile[idx], es_profile[idx + 1]];
    let mut p_dry = [p[0] - es[0], p[1] - es[1]];
    let mut r = [EPS * es[0] / p_dry[0], EPS * es[1] / p_dry[1]];
    let mut active = [true, true];

    let mut iteration_count = 0_i32;
    while iteration_count < MAX_CAPE_ITERATIONS {
        iteration_count += 1;
        let adaptation_param = if iteration_count < 3 { 0.3 } else { 1.0 };

        let ln_t = fast_ln_f64x2(t);
        let ln_p_dry = fast_ln_f64x2(p_dry);
        let mut step = [0.0_f64; 2];
        let mut any_active = false;
        for k in 0..2 {
            let inv_t = 1.0 / t[k];
            let lv = ALV0 + CPVMCL * (t[k] - KELVIN_OFFSET);
            let lv_r_inv_t = lv * r[k] * inv_t;
            let rate = (cpd_plus_rcl + lv * lv_r_inv_t * INV_RV * inv_t) * inv_t;
            let ent = cpd_plus_rcl * ln_t[k] - RD * ln_p_dry[k] + lv_r_inv_t;
            step[k] = adaptation_param * (reversible_entropy - ent) / rate;
            if active[k] {
                if step[k].abs() <= TEMP_CONVERGENCE {
                    active[k] = false;
                } else {
                    any_active = true;
                }
            }
        }
        if !any_active {
            break;
        }

        let mut es_arg = [0.0_f64; 2];
        for k in 0..2 {
            if active[k] {
                let tc = (t[k] + step[k]) - KELVIN_OFFSET;
                es_arg[k] = MAG_CONST_A * tc / (MAG_CONST_B + tc);
            }
        }
        let es_exp = fast_exp_f64x2(es_arg);
        for k in 0..2 {
            if active[k] {
                let t_next = t[k] + step[k];
                let es_next = MAG_BASE * es_exp[k];
                if es_next > (p[k] - 1.0) || !es_next.is_finite() {
                    return false;
                }
                t[k] = t_next;
                es[k] = es_next;
                p_dry[k] = p[k] - es_next;
                r[k] = EPS * es_next / p_dry[k];
            }
        }
    }

    if active[0] || active[1] {
        return false;
    }

    for k in 0..2 {
        let mean_q =
            buoyancy_param_dp * r[k] + (1.0 - buoyancy_param_dp) * parcel_mixing_ratio_dp;
        let tv_p = t[k] * (1.0 + r[k] * INV_EPS) / (1.0 + mean_q);
        vtdiff[idx + k] = tv_p - env_tv[idx + k];
    }
    true
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn solve_moist_x4(
    idx: usize,
    pres_dp: &[f64],
    env_temp_dp: &[f64],
    env_tv: &[f64],
    es_profile: &[f64],
    vtdiff: &mut [f64],
    cpd_plus_rcl: f64,
    reversible_entropy: f64,
    parcel_mixing_ratio_dp: f64,
    buoyancy_param_dp: f64,
) -> bool {
    let p = [
        pres_dp[idx],
        pres_dp[idx + 1],
        pres_dp[idx + 2],
        pres_dp[idx + 3],
    ];
    let mut t = [
        env_temp_dp[idx],
        env_temp_dp[idx + 1],
        env_temp_dp[idx + 2],
        env_temp_dp[idx + 3],
    ];
    let mut es = [
        es_profile[idx],
        es_profile[idx + 1],
        es_profile[idx + 2],
        es_profile[idx + 3],
    ];
    let mut p_dry = [p[0] - es[0], p[1] - es[1], p[2] - es[2], p[3] - es[3]];
    let mut r = [
        EPS * es[0] / p_dry[0],
        EPS * es[1] / p_dry[1],
        EPS * es[2] / p_dry[2],
        EPS * es[3] / p_dry[3],
    ];
    let mut active = [true; 4];

    let mut iteration_count = 0_i32;
    while iteration_count < MAX_CAPE_ITERATIONS {
        iteration_count += 1;
        let adaptation_param = if iteration_count < 3 { 0.3 } else { 1.0 };

        let ln_t = fast_ln_f64x4(t);
        let ln_p_dry = fast_ln_f64x4(p_dry);
        let mut step = [0.0_f64; 4];
        let mut any_active = false;
        for k in 0..4 {
            let inv_t = 1.0 / t[k];
            let lv = ALV0 + CPVMCL * (t[k] - KELVIN_OFFSET);
            let lv_r_inv_t = lv * r[k] * inv_t;
            let rate = (cpd_plus_rcl + lv * lv_r_inv_t * INV_RV * inv_t) * inv_t;
            let ent = cpd_plus_rcl * ln_t[k] - RD * ln_p_dry[k] + lv_r_inv_t;
            step[k] = adaptation_param * (reversible_entropy - ent) / rate;
            if active[k] {
                if step[k].abs() <= TEMP_CONVERGENCE {
                    active[k] = false;
                } else {
                    any_active = true;
                }
            }
        }
        if !any_active {
            break;
        }

        let mut es_arg = [0.0_f64; 4];
        for k in 0..4 {
            if active[k] {
                let tc = (t[k] + step[k]) - KELVIN_OFFSET;
                es_arg[k] = MAG_CONST_A * tc / (MAG_CONST_B + tc);
            }
        }
        let es_exp = fast_exp_f64x4(es_arg);
        for k in 0..4 {
            if active[k] {
                let t_next = t[k] + step[k];
                let es_next = MAG_BASE * es_exp[k];
                if es_next > (p[k] - 1.0) || !es_next.is_finite() {
                    return false;
                }
                t[k] = t_next;
                es[k] = es_next;
                p_dry[k] = p[k] - es_next;
                r[k] = EPS * es_next / p_dry[k];
            }
        }
    }

    if active[0] || active[1] || active[2] || active[3] {
        return false;
    }

    for k in 0..4 {
        let mean_q =
            buoyancy_param_dp * r[k] + (1.0 - buoyancy_param_dp) * parcel_mixing_ratio_dp;
        let tv_p = t[k] * (1.0 + r[k] * INV_EPS) / (1.0 + mean_q);
        vtdiff[idx + k] = tv_p - env_tv[idx + k];
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn cape_from_cached_environment(
    parcel_temp: f32,
    parcel_mixing_ratio: f32,
    parcel_pressure: f32,
    pres_dp: &[f64],
    p_layer_factor: &[f64],
    p_pow_kappa: &[f64],
    is_monotone_decreasing: bool,
    env_temp_dp: &[f64],
    env_tv: &[f64],
    es_profile: &[f64],
    vtdiff: &mut [f64],
    num_points: usize,
    buoyancy_param: f32,
) -> CapeResult {
    let default_outflow_temp = env_temp_dp[0] as f32;
    let default_outflow_level = pres_dp[0] as f32;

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
        MAG_BASE * fast_exp_f64(MAG_CONST_A * parcel_temp_celsius / (MAG_CONST_B + parcel_temp_celsius));
    let vapor_pressure =
        parcel_mixing_ratio_dp * parcel_pressure_dp / (EPS + parcel_mixing_ratio_dp);
    let rh_raw = vapor_pressure / saturation_pressure;
    let cpd_plus_rcl = CPD + parcel_mixing_ratio_dp * CL;
    let latent_heat = ALV0 + CPVMCL * parcel_temp_celsius;

    let (reversible_entropy, lifted_condensation_pressure) = if rh_raw >= 1.0 {
        let rev_s = cpd_plus_rcl * fast_ln_f64(parcel_temp_dp)
            - RD * fast_ln_f64(parcel_pressure_dp - vapor_pressure)
            + latent_heat * parcel_mixing_ratio_dp / parcel_temp_dp;
        (rev_s, parcel_pressure_dp)
    } else {
        let ln_rh = fast_ln_f64(rh_raw);
        let rev_s = cpd_plus_rcl * fast_ln_f64(parcel_temp_dp)
            - RD * fast_ln_f64(parcel_pressure_dp - vapor_pressure)
            + latent_heat * parcel_mixing_ratio_dp / parcel_temp_dp
            - parcel_mixing_ratio_dp * RV * ln_rh;
        let chi = parcel_temp_dp / (1669.0 - 122.0 * rh_raw - parcel_temp_dp);
        let lcl = parcel_pressure_dp * fast_exp_f64(chi * ln_rh);
        (rev_s, lcl)
    };

    // Emanuel (2017) / tcpyPI 1.5 JMIN fix: start at the lowest profile level at or above parcel_pressure.
    let mut jmin = num_points;
    for (level, &p) in pres_dp.iter().enumerate().take(num_points) {
        if p <= parcel_pressure_dp {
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

    let vtdiff = &mut vtdiff[..num_points];
    vtdiff.fill(0.0);

    if is_monotone_decreasing {
        let mut level = jmin;
        if level < num_points
            && pres_dp[level] >= MIN_PRESSURE_THRESHOLD
            && pres_dp[level] >= lifted_condensation_pressure
        {
            let dry_scale = parcel_temp_dp
                * fast_pow_f64(parcel_pressure_dp, -RD_OVER_CPD)
                * (1.0 + parcel_mixing_ratio_dp * INV_EPS)
                / (1.0 + parcel_mixing_ratio_dp);
            while level < num_points
                && pres_dp[level] >= MIN_PRESSURE_THRESHOLD
                && pres_dp[level] >= lifted_condensation_pressure
            {
                vtdiff[level] = dry_scale * p_pow_kappa[level] - env_tv[level];
                level += 1;
            }
        }

        let moist_start = level;
        let mut moist_end = moist_start;
        while moist_end < num_points && pres_dp[moist_end] >= MIN_PRESSURE_THRESHOLD {
            moist_end += 1;
        }

        let mut idx = moist_start;
        while idx + 4 <= moist_end {
            if !solve_moist_x4(
                idx,
                pres_dp,
                env_temp_dp,
                env_tv,
                es_profile,
                vtdiff,
                cpd_plus_rcl,
                reversible_entropy,
                parcel_mixing_ratio_dp,
                buoyancy_param_dp,
            ) {
                return CapeResult {
                    cape: 0.0,
                    outflow_temp: default_outflow_temp,
                    outflow_level: default_outflow_level,
                    error_flag: 2,
                };
            }
            idx += 4;
        }
        if idx + 2 <= moist_end {
            if !solve_moist_x2(
                idx,
                pres_dp,
                env_temp_dp,
                env_tv,
                es_profile,
                vtdiff,
                cpd_plus_rcl,
                reversible_entropy,
                parcel_mixing_ratio_dp,
                buoyancy_param_dp,
            ) {
                return CapeResult {
                    cape: 0.0,
                    outflow_temp: default_outflow_temp,
                    outflow_level: default_outflow_level,
                    error_flag: 2,
                };
            }
            idx += 2;
        }
        if idx < moist_end {
            match solve_moist_scalar(
                pres_dp[idx],
                env_temp_dp[idx],
                es_profile[idx],
                env_tv[idx],
                cpd_plus_rcl,
                reversible_entropy,
                parcel_mixing_ratio_dp,
                buoyancy_param_dp,
            ) {
                Some(v) => vtdiff[idx] = v,
                None => {
                    return CapeResult {
                        cape: 0.0,
                        outflow_temp: default_outflow_temp,
                        outflow_level: default_outflow_level,
                        error_flag: 2,
                    };
                }
            }
        }
    } else {
        let has_dry_level = (jmin..num_points).any(|k| {
            let p = pres_dp[k];
            p >= MIN_PRESSURE_THRESHOLD && p >= lifted_condensation_pressure
        });
        if has_dry_level {
            let dry_scale = parcel_temp_dp
                * fast_pow_f64(parcel_pressure_dp, -RD_OVER_CPD)
                * (1.0 + parcel_mixing_ratio_dp * INV_EPS)
                / (1.0 + parcel_mixing_ratio_dp);
            for level in jmin..num_points {
                let p = pres_dp[level];
                if p >= MIN_PRESSURE_THRESHOLD && p >= lifted_condensation_pressure {
                    vtdiff[level] = dry_scale * p_pow_kappa[level] - env_tv[level];
                }
            }
        }
        for level in jmin..num_points {
            let p = pres_dp[level];
            if p < MIN_PRESSURE_THRESHOLD {
                break;
            }
            if p < lifted_condensation_pressure {
                match solve_moist_scalar(
                    p,
                    env_temp_dp[level],
                    es_profile[level],
                    env_tv[level],
                    cpd_plus_rcl,
                    reversible_entropy,
                    parcel_mixing_ratio_dp,
                    buoyancy_param_dp,
                ) {
                    Some(v) => vtdiff[level] = v,
                    None => {
                        return CapeResult {
                            cape: 0.0,
                            outflow_temp: default_outflow_temp,
                            outflow_level: default_outflow_level,
                            error_flag: 2,
                        };
                    }
                }
            }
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
        let pressure_factor = (vtdiff[level] + vtdiff[level - 1]) * p_layer_factor[level];
        positive_area += pressure_factor.max(0.0);
        negative_area -= pressure_factor.min(0.0);
    }

    let pjmin = pres_dp[jmin];
    let pressure_factor = RD * (parcel_pressure_dp - pjmin) / (parcel_pressure_dp + pjmin);
    positive_area += pressure_factor * vtdiff[jmin].max(0.0);
    negative_area -= pressure_factor * vtdiff[jmin].min(0.0);

    let mut area_above_lnb = 0.0_f64;
    let mut outflow_temp_dp = env_temp_dp[level_neutral_buoyancy];
    let mut outflow_level_dp = pres_dp[level_neutral_buoyancy];

    if level_neutral_buoyancy + 1 < num_points {
        let lnb = level_neutral_buoyancy;
        let p_lnb = pres_dp[lnb];
        let p_next = pres_dp[lnb + 1];
        let v_lnb = vtdiff[lnb];
        let v_next = vtdiff[lnb + 1];
        let pressure_lnb = (p_next * v_lnb - p_lnb * v_next) / (v_lnb - v_next);
        area_above_lnb = RD * v_lnb * (p_lnb - pressure_lnb) / (p_lnb + pressure_lnb);
        let temp_lnb = (env_temp_dp[lnb] * (pressure_lnb - p_next)
            + env_temp_dp[lnb + 1] * (p_lnb - pressure_lnb))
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
    let precomp = PrecomputedLevels::new(&pressure_profile[..num_points]);
    let mut scratch = PiScratch::new(num_points);
    prepare_cape_environment_raw(
        &temp_profile[..num_points],
        &mixing_ratio_profile[..num_points],
        num_points,
        &mut scratch,
    );
    Ok(cape_from_cached_environment(
        parcel_temp,
        parcel_mixing_ratio,
        parcel_pressure,
        precomp.pres_dp.as_slice(),
        precomp.p_layer_factor.as_slice(),
        precomp.p_pow_kappa.as_slice(),
        precomp.is_monotone_decreasing,
        &scratch.temp_dp.as_slice()[..num_points],
        &scratch.env_tv.as_slice()[..num_points],
        &scratch.es_profile.as_slice()[..num_points],
        scratch.vtdiff.as_mut_slice(),
        num_points,
        buoyancy_param,
    ))
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn calculate_pi_core_precomputed<const COMPUTE_DIAG: bool>(
    sst_celsius: f32,
    psl_mb: f32,
    precomp: &PrecomputedLevels<'_>,
    valid_start: usize,
    effective_num_points: usize,
    t0: f32,
    q0: f32,
    outflow_source_flag: i32,
    ckcd_in: f32,
    scratch: &mut PiScratch,
) -> PiDiagnosticsResult {
    let mut outflow_temp = UNDEF;
    let mut outflow_level = UNDEF;
    let mut lnpi = UNDEF;
    let mut lneff = UNDEF;
    let mut lndiseq = UNDEF;
    let mut lnckcd = UNDEF;
    let mut has_valid_lnckcd = false;

    if COMPUTE_DIAG && ckcd_in > 0.0_f32 {
        lnckcd = fast_ln_f64(ckcd_in as f64) as f32;
        has_valid_lnckcd = true;
    }

    let sst_celsius_dp = sst_celsius as f64;
    let sst_kelvin = sst_celsius + KELVIN_OFFSET as f32;
    let saturation_vapor_pressure =
        (ES0_COEFF * fast_exp_f64(ES_A * sst_celsius_dp / (ES_B + sst_celsius_dp))) as f32;

    let pres_dp = &precomp.pres_dp.as_slice()[valid_start..valid_start + effective_num_points];
    let p_layer_factor =
        &precomp.p_layer_factor.as_slice()[valid_start..valid_start + effective_num_points];
    let p_pow_kappa =
        &precomp.p_pow_kappa.as_slice()[valid_start..valid_start + effective_num_points];
    let p0 = precomp.pressure_f32[valid_start];
    let mono = precomp.is_monotone_decreasing;

    let env_temp_dp = &scratch.temp_dp.as_slice()[..effective_num_points];
    let env_tv = &scratch.env_tv.as_slice()[..effective_num_points];
    let es_profile = &scratch.es_profile.as_slice()[..effective_num_points];
    let vtdiff = scratch.vtdiff.as_mut_slice();

    let max_wind = 0.0_f32;
    let min_pressure = psl_mb;

    let env_cape = cape_from_cached_environment(
        t0,
        q0,
        p0,
        pres_dp,
        p_layer_factor,
        p_pow_kappa,
        mono,
        env_temp_dp,
        env_tv,
        es_profile,
        vtdiff,
        effective_num_points,
        SIG,
    );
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

    // Hoist loop-invariant PI outer constants
    let eps_plus_q0 = EPS_CONST + q0;
    let q0_psl = q0 * psl_mb;
    let eps_q0_psl = EPS_CONST * q0_psl;
    let tv0 = t0 * (1.0_f32 + q0 * INV_0622) / (1.0_f32 + q0);
    let sat_num = EPS_CONST * saturation_vapor_pressure;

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
        let parcel_mixing_ratio = eps_q0_psl / (parcel_pressure * eps_plus_q0 - q0_psl);

        let mw_cape = cape_from_cached_environment(
            t0,
            parcel_mixing_ratio,
            parcel_pressure,
            pres_dp,
            p_layer_factor,
            p_pow_kappa,
            mono,
            env_temp_dp,
            env_tv,
            es_profile,
            vtdiff,
            effective_num_points,
            SIG,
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

        let saturation_mixing_ratio = sat_num / (parcel_pressure - saturation_vapor_pressure);

        let sat_cape = cape_from_cached_environment(
            sst_kelvin,
            saturation_mixing_ratio,
            parcel_pressure,
            pres_dp,
            p_layer_factor,
            p_pow_kappa,
            mono,
            env_temp_dp,
            env_tv,
            es_profile,
            vtdiff,
            effective_num_points,
            SIG,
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
        let tvsst = sst_kelvin * (1.0_f32 + saturation_mixing_ratio * INV_0622)
            / (1.0_f32 + saturation_mixing_ratio);
        tvav = 0.5_f32 * (tv0 + tvsst);
        let mut cat = (cape_max_wind_radius - cape_environmental)
            + 0.5_f32 * CKCD_SOLVER * rat * (cape_saturated - cape_max_wind_radius);
        cat = cat.max(0.0_f32);
        pnew = psl_mb * fast_exp_f64((-cat * INV_RD_F32 / tvav) as f64) as f32;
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
    let min_pressure = psl_mb * fast_exp_f64((-cat * INV_RD_F32 / tvav) as f64) as f32;
    let fac = (cape_saturated - cape_max_wind_radius).max(0.0_f32);
    let max_wind = WIND_REDUCTION_FACTOR * (CKCD_SOLVER * rat * fac).sqrt();

    if COMPUTE_DIAG {
        let mut has_valid_lnpi = false;
        let mut has_valid_lneff = false;

        if outflow_temp > 0.0_f32 && sst_kelvin > outflow_temp {
            let efficiency = (sst_kelvin - outflow_temp) / outflow_temp;
            if efficiency > 0.0_f32 {
                lneff = fast_ln_f64(efficiency as f64) as f32;
                has_valid_lneff = true;
            }
        }

        if max_wind > 0.0_f32 {
            lnpi = 2.0_f32 * fast_ln_f64(max_wind as f64) as f32;
            has_valid_lnpi = true;
        }

        if has_valid_lnpi && has_valid_lneff && has_valid_lnckcd {
            lndiseq = lnpi - lneff - lnckcd;
        }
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

    let precomp = PrecomputedLevels::new(&pressure_levels[..actual_levels]);
    let eff = precomp.effective_num_points_full;
    let mut scratch = PiScratch::new(eff);
    prepare_cape_environment_raw(&temp_in[..eff], &mixing_ratio_in[..eff], eff, &mut scratch);
    let res = calculate_pi_core_precomputed::<false>(
        sst_celsius,
        psl_mb,
        &precomp,
        0,
        eff,
        temp_in[0],
        mixing_ratio_in[0].max(0.0_f32),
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
        fast_ln_f64(ckcd_in as f64) as f32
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

    let precomp = PrecomputedLevels::new(&pressure_levels[..levels_to_use]);
    let eff = precomp.effective_num_points_full;
    let mut scratch = PiScratch::new(eff);
    prepare_cape_environment_raw(&temp_in[..eff], &mixing_ratio_in[..eff], eff, &mut scratch);
    Ok(calculate_pi_core_precomputed::<true>(
        sst_celsius,
        psl_mb,
        &precomp,
        0,
        eff,
        temp_in[0],
        mixing_ratio_in[0].max(0.0_f32),
        outflow_source_flag,
        ckcd_in,
        &mut scratch,
    ))
}
