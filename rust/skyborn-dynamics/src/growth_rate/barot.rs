//! Barotropic normal-mode growth-rate solver, profile interpolation, and spectrum smoothing.

use super::{
    max_non_nan, solve_wavenumber_spectrum, DEG_TO_RAD, NWAVENUMBERS, OMEGA, RADIUS,
    WAVENUMBER_STEP,
};

/// Linearly (`interp_kind == 1`) or log-linearly (`interp_kind == 2`) interpolates one
/// strictly monotonic pressure profile onto `target_pressure` without extrapolation.
///
/// Returns status `ier`: `0` on success, `1` when `source_pressure` is invalid or non-monotonic,
/// `2` when `target_pressure` is not strictly increasing, `3` when log interpolation encounters
/// non-positive pressure, and `4` when a target pressure lies outside the source range.
pub fn interp_pressure_profile_no_extrap(
    source_pressure: &[f64],
    source_values: &[f64],
    target_pressure: &[f64],
    interp_kind: i32,
    target_values: &mut [f64],
) -> Result<i32, String> {
    if source_pressure.len() != source_values.len() {
        return Err("source_pressure and source_values must have the same length".to_string());
    }
    if target_values.len() != target_pressure.len() {
        return Err("target_values and target_pressure must have the same length".to_string());
    }
    let mut p_work = Vec::with_capacity(source_pressure.len());
    let mut v_work = Vec::with_capacity(source_values.len());
    Ok(interp_pressure_profile_no_extrap_with_scratch(
        source_pressure,
        source_values,
        target_pressure,
        interp_kind,
        target_values,
        &mut p_work,
        &mut v_work,
    ))
}

/// Precomputed ascending source-pressure metadata shared across batched profiles.
pub(super) struct PreparedSourcePressure {
    pub(super) valid: bool,
    pub(super) reversed: bool,
    pub(super) interp_kind: i32,
    pub(super) p_asc: Vec<f64>,
    pub(super) ln_p_asc: Vec<f64>,
    pub(super) inv_delta: Vec<f64>,
}

impl PreparedSourcePressure {
    pub(super) fn new(source_pressure: &[f64], interp_kind: i32) -> Self {
        let nin = source_pressure.len();
        if nin < 2 {
            return Self {
                valid: false,
                reversed: false,
                interp_kind,
                p_asc: Vec::new(),
                ln_p_asc: Vec::new(),
                inv_delta: Vec::new(),
            };
        }
        let reversed = source_pressure[0] > source_pressure[nin - 1];
        let p_asc: Vec<f64> = if reversed {
            source_pressure.iter().rev().copied().collect()
        } else {
            source_pressure.to_vec()
        };
        for idx in 0..nin - 1 {
            if p_asc[idx] >= p_asc[idx + 1] || !p_asc[idx].is_finite() {
                return Self {
                    valid: false,
                    reversed,
                    interp_kind,
                    p_asc: Vec::new(),
                    ln_p_asc: Vec::new(),
                    inv_delta: Vec::new(),
                };
            }
        }
        if !p_asc[nin - 1].is_finite() {
            return Self {
                valid: false,
                reversed,
                interp_kind,
                p_asc: Vec::new(),
                ln_p_asc: Vec::new(),
                inv_delta: Vec::new(),
            };
        }
        if interp_kind == 2 && p_asc.iter().any(|&p| p <= 0.0) {
            return Self {
                valid: false,
                reversed,
                interp_kind,
                p_asc: Vec::new(),
                ln_p_asc: Vec::new(),
                inv_delta: Vec::new(),
            };
        }

        let mut ln_p_asc = Vec::new();
        let mut inv_delta = Vec::with_capacity(nin - 1);
        if interp_kind == 1 {
            for idx in 0..nin - 1 {
                inv_delta.push(1.0 / (p_asc[idx + 1] - p_asc[idx]));
            }
        } else {
            ln_p_asc.reserve(nin);
            for &p in &p_asc {
                ln_p_asc.push(p.ln());
            }
            for idx in 0..nin - 1 {
                inv_delta.push(1.0 / (ln_p_asc[idx + 1] - ln_p_asc[idx]));
            }
        }

        Self {
            valid: true,
            reversed,
            interp_kind,
            p_asc,
            ln_p_asc,
            inv_delta,
        }
    }

    /// Interpolates both `u_src` and `t_src` onto `target_pressure` in a single bracket walk.
    /// Returns `0` on success or nonzero on invalid/out-of-range `target_pressure`.
    #[inline]
    pub(super) fn interp_pair_no_extrap(
        &self,
        u_src: &[f64],
        t_src: &[f64],
        target_pressure: &[f64],
        u_out: &mut [f64],
        t_out: &mut [f64],
    ) -> i32 {
        if !self.valid {
            return 1;
        }
        let nin = self.p_asc.len();
        let nout = target_pressure.len();
        if nout > 1 {
            for idx in 0..nout - 1 {
                if target_pressure[idx] >= target_pressure[idx + 1] {
                    return 2;
                }
            }
        }
        if self.interp_kind == 2 && target_pressure.iter().any(|&p| p <= 0.0) {
            return 3;
        }

        let p_min = self.p_asc[0];
        let p_max = self.p_asc[nin - 1];
        let mut jdx = 0usize;
        for idx in 0..nout {
            let target_level = target_pressure[idx];
            if target_level < p_min || target_level > p_max {
                return 4;
            }
            while jdx < nin - 2 && target_level > self.p_asc[jdx + 1] {
                jdx += 1;
            }
            let src_lo_idx = if self.reversed { nin - 1 - jdx } else { jdx };
            let src_hi_idx = if self.reversed {
                nin - 2 - jdx
            } else {
                jdx + 1
            };

            if target_level == self.p_asc[jdx] {
                u_out[idx] = u_src[src_lo_idx];
                t_out[idx] = t_src[src_lo_idx];
                continue;
            }
            if target_level == self.p_asc[jdx + 1] {
                u_out[idx] = u_src[src_hi_idx];
                t_out[idx] = t_src[src_hi_idx];
                continue;
            }

            let frac = if self.interp_kind == 1 {
                (target_level - self.p_asc[jdx]) * self.inv_delta[jdx]
            } else {
                (target_level.ln() - self.ln_p_asc[jdx]) * self.inv_delta[jdx]
            };
            let u_lo = u_src[src_lo_idx];
            let t_lo = t_src[src_lo_idx];
            u_out[idx] = u_lo + (u_src[src_hi_idx] - u_lo) * frac;
            t_out[idx] = t_lo + (t_src[src_hi_idx] - t_lo) * frac;
        }

        0
    }
}

pub(super) fn interp_pressure_profile_no_extrap_with_scratch(
    source_pressure: &[f64],
    source_values: &[f64],
    target_pressure: &[f64],
    interp_kind: i32,
    target_values: &mut [f64],
    pressure_work: &mut Vec<f64>,
    values_work: &mut Vec<f64>,
) -> i32 {
    let nin = source_pressure.len();
    let nout = target_pressure.len();
    target_values.fill(0.0);

    if nin < 2 {
        return 1;
    }

    pressure_work.clear();
    values_work.clear();
    if source_pressure[0] > source_pressure[nin - 1] {
        pressure_work.extend(source_pressure.iter().rev().copied());
        values_work.extend(source_values.iter().rev().copied());
    } else {
        pressure_work.extend_from_slice(source_pressure);
        values_work.extend_from_slice(source_values);
    }

    for idx in 0..nin - 1 {
        if pressure_work[idx] >= pressure_work[idx + 1] {
            return 1;
        }
    }

    if nout > 1 {
        for idx in 0..nout - 1 {
            if target_pressure[idx] >= target_pressure[idx + 1] {
                return 2;
            }
        }
    }

    if interp_kind == 2
        && (pressure_work.iter().any(|&p| p <= 0.0) || target_pressure.iter().any(|&p| p <= 0.0))
    {
        return 3;
    }

    let mut jdx = 0usize;
    for idx in 0..nout {
        let target_level = target_pressure[idx];
        if target_level < pressure_work[0] || target_level > pressure_work[nin - 1] {
            return 4;
        }
        while jdx < nin - 2 && target_level > pressure_work[jdx + 1] {
            jdx += 1;
        }
        if target_level == pressure_work[jdx] {
            target_values[idx] = values_work[jdx];
            continue;
        }
        if target_level == pressure_work[jdx + 1] {
            target_values[idx] = values_work[jdx + 1];
            continue;
        }

        let source_lo = pressure_work[jdx];
        let source_hi = pressure_work[jdx + 1];
        let value_lo = values_work[jdx];
        let value_hi = values_work[jdx + 1];
        if interp_kind == 1 {
            let delta_pressure = source_hi - source_lo;
            target_values[idx] =
                value_lo + ((value_hi - value_lo) / delta_pressure) * (target_level - source_lo);
        } else {
            let delta_pressure = source_hi.ln() - source_lo.ln();
            target_values[idx] = value_lo
                + ((value_hi - value_lo) / delta_pressure) * (target_level.ln() - source_lo.ln());
        }
    }

    0
}

/// Applies a centered running mean of width `window` while ignoring `NaN` samples.
pub fn apply_centered_running_mean(
    values: &[f64],
    window: i32,
    smoothed: &mut [f64],
) -> Result<(), String> {
    if smoothed.len() != values.len() {
        return Err("smoothed and values must have the same length".to_string());
    }
    apply_centered_running_mean_unchecked(values, window, smoothed);
    Ok(())
}

pub(super) fn apply_centered_running_mean_unchecked(
    values: &[f64],
    window: i32,
    smoothed: &mut [f64],
) {
    if window <= 1 {
        smoothed.copy_from_slice(values);
        return;
    }
    let n = values.len();
    if n == 0 {
        return;
    }
    let half_window = (window as usize) / 2;
    for (i, dst) in smoothed.iter_mut().enumerate() {
        let j_start = i.saturating_sub(half_window);
        let j_end = (i + half_window).min(n - 1);
        let mut value_sum = 0.0_f64;
        let mut count_valid = 0usize;
        for &v in &values[j_start..=j_end] {
            if v.is_nan() {
                continue;
            }
            value_sum += v;
            count_valid += 1;
        }
        *dst = if count_valid > 0 {
            value_sum / (count_valid as f64)
        } else {
            f64::NAN
        };
    }
}

/// Collapses a barotropic growth-rate spectrum to `(max_growth, ier)`.
///
/// Returns `ier = 0` on success, or `ier = 200` when no finite (non-`NaN`) sample exists.
pub fn finalize_barot_growth(growth: &[f64]) -> (f64, i32) {
    match max_non_nan(growth) {
        Some(v) => (v, 0),
        None => (f64::NAN, 200),
    }
}

/// Computes the Chemke-style barotropic growth rate for a latitude profile `(lat, u)`.
///
/// Returns `(max_growth, ier)` where `ier == 0` on success, `1` when `lat.len() < 3`,
/// and `200` when no finite growth-rate sample exists.
pub fn dbarot_growth_rate_1d(lat: &[f64], u: &[f64]) -> Result<(f64, i32), String> {
    if lat.len() != u.len() {
        return Err("lat and u must have the same length".to_string());
    }
    let nlat = lat.len();
    if nlat < 3 {
        return Ok((f64::NAN, 1));
    }

    let mut y = Vec::with_capacity(nlat);
    let mut beta_arr = Vec::with_capacity(nlat);
    for &phi in lat {
        let rad = DEG_TO_RAD * phi;
        y.push(rad * RADIUS);
        beta_arr.push(2.0 * OMEGA * rad.cos() / RADIUS);
    }

    let mut dy1 = Vec::with_capacity(nlat - 1);
    let mut dy = Vec::with_capacity(nlat - 1);
    for i in 0..nlat - 1 {
        dy1.push((y[i + 1] + y[i]) * 0.5);
        let mid_cos = (DEG_TO_RAD * ((lat[i + 1] + lat[i]) * 0.5)).cos();
        dy.push((y[i + 1] - y[i]) * mid_cos);
    }

    let mut dy2 = Vec::with_capacity(nlat - 2);
    for i in 0..nlat - 2 {
        dy2.push(dy1[i + 1] - dy1[i]);
    }

    let y1 = dy[0];
    let y2 = dy[nlat - 2];

    let mut a_diag_linear = vec![0.0_f64; nlat];
    let mut a_lower_coeff = vec![0.0_f64; nlat - 1];
    let mut a_upper_coeff = vec![0.0_f64; nlat - 1];
    let mut b_diag_base = vec![0.0_f64; nlat];
    let mut b_lower_coeff = vec![0.0_f64; nlat - 1];
    let mut b_upper_coeff = vec![0.0_f64; nlat - 1];

    a_diag_linear[0] = beta_arr[0]
        + u[0] / y1 * (-1.0 / y1 - 1.0 / dy[0])
        - (1.0 / y1) * (((-u[0]) / y1) - ((u[0] - u[1]) / dy[0]));
    b_diag_base[0] = (1.0 / y1) * (-1.0 / y1 - 1.0 / dy[0]);
    a_upper_coeff[0] = u[0] / (y1 * dy[0]);
    b_upper_coeff[0] = 1.0 / (y1 * dy[0]);

    for n in 1..nlat - 1 {
        a_lower_coeff[n - 1] = u[n] / (dy2[n - 1] * dy[n - 1]);
        a_upper_coeff[n] = u[n] / (dy2[n - 1] * dy[n]);
        a_diag_linear[n] = beta_arr[n]
            + u[n] / dy2[n - 1] * (-1.0 / dy[n - 1] - 1.0 / dy[n])
            - (1.0 / dy2[n - 1])
                * (((u[n - 1] - u[n]) / dy[n - 1]) - ((u[n] - u[n + 1]) / dy[n]));
        b_lower_coeff[n - 1] = 1.0 / (dy2[n - 1] * dy[n - 1]);
        b_upper_coeff[n] = 1.0 / (dy2[n - 1] * dy[n]);
        b_diag_base[n] = (1.0 / dy2[n - 1]) * (-1.0 / dy[n - 1] - 1.0 / dy[n]);
    }

    let last = nlat - 1;
    a_lower_coeff[last - 1] = u[last] / (y2 * dy[last - 1]);
    b_lower_coeff[last - 1] = 1.0 / (y2 * dy[last - 1]);
    a_diag_linear[last] = beta_arr[last]
        + u[last] / y2 * (-1.0 / dy[last - 1] - 1.0 / y2)
        - (1.0 / y2) * (((u[last - 1] - u[last]) / dy[last - 1]) - u[last] / y2);
    b_diag_base[last] = (1.0 / y2) * (-1.0 / dy[last - 1] - 1.0 / y2);

    let mut growth = [f64::NAN; NWAVENUMBERS];
    solve_wavenumber_spectrum(
        nlat,
        u,
        &a_diag_linear,
        &a_lower_coeff,
        &a_upper_coeff,
        &b_diag_base,
        &b_lower_coeff,
        &b_upper_coeff,
        WAVENUMBER_STEP,
        &mut growth,
        None,
    );

    Ok(finalize_barot_growth(&growth))
}
