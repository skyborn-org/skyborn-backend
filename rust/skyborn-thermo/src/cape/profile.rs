use std::mem::MaybeUninit;

use super::{CapeResult, MostUnstableParcel, STACK_LEVELS};

const EPS: f64 = 0.622;
const RD: f64 = 287.05;
const CP: f64 = 1004.0;
const LV: f64 = 2.5e6;
const KAPPA: f64 = RD / CP;
const STACK_EXT_LEVELS: usize = 2 * STACK_LEVELS + 2;

#[inline(always)]
pub(super) fn sat_vapor_pressure_hpa(tc: f64) -> f64 {
    6.112 * (17.67 * tc / (tc + 243.5)).exp()
}

#[inline(always)]
fn sat_vapor_pressure_pa_from_tk(tk: f64) -> f64 {
    sat_vapor_pressure_hpa(tk - 273.15) * 100.0
}

#[inline(always)]
fn mixing_ratio_from_e_pa(p_pa: f64, e_pa: f64) -> f64 {
    let e = e_pa.max(1.0e-8).min(0.99 * p_pa);
    EPS * e / (p_pa - e)
}

#[inline(always)]
fn virtual_temp_k(tk: f64, mixing_ratio: f64) -> f64 {
    tk * (mixing_ratio + EPS) / (EPS * (1.0 + mixing_ratio))
}

#[inline(always)]
fn dt_dp_moist(p_pa: f64, t_k: f64) -> f64 {
    let es = sat_vapor_pressure_pa_from_tk(t_k);
    let rs = mixing_ratio_from_e_pa(p_pa, es);
    let num = RD * t_k + LV * rs;
    let den = CP + (LV * LV * rs * EPS) / (RD * t_k * t_k);
    (num / den) / p_pa
}

#[inline]
fn rk4_integrate_moist_t(p_start_pa: f64, t_start_k: f64, p_target_pa: f64) -> f64 {
    let dp_total = p_target_pa - p_start_pa;
    if !dp_total.is_finite() {
        return f64::NAN;
    }
    if dp_total.abs() < 1.0e-9 {
        return t_start_k;
    }

    let nstep = (dp_total.abs() / 200.0) as usize + 1;
    let h = dp_total / (nstep as f64);
    let mut p = p_start_pa;
    let mut t = t_start_k;
    for _ in 0..nstep {
        let k1 = dt_dp_moist(p, t);
        let k2 = dt_dp_moist(p + 0.5 * h, t + 0.5 * h * k1);
        let k3 = dt_dp_moist(p + 0.5 * h, t + 0.5 * h * k2);
        let k4 = dt_dp_moist(p + h, t + h * k3);
        t += (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        p += h;
    }
    t
}

#[inline]
pub(super) fn lcl_bolton(p_hpa: f64, tc: f64, tdc: f64) -> (f64, f64) {
    let t = tc + 273.15;
    let td = (tdc + 273.15).max(173.15);
    let tlcl_k = 56.0 + 1.0 / (1.0 / (td - 56.0) + (t / td).ln() / 800.0);
    let plcl_hpa = p_hpa * (tlcl_k / t).powf(1.0 / KAPPA);
    (plcl_hpa, tlcl_k)
}

#[inline]
fn thetae_bolton_like_metpy(p_hpa: f64, tc: f64, tdc: f64) -> f64 {
    let t = tc + 273.15;
    let td = (tdc + 273.15).max(173.15);
    let p_pa = p_hpa * 100.0;
    let e_pa = sat_vapor_pressure_hpa(tdc) * 100.0;
    let r = mixing_ratio_from_e_pa(p_pa, e_pa);
    let t_l = 56.0 + 1.0 / (1.0 / (td - 56.0) + (t / td).ln() / 800.0);
    let th_l = t * (100_000.0 / (p_pa - e_pa)).powf(KAPPA) * (t / t_l).powf(0.28 * r);
    th_l * (r * (1.0 + 0.448 * r) * (3036.0 / t_l - 1.78)).exp()
}

pub(super) struct CapeWorkspace<'a> {
    pub(super) p: &'a mut [f64],
    pub(super) t: &'a mut [f64],
    pub(super) td: &'a mut [f64],
    pub(super) t_par_k: &'a mut [f64],
    pub(super) y: &'a mut [f64],
    pub(super) p_ext: &'a mut [f64],
    pub(super) y_ext: &'a mut [f64],
}

pub(super) struct StackCapeBuffers {
    p: [f64; STACK_LEVELS],
    t: [f64; STACK_LEVELS],
    td: [f64; STACK_LEVELS],
    t_par_k: [f64; STACK_LEVELS],
    y: [f64; STACK_LEVELS],
    p_ext: [f64; STACK_EXT_LEVELS],
    y_ext: [f64; STACK_EXT_LEVELS],
}

impl StackCapeBuffers {
    #[inline]
    pub(super) fn new() -> Self {
        Self {
            p: [0.0; STACK_LEVELS],
            t: [0.0; STACK_LEVELS],
            td: [0.0; STACK_LEVELS],
            t_par_k: [0.0; STACK_LEVELS],
            y: [0.0; STACK_LEVELS],
            p_ext: [0.0; STACK_EXT_LEVELS],
            y_ext: [0.0; STACK_EXT_LEVELS],
        }
    }

    #[inline]
    pub(super) fn as_workspace(&mut self, nlev: usize) -> CapeWorkspace<'_> {
        let ext_len = 2 * nlev + 2;
        CapeWorkspace {
            p: &mut self.p[..nlev],
            t: &mut self.t[..nlev],
            td: &mut self.td[..nlev],
            t_par_k: &mut self.t_par_k[..nlev],
            y: &mut self.y[..nlev],
            p_ext: &mut self.p_ext[..ext_len],
            y_ext: &mut self.y_ext[..ext_len],
        }
    }
}

pub(super) struct HeapCapeBuffers {
    p: Vec<f64>,
    t: Vec<f64>,
    td: Vec<f64>,
    t_par_k: Vec<f64>,
    y: Vec<f64>,
    p_ext: Vec<f64>,
    y_ext: Vec<f64>,
}

impl HeapCapeBuffers {
    pub(super) fn new(nlev: usize) -> Self {
        let ext_len = 2 * nlev + 2;
        Self {
            p: vec![0.0; nlev],
            t: vec![0.0; nlev],
            td: vec![0.0; nlev],
            t_par_k: vec![0.0; nlev],
            y: vec![0.0; nlev],
            p_ext: vec![0.0; ext_len],
            y_ext: vec![0.0; ext_len],
        }
    }

    #[inline]
    pub(super) fn as_workspace(&mut self) -> CapeWorkspace<'_> {
        CapeWorkspace {
            p: &mut self.p,
            t: &mut self.t,
            td: &mut self.td,
            t_par_k: &mut self.t_par_k,
            y: &mut self.y,
            p_ext: &mut self.p_ext,
            y_ext: &mut self.y_ext,
        }
    }
}

#[inline]
pub(super) fn clean_and_sort_slices(
    p_in: &[f64],
    t_in: &[f64],
    td_in: &[f64],
    p_out: &mut [f64],
    t_out: &mut [f64],
    td_out: &mut [f64],
) -> usize {
    let mut m = 0usize;
    for ((&pv, &tv), &tdv) in p_in.iter().zip(t_in.iter()).zip(td_in.iter()) {
        if pv.is_finite() && tv.is_finite() && tdv.is_finite() {
            p_out[m] = pv;
            t_out[m] = tv;
            td_out[m] = tdv;
            m += 1;
        }
    }
    if m > 1 && p_out[0] < p_out[m - 1] {
        p_out[..m].reverse();
        t_out[..m].reverse();
        td_out[..m].reverse();
    }
    m
}

pub(super) fn parcel_temp_profile(
    p_hpa: &[f64],
    t_c: &[f64],
    plcl_hpa: f64,
    tlcl_k: f64,
    t_par_k: &mut [f64],
) {
    let m = p_hpa.len();
    let t0_k = t_c[0] + 273.15;
    let p0_hpa = p_hpa[0];

    let mut k = 0usize;
    while k < m && p_hpa[k] >= plcl_hpa {
        t_par_k[k] = t0_k * (p_hpa[k] / p0_hpa).powf(KAPPA);
        k += 1;
    }
    if k >= m {
        return;
    }

    t_par_k[k] = rk4_integrate_moist_t(plcl_hpa * 100.0, tlcl_k, p_hpa[k] * 100.0);
    for k2 in (k + 1)..m {
        t_par_k[k2] =
            rk4_integrate_moist_t(p_hpa[k2 - 1] * 100.0, t_par_k[k2 - 1], p_hpa[k2] * 100.0);
    }
}

#[inline]
fn interp_zero_pressure(p0: f64, y0: f64, p1: f64, y1: f64) -> f64 {
    if (y1 - y0).abs() > 1.0e-12 {
        let lnp0 = p0.ln();
        let lnp1 = p1.ln();
        let w = (0.0 - y0) / (y1 - y0);
        (lnp0 + w * (lnp1 - lnp0)).exp()
    } else {
        p1
    }
}

fn append_zero_crossings(
    p: &[f64],
    y: &[f64],
    p_ext: &mut [f64],
    y_ext: &mut [f64],
) -> usize {
    let m = p.len();
    if m == 0 {
        return 0;
    }
    p_ext[0] = p[0];
    y_ext[0] = y[0];
    let mut n_ext = 1usize;

    for k in 1..m {
        let y0 = y[k - 1];
        let y1 = y[k];
        let cross_neg_pos_or_zero = (y0 < 0.0 && y1 > 0.0)
            || (y0 < 0.0 && y1.abs() < 1.0e-12)
            || (y0.abs() < 1.0e-12 && y1 < 0.0);
        let cross_pos_neg = (y0 > 0.0 && y1 < 0.0) || (y0.abs() < 1.0e-12 && y1 > 0.0);
        if cross_neg_pos_or_zero || cross_pos_neg {
            let p_zero = interp_zero_pressure(p[k - 1], y0, p[k], y1);
            if (p_zero - p[k]).abs() > 1.0e-6 && (p_zero - p[k - 1]).abs() > 1.0e-6 {
                p_ext[n_ext] = p_zero;
                y_ext[n_ext] = 0.0;
                n_ext += 1;
            }
        }
        p_ext[n_ext] = p[k];
        y_ext[n_ext] = y1;
        n_ext += 1;
    }
    n_ext
}

#[inline]
fn is_close_ge(a: f64, b: f64, rtol: f64, atol: f64) -> bool {
    a >= b || (a - b).abs() <= atol + rtol * b.abs()
}

#[inline]
fn is_close_le(a: f64, b: f64, rtol: f64, atol: f64) -> bool {
    a <= b || (a - b).abs() <= atol + rtol * b.abs()
}

pub(super) fn cape_from_clean_sorted(
    p: &[f64],
    t: &[f64],
    td: &[f64],
    t_par_k: &mut [f64],
    y: &mut [f64],
    p_ext: &mut [f64],
    y_ext: &mut [f64],
) -> CapeResult {
    let m = p.len();
    if m < 2 {
        return CapeResult::default();
    }

    let t0_c = t[0];
    let td0_c = td[0];
    let p0_hpa = p[0];

    let (plcl_actual, tlcl_k) = lcl_bolton(p0_hpa, t0_c, td0_c);
    parcel_temp_profile(p, t, plcl_actual, tlcl_k, &mut t_par_k[..m]);

    let es0_pa = sat_vapor_pressure_hpa(td0_c) * 100.0;
    let r_par_below = mixing_ratio_from_e_pa(p0_hpa * 100.0, es0_pa);
    let mut tv1_c = 0.0;

    for k in 0..m {
        let p_pa = p[k] * 100.0;
        let r_par = if p[k] >= plcl_actual {
            r_par_below
        } else {
            let es_par_pa = sat_vapor_pressure_pa_from_tk(t_par_k[k]);
            mixing_ratio_from_e_pa(p_pa, es_par_pa)
        };
        let es_env_pa = sat_vapor_pressure_hpa(td[k]) * 100.0;
        let r_env = mixing_ratio_from_e_pa(p_pa, es_env_pa);
        let tv_par = virtual_temp_k(t_par_k[k], r_par);
        let tv_env = virtual_temp_k(t[k] + 273.15, r_env);
        if k == 0 {
            tv1_c = tv_par - 273.15;
        }
        y[k] = tv_par - tv_env;
    }

    let (plcl_lfc, _) = lcl_bolton(p0_hpa, tv1_c, td0_c);

    // Scan direction = +1 crossings (neg -> pos or neg -> ~0) and direction = -1 crossings.
    let mut n_lfc = 0usize;
    let mut first_lfc_above_lcl: Option<f64> = None;
    let mut n_el = 0usize;
    let mut min_el_cross = f64::INFINITY;
    let mut last_el_above_lcl: Option<f64> = None;

    for k in 1..m {
        let y0 = y[k - 1];
        let y1 = y[k];
        if (y0 < 0.0 && y1 > 0.0) || (y0 < 0.0 && y1.abs() < 1.0e-12) {
            let p_zero = interp_zero_pressure(p[k - 1], y0, p[k], y1);
            n_lfc += 1;
            if first_lfc_above_lcl.is_none() && p_zero < plcl_lfc {
                first_lfc_above_lcl = Some(p_zero);
            }
        }
        if (y0 > 0.0 && y1 < 0.0) || (y0.abs() < 1.0e-12 && y1 < 0.0) {
            let p_zero = interp_zero_pressure(p[k - 1], y0, p[k], y1);
            n_el += 1;
            if p_zero < min_el_cross {
                min_el_cross = p_zero;
            }
            if p_zero < plcl_lfc {
                last_el_above_lcl = Some(p_zero);
            }
        }
    }

    let mut no_lfc = false;
    let mut lfc = f64::NAN;
    if n_lfc == 0 {
        let has_pos_above = (0..m).any(|k| p[k] < plcl_lfc && y[k] > 0.0);
        if !has_pos_above {
            no_lfc = true;
        } else {
            lfc = plcl_lfc;
        }
    } else if let Some(p_cross) = first_lfc_above_lcl {
        lfc = p_cross;
    } else if n_el > 0 && min_el_cross > plcl_lfc {
        no_lfc = true;
    } else {
        lfc = plcl_lfc;
    }

    if no_lfc {
        return CapeResult {
            cape: 0.0,
            cin: 0.0,
            lfc_p: f64::NAN,
            el_p: f64::NAN,
        };
    }

    let el_p = if y[m - 1] > 0.0 {
        p[m - 1]
    } else if let Some(p_cross) = last_el_above_lcl {
        p_cross
    } else {
        p[m - 1]
    };

    let n_ext = append_zero_crossings(p, &y[..m], p_ext, y_ext);
    let rtol = 1.0e-5;
    let atol = 1.0e-8;

    let mut cin_integral = 0.0;
    for i in 0..n_ext.saturating_sub(1) {
        if is_close_ge(p_ext[i], lfc, rtol, atol) && is_close_ge(p_ext[i + 1], lfc, rtol, atol) {
            let dlnp = p_ext[i + 1].ln() - p_ext[i].ln();
            cin_integral += 0.5 * (y_ext[i] + y_ext[i + 1]) * dlnp;
        }
    }
    let mut cin = -RD * cin_integral;
    if cin > 0.0 {
        cin = 0.0;
    }

    let mut cape_integral = 0.0;
    for i in 0..n_ext.saturating_sub(1) {
        if is_close_le(p_ext[i], lfc, rtol, atol)
            && is_close_ge(p_ext[i], el_p, rtol, atol)
            && is_close_le(p_ext[i + 1], lfc, rtol, atol)
            && is_close_ge(p_ext[i + 1], el_p, rtol, atol)
        {
            let dlnp = p_ext[i + 1].ln() - p_ext[i].ln();
            cape_integral += 0.5 * (y_ext[i] + y_ext[i + 1]) * dlnp;
        }
    }
    let mut cape = -RD * cape_integral;
    if !cape.is_finite() {
        cape = 0.0;
    }
    if !cin.is_finite() {
        cin = 0.0;
    }

    CapeResult {
        cape,
        cin,
        lfc_p: lfc,
        el_p,
    }
}

#[inline]
pub(super) fn most_unstable_search(
    p: &[f64],
    t: &[f64],
    td: &[f64],
    depth_hpa: f64,
) -> Option<usize> {
    let m = p.len();
    if m < 1 {
        return None;
    }
    let bottom_p = p[0];
    let top_p = bottom_p - depth_hpa;
    let mut te_max = -f64::MAX;
    let mut k0: Option<usize> = None;
    for k in 0..m {
        if p[k] <= bottom_p && p[k] >= top_p - 1.0e-9 {
            let te = thetae_bolton_like_metpy(p[k], t[k], td[k]);
            if te > te_max {
                te_max = te;
                k0 = Some(k);
            }
        }
    }
    k0
}

fn cape_profile_ws(
    p_in: &[f64],
    t_in: &[f64],
    td_in: &[f64],
    ws: &mut CapeWorkspace<'_>,
) -> CapeResult {
    let m = clean_and_sort_slices(p_in, t_in, td_in, ws.p, ws.t, ws.td);
    if m < 2 {
        return CapeResult::default();
    }
    cape_from_clean_sorted(
        &ws.p[..m],
        &ws.t[..m],
        &ws.td[..m],
        ws.t_par_k,
        ws.y,
        ws.p_ext,
        ws.y_ext,
    )
}

fn mucape_profile_ws(
    p_in: &[f64],
    t_in: &[f64],
    td_in: &[f64],
    depth_hpa: f64,
    ws: &mut CapeWorkspace<'_>,
) -> CapeResult {
    let m = clean_and_sort_slices(p_in, t_in, td_in, ws.p, ws.t, ws.td);
    if m < 2 {
        return CapeResult::default();
    }
    let Some(k0) = most_unstable_search(&ws.p[..m], &ws.t[..m], &ws.td[..m], depth_hpa) else {
        return CapeResult::default();
    };
    if m - k0 < 2 {
        return CapeResult::default();
    }
    if ws.p[k0] < ws.p[m - 1] {
        ws.p[k0..m].reverse();
        ws.t[k0..m].reverse();
        ws.td[k0..m].reverse();
    }
    cape_from_clean_sorted(
        &ws.p[k0..m],
        &ws.t[k0..m],
        &ws.td[k0..m],
        ws.t_par_k,
        ws.y,
        ws.p_ext,
        ws.y_ext,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn parcel_profile_slices(
    p_in: &[f64],
    t_in: &[f64],
    td_in: &[f64],
    p_buf: &mut [f64],
    t_buf: &mut [f64],
    td_buf: &mut [f64],
    t_par_k: &mut [f64],
    out: &mut [MaybeUninit<f64>],
) {
    let nlev = p_in.len();
    for slot in out.iter_mut() {
        slot.write(f64::NAN);
    }
    let m = clean_and_sort_slices(p_in, t_in, td_in, p_buf, t_buf, td_buf);
    if m < 2 {
        return;
    }
    let (plcl_hpa, tlcl_k) = lcl_bolton(p_buf[0], t_buf[0], td_buf[0]);
    parcel_temp_profile(&p_buf[..m], &t_buf[..m], plcl_hpa, tlcl_k, &mut t_par_k[..m]);

    for k in 0..nlev {
        for j in 0..m {
            if (p_in[k] - p_buf[j]).abs() < 1.0e-9
                && (t_in[k] - t_buf[j]).abs() < 1.0e-9
                && (td_in[k] - td_buf[j]).abs() < 1.0e-9
            {
                out[k].write(t_par_k[j] - 273.15);
                break;
            }
        }
    }
}

fn validate_1d(p: &[f64], t: &[f64], td: &[f64]) -> Result<usize, String> {
    let nlev = p.len();
    if t.len() != nlev || td.len() != nlev {
        return Err("pressure, temperature, and dewpoint must share a length".to_string());
    }
    Ok(nlev)
}

/// Compute surface-based CAPE, CIN, LFC pressure, and EL pressure for a single vertical profile.
pub fn cape_profile(
    pressure_hpa: &[f64],
    temperature_c: &[f64],
    dewpoint_c: &[f64],
) -> Result<CapeResult, String> {
    let nlev = validate_1d(pressure_hpa, temperature_c, dewpoint_c)?;
    if nlev < 2 {
        return Ok(CapeResult::default());
    }
    if nlev <= STACK_LEVELS {
        let mut bufs = StackCapeBuffers::new();
        let mut ws = bufs.as_workspace(nlev);
        Ok(cape_profile_ws(pressure_hpa, temperature_c, dewpoint_c, &mut ws))
    } else {
        let mut bufs = HeapCapeBuffers::new(nlev);
        let mut ws = bufs.as_workspace();
        Ok(cape_profile_ws(pressure_hpa, temperature_c, dewpoint_c, &mut ws))
    }
}

/// Compute the surface-based parcel temperature profile (Celsius) into a pre-allocated buffer.
pub fn parcel_profile_into_uninit(
    pressure_hpa: &[f64],
    temperature_c: &[f64],
    dewpoint_c: &[f64],
    out: &mut [MaybeUninit<f64>],
) -> Result<(), String> {
    let nlev = validate_1d(pressure_hpa, temperature_c, dewpoint_c)?;
    if out.len() != nlev {
        return Err("output buffer length must match profile length".to_string());
    }
    if nlev == 0 {
        return Ok(());
    }
    if nlev < 2 {
        for slot in out.iter_mut() {
            slot.write(f64::NAN);
        }
        return Ok(());
    }

    if nlev <= STACK_LEVELS {
        let mut p_buf = [0.0; STACK_LEVELS];
        let mut t_buf = [0.0; STACK_LEVELS];
        let mut td_buf = [0.0; STACK_LEVELS];
        let mut t_par_k = [0.0; STACK_LEVELS];
        parcel_profile_slices(
            pressure_hpa,
            temperature_c,
            dewpoint_c,
            &mut p_buf[..nlev],
            &mut t_buf[..nlev],
            &mut td_buf[..nlev],
            &mut t_par_k[..nlev],
            out,
        );
    } else {
        let mut p_buf = vec![0.0; nlev];
        let mut t_buf = vec![0.0; nlev];
        let mut td_buf = vec![0.0; nlev];
        let mut t_par_k = vec![0.0; nlev];
        parcel_profile_slices(
            pressure_hpa,
            temperature_c,
            dewpoint_c,
            &mut p_buf,
            &mut t_buf,
            &mut td_buf,
            &mut t_par_k,
            out,
        );
    }
    Ok(())
}

/// Find the most unstable parcel (maximum equivalent potential temperature) within `depth_hpa`
/// above the bottom level for a single vertical profile.
pub fn most_unstable_parcel(
    pressure_hpa: &[f64],
    temperature_c: &[f64],
    dewpoint_c: &[f64],
    depth_hpa: f64,
) -> Result<MostUnstableParcel, String> {
    let nlev = validate_1d(pressure_hpa, temperature_c, dewpoint_c)?;
    if nlev < 1 {
        return Ok(MostUnstableParcel::default());
    }

    if nlev <= STACK_LEVELS {
        let mut p_buf = [0.0; STACK_LEVELS];
        let mut t_buf = [0.0; STACK_LEVELS];
        let mut td_buf = [0.0; STACK_LEVELS];
        let m = clean_and_sort_slices(
            pressure_hpa,
            temperature_c,
            dewpoint_c,
            &mut p_buf[..nlev],
            &mut t_buf[..nlev],
            &mut td_buf[..nlev],
        );
        if m < 1 {
            return Ok(MostUnstableParcel::default());
        }
        if let Some(k0) = most_unstable_search(&p_buf[..m], &t_buf[..m], &td_buf[..m], depth_hpa) {
            return Ok(MostUnstableParcel {
                pressure: p_buf[k0],
                temperature: t_buf[k0],
                dewpoint: td_buf[k0],
                index: k0 as i32,
            });
        }
        Ok(MostUnstableParcel::default())
    } else {
        let mut p_buf = vec![0.0; nlev];
        let mut t_buf = vec![0.0; nlev];
        let mut td_buf = vec![0.0; nlev];
        let m = clean_and_sort_slices(
            pressure_hpa,
            temperature_c,
            dewpoint_c,
            &mut p_buf,
            &mut t_buf,
            &mut td_buf,
        );
        if m < 1 {
            return Ok(MostUnstableParcel::default());
        }
        if let Some(k0) = most_unstable_search(&p_buf[..m], &t_buf[..m], &td_buf[..m], depth_hpa) {
            return Ok(MostUnstableParcel {
                pressure: p_buf[k0],
                temperature: t_buf[k0],
                dewpoint: td_buf[k0],
                index: k0 as i32,
            });
        }
        Ok(MostUnstableParcel::default())
    }
}

/// Compute most unstable CAPE, CIN, LFC pressure, and EL pressure for a single vertical profile.
pub fn mucape_profile(
    pressure_hpa: &[f64],
    temperature_c: &[f64],
    dewpoint_c: &[f64],
    depth_hpa: f64,
) -> Result<CapeResult, String> {
    let nlev = validate_1d(pressure_hpa, temperature_c, dewpoint_c)?;
    if nlev < 2 {
        return Ok(CapeResult::default());
    }
    if nlev <= STACK_LEVELS {
        let mut bufs = StackCapeBuffers::new();
        let mut ws = bufs.as_workspace(nlev);
        Ok(mucape_profile_ws(
            pressure_hpa,
            temperature_c,
            dewpoint_c,
            depth_hpa,
            &mut ws,
        ))
    } else {
        let mut bufs = HeapCapeBuffers::new(nlev);
        let mut ws = bufs.as_workspace();
        Ok(mucape_profile_ws(
            pressure_hpa,
            temperature_c,
            dewpoint_c,
            depth_hpa,
            &mut ws,
        ))
    }
}
