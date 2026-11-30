//! Pure-Rust surface-based and most-unstable CAPE/CIN, LCL, parcel profile, and MUP kernels.
//!
//! Preserves 1:1 numerical parity with `src/skybornbackend/calc/cape/fortran/cape.f90`
//! (Bolton LCL, fixed-step RK4 moist pseudo-adiabat, MetPy `which_lfc='bottom'` /
//! `which_el='top'` zero-crossing log-pressure integration).

use std::mem::MaybeUninit;

use rayon::prelude::*;
use skyborn_core::PAR_WORK_THRESHOLD;

const EPS: f64 = 0.622;
const RD: f64 = 287.05;
const CP: f64 = 1004.0;
const LV: f64 = 2.5e6;
const KAPPA: f64 = RD / CP;
const STACK_LEVELS: usize = 256;
const STACK_EXT_LEVELS: usize = 2 * STACK_LEVELS + 2;

/// Output tuple from a single-profile CAPE/CIN computation.
#[derive(Clone, Copy, Debug)]
pub struct CapeResult {
    /// Convective available potential energy in `J kg^-1`.
    pub cape: f64,
    /// Convective inhibition in `J kg^-1` (`<= 0`).
    pub cin: f64,
    /// Level of free convection pressure in `hPa` (`NaN` if none).
    pub lfc_p: f64,
    /// Equilibrium level pressure in `hPa` (`NaN` if none).
    pub el_p: f64,
}

impl Default for CapeResult {
    fn default() -> Self {
        Self {
            cape: f64::NAN,
            cin: f64::NAN,
            lfc_p: f64::NAN,
            el_p: f64::NAN,
        }
    }
}

/// Output tuple from searching for the most unstable parcel in a profile.
#[derive(Clone, Copy, Debug)]
pub struct MostUnstableParcel {
    /// Pressure of the most unstable level in `hPa`.
    pub pressure: f64,
    /// Temperature of the most unstable level in Celsius.
    pub temperature: f64,
    /// Dewpoint of the most unstable level in Celsius.
    pub dewpoint: f64,
    /// 0-based index within the cleaned (finite, pressure-decreasing) profile (`-1` if none).
    pub index: i32,
}

impl Default for MostUnstableParcel {
    fn default() -> Self {
        Self {
            pressure: f64::NAN,
            temperature: f64::NAN,
            dewpoint: f64::NAN,
            index: -1,
        }
    }
}

/// Borrowed 3D `(nlev, nlat, nlon)` `float64` grid layout for zero-copy column access.
#[derive(Clone, Copy, Debug)]
pub enum GridInput3D<'a> {
    /// Fortran-contiguous `(nlev, nlat, nlon)`: level `k` is fastest; column `i * nlat + j` is contiguous.
    Fortran(&'a [f64]),
    /// C-contiguous `(nlev, nlat, nlon)`: longitude `i` is fastest; `(k, j, i)` is at `k * nlat * nlon + j * nlon + i`.
    COrder(&'a [f64]),
}

impl<'a> GridInput3D<'a> {
    #[inline]
    fn expected_len(self, nlev: usize, nlat: usize, nlon: usize) -> Option<usize> {
        nlev.checked_mul(nlat)?.checked_mul(nlon)
    }

    #[inline]
    fn slice_len(self) -> usize {
        match self {
            Self::Fortran(s) | Self::COrder(s) => s.len(),
        }
    }
}

#[inline(always)]
fn sat_vapor_pressure_hpa(tc: f64) -> f64 {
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
fn lcl_bolton(p_hpa: f64, tc: f64, tdc: f64) -> (f64, f64) {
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

struct CapeWorkspace<'a> {
    p: &'a mut [f64],
    t: &'a mut [f64],
    td: &'a mut [f64],
    t_par_k: &'a mut [f64],
    y: &'a mut [f64],
    p_ext: &'a mut [f64],
    y_ext: &'a mut [f64],
}

struct StackCapeBuffers {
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
    fn new() -> Self {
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
    fn as_workspace(&mut self, nlev: usize) -> CapeWorkspace<'_> {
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

struct HeapCapeBuffers {
    p: Vec<f64>,
    t: Vec<f64>,
    td: Vec<f64>,
    t_par_k: Vec<f64>,
    y: Vec<f64>,
    p_ext: Vec<f64>,
    y_ext: Vec<f64>,
}

impl HeapCapeBuffers {
    fn new(nlev: usize) -> Self {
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
    fn as_workspace(&mut self) -> CapeWorkspace<'_> {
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
fn clean_and_sort_slices(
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

#[inline]
fn clean_and_sort_grid_col(
    nlev: usize,
    nlat: usize,
    nlon: usize,
    col_f: usize,
    pressure: GridInput3D<'_>,
    temperature: GridInput3D<'_>,
    dewpoint: GridInput3D<'_>,
    p_out: &mut [f64],
    t_out: &mut [f64],
    td_out: &mut [f64],
) -> usize {
    if let (GridInput3D::Fortran(ps), GridInput3D::Fortran(ts), GridInput3D::Fortran(tds)) =
        (pressure, temperature, dewpoint)
    {
        let start = col_f * nlev;
        let end = start + nlev;
        return clean_and_sort_slices(
            &ps[start..end],
            &ts[start..end],
            &tds[start..end],
            p_out,
            t_out,
            td_out,
        );
    }

    let ncols = nlat * nlon;
    let i = col_f / nlat;
    let j = col_f - i * nlat;
    let col_c = j * nlon + i;
    let f_base = col_f * nlev;

    let mut m = 0usize;
    for k in 0..nlev {
        let pv = match pressure {
            GridInput3D::Fortran(s) => s[f_base + k],
            GridInput3D::COrder(s) => s[k * ncols + col_c],
        };
        let tv = match temperature {
            GridInput3D::Fortran(s) => s[f_base + k],
            GridInput3D::COrder(s) => s[k * ncols + col_c],
        };
        let tdv = match dewpoint {
            GridInput3D::Fortran(s) => s[f_base + k],
            GridInput3D::COrder(s) => s[k * ncols + col_c],
        };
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

fn parcel_temp_profile(p_hpa: &[f64], t_c: &[f64], plcl_hpa: f64, tlcl_k: f64, t_par_k: &mut [f64]) {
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
        let cross_neg_pos_or_zero =
            (y0 < 0.0 && y1 > 0.0) || (y0 < 0.0 && y1.abs() < 1.0e-12) || (y0.abs() < 1.0e-12 && y1 < 0.0);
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

fn cape_from_clean_sorted(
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
fn most_unstable_search(p: &[f64], t: &[f64], td: &[f64], depth_hpa: f64) -> Option<usize> {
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

fn parcel_profile_slices(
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

fn parcel_profile_grid_col(
    nlev: usize,
    nlat: usize,
    nlon: usize,
    col_f: usize,
    pressure: GridInput3D<'_>,
    temperature: GridInput3D<'_>,
    dewpoint: GridInput3D<'_>,
    p_buf: &mut [f64],
    t_buf: &mut [f64],
    td_buf: &mut [f64],
    t_par_k: &mut [f64],
    out: &mut [MaybeUninit<f64>],
) {
    if let (GridInput3D::Fortran(ps), GridInput3D::Fortran(ts), GridInput3D::Fortran(tds)) =
        (pressure, temperature, dewpoint)
    {
        let start = col_f * nlev;
        let end = start + nlev;
        parcel_profile_slices(
            &ps[start..end],
            &ts[start..end],
            &tds[start..end],
            p_buf,
            t_buf,
            td_buf,
            t_par_k,
            out,
        );
        return;
    }

    for slot in out.iter_mut() {
        slot.write(f64::NAN);
    }
    let m = clean_and_sort_grid_col(
        nlev,
        nlat,
        nlon,
        col_f,
        pressure,
        temperature,
        dewpoint,
        p_buf,
        t_buf,
        td_buf,
    );
    if m < 2 {
        return;
    }
    let (plcl_hpa, tlcl_k) = lcl_bolton(p_buf[0], t_buf[0], td_buf[0]);
    parcel_temp_profile(&p_buf[..m], &t_buf[..m], plcl_hpa, tlcl_k, &mut t_par_k[..m]);

    let ncols = nlat * nlon;
    let i = col_f / nlat;
    let j = col_f - i * nlat;
    let col_c = j * nlon + i;
    let f_base = col_f * nlev;

    for k in 0..nlev {
        let pv = match pressure {
            GridInput3D::Fortran(s) => s[f_base + k],
            GridInput3D::COrder(s) => s[k * ncols + col_c],
        };
        let tv = match temperature {
            GridInput3D::Fortran(s) => s[f_base + k],
            GridInput3D::COrder(s) => s[k * ncols + col_c],
        };
        let tdv = match dewpoint {
            GridInput3D::Fortran(s) => s[f_base + k],
            GridInput3D::COrder(s) => s[k * ncols + col_c],
        };
        for j_idx in 0..m {
            if (pv - p_buf[j_idx]).abs() < 1.0e-9
                && (tv - t_buf[j_idx]).abs() < 1.0e-9
                && (tdv - td_buf[j_idx]).abs() < 1.0e-9
            {
                out[k].write(t_par_k[j_idx] - 273.15);
                break;
            }
        }
    }
}

#[inline]
fn adaptive_chunk_cols(ncols: usize) -> usize {
    let threads = rayon::current_num_threads().max(1);
    (ncols / (threads * 4)).clamp(64, 512)
}

fn validate_1d(p: &[f64], t: &[f64], td: &[f64]) -> Result<usize, String> {
    let nlev = p.len();
    if t.len() != nlev || td.len() != nlev {
        return Err("pressure, temperature, and dewpoint must share a length".to_string());
    }
    Ok(nlev)
}

fn validate_3d_grid(
    nlev: usize,
    nlat: usize,
    nlon: usize,
    p: GridInput3D<'_>,
    t: GridInput3D<'_>,
    td: GridInput3D<'_>,
) -> Result<usize, String> {
    let expected = p
        .expected_len(nlev, nlat, nlon)
        .ok_or_else(|| "grid dimensions overflow".to_string())?;
    if p.slice_len() != expected || t.slice_len() != expected || td.slice_len() != expected {
        return Err("pressure, temperature, and dewpoint must share a shape".to_string());
    }
    Ok(nlat * nlon)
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

/// Compute surface-based CAPE, CIN, LFC pressure, and EL pressure for a 3D `(nlev, nlat, nlon)`
/// grid directly into pre-allocated Fortran-order `(nlat, nlon)` uninitialized buffers.
#[allow(clippy::too_many_arguments)]
pub fn cape_grid_into_uninit(
    nlev: usize,
    nlat: usize,
    nlon: usize,
    pressure: GridInput3D<'_>,
    temperature: GridInput3D<'_>,
    dewpoint: GridInput3D<'_>,
    cape_out: &mut [MaybeUninit<f64>],
    cin_out: &mut [MaybeUninit<f64>],
    lfc_out: &mut [MaybeUninit<f64>],
    el_out: &mut [MaybeUninit<f64>],
) -> Result<(), String> {
    let ncols = validate_3d_grid(nlev, nlat, nlon, pressure, temperature, dewpoint)?;
    if cape_out.len() != ncols
        || cin_out.len() != ncols
        || lfc_out.len() != ncols
        || el_out.len() != ncols
    {
        return Err("output buffers must have length nlat * nlon".to_string());
    }
    if ncols == 0 {
        return Ok(());
    }
    if nlev < 2 {
        for slot in cape_out.iter_mut() {
            slot.write(f64::NAN);
        }
        for slot in cin_out.iter_mut() {
            slot.write(f64::NAN);
        }
        for slot in lfc_out.iter_mut() {
            slot.write(f64::NAN);
        }
        for slot in el_out.iter_mut() {
            slot.write(f64::NAN);
        }
        return Ok(());
    }

    let work_elems = nlev.saturating_mul(ncols);
    let run_col = |col_f: usize, ws: &mut CapeWorkspace<'_>| -> CapeResult {
        let m = clean_and_sort_grid_col(
            nlev,
            nlat,
            nlon,
            col_f,
            pressure,
            temperature,
            dewpoint,
            ws.p,
            ws.t,
            ws.td,
        );
        if m < 2 {
            CapeResult::default()
        } else {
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
    };

    if work_elems >= PAR_WORK_THRESHOLD {
        let chunk_cols = adaptive_chunk_cols(ncols);
        if nlev <= STACK_LEVELS {
            (
                cape_out.par_chunks_mut(chunk_cols),
                cin_out.par_chunks_mut(chunk_cols),
                lfc_out.par_chunks_mut(chunk_cols),
                el_out.par_chunks_mut(chunk_cols),
            )
                .into_par_iter()
                .enumerate()
                .for_each(|(chunk_idx, (c_ch, ci_ch, l_ch, e_ch))| {
                    let mut bufs = StackCapeBuffers::new();
                    let mut ws = bufs.as_workspace(nlev);
                    let base_col = chunk_idx * chunk_cols;
                    for offset in 0..c_ch.len() {
                        let res = run_col(base_col + offset, &mut ws);
                        c_ch[offset].write(res.cape);
                        ci_ch[offset].write(res.cin);
                        l_ch[offset].write(res.lfc_p);
                        e_ch[offset].write(res.el_p);
                    }
                });
        } else {
            (
                cape_out.par_chunks_mut(chunk_cols),
                cin_out.par_chunks_mut(chunk_cols),
                lfc_out.par_chunks_mut(chunk_cols),
                el_out.par_chunks_mut(chunk_cols),
            )
                .into_par_iter()
                .enumerate()
                .for_each_init(
                    || HeapCapeBuffers::new(nlev),
                    |bufs, (chunk_idx, (c_ch, ci_ch, l_ch, e_ch))| {
                        let mut ws = bufs.as_workspace();
                        let base_col = chunk_idx * chunk_cols;
                        for offset in 0..c_ch.len() {
                            let res = run_col(base_col + offset, &mut ws);
                            c_ch[offset].write(res.cape);
                            ci_ch[offset].write(res.cin);
                            l_ch[offset].write(res.lfc_p);
                            e_ch[offset].write(res.el_p);
                        }
                    },
                );
        }
    } else if nlev <= STACK_LEVELS {
        let mut bufs = StackCapeBuffers::new();
        let mut ws = bufs.as_workspace(nlev);
        for col_f in 0..ncols {
            let res = run_col(col_f, &mut ws);
            cape_out[col_f].write(res.cape);
            cin_out[col_f].write(res.cin);
            lfc_out[col_f].write(res.lfc_p);
            el_out[col_f].write(res.el_p);
        }
    } else {
        let mut bufs = HeapCapeBuffers::new(nlev);
        let mut ws = bufs.as_workspace();
        for col_f in 0..ncols {
            let res = run_col(col_f, &mut ws);
            cape_out[col_f].write(res.cape);
            cin_out[col_f].write(res.cin);
            lfc_out[col_f].write(res.lfc_p);
            el_out[col_f].write(res.el_p);
        }
    }

    Ok(())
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

/// Compute surface-based parcel temperature profiles for a 3D `(nlev, nlat, nlon)` grid
/// directly into a Fortran-order `(nlev, nlat, nlon)` uninitialized output buffer.
#[allow(clippy::too_many_arguments)]
pub fn parcel_profile_grid_into_uninit(
    nlev: usize,
    nlat: usize,
    nlon: usize,
    pressure: GridInput3D<'_>,
    temperature: GridInput3D<'_>,
    dewpoint: GridInput3D<'_>,
    out: &mut [MaybeUninit<f64>],
) -> Result<(), String> {
    let ncols = validate_3d_grid(nlev, nlat, nlon, pressure, temperature, dewpoint)?;
    let total = nlev * ncols;
    if out.len() != total {
        return Err("output buffer length must match grid size".to_string());
    }
    if total == 0 {
        return Ok(());
    }
    if nlev < 2 {
        for slot in out.iter_mut() {
            slot.write(f64::NAN);
        }
        return Ok(());
    }

    if total >= PAR_WORK_THRESHOLD {
        let chunk_cols = adaptive_chunk_cols(ncols);
        let chunk_elems = chunk_cols * nlev;
        if nlev <= STACK_LEVELS {
            out.par_chunks_mut(chunk_elems)
                .enumerate()
                .for_each(|(chunk_idx, out_ch)| {
                    let mut p_buf = [0.0; STACK_LEVELS];
                    let mut t_buf = [0.0; STACK_LEVELS];
                    let mut td_buf = [0.0; STACK_LEVELS];
                    let mut t_par_k = [0.0; STACK_LEVELS];
                    let base_col = chunk_idx * chunk_cols;
                    for (offset, col_out) in out_ch.chunks_exact_mut(nlev).enumerate() {
                        parcel_profile_grid_col(
                            nlev,
                            nlat,
                            nlon,
                            base_col + offset,
                            pressure,
                            temperature,
                            dewpoint,
                            &mut p_buf[..nlev],
                            &mut t_buf[..nlev],
                            &mut td_buf[..nlev],
                            &mut t_par_k[..nlev],
                            col_out,
                        );
                    }
                });
        } else {
            out.par_chunks_mut(chunk_elems)
                .enumerate()
                .for_each_init(
                    || {
                        (
                            vec![0.0; nlev],
                            vec![0.0; nlev],
                            vec![0.0; nlev],
                            vec![0.0; nlev],
                        )
                    },
                    |(p_buf, t_buf, td_buf, t_par_k), (chunk_idx, out_ch)| {
                        let base_col = chunk_idx * chunk_cols;
                        for (offset, col_out) in out_ch.chunks_exact_mut(nlev).enumerate() {
                            parcel_profile_grid_col(
                                nlev,
                                nlat,
                                nlon,
                                base_col + offset,
                                pressure,
                                temperature,
                                dewpoint,
                                p_buf,
                                t_buf,
                                td_buf,
                                t_par_k,
                                col_out,
                            );
                        }
                    },
                );
        }
    } else if nlev <= STACK_LEVELS {
        let mut p_buf = [0.0; STACK_LEVELS];
        let mut t_buf = [0.0; STACK_LEVELS];
        let mut td_buf = [0.0; STACK_LEVELS];
        let mut t_par_k = [0.0; STACK_LEVELS];
        for (col_f, col_out) in out.chunks_exact_mut(nlev).enumerate() {
            parcel_profile_grid_col(
                nlev,
                nlat,
                nlon,
                col_f,
                pressure,
                temperature,
                dewpoint,
                &mut p_buf[..nlev],
                &mut t_buf[..nlev],
                &mut td_buf[..nlev],
                &mut t_par_k[..nlev],
                col_out,
            );
        }
    } else {
        let mut p_buf = vec![0.0; nlev];
        let mut t_buf = vec![0.0; nlev];
        let mut td_buf = vec![0.0; nlev];
        let mut t_par_k = vec![0.0; nlev];
        for (col_f, col_out) in out.chunks_exact_mut(nlev).enumerate() {
            parcel_profile_grid_col(
                nlev,
                nlat,
                nlon,
                col_f,
                pressure,
                temperature,
                dewpoint,
                &mut p_buf,
                &mut t_buf,
                &mut td_buf,
                &mut t_par_k,
                col_out,
            );
        }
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

/// Compute the most unstable parcel for every column of a 3D `(nlev, nlat, nlon)` grid
/// directly into pre-allocated Fortran-order `(nlev, nlat, nlon)` uninitialized buffers.
#[allow(clippy::too_many_arguments)]
pub fn most_unstable_parcel_grid_into_uninit(
    nlev: usize,
    nlat: usize,
    nlon: usize,
    pressure: GridInput3D<'_>,
    temperature: GridInput3D<'_>,
    dewpoint: GridInput3D<'_>,
    depth_hpa: f64,
    out_p: &mut [MaybeUninit<f64>],
    out_t: &mut [MaybeUninit<f64>],
    out_td: &mut [MaybeUninit<f64>],
    out_idx: &mut [MaybeUninit<i32>],
) -> Result<(), String> {
    let ncols = validate_3d_grid(nlev, nlat, nlon, pressure, temperature, dewpoint)?;
    let total = nlev * ncols;
    if out_p.len() != total
        || out_t.len() != total
        || out_td.len() != total
        || out_idx.len() != total
    {
        return Err("output buffers must match grid size".to_string());
    }
    if total == 0 {
        return Ok(());
    }

    let write_col = |col_f: usize,
                     p_buf: &mut [f64],
                     t_buf: &mut [f64],
                     td_buf: &mut [f64],
                     cp: &mut [MaybeUninit<f64>],
                     ct: &mut [MaybeUninit<f64>],
                     ctd: &mut [MaybeUninit<f64>],
                     cidx: &mut [MaybeUninit<i32>]| {
        for slot in cp.iter_mut() {
            slot.write(f64::NAN);
        }
        for slot in ct.iter_mut() {
            slot.write(f64::NAN);
        }
        for slot in ctd.iter_mut() {
            slot.write(f64::NAN);
        }
        for slot in cidx.iter_mut() {
            slot.write(-1);
        }
        let m = clean_and_sort_grid_col(
            nlev,
            nlat,
            nlon,
            col_f,
            pressure,
            temperature,
            dewpoint,
            p_buf,
            t_buf,
            td_buf,
        );
        if m >= 1 {
            if let Some(k0) = most_unstable_search(&p_buf[..m], &t_buf[..m], &td_buf[..m], depth_hpa)
            {
                cp[k0].write(p_buf[k0]);
                ct[k0].write(t_buf[k0]);
                ctd[k0].write(td_buf[k0]);
                cidx[k0].write(k0 as i32);
            }
        }
    };

    if total >= PAR_WORK_THRESHOLD {
        let chunk_cols = adaptive_chunk_cols(ncols);
        let chunk_elems = chunk_cols * nlev;
        if nlev <= STACK_LEVELS {
            (
                out_p.par_chunks_mut(chunk_elems),
                out_t.par_chunks_mut(chunk_elems),
                out_td.par_chunks_mut(chunk_elems),
                out_idx.par_chunks_mut(chunk_elems),
            )
                .into_par_iter()
                .enumerate()
                .for_each(|(chunk_idx, (p_ch, t_ch, td_ch, idx_ch))| {
                    let mut p_buf = [0.0; STACK_LEVELS];
                    let mut t_buf = [0.0; STACK_LEVELS];
                    let mut td_buf = [0.0; STACK_LEVELS];
                    let base_col = chunk_idx * chunk_cols;
                    for (offset, (((cp, ct), ctd), cidx)) in p_ch
                        .chunks_exact_mut(nlev)
                        .zip(t_ch.chunks_exact_mut(nlev))
                        .zip(td_ch.chunks_exact_mut(nlev))
                        .zip(idx_ch.chunks_exact_mut(nlev))
                        .enumerate()
                    {
                        write_col(
                            base_col + offset,
                            &mut p_buf[..nlev],
                            &mut t_buf[..nlev],
                            &mut td_buf[..nlev],
                            cp,
                            ct,
                            ctd,
                            cidx,
                        );
                    }
                });
        } else {
            (
                out_p.par_chunks_mut(chunk_elems),
                out_t.par_chunks_mut(chunk_elems),
                out_td.par_chunks_mut(chunk_elems),
                out_idx.par_chunks_mut(chunk_elems),
            )
                .into_par_iter()
                .enumerate()
                .for_each_init(
                    || (vec![0.0; nlev], vec![0.0; nlev], vec![0.0; nlev]),
                    |(p_buf, t_buf, td_buf), (chunk_idx, (p_ch, t_ch, td_ch, idx_ch))| {
                        let base_col = chunk_idx * chunk_cols;
                        for (offset, (((cp, ct), ctd), cidx)) in p_ch
                            .chunks_exact_mut(nlev)
                            .zip(t_ch.chunks_exact_mut(nlev))
                            .zip(td_ch.chunks_exact_mut(nlev))
                            .zip(idx_ch.chunks_exact_mut(nlev))
                            .enumerate()
                        {
                            write_col(
                                base_col + offset,
                                p_buf,
                                t_buf,
                                td_buf,
                                cp,
                                ct,
                                ctd,
                                cidx,
                            );
                        }
                    },
                );
        }
    } else if nlev <= STACK_LEVELS {
        let mut p_buf = [0.0; STACK_LEVELS];
        let mut t_buf = [0.0; STACK_LEVELS];
        let mut td_buf = [0.0; STACK_LEVELS];
        for (col_f, (((cp, ct), ctd), cidx)) in out_p
            .chunks_exact_mut(nlev)
            .zip(out_t.chunks_exact_mut(nlev))
            .zip(out_td.chunks_exact_mut(nlev))
            .zip(out_idx.chunks_exact_mut(nlev))
            .enumerate()
        {
            write_col(
                col_f,
                &mut p_buf[..nlev],
                &mut t_buf[..nlev],
                &mut td_buf[..nlev],
                cp,
                ct,
                ctd,
                cidx,
            );
        }
    } else {
        let mut p_buf = vec![0.0; nlev];
        let mut t_buf = vec![0.0; nlev];
        let mut td_buf = vec![0.0; nlev];
        for (col_f, (((cp, ct), ctd), cidx)) in out_p
            .chunks_exact_mut(nlev)
            .zip(out_t.chunks_exact_mut(nlev))
            .zip(out_td.chunks_exact_mut(nlev))
            .zip(out_idx.chunks_exact_mut(nlev))
            .enumerate()
        {
            write_col(col_f, &mut p_buf, &mut t_buf, &mut td_buf, cp, ct, ctd, cidx);
        }
    }

    Ok(())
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

/// Compute most unstable CAPE, CIN, LFC pressure, and EL pressure for a 3D `(nlev, nlat, nlon)`
/// grid directly into pre-allocated Fortran-order `(nlat, nlon)` uninitialized buffers.
#[allow(clippy::too_many_arguments)]
pub fn mucape_grid_into_uninit(
    nlev: usize,
    nlat: usize,
    nlon: usize,
    pressure: GridInput3D<'_>,
    temperature: GridInput3D<'_>,
    dewpoint: GridInput3D<'_>,
    depth_hpa: f64,
    cape_out: &mut [MaybeUninit<f64>],
    cin_out: &mut [MaybeUninit<f64>],
    lfc_out: &mut [MaybeUninit<f64>],
    el_out: &mut [MaybeUninit<f64>],
) -> Result<(), String> {
    let ncols = validate_3d_grid(nlev, nlat, nlon, pressure, temperature, dewpoint)?;
    if cape_out.len() != ncols
        || cin_out.len() != ncols
        || lfc_out.len() != ncols
        || el_out.len() != ncols
    {
        return Err("output buffers must have length nlat * nlon".to_string());
    }
    if ncols == 0 {
        return Ok(());
    }
    if nlev < 2 {
        for slot in cape_out.iter_mut() {
            slot.write(f64::NAN);
        }
        for slot in cin_out.iter_mut() {
            slot.write(f64::NAN);
        }
        for slot in lfc_out.iter_mut() {
            slot.write(f64::NAN);
        }
        for slot in el_out.iter_mut() {
            slot.write(f64::NAN);
        }
        return Ok(());
    }

    let work_elems = nlev.saturating_mul(ncols);
    let run_col = |col_f: usize, ws: &mut CapeWorkspace<'_>| -> CapeResult {
        let m = clean_and_sort_grid_col(
            nlev,
            nlat,
            nlon,
            col_f,
            pressure,
            temperature,
            dewpoint,
            ws.p,
            ws.t,
            ws.td,
        );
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
    };

    if work_elems >= PAR_WORK_THRESHOLD {
        let chunk_cols = adaptive_chunk_cols(ncols);
        if nlev <= STACK_LEVELS {
            (
                cape_out.par_chunks_mut(chunk_cols),
                cin_out.par_chunks_mut(chunk_cols),
                lfc_out.par_chunks_mut(chunk_cols),
                el_out.par_chunks_mut(chunk_cols),
            )
                .into_par_iter()
                .enumerate()
                .for_each(|(chunk_idx, (c_ch, ci_ch, l_ch, e_ch))| {
                    let mut bufs = StackCapeBuffers::new();
                    let mut ws = bufs.as_workspace(nlev);
                    let base_col = chunk_idx * chunk_cols;
                    for offset in 0..c_ch.len() {
                        let res = run_col(base_col + offset, &mut ws);
                        c_ch[offset].write(res.cape);
                        ci_ch[offset].write(res.cin);
                        l_ch[offset].write(res.lfc_p);
                        e_ch[offset].write(res.el_p);
                    }
                });
        } else {
            (
                cape_out.par_chunks_mut(chunk_cols),
                cin_out.par_chunks_mut(chunk_cols),
                lfc_out.par_chunks_mut(chunk_cols),
                el_out.par_chunks_mut(chunk_cols),
            )
                .into_par_iter()
                .enumerate()
                .for_each_init(
                    || HeapCapeBuffers::new(nlev),
                    |bufs, (chunk_idx, (c_ch, ci_ch, l_ch, e_ch))| {
                        let mut ws = bufs.as_workspace();
                        let base_col = chunk_idx * chunk_cols;
                        for offset in 0..c_ch.len() {
                            let res = run_col(base_col + offset, &mut ws);
                            c_ch[offset].write(res.cape);
                            ci_ch[offset].write(res.cin);
                            l_ch[offset].write(res.lfc_p);
                            e_ch[offset].write(res.el_p);
                        }
                    },
                );
        }
    } else if nlev <= STACK_LEVELS {
        let mut bufs = StackCapeBuffers::new();
        let mut ws = bufs.as_workspace(nlev);
        for col_f in 0..ncols {
            let res = run_col(col_f, &mut ws);
            cape_out[col_f].write(res.cape);
            cin_out[col_f].write(res.cin);
            lfc_out[col_f].write(res.lfc_p);
            el_out[col_f].write(res.el_p);
        }
    } else {
        let mut bufs = HeapCapeBuffers::new(nlev);
        let mut ws = bufs.as_workspace();
        for col_f in 0..ncols {
            let res = run_col(col_f, &mut ws);
            cape_out[col_f].write(res.cape);
            cin_out[col_f].write(res.cin);
            lfc_out[col_f].write(res.lfc_p);
            el_out[col_f].write(res.el_p);
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_profile() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let p = vec![
            1000.0, 950.0, 900.0, 850.0, 800.0, 750.0, 700.0, 650.0, 600.0, 550.0, 500.0, 450.0,
            400.0, 350.0, 300.0, 250.0, 200.0, 150.0, 100.0,
        ];
        let t = vec![
            30.0, 29.0, 28.0, 27.0, 18.0, 15.0, 12.0, 9.0, 6.0, 3.0, 0.0, -4.0, -9.0, -15.0, -23.0,
            -33.0, -46.0, -64.0, -80.0,
        ];
        let td = vec![
            24.0, 23.0, 22.0, 21.0, 14.0, 11.0, 8.0, 5.0, 2.0, -1.0, -4.0, -8.0, -13.0, -19.0,
            -27.0, -37.0, -50.0, -68.0, -85.0,
        ];
        (p, t, td)
    }

    fn metpy_sounding() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let p = vec![
            1008.0, 1000.0, 950.0, 900.0, 850.0, 800.0, 750.0, 700.0, 650.0, 600.0, 550.0, 500.0,
            450.0, 400.0, 350.0, 300.0, 250.0, 200.0, 175.0, 150.0, 125.0, 100.0, 80.0, 70.0,
            60.0, 50.0, 40.0, 30.0, 25.0, 20.0,
        ];
        let t = vec![
            29.3, 28.1, 23.5, 20.9, 18.4, 15.9, 13.1, 10.1, 6.7, 3.1, -0.5, -4.5, -9.0, -14.8,
            -21.5, -29.7, -40.0, -52.4, -59.2, -66.5, -74.1, -78.5, -76.0, -71.6, -66.7, -61.3,
            -56.3, -51.7, -50.7, -47.5,
        ];
        let rh = vec![
            0.85, 0.65, 0.36, 0.39, 0.82, 0.72, 0.75, 0.86, 0.65, 0.22, 0.52, 0.66, 0.64, 0.20,
            0.05, 0.75, 0.76, 0.45, 0.25, 0.48, 0.76, 0.88, 0.56, 0.88, 0.39, 0.67, 0.15, 0.04,
            0.94, 0.35,
        ];
        let td = t
            .iter()
            .zip(rh.iter())
            .map(|(&tc, &r)| {
                let es = sat_vapor_pressure_hpa(tc);
                let e = r * es;
                let l = (e / 6.112).ln();
                243.5 * l / (17.67 - l)
            })
            .collect();
        (p, t, td)
    }

    #[test]
    fn cape_metpy_reference_and_stable() {
        let (p, t, td) = metpy_sounding();
        let res = cape_profile(&p, &t, &td).unwrap();
        assert!((res.cape - 4830.746).abs() / 4830.746 < 0.05);
        assert!(res.cin.abs() < 1.0);
        assert!((res.lfc_p - 913.55).abs() / 913.55 < 0.02);
        assert!((res.el_p - 112.25).abs() / 112.25 < 0.02);

        let stable_p = [1000.0, 900.0, 800.0, 700.0, 600.0, 500.0];
        let stable_t = [20.0, 18.0, 16.0, 14.0, 12.0, 10.0];
        let stable_td = [5.0, 3.0, 1.0, -1.0, -3.0, -5.0];
        let stable = cape_profile(&stable_p, &stable_t, &stable_td).unwrap();
        assert_eq!(stable.cape, 0.0);
        assert_eq!(stable.cin, 0.0);
        assert!(stable.lfc_p.is_nan());
        assert!(stable.el_p.is_nan());
    }

    #[test]
    fn parcel_and_mu_consistency() {
        let (p, t, td) = sample_profile();
        let nlev = p.len();
        let mut out = vec![MaybeUninit::<f64>::uninit(); nlev];
        parcel_profile_into_uninit(&p, &t, &td, &mut out).unwrap();
        let prof: Vec<f64> = out.into_iter().map(|v| unsafe { v.assume_init() }).collect();
        assert!((prof[0] - t[0]).abs() < 1e-12);
        assert!(prof[nlev - 1].is_finite());

        let mup = most_unstable_parcel(&p, &t, &td, 300.0).unwrap();
        assert!(mup.index >= 0);
        let mu = mucape_profile(&p, &t, &td, 300.0).unwrap();
        assert!(mu.cape > 0.0);
    }

    #[test]
    fn grid_fortran_corder_and_parallel_parity() {
        let (p, t, td) = sample_profile();
        let nlev = p.len();
        let nlat = 32usize;
        let nlon = 32usize; // 19 * 1024 = 19456 >= PAR_WORK_THRESHOLD
        let ncols = nlat * nlon;

        let mut p_f = Vec::with_capacity(nlev * ncols);
        let mut t_f = Vec::with_capacity(nlev * ncols);
        let mut td_f = Vec::with_capacity(nlev * ncols);
        for _ in 0..ncols {
            p_f.extend_from_slice(&p);
            t_f.extend_from_slice(&t);
            td_f.extend_from_slice(&td);
        }

        let mut p_c = vec![0.0; nlev * ncols];
        let mut t_c = vec![0.0; nlev * ncols];
        let mut td_c = vec![0.0; nlev * ncols];
        for k in 0..nlev {
            for col in 0..ncols {
                p_c[k * ncols + col] = p[k];
                t_c[k * ncols + col] = t[k];
                td_c[k * ncols + col] = td[k];
            }
        }

        let prof = cape_profile(&p, &t, &td).unwrap();

        let mut cape_f = vec![MaybeUninit::<f64>::uninit(); ncols];
        let mut cin_f = vec![MaybeUninit::<f64>::uninit(); ncols];
        let mut lfc_f = vec![MaybeUninit::<f64>::uninit(); ncols];
        let mut el_f = vec![MaybeUninit::<f64>::uninit(); ncols];
        cape_grid_into_uninit(
            nlev,
            nlat,
            nlon,
            GridInput3D::Fortran(&p_f),
            GridInput3D::Fortran(&t_f),
            GridInput3D::Fortran(&td_f),
            &mut cape_f,
            &mut cin_f,
            &mut lfc_f,
            &mut el_f,
        )
        .unwrap();

        let mut cape_c = vec![MaybeUninit::<f64>::uninit(); ncols];
        let mut cin_c = vec![MaybeUninit::<f64>::uninit(); ncols];
        let mut lfc_c = vec![MaybeUninit::<f64>::uninit(); ncols];
        let mut el_c = vec![MaybeUninit::<f64>::uninit(); ncols];
        cape_grid_into_uninit(
            nlev,
            nlat,
            nlon,
            GridInput3D::COrder(&p_c),
            GridInput3D::COrder(&t_c),
            GridInput3D::COrder(&td_c),
            &mut cape_c,
            &mut cin_c,
            &mut lfc_c,
            &mut el_c,
        )
        .unwrap();

        for idx in 0..ncols {
            let cf = unsafe { cape_f[idx].assume_init() };
            let cc = unsafe { cape_c[idx].assume_init() };
            assert!((cf - prof.cape).abs() < 1e-12);
            assert!((cc - prof.cape).abs() < 1e-12);
        }

        // Also exercise heap scratch path (> 256 levels)
        let n_hi = 280usize;
        let p_hi: Vec<f64> = (0..n_hi)
            .map(|k| 1000.0 - 900.0 * (k as f64) / ((n_hi - 1) as f64))
            .collect();
        let t_hi: Vec<f64> = (0..n_hi)
            .map(|k| 30.0 - 110.0 * (k as f64) / ((n_hi - 1) as f64))
            .collect();
        let td_hi: Vec<f64> = t_hi.iter().map(|&v| v - 5.0).collect();
        let res_hi = cape_profile(&p_hi, &t_hi, &td_hi).unwrap();
        assert!(res_hi.cape.is_finite());
    }
}
