//! Pure-Rust Downdraft CAPE (DCAPE) kernels.
//!
//! Preserves 1:1 numerical parity with `src/skybornbackend/calc/dcape/fortran/dcape.f90`
//! (minimum Bolton theta-e within 700–500 hPa, RK4 moist pseudo-adiabatic descent,
//! log-pressure trapezoidal integration of negative buoyancy).

use std::mem::MaybeUninit;

use rayon::prelude::*;
use skyborn_core::PAR_WORK_THRESHOLD;

const EPS: f64 = 0.622;
const RD: f64 = 287.05;
const CP: f64 = 1004.0;
const LV: f64 = 2.5e6;
const KAPPA: f64 = RD / CP;
const STACK_LEVELS: usize = 256;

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
fn interp_linear_p(p0: f64, v0: f64, p1: f64, v1: f64, p_target: f64) -> f64 {
    if (p1 - p0).abs() < 1.0e-12 {
        return v0;
    }
    let w = if p0 > 0.0 && p1 > 0.0 && p_target > 0.0 {
        let dlnp = p1.ln() - p0.ln();
        if dlnp.abs() < 1.0e-12 {
            return v0;
        }
        (p_target.ln() - p0.ln()) / dlnp
    } else {
        (p_target - p0) / (p1 - p0)
    };
    v0 + w * (v1 - v0)
}

fn thetae_min_in_700_500(p: &[f64], t: &[f64], td: &[f64]) -> Option<(f64, f64, f64)> {
    let m = p.len();
    let mut min_te = 1.0e99_f64;
    let mut start_p = f64::NAN;
    let mut start_t = f64::NAN;
    let mut start_td = f64::NAN;
    let mut found = false;

    for k in 0..m {
        if p[k] >= 500.0 && p[k] <= 700.0 {
            let te = thetae_bolton_like_metpy(p[k], t[k], td[k]);
            if te < min_te {
                min_te = te;
                start_p = p[k];
                start_t = t[k];
                start_td = td[k];
                found = true;
            }
        }
    }

    for &bound in &[700.0_f64, 500.0_f64] {
        for k in 0..m.saturating_sub(1) {
            if (p[k] >= bound && p[k + 1] <= bound) || (p[k] <= bound && p[k + 1] >= bound) {
                let tb = interp_linear_p(p[k], t[k], p[k + 1], t[k + 1], bound);
                let tdb = interp_linear_p(p[k], td[k], p[k + 1], td[k + 1], bound);
                let te = thetae_bolton_like_metpy(bound, tb, tdb);
                if te < min_te {
                    min_te = te;
                    start_p = bound;
                    start_t = tb;
                    start_td = tdb;
                    found = true;
                }
                break;
            }
        }
    }

    if found {
        Some((start_p, start_t, start_td))
    } else {
        None
    }
}

fn dcape_from_clean_sorted(p: &[f64], t: &[f64], td: &[f64], parcel_tk: &mut [f64]) -> f64 {
    let m = p.len();
    if m < 4 {
        return f64::NAN;
    }
    let Some((start_p_hpa, start_t_c, start_td_c)) = thetae_min_in_700_500(p, t, td) else {
        return f64::NAN;
    };

    let mut start_idx: Option<usize> = None;
    for k in 0..m {
        if p[k] >= start_p_hpa {
            start_idx = Some(k);
        } else {
            break;
        }
    }
    let start_idx = match start_idx {
        Some(idx) if idx >= 1 => idx,
        _ => return f64::NAN,
    };

    let (plcl_hpa, tlcl_k) = lcl_bolton(start_p_hpa, start_t_c, start_td_c);
    let tw_start_k = rk4_integrate_moist_t(plcl_hpa * 100.0, tlcl_k, start_p_hpa * 100.0);

    parcel_tk[start_idx] =
        rk4_integrate_moist_t(start_p_hpa * 100.0, tw_start_k, p[start_idx] * 100.0);
    for k in (1..=start_idx).rev() {
        parcel_tk[k - 1] =
            rk4_integrate_moist_t(p[k] * 100.0, parcel_tk[k], p[k - 1] * 100.0);
    }

    let mut integral = 0.0_f64;
    let mut prev_diff = 0.0_f64;
    let mut prev_lnp = 0.0_f64;
    for k in 0..=start_idx {
        let p_pa = p[k] * 100.0;
        let e_env = sat_vapor_pressure_hpa(td[k]) * 100.0;
        let r_env = mixing_ratio_from_e_pa(p_pa, e_env);
        let tv_env = virtual_temp_k(t[k] + 273.15, r_env);

        let e_par = sat_vapor_pressure_pa_from_tk(parcel_tk[k]);
        let r_par = mixing_ratio_from_e_pa(p_pa, e_par);
        let tv_par = virtual_temp_k(parcel_tk[k], r_par);

        let diff = tv_env - tv_par;
        let lnp = p[k].ln();
        if k > 0 {
            integral += 0.5 * (prev_diff + diff) * (lnp - prev_lnp);
        }
        prev_diff = diff;
        prev_lnp = lnp;
    }

    let mut dcape = -RD * integral;
    if !dcape.is_finite() {
        dcape = f64::NAN;
    } else if dcape < 0.0 {
        dcape = 0.0;
    }
    dcape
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

/// Compute Downdraft Convective Available Potential Energy (DCAPE, `J kg^-1`) for a single vertical profile.
pub fn dcape_profile(
    pressure_hpa: &[f64],
    temperature_c: &[f64],
    dewpoint_c: &[f64],
) -> Result<f64, String> {
    let nlev = pressure_hpa.len();
    if temperature_c.len() != nlev || dewpoint_c.len() != nlev {
        return Err("pressure, temperature, and dewpoint must share a length".to_string());
    }
    if nlev < 4 {
        return Ok(f64::NAN);
    }
    if nlev <= STACK_LEVELS {
        let mut p_buf = [0.0; STACK_LEVELS];
        let mut t_buf = [0.0; STACK_LEVELS];
        let mut td_buf = [0.0; STACK_LEVELS];
        let mut parcel_tk = [0.0; STACK_LEVELS];
        let m = clean_and_sort_slices(
            pressure_hpa,
            temperature_c,
            dewpoint_c,
            &mut p_buf[..nlev],
            &mut t_buf[..nlev],
            &mut td_buf[..nlev],
        );
        Ok(dcape_from_clean_sorted(
            &p_buf[..m],
            &t_buf[..m],
            &td_buf[..m],
            &mut parcel_tk[..nlev],
        ))
    } else {
        let mut p_buf = vec![0.0; nlev];
        let mut t_buf = vec![0.0; nlev];
        let mut td_buf = vec![0.0; nlev];
        let mut parcel_tk = vec![0.0; nlev];
        let m = clean_and_sort_slices(
            pressure_hpa,
            temperature_c,
            dewpoint_c,
            &mut p_buf,
            &mut t_buf,
            &mut td_buf,
        );
        Ok(dcape_from_clean_sorted(
            &p_buf[..m],
            &t_buf[..m],
            &td_buf[..m],
            &mut parcel_tk,
        ))
    }
}

/// Compute DCAPE for a 3D `(nlev, nlat, nlon)` grid directly into a pre-allocated Fortran-order
/// `(nlat, nlon)` uninitialized output buffer.
pub fn dcape_grid_into_uninit(
    nlev: usize,
    nlat: usize,
    nlon: usize,
    pressure: GridInput3D<'_>,
    temperature: GridInput3D<'_>,
    dewpoint: GridInput3D<'_>,
    out: &mut [MaybeUninit<f64>],
) -> Result<(), String> {
    let expected = pressure
        .expected_len(nlev, nlat, nlon)
        .ok_or_else(|| "grid dimensions overflow".to_string())?;
    if pressure.slice_len() != expected
        || temperature.slice_len() != expected
        || dewpoint.slice_len() != expected
    {
        return Err("pressure, temperature, and dewpoint must share a shape".to_string());
    }
    let ncols = nlat * nlon;
    if out.len() != ncols {
        return Err("output buffer must have length nlat * nlon".to_string());
    }
    if ncols == 0 {
        return Ok(());
    }
    if nlev < 4 {
        for slot in out.iter_mut() {
            slot.write(f64::NAN);
        }
        return Ok(());
    }

    let work_elems = nlev.saturating_mul(ncols);
    if work_elems >= PAR_WORK_THRESHOLD {
        let threads = rayon::current_num_threads().max(1);
        let chunk_cols = (ncols / (threads * 4)).clamp(64, 512);
        if nlev <= STACK_LEVELS {
            out.par_chunks_mut(chunk_cols)
                .enumerate()
                .for_each(|(chunk_idx, out_ch)| {
                    let mut p_buf = [0.0; STACK_LEVELS];
                    let mut t_buf = [0.0; STACK_LEVELS];
                    let mut td_buf = [0.0; STACK_LEVELS];
                    let mut parcel_tk = [0.0; STACK_LEVELS];
                    let base_col = chunk_idx * chunk_cols;
                    for (offset, slot) in out_ch.iter_mut().enumerate() {
                        let m = clean_and_sort_grid_col(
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
                        );
                        let val = dcape_from_clean_sorted(
                            &p_buf[..m],
                            &t_buf[..m],
                            &td_buf[..m],
                            &mut parcel_tk[..nlev],
                        );
                        slot.write(val);
                    }
                });
        } else {
            out.par_chunks_mut(chunk_cols)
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
                    |(p_buf, t_buf, td_buf, parcel_tk), (chunk_idx, out_ch)| {
                        let base_col = chunk_idx * chunk_cols;
                        for (offset, slot) in out_ch.iter_mut().enumerate() {
                            let m = clean_and_sort_grid_col(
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
                            );
                            let val = dcape_from_clean_sorted(
                                &p_buf[..m],
                                &t_buf[..m],
                                &td_buf[..m],
                                parcel_tk,
                            );
                            slot.write(val);
                        }
                    },
                );
        }
    } else if nlev <= STACK_LEVELS {
        let mut p_buf = [0.0; STACK_LEVELS];
        let mut t_buf = [0.0; STACK_LEVELS];
        let mut td_buf = [0.0; STACK_LEVELS];
        let mut parcel_tk = [0.0; STACK_LEVELS];
        for (col_f, slot) in out.iter_mut().enumerate() {
            let m = clean_and_sort_grid_col(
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
            );
            let val = dcape_from_clean_sorted(
                &p_buf[..m],
                &t_buf[..m],
                &td_buf[..m],
                &mut parcel_tk[..nlev],
            );
            slot.write(val);
        }
    } else {
        let mut p_buf = vec![0.0; nlev];
        let mut t_buf = vec![0.0; nlev];
        let mut td_buf = vec![0.0; nlev];
        let mut parcel_tk = vec![0.0; nlev];
        for (col_f, slot) in out.iter_mut().enumerate() {
            let m = clean_and_sort_grid_col(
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
            );
            let val = dcape_from_clean_sorted(
                &p_buf[..m],
                &t_buf[..m],
                &td_buf[..m],
                &mut parcel_tk,
            );
            slot.write(val);
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_profile() -> ([f64; 5], [f64; 5], [f64; 5]) {
        (
            [1000.0, 850.0, 700.0, 600.0, 500.0],
            [30.0, 22.0, 12.0, 5.0, -3.0],
            [22.0, 14.0, 3.0, -4.0, -12.0],
        )
    }

    #[test]
    fn dcape_profile_and_edge_cases() {
        let (p, t, td) = sample_profile();
        let val = dcape_profile(&p, &t, &td).unwrap();
        assert!(val.is_finite() && val >= 0.0);

        // Ascending order reversal yields identical result
        let mut pr = p;
        let mut tr = t;
        let mut tdr = td;
        pr.reverse();
        tr.reverse();
        tdr.reverse();
        let val_rev = dcape_profile(&pr, &tr, &tdr).unwrap();
        assert!((val - val_rev).abs() < 1e-12);

        // Too few levels -> NaN
        assert!(dcape_profile(&p[..3], &t[..3], &td[..3]).unwrap().is_nan());

        // No 700-500 layer -> NaN
        let p_low = [1000.0, 950.0, 900.0, 850.0];
        let t_low = [30.0, 26.0, 22.0, 18.0];
        let td_low = [20.0, 16.0, 12.0, 8.0];
        assert!(dcape_profile(&p_low, &t_low, &td_low).unwrap().is_nan());
    }

    #[test]
    fn dcape_grid_fortran_corder_and_heap_scratch() {
        let (p, t, td) = sample_profile();
        let nlev = p.len();
        let nlat = 64usize;
        let nlon = 64usize; // 5 * 4096 = 20480 >= PAR_WORK_THRESHOLD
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

        let expected = dcape_profile(&p, &t, &td).unwrap();

        let mut out_f = vec![MaybeUninit::<f64>::uninit(); ncols];
        dcape_grid_into_uninit(
            nlev,
            nlat,
            nlon,
            GridInput3D::Fortran(&p_f),
            GridInput3D::Fortran(&t_f),
            GridInput3D::Fortran(&td_f),
            &mut out_f,
        )
        .unwrap();

        let mut out_c = vec![MaybeUninit::<f64>::uninit(); ncols];
        dcape_grid_into_uninit(
            nlev,
            nlat,
            nlon,
            GridInput3D::COrder(&p_c),
            GridInput3D::COrder(&t_c),
            GridInput3D::COrder(&td_c),
            &mut out_c,
        )
        .unwrap();

        for idx in 0..ncols {
            let vf = unsafe { out_f[idx].assume_init() };
            let vc = unsafe { out_c[idx].assume_init() };
            assert!((vf - expected).abs() < 1e-12);
            assert!((vc - expected).abs() < 1e-12);
        }

        // Exercise > 256 level heap scratch path
        let n_hi = 270usize;
        let p_hi: Vec<f64> = (0..n_hi)
            .map(|k| 1000.0 - 600.0 * (k as f64) / ((n_hi - 1) as f64))
            .collect();
        let t_hi: Vec<f64> = (0..n_hi)
            .map(|k| 30.0 - 40.0 * (k as f64) / ((n_hi - 1) as f64))
            .collect();
        let td_hi: Vec<f64> = t_hi.iter().map(|&v| v - 8.0).collect();
        let hi_val = dcape_profile(&p_hi, &t_hi, &td_hi).unwrap();
        assert!(hi_val.is_finite() && hi_val >= 0.0);
    }
}
