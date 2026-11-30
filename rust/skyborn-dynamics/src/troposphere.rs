//! Pure-Rust WMO thermal tropopause kernels (`tropopause_profile_1d`, `tropopause_grid_2d/3d/4d`).
//!
//! Direct port of `tropopause_height.f90`, `stattrop_dp.f` (`STATTROPX` / `DSTATTROP`),
//! and `stndAtmUS76_dp.f` (`DSTDATMP` / `STDP2Z`) using internal `f64` precision,
//! precomputed pressure-level logarithms, zero per-profile heap allocations, and
//! coarse `rayon` parallelism across grid columns.

use std::mem::MaybeUninit;

use rayon::prelude::*;
use skyborn_core::PAR_WORK_THRESHOLD;

/// Standard gravity used by `DSTATTROP` [m s^-2].
const GRAV: f64 = 9.80665;
/// Specific gas constant for dry air used by `DSTATTROP` [J kg^-1 K^-1].
const RGAS: f64 = 287.04;
/// Lapse-rate conversion factor `1000 * g / R_d` [K].
const CONST: f64 = 1000.0 * GRAV / RGAS;
/// Thickness above candidate tropopause for the WMO 2-km average check [km].
const DELTAZ: f64 = 2.0;
/// Minimum allowed tropopause pressure [hPa].
const PMIN: f64 = 85.0;
/// Maximum pressure searched for tropopause [hPa].
const PMAX: f64 = 450.0;

// US Standard Atmosphere 1976 constants from `STDP2Z` (`stndAtmUS76_dp.f`).
const STD_G: f64 = 980.665;
const STD_R: f64 = 83_143_200.0 / 28.9644;
const HBASE: [f64; 8] = [0.0, 1.1e4, 2.0e4, 3.2e4, 4.7e4, 5.1e4, 7.1e4, 84_852.0];
const GRAD: [f64; 8] = [-0.0065, 0.0, 0.001, 0.0028, 0.0, -0.0028, -0.002, 0.0];
const ABST: [f64; 8] = [288.15, 216.65, 216.65, 228.65, 270.65, 270.65, 214.65, 186.95];
const PB: [f64; 9] = [
    1013.25,
    0.226_320_64e3,
    0.547_488_87e2,
    0.868_018_70e1,
    0.110_906_31e1,
    0.669_388_74e0,
    0.395_642_05e-1,
    0.373_383_60e-2,
    0.0,
];

/// Output scalars produced by a single vertical profile WMO tropopause evaluation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TropopauseResult {
    /// Tropopause pressure (`hPa`) (`tmsg` if not found or invalid profile).
    pub ptrop_hpa: f64,
    /// Tropopause geopotential/geometric altitude (`m`) via US Standard Atmosphere 1976 (`tmsg` if not found).
    pub htrop_m: f64,
    /// Zero-based tropopause level index (`-999` if not found or invalid profile).
    pub itrop: i32,
    /// Lapse rate at the detected tropopause layer (`K km^-1`) (`tmsg` if unavailable).
    pub lapse_rate: f64,
    /// Whether a tropopause was detected.
    pub success: bool,
}

/// Reusable thread-local scratch workspace for tropopause profile evaluation.
#[derive(Clone, Debug, Default)]
pub struct TropopauseScratch {
    /// Extracted temperature profile (`K`) of length `nlev`.
    pub profile_t: Vec<f64>,
    /// Inter-level lapse rates (`K km^-1`) of length at least `nlev`.
    pub work_lapse: Vec<f64>,
}

impl TropopauseScratch {
    /// Allocate scratch buffers sized for profiles of `nlev` vertical levels.
    pub fn with_capacity(nlev: usize) -> Self {
        Self {
            profile_t: vec![0.0; nlev],
            work_lapse: vec![0.0; nlev],
        }
    }

    /// Ensure both scratch buffers have length at least `nlev`.
    #[inline]
    pub fn ensure_len(&mut self, nlev: usize) {
        if self.profile_t.len() < nlev {
            self.profile_t.resize(nlev, 0.0);
        }
        if self.work_lapse.len() < nlev {
            self.work_lapse.resize(nlev, 0.0);
        }
    }
}

/// Returns `true` when `val` matches the missing-value sentinel `tmsg`.
#[inline(always)]
pub fn is_missing_value(val: f64, tmsg: f64) -> bool {
    if tmsg.is_nan() {
        val.is_nan()
    } else {
        (val - tmsg).abs() < 1.0e-10
    }
}

#[inline(always)]
fn is_found_ptrop(ptrop_temp: f64, tmsg: f64) -> bool {
    if tmsg.is_nan() {
        false
    } else {
        (ptrop_temp - tmsg).abs() > 1.0e-10
    }
}

/// Convert pressure (`hPa`) to altitude (`m`) using the US Standard Atmosphere 1976 (`DSTDATMP`/`STDP2Z`).
#[inline]
pub fn std_atm_p2z(p_hpa: f64) -> f64 {
    if !(0.00373..=1013.25).contains(&p_hpa) {
        return -999.0;
    }
    let mut layer = 7usize;
    for i in 0..8 {
        if p_hpa >= PB[i + 1] {
            layer = i;
            break;
        }
    }
    if GRAD[layer] != 0.0 {
        ABST[layer] / (-GRAD[layer])
            * (1.0 - (p_hpa / PB[layer]).powf(-GRAD[layer] * STD_R / (100.0 * STD_G)))
            + HBASE[layer]
    } else {
        HBASE[layer] + 0.01 * STD_R * ABST[layer] / STD_G * (PB[layer] / p_hpa).ln()
    }
}

/// Precomputed pressure-level quantities shared across all grid points in 2D/3D/4D calls.
#[derive(Clone, Debug)]
pub struct PreparedLevels {
    nlev: usize,
    has_missing_p: bool,
    pmb: Vec<f64>,
    dlnp: Vec<f64>,
    phalf: Vec<f64>,
    ln_phalf: Vec<f64>,
}

impl PreparedLevels {
    /// Precompute hPa pressures, mid-level pressures, and log-pressure differences for `pfull`.
    pub fn new(pfull: &[f64], tmsg: f64, punit: i32) -> Self {
        let nlev = pfull.len();
        let has_missing_p = pfull.iter().any(|&p| is_missing_value(p, tmsg));
        if has_missing_p || nlev == 0 {
            return Self {
                nlev,
                has_missing_p,
                pmb: Vec::new(),
                dlnp: Vec::new(),
                phalf: Vec::new(),
                ln_phalf: Vec::new(),
            };
        }

        let scale = if punit == 0 { 1.0 } else { 0.01 };
        let pmb: Vec<f64> = pfull.iter().map(|&p| p * scale).collect();
        let n_intervals = nlev.saturating_sub(1);
        let mut dlnp = Vec::with_capacity(n_intervals);
        let mut phalf = Vec::with_capacity(n_intervals);
        let mut ln_phalf = Vec::with_capacity(n_intervals);

        for k in 0..n_intervals {
            dlnp.push(pmb[k].ln() - pmb[k + 1].ln());
            let ph = (pmb[k] + pmb[k + 1]) * 0.5;
            phalf.push(ph);
            ln_phalf.push(ph.ln());
        }

        Self {
            nlev,
            has_missing_p: false,
            pmb,
            dlnp,
            phalf,
            ln_phalf,
        }
    }

    /// Number of vertical pressure levels.
    #[inline]
    pub fn nlev(&self) -> usize {
        self.nlev
    }

    /// Returns `true` if any pressure level matches `tmsg`.
    #[inline]
    pub fn has_missing_p(&self) -> bool {
        self.has_missing_p
    }

    /// Evaluate the WMO tropopause for a pre-validated temperature profile slice `tfull`
    /// using caller-provided `work_lapse` scratch storage (length `>= nlev`).
    #[inline]
    pub fn eval_valid_profile(
        &self,
        tfull: &[f64],
        tmsg: f64,
        lapsec: f64,
        punit: i32,
        work_lapse: &mut [f64],
    ) -> TropopauseResult {
        let nlev = self.nlev;
        if self.has_missing_p || nlev == 0 {
            return TropopauseResult {
                ptrop_hpa: tmsg,
                htrop_m: tmsg,
                itrop: -999,
                lapse_rate: tmsg,
                success: false,
            };
        }

        let mut ptrop_temp = tmsg;
        let mut itrop_temp: i32 = -999;

        if nlev >= 3 {
            for ilev in 0..(nlev - 1) {
                work_lapse[ilev] =
                    CONST * ((tfull[ilev].ln() - tfull[ilev + 1].ln()) / self.dlnp[ilev]);
            }

            for ilev in (0..=(nlev - 3)).rev() {
                if work_lapse[ilev] < lapsec && self.pmb[ilev] < PMAX {
                    let p1 = self.ln_phalf[ilev];
                    let p2 = self.ln_phalf[ilev + 1];
                    let mut cand = if work_lapse[ilev] != work_lapse[ilev + 1] {
                        let weight =
                            (lapsec - work_lapse[ilev]) / (work_lapse[ilev + 1] - work_lapse[ilev]);
                        (p1 + weight * (p2 - p1)).exp()
                    } else {
                        self.phalf[ilev]
                    };

                    let p2km = (cand.ln() - DELTAZ * CONST / tfull[ilev]).exp();
                    let mut lapsesum = 0.0_f64;
                    let mut lapseavg = 1.0e9_f64;
                    let mut kount = 0usize;

                    for l in (0..=ilev).rev() {
                        if self.phalf[l] < p2km {
                            break;
                        }
                        lapsesum += work_lapse[l];
                        kount += 1;
                        lapseavg = lapsesum / (kount as f64);
                    }

                    if lapseavg < lapsec {
                        cand = cand.max(PMIN);
                        ptrop_temp = cand;
                        itrop_temp = (ilev + 1) as i32;
                        break;
                    }
                }
            }
        }

        if punit != 0 {
            ptrop_temp *= 100.0;
        }
        itrop_temp -= 1;

        if is_found_ptrop(ptrop_temp, tmsg) {
            let ptrop_hpa = if punit == 0 {
                ptrop_temp
            } else {
                ptrop_temp * 0.01
            };
            let htrop_m = std_atm_p2z(ptrop_hpa);
            let lapse_rate = if itrop_temp >= 1 && (itrop_temp as usize) < nlev - 1 {
                work_lapse[itrop_temp as usize]
            } else {
                tmsg
            };
            TropopauseResult {
                ptrop_hpa,
                htrop_m,
                itrop: itrop_temp,
                lapse_rate,
                success: true,
            }
        } else {
            TropopauseResult {
                ptrop_hpa: tmsg,
                htrop_m: tmsg,
                itrop: -999,
                lapse_rate: tmsg,
                success: false,
            }
        }
    }

    /// Evaluate the WMO tropopause for `tfull` after checking for missing temperature values.
    #[inline]
    pub fn eval_profile(
        &self,
        tfull: &[f64],
        tmsg: f64,
        lapsec: f64,
        punit: i32,
        scratch: &mut TropopauseScratch,
    ) -> TropopauseResult {
        if self.has_missing_p || tfull.iter().any(|&t| is_missing_value(t, tmsg)) {
            return TropopauseResult {
                ptrop_hpa: tmsg,
                htrop_m: tmsg,
                itrop: -999,
                lapse_rate: tmsg,
                success: false,
            };
        }
        scratch.ensure_len(self.nlev);
        self.eval_valid_profile(tfull, tmsg, lapsec, punit, &mut scratch.work_lapse)
    }

    /// Evaluate the WMO tropopause using `scratch.profile_t[..nlev]` already populated by the caller.
    #[inline]
    pub fn eval_scratch_profile(
        &self,
        tmsg: f64,
        lapsec: f64,
        punit: i32,
        scratch: &mut TropopauseScratch,
    ) -> TropopauseResult {
        let nlev = self.nlev;
        let TropopauseScratch {
            profile_t,
            work_lapse,
        } = scratch;
        self.eval_valid_profile(&profile_t[..nlev], tmsg, lapsec, punit, work_lapse)
    }
}

/// Compute WMO tropopause properties for a single 1D vertical profile.
pub fn tropopause_profile_1d(
    pfull: &[f64],
    tfull: &[f64],
    tmsg: f64,
    lapsec: f64,
    punit: i32,
) -> Result<TropopauseResult, String> {
    if pfull.len() != tfull.len() {
        return Err(format!(
            "pfull length ({}) must match tfull length ({})",
            pfull.len(),
            tfull.len()
        ));
    }
    let prep = PreparedLevels::new(pfull, tmsg, punit);
    let mut scratch = TropopauseScratch::with_capacity(pfull.len());
    Ok(prep.eval_profile(tfull, tmsg, lapsec, punit, &mut scratch))
}

mod private {
    use std::mem::MaybeUninit;

    pub trait Slot<T: Copy>: Send {
        fn write(&mut self, val: T);
    }

    impl<T: Copy + Send> Slot<T> for T {
        #[inline(always)]
        fn write(&mut self, val: T) {
            *self = val;
        }
    }

    impl<T: Copy + Send> Slot<T> for MaybeUninit<T> {
        #[inline(always)]
        fn write(&mut self, val: T) {
            self.write(val);
        }
    }
}

use private::Slot;

fn fill_missing_outputs<PF, HF, IF, LF, SF>(
    ptrop_hpa: &mut [PF],
    htrop_m: &mut [HF],
    itrop: &mut [IF],
    lapse_rate: &mut [LF],
    success: &mut [SF],
    tmsg: f64,
) where
    PF: Slot<f64>,
    HF: Slot<f64>,
    IF: Slot<i32>,
    LF: Slot<f64>,
    SF: Slot<bool>,
{
    for i in 0..ptrop_hpa.len() {
        ptrop_hpa[i].write(tmsg);
        htrop_m[i].write(tmsg);
        itrop[i].write(-999);
        lapse_rate[i].write(tmsg);
        success[i].write(false);
    }
}

#[allow(clippy::too_many_arguments)]
fn tropopause_grid_2d_impl<PF, HF, IF, LF, SF>(
    nspatial: usize,
    nlev: usize,
    pfull: &[f64],
    tfull_f: &[f64],
    tmsg: f64,
    lapsec: f64,
    punit: i32,
    ptrop_hpa: &mut [PF],
    htrop_m: &mut [HF],
    itrop: &mut [IF],
    lapse_rate: &mut [LF],
    success: &mut [SF],
) -> Result<(), String>
where
    PF: Slot<f64>,
    HF: Slot<f64>,
    IF: Slot<i32>,
    LF: Slot<f64>,
    SF: Slot<bool>,
{
    if pfull.len() != nlev {
        return Err("pfull length must match nlev".to_string());
    }
    let expected_t = nspatial
        .checked_mul(nlev)
        .ok_or_else(|| "grid size overflow".to_string())?;
    if tfull_f.len() != expected_t {
        return Err("tfull length must equal nspatial * nlev".to_string());
    }
    if ptrop_hpa.len() != nspatial
        || htrop_m.len() != nspatial
        || itrop.len() != nspatial
        || lapse_rate.len() != nspatial
        || success.len() != nspatial
    {
        return Err("output buffer lengths must equal nspatial".to_string());
    }
    if nspatial == 0 {
        return Ok(());
    }

    let prep = PreparedLevels::new(pfull, tmsg, punit);
    if prep.has_missing_p() {
        fill_missing_outputs(ptrop_hpa, htrop_m, itrop, lapse_rate, success, tmsg);
        return Ok(());
    }

    let eval_point = |i: usize, scratch: &mut TropopauseScratch| -> TropopauseResult {
        scratch.ensure_len(nlev);
        let mut valid = true;
        for k in 0..nlev {
            let val = tfull_f[k * nspatial + i];
            if is_missing_value(val, tmsg) {
                valid = false;
                break;
            }
            scratch.profile_t[k] = val;
        }
        if valid {
            prep.eval_scratch_profile(tmsg, lapsec, punit, scratch)
        } else {
            TropopauseResult {
                ptrop_hpa: tmsg,
                htrop_m: tmsg,
                itrop: -999,
                lapse_rate: tmsg,
                success: false,
            }
        }
    };

    if expected_t >= PAR_WORK_THRESHOLD && nspatial >= 2 {
        let chunk_pts = (PAR_WORK_THRESHOLD / nlev.max(1)).clamp(1, nspatial);
        ptrop_hpa
            .par_chunks_mut(chunk_pts)
            .zip(htrop_m.par_chunks_mut(chunk_pts))
            .zip(itrop.par_chunks_mut(chunk_pts))
            .zip(lapse_rate.par_chunks_mut(chunk_pts))
            .zip(success.par_chunks_mut(chunk_pts))
            .enumerate()
            .for_each_init(
                || TropopauseScratch::with_capacity(nlev),
                |scratch, (chunk_idx, ((((p_c, h_c), i_c), l_c), s_c))| {
                    let start = chunk_idx * chunk_pts;
                    for local in 0..p_c.len() {
                        let res = eval_point(start + local, scratch);
                        p_c[local].write(res.ptrop_hpa);
                        h_c[local].write(res.htrop_m);
                        i_c[local].write(res.itrop);
                        l_c[local].write(res.lapse_rate);
                        s_c[local].write(res.success);
                    }
                },
            );
    } else {
        let mut scratch = TropopauseScratch::with_capacity(nlev);
        for i in 0..nspatial {
            let res = eval_point(i, &mut scratch);
            ptrop_hpa[i].write(res.ptrop_hpa);
            htrop_m[i].write(res.htrop_m);
            itrop[i].write(res.itrop);
            lapse_rate[i].write(res.lapse_rate);
            success[i].write(res.success);
        }
    }

    Ok(())
}

/// Compute WMO tropopause properties for 2D Fortran-order `(nspatial, nlev)` temperature data.
#[allow(clippy::too_many_arguments)]
pub fn tropopause_grid_2d(
    nspatial: usize,
    nlev: usize,
    pfull: &[f64],
    tfull_f: &[f64],
    tmsg: f64,
    lapsec: f64,
    punit: i32,
    ptrop_hpa: &mut [f64],
    htrop_m: &mut [f64],
    itrop: &mut [i32],
    lapse_rate: &mut [f64],
    success: &mut [bool],
) -> Result<(), String> {
    tropopause_grid_2d_impl(
        nspatial, nlev, pfull, tfull_f, tmsg, lapsec, punit, ptrop_hpa, htrop_m, itrop,
        lapse_rate, success,
    )
}

/// Compute WMO tropopause properties for 2D Fortran-order `(nspatial, nlev)` temperature data
/// directly into uninitialized output buffers.
///
/// When `Ok(())` is returned, every element of each output slice has been initialized.
#[allow(clippy::too_many_arguments)]
pub fn tropopause_grid_2d_uninit(
    nspatial: usize,
    nlev: usize,
    pfull: &[f64],
    tfull_f: &[f64],
    tmsg: f64,
    lapsec: f64,
    punit: i32,
    ptrop_hpa: &mut [MaybeUninit<f64>],
    htrop_m: &mut [MaybeUninit<f64>],
    itrop: &mut [MaybeUninit<i32>],
    lapse_rate: &mut [MaybeUninit<f64>],
    success: &mut [MaybeUninit<bool>],
) -> Result<(), String> {
    tropopause_grid_2d_impl(
        nspatial, nlev, pfull, tfull_f, tmsg, lapsec, punit, ptrop_hpa, htrop_m, itrop,
        lapse_rate, success,
    )
}

/// Compute WMO tropopause properties for 3D Fortran-order `(nlat, nlon, nlev)` temperature data.
///
/// All five output slices are written in Fortran `(nlat, nlon)` order.
#[allow(clippy::too_many_arguments)]
pub fn tropopause_grid_3d(
    nlat: usize,
    nlon: usize,
    nlev: usize,
    pfull: &[f64],
    tfull_f: &[f64],
    tmsg: f64,
    lapsec: f64,
    punit: i32,
    ptrop_hpa: &mut [f64],
    htrop_m: &mut [f64],
    itrop: &mut [i32],
    lapse_rate: &mut [f64],
    success: &mut [bool],
) -> Result<(), String> {
    let nspatial = nlat
        .checked_mul(nlon)
        .ok_or_else(|| "grid size overflow".to_string())?;
    tropopause_grid_2d_impl(
        nspatial, nlev, pfull, tfull_f, tmsg, lapsec, punit, ptrop_hpa, htrop_m, itrop,
        lapse_rate, success,
    )
}

/// Compute WMO tropopause properties for 4D Fortran-order `(nlat, nlon, nlev, ntime)` temperature data.
///
/// All five output slices are written in Fortran `(nlat, nlon, ntime)` order.
#[allow(clippy::too_many_arguments)]
pub fn tropopause_grid_4d(
    nlat: usize,
    nlon: usize,
    nlev: usize,
    ntime: usize,
    pfull: &[f64],
    tfull_f: &[f64],
    tmsg: f64,
    lapsec: f64,
    punit: i32,
    ptrop_hpa: &mut [f64],
    htrop_m: &mut [f64],
    itrop: &mut [i32],
    lapse_rate: &mut [f64],
    success: &mut [bool],
) -> Result<(), String> {
    if pfull.len() != nlev {
        return Err("pfull length must match nlev".to_string());
    }
    let nspatial = nlat
        .checked_mul(nlon)
        .ok_or_else(|| "spatial size overflow".to_string())?;
    let expected_out = nspatial
        .checked_mul(ntime)
        .ok_or_else(|| "output size overflow".to_string())?;
    let t_plane = nspatial
        .checked_mul(nlev)
        .ok_or_else(|| "3D plane size overflow".to_string())?;
    let expected_t = t_plane
        .checked_mul(ntime)
        .ok_or_else(|| "4D input size overflow".to_string())?;

    if tfull_f.len() != expected_t {
        return Err("tfull length must equal nlat * nlon * nlev * ntime".to_string());
    }
    if ptrop_hpa.len() != expected_out
        || htrop_m.len() != expected_out
        || itrop.len() != expected_out
        || lapse_rate.len() != expected_out
        || success.len() != expected_out
    {
        return Err("output buffer lengths must equal nlat * nlon * ntime".to_string());
    }
    if expected_out == 0 {
        return Ok(());
    }

    let prep = PreparedLevels::new(pfull, tmsg, punit);
    if prep.has_missing_p() {
        fill_missing_outputs(ptrop_hpa, htrop_m, itrop, lapse_rate, success, tmsg);
        return Ok(());
    }

    let eval_time_step = |t_idx: usize,
                          p_out: &mut [f64],
                          h_out: &mut [f64],
                          i_out: &mut [i32],
                          l_out: &mut [f64],
                          s_out: &mut [bool],
                          scratch: &mut TropopauseScratch| {
        let t_slice = &tfull_f[t_idx * t_plane..(t_idx + 1) * t_plane];
        scratch.ensure_len(nlev);
        for idx in 0..nspatial {
            let mut valid = true;
            for k in 0..nlev {
                let val = t_slice[k * nspatial + idx];
                if is_missing_value(val, tmsg) {
                    valid = false;
                    break;
                }
                scratch.profile_t[k] = val;
            }
            let res = if valid {
                prep.eval_scratch_profile(tmsg, lapsec, punit, scratch)
            } else {
                TropopauseResult {
                    ptrop_hpa: tmsg,
                    htrop_m: tmsg,
                    itrop: -999,
                    lapse_rate: tmsg,
                    success: false,
                }
            };
            p_out[idx] = res.ptrop_hpa;
            h_out[idx] = res.htrop_m;
            i_out[idx] = res.itrop;
            l_out[idx] = res.lapse_rate;
            s_out[idx] = res.success;
        }
    };

    if expected_t >= PAR_WORK_THRESHOLD && ntime >= 2 {
        ptrop_hpa
            .par_chunks_mut(nspatial)
            .zip(htrop_m.par_chunks_mut(nspatial))
            .zip(itrop.par_chunks_mut(nspatial))
            .zip(lapse_rate.par_chunks_mut(nspatial))
            .zip(success.par_chunks_mut(nspatial))
            .enumerate()
            .for_each_init(
                || TropopauseScratch::with_capacity(nlev),
                |scratch, (t_idx, ((((p_c, h_c), i_c), l_c), s_c))| {
                    eval_time_step(t_idx, p_c, h_c, i_c, l_c, s_c, scratch);
                },
            );
    } else {
        let mut scratch = TropopauseScratch::with_capacity(nlev);
        for t_idx in 0..ntime {
            let off = t_idx * nspatial;
            let end = off + nspatial;
            eval_time_step(
                t_idx,
                &mut ptrop_hpa[off..end],
                &mut htrop_m[off..end],
                &mut itrop[off..end],
                &mut lapse_rate[off..end],
                &mut success[off..end],
                &mut scratch,
            );
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn standard_profile() -> (Vec<f64>, Vec<f64>) {
        // Ascending pressure levels (top of atmosphere -> surface) in hPa
        let p = vec![10.0, 20.0, 50.0, 100.0, 150.0, 200.0, 250.0, 300.0, 400.0, 500.0, 700.0, 850.0, 1000.0];
        // Synthetic profile with clear stratosphere (~isothermal above 150 hPa) and troposphere (~6.5 K/km below)
        let t = vec![225.0, 218.0, 212.0, 205.0, 208.0, 216.0, 224.0, 232.0, 246.0, 258.0, 274.0, 282.0, 289.0];
        (p, t)
    }

    #[test]
    fn test_profile_1d_hpa_and_pa_unit_parity() {
        let (p_hpa, t) = standard_profile();
        let res_hpa = tropopause_profile_1d(&p_hpa, &t, -999.0, 2.0, 0).unwrap();
        assert!(res_hpa.success);
        assert!(res_hpa.ptrop_hpa >= 85.0 && res_hpa.ptrop_hpa <= 450.0);
        assert!(res_hpa.htrop_m > 5_000.0 && res_hpa.htrop_m < 25_000.0);
        assert!(res_hpa.itrop >= 0 && (res_hpa.itrop as usize) < p_hpa.len() - 2);

        let p_pa: Vec<f64> = p_hpa.iter().map(|&v| v * 100.0).collect();
        let res_pa = tropopause_profile_1d(&p_pa, &t, -999.0, 2.0, 1).unwrap();
        assert_eq!(res_pa.success, res_hpa.success);
        assert_eq!(res_pa.itrop, res_hpa.itrop);
        assert!((res_pa.ptrop_hpa - res_hpa.ptrop_hpa).abs() <= 1e-13);
        assert!((res_pa.htrop_m - res_hpa.htrop_m).abs() <= 1e-11);
        assert!((res_pa.lapse_rate - res_hpa.lapse_rate).abs() <= 1e-14);
    }

    #[test]
    fn test_missing_and_no_tropopause_profiles() {
        let (p_hpa, mut t) = standard_profile();
        t[4] = -999.0;
        let res = tropopause_profile_1d(&p_hpa, &t, -999.0, 2.0, 0).unwrap();
        assert!(!res.success);
        assert_eq!(res.ptrop_hpa, -999.0);
        assert_eq!(res.htrop_m, -999.0);
        assert_eq!(res.itrop, -999);
        assert_eq!(res.lapse_rate, -999.0);

        // Steep lapse everywhere (> 2 K/km) -> no tropopause found
        let t_steep: Vec<f64> = p_hpa.iter().map(|&p| 288.15 * (p / 1000.0).powf(0.25)).collect();
        let res_none = tropopause_profile_1d(&p_hpa, &t_steep, -999.0, 2.0, 0).unwrap();
        assert!(!res_none.success);
        assert_eq!(res_none.itrop, -999);
    }

    #[test]
    fn test_std_atm_layers_and_bounds() {
        assert!((std_atm_p2z(1013.25) - 0.0).abs() < 1e-9);
        assert!((std_atm_p2z(226.32064) - 11_000.0).abs() < 1e-3);
        assert!((std_atm_p2z(54.748887) - 20_000.0).abs() < 1e-2);
        assert_eq!(std_atm_p2z(1500.0), -999.0);
        assert_eq!(std_atm_p2z(0.001), -999.0);
    }

    #[test]
    fn test_grid_2d_3d_4d_parallel_parity() {
        let (p, t1) = standard_profile();
        let nlev = p.len();
        let ref_res = tropopause_profile_1d(&p, &t1, -999.0, 2.0, 0).unwrap();

        let nlat = 40;
        let nlon = 50;
        let ntime = 2; // 40*50*13*2 = 52,000 > PAR_WORK_THRESHOLD
        let nspatial = nlat * nlon;

        // Build F-order (nlat, nlon, nlev, ntime) where odd columns have missing value
        let mut t4 = vec![0.0; nspatial * nlev * ntime];
        for t_idx in 0..ntime {
            for k in 0..nlev {
                for j in 0..nlon {
                    for i in 0..nlat {
                        let idx = i + j * nlat;
                        let off = t_idx * nspatial * nlev + k * nspatial + idx;
                        t4[off] = if idx % 7 == 0 && k == 3 { -999.0 } else { t1[k] };
                    }
                }
            }
        }

        let mut p4 = vec![0.0; nspatial * ntime];
        let mut h4 = vec![0.0; nspatial * ntime];
        let mut i4 = vec![0i32; nspatial * ntime];
        let mut l4 = vec![0.0; nspatial * ntime];
        let mut s4 = vec![false; nspatial * ntime];

        tropopause_grid_4d(
            nlat, nlon, nlev, ntime, &p, &t4, -999.0, 2.0, 0, &mut p4, &mut h4, &mut i4,
            &mut l4, &mut s4,
        )
        .unwrap();

        let mut p3 = vec![0.0; nspatial];
        let mut h3 = vec![0.0; nspatial];
        let mut i3 = vec![0i32; nspatial];
        let mut l3 = vec![0.0; nspatial];
        let mut s3 = vec![false; nspatial];
        tropopause_grid_3d(
            nlat,
            nlon,
            nlev,
            &p,
            &t4[..nspatial * nlev],
            -999.0,
            2.0,
            0,
            &mut p3,
            &mut h3,
            &mut i3,
            &mut l3,
            &mut s3,
        )
        .unwrap();

        assert_eq!(&p4[..nspatial], &p3[..]);
        assert_eq!(&h4[..nspatial], &h3[..]);
        assert_eq!(&i4[..nspatial], &i3[..]);
        assert_eq!(&l4[..nspatial], &l3[..]);
        assert_eq!(&s4[..nspatial], &s3[..]);

        for idx in 0..nspatial {
            if idx % 7 == 0 {
                assert!(!s3[idx]);
                assert_eq!(i3[idx], -999);
            } else {
                assert!(s3[idx]);
                assert_eq!(p3[idx], ref_res.ptrop_hpa);
                assert_eq!(h3[idx], ref_res.htrop_m);
                assert_eq!(i3[idx], ref_res.itrop);
                assert_eq!(l3[idx], ref_res.lapse_rate);
            }
        }
    }
}
