//! Pure-Rust WMO thermal tropopause kernels (`tropopause_profile_1d`, `tropopause_grid_2d/3d/4d`).
//!
//! Direct port of `tropopause_height.f90`, `stattrop_dp.f` (`STATTROPX` / `DSTATTROP`),
//! and `stndAtmUS76_dp.f` (`DSTDATMP` / `STDP2Z`) using internal `f64` precision,
//! precomputed pressure-level logarithms & inverse layer thickness constants,
//! 8-wide SoA vectorizable F-order tiling, and zero per-profile heap allocations.

use std::mem::MaybeUninit;

use skyborn_core::parallel::{par_for_each_init, DisjointChunksMut};
use skyborn_core::BackendFloat;

/// Standard gravity used by `DSTATTROP` [m s^-2].
const GRAV: f64 = 9.80665;
/// Specific gas constant for dry air used by `DSTATTROP` [J kg^-1 K^-1].
const RGAS: f64 = 287.04;
/// Lapse-rate conversion factor `1000 * g / R_d` [K].
const CONST: f64 = 1000.0 * GRAV / RGAS;
/// Thickness above candidate tropopause for the WMO 2-km average check [km].
const DELTAZ: f64 = 2.0;
/// Precomputed `DELTAZ * CONST` [K].
const DELTAZ_CONST: f64 = DELTAZ * CONST;
/// Minimum allowed tropopause pressure [hPa].
const PMIN: f64 = 85.0;
/// Maximum pressure searched for tropopause [hPa].
const PMAX: f64 = 450.0;
/// Threshold of total `nspatial * nlev` elements before dispatching `rayon` threads.
const TROPOPAUSE_PAR_THRESHOLD: usize = 65_536;
const TILE_W: usize = 8;

// US Standard Atmosphere 1976 constants from `STDP2Z` (`stndAtmUS76_dp.f`).
const STD_G: f64 = 980.665;
const STD_R: f64 = 83_143_200.0 / 28.9644;
const HBASE: [f64; 8] = [0.0, 1.1e4, 2.0e4, 3.2e4, 4.7e4, 5.1e4, 7.1e4, 84_852.0];
const GRAD: [f64; 8] = [-0.0065, 0.0, 0.001, 0.0028, 0.0, -0.0028, -0.002, 0.0];
const ABST: [f64; 8] = [
    288.15, 216.65, 216.65, 228.65, 270.65, 270.65, 214.65, 186.95,
];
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
const INV_PB: [f64; 8] = [
    1.0 / PB[0],
    1.0 / PB[1],
    1.0 / PB[2],
    1.0 / PB[3],
    1.0 / PB[4],
    1.0 / PB[5],
    1.0 / PB[6],
    1.0 / PB[7],
];
const STD_EXP: [f64; 8] = [
    -GRAD[0] * STD_R / (100.0 * STD_G),
    0.0,
    -GRAD[2] * STD_R / (100.0 * STD_G),
    -GRAD[3] * STD_R / (100.0 * STD_G),
    0.0,
    -GRAD[5] * STD_R / (100.0 * STD_G),
    -GRAD[6] * STD_R / (100.0 * STD_G),
    0.0,
];
const STD_SCALE: [f64; 8] = [
    ABST[0] / (-GRAD[0]),
    0.0,
    ABST[2] / (-GRAD[2]),
    ABST[3] / (-GRAD[3]),
    0.0,
    ABST[5] / (-GRAD[5]),
    ABST[6] / (-GRAD[6]),
    0.0,
];
const STD_ISO_SCALE: [f64; 8] = [
    0.0,
    0.01 * STD_R * ABST[1] / STD_G,
    0.0,
    0.0,
    0.01 * STD_R * ABST[4] / STD_G,
    0.0,
    0.0,
    0.01 * STD_R * ABST[7] / STD_G,
];

/// Fast, branchless IEEE-754 `ln(x)` accurate to `< 2e-16` relative error for positive normal `f64`.
#[inline(always)]
fn fast_ln_pos_f64(x: f64) -> f64 {
    let bits = x.to_bits();
    let exp_raw = ((bits >> 52) & 0x7ff) as i32;
    if exp_raw == 0 || exp_raw == 0x7ff {
        return x.ln();
    }
    let mut k = exp_raw - 1023;
    let m_bits = (bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000;
    let mut m = f64::from_bits(m_bits);
    if m > std::f64::consts::SQRT_2 {
        m *= 0.5;
        k += 1;
    }
    let u = (m - 1.0) / (m + 1.0);
    let u2 = u * u;
    let poly = (1.0 / 19.0_f64)
        .mul_add(u2, 1.0 / 17.0)
        .mul_add(u2, 1.0 / 15.0)
        .mul_add(u2, 1.0 / 13.0)
        .mul_add(u2, 1.0 / 11.0)
        .mul_add(u2, 1.0 / 9.0)
        .mul_add(u2, 1.0 / 7.0)
        .mul_add(u2, 1.0 / 5.0)
        .mul_add(u2, 1.0 / 3.0)
        .mul_add(u2, 1.0);
    let ln_m = 2.0 * u * poly;
    const LN2_HI: f64 = 6.931_471_803_691_238e-1;
    const LN2_LO: f64 = 1.908_214_929_270_587_7e-10;
    let kf = k as f64;
    kf * LN2_HI + (ln_m + kf * LN2_LO)
}

/// Unchecked vectorizable `ln(x)` for values already verified to be finite normal positive `f64`s.
#[inline(always)]
fn fast_ln_normal_f64(x: f64) -> f64 {
    let bits = x.to_bits();
    let exp_raw = ((bits >> 52) & 0x7ff) as i32;
    let m_bits = (bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000;
    let m0 = f64::from_bits(m_bits);
    let gt = m0 > std::f64::consts::SQRT_2;
    let m = if gt { m0 * 0.5 } else { m0 };
    let kf = ((exp_raw - 1023) as f64) + if gt { 1.0 } else { 0.0 };
    let u = (m - 1.0) / (m + 1.0);
    let u2 = u * u;
    let poly = (1.0 / 19.0_f64)
        .mul_add(u2, 1.0 / 17.0)
        .mul_add(u2, 1.0 / 15.0)
        .mul_add(u2, 1.0 / 13.0)
        .mul_add(u2, 1.0 / 11.0)
        .mul_add(u2, 1.0 / 9.0)
        .mul_add(u2, 1.0 / 7.0)
        .mul_add(u2, 1.0 / 5.0)
        .mul_add(u2, 1.0 / 3.0)
        .mul_add(u2, 1.0);
    let ln_m = 2.0 * u * poly;
    const LN2_HI: f64 = 6.931_471_803_691_238e-1;
    const LN2_LO: f64 = 1.908_214_929_270_587_7e-10;
    kf * LN2_HI + (ln_m + kf * LN2_LO)
}

#[inline(always)]
fn is_normal_pos(x: f64) -> bool {
    // True iff `x` is a finite positive normal f64 (exponent in 1..=2046, sign bit 0).
    x.to_bits().wrapping_sub(0x0010_0000_0000_0000) < 0x7fe0_0000_0000_0000
}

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

/// Fast, branchless IEEE-754 `exp(x)` accurate to `< 2e-16` relative error for `|x| <= 700.0`.
#[inline(always)]
fn fast_exp_f64(x: f64) -> f64 {
    if !(-700.0..=700.0).contains(&x) {
        return x.exp();
    }
    const INV_LN2: f64 = std::f64::consts::LOG2_E;
    const LN2_HI: f64 = 6.931_471_803_691_238e-1;
    const LN2_LO: f64 = 1.908_214_929_270_587_7e-10;
    let kf = (x * INV_LN2).round_ties_even();
    let k = kf as i64;
    let r = (x - kf * LN2_HI) - kf * LN2_LO;
    let poly = (1.0 / 479_001_600.0_f64)
        .mul_add(r, 1.0 / 39_916_800.0)
        .mul_add(r, 1.0 / 3_628_800.0)
        .mul_add(r, 1.0 / 362_880.0)
        .mul_add(r, 1.0 / 40_320.0)
        .mul_add(r, 1.0 / 5_040.0)
        .mul_add(r, 1.0 / 720.0)
        .mul_add(r, 1.0 / 120.0)
        .mul_add(r, 1.0 / 24.0)
        .mul_add(r, 1.0 / 6.0)
        .mul_add(r, 0.5)
        .mul_add(r, 1.0)
        .mul_add(r, 1.0);
    let scale = f64::from_bits(((k + 1023) as u64) << 52);
    poly * scale
}

/// Reusable thread-local scratch workspace for tropopause profile evaluation.
#[derive(Clone, Debug, Default)]
pub struct TropopauseScratch {
    /// Extracted temperature profile (`K`) of length `nlev`.
    pub profile_t: Vec<f64>,
    /// Inter-level lapse rates (`K km^-1`) of length at least `nlev`.
    pub work_lapse: Vec<f64>,
    /// SoA 8-column tile buffers `[k * 8 + lane]` to avoid per-tile stack zero-init.
    tile_ln: Vec<f64>,
    tile_lapse: Vec<f64>,
}

impl TropopauseScratch {
    /// Allocate scratch buffers sized for profiles of `nlev` vertical levels.
    pub fn with_capacity(nlev: usize) -> Self {
        Self {
            profile_t: vec![0.0; nlev],
            work_lapse: vec![0.0; nlev],
            tile_ln: vec![0.0; nlev * TILE_W],
            tile_lapse: vec![0.0; nlev * TILE_W],
        }
    }

    /// Ensure scratch buffers have length at least `nlev`.
    #[inline]
    pub fn ensure_len(&mut self, nlev: usize) {
        if self.profile_t.len() < nlev {
            self.profile_t.resize(nlev, 0.0);
        }
        if self.work_lapse.len() < nlev {
            self.work_lapse.resize(nlev, 0.0);
        }
        let tile_len = nlev * TILE_W;
        if self.tile_ln.len() < tile_len {
            self.tile_ln.resize(tile_len, 0.0);
            self.tile_lapse.resize(tile_len, 0.0);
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
fn std_atm_p2z_fast(p_hpa: f64) -> f64 {
    if !(0.00373..=1013.25).contains(&p_hpa) {
        return -999.0;
    }
    // Check common tropopause layers 0 (226.3..1013.25 hPa) and 1 (54.75..226.3 hPa) first.
    if p_hpa >= PB[1] {
        return STD_SCALE[0]
            * (1.0 - fast_exp_f64(STD_EXP[0] * fast_ln_pos_f64(p_hpa * INV_PB[0])));
    }
    if p_hpa >= PB[2] {
        return HBASE[1] + STD_ISO_SCALE[1] * fast_ln_pos_f64(PB[1] / p_hpa);
    }
    let layer = if p_hpa >= PB[3] {
        2
    } else if p_hpa >= PB[4] {
        3
    } else if p_hpa >= PB[5] {
        4
    } else if p_hpa >= PB[6] {
        5
    } else if p_hpa >= PB[7] {
        6
    } else {
        7
    };
    if GRAD[layer] != 0.0 {
        STD_SCALE[layer]
            * (1.0 - fast_exp_f64(STD_EXP[layer] * fast_ln_pos_f64(p_hpa * INV_PB[layer])))
            + HBASE[layer]
    } else {
        HBASE[layer] + STD_ISO_SCALE[layer] * fast_ln_pos_f64(PB[layer] / p_hpa)
    }
}

/// Precomputed pressure-level quantities shared across all grid points in 2D/3D/4D calls.
#[derive(Clone, Debug)]
pub struct PreparedLevels {
    nlev: usize,
    has_missing_p: bool,
    max_search_ilev: usize,
    max_lapse_len: usize,
    pmb: Vec<f64>,
    inv_dlnp_const: Vec<f64>,
    phalf: Vec<f64>,
    ln_phalf: Vec<f64>,
    d_ln_phalf: Vec<f64>,
}

impl PreparedLevels {
    /// Precompute hPa pressures, mid-level pressures, log-pressures, and layer factors for `pfull`.
    pub fn new(pfull: &[f64], tmsg: f64, punit: i32) -> Self {
        let nlev = pfull.len();
        let has_missing_p = pfull.iter().any(|&p| is_missing_value(p, tmsg));
        if has_missing_p || nlev == 0 {
            return Self {
                nlev,
                has_missing_p,
                max_search_ilev: 0,
                max_lapse_len: 0,
                pmb: Vec::new(),
                inv_dlnp_const: Vec::new(),
                phalf: Vec::new(),
                ln_phalf: Vec::new(),
                d_ln_phalf: Vec::new(),
            };
        }

        let scale = if punit == 0 { 1.0 } else { 0.01 };
        let pmb: Vec<f64> = pfull.iter().map(|&p| p * scale).collect();
        let n_intervals = nlev.saturating_sub(1);
        let mut inv_dlnp_const = Vec::with_capacity(n_intervals);
        let mut phalf = Vec::with_capacity(n_intervals);
        let mut ln_phalf = Vec::with_capacity(n_intervals);

        let mut ln_prev = pmb[0].ln();
        for k in 0..n_intervals {
            let ln_next = pmb[k + 1].ln();
            inv_dlnp_const.push(CONST / (ln_prev - ln_next));
            ln_prev = ln_next;
            let ph = (pmb[k] + pmb[k + 1]) * 0.5;
            phalf.push(ph);
            ln_phalf.push(ph.ln());
        }

        let n_dln = n_intervals.saturating_sub(1);
        let mut d_ln_phalf = Vec::with_capacity(n_dln);
        for k in 0..n_dln {
            d_ln_phalf.push(ln_phalf[k + 1] - ln_phalf[k]);
        }

        // Only levels with `pmb[ilev] < PMAX` can initiate a tropopause candidate; levels
        // strictly below `max_search_ilev + 1` never enter `work_lapse` or `weight` reads.
        let mut max_search_ilev = 0usize;
        let mut any_searchable = false;
        if nlev >= 3 {
            for (ilev, &p) in pmb.iter().enumerate().take(nlev - 2) {
                if p < PMAX {
                    max_search_ilev = ilev;
                    any_searchable = true;
                }
            }
        }
        let max_lapse_len = if any_searchable {
            (max_search_ilev + 2).min(n_intervals)
        } else {
            0
        };

        Self {
            nlev,
            has_missing_p: false,
            max_search_ilev,
            max_lapse_len,
            pmb,
            inv_dlnp_const,
            phalf,
            ln_phalf,
            d_ln_phalf,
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

    /// Evaluate the WMO tropopause from precomputed `work_lapse[..max_lapse_len]` and `tfull`.
    #[inline(always)]
    fn search_from_lapse(
        &self,
        tfull: &[f64],
        tmsg: f64,
        lapsec: f64,
        punit: i32,
        work_lapse: &[f64],
    ) -> TropopauseResult {
        if self.max_lapse_len < 2 {
            return TropopauseResult {
                ptrop_hpa: tmsg,
                htrop_m: tmsg,
                itrop: -999,
                lapse_rate: tmsg,
                success: false,
            };
        }

        let mut ptrop_hpa = tmsg;
        let mut itrop_temp: i32 = -999;
        let mut found = false;

        for ilev in (0..=self.max_search_ilev).rev() {
            let l0 = work_lapse[ilev];
            if l0 < lapsec && self.pmb[ilev] < PMAX {
                let l1 = work_lapse[ilev + 1];
                let (ln_cand, same) = if l0 != l1 {
                    let weight = (lapsec - l0) / (l1 - l0);
                    (self.ln_phalf[ilev] + weight * self.d_ln_phalf[ilev], false)
                } else {
                    (self.ln_phalf[ilev], true)
                };

                let ln_p2km = ln_cand - DELTAZ_CONST / tfull[ilev];
                let mut lapsesum = 0.0_f64;
                let mut kount = 0usize;

                for l in (0..=ilev).rev() {
                    if self.ln_phalf[l] < ln_p2km {
                        break;
                    }
                    lapsesum += work_lapse[l];
                    kount += 1;
                }
                let lapseavg = if kount > 0 {
                    lapsesum / (kount as f64)
                } else {
                    1.0e9_f64
                };

                if lapseavg < lapsec {
                    let cand = if same {
                        self.phalf[ilev]
                    } else {
                        fast_exp_f64(ln_cand)
                    };
                    ptrop_hpa = cand.max(PMIN);
                    itrop_temp = (ilev + 1) as i32;
                    found = true;
                    break;
                }
            }
        }

        let _ = punit;
        itrop_temp -= 1;

        if found {
            let htrop_m = std_atm_p2z_fast(ptrop_hpa);
            let lapse_rate = if itrop_temp >= 1 && (itrop_temp as usize) < self.nlev - 1 {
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
        if self.has_missing_p || self.nlev == 0 {
            return TropopauseResult {
                ptrop_hpa: tmsg,
                htrop_m: tmsg,
                itrop: -999,
                lapse_rate: tmsg,
                success: false,
            };
        }
        let m = self.max_lapse_len;
        if m >= 2 {
            let mut ln_prev = fast_ln_pos_f64(tfull[0]);
            for ilev in 0..m {
                let ln_next = fast_ln_pos_f64(tfull[ilev + 1]);
                work_lapse[ilev] = (ln_prev - ln_next) * self.inv_dlnp_const[ilev];
                ln_prev = ln_next;
            }
        }
        self.search_from_lapse(tfull, tmsg, lapsec, punit, work_lapse)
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
            ..
        } = scratch;
        self.eval_valid_profile(&profile_t[..nlev], tmsg, lapsec, punit, work_lapse)
    }

    /// Evaluate an 8-wide contiguous slice of Fortran-order columns `[idx .. idx + 8]`
    /// using SoA SIMD `fast_ln_normal_f64` and zero per-tile stack zero-init or heap allocation.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn eval_f_order_tile8<T, PF, HF, IF, LF, SF>(
        &self,
        tfull_f: &[T],
        nspatial: usize,
        idx0: usize,
        tmsg: f64,
        lapsec: f64,
        punit: i32,
        ptrop_hpa: &mut [PF],
        htrop_m: &mut [HF],
        itrop: &mut [IF],
        lapse_rate: &mut [LF],
        success: &mut [SF],
        scratch: &mut TropopauseScratch,
    ) where
        T: BackendFloat,
        PF: Slot<f64>,
        HF: Slot<f64>,
        IF: Slot<i32>,
        LF: Slot<f64>,
        SF: Slot<bool>,
    {
        const W: usize = TILE_W;
        let nlev = self.nlev;
        let m = self.max_lapse_len;
        if m < 2 {
            for lane in 0..W {
                ptrop_hpa[lane].write(tmsg);
                htrop_m[lane].write(tmsg);
                itrop[lane].write(-999);
                lapse_rate[lane].write(tmsg);
                success[lane].write(false);
            }
            return;
        }

        scratch.ensure_len(nlev);
        let ln_tile = &mut scratch.tile_ln[..nlev * W];
        let lapse_tile = &mut scratch.tile_lapse[..m * W];

        let mut valid_mask = [true; W];
        let mut all_valid_normal = true;
        let tmsg_is_nan = tmsg.is_nan();

        for k in 0..nlev {
            let row = &tfull_f[k * nspatial + idx0..k * nspatial + idx0 + W];
            for lane in 0..W {
                let v = row[lane].to_f64();
                let miss = if tmsg_is_nan {
                    v.is_nan()
                } else {
                    (v - tmsg).abs() < 1.0e-10
                };
                if miss {
                    valid_mask[lane] = false;
                    all_valid_normal = false;
                } else if !is_normal_pos(v) {
                    all_valid_normal = false;
                }
            }
        }

        let n_temp_ln = m + 1;
        if all_valid_normal {
            for k in 0..n_temp_ln {
                let src = &tfull_f[k * nspatial + idx0..k * nspatial + idx0 + W];
                let dst = &mut ln_tile[k * W..(k + 1) * W];
                for lane in 0..W {
                    dst[lane] = fast_ln_normal_f64(src[lane].to_f64());
                }
            }
        } else {
            for k in 0..n_temp_ln {
                let src = &tfull_f[k * nspatial + idx0..k * nspatial + idx0 + W];
                let dst = &mut ln_tile[k * W..(k + 1) * W];
                for lane in 0..W {
                    if valid_mask[lane] {
                        dst[lane] = fast_ln_pos_f64(src[lane].to_f64());
                    }
                }
            }
        }

        for k in 0..m {
            let inv = self.inv_dlnp_const[k];
            let l0 = &ln_tile[k * W..(k + 1) * W];
            let l1 = &ln_tile[(k + 1) * W..(k + 2) * W];
            let dst = &mut lapse_tile[k * W..(k + 1) * W];
            for lane in 0..W {
                dst[lane] = (l0[lane] - l1[lane]) * inv;
            }
        }

        let _ = punit;
        for lane in 0..W {
            if !valid_mask[lane] {
                ptrop_hpa[lane].write(tmsg);
                htrop_m[lane].write(tmsg);
                itrop[lane].write(-999);
                lapse_rate[lane].write(tmsg);
                success[lane].write(false);
                continue;
            }

            let mut ptrop_hpa_val = tmsg;
            let mut itrop_temp: i32 = -999;
            let mut found = false;

            for ilev in (0..=self.max_search_ilev).rev() {
                let l0 = lapse_tile[ilev * W + lane];
                if l0 < lapsec && self.pmb[ilev] < PMAX {
                    let l1 = lapse_tile[(ilev + 1) * W + lane];
                    let (ln_cand, same) = if l0 != l1 {
                        let weight = (lapsec - l0) / (l1 - l0);
                        (self.ln_phalf[ilev] + weight * self.d_ln_phalf[ilev], false)
                    } else {
                        (self.ln_phalf[ilev], true)
                    };

                    let t_ilev = tfull_f[ilev * nspatial + idx0 + lane].to_f64();
                    let ln_p2km = ln_cand - DELTAZ_CONST / t_ilev;
                    let mut lapsesum = 0.0_f64;
                    let mut kount = 0usize;

                    for l in (0..=ilev).rev() {
                        if self.ln_phalf[l] < ln_p2km {
                            break;
                        }
                        lapsesum += lapse_tile[l * W + lane];
                        kount += 1;
                    }
                    let lapseavg = if kount > 0 {
                        lapsesum / (kount as f64)
                    } else {
                        1.0e9_f64
                    };

                    if lapseavg < lapsec {
                        let cand = if same {
                            self.phalf[ilev]
                        } else {
                            fast_exp_f64(ln_cand)
                        };
                        ptrop_hpa_val = cand.max(PMIN);
                        itrop_temp = (ilev + 1) as i32;
                        found = true;
                        break;
                    }
                }
            }

            itrop_temp -= 1;
            if found {
                let htrop_m_val = std_atm_p2z_fast(ptrop_hpa_val);
                let lr_val = if itrop_temp >= 1 && (itrop_temp as usize) < nlev - 1 {
                    lapse_tile[(itrop_temp as usize) * W + lane]
                } else {
                    tmsg
                };
                ptrop_hpa[lane].write(ptrop_hpa_val);
                htrop_m[lane].write(htrop_m_val);
                itrop[lane].write(itrop_temp);
                lapse_rate[lane].write(lr_val);
                success[lane].write(true);
            } else {
                ptrop_hpa[lane].write(tmsg);
                htrop_m[lane].write(tmsg);
                itrop[lane].write(-999);
                lapse_rate[lane].write(tmsg);
                success[lane].write(false);
            }
        }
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

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_f_order_range<T, PF, HF, IF, LF, SF>(
    prep: &PreparedLevels,
    tfull_f: &[T],
    nspatial: usize,
    start: usize,
    tmsg: f64,
    lapsec: f64,
    punit: i32,
    p_c: &mut [PF],
    h_c: &mut [HF],
    i_c: &mut [IF],
    l_c: &mut [LF],
    s_c: &mut [SF],
    scratch: &mut TropopauseScratch,
) where
    T: BackendFloat,
    PF: Slot<f64>,
    HF: Slot<f64>,
    IF: Slot<i32>,
    LF: Slot<f64>,
    SF: Slot<bool>,
{
    let count = p_c.len();
    let nlev = prep.nlev;
    let mut local = 0usize;
    while local + 8 <= count {
        prep.eval_f_order_tile8(
            tfull_f,
            nspatial,
            start + local,
            tmsg,
            lapsec,
            punit,
            &mut p_c[local..local + 8],
            &mut h_c[local..local + 8],
            &mut i_c[local..local + 8],
            &mut l_c[local..local + 8],
            &mut s_c[local..local + 8],
            scratch,
        );
        local += 8;
    }
    scratch.ensure_len(nlev);
    while local < count {
        let idx = start + local;
        let mut valid = true;
        for k in 0..nlev {
            let val = tfull_f[k * nspatial + idx].to_f64();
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
        p_c[local].write(res.ptrop_hpa);
        h_c[local].write(res.htrop_m);
        i_c[local].write(res.itrop);
        l_c[local].write(res.lapse_rate);
        s_c[local].write(res.success);
        local += 1;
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

    if expected_t >= TROPOPAUSE_PAR_THRESHOLD && nspatial >= 16 {
        let chunk_pts = nspatial.div_ceil(8).max(256);
        let p_c = DisjointChunksMut::new(ptrop_hpa, chunk_pts);
        let h_c = DisjointChunksMut::new(htrop_m, chunk_pts);
        let i_c = DisjointChunksMut::new(itrop, chunk_pts);
        let l_c = DisjointChunksMut::new(lapse_rate, chunk_pts);
        let s_c = DisjointChunksMut::new(success, chunk_pts);
        par_for_each_init(
            p_c.len(),
            || TropopauseScratch::with_capacity(nlev),
            |scratch, chunk_idx| {
                let start = chunk_idx * chunk_pts;
                eval_f_order_range(
                    &prep,
                    tfull_f,
                    nspatial,
                    start,
                    tmsg,
                    lapsec,
                    punit,
                    p_c.take(chunk_idx),
                    h_c.take(chunk_idx),
                    i_c.take(chunk_idx),
                    l_c.take(chunk_idx),
                    s_c.take(chunk_idx),
                    scratch,
                );
            },
        );
    } else {
        let mut scratch = TropopauseScratch::with_capacity(nlev);
        eval_f_order_range(
            &prep,
            tfull_f,
            nspatial,
            0,
            tmsg,
            lapsec,
            punit,
            ptrop_hpa,
            htrop_m,
            itrop,
            lapse_rate,
            success,
            &mut scratch,
        );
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
        nspatial, nlev, pfull, tfull_f, tmsg, lapsec, punit, ptrop_hpa, htrop_m, itrop, lapse_rate,
        success,
    )
}

/// Compute WMO tropopause properties for 2D Fortran-order `(nspatial, nlev)` temperature data
/// directly into uninitialized output buffers.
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
        nspatial, nlev, pfull, tfull_f, tmsg, lapsec, punit, ptrop_hpa, htrop_m, itrop, lapse_rate,
        success,
    )
}

/// Compute WMO tropopause properties for 3D Fortran-order `(nlat, nlon, nlev)` temperature data.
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
        nspatial, nlev, pfull, tfull_f, tmsg, lapsec, punit, ptrop_hpa, htrop_m, itrop, lapse_rate,
        success,
    )
}

/// Compute WMO tropopause properties for 3D Fortran-order `(nlat, nlon, nlev)` temperature data
/// directly into uninitialized Fortran-order output buffers.
#[allow(clippy::too_many_arguments)]
pub fn tropopause_grid_3d_uninit(
    nlat: usize,
    nlon: usize,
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
    let nspatial = nlat
        .checked_mul(nlon)
        .ok_or_else(|| "grid size overflow".to_string())?;
    tropopause_grid_2d_impl(
        nspatial, nlev, pfull, tfull_f, tmsg, lapsec, punit, ptrop_hpa, htrop_m, itrop, lapse_rate,
        success,
    )
}

/// Compute WMO tropopause properties for 2D C-contiguous `(nspatial, nlev)` temperature data
/// directly into uninitialized output buffers (zero-copy contiguous vertical profiles).
#[allow(clippy::too_many_arguments)]
pub fn tropopause_grid_2d_c_order_uninit(
    nspatial: usize,
    nlev: usize,
    pfull: &[f64],
    tfull_c: &[f64],
    tmsg: f64,
    lapsec: f64,
    punit: i32,
    ptrop_hpa: &mut [MaybeUninit<f64>],
    htrop_m: &mut [MaybeUninit<f64>],
    itrop: &mut [MaybeUninit<i32>],
    lapse_rate: &mut [MaybeUninit<f64>],
    success: &mut [MaybeUninit<bool>],
) -> Result<(), String> {
    if pfull.len() != nlev {
        return Err("pfull length must match nlev".to_string());
    }
    let expected_t = nspatial
        .checked_mul(nlev)
        .ok_or_else(|| "grid size overflow".to_string())?;
    if tfull_c.len() != expected_t {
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

    if expected_t >= TROPOPAUSE_PAR_THRESHOLD && nspatial >= 16 {
        let chunk_pts = nspatial.div_ceil(8).max(256);
        let p_ch = DisjointChunksMut::new(ptrop_hpa, chunk_pts);
        let h_ch = DisjointChunksMut::new(htrop_m, chunk_pts);
        let i_ch = DisjointChunksMut::new(itrop, chunk_pts);
        let l_ch = DisjointChunksMut::new(lapse_rate, chunk_pts);
        let s_ch = DisjointChunksMut::new(success, chunk_pts);
        par_for_each_init(
            p_ch.len(),
            || TropopauseScratch::with_capacity(nlev),
            |scratch, chunk_idx| {
                let p_c = p_ch.take(chunk_idx);
                let h_c = h_ch.take(chunk_idx);
                let i_c = i_ch.take(chunk_idx);
                let l_c = l_ch.take(chunk_idx);
                let s_c = s_ch.take(chunk_idx);
                let start = chunk_idx * chunk_pts;
                for local in 0..p_c.len() {
                    let off = (start + local) * nlev;
                    let res =
                        prep.eval_profile(&tfull_c[off..off + nlev], tmsg, lapsec, punit, scratch);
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
        for idx in 0..nspatial {
            let off = idx * nlev;
            let res =
                prep.eval_profile(&tfull_c[off..off + nlev], tmsg, lapsec, punit, &mut scratch);
            ptrop_hpa[idx].write(res.ptrop_hpa);
            htrop_m[idx].write(res.htrop_m);
            itrop[idx].write(res.itrop);
            lapse_rate[idx].write(res.lapse_rate);
            success[idx].write(res.success);
        }
    }

    Ok(())
}

/// Compute WMO tropopause properties for 3D C-contiguous `(nlat, nlon, nlev)` temperature data
/// directly into uninitialized Fortran-order `(nlat, nlon)` output buffers.
#[allow(clippy::too_many_arguments)]
pub fn tropopause_grid_3d_c_order_uninit(
    nlat: usize,
    nlon: usize,
    nlev: usize,
    pfull: &[f64],
    tfull_c: &[f64],
    tmsg: f64,
    lapsec: f64,
    punit: i32,
    ptrop_hpa: &mut [MaybeUninit<f64>],
    htrop_m: &mut [MaybeUninit<f64>],
    itrop: &mut [MaybeUninit<i32>],
    lapse_rate: &mut [MaybeUninit<f64>],
    success: &mut [MaybeUninit<bool>],
) -> Result<(), String> {
    if pfull.len() != nlev {
        return Err("pfull length must match nlev".to_string());
    }
    let nspatial = nlat
        .checked_mul(nlon)
        .ok_or_else(|| "grid size overflow".to_string())?;
    let expected_t = nspatial
        .checked_mul(nlev)
        .ok_or_else(|| "grid size overflow".to_string())?;
    if tfull_c.len() != expected_t {
        return Err("tfull length must equal nlat * nlon * nlev".to_string());
    }
    if ptrop_hpa.len() != nspatial
        || htrop_m.len() != nspatial
        || itrop.len() != nspatial
        || lapse_rate.len() != nspatial
        || success.len() != nspatial
    {
        return Err("output buffer lengths must equal nlat * nlon".to_string());
    }
    if nspatial == 0 {
        return Ok(());
    }

    let prep = PreparedLevels::new(pfull, tmsg, punit);
    if prep.has_missing_p() {
        fill_missing_outputs(ptrop_hpa, htrop_m, itrop, lapse_rate, success, tmsg);
        return Ok(());
    }

    // Iterate in Fortran output column order `(j, i)` so writes to all 5 output arrays
    // are unit-stride contiguous while each `(i, j)` vertical profile is a contiguous slice.
    if expected_t >= TROPOPAUSE_PAR_THRESHOLD && nlon >= 2 {
        let cols_per_chunk = nlon.div_ceil(8).max(1);
        let chunk_elems = cols_per_chunk * nlat;
        let p_ch = DisjointChunksMut::new(ptrop_hpa, chunk_elems);
        let h_ch = DisjointChunksMut::new(htrop_m, chunk_elems);
        let i_ch = DisjointChunksMut::new(itrop, chunk_elems);
        let l_ch = DisjointChunksMut::new(lapse_rate, chunk_elems);
        let s_ch = DisjointChunksMut::new(success, chunk_elems);
        par_for_each_init(
            p_ch.len(),
            || TropopauseScratch::with_capacity(nlev),
            |scratch, chunk_idx| {
                let p_c = p_ch.take(chunk_idx);
                let h_c = h_ch.take(chunk_idx);
                let i_c = i_ch.take(chunk_idx);
                let l_c = l_ch.take(chunk_idx);
                let s_c = s_ch.take(chunk_idx);
                let j_start = chunk_idx * cols_per_chunk;
                let chunk_cols = p_c.len() / nlat;
                for local_j in 0..chunk_cols {
                    let j = j_start + local_j;
                    let out_base = local_j * nlat;
                    for i in 0..nlat {
                        let c_off = (i * nlon + j) * nlev;
                        let res = prep.eval_profile(
                            &tfull_c[c_off..c_off + nlev],
                            tmsg,
                            lapsec,
                            punit,
                            scratch,
                        );
                        let idx = out_base + i;
                        p_c[idx].write(res.ptrop_hpa);
                        h_c[idx].write(res.htrop_m);
                        i_c[idx].write(res.itrop);
                        l_c[idx].write(res.lapse_rate);
                        s_c[idx].write(res.success);
                    }
                }
            },
        );
    } else {
        let mut scratch = TropopauseScratch::with_capacity(nlev);
        for j in 0..nlon {
            let out_base = j * nlat;
            for i in 0..nlat {
                let c_off = (i * nlon + j) * nlev;
                let res = prep.eval_profile(
                    &tfull_c[c_off..c_off + nlev],
                    tmsg,
                    lapsec,
                    punit,
                    &mut scratch,
                );
                let idx = out_base + i;
                ptrop_hpa[idx].write(res.ptrop_hpa);
                htrop_m[idx].write(res.htrop_m);
                itrop[idx].write(res.itrop);
                lapse_rate[idx].write(res.lapse_rate);
                success[idx].write(res.success);
            }
        }
    }

    Ok(())
}

/// Compute WMO tropopause properties for 4D Fortran-order `(nlat, nlon, nlev, ntime)` temperature data
/// directly into uninitialized Fortran-order output buffers.
#[allow(clippy::too_many_arguments)]
pub fn tropopause_grid_4d_uninit(
    nlat: usize,
    nlon: usize,
    nlev: usize,
    ntime: usize,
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
    tropopause_grid_4d_impl(
        nlat, nlon, nlev, ntime, pfull, tfull_f, tmsg, lapsec, punit, ptrop_hpa, htrop_m, itrop,
        lapse_rate, success,
    )
}

/// Compute WMO tropopause properties for 4D Fortran-order `(nlat, nlon, nlev, ntime)` temperature data.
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
    tropopause_grid_4d_impl(
        nlat, nlon, nlev, ntime, pfull, tfull_f, tmsg, lapsec, punit, ptrop_hpa, htrop_m, itrop,
        lapse_rate, success,
    )
}

#[allow(clippy::too_many_arguments)]
fn tropopause_grid_4d_impl<PF, HF, IF, LF, SF>(
    nlat: usize,
    nlon: usize,
    nlev: usize,
    ntime: usize,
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

    if expected_t >= TROPOPAUSE_PAR_THRESHOLD && ntime >= 2 {
        let p_ch = DisjointChunksMut::new(ptrop_hpa, nspatial);
        let h_ch = DisjointChunksMut::new(htrop_m, nspatial);
        let i_ch = DisjointChunksMut::new(itrop, nspatial);
        let l_ch = DisjointChunksMut::new(lapse_rate, nspatial);
        let s_ch = DisjointChunksMut::new(success, nspatial);
        par_for_each_init(
            p_ch.len(),
            || TropopauseScratch::with_capacity(nlev),
            |scratch, t_idx| {
                let t_slice = &tfull_f[t_idx * t_plane..(t_idx + 1) * t_plane];
                eval_f_order_range(
                    &prep,
                    t_slice,
                    nspatial,
                    0,
                    tmsg,
                    lapsec,
                    punit,
                    p_ch.take(t_idx),
                    h_ch.take(t_idx),
                    i_ch.take(t_idx),
                    l_ch.take(t_idx),
                    s_ch.take(t_idx),
                    scratch,
                );
            },
        );
    } else {
        let mut scratch = TropopauseScratch::with_capacity(nlev);
        for t_idx in 0..ntime {
            let off = t_idx * nspatial;
            let end = off + nspatial;
            let t_slice = &tfull_f[t_idx * t_plane..(t_idx + 1) * t_plane];
            eval_f_order_range(
                &prep,
                t_slice,
                nspatial,
                0,
                tmsg,
                lapsec,
                punit,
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

/// Compute WMO tropopause properties for C-order `(outer, nlev, inner)` temperature data
/// of arbitrary `f32`/`f64` precision directly into uninitialized C-order `(outer, inner)` output buffers.
///
/// When `inner == 1`, each vertical profile is contiguous; when `inner > 1`, each `outer` slice
/// has `(nlev, inner)` C-order layout which matches `(inner, nlev)` F-order and runs the 8-wide SoA SIMD path.
#[allow(clippy::too_many_arguments)]
pub fn tropopause_grid_c_order_uninit<T: BackendFloat>(
    outer: usize,
    nlev: usize,
    inner: usize,
    pfull: &[f64],
    tfull_c: &[T],
    tmsg: f64,
    lapsec: f64,
    punit: i32,
    ptrop_hpa: &mut [MaybeUninit<f64>],
    htrop_m: &mut [MaybeUninit<f64>],
    itrop: &mut [MaybeUninit<i32>],
    lapse_rate: &mut [MaybeUninit<f64>],
    success: &mut [MaybeUninit<bool>],
) -> Result<(), String> {
    if pfull.len() != nlev {
        return Err("pfull length must match nlev".to_string());
    }
    let expected_out = outer
        .checked_mul(inner)
        .ok_or_else(|| "output size overflow".to_string())?;
    let t_plane = nlev
        .checked_mul(inner)
        .ok_or_else(|| "plane size overflow".to_string())?;
    let expected_t = outer
        .checked_mul(t_plane)
        .ok_or_else(|| "grid size overflow".to_string())?;
    if tfull_c.len() != expected_t {
        return Err("tfull length must equal outer * nlev * inner".to_string());
    }
    if ptrop_hpa.len() != expected_out
        || htrop_m.len() != expected_out
        || itrop.len() != expected_out
        || lapse_rate.len() != expected_out
        || success.len() != expected_out
    {
        return Err("output buffer lengths must equal outer * inner".to_string());
    }
    if expected_out == 0 {
        return Ok(());
    }

    let prep = PreparedLevels::new(pfull, tmsg, punit);
    if prep.has_missing_p() {
        fill_missing_outputs(ptrop_hpa, htrop_m, itrop, lapse_rate, success, tmsg);
        return Ok(());
    }

    if inner == 1 {
        let eval_contiguous = |off: usize, scratch: &mut TropopauseScratch| -> TropopauseResult {
            scratch.ensure_len(nlev);
            let mut valid = true;
            for k in 0..nlev {
                let val = tfull_c[off + k].to_f64();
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
        if expected_t >= TROPOPAUSE_PAR_THRESHOLD && outer >= 16 {
            let chunk_pts = outer.div_ceil(8).max(256);
            let p_ch = DisjointChunksMut::new(ptrop_hpa, chunk_pts);
            let h_ch = DisjointChunksMut::new(htrop_m, chunk_pts);
            let i_ch = DisjointChunksMut::new(itrop, chunk_pts);
            let l_ch = DisjointChunksMut::new(lapse_rate, chunk_pts);
            let s_ch = DisjointChunksMut::new(success, chunk_pts);
            par_for_each_init(
                p_ch.len(),
                || TropopauseScratch::with_capacity(nlev),
                |scratch, chunk_idx| {
                    let p_c = p_ch.take(chunk_idx);
                    let h_c = h_ch.take(chunk_idx);
                    let i_c = i_ch.take(chunk_idx);
                    let l_c = l_ch.take(chunk_idx);
                    let s_c = s_ch.take(chunk_idx);
                    let start = chunk_idx * chunk_pts;
                    for local in 0..p_c.len() {
                        let res = eval_contiguous((start + local) * nlev, scratch);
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
            for idx in 0..outer {
                let res = eval_contiguous(idx * nlev, &mut scratch);
                ptrop_hpa[idx].write(res.ptrop_hpa);
                htrop_m[idx].write(res.htrop_m);
                itrop[idx].write(res.itrop);
                lapse_rate[idx].write(res.lapse_rate);
                success[idx].write(res.success);
            }
        }
        return Ok(());
    }

    if expected_t >= TROPOPAUSE_PAR_THRESHOLD && outer >= 2 {
        let p_ch = DisjointChunksMut::new(ptrop_hpa, inner);
        let h_ch = DisjointChunksMut::new(htrop_m, inner);
        let i_ch = DisjointChunksMut::new(itrop, inner);
        let l_ch = DisjointChunksMut::new(lapse_rate, inner);
        let s_ch = DisjointChunksMut::new(success, inner);
        par_for_each_init(
            p_ch.len(),
            || TropopauseScratch::with_capacity(nlev),
            |scratch, o_idx| {
                let t_slice = &tfull_c[o_idx * t_plane..(o_idx + 1) * t_plane];
                eval_f_order_range(
                    &prep,
                    t_slice,
                    inner,
                    0,
                    tmsg,
                    lapsec,
                    punit,
                    p_ch.take(o_idx),
                    h_ch.take(o_idx),
                    i_ch.take(o_idx),
                    l_ch.take(o_idx),
                    s_ch.take(o_idx),
                    scratch,
                );
            },
        );
    } else if expected_t >= TROPOPAUSE_PAR_THRESHOLD && inner >= 16 {
        let chunk_pts = inner.div_ceil(8).max(256);
        for o_idx in 0..outer {
            let off = o_idx * inner;
            let end = off + inner;
            let t_slice = &tfull_c[o_idx * t_plane..(o_idx + 1) * t_plane];
            let p_ch = DisjointChunksMut::new(&mut ptrop_hpa[off..end], chunk_pts);
            let h_ch = DisjointChunksMut::new(&mut htrop_m[off..end], chunk_pts);
            let i_ch = DisjointChunksMut::new(&mut itrop[off..end], chunk_pts);
            let l_ch = DisjointChunksMut::new(&mut lapse_rate[off..end], chunk_pts);
            let s_ch = DisjointChunksMut::new(&mut success[off..end], chunk_pts);
            par_for_each_init(
                p_ch.len(),
                || TropopauseScratch::with_capacity(nlev),
                |scratch, chunk_idx| {
                    let start = chunk_idx * chunk_pts;
                    eval_f_order_range(
                        &prep,
                        t_slice,
                        inner,
                        start,
                        tmsg,
                        lapsec,
                        punit,
                        p_ch.take(chunk_idx),
                        h_ch.take(chunk_idx),
                        i_ch.take(chunk_idx),
                        l_ch.take(chunk_idx),
                        s_ch.take(chunk_idx),
                        scratch,
                    );
                },
            );
        }
    } else {
        let mut scratch = TropopauseScratch::with_capacity(nlev);
        for o_idx in 0..outer {
            let off = o_idx * inner;
            let end = off + inner;
            let t_slice = &tfull_c[o_idx * t_plane..(o_idx + 1) * t_plane];
            eval_f_order_range(
                &prep,
                t_slice,
                inner,
                0,
                tmsg,
                lapsec,
                punit,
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
        let p = vec![
            10.0, 20.0, 50.0, 100.0, 150.0, 200.0, 250.0, 300.0, 400.0, 500.0, 700.0, 850.0, 1000.0,
        ];
        let t = vec![
            225.0, 218.0, 212.0, 205.0, 208.0, 216.0, 224.0, 232.0, 246.0, 258.0, 274.0, 282.0,
            289.0,
        ];
        (p, t)
    }

    #[test]
    fn test_fast_ln_accuracy() {
        for &x in &[
            0.005, 0.5, 0.999999, 1.0, 1.414, 1.415, 2.0, 195.3, 288.15, 340.7, 1013.25,
        ] {
            let got = fast_ln_pos_f64(x);
            let want = x.ln();
            let err = (got - want).abs() / want.abs().max(1.0);
            assert!(err < 1e-15, "fast_ln_pos_f64({x}) err={err}");
        }
        for &x in &[-10.0, -1.5, -0.346, 0.0, 0.346, 1.5, 10.0] {
            let got = fast_exp_f64(x);
            let want = x.exp();
            let err = (got - want).abs() / want.abs().max(1.0);
            assert!(err < 1e-15, "fast_exp_f64({x}) err={err}");
        }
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

        let t_steep: Vec<f64> = p_hpa
            .iter()
            .map(|&p| 288.15 * (p / 1000.0).powf(0.25))
            .collect();
        let res_none = tropopause_profile_1d(&p_hpa, &t_steep, -999.0, 2.0, 0).unwrap();
        assert!(!res_none.success);
        assert_eq!(res_none.itrop, -999);
    }

    #[test]
    fn test_std_atm_layers_and_bounds() {
        assert!((std_atm_p2z_fast(1013.25) - 0.0).abs() < 1e-9);
        assert!((std_atm_p2z_fast(226.32064) - 11_000.0).abs() < 1e-3);
        assert!((std_atm_p2z_fast(54.748887) - 20_000.0).abs() < 1e-2);
        assert_eq!(std_atm_p2z_fast(1500.0), -999.0);
        assert_eq!(std_atm_p2z_fast(0.001), -999.0);
    }

    #[test]
    fn test_grid_2d_3d_4d_parallel_parity() {
        let (p, t1) = standard_profile();
        let nlev = p.len();
        let ref_res = tropopause_profile_1d(&p, &t1, -999.0, 2.0, 0).unwrap();

        let nlat = 40;
        let nlon = 50;
        let ntime = 2;
        let nspatial = nlat * nlon;

        let mut t4 = vec![0.0; nspatial * nlev * ntime];
        for t_idx in 0..ntime {
            for (k, &t1_val) in t1.iter().enumerate() {
                for j in 0..nlon {
                    for i in 0..nlat {
                        let idx = i + j * nlat;
                        let off = t_idx * nspatial * nlev + k * nspatial + idx;
                        t4[off] = if idx % 7 == 0 && k == 3 {
                            -999.0
                        } else {
                            t1_val
                        };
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
            nlat, nlon, nlev, ntime, &p, &t4, -999.0, 2.0, 0, &mut p4, &mut h4, &mut i4, &mut l4,
            &mut s4,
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
                assert!((p3[idx] - ref_res.ptrop_hpa).abs() < 1e-13);
                assert!((h3[idx] - ref_res.htrop_m).abs() < 1e-12);
                assert_eq!(i3[idx], ref_res.itrop);
                assert!((l3[idx] - ref_res.lapse_rate).abs() < 1e-14);
            }
        }
    }

    #[test]
    fn test_tropopause_grid_c_order_arbitrary_axis_f32_f64() {
        let (p, t1) = standard_profile();
        let nlev = p.len();
        let ref_res = tropopause_profile_1d(&p, &t1, -999.0, 2.0, 0).unwrap();

        // Test (outer=2, nlev=13, inner=30*40) -> C-order (time, lev, lat, lon)
        let outer = 2usize;
        let inner = 1200usize;
        let mut t_f64 = vec![0.0_f64; outer * nlev * inner];
        let mut t_f32 = vec![0.0_f32; outer * nlev * inner];
        for o in 0..outer {
            for (k, &t1_val) in t1.iter().enumerate() {
                for j in 0..inner {
                    let off = (o * nlev + k) * inner + j;
                    let v = if j % 9 == 0 && k == 2 { -999.0 } else { t1_val };
                    t_f64[off] = v;
                    t_f32[off] = v as f32;
                }
            }
        }
        let n_out = outer * inner;
        let mut p64 = vec![MaybeUninit::uninit(); n_out];
        let mut h64 = vec![MaybeUninit::uninit(); n_out];
        let mut i64 = vec![MaybeUninit::uninit(); n_out];
        let mut l64 = vec![MaybeUninit::uninit(); n_out];
        let mut s64 = vec![MaybeUninit::uninit(); n_out];
        tropopause_grid_c_order_uninit(
            outer, nlev, inner, &p, &t_f64, -999.0, 2.0, 0, &mut p64, &mut h64, &mut i64, &mut l64,
            &mut s64,
        )
        .unwrap();

        let mut p32 = vec![MaybeUninit::uninit(); n_out];
        let mut h32 = vec![MaybeUninit::uninit(); n_out];
        let mut i32_o = vec![MaybeUninit::uninit(); n_out];
        let mut l32 = vec![MaybeUninit::uninit(); n_out];
        let mut s32 = vec![MaybeUninit::uninit(); n_out];
        tropopause_grid_c_order_uninit(
            outer, nlev, inner, &p, &t_f32, -999.0, 2.0, 0, &mut p32, &mut h32, &mut i32_o,
            &mut l32, &mut s32,
        )
        .unwrap();

        for idx in 0..n_out {
            let j = idx % inner;
            // SAFETY: `tropopause_grid_c_order_uninit` initialized all `n_out` output elements.
            unsafe {
                if j.is_multiple_of(9) {
                    assert!(!s64[idx].assume_init());
                    assert!(!s32[idx].assume_init());
                    assert_eq!(i64[idx].assume_init(), -999);
                } else {
                    assert!(s64[idx].assume_init());
                    assert!(s32[idx].assume_init());
                    assert!((p64[idx].assume_init() - ref_res.ptrop_hpa).abs() < 1e-13);
                    assert!((p32[idx].assume_init() - ref_res.ptrop_hpa).abs() < 1e-4);
                    assert!((h64[idx].assume_init() - ref_res.htrop_m).abs() < 1e-12);
                    assert_eq!(i64[idx].assume_init(), ref_res.itrop);
                }
            }
        }

        // Test inner == 1 (lev_axis = -1)
        let outer2 = 12usize;
        let mut t_last = vec![0.0_f32; outer2 * nlev];
        for o in 0..outer2 {
            for k in 0..nlev {
                t_last[o * nlev + k] = t1[k] as f32;
            }
        }
        let mut p_last = vec![MaybeUninit::uninit(); outer2];
        let mut h_last = vec![MaybeUninit::uninit(); outer2];
        let mut i_last = vec![MaybeUninit::uninit(); outer2];
        let mut l_last = vec![MaybeUninit::uninit(); outer2];
        let mut s_last = vec![MaybeUninit::uninit(); outer2];
        tropopause_grid_c_order_uninit(
            outer2,
            nlev,
            1,
            &p,
            &t_last,
            -999.0,
            2.0,
            0,
            &mut p_last,
            &mut h_last,
            &mut i_last,
            &mut l_last,
            &mut s_last,
        )
        .unwrap();
        for o in 0..outer2 {
            // SAFETY: `tropopause_grid_c_order_uninit` initialized all `outer2` output elements.
            unsafe {
                assert!(s_last[o].assume_init());
                assert!((p_last[o].assume_init() - ref_res.ptrop_hpa).abs() < 1e-4);
            }
        }
    }
}
