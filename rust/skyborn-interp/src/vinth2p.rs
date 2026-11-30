//! Pure-Rust hybrid-sigma, pressure, and sigma-to-hybrid vertical interpolation
//! and hydrostatic diagnostic kernels.
//!
//! Provides:
//! 1. Exact-parity kernels for all 14 legacy `vinth2p_kernels` entry points
//!    (2D column-major F-order and flat C-order `f64` buffers).
//! 2. General-purpose, zero-transpose, `rayon`-parallel N-dimensional kernels
//!    supporting native `f32` and `f64` I/O computed in internal `f64` precision:
//!    - [`delta_pressure_hybrid_nd`]
//!    - [`geopotential_height_hybrid_nd`]
//!    - [`hybrid_hydrostatic_nd`]
//!    - [`interp_hybrid_to_pressure_nd`]
//!    - [`interp_hybrid_to_pressure_reduce_nd`]

use std::mem::MaybeUninit;

use rayon::prelude::*;
use skyborn_core::{BackendFloat, PAR_WORK_THRESHOLD};

// Legacy vinth2p extrapolation constants (matching vinth2p_kernels.f90).
const RD_VINTH: f64 = 287.04;
const GINV_VINTH: f64 = 1.0 / 9.80616;
const ALPHA_VINTH: f64 = 0.0065 * RD_VINTH * GINV_VINTH;

// ERA5 / IFS hypsometric geopotential constants (matching vinth2p_kernels.f90).
const RD_GEO: f64 = 287.06;
const TV_Q_COEFF: f64 = 0.609133;

/// Default standard gravitational acceleration (`m s^-2`).
pub const DEFAULT_GRAVITY: f64 = 9.80665;

/// Read-only floating-point slice supporting both `f32` and `f64` without copying.
#[derive(Clone, Copy)]
pub enum FloatSlice<'a> {
    /// 32-bit floating-point slice.
    F32(&'a [f32]),
    /// 64-bit floating-point slice.
    F64(&'a [f64]),
}

impl<'a> FloatSlice<'a> {
    /// Number of elements in the slice.
    #[inline(always)]
    pub fn len(self) -> usize {
        match self {
            Self::F32(s) => s.len(),
            Self::F64(s) => s.len(),
        }
    }

    /// Return `true` if the slice has length 0.
    #[inline(always)]
    pub fn is_empty(self) -> bool {
        self.len() == 0
    }

    /// Read element `idx` promoted to `f64`.
    #[inline(always)]
    pub fn get_f64(self, idx: usize) -> f64 {
        match self {
            Self::F32(s) => s[idx] as f64,
            Self::F64(s) => s[idx],
        }
    }
}

/// Reduction operator supported by [`interp_hybrid_to_pressure_reduce_nd`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReductionKind {
    /// NaN-skipping sum along `reduce_axis` (`count == 0` yields missing/`NaN`).
    Sum,
    /// NaN-skipping arithmetic mean along `reduce_axis` (`count == 0` yields missing/`NaN`).
    Mean,
}

impl ReductionKind {
    /// Parse `"sum"` or `"mean"` (case-insensitive).
    pub fn parse(name: &str) -> Result<Self, String> {
        if name.eq_ignore_ascii_case("sum") {
            Ok(Self::Sum)
        } else if name.eq_ignore_ascii_case("mean") {
            Ok(Self::Mean)
        } else {
            Err(format!(
                "unsupported reduction '{name}', expected 'sum' or 'mean'"
            ))
        }
    }
}

#[inline(always)]
fn double_log_pressure(pressure_mb: f64) -> f64 {
    (pressure_mb + 2.72).ln().ln()
}

#[inline(always)]
fn levels_ascending(plevi: &[f64]) -> bool {
    plevi[0] <= plevi[plevi.len() - 1]
}

#[inline(always)]
fn lowest_model_level_index(plevi: &[f64], is_ascending: bool) -> usize {
    if is_ascending {
        plevi.len() - 1
    } else {
        0
    }
}

#[inline(always)]
fn lowest_bracketing_level_index(plevi: &[f64], is_ascending: bool) -> usize {
    if is_ascending {
        plevi.len() - 2
    } else {
        0
    }
}

#[inline]
fn locate_bracketing_level_ordered(plev_out: f64, plevi: &[f64], is_ascending: bool) -> Option<usize> {
    let nlev = plevi.len();
    if nlev < 2 {
        return None;
    }
    if is_ascending {
        if plev_out <= plevi[0] {
            return Some(0);
        }
        if plev_out >= plevi[nlev - 2] {
            return Some(nlev - 2);
        }
        let mut low = 0usize;
        let mut high = nlev - 2;
        while low < high {
            let mid = low + (high - low) / 2;
            if plev_out <= plevi[mid + 1] {
                high = mid;
            } else {
                low = mid + 1;
            }
        }
        Some(low)
    } else {
        if plev_out >= plevi[0] {
            return Some(0);
        }
        if plev_out <= plevi[nlev - 2] {
            return Some(nlev - 2);
        }
        let mut low = 0usize;
        let mut high = nlev - 2;
        while low < high {
            let mid = low + (high - low) / 2;
            if plev_out >= plevi[mid + 1] {
                high = mid;
            } else {
                low = mid + 1;
            }
        }
        Some(low)
    }
}

#[inline(always)]
fn interpolate_linear(lower: f64, upper: f64, p_out: f64, p_lower: f64, p_upper: f64) -> f64 {
    lower + (upper - lower) * (p_out - p_lower) / (p_upper - p_lower)
}

#[inline(always)]
fn interpolate_log(lower: f64, upper: f64, p_out: f64, p_lower: f64, p_upper: f64) -> f64 {
    lower + (upper - lower) * (p_out / p_lower).ln() / (p_upper / p_lower).ln()
}

#[inline(always)]
fn interpolate_loglog_precomputed(
    lower: f64,
    upper: f64,
    p_out_ll: f64,
    p_lower_ll: f64,
    denom_ll: f64,
) -> f64 {
    lower + (upper - lower) * (p_out_ll - p_lower_ll) / denom_ll
}

#[inline]
fn extrapolate_temperature(
    tbot: f64,
    plev_bottom: f64,
    plev_out: f64,
    psfc_mb: f64,
    phi_sfc: f64,
) -> f64 {
    let tstar = tbot * (1.0 + ALPHA_VINTH * ((psfc_mb / plev_bottom) - 1.0));
    let hgt = phi_sfc * GINV_VINTH;

    let alnp = if hgt < 2000.0 {
        ALPHA_VINTH * (plev_out / psfc_mb).ln()
    } else {
        let t0 = tstar + 0.0065 * hgt;
        let tplat = t0.min(298.0);
        let tprime0 = if hgt <= 2500.0 {
            0.002 * ((2500.0 - hgt) * t0 + (hgt - 2000.0) * tplat)
        } else {
            tplat
        };
        if tprime0 < tstar {
            0.0
        } else {
            RD_VINTH * (tprime0 - tstar) / phi_sfc * (plev_out / psfc_mb).ln()
        }
    };

    tstar * (1.0 + alnp + 0.5 * alnp * alnp + (1.0 / 6.0) * alnp * alnp * alnp)
}

#[inline]
fn extrapolate_geopotential(
    tbot: f64,
    plev_bottom: f64,
    plev_out: f64,
    psfc_mb: f64,
    phi_sfc: f64,
) -> f64 {
    let hgt = phi_sfc * GINV_VINTH;
    let mut tstar = tbot * (1.0 + ALPHA_VINTH * ((psfc_mb / plev_bottom) - 1.0));
    let t0 = tstar + 0.0065 * hgt;

    let alph = if tstar <= 290.5 && t0 > 290.5 {
        RD_VINTH / phi_sfc * (290.5 - tstar)
    } else if tstar > 290.5 && t0 > 290.5 {
        tstar = 0.5 * (290.5 + tstar);
        0.0
    } else {
        ALPHA_VINTH
    };

    if tstar < 255.0 {
        tstar = 0.5 * (tstar + 255.0);
    }

    let ln_ratio = (plev_out / psfc_mb).ln();
    let alnp = alph * ln_ratio;
    hgt - RD_VINTH * tstar * GINV_VINTH * ln_ratio * (1.0 + 0.5 * alnp + (1.0 / 6.0) * alnp * alnp)
}

trait ColumnSource {
    fn len(&self) -> usize;
    fn get_f64(&self, k: usize) -> f64;
}

impl<T: BackendFloat> ColumnSource for &[T] {
    #[inline(always)]
    fn len(&self) -> usize {
        <[T]>::len(self)
    }

    #[inline(always)]
    fn get_f64(&self, k: usize) -> f64 {
        self[k].to_f64()
    }
}

struct StridedCol<'a, T> {
    slice: &'a [T],
    base: usize,
    stride: usize,
    len: usize,
}

impl<'a, T: BackendFloat> ColumnSource for StridedCol<'a, T> {
    #[inline(always)]
    fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    fn get_f64(&self, k: usize) -> f64 {
        self.slice[self.base + k * self.stride].to_f64()
    }
}

trait ColumnSink {
    fn set_f64(&mut self, k: usize, val: f64);
    fn set_missing(&mut self, k: usize, missing_val: f64);
    fn fill_missing(&mut self, nlevo: usize, missing_val: f64);
}

impl<T: BackendFloat> ColumnSink for &mut [T] {
    #[inline(always)]
    fn set_f64(&mut self, k: usize, val: f64) {
        self[k] = T::from_f64(val);
    }

    #[inline(always)]
    fn set_missing(&mut self, k: usize, missing_val: f64) {
        self[k] = T::from_f64(missing_val);
    }

    #[inline(always)]
    fn fill_missing(&mut self, nlevo: usize, missing_val: f64) {
        let fill = T::from_f64(missing_val);
        self[..nlevo].fill(fill);
    }
}

struct StridedSink<'a, T> {
    slice: &'a mut [T],
    base: usize,
    stride: usize,
}

impl<'a, T: BackendFloat> ColumnSink for StridedSink<'a, T> {
    #[inline(always)]
    fn set_f64(&mut self, k: usize, val: f64) {
        self.slice[self.base + k * self.stride] = T::from_f64(val);
    }

    #[inline(always)]
    fn set_missing(&mut self, k: usize, missing_val: f64) {
        self.slice[self.base + k * self.stride] = T::from_f64(missing_val);
    }

    #[inline(always)]
    fn fill_missing(&mut self, nlevo: usize, missing_val: f64) {
        let fill = T::from_f64(missing_val);
        let mut idx = self.base;
        for _ in 0..nlevo {
            self.slice[idx] = fill;
            idx += self.stride;
        }
    }
}

/// Wrapper allowing parallel disjoint writes across `(outer, inner)` tiles.
struct DisjointMutPtr<T>(*mut T);

// SAFETY: Callers partition `(outer, inner)` column indices disjointly across tasks, and
// `(outer, k, inner) -> outer * (nlev * ninner) + k * ninner + inner` is injective.
unsafe impl<T: Send> Send for DisjointMutPtr<T> {}
// SAFETY: Same disjoint-index invariant as `Send`.
unsafe impl<T: Send> Sync for DisjointMutPtr<T> {}

impl<T> Copy for DisjointMutPtr<T> {}
impl<T> Clone for DisjointMutPtr<T> {
    fn clone(&self) -> Self {
        *self
    }
}

struct DisjointStridedSink<T> {
    ptr: DisjointMutPtr<T>,
    base: usize,
    stride: usize,
}

impl<T: BackendFloat> ColumnSink for DisjointStridedSink<T> {
    #[inline(always)]
    fn set_f64(&mut self, k: usize, val: f64) {
        // SAFETY: `(base, k, stride)` belongs exclusively to the current task's `(outer, inner)` pair.
        unsafe {
            *self.ptr.0.add(self.base + k * self.stride) = T::from_f64(val);
        }
    }

    #[inline(always)]
    fn set_missing(&mut self, k: usize, missing_val: f64) {
        // SAFETY: Same disjoint `(outer, inner)` ownership invariant.
        unsafe {
            *self.ptr.0.add(self.base + k * self.stride) = T::from_f64(missing_val);
        }
    }

    #[inline(always)]
    fn fill_missing(&mut self, nlevo: usize, missing_val: f64) {
        let fill = T::from_f64(missing_val);
        let mut idx = self.base;
        for _ in 0..nlevo {
            // SAFETY: Same disjoint `(outer, inner)` ownership invariant.
            unsafe {
                *self.ptr.0.add(idx) = fill;
            }
            idx += self.stride;
        }
    }
}

struct ReduceSink<'a> {
    sum: &'a mut [f64],
    count: &'a mut [usize],
    spvl: Option<f64>,
}

impl<'a> ColumnSink for ReduceSink<'a> {
    #[inline(always)]
    fn set_f64(&mut self, k: usize, val: f64) {
        if !val.is_nan()
            && match self.spvl {
                Some(s) if !s.is_nan() => val != s,
                _ => true,
            }
        {
            self.sum[k] += val;
            self.count[k] += 1;
        }
    }

    #[inline(always)]
    fn set_missing(&mut self, _k: usize, _missing_val: f64) {}

    #[inline(always)]
    fn fill_missing(&mut self, _nlevo: usize, _missing_val: f64) {}
}

struct ColScratch {
    plevi: Vec<f64>,
    plevi_ll: Vec<f64>,
}

impl ColScratch {
    fn new(nlevi: usize, need_loglog: bool) -> Self {
        Self {
            plevi: vec![0.0; nlevi],
            plevi_ll: if need_loglog {
                vec![0.0; nlevi]
            } else {
                Vec::new()
            },
        }
    }
}

#[derive(Clone, Copy)]
enum MissingRule {
    /// Legacy exact sentinel check (`ps == spvl`).
    ExactSpvl(f64),
    /// Modern ND rule: `None` -> `!ps.is_finite()`, output `NaN`; `Some(s)` -> `!ps.is_finite() || ps == s`, output `s`.
    OptionalSpvl(Option<f64>),
}

impl MissingRule {
    #[inline(always)]
    fn missing_value(self) -> f64 {
        match self {
            Self::ExactSpvl(s) => s,
            Self::OptionalSpvl(Some(s)) => s,
            Self::OptionalSpvl(None) => f64::NAN,
        }
    }

    #[inline(always)]
    fn ps_is_missing(self, ps: f64) -> bool {
        match self {
            Self::ExactSpvl(s) => ps == s,
            Self::OptionalSpvl(None) => !ps.is_finite(),
            Self::OptionalSpvl(Some(s)) => !ps.is_finite() || (!s.is_nan() && ps == s),
        }
    }
}

#[derive(Clone, Copy)]
struct EcmwfParams {
    varflg: i32,
    tbot: f64,
    phis: f64,
}

#[allow(clippy::too_many_arguments)]
fn interp_hybrid_column<S: ColumnSource, D: ColumnSink>(
    src: &S,
    sink: &mut D,
    scaled_a_mb: &[f64],
    hbcofb: &[f64],
    plevo_mb: &[f64],
    plevo_ll: &[f64],
    intyp: i32,
    psfc: f64,
    missing_rule: MissingRule,
    kxtrp: bool,
    ecmwf: Option<EcmwfParams>,
    scratch: &mut ColScratch,
) {
    let nlevo = plevo_mb.len();
    if nlevo == 0 {
        return;
    }
    let missing_val = missing_rule.missing_value();
    let nlevi = src.len();
    if missing_rule.ps_is_missing(psfc) || nlevi < 2 || !(1..=3).contains(&intyp) {
        sink.fill_missing(nlevo, missing_val);
        return;
    }

    let psfc_mb = psfc * 0.01;
    let plevi = &mut scratch.plevi[..nlevi];
    for k in 0..nlevi {
        plevi[k] = scaled_a_mb[k] + hbcofb[k] * psfc_mb;
    }

    let is_ascending = levels_ascending(plevi);
    let bottom_idx = lowest_model_level_index(plevi, is_ascending);
    let bottom_pair_idx = lowest_bracketing_level_index(plevi, is_ascending);
    let bottom_pressure = plevi[bottom_idx];

    if intyp == 3 {
        let plevi_ll = &mut scratch.plevi_ll[..nlevi];
        for k in 0..nlevi {
            plevi_ll[k] = double_log_pressure(plevi[k]);
        }
    }

    for k in 0..nlevo {
        let p_out = plevo_mb[k];
        if p_out > bottom_pressure {
            if !kxtrp {
                sink.set_missing(k, missing_val);
                continue;
            }
            if let Some(ep) = ecmwf {
                let val = match ep.varflg {
                    1 => extrapolate_temperature(
                        src.get_f64(bottom_idx),
                        bottom_pressure,
                        p_out,
                        psfc_mb,
                        ep.phis,
                    ),
                    -1 => extrapolate_geopotential(
                        ep.tbot,
                        bottom_pressure,
                        p_out,
                        psfc_mb,
                        ep.phis,
                    ),
                    _ => src.get_f64(bottom_idx),
                };
                sink.set_f64(k, val);
                continue;
            }
            let kp = bottom_pair_idx;
            let d_lo = src.get_f64(kp);
            let d_hi = src.get_f64(kp + 1);
            let val = match intyp {
                1 => interpolate_linear(d_lo, d_hi, p_out, plevi[kp], plevi[kp + 1]),
                2 => interpolate_log(d_lo, d_hi, p_out, plevi[kp], plevi[kp + 1]),
                3 => {
                    let ll = &scratch.plevi_ll;
                    interpolate_loglog_precomputed(
                        d_lo,
                        d_hi,
                        plevo_ll[k],
                        ll[kp],
                        ll[kp + 1] - ll[kp],
                    )
                }
                _ => unreachable!(),
            };
            sink.set_f64(k, val);
        } else {
            let Some(kp) = locate_bracketing_level_ordered(p_out, plevi, is_ascending) else {
                sink.set_missing(k, missing_val);
                continue;
            };
            let d_lo = src.get_f64(kp);
            let d_hi = src.get_f64(kp + 1);
            let val = match intyp {
                1 => interpolate_linear(d_lo, d_hi, p_out, plevi[kp], plevi[kp + 1]),
                2 => interpolate_log(d_lo, d_hi, p_out, plevi[kp], plevi[kp + 1]),
                3 => {
                    let ll = &scratch.plevi_ll;
                    interpolate_loglog_precomputed(
                        d_lo,
                        d_hi,
                        plevo_ll[k],
                        ll[kp],
                        ll[kp + 1] - ll[kp],
                    )
                }
                _ => unreachable!(),
            };
            sink.set_f64(k, val);
        }
    }
}

#[inline(always)]
fn geopotential_column_core<S: ColumnSource, D: ColumnSink>(
    t_col: &S,
    q_col: &S,
    out_col: &mut D,
    psfc: f64,
    phis: f64,
    scaled_a: &[f64],
    hybi: &[f64],
    return_geopotential: bool,
    gravity: f64,
) {
    let nlev = t_col.len();
    let mut p_lower = scaled_a[nlev] + hybi[nlev] * psfc;
    let mut phi_half = phis;

    for k in (0..nlev).rev() {
        let p_upper = scaled_a[k] + hybi[k] * psfc;
        let (dlog_p, alpha_full) = if k == 0 && p_upper <= 0.0 {
            ((p_lower / 0.1).ln(), 2.0_f64.ln())
        } else {
            let dlp = (p_lower / p_upper).ln();
            let af = 1.0 - (p_upper / (p_lower - p_upper)) * dlp;
            (dlp, af)
        };
        let tv_level = RD_GEO * t_col.get_f64(k) * (1.0 + TV_Q_COEFF * q_col.get_f64(k));
        let phi_full = phi_half + tv_level * alpha_full;
        let out_val = if return_geopotential {
            phi_full
        } else {
            phi_full / gravity
        };
        out_col.set_f64(k, out_val);
        phi_half += tv_level * dlog_p;
        p_lower = p_upper;
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn hydrostatic_column_core<S: ColumnSource, D: ColumnSink>(
    t_col: &S,
    q_col: &S,
    dp_col: &mut D,
    z_col: &mut D,
    psfc: f64,
    phis: f64,
    scaled_a: &[f64],
    hybi: &[f64],
    p0_delta_a: &[f64],
    delta_b: &[f64],
    return_geopotential: bool,
    gravity: f64,
) {
    let nlev = t_col.len();
    let mut p_lower = scaled_a[nlev] + hybi[nlev] * psfc;
    let mut phi_half = phis;

    for k in (0..nlev).rev() {
        let p_upper = scaled_a[k] + hybi[k] * psfc;
        let (dlog_p, alpha_full) = if k == 0 && p_upper <= 0.0 {
            ((p_lower / 0.1).ln(), 2.0_f64.ln())
        } else {
            let dlp = (p_lower / p_upper).ln();
            let af = 1.0 - (p_upper / (p_lower - p_upper)) * dlp;
            (dlp, af)
        };
        let tv_level = RD_GEO * t_col.get_f64(k) * (1.0 + TV_Q_COEFF * q_col.get_f64(k));
        let phi_full = phi_half + tv_level * alpha_full;
        let z_val = if return_geopotential {
            phi_full
        } else {
            phi_full / gravity
        };
        dp_col.set_f64(k, (p0_delta_a[k] + delta_b[k] * psfc).abs());
        z_col.set_f64(k, z_val);
        phi_half += tv_level * dlog_p;
        p_lower = p_upper;
    }
}

fn prepare_hybrid_pressure_vectors(
    hbcofa: &[f64],
    hbcofb: &[f64],
    p0: f64,
    plevo: &[f64],
    intyp: i32,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>), String> {
    if hbcofa.len() != hbcofb.len() {
        return Err("hbcofa and hbcofb must have the same length".to_string());
    }
    let p0_mb = p0 * 0.01;
    let scaled_a_mb: Vec<f64> = hbcofa.iter().map(|&a| a * p0_mb).collect();
    let plevo_mb: Vec<f64> = plevo.iter().map(|&p| p * 0.01).collect();
    let plevo_ll = if intyp == 3 {
        plevo_mb.iter().map(|&p| double_log_pressure(p)).collect()
    } else {
        Vec::new()
    };
    Ok((scaled_a_mb, plevo_mb, plevo_ll))
}

// ============================================================================
// Legacy 14 Kernel Implementations (exact parity with vinth2p_kernels.f90)
// ============================================================================

/// Interpolate hybrid model levels to pressure levels (2D Fortran column-major `(nlevi, ncol)` -> `(nlevo, ncol)`).
#[allow(clippy::too_many_arguments)]
pub fn vinth2p_nodes_pa(
    dati: &[f64],
    dato: &mut [f64],
    hbcofa: &[f64],
    hbcofb: &[f64],
    p0: f64,
    plevo: &[f64],
    intyp: i32,
    psfc: &[f64],
    spvl: f64,
    kxtrp: i32,
    nlevi: usize,
    ncol: usize,
) -> Result<(), String> {
    let nlevo = plevo.len();
    if hbcofa.len() != nlevi
        || hbcofb.len() != nlevi
        || psfc.len() != ncol
        || dati.len() != nlevi * ncol
        || dato.len() != nlevo * ncol
    {
        return Err("vinth2p_nodes_pa input shapes are inconsistent".to_string());
    }
    if ncol == 0 || nlevo == 0 {
        return Ok(());
    }
    if nlevi < 2 || !(1..=3).contains(&intyp) {
        dato.fill(spvl);
        return Ok(());
    }
    let (scaled_a_mb, plevo_mb, plevo_ll) =
        prepare_hybrid_pressure_vectors(hbcofa, hbcofb, p0, plevo, intyp)?;
    let kx = kxtrp != 0;
    let rule = MissingRule::ExactSpvl(spvl);

    if ncol >= 2 && ncol * nlevo.max(nlevi) >= PAR_WORK_THRESHOLD {
        dati.par_chunks(nlevi)
            .zip(dato.par_chunks_mut(nlevo))
            .zip(psfc.par_iter())
            .for_each_init(
                || ColScratch::new(nlevi, intyp == 3),
                |scratch, ((col_in, mut col_out), &ps)| {
                    let src = col_in;
                    interp_hybrid_column(
                        &src,
                        &mut col_out,
                        &scaled_a_mb,
                        hbcofb,
                        &plevo_mb,
                        &plevo_ll,
                        intyp,
                        ps,
                        rule,
                        kx,
                        None,
                        scratch,
                    );
                },
            );
    } else {
        let mut scratch = ColScratch::new(nlevi, intyp == 3);
        for j in 0..ncol {
            let src = &dati[j * nlevi..(j + 1) * nlevi];
            let mut col_out = &mut dato[j * nlevo..(j + 1) * nlevo];
            interp_hybrid_column(
                &src,
                &mut col_out,
                &scaled_a_mb,
                hbcofb,
                &plevo_mb,
                &plevo_ll,
                intyp,
                psfc[j],
                rule,
                kx,
                None,
                &mut scratch,
            );
        }
    }
    Ok(())
}

/// Interpolate hybrid model levels to pressure levels with ECMWF below-ground extrapolation
/// (2D Fortran column-major `(nlevi, ncol)` -> `(nlevo, ncol)`).
#[allow(clippy::too_many_arguments)]
pub fn vinth2p_ecmwf_nodes_pa(
    dati: &[f64],
    dato: &mut [f64],
    hbcofa: &[f64],
    hbcofb: &[f64],
    p0: f64,
    plevo: &[f64],
    intyp: i32,
    psfc: &[f64],
    spvl: f64,
    kxtrp: i32,
    varflg: i32,
    tbot: &[f64],
    phis: &[f64],
    nlevi: usize,
    ncol: usize,
) -> Result<(), String> {
    let nlevo = plevo.len();
    if hbcofa.len() != nlevi
        || hbcofb.len() != nlevi
        || psfc.len() != ncol
        || tbot.len() != ncol
        || phis.len() != ncol
        || dati.len() != nlevi * ncol
        || dato.len() != nlevo * ncol
    {
        return Err("vinth2p_ecmwf_nodes_pa input shapes are inconsistent".to_string());
    }
    if ncol == 0 || nlevo == 0 {
        return Ok(());
    }
    if nlevi < 2 || !(1..=3).contains(&intyp) {
        dato.fill(spvl);
        return Ok(());
    }
    let (scaled_a_mb, plevo_mb, plevo_ll) =
        prepare_hybrid_pressure_vectors(hbcofa, hbcofb, p0, plevo, intyp)?;
    let kx = kxtrp != 0;
    let rule = MissingRule::ExactSpvl(spvl);

    if ncol >= 2 && ncol * nlevo.max(nlevi) >= PAR_WORK_THRESHOLD {
        dati.par_chunks(nlevi)
            .zip(dato.par_chunks_mut(nlevo))
            .zip(psfc.par_iter())
            .zip(tbot.par_iter())
            .zip(phis.par_iter())
            .for_each_init(
                || ColScratch::new(nlevi, intyp == 3),
                |scratch, ((((col_in, mut col_out), &ps), &tb), &ph)| {
                    let src = col_in;
                    interp_hybrid_column(
                        &src,
                        &mut col_out,
                        &scaled_a_mb,
                        hbcofb,
                        &plevo_mb,
                        &plevo_ll,
                        intyp,
                        ps,
                        rule,
                        kx,
                        Some(EcmwfParams {
                            varflg,
                            tbot: tb,
                            phis: ph,
                        }),
                        scratch,
                    );
                },
            );
    } else {
        let mut scratch = ColScratch::new(nlevi, intyp == 3);
        for j in 0..ncol {
            let src = &dati[j * nlevi..(j + 1) * nlevi];
            let mut col_out = &mut dato[j * nlevo..(j + 1) * nlevo];
            interp_hybrid_column(
                &src,
                &mut col_out,
                &scaled_a_mb,
                hbcofb,
                &plevo_mb,
                &plevo_ll,
                intyp,
                psfc[j],
                rule,
                kx,
                Some(EcmwfParams {
                    varflg,
                    tbot: tbot[j],
                    phis: phis[j],
                }),
                &mut scratch,
            );
        }
    }
    Ok(())
}

trait F64OutSlot: Send {
    fn put(&mut self, val: f64);
}

impl F64OutSlot for f64 {
    #[inline(always)]
    fn put(&mut self, val: f64) {
        *self = val;
    }
}

impl F64OutSlot for MaybeUninit<f64> {
    #[inline(always)]
    fn put(&mut self, val: f64) {
        self.write(val);
    }
}

#[allow(clippy::too_many_arguments)]
fn delta_pressure_hybrid_pa_impl<S: F64OutSlot>(
    psfc: &[f64],
    dph: &mut [S],
    hbcofa: &[f64],
    hbcofb: &[f64],
    p0: f64,
    ncol: usize,
    nlev: usize,
    nlevo: usize,
) -> Result<(), String> {
    if nlev == 0 || nlevo != nlev - 1 {
        return Err("delta_pressure_hybrid requires nlev >= 1 and nlevo == nlev - 1".to_string());
    }
    if psfc.len() != ncol
        || hbcofa.len() != nlev
        || hbcofb.len() != nlev
        || dph.len() != nlevo * ncol
    {
        return Err("delta_pressure_hybrid input shapes are inconsistent".to_string());
    }
    if ncol == 0 || nlevo == 0 {
        return Ok(());
    }

    let p0_delta_a: Vec<f64> = (0..nlevo).map(|k| p0 * (hbcofa[k] - hbcofa[k + 1])).collect();
    let delta_b: Vec<f64> = (0..nlevo).map(|k| hbcofb[k] - hbcofb[k + 1]).collect();
    let cols_per_block = (32_768 / nlevo.max(1)).clamp(16, 512);

    let write_block = |(block_out, ps_chunk): (&mut [S], &[f64])| {
        for (col_out, &ps) in block_out.chunks_exact_mut(nlevo).zip(ps_chunk.iter()) {
            for ((dst, &da), &db) in col_out
                .iter_mut()
                .zip(p0_delta_a.iter())
                .zip(delta_b.iter())
            {
                dst.put((da + db * ps).abs());
            }
        }
    };

    if ncol >= 2 && ncol * nlevo >= PAR_WORK_THRESHOLD {
        dph.par_chunks_mut(cols_per_block * nlevo)
            .zip(psfc.par_chunks(cols_per_block))
            .for_each(write_block);
    } else {
        for pair in dph
            .chunks_mut(cols_per_block * nlevo)
            .zip(psfc.chunks(cols_per_block))
        {
            write_block(pair);
        }
    }
    Ok(())
}

/// Compute hybrid pressure layer thickness `(nlevo, ncol)` in Fortran column-major order.
#[allow(clippy::too_many_arguments)]
pub fn delta_pressure_hybrid_pa(
    psfc: &[f64],
    dph: &mut [f64],
    hbcofa: &[f64],
    hbcofb: &[f64],
    p0: f64,
    ncol: usize,
    nlev: usize,
    nlevo: usize,
) -> Result<(), String> {
    delta_pressure_hybrid_pa_impl(psfc, dph, hbcofa, hbcofb, p0, ncol, nlev, nlevo)
}

/// Compute hybrid pressure layer thickness `(nlevo, ncol)` directly into uninitialized memory.
///
/// When `Ok(())` is returned, every element of `dph` has been initialized.
#[allow(clippy::too_many_arguments)]
pub fn delta_pressure_hybrid_pa_uninit(
    psfc: &[f64],
    dph: &mut [MaybeUninit<f64>],
    hbcofa: &[f64],
    hbcofb: &[f64],
    p0: f64,
    ncol: usize,
    nlev: usize,
    nlevo: usize,
) -> Result<(), String> {
    delta_pressure_hybrid_pa_impl(psfc, dph, hbcofa, hbcofb, p0, ncol, nlev, nlevo)
}

fn pressure_at_hybrid_levels_pa_impl<S: F64OutSlot>(
    psfc: &[f64],
    pressure: &mut [S],
    hbcofa: &[f64],
    hbcofb: &[f64],
    p0: f64,
    ncol: usize,
    nlev: usize,
) -> Result<(), String> {
    if psfc.len() != ncol
        || hbcofa.len() != nlev
        || hbcofb.len() != nlev
        || pressure.len() != nlev * ncol
    {
        return Err("pressure_at_hybrid_levels input shapes are inconsistent".to_string());
    }
    if ncol == 0 || nlev == 0 {
        return Ok(());
    }

    let scaled_a: Vec<f64> = hbcofa.iter().map(|&a| p0 * a).collect();
    let cols_per_block = (32_768 / nlev.max(1)).clamp(16, 512);

    let write_block = |(block_out, ps_chunk): (&mut [S], &[f64])| {
        for (col_out, &ps) in block_out.chunks_exact_mut(nlev).zip(ps_chunk.iter()) {
            for ((dst, &sa), &hb) in col_out
                .iter_mut()
                .zip(scaled_a.iter())
                .zip(hbcofb.iter())
            {
                dst.put(sa + hb * ps);
            }
        }
    };

    if ncol >= 2 && ncol * nlev >= PAR_WORK_THRESHOLD {
        pressure
            .par_chunks_mut(cols_per_block * nlev)
            .zip(psfc.par_chunks(cols_per_block))
            .for_each(write_block);
    } else {
        for pair in pressure
            .chunks_mut(cols_per_block * nlev)
            .zip(psfc.chunks(cols_per_block))
        {
            write_block(pair);
        }
    }
    Ok(())
}

/// Compute pressure at hybrid levels `(nlev, ncol)` in Fortran column-major order.
pub fn pressure_at_hybrid_levels_pa(
    psfc: &[f64],
    pressure: &mut [f64],
    hbcofa: &[f64],
    hbcofb: &[f64],
    p0: f64,
    ncol: usize,
    nlev: usize,
) -> Result<(), String> {
    pressure_at_hybrid_levels_pa_impl(psfc, pressure, hbcofa, hbcofb, p0, ncol, nlev)
}

/// Compute pressure at hybrid levels `(nlev, ncol)` directly into uninitialized memory.
///
/// When `Ok(())` is returned, every element of `pressure` has been initialized.
pub fn pressure_at_hybrid_levels_pa_uninit(
    psfc: &[f64],
    pressure: &mut [MaybeUninit<f64>],
    hbcofa: &[f64],
    hbcofb: &[f64],
    p0: f64,
    ncol: usize,
    nlev: usize,
) -> Result<(), String> {
    pressure_at_hybrid_levels_pa_impl(psfc, pressure, hbcofa, hbcofb, p0, ncol, nlev)
}

/// Compute geopotential height on hybrid levels in flat C-order `(nouter, nlev, ninner)`.
#[allow(clippy::too_many_arguments)]
pub fn geopotential_height_hybrid_corder_pa(
    temp_flat: &[f64],
    q_flat: &[f64],
    z3_flat: &mut [f64],
    psfc: &[f64],
    phis: &[f64],
    hyai: &[f64],
    hybi: &[f64],
    p0: f64,
    nouter: usize,
    nlev: usize,
    ninner: usize,
) -> Result<(), String> {
    if nlev == 0 {
        return Err("geopotential_height_hybrid_corder requires nlev >= 1".to_string());
    }
    let total = nouter * nlev * ninner;
    let cols = nouter * ninner;
    if temp_flat.len() != total
        || q_flat.len() != total
        || z3_flat.len() != total
        || psfc.len() != cols
        || phis.len() != cols
        || hyai.len() != nlev + 1
        || hybi.len() != nlev + 1
    {
        return Err("geopotential_height_hybrid_corder input shapes are inconsistent".to_string());
    }
    geopotential_height_hybrid_nd(
        temp_flat,
        q_flat,
        FloatSlice::F64(psfc),
        FloatSlice::F64(phis),
        hyai,
        hybi,
        p0,
        nouter,
        nlev,
        ninner,
        false,
        DEFAULT_GRAVITY,
        z3_flat,
    )
}

#[allow(clippy::too_many_arguments)]
fn sigma2hybrid_column<S: ColumnSource, D: ColumnSink>(
    src: &S,
    sink: &mut D,
    sigmai: &[f64],
    is_ascending: bool,
    sigmao_col: impl Fn(usize) -> f64,
    nlevo: usize,
    intyp: i32,
    spvl: f64,
) {
    let nlevi = sigmai.len();
    if nlevi < 2 || !(1..=3).contains(&intyp) {
        sink.fill_missing(nlevo, spvl);
        return;
    }

    for k in 0..nlevo {
        let sout = sigmao_col(k);
        if !sout.is_finite() {
            sink.set_missing(k, spvl);
            continue;
        }
        let out_of_bounds = if is_ascending {
            sout < sigmai[0] || sout > sigmai[nlevi - 1]
        } else {
            sout > sigmai[0] || sout < sigmai[nlevi - 1]
        };
        if out_of_bounds {
            sink.set_missing(k, spvl);
            continue;
        }
        let Some(kp) = locate_bracketing_level_ordered(sout, sigmai, is_ascending) else {
            sink.set_missing(k, spvl);
            continue;
        };
        if intyp == 2 && (sout <= 0.0 || sigmai[kp] <= 0.0 || sigmai[kp + 1] <= 0.0) {
            sink.set_missing(k, spvl);
            continue;
        }
        let d_lo = src.get_f64(kp);
        let d_hi = src.get_f64(kp + 1);
        let val = match intyp {
            1 => interpolate_linear(d_lo, d_hi, sout, sigmai[kp], sigmai[kp + 1]),
            2 => interpolate_log(d_lo, d_hi, sout, sigmai[kp], sigmai[kp + 1]),
            3 => interpolate_loglog_precomputed(
                d_lo,
                d_hi,
                double_log_pressure(sout),
                double_log_pressure(sigmai[kp]),
                double_log_pressure(sigmai[kp + 1]) - double_log_pressure(sigmai[kp]),
            ),
            _ => unreachable!(),
        };
        sink.set_f64(k, val);
    }
}

/// Interpolate from sigma coordinates to hybrid coordinates in 2D Fortran column-major order.
#[allow(clippy::too_many_arguments)]
pub fn sigma2hybrid_nodes(
    dati: &[f64],
    dato: &mut [f64],
    sigmai: &[f64],
    sigmao: &[f64],
    intyp: i32,
    spvl: f64,
    nlevi: usize,
    ncol: usize,
    nlevo: usize,
) -> Result<(), String> {
    if dati.len() != nlevi * ncol
        || dato.len() != nlevo * ncol
        || sigmai.len() != nlevi
        || sigmao.len() != nlevo * ncol
    {
        return Err("sigma2hybrid input shapes are inconsistent".to_string());
    }
    if ncol == 0 || nlevo == 0 {
        return Ok(());
    }
    if nlevi < 2 || !(1..=3).contains(&intyp) {
        dato.fill(spvl);
        return Ok(());
    }
    let is_ascending = levels_ascending(sigmai);

    if ncol >= 2 && ncol * nlevo.max(nlevi) >= PAR_WORK_THRESHOLD {
        dati.par_chunks(nlevi)
            .zip(dato.par_chunks_mut(nlevo))
            .zip(sigmao.par_chunks(nlevo))
            .for_each(|((col_in, mut col_out), sig_col)| {
                let src = col_in;
                sigma2hybrid_column(
                    &src,
                    &mut col_out,
                    sigmai,
                    is_ascending,
                    |k| sig_col[k],
                    nlevo,
                    intyp,
                    spvl,
                );
            });
    } else {
        for j in 0..ncol {
            let src = &dati[j * nlevi..(j + 1) * nlevi];
            let mut col_out = &mut dato[j * nlevo..(j + 1) * nlevo];
            let sig_col = &sigmao[j * nlevo..(j + 1) * nlevo];
            sigma2hybrid_column(
                &src,
                &mut col_out,
                sigmai,
                is_ascending,
                |k| sig_col[k],
                nlevo,
                intyp,
                spvl,
            );
        }
    }
    Ok(())
}

/// Interpolate from sigma coordinates to hybrid coordinates in flat C-order `(nouter, nlevi, ninner)`.
#[allow(clippy::too_many_arguments)]
pub fn sigma2hybrid_nodes_corder(
    dati_flat: &[f64],
    dato_flat: &mut [f64],
    sigmai: &[f64],
    hyam: &[f64],
    hybm: &[f64],
    p0: f64,
    psfc: &[f64],
    intyp: i32,
    spvl: f64,
    nouter: usize,
    nlevi: usize,
    ninner: usize,
    nlevo: usize,
) -> Result<(), String> {
    if dati_flat.len() != nouter * nlevi * ninner
        || dato_flat.len() != nouter * nlevo * ninner
        || sigmai.len() != nlevi
        || hyam.len() != nlevo
        || hybm.len() != nlevo
        || psfc.len() != nouter * ninner
    {
        return Err("sigma2hybrid_corder input shapes are inconsistent".to_string());
    }
    if nouter == 0 || ninner == 0 || nlevo == 0 {
        return Ok(());
    }
    if nlevi < 2 {
        dato_flat.fill(spvl);
        return Ok(());
    }
    let is_ascending = levels_ascending(sigmai);
    let scaled_a: Vec<f64> = hyam.iter().map(|&a| a * p0).collect();

    let in_plane = nlevi * ninner;
    let out_plane = nlevo * ninner;
    let total_work = nouter * ninner * nlevo.max(nlevi);

    let run_outer = |outer_in: &[f64], outer_out: &mut [f64], outer_ps: &[f64]| {
        if ninner == 1 {
            let mut col_out = outer_out;
            sigma2hybrid_column(
                &outer_in,
                &mut col_out,
                sigmai,
                is_ascending,
                |k| scaled_a[k] / outer_ps[0] + hybm[k],
                nlevo,
                intyp,
                spvl,
            );
        } else {
            for inner in 0..ninner {
                let ps = outer_ps[inner];
                let src = StridedCol {
                    slice: outer_in,
                    base: inner,
                    stride: ninner,
                    len: nlevi,
                };
                let mut sink = StridedSink {
                    slice: outer_out,
                    base: inner,
                    stride: ninner,
                };
                sigma2hybrid_column(
                    &src,
                    &mut sink,
                    sigmai,
                    is_ascending,
                    |k| scaled_a[k] / ps + hybm[k],
                    nlevo,
                    intyp,
                    spvl,
                );
            }
        }
    };

    if nouter >= 2 && total_work >= PAR_WORK_THRESHOLD {
        dati_flat
            .par_chunks(in_plane)
            .zip(dato_flat.par_chunks_mut(out_plane))
            .zip(psfc.par_chunks(ninner))
            .for_each(|((oi, oo), op)| run_outer(oi, oo, op));
    } else {
        for ((oi, oo), op) in dati_flat
            .chunks(in_plane)
            .zip(dato_flat.chunks_mut(out_plane))
            .zip(psfc.chunks(ninner))
        {
            run_outer(oi, oo, op);
        }
    }
    Ok(())
}

/// Interpolate hybrid levels to pressure levels in flat C-order `(nouter, nlevi, ninner)`.
#[allow(clippy::too_many_arguments)]
pub fn vinth2p_nodes_corder_pa(
    dati_flat: &[f64],
    dato_flat: &mut [f64],
    hbcofa: &[f64],
    hbcofb: &[f64],
    p0: f64,
    plevo: &[f64],
    intyp: i32,
    psfc: &[f64],
    spvl: f64,
    kxtrp: i32,
    nouter: usize,
    nlevi: usize,
    ninner: usize,
) -> Result<(), String> {
    let nlevo = plevo.len();
    if hbcofa.len() != nlevi
        || hbcofb.len() != nlevi
        || psfc.len() != nouter * ninner
        || dati_flat.len() != nouter * nlevi * ninner
        || dato_flat.len() != nouter * nlevo * ninner
    {
        return Err("vinth2p_nodes_corder input shapes are inconsistent".to_string());
    }
    interp_hybrid_to_pressure_core(
        dati_flat,
        FloatSlice::F64(psfc),
        hbcofa,
        hbcofb,
        plevo,
        p0,
        intyp,
        kxtrp != 0,
        MissingRule::ExactSpvl(spvl),
        false,
        None,
        None,
        0,
        nouter,
        nlevi,
        ninner,
        dato_flat,
    )
}

/// Interpolate hybrid levels to pressure levels with ECMWF extrapolation in flat C-order
/// `(nouter, nlevi, ninner)`.
#[allow(clippy::too_many_arguments)]
pub fn vinth2p_ecmwf_nodes_corder_pa(
    dati_flat: &[f64],
    dato_flat: &mut [f64],
    hbcofa: &[f64],
    hbcofb: &[f64],
    p0: f64,
    plevo: &[f64],
    intyp: i32,
    psfc: &[f64],
    spvl: f64,
    kxtrp: i32,
    nouter: usize,
    nlevi: usize,
    ninner: usize,
    varflg: i32,
    tbot: &[f64],
    phis: &[f64],
) -> Result<(), String> {
    let nlevo = plevo.len();
    let cols = nouter * ninner;
    if hbcofa.len() != nlevi
        || hbcofb.len() != nlevi
        || psfc.len() != cols
        || tbot.len() != cols
        || phis.len() != cols
        || dati_flat.len() != nouter * nlevi * ninner
        || dato_flat.len() != nouter * nlevo * ninner
    {
        return Err("vinth2p_ecmwf_nodes_corder input shapes are inconsistent".to_string());
    }
    interp_hybrid_to_pressure_core(
        dati_flat,
        FloatSlice::F64(psfc),
        hbcofa,
        hbcofb,
        plevo,
        p0,
        intyp,
        kxtrp != 0,
        MissingRule::ExactSpvl(spvl),
        true,
        Some(FloatSlice::F64(tbot)),
        Some(FloatSlice::F64(phis)),
        varflg,
        nouter,
        nlevi,
        ninner,
        dato_flat,
    )
}

// ============================================================================
// Modern Zero-Transpose ND Kernels (`f32` / `f64` I/O, `f64` internal precision)
// ============================================================================

/// Compute hybrid-layer pressure thickness in C-order `(nouter, nlevo, ninner)` where
/// `nlevo = hyai.len() - 1` and `ps` has length `nouter * ninner`.
///
/// Works for any `lev_axis` without transposing:
/// - `lev_axis = 0`: `nouter = 1, ninner = ps.len()`
/// - `lev_axis = -1`: `nouter = ps.len(), ninner = 1`
#[allow(clippy::too_many_arguments)]
pub fn delta_pressure_hybrid_nd<TP: BackendFloat, TOut: BackendFloat>(
    ps: &[TP],
    hyai: &[f64],
    hybi: &[f64],
    p0: f64,
    nouter: usize,
    ninner: usize,
    out: &mut [TOut],
) -> Result<(), String> {
    if hyai.len() != hybi.len() {
        return Err("hyai and hybi must have the same length".to_string());
    }
    if hyai.len() < 2 {
        return Err("hyai and hybi must have at least 2 interface levels".to_string());
    }
    let nlevo = hyai.len() - 1;
    let cols = nouter * ninner;
    if ps.len() != cols {
        return Err(format!(
            "ps length {} does not match nouter * ninner ({cols})",
            ps.len()
        ));
    }
    if out.len() != nlevo * cols {
        return Err(format!(
            "out length {} does not match nlevo * nouter * ninner ({})",
            out.len(),
            nlevo * cols
        ));
    }
    if cols == 0 {
        return Ok(());
    }

    let p0_delta_a: Vec<f64> = (0..nlevo).map(|k| p0 * (hyai[k] - hyai[k + 1])).collect();
    let delta_b: Vec<f64> = (0..nlevo).map(|k| hybi[k] - hybi[k + 1]).collect();
    let total_work = nlevo * cols;

    if ninner == 1 {
        // Sequential unit-stride columns (`lev_axis = -1`): each column is contiguous `nlevo`.
        if nouter >= 2 && total_work >= PAR_WORK_THRESHOLD {
            out.par_chunks_mut(nlevo)
                .zip(ps.par_iter())
                .for_each(|(col_out, &ps_val)| {
                    let ps_f = ps_val.to_f64();
                    for k in 0..nlevo {
                        col_out[k] = TOut::from_f64((p0_delta_a[k] + delta_b[k] * ps_f).abs());
                    }
                });
        } else {
            for (col_out, &ps_val) in out.chunks_mut(nlevo).zip(ps.iter()) {
                let ps_f = ps_val.to_f64();
                for k in 0..nlevo {
                    col_out[k] = TOut::from_f64((p0_delta_a[k] + delta_b[k] * ps_f).abs());
                }
            }
        }
    } else if nouter == 1 {
        // `lev_axis = 0`: each level `k` is a contiguous slice of length `ninner`.
        if nlevo >= 2 && total_work >= PAR_WORK_THRESHOLD {
            out.par_chunks_mut(ninner)
                .enumerate()
                .for_each(|(k, row_out)| {
                    let da = p0_delta_a[k];
                    let db = delta_b[k];
                    for (dst, &ps_val) in row_out.iter_mut().zip(ps.iter()) {
                        *dst = TOut::from_f64((da + db * ps_val.to_f64()).abs());
                    }
                });
        } else {
            for (k, row_out) in out.chunks_mut(ninner).enumerate() {
                let da = p0_delta_a[k];
                let db = delta_b[k];
                for (dst, &ps_val) in row_out.iter_mut().zip(ps.iter()) {
                    *dst = TOut::from_f64((da + db * ps_val.to_f64()).abs());
                }
            }
        }
    } else {
        // General middle `lev_axis`: `(nouter, nlevo, ninner)`.
        let out_plane = nlevo * ninner;
        let run_outer = |(plane_out, plane_ps): (&mut [TOut], &[TP])| {
            for k in 0..nlevo {
                let da = p0_delta_a[k];
                let db = delta_b[k];
                let row = &mut plane_out[k * ninner..(k + 1) * ninner];
                for (dst, &ps_val) in row.iter_mut().zip(plane_ps.iter()) {
                    *dst = TOut::from_f64((da + db * ps_val.to_f64()).abs());
                }
            }
        };
        if total_work >= PAR_WORK_THRESHOLD {
            out.par_chunks_mut(out_plane)
                .zip(ps.par_chunks(ninner))
                .for_each(run_outer);
        } else {
            for pair in out.chunks_mut(out_plane).zip(ps.chunks(ninner)) {
                run_outer(pair);
            }
        }
    }

    Ok(())
}

/// Compute geopotential height (or geopotential when `return_geopotential = true`) on hybrid
/// model levels for arbitrary `(nouter, nlev, ninner)` C-order arrays without transposing.
#[allow(clippy::too_many_arguments)]
pub fn geopotential_height_hybrid_nd<TIn: BackendFloat, TOut: BackendFloat>(
    t: &[TIn],
    q: &[TIn],
    ps: FloatSlice<'_>,
    phis: FloatSlice<'_>,
    hyai: &[f64],
    hybi: &[f64],
    p0: f64,
    nouter: usize,
    nlev: usize,
    ninner: usize,
    return_geopotential: bool,
    gravity: f64,
    out: &mut [TOut],
) -> Result<(), String> {
    if nlev == 0 {
        return Err("geopotential_height_hybrid_nd requires nlev >= 1".to_string());
    }
    if !return_geopotential && (!gravity.is_finite() || gravity <= 0.0) {
        return Err("gravity must be a finite positive scalar".to_string());
    }
    if hyai.len() != nlev + 1 || hybi.len() != nlev + 1 {
        return Err("hyai and hybi must have length nlev + 1".to_string());
    }
    let total = nouter * nlev * ninner;
    let cols = nouter * ninner;
    if t.len() != total
        || q.len() != total
        || out.len() != total
        || ps.len() != cols
        || phis.len() != cols
    {
        return Err("geopotential_height_hybrid_nd input shapes are inconsistent".to_string());
    }
    if cols == 0 {
        return Ok(());
    }

    let scaled_a: Vec<f64> = hyai.iter().map(|&a| a * p0).collect();

    if ninner == 1 {
        if nouter >= 2 && total >= PAR_WORK_THRESHOLD {
            t.par_chunks(nlev)
                .zip(q.par_chunks(nlev))
                .zip(out.par_chunks_mut(nlev))
                .enumerate()
                .for_each(|(col, ((t_col, q_col), mut out_col))| {
                    geopotential_column_core(
                        &t_col,
                        &q_col,
                        &mut out_col,
                        ps.get_f64(col),
                        phis.get_f64(col),
                        &scaled_a,
                        hybi,
                        return_geopotential,
                        gravity,
                    );
                });
        } else {
            for col in 0..nouter {
                let t_col = &t[col * nlev..(col + 1) * nlev];
                let q_col = &q[col * nlev..(col + 1) * nlev];
                let mut out_col = &mut out[col * nlev..(col + 1) * nlev];
                geopotential_column_core(
                    &t_col,
                    &q_col,
                    &mut out_col,
                    ps.get_f64(col),
                    phis.get_f64(col),
                    &scaled_a,
                    hybi,
                    return_geopotential,
                    gravity,
                );
            }
        }
    } else {
        let plane = nlev * ninner;
        let run_outer = |(outer, ((t_plane, q_plane), out_plane)): (
            usize,
            ((&[TIn], &[TIn]), &mut [TOut]),
        )| {
            let col_base = outer * ninner;
            for inner in 0..ninner {
                let col_idx = col_base + inner;
                let t_col = StridedCol {
                    slice: t_plane,
                    base: inner,
                    stride: ninner,
                    len: nlev,
                };
                let q_col = StridedCol {
                    slice: q_plane,
                    base: inner,
                    stride: ninner,
                    len: nlev,
                };
                let mut out_col = StridedSink {
                    slice: out_plane,
                    base: inner,
                    stride: ninner,
                };
                geopotential_column_core(
                    &t_col,
                    &q_col,
                    &mut out_col,
                    ps.get_f64(col_idx),
                    phis.get_f64(col_idx),
                    &scaled_a,
                    hybi,
                    return_geopotential,
                    gravity,
                );
            }
        };

        if nouter >= 8 && total >= PAR_WORK_THRESHOLD {
            t.par_chunks(plane)
                .zip(q.par_chunks(plane))
                .zip(out.par_chunks_mut(plane))
                .enumerate()
                .for_each(run_outer);
        } else if nouter * ninner >= 2 && total >= PAR_WORK_THRESHOLD {
            const INNER_TILE: usize = 64;
            let n_tiles = ninner.div_ceil(INNER_TILE);
            let out_ptr = DisjointMutPtr(out.as_mut_ptr());
            (0..nouter * n_tiles).into_par_iter().for_each(|task_id| {
                let outer = task_id / n_tiles;
                let tile = task_id % n_tiles;
                let inner_start = tile * INNER_TILE;
                let inner_end = (inner_start + INNER_TILE).min(ninner);
                let plane_off = outer * plane;
                let t_plane = &t[plane_off..plane_off + plane];
                let q_plane = &q[plane_off..plane_off + plane];
                let col_base = outer * ninner;
                for inner in inner_start..inner_end {
                    let col_idx = col_base + inner;
                    let t_col = StridedCol {
                        slice: t_plane,
                        base: inner,
                        stride: ninner,
                        len: nlev,
                    };
                    let q_col = StridedCol {
                        slice: q_plane,
                        base: inner,
                        stride: ninner,
                        len: nlev,
                    };
                    let mut out_col = DisjointStridedSink {
                        ptr: out_ptr,
                        base: plane_off + inner,
                        stride: ninner,
                    };
                    geopotential_column_core(
                        &t_col,
                        &q_col,
                        &mut out_col,
                        ps.get_f64(col_idx),
                        phis.get_f64(col_idx),
                        &scaled_a,
                        hybi,
                        return_geopotential,
                        gravity,
                    );
                }
            });
        } else {
            for item in t
                .chunks(plane)
                .zip(q.chunks(plane))
                .zip(out.chunks_mut(plane))
                .enumerate()
            {
                run_outer(item);
            }
        }
    }

    Ok(())
}

/// Fused single-pass hydrostatic kernel returning both layer thickness (`delta_p_out`)
/// and geopotential height / geopotential (`z_or_phi_out`) for `(nouter, nlev, ninner)`.
#[allow(clippy::too_many_arguments)]
pub fn hybrid_hydrostatic_nd<TIn: BackendFloat, TOut: BackendFloat>(
    t: &[TIn],
    q: &[TIn],
    ps: FloatSlice<'_>,
    phis: FloatSlice<'_>,
    hyai: &[f64],
    hybi: &[f64],
    p0: f64,
    nouter: usize,
    nlev: usize,
    ninner: usize,
    return_geopotential: bool,
    gravity: f64,
    delta_p_out: &mut [TOut],
    z_or_phi_out: &mut [TOut],
) -> Result<(), String> {
    if nlev == 0 {
        return Err("hybrid_hydrostatic_nd requires nlev >= 1".to_string());
    }
    if !return_geopotential && (!gravity.is_finite() || gravity <= 0.0) {
        return Err("gravity must be a finite positive scalar".to_string());
    }
    if hyai.len() != nlev + 1 || hybi.len() != nlev + 1 {
        return Err("hyai and hybi must have length nlev + 1".to_string());
    }
    let total = nouter * nlev * ninner;
    let cols = nouter * ninner;
    if t.len() != total
        || q.len() != total
        || delta_p_out.len() != total
        || z_or_phi_out.len() != total
        || ps.len() != cols
        || phis.len() != cols
    {
        return Err("hybrid_hydrostatic_nd input shapes are inconsistent".to_string());
    }
    if cols == 0 {
        return Ok(());
    }

    let scaled_a: Vec<f64> = hyai.iter().map(|&a| a * p0).collect();
    let p0_delta_a: Vec<f64> = (0..nlev).map(|k| p0 * (hyai[k] - hyai[k + 1])).collect();
    let delta_b: Vec<f64> = (0..nlev).map(|k| hybi[k] - hybi[k + 1]).collect();

    if ninner == 1 {
        if nouter >= 2 && total >= PAR_WORK_THRESHOLD {
            t.par_chunks(nlev)
                .zip(q.par_chunks(nlev))
                .zip(delta_p_out.par_chunks_mut(nlev))
                .zip(z_or_phi_out.par_chunks_mut(nlev))
                .enumerate()
                .for_each(|(col, (((t_col, q_col), mut dp_col), mut z_col))| {
                    hydrostatic_column_core(
                        &t_col,
                        &q_col,
                        &mut dp_col,
                        &mut z_col,
                        ps.get_f64(col),
                        phis.get_f64(col),
                        &scaled_a,
                        hybi,
                        &p0_delta_a,
                        &delta_b,
                        return_geopotential,
                        gravity,
                    );
                });
        } else {
            for col in 0..nouter {
                let t_col = &t[col * nlev..(col + 1) * nlev];
                let q_col = &q[col * nlev..(col + 1) * nlev];
                let mut dp_col = &mut delta_p_out[col * nlev..(col + 1) * nlev];
                let mut z_col = &mut z_or_phi_out[col * nlev..(col + 1) * nlev];
                hydrostatic_column_core(
                    &t_col,
                    &q_col,
                    &mut dp_col,
                    &mut z_col,
                    ps.get_f64(col),
                    phis.get_f64(col),
                    &scaled_a,
                    hybi,
                    &p0_delta_a,
                    &delta_b,
                    return_geopotential,
                    gravity,
                );
            }
        }
    } else {
        let plane = nlev * ninner;
        let run_outer = |(outer, (((t_plane, q_plane), dp_plane), z_plane)): (
            usize,
            (((&[TIn], &[TIn]), &mut [TOut]), &mut [TOut]),
        )| {
            let col_base = outer * ninner;
            for inner in 0..ninner {
                let col_idx = col_base + inner;
                let t_col = StridedCol {
                    slice: t_plane,
                    base: inner,
                    stride: ninner,
                    len: nlev,
                };
                let q_col = StridedCol {
                    slice: q_plane,
                    base: inner,
                    stride: ninner,
                    len: nlev,
                };
                let mut dp_col = StridedSink {
                    slice: dp_plane,
                    base: inner,
                    stride: ninner,
                };
                let mut z_col = StridedSink {
                    slice: z_plane,
                    base: inner,
                    stride: ninner,
                };
                hydrostatic_column_core(
                    &t_col,
                    &q_col,
                    &mut dp_col,
                    &mut z_col,
                    ps.get_f64(col_idx),
                    phis.get_f64(col_idx),
                    &scaled_a,
                    hybi,
                    &p0_delta_a,
                    &delta_b,
                    return_geopotential,
                    gravity,
                );
            }
        };

        if nouter >= 8 && total >= PAR_WORK_THRESHOLD {
            t.par_chunks(plane)
                .zip(q.par_chunks(plane))
                .zip(delta_p_out.par_chunks_mut(plane))
                .zip(z_or_phi_out.par_chunks_mut(plane))
                .enumerate()
                .for_each(run_outer);
        } else if nouter * ninner >= 2 && total >= PAR_WORK_THRESHOLD {
            const INNER_TILE: usize = 64;
            let n_tiles = ninner.div_ceil(INNER_TILE);
            let dp_ptr = DisjointMutPtr(delta_p_out.as_mut_ptr());
            let z_ptr = DisjointMutPtr(z_or_phi_out.as_mut_ptr());
            (0..nouter * n_tiles).into_par_iter().for_each(|task_id| {
                let outer = task_id / n_tiles;
                let tile = task_id % n_tiles;
                let inner_start = tile * INNER_TILE;
                let inner_end = (inner_start + INNER_TILE).min(ninner);
                let plane_off = outer * plane;
                let t_plane = &t[plane_off..plane_off + plane];
                let q_plane = &q[plane_off..plane_off + plane];
                let col_base = outer * ninner;
                for inner in inner_start..inner_end {
                    let col_idx = col_base + inner;
                    let t_col = StridedCol {
                        slice: t_plane,
                        base: inner,
                        stride: ninner,
                        len: nlev,
                    };
                    let q_col = StridedCol {
                        slice: q_plane,
                        base: inner,
                        stride: ninner,
                        len: nlev,
                    };
                    let mut dp_col = DisjointStridedSink {
                        ptr: dp_ptr,
                        base: plane_off + inner,
                        stride: ninner,
                    };
                    let mut z_col = DisjointStridedSink {
                        ptr: z_ptr,
                        base: plane_off + inner,
                        stride: ninner,
                    };
                    hydrostatic_column_core(
                        &t_col,
                        &q_col,
                        &mut dp_col,
                        &mut z_col,
                        ps.get_f64(col_idx),
                        phis.get_f64(col_idx),
                        &scaled_a,
                        hybi,
                        &p0_delta_a,
                        &delta_b,
                        return_geopotential,
                        gravity,
                    );
                }
            });
        } else {
            for item in t
                .chunks(plane)
                .zip(q.chunks(plane))
                .zip(delta_p_out.chunks_mut(plane))
                .zip(z_or_phi_out.chunks_mut(plane))
                .enumerate()
            {
                run_outer(item);
            }
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn interp_hybrid_to_pressure_core<TIn: BackendFloat, TOut: BackendFloat>(
    data: &[TIn],
    ps: FloatSlice<'_>,
    hyam: &[f64],
    hybm: &[f64],
    new_levels: &[f64],
    p0: f64,
    intyp: i32,
    kxtrp: bool,
    missing_rule: MissingRule,
    ecmwf: bool,
    tbot: Option<FloatSlice<'_>>,
    phis: Option<FloatSlice<'_>>,
    varflg: i32,
    nouter: usize,
    nlevi: usize,
    ninner: usize,
    out: &mut [TOut],
) -> Result<(), String> {
    let nlevo = new_levels.len();
    let cols = nouter * ninner;
    if hyam.len() != nlevi || hybm.len() != nlevi {
        return Err("hyam and hybm must match data vertical axis length".to_string());
    }
    if ps.len() != cols
        || data.len() != nouter * nlevi * ninner
        || out.len() != nouter * nlevo * ninner
    {
        return Err("interp_hybrid_to_pressure input shapes are inconsistent".to_string());
    }
    if ecmwf && kxtrp && varflg != 0 {
        match (tbot, phis) {
            (Some(tb), Some(ph)) if tb.len() == cols && ph.len() == cols => {}
            _ => {
                return Err(
                    "ecmwf extrapolation with varflg != 0 requires matching tbot and phis arrays"
                        .to_string(),
                );
            }
        }
    }
    if cols == 0 || nlevo == 0 {
        return Ok(());
    }
    if nlevi < 2 || !(1..=3).contains(&intyp) {
        out.fill(TOut::from_f64(missing_rule.missing_value()));
        return Ok(());
    }

    let (scaled_a_mb, plevo_mb, plevo_ll) =
        prepare_hybrid_pressure_vectors(hyam, hybm, p0, new_levels, intyp)?;
    let total_work = cols * nlevo.max(nlevi);
    let ecmwf_col = |col_idx: usize| -> Option<EcmwfParams> {
        if !ecmwf {
            None
        } else if kxtrp && varflg != 0 {
            Some(EcmwfParams {
                varflg,
                tbot: tbot.expect("validated").get_f64(col_idx),
                phis: phis.expect("validated").get_f64(col_idx),
            })
        } else {
            Some(EcmwfParams {
                varflg,
                tbot: 0.0,
                phis: 0.0,
            })
        }
    };

    if ninner == 1 {
        if nouter >= 2 && total_work >= PAR_WORK_THRESHOLD {
            data.par_chunks(nlevi)
                .zip(out.par_chunks_mut(nlevo))
                .enumerate()
                .for_each_init(
                    || ColScratch::new(nlevi, intyp == 3),
                    |scratch, (col, (col_in, mut col_out))| {
                        let src = col_in;
                        interp_hybrid_column(
                            &src,
                            &mut col_out,
                            &scaled_a_mb,
                            hybm,
                            &plevo_mb,
                            &plevo_ll,
                            intyp,
                            ps.get_f64(col),
                            missing_rule,
                            kxtrp,
                            ecmwf_col(col),
                            scratch,
                        );
                    },
                );
        } else {
            let mut scratch = ColScratch::new(nlevi, intyp == 3);
            for col in 0..nouter {
                let src = &data[col * nlevi..(col + 1) * nlevi];
                let mut col_out = &mut out[col * nlevo..(col + 1) * nlevo];
                interp_hybrid_column(
                    &src,
                    &mut col_out,
                    &scaled_a_mb,
                    hybm,
                    &plevo_mb,
                    &plevo_ll,
                    intyp,
                    ps.get_f64(col),
                    missing_rule,
                    kxtrp,
                    ecmwf_col(col),
                    &mut scratch,
                );
            }
        }
    } else {
        let in_plane = nlevi * ninner;
        let out_plane = nlevo * ninner;
        let run_outer =
            |scratch: &mut ColScratch, (outer, (plane_in, plane_out)): (usize, (&[TIn], &mut [TOut]))| {
                let col_base = outer * ninner;
                for inner in 0..ninner {
                    let col_idx = col_base + inner;
                    let src = StridedCol {
                        slice: plane_in,
                        base: inner,
                        stride: ninner,
                        len: nlevi,
                    };
                    let mut sink = StridedSink {
                        slice: plane_out,
                        base: inner,
                        stride: ninner,
                    };
                    interp_hybrid_column(
                        &src,
                        &mut sink,
                        &scaled_a_mb,
                        hybm,
                        &plevo_mb,
                        &plevo_ll,
                        intyp,
                        ps.get_f64(col_idx),
                        missing_rule,
                        kxtrp,
                        ecmwf_col(col_idx),
                        scratch,
                    );
                }
            };

        if nouter >= 2 && total_work >= PAR_WORK_THRESHOLD {
            data.par_chunks(in_plane)
                .zip(out.par_chunks_mut(out_plane))
                .enumerate()
                .for_each_init(|| ColScratch::new(nlevi, intyp == 3), run_outer);
        } else {
            let mut scratch = ColScratch::new(nlevi, intyp == 3);
            for item in data.chunks(in_plane).zip(out.chunks_mut(out_plane)).enumerate() {
                run_outer(&mut scratch, item);
            }
        }
    }

    Ok(())
}

/// Interpolate hybrid levels to pressure levels for arbitrary `(nouter, nlevi, ninner)`
/// C-order `f32`/`f64` arrays without transposing.
#[allow(clippy::too_many_arguments)]
pub fn interp_hybrid_to_pressure_nd<TIn: BackendFloat, TOut: BackendFloat>(
    data: &[TIn],
    ps: FloatSlice<'_>,
    hyam: &[f64],
    hybm: &[f64],
    new_levels: &[f64],
    p0: f64,
    intyp: i32,
    kxtrp: bool,
    spvl: Option<f64>,
    ecmwf: bool,
    tbot: Option<FloatSlice<'_>>,
    phis: Option<FloatSlice<'_>>,
    varflg: i32,
    nouter: usize,
    nlevi: usize,
    ninner: usize,
    out: &mut [TOut],
) -> Result<(), String> {
    interp_hybrid_to_pressure_core(
        data,
        ps,
        hyam,
        hybm,
        new_levels,
        p0,
        intyp,
        kxtrp,
        MissingRule::OptionalSpvl(spvl),
        ecmwf,
        tbot,
        phis,
        varflg,
        nouter,
        nlevi,
        ninner,
        out,
    )
}

fn c_strides(shape: &[usize]) -> Vec<usize> {
    let ndim = shape.len();
    let mut strides = vec![1usize; ndim];
    for i in (0..ndim.saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    strides
}

/// Streaming hybrid-to-pressure interpolation fused with NaN-aware `sum` or `mean` along
/// `reduce_axis`, without materializing the full intermediate pressure-level array.
///
/// `shape` is the input `data` shape; `lev_axis` and `reduce_axis` must be distinct normalized
/// axes in `0..shape.len()`. `ps` must be C-contiguous matching `shape` with `lev_axis` removed.
/// `out` must have length matching `shape` with `lev_axis` replaced by `new_levels.len()` and
/// `reduce_axis` removed. When all reduced samples at a target pressure level are missing (`count == 0`),
/// the output value is `NaN` (or `spvl` if specified).
#[allow(clippy::too_many_arguments)]
pub fn interp_hybrid_to_pressure_reduce_nd<TIn: BackendFloat>(
    data: &[TIn],
    ps: FloatSlice<'_>,
    hyam: &[f64],
    hybm: &[f64],
    new_levels: &[f64],
    p0: f64,
    shape: &[usize],
    lev_axis: usize,
    reduce_axis: usize,
    reduction: ReductionKind,
    intyp: i32,
    kxtrp: bool,
    spvl: Option<f64>,
    out: &mut [TIn],
) -> Result<(), String> {
    let ndim = shape.len();
    if ndim < 2 {
        return Err("interp_hybrid_to_pressure_reduce_nd requires ndim >= 2".to_string());
    }
    if lev_axis >= ndim || reduce_axis >= ndim || lev_axis == reduce_axis {
        return Err(
            "interp_hybrid_to_pressure_reduce_nd requires distinct valid lev_axis and reduce_axis"
                .to_string(),
        );
    }

    let nlevi = shape[lev_axis];
    let nlevo = new_levels.len();
    let nred = shape[reduce_axis];
    if hyam.len() != nlevi || hybm.len() != nlevi {
        return Err("hyam and hybm must match data vertical axis length".to_string());
    }

    let total_in: usize = shape.iter().product();
    if data.len() != total_in {
        return Err("data length does not match shape".to_string());
    }

    let mut ps_shape = Vec::with_capacity(ndim - 1);
    let mut ps_axis_map = vec![0usize; ndim];
    for (ax, &dim) in shape.iter().enumerate() {
        if ax != lev_axis {
            ps_axis_map[ax] = ps_shape.len();
            ps_shape.push(dim);
        }
    }
    let ps_total: usize = ps_shape.iter().product();
    if ps.len() != ps_total {
        return Err("ps length does not match shape without lev_axis".to_string());
    }

    let mut out_shape = Vec::with_capacity(ndim - 1);
    let mut out_axis_map = vec![0usize; ndim];
    for (ax, &dim) in shape.iter().enumerate() {
        if ax == reduce_axis {
            continue;
        }
        out_axis_map[ax] = out_shape.len();
        if ax == lev_axis {
            out_shape.push(nlevo);
        } else {
            out_shape.push(dim);
        }
    }
    let out_total: usize = out_shape.iter().product();
    if out.len() != out_total {
        return Err("out length does not match expected reduced shape".to_string());
    }
    if out_total == 0 {
        return Ok(());
    }

    let rule = MissingRule::OptionalSpvl(spvl);
    let missing_fill = TIn::from_f64(rule.missing_value());
    if nred == 0 || nlevi < 2 || !(1..=3).contains(&intyp) {
        out.fill(missing_fill);
        return Ok(());
    }

    let (scaled_a_mb, plevo_mb, plevo_ll) =
        prepare_hybrid_pressure_vectors(hyam, hybm, p0, new_levels, intyp)?;

    let data_strides = c_strides(shape);
    let ps_strides = c_strides(&ps_shape);
    let out_strides = c_strides(&out_shape);

    let lev_stride = data_strides[lev_axis];
    let red_stride = data_strides[reduce_axis];
    let ps_red_stride = ps_strides[ps_axis_map[reduce_axis]];
    let out_lev_stride = out_strides[out_axis_map[lev_axis]];

    let mut other_dims = Vec::with_capacity(ndim - 2);
    let mut other_data_strides = Vec::with_capacity(ndim - 2);
    let mut other_ps_strides = Vec::with_capacity(ndim - 2);
    let mut other_out_strides = Vec::with_capacity(ndim - 2);
    for ax in 0..ndim {
        if ax != lev_axis && ax != reduce_axis {
            other_dims.push(shape[ax]);
            other_data_strides.push(data_strides[ax]);
            other_ps_strides.push(ps_strides[ps_axis_map[ax]]);
            other_out_strides.push(out_strides[out_axis_map[ax]]);
        }
    }

    let n_other: usize = other_dims.iter().product();
    let total_work = n_other * nred * nlevo.max(nlevi);

    struct ReduceScratch {
        col: ColScratch,
        sum: Vec<f64>,
        count: Vec<usize>,
    }

    let make_scratch = || ReduceScratch {
        col: ColScratch::new(nlevi, intyp == 3),
        sum: vec![0.0; nlevo],
        count: vec![0usize; nlevo],
    };

    let compute_other_idx = |other_idx: usize, scratch: &mut ReduceScratch, out_col: &mut [TIn]| {
        let mut rem = other_idx;
        let mut base_data = 0usize;
        let mut base_ps = 0usize;
        for d_i in (0..other_dims.len()).rev() {
            let dim = other_dims[d_i];
            let coord = rem % dim;
            rem /= dim;
            base_data += coord * other_data_strides[d_i];
            base_ps += coord * other_ps_strides[d_i];
        }

        scratch.sum.fill(0.0);
        scratch.count.fill(0);

        for r in 0..nred {
            let col_data_base = base_data + r * red_stride;
            let ps_val = ps.get_f64(base_ps + r * ps_red_stride);
            let mut sink = ReduceSink {
                sum: &mut scratch.sum,
                count: &mut scratch.count,
                spvl,
            };
            if lev_stride == 1 {
                let src = &data[col_data_base..col_data_base + nlevi];
                interp_hybrid_column(
                    &src,
                    &mut sink,
                    &scaled_a_mb,
                    hybm,
                    &plevo_mb,
                    &plevo_ll,
                    intyp,
                    ps_val,
                    rule,
                    kxtrp,
                    None,
                    &mut scratch.col,
                );
            } else {
                let src = StridedCol {
                    slice: data,
                    base: col_data_base,
                    stride: lev_stride,
                    len: nlevi,
                };
                interp_hybrid_column(
                    &src,
                    &mut sink,
                    &scaled_a_mb,
                    hybm,
                    &plevo_mb,
                    &plevo_ll,
                    intyp,
                    ps_val,
                    rule,
                    kxtrp,
                    None,
                    &mut scratch.col,
                );
            }
        }

        match reduction {
            ReductionKind::Sum => {
                for k in 0..nlevo {
                    out_col[k] = if scratch.count[k] == 0 {
                        missing_fill
                    } else {
                        TIn::from_f64(scratch.sum[k])
                    };
                }
            }
            ReductionKind::Mean => {
                for k in 0..nlevo {
                    out_col[k] = if scratch.count[k] == 0 {
                        missing_fill
                    } else {
                        TIn::from_f64(scratch.sum[k] / (scratch.count[k] as f64))
                    };
                }
            }
        }
    };

    if out_lev_stride == 1 {
        // Fast zero-scatter path (`lev_axis` is the trailing non-reduced axis, e.g. ERA5 `lev_axis = -1`).
        if n_other >= 2 && total_work >= PAR_WORK_THRESHOLD {
            out.par_chunks_mut(nlevo)
                .enumerate()
                .for_each_init(make_scratch, |scratch, (other_idx, out_col)| {
                    compute_other_idx(other_idx, scratch, out_col);
                });
        } else {
            let mut scratch = make_scratch();
            for (other_idx, out_col) in out.chunks_mut(nlevo).enumerate() {
                compute_other_idx(other_idx, &mut scratch, out_col);
            }
        }
    } else {
        // General path when `lev_axis` is not trailing in `out_shape`:
        // compute reduced columns `(n_other, nlevo)` in parallel and scatter into `out_shape`.
        let mut tmp = vec![missing_fill; out_total];
        if n_other >= 2 && total_work >= PAR_WORK_THRESHOLD {
            tmp.par_chunks_mut(nlevo)
                .enumerate()
                .for_each_init(make_scratch, |scratch, (other_idx, out_col)| {
                    compute_other_idx(other_idx, scratch, out_col);
                });
        } else {
            let mut scratch = make_scratch();
            for (other_idx, out_col) in tmp.chunks_mut(nlevo).enumerate() {
                compute_other_idx(other_idx, &mut scratch, out_col);
            }
        }
        for other_idx in 0..n_other {
            let mut rem = other_idx;
            let mut base_out = 0usize;
            for d_i in (0..other_dims.len()).rev() {
                let dim = other_dims[d_i];
                let coord = rem % dim;
                rem /= dim;
                base_out += coord * other_out_strides[d_i];
            }
            let src_col = &tmp[other_idx * nlevo..(other_idx + 1) * nlevo];
            for k in 0..nlevo {
                out[base_out + k * out_lev_stride] = src_col[k];
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delta_pressure_and_pressure_at_hybrid_levels_match_formula() {
        let hyai = [0.0, 5000.0, 0.0];
        let hybi = [0.0, 0.25, 1.0];
        let psfc = [100_000.0, 95_000.0];

        let mut dph = vec![0.0; 4];
        delta_pressure_hybrid_pa(&psfc, &mut dph, &hyai, &hybi, 1.0, 2, 3, 2).unwrap();
        assert!((dph[0] - 30_000.0).abs() < 1e-12);
        assert!((dph[1] - 70_000.0).abs() < 1e-12);
        assert!((dph[2] - 28_750.0).abs() < 1e-12);
        assert!((dph[3] - 66_250.0).abs() < 1e-12);

        let mut pres = vec![0.0; 6];
        pressure_at_hybrid_levels_pa(&psfc, &mut pres, &hyai, &hybi, 1.0, 2, 3).unwrap();
        assert!((pres[0] - 0.0).abs() < 1e-12);
        assert!((pres[1] - 30_000.0).abs() < 1e-12);
        assert!((pres[2] - 100_000.0).abs() < 1e-12);
        assert!((pres[4] - 28_750.0).abs() < 1e-12);
    }

    #[test]
    fn delta_pressure_nd_matches_legacy_across_axes_and_f32() {
        let hyai = [0.0, 1000.0, 5000.0, 0.0];
        let hybi = [0.0, 0.05, 0.35, 1.0];
        let ps_f64 = vec![101_325.0, 98_500.0, 85_000.0, 100_000.0, 92_000.0, 99_100.0];
        let ps_f32: Vec<f32> = ps_f64.iter().map(|&v| v as f32).collect();

        // lev_axis = 0 -> (3, 2, 3)
        let mut out0 = vec![0.0_f64; 18];
        delta_pressure_hybrid_nd(&ps_f64, &hyai, &hybi, 1.0, 1, 6, &mut out0).unwrap();

        // lev_axis = -1 -> (2, 3, 3) in f32
        let mut out_last_f32 = vec![0.0_f32; 18];
        delta_pressure_hybrid_nd(&ps_f32, &hyai, &hybi, 1.0, 6, 1, &mut out_last_f32).unwrap();

        for col in 0..6 {
            for k in 0..3 {
                let ref_val = out0[k * 6 + col];
                let got_val = out_last_f32[col * 3 + k] as f64;
                assert!((ref_val - got_val).abs() < 1e-2);
            }
        }
    }

    #[test]
    fn geopotential_and_fused_hydrostatic_match_era5_top_and_general() {
        // Test both top interface == 0 (ERA5) and > 0 (general hypsometric).
        let hyai_era5 = [0.0, 2000.0, 10000.0, 0.0];
        let hybi_era5 = [0.0, 0.1, 0.4, 1.0];
        let hyai_gen = [500.0, 2000.0, 10000.0, 0.0];

        let t = vec![220.0, 250.0, 285.0, 225.0, 255.0, 290.0];
        let q = vec![1e-6, 1e-4, 1e-2, 2e-6, 2e-4, 1.2e-2];
        let ps = vec![101_000.0, 95_000.0];
        let phis = vec![0.0, 4900.0];

        for hyai in [hyai_era5, hyai_gen] {
            let mut z_corder = vec![0.0_f64; 6];
            geopotential_height_hybrid_corder_pa(
                &t, &q, &mut z_corder, &ps, &phis, &hyai, &hybi_era5, 1.0, 2, 3, 1,
            )
            .unwrap();

            let mut dp_fused = vec![0.0_f64; 6];
            let mut phi_fused = vec![0.0_f64; 6];
            hybrid_hydrostatic_nd(
                &t,
                &q,
                FloatSlice::F64(&ps),
                FloatSlice::F64(&phis),
                &hyai,
                &hybi_era5,
                1.0,
                2,
                3,
                1,
                true,
                DEFAULT_GRAVITY,
                &mut dp_fused,
                &mut phi_fused,
            )
            .unwrap();

            let mut dp_sep = vec![0.0_f64; 6];
            delta_pressure_hybrid_nd(&ps, &hyai, &hybi_era5, 1.0, 2, 1, &mut dp_sep).unwrap();

            for i in 0..6 {
                assert!((dp_fused[i] - dp_sep[i]).abs() < 1e-13);
                assert!((phi_fused[i] - z_corder[i] * DEFAULT_GRAVITY).abs() < 1e-10);
                if i % 3 > 0 {
                    assert!(z_corder[i - 1] > z_corder[i]);
                }
            }
        }
    }

    #[test]
    fn vinth2p_linear_log_loglog_and_ecmwf_extrapolation() {
        let hyam = [0.05, 0.15, 0.10, 0.05, 0.0];
        let hybm = [0.0, 0.05, 0.40, 0.80, 0.99];
        let p0 = 100_000.0;
        let ps = [100_000.0, 90_000.0, -999.0];
        let tbot = [285.0, 278.0, 280.0];
        // Cover hgt < 2000, 2000..2500, > 2500 via phis.
        let phis = [500.0 * 9.80616, 2250.0 * 9.80616, 3200.0 * 9.80616];
        let dati = vec![
            220.0, 240.0, 260.0, 280.0, 290.0, // col 0
            218.0, 238.0, 258.0, 275.0, 285.0, // col 1
            215.0, 235.0, 255.0, 270.0, 280.0, // col 2 (missing ps)
        ];
        let plevo = [10000.0, 50000.0, 100000.0, 105000.0];
        let spvl = -999.0;

        for intyp in [1, 2, 3] {
            let mut out = vec![0.0; 12];
            vinth2p_nodes_pa(
                &dati, &mut out, &hyam, &hybm, p0, &plevo, intyp, &ps, spvl, 0, 5, 3,
            )
            .unwrap();
            assert_eq!(out[3], spvl); // col 0: 105000 > 99000
            assert_eq!(out[8..12], [spvl; 4]); // col 2: missing ps

            let mut out_ecmwf = vec![0.0; 12];
            vinth2p_ecmwf_nodes_pa(
                &dati,
                &mut out_ecmwf,
                &hyam,
                &hybm,
                p0,
                &plevo,
                intyp,
                &ps,
                spvl,
                1,
                1,
                &tbot,
                &phis,
                5,
                3,
            )
            .unwrap();
            assert!(out_ecmwf[3] > 290.0); // extrapolated warmer below ground
            assert_eq!(out_ecmwf[8..12], [spvl; 4]);
        }

        // Test geopotential extrapolation (varflg = -1) with high phis (>2500m)
        let ps_hi = [70_000.0];
        let tbot_hi = [305.0];
        let phis_hi = [3000.0 * 9.80616];
        let dati_hi = vec![10000.0, 6000.0, 4000.0, 3200.0, 3050.0];
        let mut out_z = vec![0.0; 4];
        vinth2p_ecmwf_nodes_pa(
            &dati_hi, &mut out_z, &hyam, &hybm, p0, &plevo, 2, &ps_hi, spvl, 1, -1, &tbot_hi,
            &phis_hi, 5, 1,
        )
        .unwrap();
        assert!(out_z[3] < 3000.0); // 1050 hPa below 700 hPa surface -> lower height
    }

    #[test]
    fn streaming_reduce_nd_matches_full_interp_and_handles_all_missing() {
        let hyam = [1000.0, 15000.0, 10000.0, 0.0];
        let hybm = [0.0, 0.1, 0.5, 0.98];
        let new_levels = [10000.0, 50000.0, 95000.0];
        // Shape: (lat=2, lon=3, time=2, hybrid=4)
        let shape = [2, 3, 2, 4];
        let mut data = vec![0.0_f64; 2 * 3 * 2 * 4];
        for i in 0..data.len() {
            data[i] = 10.0 + (i as f64) * 0.5;
        }
        // Make lat=1 have low ps so 95000 Pa is below ground for ALL lon=0..3
        let ps = vec![
            100_000.0, 100_000.0, 101_000.0, 99_000.0, 98_000.0, 102_000.0, // lat 0
            70_000.0, 72_000.0, 68_000.0, 71_000.0, 69_000.0, 70_500.0, // lat 1
        ];

        // Full 4D interpolation with lev_axis=-1 (nouter = 12, nlevi = 4, ninner = 1)
        let mut full = vec![0.0_f64; 2 * 3 * 2 * 3];
        interp_hybrid_to_pressure_nd(
            &data,
            FloatSlice::F64(&ps),
            &hyam,
            &hybm,
            &new_levels,
            1.0,
            1,
            false,
            None,
            false,
            None,
            None,
            0,
            12,
            4,
            1,
            &mut full,
        )
        .unwrap();

        // Streaming sum & mean along lon (reduce_axis=1), lev_axis=3
        let mut sum_out = vec![0.0_f64; 2 * 2 * 3];
        let mut mean_out = vec![0.0_f64; 2 * 2 * 3];
        interp_hybrid_to_pressure_reduce_nd(
            &data,
            FloatSlice::F64(&ps),
            &hyam,
            &hybm,
            &new_levels,
            1.0,
            &shape,
            3,
            1,
            ReductionKind::Sum,
            1,
            false,
            None,
            &mut sum_out,
        )
        .unwrap();
        interp_hybrid_to_pressure_reduce_nd(
            &data,
            FloatSlice::F64(&ps),
            &hyam,
            &hybm,
            &new_levels,
            1.0,
            &shape,
            3,
            1,
            ReductionKind::Mean,
            1,
            false,
            None,
            &mut mean_out,
        )
        .unwrap();

        for lat in 0..2 {
            for t in 0..2 {
                for k in 0..3 {
                    let mut acc = 0.0;
                    let mut cnt = 0usize;
                    for lon in 0..3 {
                        let v = full[((lat * 3 + lon) * 2 + t) * 3 + k];
                        if !v.is_nan() {
                            acc += v;
                            cnt += 1;
                        }
                    }
                    let idx = (lat * 2 + t) * 3 + k;
                    if cnt == 0 {
                        assert!(sum_out[idx].is_nan());
                        assert!(mean_out[idx].is_nan());
                    } else {
                        assert!((sum_out[idx] - acc).abs() < 1e-12);
                        assert!((mean_out[idx] - acc / (cnt as f64)).abs() < 1e-12);
                    }
                }
            }
        }
        // lat=1, k=2 (95000 Pa) must be NaN because all lon had ps <= 72000 Pa
        assert!(sum_out[(2 + 0) * 3 + 2].is_nan());
        assert!(mean_out[(2 + 1) * 3 + 2].is_nan());

        // Also test non-trailing lev_axis=0, reduce_axis=2 on shape (4, 2, 3)
        let shape_lead = [4, 2, 3];
        let data_lead: Vec<f64> = (0..24).map(|i| 1.0 + i as f64).collect();
        let ps_lead = vec![100_000.0; 6];
        let mut out_lead = vec![0.0_f64; 3 * 2];
        interp_hybrid_to_pressure_reduce_nd(
            &data_lead,
            FloatSlice::F64(&ps_lead),
            &hyam,
            &hybm,
            &new_levels,
            1.0,
            &shape_lead,
            0,
            2,
            ReductionKind::Mean,
            1,
            false,
            None,
            &mut out_lead,
        )
        .unwrap();
        assert!(out_lead.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn sigma2hybrid_linear_and_log_bounds() {
        let sigmai = [0.1, 0.3, 0.6, 0.9, 1.0];
        let dati = [10.0, 20.0, 30.0, 40.0, 50.0];
        let sigmao = [0.05, 0.2, 0.6, 1.1];
        let mut dato = [0.0; 4];
        let spvl = -999.0;

        sigma2hybrid_nodes(&dati, &mut dato, &sigmai, &sigmao, 1, spvl, 5, 1, 4).unwrap();
        assert_eq!(dato[0], spvl);
        assert!((dato[1] - 15.0).abs() < 1e-12);
        assert!((dato[2] - 30.0).abs() < 1e-12);
        assert_eq!(dato[3], spvl);

        let mut dato_c = [0.0; 3];
        let hyam = [10000.0, 30000.0, 0.0];
        let hybm = [0.1, 0.3, 0.95];
        let psfc = [100_000.0];
        sigma2hybrid_nodes_corder(
            &dati, &mut dato_c, &sigmai, &hyam, &hybm, 1.0, &psfc, 2, spvl, 1, 5, 1, 3,
        )
        .unwrap();
        assert!(dato_c.iter().all(|v| v.is_finite() && *v != spvl));
    }

    #[test]
    fn zero_and_single_level_guards_never_panic_above_parallel_threshold() {
        let ncol = 5000usize;
        let ps = vec![100_000.0_f64; ncol];
        let plevo = [50_000.0, 70_000.0, 85_000.0, 100_000.0];
        let mut dato = vec![0.0_f64; 4 * ncol];
        vinth2p_nodes_pa(&[], &mut dato, &[], &[], 1.0, &plevo, 1, &ps, -999.0, 0, 0, ncol)
            .unwrap();
        assert!(dato.iter().all(|&v| v == -999.0));

        let mut out_nd = vec![0.0_f64; 4 * ncol];
        interp_hybrid_to_pressure_nd(
            &[] as &[f64],
            FloatSlice::F64(&ps),
            &[],
            &[],
            &plevo,
            1.0,
            1,
            false,
            None,
            false,
            None,
            None,
            0,
            2,
            0,
            ncol / 2,
            &mut out_nd,
        )
        .unwrap();
        assert!(out_nd.iter().all(|v| v.is_nan()));
    }
}
