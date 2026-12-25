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

mod nd;
mod nodes;

#[cfg(test)]
mod tests;

pub use nd::{
    delta_pressure_hybrid_nd, delta_pressure_hybrid_nd_uninit, geopotential_height_hybrid_nd,
    geopotential_height_hybrid_nd_uninit, hybrid_hydrostatic_nd, hybrid_hydrostatic_nd_uninit,
    interp_hybrid_to_pressure_nd, interp_hybrid_to_pressure_nd_uninit,
    interp_hybrid_to_pressure_reduce_nd, interp_hybrid_to_pressure_reduce_nd_uninit,
};
pub use nodes::{
    delta_pressure_hybrid_pa, delta_pressure_hybrid_pa_uninit,
    geopotential_height_hybrid_corder_pa, pressure_at_hybrid_levels_pa,
    pressure_at_hybrid_levels_pa_uninit, sigma2hybrid_nodes, sigma2hybrid_nodes_corder,
    sigma2hybrid_nodes_uninit, vinth2p_ecmwf_nodes_corder_pa, vinth2p_ecmwf_nodes_pa,
    vinth2p_ecmwf_nodes_pa_uninit, vinth2p_nodes_corder_pa, vinth2p_nodes_pa,
    vinth2p_nodes_pa_c_in_uninit, vinth2p_nodes_pa_uninit,
};

use std::mem::MaybeUninit;

use skyborn_core::fast_math::{fast_ln_f64_hp, fast_ln_f64_hp_slice};
use skyborn_core::BackendFloat;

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
    fast_ln_f64_hp(fast_ln_f64_hp(pressure_mb + 2.72))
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
fn locate_bracketing_level_ordered(
    plev_out: f64,
    plevi: &[f64],
    is_ascending: bool,
) -> Option<usize> {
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
    lower + (upper - lower) * fast_ln_f64_hp(p_out / p_lower) / fast_ln_f64_hp(p_upper / p_lower)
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
        ALPHA_VINTH * fast_ln_f64_hp(plev_out / psfc_mb)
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
            RD_VINTH * (tprime0 - tstar) / phi_sfc * fast_ln_f64_hp(plev_out / psfc_mb)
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

    let ln_ratio = fast_ln_f64_hp(plev_out / psfc_mb);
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

// StridedSink removed (unused after C-order tiled strip optimization).

pub(super) trait F64OutSlot: Send {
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

pub(super) trait OutSlot<T: BackendFloat>: Send + Sync {
    fn put_f64(&mut self, val: f64);
    fn put_val(&mut self, val: T);
}

impl<T: BackendFloat> OutSlot<T> for T {
    #[inline(always)]
    fn put_f64(&mut self, val: f64) {
        *self = T::from_f64(val);
    }

    #[inline(always)]
    fn put_val(&mut self, val: T) {
        *self = val;
    }
}

impl<T: BackendFloat> OutSlot<T> for MaybeUninit<T> {
    #[inline(always)]
    fn put_f64(&mut self, val: f64) {
        self.write(T::from_f64(val));
    }

    #[inline(always)]
    fn put_val(&mut self, val: T) {
        self.write(val);
    }
}

struct ColScratch {
    plevi: Vec<f64>,
    plevi_ln: Vec<f64>,
    plevi_ll: Vec<f64>,
}

impl ColScratch {
    fn new(nlevi: usize, intyp: i32, precompute_ln: bool) -> Self {
        Self {
            plevi: vec![0.0; nlevi],
            plevi_ln: if intyp == 2 && precompute_ln {
                vec![0.0; nlevi]
            } else {
                Vec::new()
            },
            plevi_ll: if intyp == 3 {
                vec![0.0; nlevi]
            } else {
                Vec::new()
            },
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum OutputOrder {
    Ascending,
    Descending,
    Unordered,
}

pub(super) struct PreparedHybridLevels {
    pub scaled_a_mb: Vec<f64>,
    pub pure_pressure_ln: Vec<f64>,
    pub pure_top_count: usize,
    pub plevo_mb: Vec<f64>,
    pub plevo_ln: Vec<f64>,
    pub plevo_ll: Vec<f64>,
    pub order: OutputOrder,
}

#[inline(always)]
fn precompute_ln_slice(src: &[f64], dst: &mut [f64]) {
    fast_ln_f64_hp_slice(src, dst);
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn eval_bracket_value(
    intyp: i32,
    d_lo: f64,
    d_hi: f64,
    p_out: f64,
    p_lo: f64,
    p_hi: f64,
    p_out_ln: f64,
    plevi_ln: &[f64],
    plevo_ll_k: f64,
    plevi_ll: &[f64],
    kp: usize,
) -> f64 {
    match intyp {
        1 => interpolate_linear(d_lo, d_hi, p_out, p_lo, p_hi),
        2 => {
            if !plevi_ln.is_empty() {
                let ln_lo = plevi_ln[kp];
                let ln_hi = plevi_ln[kp + 1];
                d_lo + (d_hi - d_lo) * (p_out_ln - ln_lo) / (ln_hi - ln_lo)
            } else {
                interpolate_log(d_lo, d_hi, p_out, p_lo, p_hi)
            }
        }
        3 => interpolate_loglog_precomputed(
            d_lo,
            d_hi,
            plevo_ll_k,
            plevi_ll[kp],
            plevi_ll[kp + 1] - plevi_ll[kp],
        ),
        _ => unreachable!(),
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

#[inline]
#[allow(clippy::too_many_arguments)]
fn interp_hybrid_column_with_bufs<S: ColumnSource, D: ColumnSink>(
    src: &S,
    sink: &mut D,
    prep: &PreparedHybridLevels,
    hbcofb: &[f64],
    intyp: i32,
    psfc: f64,
    missing_rule: MissingRule,
    kxtrp: bool,
    ecmwf: Option<EcmwfParams>,
    plevi: &mut [f64],
    plevi_ln: &mut [f64],
    plevi_ll: &mut [f64],
) {
    let nlevo = prep.plevo_mb.len();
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
    let scaled_a_mb = &prep.scaled_a_mb;
    for k in 0..nlevi {
        plevi[k] = scaled_a_mb[k] + hbcofb[k] * psfc_mb;
    }

    let is_ascending = levels_ascending(plevi);
    let bottom_idx = lowest_model_level_index(plevi, is_ascending);
    let bottom_pair_idx = lowest_bracketing_level_index(plevi, is_ascending);
    let bottom_pressure = plevi[bottom_idx];

    if intyp == 2 && !plevi_ln.is_empty() {
        let top = prep.pure_top_count.min(nlevi);
        plevi_ln[..top].copy_from_slice(&prep.pure_pressure_ln[..top]);
        if top < nlevi {
            precompute_ln_slice(&plevi[top..nlevi], &mut plevi_ln[top..nlevi]);
        }
    } else if intyp == 3 {
        for k in 0..nlevi {
            plevi_ll[k] = double_log_pressure(plevi[k]);
        }
    }

    let max_kp = nlevi - 2;
    let mut kp_hint = match (is_ascending, prep.order) {
        (true, OutputOrder::Descending) | (false, OutputOrder::Ascending) => max_kp,
        _ => 0,
    };

    let plevo_mb = &prep.plevo_mb;
    let plevo_ln = &prep.plevo_ln;
    let plevo_ll = &prep.plevo_ll;

    if ecmwf.is_none() && prep.order != OutputOrder::Unordered && intyp == 1 {
        for (k, &p_out) in plevo_mb.iter().enumerate().take(nlevo) {
            let kp = if p_out > bottom_pressure {
                if !kxtrp {
                    sink.set_missing(k, missing_val);
                    continue;
                }
                bottom_pair_idx
            } else {
                match (is_ascending, prep.order) {
                    (true, OutputOrder::Descending) => {
                        while kp_hint > 0 && p_out <= plevi[kp_hint] {
                            kp_hint -= 1;
                        }
                        kp_hint
                    }
                    (true, OutputOrder::Ascending) => {
                        while kp_hint < max_kp && p_out > plevi[kp_hint + 1] {
                            kp_hint += 1;
                        }
                        kp_hint
                    }
                    (false, OutputOrder::Descending) => {
                        while kp_hint < max_kp && p_out < plevi[kp_hint + 1] {
                            kp_hint += 1;
                        }
                        kp_hint
                    }
                    (false, OutputOrder::Ascending) => {
                        while kp_hint > 0 && p_out >= plevi[kp_hint] {
                            kp_hint -= 1;
                        }
                        kp_hint
                    }
                    (_, OutputOrder::Unordered) => unreachable!(),
                }
            };
            let d_lo = src.get_f64(kp);
            let d_hi = src.get_f64(kp + 1);
            let p_lo = plevi[kp];
            let p_hi = plevi[kp + 1];
            sink.set_f64(
                k,
                (d_hi - d_lo).mul_add((p_out - p_lo) / (p_hi - p_lo), d_lo),
            );
        }
        return;
    }

    if ecmwf.is_none() && prep.order != OutputOrder::Unordered && intyp == 2 && !plevi_ln.is_empty()
    {
        for k in 0..nlevo {
            let p_out = plevo_mb[k];
            let kp = if p_out > bottom_pressure {
                if !kxtrp {
                    sink.set_missing(k, missing_val);
                    continue;
                }
                bottom_pair_idx
            } else {
                match (is_ascending, prep.order) {
                    (true, OutputOrder::Descending) => {
                        while kp_hint > 0 && p_out <= plevi[kp_hint] {
                            kp_hint -= 1;
                        }
                        kp_hint
                    }
                    (true, OutputOrder::Ascending) => {
                        while kp_hint < max_kp && p_out > plevi[kp_hint + 1] {
                            kp_hint += 1;
                        }
                        kp_hint
                    }
                    (false, OutputOrder::Descending) => {
                        while kp_hint < max_kp && p_out < plevi[kp_hint + 1] {
                            kp_hint += 1;
                        }
                        kp_hint
                    }
                    (false, OutputOrder::Ascending) => {
                        while kp_hint > 0 && p_out >= plevi[kp_hint] {
                            kp_hint -= 1;
                        }
                        kp_hint
                    }
                    (_, OutputOrder::Unordered) => unreachable!(),
                }
            };
            let d_lo = src.get_f64(kp);
            let d_hi = src.get_f64(kp + 1);
            let ln_lo = plevi_ln[kp];
            let ln_hi = plevi_ln[kp + 1];
            sink.set_f64(
                k,
                (d_hi - d_lo).mul_add((plevo_ln[k] - ln_lo) / (ln_hi - ln_lo), d_lo),
            );
        }
        return;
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
                    -1 => {
                        extrapolate_geopotential(ep.tbot, bottom_pressure, p_out, psfc_mb, ep.phis)
                    }
                    _ => src.get_f64(bottom_idx),
                };
                sink.set_f64(k, val);
                continue;
            }
            let kp = bottom_pair_idx;
            let d_lo = src.get_f64(kp);
            let d_hi = src.get_f64(kp + 1);
            let p_out_ln = if intyp == 2 { plevo_ln[k] } else { 0.0 };
            let p_out_ll = if intyp == 3 { plevo_ll[k] } else { 0.0 };
            let val = eval_bracket_value(
                intyp,
                d_lo,
                d_hi,
                p_out,
                plevi[kp],
                plevi[kp + 1],
                p_out_ln,
                plevi_ln,
                p_out_ll,
                plevi_ll,
                kp,
            );
            sink.set_f64(k, val);
        } else {
            let kp = match (is_ascending, prep.order) {
                (true, OutputOrder::Descending) => {
                    while kp_hint > 0 && p_out <= plevi[kp_hint] {
                        kp_hint -= 1;
                    }
                    kp_hint
                }
                (true, OutputOrder::Ascending) => {
                    while kp_hint < max_kp && p_out > plevi[kp_hint + 1] {
                        kp_hint += 1;
                    }
                    kp_hint
                }
                (false, OutputOrder::Descending) => {
                    while kp_hint < max_kp && p_out < plevi[kp_hint + 1] {
                        kp_hint += 1;
                    }
                    kp_hint
                }
                (false, OutputOrder::Ascending) => {
                    while kp_hint > 0 && p_out >= plevi[kp_hint] {
                        kp_hint -= 1;
                    }
                    kp_hint
                }
                (_, OutputOrder::Unordered) => {
                    let Some(found) = locate_bracketing_level_ordered(p_out, plevi, is_ascending)
                    else {
                        sink.set_missing(k, missing_val);
                        continue;
                    };
                    found
                }
            };
            let d_lo = src.get_f64(kp);
            let d_hi = src.get_f64(kp + 1);
            let p_out_ln = if intyp == 2 { plevo_ln[k] } else { 0.0 };
            let p_out_ll = if intyp == 3 { plevo_ll[k] } else { 0.0 };
            let val = eval_bracket_value(
                intyp,
                d_lo,
                d_hi,
                p_out,
                plevi[kp],
                plevi[kp + 1],
                p_out_ln,
                plevi_ln,
                p_out_ll,
                plevi_ll,
                kp,
            );
            sink.set_f64(k, val);
        }
    }
}

fn prepare_hybrid_pressure_vectors(
    hbcofa: &[f64],
    hbcofb: &[f64],
    p0: f64,
    plevo: &[f64],
    intyp: i32,
) -> Result<PreparedHybridLevels, String> {
    if hbcofa.len() != hbcofb.len() {
        return Err("hbcofa and hbcofb must have the same length".to_string());
    }
    let p0_mb = p0 * 0.01;
    let scaled_a_mb: Vec<f64> = hbcofa.iter().map(|&a| a * p0_mb).collect();
    let pure_top_count = hbcofb.iter().take_while(|&&b| b == 0.0).count();
    let pure_pressure_ln: Vec<f64> = scaled_a_mb[..pure_top_count]
        .iter()
        .map(|&a_mb| {
            if a_mb > 0.0 {
                fast_ln_f64_hp(a_mb)
            } else {
                0.0
            }
        })
        .collect();
    let plevo_mb: Vec<f64> = plevo.iter().map(|&p| p * 0.01).collect();
    let order = if plevo_mb.len() <= 1 || plevo_mb.windows(2).all(|w| w[0] <= w[1]) {
        OutputOrder::Ascending
    } else if plevo_mb.windows(2).all(|w| w[0] >= w[1]) {
        OutputOrder::Descending
    } else {
        OutputOrder::Unordered
    };
    let plevo_ln = if intyp == 2 {
        plevo_mb.iter().map(|&p| fast_ln_f64_hp(p)).collect()
    } else {
        Vec::new()
    };
    let plevo_ll = if intyp == 3 {
        plevo_mb.iter().map(|&p| double_log_pressure(p)).collect()
    } else {
        Vec::new()
    };
    Ok(PreparedHybridLevels {
        scaled_a_mb,
        pure_pressure_ln,
        pure_top_count,
        plevo_mb,
        plevo_ln,
        plevo_ll,
        order,
    })
}
