//! Pure-Rust Chemke-style barotropic and baroclinic normal-mode growth-rate kernels.
//!
//! Provides exact Pure-Rust ports of:
//! - EISPACK QZ generalized-eigenvalue routines ([`epslon`], [`qzhes`], [`qzit`], [`qzval`])
//! - [`dbarot_growth_rate_1d`]: barotropic growth-rate solver across 200 zonal wavenumbers
//! - [`dbaroc_growth_rate_1d`]: baroclinic growth-rate solver with optional spectrum smoothing
//! - [`dbaroc_growth_rate_profiles`] / [`dbaroc_growth_rate_profiles_layout_uninit`]:
//!   `rayon`-parallel batched baroclinic growth-rate solver with thread-local scratch matrices.

mod baroc;
mod barot;
mod eig;
mod qz;

#[cfg(test)]
mod tests;

pub use baroc::{
    dbaroc_growth_rate_1d, dbaroc_growth_rate_profiles, dbaroc_growth_rate_profiles_layout_uninit,
};
pub use barot::{dbarot_growth_rate_1d, finalize_barot_growth};
pub use qz::{epslon, generalized_eig_max_imag, qzhes, qzit, qzval};

use std::f64::consts::PI;
use std::mem::MaybeUninit;

use eig::{solve_tridiag_mode_fast, FastEigScratch};

use skyborn_core::alloc::try_vec_with_capacity;
use skyborn_core::parallel::{par_for_each_init, DisjointChunksMut};
use skyborn_core::PAR_WORK_THRESHOLD;

/// Earth's angular rotation rate in `s^-1`.
pub const OMEGA: f64 = 7.292e-5;
/// Mean Earth radius in meters.
pub const RADIUS: f64 = 6.371e6;
/// Specific gas constant of dry air in `J kg^-1 K^-1`.
pub const GAS_CONSTANT_DRY: f64 = 287.04;
/// Specific heat capacity of dry air at constant pressure in `J kg^-1 K^-1`.
pub const HEAT_CAPACITY: f64 = 1004.7;
/// Poisson constant `R_d / c_p`.
pub const KAPPA: f64 = GAS_CONSTANT_DRY / HEAT_CAPACITY;
/// Standard reference pressure in Pascals (`1000 hPa`).
pub const REFERENCE_PRESSURE_PA: f64 = 1.0e5;
/// High-resolution zonal wavenumber step in `m^-1`.
pub const WAVENUMBER_STEP: f64 = 1.0e-7;
/// Number of wavenumbers sampled by [`dbarot_growth_rate_1d`].
pub const NWAVENUMBERS: usize = 200;
/// Upper bound on `wavenumber_count` accepted by baroclinic growth-rate solvers.
///
/// Typical scientific workloads use `200` (high-resolution mode) or `round(nlon / 3)`
/// (low-resolution mode). Bounding `wavenumber_count` prevents unbounded scratch allocations
/// across the FFI boundary.
pub const MAX_WAVENUMBER_COUNT: i32 = 1_000_000;
/// Error message prefix used for fallible scratch-buffer allocation failures.
pub const ALLOC_ERROR_PREFIX: &str = "memory allocation failed:";

pub(super) const DEG_TO_RAD: f64 = PI / 180.0;

/// Returns `true` when an error message originated from a fallible scratch allocation failure.
#[inline]
pub fn is_alloc_error(msg: &str) -> bool {
    msg.starts_with(ALLOC_ERROR_PREFIX)
}

/// Validates that `wavenumber_count` does not exceed [`MAX_WAVENUMBER_COUNT`].
///
/// Values `< 2` are allowed here so the solver preserves its legacy `ier = 3` return code.
#[inline]
pub fn validate_wavenumber_count(wavenumber_count: i32) -> Result<(), String> {
    if wavenumber_count > MAX_WAVENUMBER_COUNT {
        return Err(format!(
            "wavenumber_count ({wavenumber_count}) exceeds maximum allowed value ({MAX_WAVENUMBER_COUNT})"
        ));
    }
    Ok(())
}

#[inline]
pub(super) fn alloc_error_msg(label: &str, elems: usize) -> String {
    format!("{ALLOC_ERROR_PREFIX} unable to reserve {elems} elements for {label}")
}

#[inline]
pub(super) fn try_vec_cap<T>(cap: usize, label: &str) -> Result<Vec<T>, String> {
    try_vec_with_capacity(cap).map_err(|_| alloc_error_msg(label, cap))
}

#[inline]
pub(super) fn try_resize_vec<T: Clone>(
    vec: &mut Vec<T>,
    new_len: usize,
    value: T,
    label: &str,
) -> Result<(), String> {
    if new_len > vec.capacity() {
        vec.try_reserve_exact(new_len - vec.len())
            .map_err(|_| alloc_error_msg(label, new_len))?;
    }
    vec.resize(new_len, value);
    Ok(())
}

/// Describes a borrowed 2D `(nlev, nprofile)` matrix in either Fortran or C memory order.
#[derive(Clone, Copy, Debug)]
pub struct ProfileMatrixView<'a> {
    /// Flat contiguous backing buffer of length `nlev * nprofile`.
    pub data: &'a [f64],
    /// Number of vertical levels (leading dimension in logical `(nlev, nprofile)` shape).
    pub nlev: usize,
    /// Number of independent atmospheric profiles (trailing dimension).
    pub nprofile: usize,
    /// `true` when `data` is column-major (Fortran order: level is contiguous);
    /// `false` when `data` is row-major (C order: profile is contiguous).
    pub is_f_order: bool,
}

impl<'a> ProfileMatrixView<'a> {
    /// Creates a Fortran-order (column-major) view of `(nlev, nprofile)`.
    #[inline]
    pub fn from_f_order(data: &'a [f64], nlev: usize, nprofile: usize) -> Self {
        Self {
            data,
            nlev,
            nprofile,
            is_f_order: true,
        }
    }

    #[inline]
    pub(super) fn validate(&self, name: &str) -> Result<(), String> {
        let expected = self
            .nlev
            .checked_mul(self.nprofile)
            .ok_or_else(|| format!("{name} size overflow"))?;
        if self.data.len() != expected {
            return Err(format!(
                "{name} buffer length {} does not match nlev * nprofile ({expected})",
                self.data.len()
            ));
        }
        Ok(())
    }

    #[inline]
    pub(super) fn copy_column_into(&self, col: usize, dst: &mut Vec<f64>) -> Result<(), String> {
        try_resize_vec(dst, self.nlev, 0.0, "profile column buffer")?;
        if self.is_f_order {
            let start = col * self.nlev;
            dst.copy_from_slice(&self.data[start..start + self.nlev]);
        } else {
            let stride = self.nprofile;
            for (lev, slot) in dst.iter_mut().enumerate() {
                *slot = self.data[lev * stride + col];
            }
        }
        Ok(())
    }
}

/// Trait unifying writes to initialized slices and [`MaybeUninit`] NumPy buffers.
pub(super) trait OutSlot<T>: Send {
    fn put(&mut self, val: T);
}

impl<T: Send> OutSlot<T> for T {
    #[inline(always)]
    fn put(&mut self, val: T) {
        *self = val;
    }
}

impl<T: Send> OutSlot<T> for MaybeUninit<T> {
    #[inline(always)]
    fn put(&mut self, val: T) {
        self.write(val);
    }
}

/// Scratch buffers used by `dbaroc_growth_rate_1d_impl`, kept disjoint from
/// profile-interpolation buffers so `solve_one_profile` can borrow both cleanly.
#[derive(Clone, Debug, Default)]
pub(in crate::growth_rate) struct Baroc1dScratch {
    pub(super) dz1: Vec<f64>,
    pub(super) dz2: Vec<f64>,
    pub(super) rho: Vec<f64>,
    pub(super) nz: Vec<f64>,
    pub(super) a_diag_linear: Vec<f64>,
    pub(super) a_lower_coeff: Vec<f64>,
    pub(super) a_upper_coeff: Vec<f64>,
    pub(super) b_diag_base: Vec<f64>,
    pub(super) b_lower_coeff: Vec<f64>,
    pub(super) b_upper_coeff: Vec<f64>,
    pub(super) growth: Vec<f64>,
    pub(super) growth_smoothed: Vec<f64>,
    pub(super) qz: FastEigScratch,
}

impl Baroc1dScratch {
    pub(super) fn with_capacities(
        nlev_out: usize,
        wavenumber_count: usize,
    ) -> Result<Self, String> {
        let off = nlev_out.saturating_sub(1);
        Ok(Self {
            dz1: try_vec_cap(off, "Baroc1dScratch::dz1")?,
            dz2: try_vec_cap(nlev_out, "Baroc1dScratch::dz2")?,
            rho: try_vec_cap(nlev_out, "Baroc1dScratch::rho")?,
            nz: try_vec_cap(off, "Baroc1dScratch::nz")?,
            a_diag_linear: try_vec_cap(nlev_out, "Baroc1dScratch::a_diag_linear")?,
            a_lower_coeff: try_vec_cap(off, "Baroc1dScratch::a_lower_coeff")?,
            a_upper_coeff: try_vec_cap(off, "Baroc1dScratch::a_upper_coeff")?,
            b_diag_base: try_vec_cap(nlev_out, "Baroc1dScratch::b_diag_base")?,
            b_lower_coeff: try_vec_cap(off, "Baroc1dScratch::b_lower_coeff")?,
            b_upper_coeff: try_vec_cap(off, "Baroc1dScratch::b_upper_coeff")?,
            growth: try_vec_cap(wavenumber_count, "Baroc1dScratch::growth")?,
            growth_smoothed: try_vec_cap(wavenumber_count, "Baroc1dScratch::growth_smoothed")?,
            qz: FastEigScratch::try_with_order(nlev_out)?,
        })
    }
}

/// Reusable thread-local scratch workspace for batched baroclinic growth-rate profiles.
///
/// Pre-allocating one `BarocProfileScratch` per Rayon worker avoids per-profile and
/// per-wavenumber heap allocations during [`dbaroc_growth_rate_profiles`].
#[derive(Clone, Debug, Default)]
pub struct BarocProfileScratch {
    pub(super) u_in_col: Vec<f64>,
    pub(super) t_in_col: Vec<f64>,
    pub(super) p_target_col: Vec<f64>,
    pub(super) u_solver: Vec<f64>,
    pub(super) temperature_solver: Vec<f64>,
    pub(super) theta_solver: Vec<f64>,
    pub(in crate::growth_rate) baroc_1d: Baroc1dScratch,
}

impl BarocProfileScratch {
    /// Creates a scratch workspace pre-sized for profiles with `nlev_in` source levels,
    /// `nlev_out` solver levels, and `wavenumber_count` zonal wavenumber samples.
    ///
    /// Returns an error prefixed with [`ALLOC_ERROR_PREFIX`] if any scratch buffer
    /// cannot be reserved.
    pub fn with_capacities(
        nlev_in: usize,
        nlev_out: usize,
        wavenumber_count: usize,
    ) -> Result<Self, String> {
        Ok(Self {
            u_in_col: try_vec_cap(nlev_in, "BarocProfileScratch::u_in_col")?,
            t_in_col: try_vec_cap(nlev_in, "BarocProfileScratch::t_in_col")?,
            p_target_col: try_vec_cap(nlev_out, "BarocProfileScratch::p_target_col")?,
            u_solver: try_vec_cap(nlev_out, "BarocProfileScratch::u_solver")?,
            temperature_solver: try_vec_cap(nlev_out, "BarocProfileScratch::temperature_solver")?,
            theta_solver: try_vec_cap(nlev_out, "BarocProfileScratch::theta_solver")?,
            baroc_1d: Baroc1dScratch::with_capacities(nlev_out, wavenumber_count)?,
        })
    }
}

#[inline]
pub(super) fn max_non_nan(values: &[f64]) -> Option<f64> {
    let mut best = f64::NAN;
    let mut has_valid = false;
    for &v in values {
        if v.is_nan() {
            continue;
        }
        if !has_valid {
            best = v;
            has_valid = true;
        } else if v > best {
            best = v;
        }
    }
    if has_valid {
        Some(best)
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
pub(in crate::growth_rate) fn solve_wavenumber_spectrum(
    n_order: usize,
    u: &[f64],
    a_diag_linear: &[f64],
    a_lower_coeff: &[f64],
    a_upper_coeff: &[f64],
    b_diag_base: &[f64],
    b_lower_coeff: &[f64],
    b_upper_coeff: &[f64],
    wavenumber_factor: f64,
    growth: &mut [f64],
    qz_seq: Option<&mut FastEigScratch>,
) {
    let nw = growth.len();
    growth.fill(f64::NAN);
    if nw == 0 {
        return;
    }

    // Fast path for k == 0: A(0) = 0, so generalized eigenvalues have zero imaginary part
    // whenever B(0) is finite and has at least one nonzero entry.
    let b0_all_finite = b_diag_base.iter().all(|v| v.is_finite())
        && b_lower_coeff.iter().all(|v| v.is_finite())
        && b_upper_coeff.iter().all(|v| v.is_finite());
    let b0_has_nonzero = b_diag_base.iter().any(|&v| v != 0.0)
        || b_lower_coeff.iter().any(|&v| v != 0.0)
        || b_upper_coeff.iter().any(|&v| v != 0.0);
    if b0_all_finite && b0_has_nonzero {
        growth[0] = 0.0;
    }

    let use_par = qz_seq.is_none()
        && nw >= 2
        && nw.saturating_mul(n_order).saturating_mul(n_order) >= PAR_WORK_THRESHOLD;

    if use_par {
        let rest = &mut growth[1..];
        let chunk_k = (rest.len() / 16).clamp(1, 16);
        let chunks = DisjointChunksMut::new(rest, chunk_k);
        par_for_each_init(
            chunks.len(),
            || FastEigScratch::with_order(n_order),
            |qz, chunk_idx| {
                let chunk = chunks.take(chunk_idx);
                let k_start = 1 + chunk_idx * chunk_k;
                for (local, slot) in chunk.iter_mut().enumerate() {
                    let k = k_start + local;
                    let kval = (k as f64) * wavenumber_factor;
                    if let Some(g) = solve_tridiag_mode_fast(
                        n_order,
                        u,
                        a_diag_linear,
                        a_lower_coeff,
                        a_upper_coeff,
                        b_diag_base,
                        b_lower_coeff,
                        b_upper_coeff,
                        kval,
                        qz,
                    ) {
                        *slot = g;
                    }
                }
            },
        );
    } else {
        let mut owned_qz;
        let qz = match qz_seq {
            Some(s) => s,
            None => {
                owned_qz = FastEigScratch::with_order(n_order);
                &mut owned_qz
            }
        };
        for (offset, slot) in growth[1..].iter_mut().enumerate() {
            let k = 1 + offset;
            let kval = (k as f64) * wavenumber_factor;
            if let Some(g) = solve_tridiag_mode_fast(
                n_order,
                u,
                a_diag_linear,
                a_lower_coeff,
                a_upper_coeff,
                b_diag_base,
                b_lower_coeff,
                b_upper_coeff,
                kval,
                qz,
            ) {
                *slot = g;
            }
        }
    }
}
