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
mod qz;

#[cfg(test)]
mod tests;

pub use baroc::{
    dbaroc_growth_rate_1d, dbaroc_growth_rate_profiles,
    dbaroc_growth_rate_profiles_layout_uninit, finalize_baroc_growth,
};
pub use barot::{
    apply_centered_running_mean, dbarot_growth_rate_1d, finalize_barot_growth,
    interp_pressure_profile_no_extrap,
};
pub use qz::{epslon, generalized_eig_max_imag, qzhes, qzit, qzval};

use std::f64::consts::PI;
use std::mem::MaybeUninit;

use rayon::prelude::*;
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

pub(super) const DEG_TO_RAD: f64 = PI / 180.0;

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
    pub(super) fn copy_column_into(&self, col: usize, dst: &mut Vec<f64>) {
        dst.resize(self.nlev, 0.0);
        if self.is_f_order {
            let start = col * self.nlev;
            dst.copy_from_slice(&self.data[start..start + self.nlev]);
        } else {
            let stride = self.nprofile;
            for (lev, slot) in dst.iter_mut().enumerate() {
                *slot = self.data[lev * stride + col];
            }
        }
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

/// Reusable scratch matrices for solving `n x n` generalized QZ eigenproblems.
#[derive(Clone, Debug, Default)]
pub(super) struct QzScratch {
    n: usize,
    a: Vec<f64>,
    b: Vec<f64>,
    alfr: Vec<f64>,
    alfi: Vec<f64>,
    beta: Vec<f64>,
}

impl QzScratch {
    pub(super) fn with_order(n: usize) -> Self {
        let nn = n * n;
        Self {
            n,
            a: vec![0.0; nn],
            b: vec![0.0; nn],
            alfr: vec![0.0; n],
            alfi: vec![0.0; n],
            beta: vec![0.0; n],
        }
    }

    pub(super) fn ensure_order(&mut self, n: usize) {
        self.n = n;
        let nn = n * n;
        if self.a.len() < nn {
            self.a.resize(nn, 0.0);
        }
        if self.b.len() < nn {
            self.b.resize(nn, 0.0);
        }
        if self.alfr.len() < n {
            self.alfr.resize(n, 0.0);
        }
        if self.alfi.len() < n {
            self.alfi.resize(n, 0.0);
        }
        if self.beta.len() < n {
            self.beta.resize(n, 0.0);
        }
    }
}

/// Scratch buffers used by `dbaroc_growth_rate_1d_impl`, kept disjoint from
/// profile-interpolation buffers so `solve_one_profile` can borrow both cleanly.
#[derive(Clone, Debug, Default)]
pub(super) struct Baroc1dScratch {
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
    pub(super) qz: QzScratch,
}

impl Baroc1dScratch {
    pub(super) fn with_capacities(nlev_out: usize, wavenumber_count: usize) -> Self {
        let off = nlev_out.saturating_sub(1);
        Self {
            dz1: Vec::with_capacity(off),
            dz2: Vec::with_capacity(nlev_out),
            rho: Vec::with_capacity(nlev_out),
            nz: Vec::with_capacity(off),
            a_diag_linear: Vec::with_capacity(nlev_out),
            a_lower_coeff: Vec::with_capacity(off),
            a_upper_coeff: Vec::with_capacity(off),
            b_diag_base: Vec::with_capacity(nlev_out),
            b_lower_coeff: Vec::with_capacity(off),
            b_upper_coeff: Vec::with_capacity(off),
            growth: Vec::with_capacity(wavenumber_count),
            growth_smoothed: Vec::with_capacity(wavenumber_count),
            qz: QzScratch::with_order(nlev_out),
        }
    }
}

/// Reusable thread-local scratch workspace for batched baroclinic growth-rate profiles.
///
/// Pre-allocating one `BarocProfileScratch` per Rayon worker avoids per-profile and
/// per-wavenumber heap allocations during [`dbaroc_growth_rate_profiles`].
#[derive(Clone, Debug, Default)]
pub struct BarocProfileScratch {
    pub(super) pressure_work: Vec<f64>,
    pub(super) values_work: Vec<f64>,
    pub(super) u_in_col: Vec<f64>,
    pub(super) t_in_col: Vec<f64>,
    pub(super) p_target_col: Vec<f64>,
    pub(super) u_solver: Vec<f64>,
    pub(super) temperature_solver: Vec<f64>,
    pub(super) theta_solver: Vec<f64>,
    pub(super) baroc_1d: Baroc1dScratch,
}

impl BarocProfileScratch {
    /// Creates a scratch workspace pre-sized for profiles with `nlev_in` source levels,
    /// `nlev_out` solver levels, and `wavenumber_count` zonal wavenumber samples.
    pub fn with_capacities(nlev_in: usize, nlev_out: usize, wavenumber_count: usize) -> Self {
        Self {
            pressure_work: Vec::with_capacity(nlev_in),
            values_work: Vec::with_capacity(nlev_in),
            u_in_col: Vec::with_capacity(nlev_in),
            t_in_col: Vec::with_capacity(nlev_in),
            p_target_col: Vec::with_capacity(nlev_out),
            u_solver: Vec::with_capacity(nlev_out),
            temperature_solver: Vec::with_capacity(nlev_out),
            theta_solver: Vec::with_capacity(nlev_out),
            baroc_1d: Baroc1dScratch::with_capacities(nlev_out, wavenumber_count),
        }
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

/// Assembles and solves the tridiagonal generalized eigenproblem `A(k) psi = lambda B(k) psi`
/// at wavenumber `kval`, returning `Some(max_imag)` when `generalized_eig_max_imag` succeeds.
#[allow(clippy::too_many_arguments)]
#[inline]
fn solve_tridiag_mode_at_k(
    n_order: usize,
    u: &[f64],
    a_diag_linear: &[f64],
    a_lower_coeff: &[f64],
    a_upper_coeff: &[f64],
    b_diag_base: &[f64],
    b_lower_coeff: &[f64],
    b_upper_coeff: &[f64],
    kval: f64,
    qz: &mut QzScratch,
) -> Option<f64> {
    let nn = n_order * n_order;
    qz.ensure_order(n_order);
    let a = &mut qz.a[..nn];
    let b = &mut qz.b[..nn];
    a.fill(0.0);
    b.fill(0.0);

    let kval2 = kval * kval;
    let kval3 = kval2 * kval;

    for n in 0..n_order {
        let diag = n * n_order + n;
        a[diag] = kval * a_diag_linear[n] - kval3 * u[n];
        b[diag] = b_diag_base[n] - kval2;
    }
    for n in 0..n_order - 1 {
        let lower = n * n_order + (n + 1);
        let upper = (n + 1) * n_order + n;
        a[lower] = kval * a_lower_coeff[n];
        a[upper] = kval * a_upper_coeff[n];
        b[lower] = b_lower_coeff[n];
        b[upper] = b_upper_coeff[n];
    }

    let (max_imag, info) = generalized_eig_max_imag(
        n_order,
        a,
        b,
        &mut qz.alfr[..n_order],
        &mut qz.alfi[..n_order],
        &mut qz.beta[..n_order],
    )
    .ok()?;
    if info == 0 {
        Some(max_imag)
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn solve_wavenumber_spectrum(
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
    qz_seq: Option<&mut QzScratch>,
) {
    let nw = growth.len();
    growth.fill(f64::NAN);

    let use_par = qz_seq.is_none()
        && nw >= 2
        && nw
            .saturating_mul(n_order)
            .saturating_mul(n_order)
            >= PAR_WORK_THRESHOLD;

    if use_par {
        growth.par_iter_mut().enumerate().for_each_init(
            || QzScratch::with_order(n_order),
            |qz, (k, slot)| {
                let kval = (k as f64) * wavenumber_factor;
                if let Some(g) = solve_tridiag_mode_at_k(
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
            },
        );
    } else {
        let mut owned_qz;
        let qz = match qz_seq {
            Some(s) => s,
            None => {
                owned_qz = QzScratch::with_order(n_order);
                &mut owned_qz
            }
        };
        for (k, slot) in growth.iter_mut().enumerate() {
            let kval = (k as f64) * wavenumber_factor;
            if let Some(g) = solve_tridiag_mode_at_k(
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
