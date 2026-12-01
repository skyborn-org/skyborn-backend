//! Tropical cyclone potential intensity (PI) and Emanuel CAPE kernels.
//!
//! Pure-Rust implementation matching Kerry Emanuel's `pcmin_2013` /
//! `tropical_cyclone_potential_intensity.f90` algorithm with `f64` internal
//! moist-adiabatic ascent and `f32` outer PI iteration, parallelized across
//! spatial/temporal grid points via `rayon`.

pub(crate) mod fast_math;
mod gridded;
mod pcmin;
#[cfg(test)]
mod tests;

pub use gridded::{
    calculate_pi_4d_data_c_uninit, calculate_pi_4d_data_into, calculate_pi_4d_data_uninit,
    calculate_pi_4d_diagnostics_c_uninit, calculate_pi_4d_diagnostics_into,
    calculate_pi_4d_diagnostics_uninit, calculate_pi_4d_diagnostics_with_missing_c_uninit,
    calculate_pi_4d_diagnostics_with_missing_into,
    calculate_pi_4d_diagnostics_with_missing_uninit, calculate_pi_4d_with_missing_c_uninit,
    calculate_pi_4d_with_missing_into, calculate_pi_4d_with_missing_uninit,
    calculate_pi_gridded_data_c_uninit, calculate_pi_gridded_data_into,
    calculate_pi_gridded_data_uninit, calculate_pi_gridded_diagnostics_c_uninit,
    calculate_pi_gridded_diagnostics_into, calculate_pi_gridded_diagnostics_uninit,
    calculate_pi_gridded_diagnostics_with_missing_c_uninit,
    calculate_pi_gridded_diagnostics_with_missing_into,
    calculate_pi_gridded_diagnostics_with_missing_uninit,
    calculate_pi_gridded_with_missing_c_uninit, calculate_pi_gridded_with_missing_into,
    calculate_pi_gridded_with_missing_uninit,
};
pub use pcmin::{calculate_pi_profile_diagnostics, calculate_pi_single_profile, cape};

/// Missing/undefined sentinel value used by the GPI/PI kernels (`-9.99e33`).
pub const UNDEF: f32 = -9.99e33_f32;

/// Multiplier reflecting iterative CAPE cost per level when gating Rayon/GIL detach.
pub const GPI_WORK_FACTOR: usize = 8;

pub(super) const PA_TO_MB: f32 = 0.01_f32;
pub(super) const K_TO_C: f32 = -273.15_f32;
pub(super) const CKCD_SOLVER: f32 = 0.9_f32;

/// Output of a single-parcel Emanuel CAPE calculation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CapeResult {
    /// Convective available potential energy `[J kg^-1]`.
    pub cape: f32,
    /// Outflow temperature at the level of neutral buoyancy `[K]`.
    pub outflow_temp: f32,
    /// Outflow pressure level at the level of neutral buoyancy `[mb]`.
    pub outflow_level: f32,
    /// Convergence/status flag (`1` = success, `0` = invalid parcel, `2` = non-convergence).
    pub error_flag: i32,
}

/// Output of a single-profile potential intensity calculation without diagnostics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PiProfileResult {
    /// Minimum central pressure `[mb]` (or [`UNDEF`] if uncomputable).
    pub min_pressure: f32,
    /// Maximum sustained surface wind speed `[m s^-1]` (or [`UNDEF`] if uncomputable).
    pub max_wind: f32,
    /// Status flag (`1` = success, `0` = insufficient SST or CAPE input, `2` = non-convergence).
    pub error_flag: i32,
}

/// Output of a potential intensity calculation including logarithmic decomposition diagnostics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PiDiagnosticsResult {
    /// Minimum central pressure `[mb]` (or [`UNDEF`]).
    pub min_pressure: f32,
    /// Maximum sustained surface wind speed `[m s^-1]` (or [`UNDEF`]).
    pub max_wind: f32,
    /// Status flag (`1` = success, `0` = invalid/cold, `2` = non-convergence).
    pub error_flag: i32,
    /// Outflow temperature `[K]` (or [`UNDEF`]).
    pub outflow_temp: f32,
    /// Outflow pressure level `[mb]` (or [`UNDEF`]).
    pub outflow_level: f32,
    /// `ln(V_max^2)` (or [`UNDEF`]).
    pub lnpi: f32,
    /// `ln((SST - T0) / T0)` thermodynamic efficiency term (or [`UNDEF`]).
    pub lneff: f32,
    /// `lnpi - lneff - lnckcd` disequilibrium term (or [`UNDEF`]).
    pub lndiseq: f32,
    /// `ln(Ck / Cd)` (or [`UNDEF`] if `ckcd_in <= 0`).
    pub lnckcd: f32,
}
