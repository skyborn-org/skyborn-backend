//! Pure-Rust surface-based and most-unstable CAPE/CIN, LCL, parcel profile, and MUP kernels.
//!
//! Preserves 1:1 numerical parity with `src/skybornbackend/calc/cape/fortran/cape.f90`
//! (Bolton LCL, fixed-step RK4 moist pseudo-adiabat, MetPy `which_lfc='bottom'` /
//! `which_el='top'` zero-crossing log-pressure integration).

mod grid;
mod profile;
#[cfg(test)]
mod tests;

pub use crate::GridInput3D;
pub use grid::{
    cape_grid_into_uninit, cape_grid_with_order, most_unstable_parcel_grid_into_uninit,
    most_unstable_parcel_grid_with_order, mucape_grid_into_uninit, mucape_grid_with_order,
    parcel_profile_grid_into_uninit, parcel_profile_grid_with_order,
};
pub use profile::{
    cape_profile, most_unstable_parcel, mucape_profile, parcel_profile_into_uninit,
};

pub(super) const STACK_LEVELS: usize = crate::common::INLINE_LEVELS;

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
