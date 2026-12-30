//! Core traits and concurrency thresholds shared across pure-Rust `skyborn-*` crates.

pub mod alloc;
pub mod fast_math;
pub mod precision;

pub use precision::BackendFloat;

/// Minimum scalar work elements before spinning up `rayon` parallel dispatch / GIL detach.
pub const PAR_WORK_THRESHOLD: usize = 16_384;
