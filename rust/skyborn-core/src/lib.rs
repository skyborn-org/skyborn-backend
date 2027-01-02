//! Core traits and concurrency thresholds shared across pure-Rust `skyborn-*` crates.

pub mod alloc;
pub mod fast_math;
pub mod parallel;
pub mod precision;

pub use parallel::{
    default_num_threads, max_pool_threads, run_with_workers, run_with_workers_or_fallback,
};
pub use precision::BackendFloat;

/// Minimum scalar work elements before spinning up `rayon` parallel dispatch / GIL detach.
pub const PAR_WORK_THRESHOLD: usize = 16_384;
