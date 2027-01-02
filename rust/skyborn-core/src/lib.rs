//! Core traits and concurrency thresholds shared across pure-Rust `skyborn-*` crates.

use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock, RwLock};

pub mod alloc;
pub mod fast_math;
pub mod parallel;
pub mod precision;

pub use precision::BackendFloat;

/// Minimum scalar work elements before spinning up `rayon` parallel dispatch / GIL detach.
pub const PAR_WORK_THRESHOLD: usize = 16_384;

/// Return the default number of Rayon worker threads (from the global Rayon pool).
#[inline]
pub fn default_num_threads() -> usize {
    rayon::current_num_threads().max(1)
}

/// Upper bound on distinct cached pool thread counts (logical CPU count, at least global pool size).
#[inline]
pub fn max_pool_threads() -> usize {
    let logical = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);
    logical.max(default_num_threads()).max(1)
}

fn pool_cache() -> &'static RwLock<BTreeMap<usize, Arc<rayon::ThreadPool>>> {
    static CACHE: OnceLock<RwLock<BTreeMap<usize, Arc<rayon::ThreadPool>>>> = OnceLock::new();
    CACHE.get_or_init(|| RwLock::new(BTreeMap::new()))
}

fn get_or_create_pool(num_threads: usize) -> Result<Arc<rayon::ThreadPool>, String> {
    let target = num_threads.min(max_pool_threads()).max(1);

    // Fast path: read lock lookup.
    {
        let guard = pool_cache().read().unwrap_or_else(|e| e.into_inner());
        if let Some(pool) = guard.get(&target) {
            return Ok(Arc::clone(pool));
        }
    }

    // Slow path: build the pool outside the write lock, then insert if absent.
    let built = rayon::ThreadPoolBuilder::new()
        .num_threads(target)
        .thread_name(move |idx| format!("skyborn-w{target}-{idx}"))
        .build()
        .map(Arc::new)
        .map_err(|err| format!("failed to build Rayon thread pool ({target} threads): {err}"))?;

    let mut guard = pool_cache().write().unwrap_or_else(|e| e.into_inner());
    let entry = guard.entry(target).or_insert_with(|| Arc::clone(&built));
    Ok(Arc::clone(entry))
}

/// Execute `f` inside a cached bounded Rayon thread pool when `workers` is `Some(n)`,
/// or directly on the global Rayon pool with zero dispatch overhead when `workers` is `None`.
///
/// Rejects `Some(0)` with an error. Requests larger than [`max_pool_threads`] are clamped to
/// [`max_pool_threads`] so the cached pool map remains strictly bounded.
pub fn run_with_workers<F, R>(workers: Option<usize>, f: F) -> Result<R, String>
where
    F: FnOnce() -> R + Send,
    R: Send,
{
    match workers {
        None => Ok(f()),
        Some(0) => Err("workers must not be zero".to_string()),
        Some(n) => {
            let pool = get_or_create_pool(n)?;
            Ok(pool.install(f))
        }
    }
}

/// Infallible variant of [`run_with_workers`] for pre-validated worker counts.
///
/// Runs directly on the global Rayon pool when `workers` is `None` (or if pool creation fails).
#[inline]
pub fn run_with_workers_or_fallback<F, R>(workers: Option<usize>, f: F) -> R
where
    F: FnOnce() -> R + Send,
    R: Send,
{
    match workers {
        None => f(),
        Some(0) => f(),
        Some(n) => match get_or_create_pool(n) {
            Ok(pool) => pool.install(f),
            Err(_) => f(),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_run_with_workers_none_uses_global_pool() {
        let global_threads = rayon::current_num_threads();
        let observed = run_with_workers(None, rayon::current_num_threads);
        assert_eq!(observed, Ok(global_threads));
    }

    #[test]
    fn test_run_with_workers_zero_rejected() {
        let res = run_with_workers(Some(0), || 42usize);
        assert!(res.is_err());
    }

    #[test]
    fn test_run_with_workers_scoped_and_cached() {
        let t1 = run_with_workers(Some(1), rayon::current_num_threads);
        assert_eq!(t1, Ok(1));

        let expected_two = 2usize.min(max_pool_threads());
        let t2 = run_with_workers(Some(2), rayon::current_num_threads);
        assert_eq!(t2, Ok(expected_two));

        // Oversized request is clamped to max_pool_threads and cached.
        let t_big = run_with_workers(Some(10_000), rayon::current_num_threads);
        assert_eq!(t_big, Ok(max_pool_threads()));

        let cache_len = pool_cache().read().unwrap_or_else(|e| e.into_inner()).len();
        assert!(cache_len <= max_pool_threads());
    }
}
