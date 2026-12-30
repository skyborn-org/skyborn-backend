//! Shared checked-size and fallible allocation helpers for `skyborn-*` crates.
//!
//! Callers across the PyO3 FFI boundary can pass untrusted scalar sizes (such as Lanczos filter
//! window lengths). Using [`try_vec_filled`] and [`try_vec_with_capacity`] ensures that allocation
//! failures return a catchable error (mapped to Python `MemoryError`) instead of aborting the
//! host process with `SIGABRT`.

/// Error returned when a checked size calculation overflows or heap allocation fails.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AllocError {
    /// Checked arithmetic overflowed `usize` or exceeded an explicit size cap.
    SizeOverflow,
    /// The global allocator could not reserve the requested capacity.
    AllocationFailed,
}

/// Fallibly allocate a `Vec<T>` of length `len` filled with `val` using [`Vec::try_reserve_exact`].
///
/// Resizes only once after `try_reserve_exact` succeeds so the hot path incurs no extra
/// reallocation overhead.
#[inline]
pub fn try_vec_filled<T: Clone>(val: T, len: usize) -> Result<Vec<T>, AllocError> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|_| AllocError::AllocationFailed)?;
    v.resize(len, val);
    Ok(v)
}

/// Fallibly allocate an empty `Vec<T>` with exact capacity `cap` using [`Vec::try_reserve_exact`].
#[inline]
pub fn try_vec_with_capacity<T>(cap: usize) -> Result<Vec<T>, AllocError> {
    let mut v = Vec::new();
    v.try_reserve_exact(cap)
        .map_err(|_| AllocError::AllocationFailed)?;
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_try_vec_helpers_ok_and_oom() {
        let filled = try_vec_filled(2.5_f64, 8).unwrap();
        assert_eq!(filled.len(), 8);
        assert!(filled.iter().all(|&v| v == 2.5));

        let cap = try_vec_with_capacity::<f64>(16).unwrap();
        assert!(cap.is_empty());
        assert!(cap.capacity() >= 16);

        assert_eq!(
            try_vec_filled(0.0_f64, usize::MAX / 8),
            Err(AllocError::AllocationFailed)
        );
        assert_eq!(
            try_vec_with_capacity::<f64>(usize::MAX / 8),
            Err(AllocError::AllocationFailed)
        );
    }
}
