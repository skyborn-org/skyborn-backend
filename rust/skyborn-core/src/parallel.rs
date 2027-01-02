//! Centralized type-erased Rayon dispatch primitives shared across `skyborn-*` crates.
//!
//! Isolates all `rayon::` usage behind `#[inline(never)]` non-generic boundaries so caller
//! monomorphizations never duplicate parallel scheduler, work-stealing, or zip-adapter
//! machinery.

use std::cell::UnsafeCell;
use std::collections::BTreeMap;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

/// Return the active Rayon thread-pool width (at least `1`).
#[inline]
pub fn current_num_threads() -> usize {
    rayon::current_num_threads().max(1)
}

/// Return the default number of Rayon worker threads (from the global Rayon pool).
#[inline]
pub fn default_num_threads() -> usize {
    current_num_threads()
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

/// Non-generic type-erased `ThreadPool::install` boundary so caller closures never monomorphize
/// Rayon pool installation machinery across crates.
#[inline(never)]
fn install_on_pool_erased(num_threads: usize, f: &mut (dyn FnMut() + Send)) -> Result<(), String> {
    let pool = get_or_create_pool(num_threads)?;
    pool.install(|| f());
    Ok(())
}

/// Non-generic type-erased `ThreadPool::install` with inline fallback if pool creation fails.
#[inline(never)]
fn install_on_pool_or_inline_erased(num_threads: usize, f: &mut (dyn FnMut() + Send)) {
    match get_or_create_pool(num_threads) {
        Ok(pool) => pool.install(|| f()),
        Err(_) => f(),
    }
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
            let mut slot_f = Some(f);
            let mut slot_out = MaybeUninit::<R>::uninit();
            let mut thunk = || {
                if let Some(cb) = slot_f.take() {
                    slot_out.write(cb());
                }
            };
            install_on_pool_erased(n, &mut thunk)?;
            // SAFETY: `install_on_pool_erased` returns `Ok(())` only after `pool.install`
            // finishes invoking `thunk` exactly once without panicking.
            Ok(unsafe { slot_out.assume_init() })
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
        None | Some(0) => f(),
        Some(n) => {
            let mut slot_f = Some(f);
            let mut slot_out = MaybeUninit::<R>::uninit();
            let mut thunk = || {
                if let Some(cb) = slot_f.take() {
                    slot_out.write(cb());
                }
            };
            install_on_pool_or_inline_erased(n, &mut thunk);
            // SAFETY: `install_on_pool_or_inline_erased` invokes `thunk` exactly once before
            // returning normally (either via `pool.install` or inline fallback).
            unsafe { slot_out.assume_init() }
        }
    }
}

/// Single `#[inline(never)]` binary-split `rayon::join` range dispatcher for the workspace.
///
/// Splits `[start, end)` recursively until each leaf spans at most `grain` indices, preserving
/// contiguous cache-line and NUMA locality with zero atomic index contention.
#[inline(never)]
fn split_range(start: usize, end: usize, grain: usize, f: &(dyn Fn(usize, usize) + Sync)) {
    let len = end - start;
    if len <= grain || len <= 1 {
        f(start, end);
        return;
    }
    let mid = start + len / 2;
    rayon::join(
        || split_range(start, mid, grain, f),
        || split_range(mid, end, grain, f),
    );
}

#[inline]
fn range_grain(len: usize, n_workers: usize) -> usize {
    len.div_ceil(n_workers.saturating_mul(2)).max(1)
}

/// Cache-line-isolated scratch slot (128 B guards against both 64 B lines and adjacent-line
/// spatial prefetchers).
#[repr(align(128))]
struct ScratchSlot<S> {
    busy: AtomicBool,
    data: UnsafeCell<Option<S>>,
}

/// Lock-free `O(num_threads)` per-worker scratch pool keyed by `rayon::current_thread_index()`.
///
/// Moves the leased scratch value onto the worker's stack for the duration of the leaf so no
/// shared heap cache lines bounce during inner loops, with stack-local fallback for nested or
/// external calls.
struct ScratchPool<S: Send, Init: Fn() -> S + Sync> {
    slots: Box<[ScratchSlot<S>]>,
    init: Init,
}

// SAFETY: `ScratchSlot::busy` grants exclusive access to `data` via `swap(true, Acquire)`
// until `ScratchLease::drop` restores `data` and stores `false` (Release). `S: Send` permits
// dropping unleased slots on the calling thread after `rayon::join`.
unsafe impl<S: Send, Init: Fn() -> S + Sync> Sync for ScratchPool<S, Init> {}

struct ScratchLease<'a, S: Send> {
    slot: Option<&'a ScratchSlot<S>>,
    value: Option<S>,
}

impl<S: Send> ScratchLease<'_, S> {
    #[inline]
    fn get_mut(&mut self) -> Option<&mut S> {
        self.value.as_mut()
    }
}

impl<S: Send> Drop for ScratchLease<'_, S> {
    fn drop(&mut self) {
        if let Some(slot) = self.slot {
            // SAFETY: `self` exclusively holds `slot.busy == true` until the Release store below.
            unsafe {
                *slot.data.get() = self.value.take();
            }
            slot.busy.store(false, Ordering::Release);
        }
    }
}

impl<S: Send, Init: Fn() -> S + Sync> ScratchPool<S, Init> {
    fn new(n_workers: usize, init: Init) -> Self {
        let cap = n_workers.max(1);
        let slots = (0..cap)
            .map(|_| ScratchSlot {
                busy: AtomicBool::new(false),
                data: UnsafeCell::new(None),
            })
            .collect();
        Self { slots, init }
    }

    #[inline]
    fn acquire(&self) -> ScratchLease<'_, S> {
        if let Some(tid) = rayon::current_thread_index() {
            if let Some(slot) = self.slots.get(tid) {
                if !slot.busy.swap(true, Ordering::Acquire) {
                    // Arm the lease immediately so `slot.busy` resets even if `self.init` panics.
                    let mut lease = ScratchLease {
                        slot: Some(slot),
                        value: None,
                    };
                    // SAFETY: `slot.busy` transitioned `false -> true` exclusively for this lease.
                    let existing = unsafe { (*slot.data.get()).take() };
                    lease.value = Some(existing.unwrap_or_else(&self.init));
                    return lease;
                }
            }
        }
        ScratchLease {
            slot: None,
            value: Some((self.init)()),
        }
    }
}

/// Invoke `f(idx)` for every `idx` in `0..len` using contiguous binary-split scheduling.
///
/// Each index in `0..len` is guaranteed to be visited strictly once.
#[inline(never)]
pub fn par_for_each_index(len: usize, f: &(dyn Fn(usize) + Sync)) {
    if len == 0 {
        return;
    }
    if len == 1 {
        f(0);
        return;
    }
    let n_workers = current_num_threads().min(len);
    if n_workers <= 1 {
        for idx in 0..len {
            f(idx);
        }
        return;
    }
    let grain = range_grain(len, n_workers);
    split_range(0, len, grain, &|start, end| {
        for idx in start..end {
            f(idx);
        }
    });
}

/// Partition `0..len` into contiguous chunks of at most `chunk_size` elements and invoke
/// `f(chunk_idx, start, end)` for each chunk.
#[inline(never)]
pub fn par_for_each_range(len: usize, chunk_size: usize, f: &(dyn Fn(usize, usize, usize) + Sync)) {
    if len == 0 {
        return;
    }
    let step = chunk_size.max(1);
    let n_chunks = len.div_ceil(step);
    par_for_each_index(n_chunks, &|cidx| {
        let start = cidx * step;
        let end = (start + step).min(len);
        f(cidx, start, end);
    });
}

/// Invoke `body(&mut scratch, idx)` for every `idx` in `0..len`, reusing `O(num_threads)`
/// per-worker scratch buffers across contiguous binary-split index ranges.
pub fn par_for_each_init<S, Init, Body>(len: usize, init: Init, body: Body)
where
    S: Send,
    Init: Fn() -> S + Sync,
    Body: Fn(&mut S, usize) + Sync,
{
    if len == 0 {
        return;
    }
    let n_workers = current_num_threads().min(len);
    if n_workers <= 1 {
        let mut scratch = init();
        for idx in 0..len {
            body(&mut scratch, idx);
        }
        return;
    }
    let pool = ScratchPool::new(rayon::current_num_threads().max(n_workers), init);
    let grain = range_grain(len, n_workers);
    split_range(0, len, grain, &|start, end| {
        let mut lease = pool.acquire();
        if let Some(scratch) = lease.get_mut() {
            for idx in start..end {
                body(scratch, idx);
            }
        }
    });
}

/// Invoke `f(idx) -> bool` for every `idx` in `0..len` without short-circuiting and return
/// `true` if any call returned `true`.
///
/// All indices in `0..len` are guaranteed to be visited even after an earlier index returns
/// `true`, so callers may safely perform required writes alongside returning a status flag.
#[inline(never)]
pub fn par_for_each_any(len: usize, f: &(dyn Fn(usize) -> bool + Sync)) -> bool {
    if len == 0 {
        return false;
    }
    if len == 1 {
        return f(0);
    }
    let n_workers = current_num_threads().min(len);
    if n_workers <= 1 {
        let mut any = false;
        for idx in 0..len {
            any |= f(idx);
        }
        return any;
    }
    let flag = AtomicBool::new(false);
    let grain = range_grain(len, n_workers);
    split_range(0, len, grain, &|start, end| {
        let mut local = false;
        for idx in start..end {
            local |= f(idx);
        }
        if local {
            flag.store(true, Ordering::Release);
        }
    });
    flag.load(Ordering::Acquire)
}

/// Invoke `f(idx) -> Result<(), E>` across `0..len`, aborting early after the first error and
/// returning that error.
#[inline(never)]
fn par_try_for_each_erased(len: usize, step: &(dyn Fn(usize) -> bool + Sync)) {
    if len == 0 {
        return;
    }
    if len == 1 {
        let _ = step(0);
        return;
    }
    let n_workers = current_num_threads().min(len);
    if n_workers <= 1 {
        for idx in 0..len {
            if !step(idx) {
                break;
            }
        }
        return;
    }
    let aborted = AtomicBool::new(false);
    let grain = range_grain(len, n_workers);
    split_range(0, len, grain, &|start, end| {
        if aborted.load(Ordering::Acquire) {
            return;
        }
        for idx in start..end {
            if !step(idx) {
                aborted.store(true, Ordering::Release);
                return;
            }
            if aborted.load(Ordering::Acquire) {
                return;
            }
        }
    });
}

/// Invoke `f(idx) -> Result<(), E>` across `0..len`, stopping dispatch after the first `Err`.
pub fn par_try_for_each_index<E, F>(len: usize, f: F) -> Result<(), E>
where
    E: Send,
    F: Fn(usize) -> Result<(), E> + Sync,
{
    if len == 0 {
        return Ok(());
    }
    if len == 1 {
        return f(0);
    }
    let first_err: Mutex<Option<E>> = Mutex::new(None);
    par_try_for_each_erased(len, &|idx| match f(idx) {
        Ok(()) => true,
        Err(err) => {
            let mut guard = first_err.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_none() {
                *guard = Some(err);
            }
            false
        }
    });
    match first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
        Some(err) => Err(err),
        None => Ok(()),
    }
}

/// Invoke `body(&mut scratch, idx) -> Result<(), E>` across `0..len` reusing `O(num_threads)`
/// per-worker scratch buffers across contiguous binary-split index ranges.
pub fn par_try_for_each_init<S, E, Init, Body>(len: usize, init: Init, body: Body) -> Result<(), E>
where
    S: Send,
    E: Send,
    Init: Fn() -> S + Sync,
    Body: Fn(&mut S, usize) -> Result<(), E> + Sync,
{
    if len == 0 {
        return Ok(());
    }
    if len == 1 {
        let mut scratch = init();
        return body(&mut scratch, 0);
    }
    let n_workers = current_num_threads().min(len);
    if n_workers <= 1 {
        let mut scratch = init();
        for idx in 0..len {
            body(&mut scratch, idx)?;
        }
        return Ok(());
    }
    let pool = ScratchPool::new(rayon::current_num_threads().max(n_workers), init);
    let aborted = AtomicBool::new(false);
    let first_err: Mutex<Option<E>> = Mutex::new(None);
    let grain = range_grain(len, n_workers);
    split_range(0, len, grain, &|start, end| {
        if aborted.load(Ordering::Acquire) {
            return;
        }
        let mut lease = pool.acquire();
        if let Some(scratch) = lease.get_mut() {
            for idx in start..end {
                if let Err(err) = body(scratch, idx) {
                    let mut guard = first_err.lock().unwrap_or_else(|e| e.into_inner());
                    if guard.is_none() {
                        *guard = Some(err);
                    }
                    aborted.store(true, Ordering::Release);
                    return;
                }
                if aborted.load(Ordering::Acquire) {
                    return;
                }
            }
        }
    });
    match first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
        Some(err) => Err(err),
        None => Ok(()),
    }
}

struct SlotGuard<T: Send> {
    slots: Vec<UnsafeCell<MaybeUninit<T>>>,
    ready: Vec<AtomicBool>,
}

// SAFETY: Concurrent workers only write strictly disjoint indices produced by
// `split_range` inside `par_for_each_index`, and `T: Send`.
unsafe impl<T: Send> Sync for SlotGuard<T> {}

impl<T: Send> SlotGuard<T> {
    fn new(len: usize) -> Self {
        Self {
            slots: (0..len)
                .map(|_| UnsafeCell::new(MaybeUninit::uninit()))
                .collect(),
            ready: (0..len).map(|_| AtomicBool::new(false)).collect(),
        }
    }

    /// # Safety
    /// Caller must ensure each `idx < len` is written at most once across all threads.
    #[inline]
    unsafe fn write_slot(&self, idx: usize, val: T) {
        let slot = &self.slots[idx];
        // SAFETY: caller guarantees exclusive ownership of `idx` before setting `ready`.
        unsafe { (*slot.get()).write(val) };
        self.ready[idx].store(true, Ordering::Release);
    }

    fn into_vec(mut self) -> Vec<T> {
        let slots = std::mem::take(&mut self.slots);
        self.ready.clear();
        let mut out = Vec::with_capacity(slots.len());
        for cell in slots {
            // SAFETY: all `0..len` slots were initialized before `into_vec`.
            out.push(unsafe { cell.into_inner().assume_init() });
        }
        out
    }
}

impl<T: Send> Drop for SlotGuard<T> {
    fn drop(&mut self) {
        for (slot, ready) in self.slots.iter_mut().zip(self.ready.iter_mut()) {
            if *ready.get_mut() {
                *ready.get_mut() = false;
                // SAFETY: `ready` is true iff `slot` was written, and `&mut self` is exclusive.
                unsafe { slot.get_mut().assume_init_drop() };
            }
        }
    }
}

/// Evaluate `f(idx)` across `0..len` in parallel and collect results in index order.
pub fn par_map_indexed<T: Send, F: Fn(usize) -> T + Sync>(len: usize, f: F) -> Vec<T> {
    if len == 0 {
        return Vec::new();
    }
    if len == 1 {
        return vec![f(0)];
    }
    if current_num_threads().min(len) <= 1 {
        return (0..len).map(f).collect();
    }
    let guard = SlotGuard::new(len);
    par_for_each_index(len, &|idx| {
        let val = f(idx);
        // SAFETY: `par_for_each_index` visits each `idx in 0..len` strictly once.
        unsafe { guard.write_slot(idx, val) };
    });
    guard.into_vec()
}

struct ChunkSlot<'a, T> {
    claimed: AtomicBool,
    data: UnsafeCell<MaybeUninit<&'a mut [T]>>,
}

impl<'a, T> ChunkSlot<'a, T> {
    #[inline]
    fn new(slice: &'a mut [T]) -> Self {
        Self {
            claimed: AtomicBool::new(false),
            data: UnsafeCell::new(MaybeUninit::new(slice)),
        }
    }

    #[inline]
    fn take(&self) -> &'a mut [T] {
        assert!(
            !self.claimed.swap(true, Ordering::Acquire),
            "parallel chunk claimed more than once"
        );
        // SAFETY: `claimed` atomically transitioned from `false` to `true`, so this thread has
        // exclusive access to the initialized `MaybeUninit<&'a mut [T]>`, read exactly once.
        unsafe { (*self.data.get()).assume_init_read() }
    }
}

/// Disjoint mutable slice chunks that can be safely claimed once per index from parallel workers.
///
/// Built solely from safe `chunks_mut`, eliminating `unsafe` pointer arithmetic and multi-way
/// Rayon `.zip()` monomorphization across caller crates while remaining sound under Stacked and
/// Tree Borrows.
pub struct DisjointChunksMut<'a, T> {
    slots: Vec<ChunkSlot<'a, T>>,
}

// SAFETY: Each `ChunkSlot` yields its `&'a mut [T]` at most once via an atomic `claimed` swap,
// and `&'a mut [T]: Send` when `T: Send`.
unsafe impl<T: Send> Sync for DisjointChunksMut<'_, T> {}

impl<'a, T> DisjointChunksMut<'a, T> {
    /// Split `slice` into contiguous chunks of at most `chunk_size` elements.
    #[inline]
    pub fn new(slice: &'a mut [T], chunk_size: usize) -> Self {
        let step = chunk_size.max(1);
        let slots = slice.chunks_mut(step).map(ChunkSlot::new).collect();
        Self { slots }
    }

    /// Wrap an iterator of already-disjoint mutable slices (for ragged chunk sizes).
    #[inline]
    pub fn from_slices(slices: impl IntoIterator<Item = &'a mut [T]>) -> Self {
        let slots = slices.into_iter().map(ChunkSlot::new).collect();
        Self { slots }
    }

    /// Number of disjoint chunks.
    #[inline]
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    /// Returns `true` when there are no chunks.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Atomically claim and return the mutable slice at `idx`.
    ///
    /// Panics if `idx >= self.len()` or if chunk `idx` has already been claimed.
    #[inline]
    pub fn take(&self, idx: usize) -> &'a mut [T] {
        self.slots[idx].take()
    }

    /// Atomically claim chunk `idx` and return a mutable reference to its sole element.
    ///
    /// Intended for `DisjointChunksMut::new(slice, 1)`.
    #[inline]
    pub fn take_one(&self, idx: usize) -> &'a mut T {
        &mut self.take(idx)[0]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_par_for_each_index_and_range() {
        let mut out = vec![0usize; 100];
        let chunks = DisjointChunksMut::new(&mut out, 13);
        let n = chunks.len();
        par_for_each_range(100, 13, &|cidx, start, end| {
            let dst = chunks.take(cidx);
            assert_eq!(dst.len(), end - start);
            for (k, slot) in dst.iter_mut().enumerate() {
                *slot = start + k;
            }
        });
        assert_eq!(n, 8);
        assert!(out.iter().enumerate().all(|(i, &v)| i == v));
    }

    #[test]
    fn test_par_for_each_init_and_try() {
        let mut out = vec![0usize; 64];
        let chunks = DisjointChunksMut::new(&mut out, 8);
        par_for_each_init(
            chunks.len(),
            || Vec::<usize>::with_capacity(8),
            |buf, cidx| {
                buf.clear();
                let dst = chunks.take(cidx);
                for i in 0..dst.len() {
                    buf.push(cidx * 8 + i);
                }
                dst.copy_from_slice(buf);
            },
        );
        assert!(out.iter().enumerate().all(|(i, &v)| i == v));

        let err: Result<(), usize> =
            par_try_for_each_index(32, |idx| if idx == 17 { Err(idx) } else { Ok(()) });
        assert_eq!(err, Err(17));
    }

    #[test]
    fn test_par_map_indexed_and_any() {
        let mapped = par_map_indexed(50, |i| i * i);
        assert_eq!(mapped, (0..50).map(|i| i * i).collect::<Vec<_>>());
        assert!(par_for_each_any(50, &|i| i == 42));
        assert!(!par_for_each_any(50, &|i| i == 999));
    }

    #[test]
    #[should_panic(expected = "claimed more than once")]
    fn test_disjoint_chunks_double_claim_panics() {
        let mut data = [0_i32; 8];
        let chunks = DisjointChunksMut::new(&mut data, 4);
        let _a = chunks.take(0);
        let _b = chunks.take(0);
    }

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

        let t_big = run_with_workers(Some(10_000), rayon::current_num_threads);
        assert_eq!(t_big, Ok(max_pool_threads()));

        let cache_len = pool_cache().read().unwrap_or_else(|e| e.into_inner()).len();
        assert!(cache_len <= max_pool_threads());
    }
}
