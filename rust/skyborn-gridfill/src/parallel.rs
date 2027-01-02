//! Crate-local type-erased Rayon dispatch helpers keeping `skyborn-gridfill` standalone.

use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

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
pub(crate) fn current_num_threads() -> usize {
    rayon::current_num_threads().max(1)
}

#[inline(never)]
pub(crate) fn par_for_each_index(len: usize, f: &(dyn Fn(usize) + Sync)) {
    if len == 0 {
        return;
    }
    if len == 1 {
        f(0);
        return;
    }
    let n_workers = rayon::current_num_threads().max(1).min(len);
    if n_workers <= 1 {
        for idx in 0..len {
            f(idx);
        }
        return;
    }
    let grain = len.div_ceil(n_workers.saturating_mul(2)).max(1);
    split_range(0, len, grain, &|start, end| {
        for idx in start..end {
            f(idx);
        }
    });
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
/// Moves the leased scratch value onto the worker's stack for the duration of each leaf so no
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

/// Invoke `body(&mut scratch, idx) -> Result<(), E>` across `0..len` reusing `O(num_threads)`
/// per-worker scratch buffers across contiguous binary-split index ranges.
pub(crate) fn par_try_for_each_init<S, E, Init, Body>(
    len: usize,
    init: Init,
    body: Body,
) -> Result<(), E>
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
    let pool = ScratchPool::new(current_num_threads().max(n_workers), init);
    let aborted = AtomicBool::new(false);
    let first_err: Mutex<Option<E>> = Mutex::new(None);
    let grain = len.div_ceil(n_workers.saturating_mul(2)).max(1);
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

pub(crate) fn par_try_for_each_index<E, F>(len: usize, f: F) -> Result<(), E>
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
    let aborted = AtomicBool::new(false);
    par_for_each_index(len, &|idx| {
        if aborted.load(Ordering::Acquire) {
            return;
        }
        if let Err(err) = f(idx) {
            let mut guard = first_err.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_none() {
                *guard = Some(err);
            }
            aborted.store(true, Ordering::Release);
        }
    });
    match first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
        Some(err) => Err(err),
        None => Ok(()),
    }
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
        // SAFETY: `claimed` atomically transitioned from `false` to `true`, granting exclusive
        // access to the initialized `MaybeUninit<&'a mut [T]>`, read exactly once.
        unsafe { (*self.data.get()).assume_init_read() }
    }
}

pub(crate) struct DisjointChunksMut<'a, T> {
    slots: Vec<ChunkSlot<'a, T>>,
}

// SAFETY: Each `ChunkSlot` yields its `&'a mut [T]` at most once via atomic `claimed` swap.
unsafe impl<T: Send> Sync for DisjointChunksMut<'_, T> {}

impl<'a, T> DisjointChunksMut<'a, T> {
    #[inline]
    pub(crate) fn new(slice: &'a mut [T], chunk_size: usize) -> Self {
        let step = chunk_size.max(1);
        Self {
            slots: slice.chunks_mut(step).map(ChunkSlot::new).collect(),
        }
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    pub(crate) fn take(&self, idx: usize) -> &'a mut [T] {
        self.slots[idx].take()
    }

    #[inline]
    pub(crate) fn take_one(&self, idx: usize) -> &'a mut T {
        &mut self.take(idx)[0]
    }
}
