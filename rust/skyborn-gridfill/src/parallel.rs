//! Crate-local type-erased Rayon dispatch helpers keeping `skyborn-gridfill` standalone.

use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;

#[inline(never)]
fn par_run_workers(n_workers: usize, worker: &(dyn Fn() + Sync)) {
    if n_workers <= 1 {
        worker();
        return;
    }
    rayon::scope(|scope| {
        for _ in 1..n_workers {
            scope.spawn(|_| worker());
        }
        worker();
    });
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
    let batch = (len / (n_workers * 8)).max(1);
    let next = AtomicUsize::new(0);
    par_run_workers(n_workers, &|| loop {
        let start = next.fetch_add(batch, Ordering::Relaxed);
        if start >= len {
            break;
        }
        let end = start.saturating_add(batch).min(len);
        for idx in start..end {
            f(idx);
        }
    });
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
