//! Unified PyO3 extension module `_backend_rs` for `skybornbackend`.

pub(crate) mod array_utils;
mod dynamics;
mod gridfill;
mod interp;
mod stats;
mod thermo;

use std::borrow::Cow;
use std::sync::atomic::{AtomicUsize, Ordering};

use numpy::{Element, PyReadonlyArray1, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
pub(crate) use skyborn_core::PAR_WORK_THRESHOLD;
use skyborn_core::{default_num_threads, run_with_workers_or_fallback};

/// Borrow a 1D NumPy array as a contiguous slice without copying when it is
/// C-contiguous, or copy into an owned `Vec` when strided/non-contiguous.
#[inline]
pub(crate) fn borrow_1d_slice<'a, 'py, T>(
    arr: &'a PyReadonlyArray1<'py, T>,
) -> PyResult<Cow<'a, [T]>>
where
    T: Element + Copy,
{
    if arr.is_c_contiguous() {
        Ok(Cow::Borrowed(arr.as_slice()?))
    } else {
        let view = arr.as_array();
        Ok(Cow::Owned(array_utils::copy_iter_to_vec(
            view.iter().copied(),
            view.len(),
            "borrow_1d_slice",
        )?))
    }
}

static ACTIVE_WORKER_SCOPES: AtomicUsize = AtomicUsize::new(0);
static WORKERS_CONTEXT_VAR: PyOnceLock<Py<PyAny>> = PyOnceLock::new();

#[inline]
pub(crate) fn current_active_workers(py: Python<'_>) -> Option<usize> {
    if ACTIVE_WORKER_SCOPES.load(Ordering::Relaxed) == 0 {
        return None;
    }
    let var = WORKERS_CONTEXT_VAR
        .get_or_try_init(py, || -> PyResult<Py<PyAny>> {
            let mod_workers = py.import("skybornbackend._workers")?;
            Ok(mod_workers.getattr("_WORKERS_VAR")?.unbind())
        })
        .ok()?;
    let value = var.bind(py).call_method0("get").ok()?;
    if value.is_none() {
        return None;
    }
    value.extract::<usize>().ok().filter(|&n| n > 0)
}

/// Release the Python GIL only when `work_elems >= PAR_WORK_THRESHOLD` so tiny calls
/// execute inline without detach/reattach overhead. Honors any active `set_workers` scope.
#[inline]
pub(crate) fn maybe_detach<F, R>(py: Python<'_>, work_elems: usize, f: F) -> R
where
    F: FnOnce() -> R + Send,
    R: Send,
{
    let workers = current_active_workers(py);
    if work_elems >= PAR_WORK_THRESHOLD {
        match workers {
            None => py.detach(f),
            Some(n) => py.detach(|| run_with_workers_or_fallback(Some(n), f)),
        }
    } else {
        match workers {
            None => f(),
            Some(n) => run_with_workers_or_fallback(Some(n), f),
        }
    }
}

/// Always release the Python GIL while honoring any active `set_workers` scope.
#[inline]
pub(crate) fn detach_with_workers<F, R>(py: Python<'_>, f: F) -> R
where
    F: FnOnce() -> R + Send,
    R: Send,
{
    match current_active_workers(py) {
        None => py.detach(f),
        Some(n) => py.detach(|| run_with_workers_or_fallback(Some(n), f)),
    }
}

#[pyfunction]
fn _enter_worker_scope() {
    ACTIVE_WORKER_SCOPES.fetch_add(1, Ordering::Relaxed);
}

#[pyfunction]
fn _exit_worker_scope() {
    let mut cur = ACTIVE_WORKER_SCOPES.load(Ordering::Relaxed);
    while cur > 0 {
        match ACTIVE_WORKER_SCOPES.compare_exchange_weak(
            cur,
            cur - 1,
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(_) => break,
            Err(next) => cur = next,
        }
    }
}

#[pyfunction]
fn _default_rayon_threads() -> usize {
    default_num_threads()
}

#[pyfunction]
fn _active_rayon_threads(py: Python<'_>) -> usize {
    maybe_detach(
        py,
        PAR_WORK_THRESHOLD,
        skyborn_core::parallel::current_num_threads,
    )
}

#[pymodule]
fn _backend_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(_enter_worker_scope, m)?)?;
    m.add_function(wrap_pyfunction!(_exit_worker_scope, m)?)?;
    m.add_function(wrap_pyfunction!(_default_rayon_threads, m)?)?;
    m.add_function(wrap_pyfunction!(_active_rayon_threads, m)?)?;
    gridfill::register(m)?;
    interp::register(m)?;
    stats::register(m)?;
    thermo::register(m)?;
    dynamics::register(m)?;

    // Register PyO3 submodules in `sys.modules` so standard Python `from skybornbackend._backend_rs.<sub> import ...` works.
    let modules = m.py().import("sys")?.getattr("modules")?;
    for name in [
        "gridfill",
        "regrid",
        "causality",
        "lanczos",
        "vinth2p",
        "int2p",
        "isentropic",
        "triple",
        "rcm",
        "mann_kendall",
        "gpi",
        "cape",
        "dcape",
        "srh",
        "geostrophic",
        "troposphere",
        "growth_rate",
    ] {
        let sub = m.getattr(name)?;
        modules.set_item(format!("skybornbackend._backend_rs.{name}"), sub)?;
    }
    Ok(())
}
