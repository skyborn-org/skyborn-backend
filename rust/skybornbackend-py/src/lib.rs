//! Unified PyO3 extension module `_backend_rs` for `skybornbackend`.

pub(crate) mod array_utils;
mod dynamics;
mod gridfill;
mod interp;
mod stats;
mod thermo;

use pyo3::prelude::*;
use skyborn_core::PAR_WORK_THRESHOLD;

/// Release the Python GIL only when `work_elems >= PAR_WORK_THRESHOLD` so tiny calls
/// execute inline without detach/reattach overhead.
#[inline]
pub(crate) fn maybe_detach<F, R>(py: Python<'_>, work_elems: usize, f: F) -> R
where
    F: FnOnce() -> R + Send,
    R: Send,
{
    if work_elems >= PAR_WORK_THRESHOLD {
        py.detach(f)
    } else {
        f()
    }
}

#[pymodule]
fn _backend_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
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
