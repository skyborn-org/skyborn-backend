//! Unified PyO3 extension module `_backend_rs` for `skybornbackend`.

mod causality_py;
mod gridfill_py;
mod int2p_py;
mod isentropic_py;
mod lanczos_py;
mod rcm_py;
mod regrid_py;
mod triple_py;
mod vinth2p_py;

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
    gridfill_py::register(m)?;
    regrid_py::register(m)?;
    causality_py::register(m)?;
    lanczos_py::register(m)?;
    vinth2p_py::register(m)?;
    int2p_py::register(m)?;
    isentropic_py::register(m)?;
    triple_py::register(m)?;
    rcm_py::register(m)?;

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
    ] {
        let sub = m.getattr(name)?;
        modules.set_item(format!("skybornbackend._backend_rs.{name}"), sub)?;
    }
    Ok(())
}
