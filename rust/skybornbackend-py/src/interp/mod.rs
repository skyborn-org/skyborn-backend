//! PyO3 bindings for `skyborn-interp`.

mod common;
mod int2p;
mod isentropic;
mod rcm;
mod regrid;
mod triple;
mod vinth2p;

use pyo3::prelude::*;

pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    regrid::register(parent)?;
    vinth2p::register(parent)?;
    int2p::register(parent)?;
    isentropic::register(parent)?;
    triple::register(parent)?;
    rcm::register(parent)?;
    Ok(())
}
