//! PyO3 bindings for `skyborn-thermo`.

mod cape;
mod common;
mod dcape;
mod gpi;
mod srh;

use pyo3::prelude::*;

pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    gpi::register(parent)?;
    cape::register(parent)?;
    dcape::register(parent)?;
    srh::register(parent)?;
    Ok(())
}
