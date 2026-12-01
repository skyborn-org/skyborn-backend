//! PyO3 bindings for `skyborn-dynamics`.

mod geostrophic;
mod growth_rate;
mod troposphere;

use pyo3::prelude::*;

pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    geostrophic::register(parent)?;
    troposphere::register(parent)?;
    growth_rate::register(parent)?;
    Ok(())
}
