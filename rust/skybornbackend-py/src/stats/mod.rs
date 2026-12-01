//! PyO3 bindings for `skyborn-stats`.

mod causality;
mod lanczos;
mod mann_kendall;

use pyo3::prelude::*;

pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    causality::register(parent)?;
    lanczos::register(parent)?;
    mann_kendall::register(parent)?;
    Ok(())
}
