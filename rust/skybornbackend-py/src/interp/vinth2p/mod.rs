//! PyO3 bindings for `skyborn-interp::vinth2p` (14 legacy `vinth2p_kernels` + modern zero-transpose ND APIs).

mod legacy_nodes;
mod nd;

use pyo3::prelude::*;

pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(parent.py(), "vinth2p")?;
    legacy_nodes::register(&m)?;
    nd::register(&m)?;
    parent.add_submodule(&m)?;
    Ok(())
}
