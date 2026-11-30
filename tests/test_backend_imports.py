"""Tests verifying Phase 1 Pure-Rust extension imports and smoke behavior in skybornbackend."""

from __future__ import annotations

import importlib

import numpy as np


def test_version_present():
    import skybornbackend

    assert skybornbackend.__version__ == "0.2.0.dev0"


def test_phase1_rust_backend_extensions_importable():
    extension_modules = [
        "skybornbackend._backend_rs",
        "skybornbackend.gridfill._gridfill",
        "skybornbackend.interp.regrid",
        "skybornbackend.calc.causality._causality_core",
        "skybornbackend.calc.filter._lanczos_core",
    ]
    for mod_name in extension_modules:
        mod = importlib.import_module(mod_name)
        assert mod is not None

    # Pending Phase 2–4 Pure-Rust migrations on dev/rust-backend:
    #   Phase 2: int2p_kernels, isentropic_kernels, vinth2p_kernels,
    #            grid2triple, triple2grid, rcm2points, rcm2rgrid
    #   Phase 3: cape_core, dcape_core, srh_core, tropopause_height, geostrophicwind
    #   Phase 4: mann_kendall_core, growth_rate_kernels, tropical_cyclone_potential_intensity


def test_phase1_smoke_kernels():
    from skybornbackend.calc.causality._causality_core import liang_single
    from skybornbackend.calc.filter._lanczos_core import compute_lanczos_weights
    from skybornbackend.gridfill._gridfill import poisson_fill_grids
    from skybornbackend.interp.regrid import bilinear_regrid

    grids = np.full((6, 8, 1), 3.5, dtype=np.float64)
    masks = np.zeros((6, 8, 1), dtype=np.int32)
    grids[2:4, 3:5, 0] = 0.0
    masks[2:4, 3:5, 0] = 1
    niter, resmax = poisson_fill_grids(grids, masks, 0.6, 1e-8, 500, 1, 1, 0, 0.0)
    assert int(niter[0]) > 0
    assert float(resmax[0]) < 1e-8
    assert np.allclose(grids[:, :, 0], 3.5, atol=1e-6)

    src = np.arange(12, dtype=np.float64).reshape(4, 3)
    out = bilinear_regrid(src, np.linspace(0.0, 3.0, 4), np.linspace(0.0, 2.0, 3), np.array([1.5]), np.array([1.0]))
    assert out.shape == (1, 1)

    t = np.linspace(0.0, 10.0, 40)
    res = liang_single(np.sin(t), np.cos(t), 1)
    assert len(res) == 5

    w, ierr = compute_lanczos_weights(0.25, 9, 1)
    assert ierr == 0
    assert np.isclose(np.sum(w), 1.0)
