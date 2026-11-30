"""Tests verifying Phase 1 & Phase 2 Pure-Rust extension imports and smoke behavior in skybornbackend."""

from __future__ import annotations

import importlib

import numpy as np


def test_version_present():
    import skybornbackend

    assert skybornbackend.__version__ == "0.2.0.dev0"


def test_phase1_and_phase2_rust_backend_extensions_importable():
    extension_modules = [
        "skybornbackend._backend_rs",
        "skybornbackend.gridfill._gridfill",
        "skybornbackend.interp.regrid",
        "skybornbackend.calc.causality._causality_core",
        "skybornbackend.calc.filter._lanczos_core",
        "skybornbackend.interp.fortran.vinth2p_kernels",
        "skybornbackend.interp.fortran.int2p_kernels",
        "skybornbackend.interp.fortran.isentropic_kernels",
        "skybornbackend.interp.fortran.grid2triple",
        "skybornbackend.interp.fortran.triple2grid",
        "skybornbackend.interp.fortran.rcm2points",
        "skybornbackend.interp.fortran.rcm2rgrid",
    ]
    for mod_name in extension_modules:
        mod = importlib.import_module(mod_name)
        assert mod is not None

    # Verify all 9 PyO3 submodules are directly importable via sys.modules
    for sub in (
        "gridfill",
        "regrid",
        "causality",
        "lanczos",
        "vinth2p",
        "int2p",
        "isentropic",
        "triple",
        "rcm",
    ):
        sub_mod = importlib.import_module(f"skybornbackend._backend_rs.{sub}")
        assert sub_mod is not None

    # Pending Phase 3–4 Pure-Rust migrations on dev/rust-backend:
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


def test_phase2_smoke_kernels():
    from skybornbackend.interp.fortran.grid2triple import grid2triple
    from skybornbackend.interp.fortran.int2p_kernels import dinterp_pressure_1d
    from skybornbackend.interp.fortran.isentropic_kernels import interp_to_isentropic_nd
    from skybornbackend.interp.fortran.rcm2points import drcm2points
    from skybornbackend.interp.fortran.rcm2rgrid import drcm2rgrid, drgrid2rcm
    from skybornbackend.interp.fortran.triple2grid import triple2grid1
    from skybornbackend.interp.fortran.vinth2p_kernels import dpressure_at_hybrid_levels_pa

    ps = np.array([100000.0, 95000.0])
    hya = np.array([10000.0, 5000.0, 0.0])
    hyb = np.array([0.0, 0.5, 1.0])
    p = dpressure_at_hybrid_levels_pa(ps, hya, hyb, 1.0)
    assert p.shape == (3, 2)

    xxout, ier = dinterp_pressure_1d(np.array([1000.0, 500.0]), np.array([300.0, 250.0]), np.array([750.0]), 1, -999.0)
    assert ier == 0 and np.isclose(xxout[0], 275.0)

    theta_out = interp_to_isentropic_nd(
        np.array([[280.0], [260.0]]),
        np.array([[280.0], [260.0]]),
        np.array([[100000.0], [50000.0]]),
        np.array([300.0]),
        lev_axis=0,
    )
    assert theta_out.shape == (1, 1)

    z = np.asfortranarray(np.array([[1.0, 2.0], [3.0, 4.0]]))
    d, ld = grid2triple(np.array([0.0, 1.0]), np.array([0.0, 1.0]), z, -999.0)
    assert ld == 4
    g = triple2grid1(d[:, 0], d[:, 1], d[:, 2], np.array([0.0, 1.0]), np.array([0.0, 1.0]))
    assert g.shape == (2, 2)

    lat2d = np.asfortranarray(np.array([[20.0, 20.0], [30.0, 30.0]]))
    lon2d = np.asfortranarray(np.array([[100.0, 110.0], [100.0, 110.0]]))
    fi = np.asfortranarray(np.array([[[1.0], [2.0]], [[3.0], [4.0]]]))
    pts = drcm2points(lat2d, lon2d, fi, np.array([25.0]), np.array([105.0]))
    assert pts.shape == (1, 1)
    rgrid = drcm2rgrid(lat2d, lon2d, fi, np.array([22.0, 28.0]), np.array([102.0, 108.0]))
    assert rgrid.shape == (2, 2, 1)
    rcm = drgrid2rcm(np.array([22.0, 28.0]), np.array([102.0, 108.0]), rgrid, lat2d, lon2d)
    assert rcm.shape == (2, 2, 1)
