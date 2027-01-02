"""Tests verifying Pure-Rust extension imports and smoke behavior in skybornbackend."""

from __future__ import annotations

import importlib

import numpy as np


def test_version_present():
    from importlib import metadata

    import skybornbackend
    from skybornbackend import _backend_rs

    assert skybornbackend.__version__ == _backend_rs.__version__
    assert skybornbackend.__version__ == metadata.version("skyborn-backend")


def test_all_rust_backend_extensions_importable():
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
        "skybornbackend.calc.mann_kendall.mann_kendall_core",
        "skybornbackend.calc.GPI.tropical_cyclone_potential_intensity",
        "skybornbackend.calc.cape.cape_core",
        "skybornbackend.calc.dcape.dcape_core",
        "skybornbackend.calc.srh.srh_core",
        "skybornbackend.calc.geostrophic.geostrophicwind",
        "skybornbackend.calc.troposphere.tropopause_height",
        "skybornbackend.calc.growth_rate.growth_rate_kernels",
    ]
    for mod_name in extension_modules:
        mod = importlib.import_module(mod_name)
        assert mod is not None

    # Verify all 17 PyO3 submodules are directly importable via sys.modules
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
        "mann_kendall",
        "gpi",
        "cape",
        "dcape",
        "srh",
        "geostrophic",
        "troposphere",
        "growth_rate",
    ):
        sub_mod = importlib.import_module(f"skybornbackend._backend_rs.{sub}")
        assert sub_mod is not None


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
    out = bilinear_regrid(
        src, np.linspace(0.0, 3.0, 4), np.linspace(0.0, 2.0, 3), np.array([1.5]), np.array([1.0])
    )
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

    xxout, ier = dinterp_pressure_1d(
        np.array([1000.0, 500.0]), np.array([300.0, 250.0]), np.array([750.0]), 1, -999.0
    )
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


def test_phase3_and_phase4_smoke_kernels():
    from skybornbackend.calc.cape.cape_core import cape_profile
    from skybornbackend.calc.dcape.dcape_core import dcape_profile
    from skybornbackend.calc.geostrophic.geostrophicwind import z2geouv
    from skybornbackend.calc.GPI.tropical_cyclone_potential_intensity import (
        calculate_pi_single_profile,
    )
    from skybornbackend.calc.growth_rate.growth_rate_kernels import dbarot_growth_rate_1d
    from skybornbackend.calc.mann_kendall.mann_kendall_core import mk_score_var_sen_batch
    from skybornbackend.calc.srh.srh_core import srh_profile
    from skybornbackend.calc.troposphere.tropopause_height import tropopause_profile_1d

    p_c = np.array([1000.0, 925.0, 850.0, 700.0, 500.0, 300.0, 200.0])
    t_c = np.array([30.0, 24.0, 18.0, 7.0, -10.0, -35.0, -55.0])
    td_c = np.array([24.0, 18.0, 12.0, -2.0, -20.0, -45.0, -65.0])
    cape, cin, lfc_p, el_p = cape_profile(p_c, t_c, td_c)
    assert cape > 0.0 and np.isfinite(cin) and lfc_p > el_p
    assert dcape_profile(p_c, t_c, td_c) > 0.0

    h_s = np.array([250.0, 700.0, 1500.0, 3100.0, 5720.0, 7120.0])
    u_s = np.array([-1.0, 0.0, 2.0, 8.0, 16.0, 22.0])
    v_s = np.array([2.0, 7.0, 10.0, 13.0, 19.0, 10.0])
    srh_pos, srh_neg, srh_tot = srh_profile(h_s, u_s, v_s, 1000.0, 0.0, 7.0, 7.0)
    assert srh_pos > 0.0 and srh_neg == 0.0 and np.isclose(srh_tot, srh_pos)

    p_tr = np.array([50.0, 100.0, 150.0, 200.0, 250.0, 300.0, 400.0, 500.0, 700.0, 850.0, 1000.0])
    t_tr = np.array([215.0, 205.0, 208.0, 214.0, 222.0, 232.0, 248.0, 260.0, 276.0, 286.0, 296.0])
    ptrop, htrop, itrop, lr, ok = tropopause_profile_1d(len(p_tr) + 1, p_tr, t_tr, -999.0, 2.0, 0)
    assert ok and 50.0 < ptrop < 500.0 and htrop > 5000.0

    glat = np.linspace(-60.0, 60.0, 5)
    glon = np.linspace(0.0, 270.0, 4)
    z2 = np.asfortranarray(
        5500.0 + 100.0 * np.sin(np.deg2rad(glat))[:, None] * np.cos(np.deg2rad(glon))[None, :]
    )
    ug, vg = z2geouv(z2, -999.0, glon, glat, 1)
    assert ug.shape == (5, 4) and vg.shape == (5, 4)

    d = np.asfortranarray(np.arange(40.0).reshape(20, 2))
    s, var_s, slope = mk_score_var_sen_batch(d, 0)
    assert s.shape == (2,) and np.allclose(slope, 2.0)

    lat_g = np.linspace(20.0, 70.0, 12)
    u_g = 25.0 * np.exp(-(((lat_g - 45.0) / 10.0) ** 2))
    g_max, ier = dbarot_growth_rate_1d(lat_g, u_g)
    assert ier == 0 and g_max > 0.0

    p_gpi = np.array([1000.0, 850.0, 700.0, 500.0, 300.0, 100.0], dtype=np.float32)
    t_gpi = np.array([300.0, 290.0, 280.0, 265.0, 240.0, 200.0], dtype=np.float32)
    r_gpi = np.array([0.018, 0.012, 0.007, 0.003, 0.0005, 0.00005], dtype=np.float32)
    pmin, vmax, flag = calculate_pi_single_profile(301.0, 101000.0, p_gpi, t_gpi, r_gpi, 6)
    assert flag == 1 and vmax > 0.0 and pmin < 1010.0
