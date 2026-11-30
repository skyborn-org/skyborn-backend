"""Comprehensive Phase 3 & 4 Pure-Rust calc kernel tests and differential parity checks."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from skybornbackend.calc.GPI.tropical_cyclone_potential_intensity import (
    calculate_pi_4d_data,
    calculate_pi_4d_diagnostics,
    calculate_pi_4d_diagnostics_with_missing,
    calculate_pi_4d_with_missing,
    calculate_pi_gridded_data,
    calculate_pi_gridded_diagnostics,
    calculate_pi_gridded_diagnostics_with_missing,
    calculate_pi_gridded_with_missing,
    calculate_pi_profile_diagnostics,
    calculate_pi_single_profile,
    cape as gpi_cape,
)
from skybornbackend.calc.cape.cape_core import (
    cape_grid,
    cape_profile,
    most_unstable_parcel,
    most_unstable_parcel_grid,
    mucape_grid,
    mucape_profile,
    parcel_profile,
    parcel_profile_grid,
)
from skybornbackend.calc.dcape.dcape_core import dcape_grid, dcape_profile
from skybornbackend.calc.geostrophic.geostrophicwind import (
    z2geouv,
    z2geouv_3d,
    z2geouv_4d,
    z2guv,
    zuvnew,
)
from skybornbackend.calc.growth_rate.growth_rate_kernels import (
    dbaroc_growth_rate_1d,
    dbaroc_growth_rate_profiles,
    dbarot_growth_rate_1d,
)
from skybornbackend.calc.mann_kendall.mann_kendall_core import (
    grouped_correlated_stats_batch,
    grouped_sen_slope_batch,
    mk_hamed_rao_score_var_sen_batch,
    mk_score_var_batch,
    mk_score_var_sen_batch,
    mk_yue_wang_score_var_sen_batch,
    partial_stats_batch,
    partial_stats_sen_batch,
    sen_slope_batch,
)
from skybornbackend.calc.srh.srh_core import srh_grid, srh_profile
from skybornbackend.calc.troposphere.tropopause_height import (
    tropopause_grid_2d,
    tropopause_grid_3d,
    tropopause_grid_4d,
    tropopause_profile_1d,
)


def _find_legacy_so(rel_glob: str) -> Path | None:
    """Locate pre-migration v0.1.0 extension in installed site-packages, if present."""
    for base in [
        Path("/Users/suqianye/Python/envs/skyborn/lib"),
    ]:
        matches = sorted(base.glob(f"python*/site-packages/skybornbackend/{rel_glob}"))
        if matches:
            return matches[0]
    return None


def _load_oracle(rel_glob: str):
    so_path = _find_legacy_so(rel_glob)
    if so_path is None:
        pytest.skip(f"Legacy oracle '{rel_glob}' not installed locally (CI environment)")
    init_name = so_path.name.split(".", 1)[0]
    spec = importlib.util.spec_from_file_location(init_name, str(so_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sample_sounding_1d():
    pressure = np.array(
        [1008.0, 1000.0, 950.0, 900.0, 850.0, 750.0, 650.0, 500.0, 350.0, 200.0, 100.0],
        dtype=np.float64,
    )
    temperature = np.array(
        [29.3, 28.1, 23.5, 20.9, 18.4, 13.1, 6.7, -4.5, -21.5, -52.4, -78.5],
        dtype=np.float64,
    )
    dewpoint = np.array(
        [25.5, 21.0, 12.0, 8.0, 15.0, 9.0, 1.0, -10.0, -40.0, -60.0, -82.0],
        dtype=np.float64,
    )
    return pressure, temperature, dewpoint


def _sample_sounding_3d(nlat: int = 3, nlon: int = 4, order: str = "F"):
    p1, t1, td1 = _sample_sounding_1d()
    nlev = len(p1)
    rng = np.random.default_rng(101)
    p3 = np.broadcast_to(p1[:, None, None], (nlev, nlat, nlon)).copy(order=order)
    t3 = (
        t1[:, None, None] + rng.normal(0.0, 0.8, size=(nlev, nlat, nlon))
    ).astype(np.float64, order=order)
    td3 = np.minimum(
        t3 - 0.5,
        td1[:, None, None] + rng.normal(0.0, 0.8, size=(nlev, nlat, nlon)),
    ).astype(np.float64, order=order)
    return p3, t3, td3


def _sample_gpi_inputs(nt: int = 2, nlat: int = 3, nlon: int = 4, order: str = "F"):
    rng = np.random.default_rng(202)
    plevs = np.array([1000.0, 925.0, 850.0, 700.0, 500.0, 300.0, 200.0, 100.0], dtype=np.float32)
    nlev = len(plevs)
    base_t = np.array([300.5, 295.5, 290.5, 281.0, 265.0, 240.0, 218.0, 198.0], dtype=np.float32)
    base_r = np.array([0.018, 0.015, 0.012, 0.007, 0.003, 0.0006, 0.0001, 0.00002], dtype=np.float32)

    sst3 = (300.0 + 3.0 * rng.random((nlat, nlon))).astype(np.float32, order=order)
    psl3 = (100800.0 + 800.0 * rng.random((nlat, nlon))).astype(np.float32, order=order)
    t3 = (base_t[:, None, None] + 1.5 * rng.random((nlev, nlat, nlon))).astype(np.float32, order=order)
    r3 = (base_r[:, None, None] * (0.9 + 0.2 * rng.random((nlev, nlat, nlon)))).astype(
        np.float32, order=order
    )

    sst4 = (300.0 + 3.0 * rng.random((nt, nlat, nlon))).astype(np.float32, order=order)
    psl4 = (100800.0 + 800.0 * rng.random((nt, nlat, nlon))).astype(np.float32, order=order)
    t4 = (base_t[None, :, None, None] + 1.5 * rng.random((nt, nlev, nlat, nlon))).astype(
        np.float32, order=order
    )
    r4 = (base_r[None, :, None, None] * (0.9 + 0.2 * rng.random((nt, nlev, nlat, nlon)))).astype(
        np.float32, order=order
    )
    return plevs, sst3, psl3, t3, r3, sst4, psl4, t4, r4


# ---------------------------------------------------------------------------
# CI-safe functional, layout (C & F), and edge-case tests
# ---------------------------------------------------------------------------


def test_mann_kendall_ci_and_ties():
    rng = np.random.default_rng(7)
    data = np.asfortranarray(rng.normal(0.0, 1.0, size=(36, 5)))
    data[:, 0] += np.linspace(0.0, 5.0, 36)
    data[:4, 1] = 1.0  # ties

    s0, var0 = mk_score_var_batch(data, 0)
    s1, var1 = mk_score_var_batch(data, 1)
    assert s0.shape == (5,) and var0.shape == (5,)
    assert np.array_equal(s0, s1)
    assert s0[0] > 0.0 and np.all(var1 > 0.0)

    slopes = sen_slope_batch(data)
    gslopes = grouped_sen_slope_batch(data, 12)
    assert slopes.shape == (5,) and gslopes.shape == (5,)

    gs, gvar, denom = grouped_correlated_stats_batch(data, 12)
    assert gs.shape == (5,) and gvar.shape == (5,) and denom > 0.0

    cov = np.asfortranarray(rng.normal(0.0, 1.0, size=(36, 5)))
    ps, pvar, ptau = partial_stats_batch(data, cov)
    ps2, pvar2, ptau2, pslope = partial_stats_sen_batch(data, cov)
    assert np.allclose(ps, ps2) and np.allclose(pvar, pvar2) and np.allclose(ptau, ptau2)
    assert pslope.shape == (5,)

    # C-order equivalence
    s_c, v_c, sl_c = mk_score_var_sen_batch(np.ascontiguousarray(data), 1)
    s_f, v_f, sl_f = mk_score_var_sen_batch(data, 1)
    assert np.allclose(s_c, s_f) and np.allclose(v_c, v_f) and np.allclose(sl_c, sl_f)


def test_thermo_ci_and_layouts():
    p1, t1, td1 = _sample_sounding_1d()
    cape, cin, lfc_p, el_p = cape_profile(p1, t1, td1)
    assert cape > 1000.0 and cin <= 0.0 and lfc_p > el_p > 0.0
    t_par = parcel_profile(p1, t1, td1)
    assert t_par.shape == p1.shape

    mup_p, mup_t, mup_td, mup_idx = most_unstable_parcel(p1, t1, td1, depth=300.0)
    assert 700.0 <= mup_p <= 1010.0 and 0 <= mup_idx < len(p1)
    muc, mucin, mulfc, muel = mucape_profile(p1, t1, td1, depth=300.0)
    assert muc >= cape - 1e-9

    dc = dcape_profile(p1, t1, td1)
    assert dc > 0.0

    p3_f, t3_f, td3_f = _sample_sounding_3d(order="F")
    p3_c, t3_c, td3_c = np.ascontiguousarray(p3_f), np.ascontiguousarray(t3_f), np.ascontiguousarray(td3_f)
    res_f = cape_grid(p3_f, t3_f, td3_f)
    res_c = cape_grid(p3_c, t3_c, td3_c)
    for a, b in zip(res_f, res_c):
        assert np.allclose(a, b, rtol=1e-13, atol=1e-13)

    dc_f = dcape_grid(p3_f, t3_f, td3_f)
    dc_c = dcape_grid(p3_c, t3_c, td3_c)
    assert np.allclose(dc_f, dc_c, rtol=1e-13, atol=1e-13)


def test_dynamics_and_gpi_ci():
    h = np.array([250.0, 700.0, 1500.0, 3100.0, 5720.0, 7120.0])
    u = np.array([-1.0, 0.0, 2.0, 8.0, 16.0, 22.0])
    v = np.array([2.0, 7.0, 10.0, 13.0, 19.0, 10.0])
    sp, sn, st = srh_profile(h, u, v, 1000.0, bottom=0.0, storm_u=7.0, storm_v=7.0)
    assert sp > 0.0 and np.isclose(st, sp + sn)

    glat = np.linspace(-60.0, 60.0, 7)
    glon = np.linspace(0.0, 330.0, 12)
    z = np.asfortranarray(5500.0 + 120.0 * np.sin(np.deg2rad(glat))[:, None] * np.cos(np.deg2rad(glon))[None, :])
    ug_c, vg_c = z2geouv(np.ascontiguousarray(z), -999.0, glon, glat, 1)
    ug_f, vg_f = z2geouv(z, -999.0, glon, glat, 1)
    assert np.allclose(ug_c, ug_f, rtol=1e-14, atol=1e-14)
    assert np.allclose(vg_c, vg_f, rtol=1e-14, atol=1e-14)

    p_tr = np.array([50.0, 100.0, 150.0, 200.0, 250.0, 300.0, 400.0, 500.0, 700.0, 850.0, 1000.0])
    t_tr = np.array([215.0, 205.0, 208.0, 214.0, 222.0, 232.0, 248.0, 260.0, 276.0, 286.0, 296.0])
    ptrop, htrop, itrop, lr, ok = tropopause_profile_1d(len(p_tr) + 1, p_tr, t_tr, -999.0, 2.0, 0)
    assert ok and 50.0 < ptrop < 500.0 and htrop > 5000.0

    lat_g = np.linspace(20.0, 70.0, 15)
    u_g = 25.0 * np.exp(-((lat_g - 45.0) / 10.0) ** 2)
    g_max, ier = dbarot_growth_rate_1d(lat_g, u_g)
    assert ier == 0 and g_max > 0.0

    plevs, sst3, psl3, t3, r3, *_ = _sample_gpi_inputs()
    mp, mw, err = calculate_pi_gridded_data(sst3, psl3, plevs, t3, r3)
    assert err in (0, 1) and mp.shape == sst3.shape and mw.shape == sst3.shape


# ---------------------------------------------------------------------------
# Live Differential Parity vs ALL 8 Legacy v0.1.0 Fortran .so Oracles
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("modified", [0, 1])
def test_differential_oracle_mann_kendall(modified):
    oracle = _load_oracle("calc/mann_kendall/mann_kendall_core*.so")
    rng = np.random.default_rng(42 + modified)
    data = np.asfortranarray(rng.normal(0.0, 1.0, size=(40, 8)))
    data[:, 0] += np.linspace(-2.0, 3.0, 40)
    data[5:10, 1] = 0.25  # ties
    data[12:15, 1] = -0.5
    cov = np.asfortranarray(rng.normal(0.0, 1.0, size=(40, 8)))

    s_r, v_r = mk_score_var_batch(data, modified)
    s_o, v_o = oracle.mk_score_var_batch(data, modified)
    assert np.allclose(s_r, s_o, rtol=1e-13, atol=1e-12)
    assert np.allclose(v_r, v_o, rtol=1e-13, atol=1e-12)

    sl_r = sen_slope_batch(data)
    sl_o = oracle.sen_slope_batch(data)
    assert np.allclose(sl_r, sl_o, rtol=1e-13, atol=1e-12)

    gsl_r = grouped_sen_slope_batch(data, 8)
    gsl_o = oracle.grouped_sen_slope_batch(data, 8)
    assert np.allclose(gsl_r, gsl_o, rtol=1e-13, atol=1e-12)

    gs_r, gv_r, gd_r = grouped_correlated_stats_batch(data, 8)
    gs_o, gv_o, gd_o = oracle.grouped_correlated_stats_batch(data, 8)
    assert np.allclose(gs_r, gs_o, rtol=1e-13, atol=1e-12)
    assert np.allclose(gv_r, gv_o, rtol=1e-13, atol=1e-12)
    assert np.isclose(gd_r, gd_o, rtol=1e-13, atol=1e-12)

    ps_r, pv_r, pt_r = partial_stats_batch(data, cov)
    ps_o, pv_o, pt_o = oracle.partial_stats_batch(data, cov)
    assert np.allclose(ps_r, ps_o, rtol=1e-13, atol=1e-12)
    assert np.allclose(pv_r, pv_o, rtol=1e-13, atol=1e-12)
    assert np.allclose(pt_r, pt_o, rtol=1e-13, atol=1e-12)

    ps2_r, pv2_r, pt2_r, psl_r = partial_stats_sen_batch(data, cov)
    ps2_o, pv2_o, pt2_o, psl_o = oracle.partial_stats_sen_batch(data, cov)
    assert np.allclose(ps2_r, ps2_o, rtol=1e-13, atol=1e-12)
    assert np.allclose(pv2_r, pv2_o, rtol=1e-13, atol=1e-12)
    assert np.allclose(pt2_r, pt2_o, rtol=1e-13, atol=1e-12)
    assert np.allclose(psl_r, psl_o, rtol=1e-13, atol=1e-12)

    svs_r = mk_score_var_sen_batch(data, modified)
    svs_o = oracle.mk_score_var_sen_batch(data, modified)
    for a, b in zip(svs_r, svs_o):
        assert np.allclose(a, b, rtol=1e-13, atol=1e-12)

    for lag in (-1, 2):
        yw_r = mk_yue_wang_score_var_sen_batch(data, lag)
        yw_o = oracle.mk_yue_wang_score_var_sen_batch(data, lag)
        for a, b in zip(yw_r, yw_o):
            assert np.allclose(a, b, rtol=1e-12, atol=1e-12)

        hr_r = mk_hamed_rao_score_var_sen_batch(data, 0.05, lag)
        hr_o = oracle.mk_hamed_rao_score_var_sen_batch(data, 0.05, lag)
        for a, b in zip(hr_r, hr_o):
            assert np.allclose(a, b, rtol=1e-12, atol=1e-12)


def test_differential_oracle_gpi_all_11():
    oracle = _load_oracle("calc/GPI/tropical_cyclone_potential_intensity*.so")
    plevs, sst3, psl3, t3, r3, sst4, psl4, t4, r4 = _sample_gpi_inputs()

    # 1. single profile
    r1 = calculate_pi_single_profile(float(sst3[0, 0]), float(psl3[0, 0]), plevs, t3[:, 0, 0], r3[:, 0, 0], len(plevs))
    o1 = oracle.calculate_pi_single_profile(float(sst3[0, 0]), float(psl3[0, 0]), plevs, t3[:, 0, 0], r3[:, 0, 0], len(plevs))
    assert r1[2] == o1[2]
    assert np.allclose(r1[:2], o1[:2], rtol=1e-5, atol=1e-4)

    # 2. profile diagnostics
    for src_flag in (0, 1):
        rd = calculate_pi_profile_diagnostics(
            float(sst3[0, 0]), float(psl3[0, 0]), plevs, t3[:, 0, 0], r3[:, 0, 0], len(plevs),
            outflow_source_flag=src_flag, ckcd_in=0.9,
        )
        od = oracle.calculate_pi_profile_diagnostics(
            float(sst3[0, 0]), float(psl3[0, 0]), plevs, t3[:, 0, 0], r3[:, 0, 0], len(plevs),
            outflow_source_flag=src_flag, ckcd_in=0.9,
        )
        assert rd[2] == od[2]
        assert np.allclose(rd[:2] + rd[3:], od[:2] + od[3:], rtol=1e-5, atol=1e-4, equal_nan=True)

    # 3-6. 3D gridded (clean + with missing + diagnostics)
    undef = np.float32(-9.99e33)
    sst3_m = sst3.copy(order="F")
    sst3_m[0, 1] = undef
    r3_m = r3.copy(order="F")
    r3_m[2, 1, 2] = undef

    for fn_name, args in [
        ("calculate_pi_gridded_data", (sst3, psl3, plevs, t3, r3)),
        ("calculate_pi_gridded_with_missing", (sst3_m, psl3, plevs, t3, r3_m)),
    ]:
        r_res = globals()[fn_name](*args)
        o_res = getattr(oracle, fn_name)(*args)
        assert r_res[2] == o_res[2]
        assert np.allclose(r_res[0], o_res[0], rtol=1e-5, atol=1e-4, equal_nan=True)
        assert np.allclose(r_res[1], o_res[1], rtol=1e-5, atol=1e-4, equal_nan=True)

    for fn_name, args in [
        ("calculate_pi_gridded_diagnostics", (sst3, psl3, plevs, t3, r3)),
        ("calculate_pi_gridded_diagnostics_with_missing", (sst3_m, psl3, plevs, t3, r3_m)),
    ]:
        r_res = globals()[fn_name](*args, outflow_source_flag=0, ckcd_in=0.9)
        o_res = getattr(oracle, fn_name)(*args, outflow_source_flag=0, ckcd_in=0.9)
        assert r_res[2] == o_res[2]
        for idx in (0, 1, 3, 4, 5, 6, 7):
            assert np.allclose(r_res[idx], o_res[idx], rtol=1e-5, atol=1e-4, equal_nan=True)
        assert np.isclose(r_res[8], o_res[8], rtol=1e-6, atol=1e-6)

    # 7-10. 4D gridded (clean + with missing + diagnostics)
    sst4_m = sst4.copy(order="F")
    sst4_m[1, 0, 2] = undef
    for fn_name, args in [
        ("calculate_pi_4d_data", (sst4, psl4, plevs, t4, r4)),
        ("calculate_pi_4d_with_missing", (sst4_m, psl4, plevs, t4, r4)),
    ]:
        r_res = globals()[fn_name](*args)
        o_res = getattr(oracle, fn_name)(*args)
        assert r_res[2] == o_res[2]
        assert np.allclose(r_res[0], o_res[0], rtol=1e-5, atol=1e-4, equal_nan=True)
        assert np.allclose(r_res[1], o_res[1], rtol=1e-5, atol=1e-4, equal_nan=True)

    for fn_name, args in [
        ("calculate_pi_4d_diagnostics", (sst4, psl4, plevs, t4, r4)),
        ("calculate_pi_4d_diagnostics_with_missing", (sst4_m, psl4, plevs, t4, r4)),
    ]:
        r_res = globals()[fn_name](*args, outflow_source_flag=1, ckcd_in=0.85)
        o_res = getattr(oracle, fn_name)(*args, outflow_source_flag=1, ckcd_in=0.85)
        assert r_res[2] == o_res[2]
        for idx in (0, 1, 3, 4, 5, 6, 7):
            assert np.allclose(r_res[idx], o_res[idx], rtol=1e-5, atol=1e-4, equal_nan=True)
        assert np.isclose(r_res[8], o_res[8], rtol=1e-6, atol=1e-6)

    # 11. cape helper
    rc = gpi_cape(float(sst3[0, 0]), float(r3[0, 0, 0]), float(plevs[0]), t3[:, 0, 0], r3[:, 0, 0], plevs, len(plevs), 0.0)
    oc = oracle.cape(float(sst3[0, 0]), float(r3[0, 0, 0]), float(plevs[0]), t3[:, 0, 0], r3[:, 0, 0], plevs, len(plevs), 0.0)
    assert rc[3] == oc[3]
    assert np.allclose(rc[:3], oc[:3], rtol=1e-5, atol=1e-4)


def test_differential_oracle_cape_all_8():
    oracle = _load_oracle("calc/cape/cape_core*.so")
    p1, t1, td1 = _sample_sounding_1d()
    p3, t3, td3 = _sample_sounding_3d(nlat=3, nlon=4, order="F")

    assert np.allclose(cape_profile(p1, t1, td1), oracle.cape_profile(p1, t1, td1), rtol=1e-12, atol=1e-12)
    assert np.allclose(parcel_profile(p1, t1, td1), oracle.parcel_profile(p1, t1, td1), rtol=1e-12, atol=1e-12)

    mup_r = most_unstable_parcel(p1, t1, td1, depth=300.0)
    mup_o = oracle.most_unstable_parcel(p1, t1, td1, depth=300.0)
    assert mup_r[3] == mup_o[3]
    assert np.allclose(mup_r[:3], mup_o[:3], rtol=1e-12, atol=1e-12)
    assert np.allclose(mucape_profile(p1, t1, td1, depth=300.0), oracle.mucape_profile(p1, t1, td1, depth=300.0), rtol=1e-12, atol=1e-12)

    for a, b in zip(cape_grid(p3, t3, td3), oracle.cape_grid(p3, t3, td3)):
        assert np.allclose(a, b, rtol=1e-12, atol=1e-12)
    assert np.allclose(parcel_profile_grid(p3, t3, td3), oracle.parcel_profile_grid(p3, t3, td3), rtol=1e-12, atol=1e-12)

    mupg_r = most_unstable_parcel_grid(p3, t3, td3, depth=300.0)
    mupg_o = oracle.most_unstable_parcel_grid(p3, t3, td3, depth=300.0)
    for idx in range(3):
        assert np.allclose(mupg_r[idx], mupg_o[idx], rtol=1e-12, atol=1e-12, equal_nan=True)
    assert np.array_equal(mupg_r[3], mupg_o[3])

    for a, b in zip(mucape_grid(p3, t3, td3, depth=300.0), oracle.mucape_grid(p3, t3, td3, depth=300.0)):
        assert np.allclose(a, b, rtol=1e-12, atol=1e-12)


def test_differential_oracle_dcape_and_srh():
    dc_oracle = _load_oracle("calc/dcape/dcape_core*.so")
    srh_oracle = _load_oracle("calc/srh/srh_core*.so")

    p1, t1, td1 = _sample_sounding_1d()
    p3, t3, td3 = _sample_sounding_3d(nlat=3, nlon=4, order="F")
    assert np.isclose(dcape_profile(p1, t1, td1), dc_oracle.dcape_profile(p1, t1, td1), rtol=1e-12, atol=1e-12)
    assert np.allclose(dcape_grid(p3, t3, td3), dc_oracle.dcape_grid(p3, t3, td3), rtol=1e-12, atol=1e-12)

    h1 = np.array([250.0, 700.0, 1500.0, 3100.0, 5720.0, 7120.0], dtype=np.float64)
    u1 = np.array([-1.0, 0.0, 2.0, 8.0, 16.0, 22.0], dtype=np.float64)
    v1 = np.array([2.0, 7.0, 10.0, 13.0, 19.0, 10.0], dtype=np.float64)
    assert np.allclose(
        srh_profile(h1, u1, v1, 2000.0, bottom=250.0, storm_u=6.0, storm_v=8.0),
        srh_oracle.srh_profile(h1, u1, v1, 2000.0, bottom=250.0, storm_u=6.0, storm_v=8.0),
        rtol=1e-12,
        atol=1e-12,
    )

    h3 = np.broadcast_to(h1[:, None, None], (6, 3, 4)).copy(order="F")
    u3 = np.broadcast_to(u1[:, None, None], (6, 3, 4)).copy(order="F")
    v3 = np.broadcast_to(v1[:, None, None], (6, 3, 4)).copy(order="F")
    for a, b in zip(
        srh_grid(h3, u3, v3, 2000.0, bottom=250.0, storm_u=6.0, storm_v=8.0),
        srh_oracle.srh_grid(h3, u3, v3, 2000.0, bottom=250.0, storm_u=6.0, storm_v=8.0),
    ):
        assert np.allclose(a, b, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("iopt", [0, 1])
def test_differential_oracle_geostrophic(iopt):
    oracle = _load_oracle("calc/geostrophic/geostrophicwind*.so")
    glat = np.linspace(-70.0, 70.0, 9)
    glon = np.linspace(0.0, 330.0, 12)
    zmsg = -999.0
    z2 = np.asfortranarray(
        5500.0 + 150.0 * np.sin(np.deg2rad(glat))[:, None] * np.cos(np.deg2rad(glon))[None, :]
    )
    z2[4, 5] = zmsg  # missing point

    for fn in (z2geouv, zuvnew, z2guv):
        o_fn = getattr(oracle, fn.__name__)
        ug_r, vg_r = fn(z2, zmsg, glon, glat, iopt)
        ug_o, vg_o = o_fn(z2, zmsg, glon, glat, iopt)
        assert np.allclose(ug_r, ug_o, rtol=1e-12, atol=1e-12)
        assert np.allclose(vg_r, vg_o, rtol=1e-12, atol=1e-12)

    # Keyword + explicit-dim forms
    ug_kw, vg_kw = z2geouv(z2, zmsg=zmsg, glon=glon, glat=glat, iopt=iopt)
    ug_7, vg_7 = z2geouv(z2, 9, 12, zmsg, glon, glat, iopt)
    assert np.allclose(ug_kw, ug_7, rtol=1e-14, atol=1e-14)
    assert np.allclose(vg_kw, vg_7, rtol=1e-14, atol=1e-14)

    z3 = np.asfortranarray(np.repeat(z2[:, :, None], 3, axis=2) + np.arange(3)[None, None, :] * 10.0)
    ug3_r, vg3_r = z2geouv_3d(z3, zmsg, glon, glat, iopt)
    ug3_o, vg3_o = oracle.z2geouv_3d(z3, zmsg, glon, glat, iopt)
    assert np.allclose(ug3_r, ug3_o, rtol=1e-12, atol=1e-12)
    assert np.allclose(vg3_r, vg3_o, rtol=1e-12, atol=1e-12)

    z4 = np.asfortranarray(np.repeat(z3[:, :, :, None], 2, axis=3))
    ug4_r, vg4_r = z2geouv_4d(z4, zmsg, glon, glat, iopt)
    ug4_o, vg4_o = oracle.z2geouv_4d(z4, zmsg, glon, glat, iopt)
    assert np.allclose(ug4_r, ug4_o, rtol=1e-12, atol=1e-12)
    assert np.allclose(vg4_r, vg4_o, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("punit", [0, 1])
def test_differential_oracle_troposphere(punit):
    oracle = _load_oracle("calc/troposphere/tropopause_height*.so")
    p_hpa = np.array([50.0, 100.0, 150.0, 200.0, 250.0, 300.0, 400.0, 500.0, 700.0, 850.0, 1000.0])
    pfull = p_hpa if punit == 0 else p_hpa * 100.0
    t1 = np.array([215.0, 205.0, 208.0, 214.0, 222.0, 232.0, 248.0, 260.0, 276.0, 286.0, 296.0])
    nlev = len(pfull)
    nlevm = nlev + 1
    tmsg = -999.0
    lapsec = 2.0

    r1 = tropopause_profile_1d(nlevm, pfull, t1, tmsg, lapsec, punit)
    o1 = oracle.tropopause_profile_1d(nlevm, pfull, t1, tmsg, lapsec, punit)
    assert r1[2] == o1[2] and r1[4] == o1[4]
    assert np.allclose([r1[0], r1[1], r1[3]], [o1[0], o1[1], o1[3]], rtol=1e-12, atol=1e-12)

    rng = np.random.default_rng(77 + punit)
    t2 = np.asfortranarray(t1[None, :] + rng.normal(0.0, 1.0, size=(5, nlev)))
    t2[2, 3] = tmsg
    r2 = tropopause_grid_2d(nlevm, pfull, t2, tmsg, lapsec, punit)
    o2 = oracle.tropopause_grid_2d(nlevm, pfull, t2, tmsg, lapsec, punit)
    for idx in (0, 1, 3):
        assert np.allclose(r2[idx], o2[idx], rtol=1e-12, atol=1e-12)
    assert np.array_equal(r2[2], o2[2]) and np.array_equal(r2[4], o2[4])

    t3 = np.asfortranarray(t1[None, None, :] + rng.normal(0.0, 1.0, size=(3, 4, nlev)))
    r3 = tropopause_grid_3d(nlevm, pfull, t3, tmsg, lapsec, punit)
    o3 = oracle.tropopause_grid_3d(nlevm, pfull, t3, tmsg, lapsec, punit)
    for idx in (0, 1, 3):
        assert np.allclose(r3[idx], o3[idx], rtol=1e-12, atol=1e-12)
    assert np.array_equal(r3[2], o3[2]) and np.array_equal(r3[4], o3[4])

    t4 = np.asfortranarray(t1[None, None, :, None] + rng.normal(0.0, 1.0, size=(2, 3, nlev, 2)))
    r4 = tropopause_grid_4d(nlevm, pfull, t4, tmsg, lapsec, punit)
    o4 = oracle.tropopause_grid_4d(nlevm, pfull, t4, tmsg, lapsec, punit)
    for idx in (0, 1, 3):
        assert np.allclose(r4[idx], o4[idx], rtol=1e-12, atol=1e-12)
    assert np.array_equal(r4[2], o4[2]) and np.array_equal(r4[4], o4[4])


def test_differential_oracle_growth_rate_all_3():
    oracle = _load_oracle("calc/growth_rate/growth_rate_kernels*.so")

    lat_g = np.linspace(15.0, 75.0, 19)
    u_g = 28.0 * np.exp(-((lat_g - 45.0) / 10.0) ** 2)
    gr_r, ier_r = dbarot_growth_rate_1d(lat_g, u_g)
    gr_o, ier_o = oracle.dbarot_growth_rate_1d(lat_g, u_g)
    assert ier_r == ier_o == 0
    assert np.isclose(gr_r, gr_o, rtol=1e-12, atol=1e-14)

    p_g = np.linspace(25000.0, 100000.0, 16)
    t_g = 220.0 + 70.0 * (p_g / 100000.0) ** 0.28
    u_bg = 40.0 - 35.0 * (p_g - 25000.0) / 75000.0
    th_g = t_g * (100000.0 / p_g) ** (287.04 / 1004.7)
    for mode, count, zlen, smooth in [(1, 200, 1.0e7, 1), (2, 40, 2.8e7, 3)]:
        b_r, bier_r = dbaroc_growth_rate_1d(u_bg, th_g, p_g, t_g, 1.0e-4, 1.6e-11, smooth, mode, count, zlen)
        b_o, bier_o = oracle.dbaroc_growth_rate_1d(u_bg, th_g, p_g, t_g, 1.0e-4, 1.6e-11, smooth, mode, count, zlen)
        assert bier_r == bier_o
        assert np.isclose(b_r, b_o, rtol=1e-11, atol=1e-14, equal_nan=True)

    src_p = np.array([20000.0, 40000.0, 60000.0, 80000.0, 100000.0])
    u_in = np.asfortranarray(
        np.column_stack([np.array([8.0, 14.0, 24.0, 32.0, 38.0]), np.array([9.0, 15.0, 22.0, 30.0, 36.0])])
    )
    t_in = np.asfortranarray(np.column_stack([np.array([220.0, 235.0, 255.0, 272.0, 288.0])] * 2))
    tgt_p = np.asfortranarray(
        np.column_stack([np.linspace(20000.0, 100000.0, 8), np.linspace(25000.0, 100000.0, 8)])
    )
    f_arr = np.array([1.0e-4, 1.1e-4])
    b_arr = np.array([1.6e-11, 1.5e-11])
    z_arr = np.array([2.8e7, 2.8e7])
    for ikind in (1, 2):
        gp_r, ier_pr = dbaroc_growth_rate_profiles(u_in, t_in, src_p, tgt_p, f_arr, b_arr, ikind, 1, 1, 200, z_arr)
        gp_o, ier_po = oracle.dbaroc_growth_rate_profiles(u_in, t_in, src_p, tgt_p, f_arr, b_arr, ikind, 1, 1, 200, z_arr)
        assert np.array_equal(ier_pr, ier_po)
        assert np.allclose(gp_r, gp_o, rtol=1e-11, atol=1e-14, equal_nan=True)
