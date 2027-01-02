"""Pure-Rust dynamics (geostrophic, troposphere, growth_rate) tests and differential parity checks."""

from __future__ import annotations

import numpy as np
import pytest
from _oracle_helpers import load_oracle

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
from skybornbackend.calc.troposphere.tropopause_height import (
    tropopause_grid_2d,
    tropopause_grid_3d,
    tropopause_grid_4d,
    tropopause_grid_c_order,
    tropopause_profile_1d,
)


def test_dynamics_ci_and_layouts():
    glat = np.linspace(-60.0, 60.0, 7)
    glon = np.linspace(0.0, 330.0, 12)
    z = np.asfortranarray(
        5500.0 + 120.0 * np.sin(np.deg2rad(glat))[:, None] * np.cos(np.deg2rad(glon))[None, :]
    )
    ug_c, vg_c = z2geouv(np.ascontiguousarray(z), -999.0, glon, glat, 1)
    ug_f, vg_f = z2geouv(z, -999.0, glon, glat, 1)
    assert np.allclose(ug_c, ug_f, rtol=1e-14, atol=1e-14)
    assert np.allclose(vg_c, vg_f, rtol=1e-14, atol=1e-14)

    # 4D C-order vs F-order parity with non-square trailing dims (3, 4)
    rng4 = np.random.default_rng(7)
    z4_base = z[:, :, None, None] + rng4.normal(0.0, 20.0, size=(7, 12, 3, 4))
    z4_base[3, 4, 1, 2] = -999.0
    ug4_c, vg4_c = z2geouv_4d(np.ascontiguousarray(z4_base), -999.0, glon, glat, 1)
    ug4_f, vg4_f = z2geouv_4d(np.asfortranarray(z4_base), -999.0, glon, glat, 1)
    assert np.allclose(ug4_c, ug4_f, rtol=1e-14, atol=1e-14)
    assert np.allclose(vg4_c, vg4_f, rtol=1e-14, atol=1e-14)

    p_tr = np.array([50.0, 100.0, 150.0, 200.0, 250.0, 300.0, 400.0, 500.0, 700.0, 850.0, 1000.0])
    t_tr = np.array([215.0, 205.0, 208.0, 214.0, 222.0, 232.0, 248.0, 260.0, 276.0, 286.0, 296.0])
    ptrop, htrop, itrop, lr, ok = tropopause_profile_1d(len(p_tr) + 1, p_tr, t_tr, -999.0, 2.0, 0)
    assert ok and 50.0 < ptrop < 500.0 and htrop > 5000.0

    lat_g = np.linspace(20.0, 70.0, 15)
    u_g = 25.0 * np.exp(-(((lat_g - 45.0) / 10.0) ** 2))
    g_max, ier = dbarot_growth_rate_1d(lat_g, u_g)
    assert ier == 0 and g_max > 0.0


def test_tropopause_grid_c_order_ci():
    rng = np.random.default_rng(123)
    p_tr = np.array([50.0, 100.0, 150.0, 200.0, 250.0, 300.0, 400.0, 500.0, 700.0, 850.0, 1000.0])
    t_base = np.array([215.0, 205.0, 208.0, 214.0, 222.0, 232.0, 248.0, 260.0, 276.0, 286.0, 296.0])
    nlev = len(p_tr)
    # 4D ERA5-style (time=2, lev=11, lat=4, lon=5)
    t_4d_c = np.ascontiguousarray(t_base[None, :, None, None] + rng.normal(0.0, 1.5, size=(2, nlev, 4, 5)))
    t_4d_c[1, 3, 2, 1] = -999.0
    # Reference via legacy 4D (lat, lon, lev, time) F-order
    t_4d_f = np.asfortranarray(np.transpose(t_4d_c, (2, 3, 1, 0)))
    ref = tropopause_grid_4d(nlev + 1, p_tr, t_4d_f, -999.0, 2.0, 0)
    # Restore legacy (lat, lon, time) -> (time, lat, lon)
    ref_c = [np.transpose(np.asarray(arr), (2, 0, 1)) for arr in ref]

    for lev_axis in (1, -3):
        got = tropopause_grid_c_order(t_4d_c, p_tr, lev_axis=lev_axis, tmsg=-999.0, lapsec=2.0, punit=0)
        for i in range(5):
            assert got[i].flags["C_CONTIGUOUS"]
            assert got[i].shape == (2, 4, 5)
        for i in (0, 1, 3):
            assert np.allclose(got[i], ref_c[i], rtol=1e-12, atol=1e-12)
        assert np.array_equal(got[2], ref_c[2])
        assert np.array_equal(got[4], ref_c[4])

    # Float32 C-order with lev_axis=-1 and strided view
    t_last_f32 = np.ascontiguousarray(np.moveaxis(t_4d_c, 1, -1).astype(np.float32))
    got_f32 = tropopause_grid_c_order(t_last_f32, p_tr.astype(np.float32), lev_axis=-1)
    assert got_f32[0].shape == (2, 4, 5)
    assert np.array_equal(got_f32[4], ref_c[4])
    assert np.allclose(got_f32[0], ref_c[0], rtol=1e-5, atol=1e-4)

    # Strided non-contiguous view
    got_strided = tropopause_grid_c_order(t_4d_f, p_tr, lev_axis=2)
    for i in (0, 1, 3):
        assert np.allclose(got_strided[i], np.asarray(ref[i]), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("iopt", [0, 1])
def test_differential_oracle_geostrophic(iopt):
    oracle = load_oracle("calc/geostrophic/geostrophicwind*.so")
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
    oracle = load_oracle("calc/troposphere/tropopause_height*.so")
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
    oracle = load_oracle("calc/growth_rate/growth_rate_kernels*.so")

    lat_g = np.linspace(15.0, 75.0, 19)
    u_g = 28.0 * np.exp(-(((lat_g - 45.0) / 10.0) ** 2))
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
        b_o, bier_o = oracle.dbaroc_growth_rate_1d(
            u_bg, th_g, p_g, t_g, 1.0e-4, 1.6e-11, smooth, mode, count, zlen
        )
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
        gp_r, ier_pr = dbaroc_growth_rate_profiles(
            u_in, t_in, src_p, tgt_p, f_arr, b_arr, ikind, 1, 1, 200, z_arr
        )
        gp_o, ier_po = oracle.dbaroc_growth_rate_profiles(
            u_in, t_in, src_p, tgt_p, f_arr, b_arr, ikind, 1, 1, 200, z_arr
        )
        assert np.array_equal(ier_pr, ier_po)
        assert np.allclose(gp_r, gp_o, rtol=1e-11, atol=1e-14, equal_nan=True)


@pytest.mark.parametrize("bad_count", [1_000_001, 2_147_483_647])
def test_baroc_growth_rate_rejects_oversized_wavenumber_count(bad_count):
    u = np.array([5.0, 10.0, 20.0], dtype=np.float64)
    theta = np.array([290.0, 295.0, 310.0], dtype=np.float64)
    pressure = np.array([100000.0, 85000.0, 50000.0], dtype=np.float64)
    temperature = np.array([290.0, 280.0, 260.0], dtype=np.float64)

    with pytest.raises((ValueError, MemoryError)):
        dbaroc_growth_rate_1d(u, theta, pressure, temperature, 1e-4, 1.6e-11, 1, 1, bad_count, 1.0)

    u_in = np.asfortranarray(np.column_stack([u, u, u, u]))
    t_in = np.asfortranarray(np.column_stack([temperature] * 4))
    src_p = np.array([50000.0, 85000.0, 100000.0], dtype=np.float64)
    tgt_p = np.asfortranarray(np.column_stack([src_p] * 4))
    f_arr = np.full(4, 1e-4, dtype=np.float64)
    b_arr = np.full(4, 1.6e-11, dtype=np.float64)
    z_arr = np.ones(4, dtype=np.float64)

    with pytest.raises((ValueError, MemoryError)):
        dbaroc_growth_rate_profiles(u_in, t_in, src_p, tgt_p, f_arr, b_arr, 1, 1, 1, bad_count, z_arr)


@pytest.mark.parametrize("small_count", [-5, 0, 1])
def test_baroc_growth_rate_preserves_ier_3_for_small_wavenumber_count(small_count):
    u = np.array([5.0, 10.0, 20.0], dtype=np.float64)
    theta = np.array([290.0, 295.0, 310.0], dtype=np.float64)
    pressure = np.array([100000.0, 85000.0, 50000.0], dtype=np.float64)
    temperature = np.array([290.0, 280.0, 260.0], dtype=np.float64)

    growth, ier = dbaroc_growth_rate_1d(
        u, theta, pressure, temperature, 1e-4, 1.6e-11, 1, 1, small_count, 1.0
    )
    assert ier == 3
    assert np.isnan(growth)
