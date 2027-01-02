"""Pure-Rust interpolation & regrid kernel tests and differential parity checks."""

from __future__ import annotations

import sys
import threading

import numpy as np
import pytest
from _oracle_helpers import load_oracle, sample_curvilinear_grid, sample_hybrid_profile

from skybornbackend.interp.fortran.grid2triple import grid2triple
from skybornbackend.interp.fortran.int2p_kernels import (
    dinterp_pressure_1d,
    interp_pressure_nd,
)
from skybornbackend.interp.fortran.isentropic_kernels import (
    dinterp_to_isentropic_corder_into,
    interp_to_isentropic_nd,
)
from skybornbackend.interp.fortran.rcm2points import drcm2points, drcm2points_corder
from skybornbackend.interp.fortran.rcm2rgrid import (
    drcm2rgrid,
    drcm2rgrid_corder,
    drgrid2rcm,
    drgrid2rcm_corder,
)
from skybornbackend.interp.fortran.triple2grid import triple2grid1, triple2grid1_batch
from skybornbackend.interp.fortran.vinth2p_kernels import (
    ddelta_pressure_hybrid_pa,
    ddelta_pressure_hybrid_pa_into,
    delta_pressure_hybrid_nd,
    dgeopotential_height_hybrid_corder_pa_into,
    dpressure_at_hybrid_levels_pa,
    dpressure_at_hybrid_levels_pa_into,
    dsigma2hybrid_nodes,
    dsigma2hybrid_nodes_corder_into,
    dsigma2hybrid_nodes_into,
    dvinth2p_ecmwf_nodes_corder_pa_into,
    dvinth2p_ecmwf_nodes_pa,
    dvinth2p_ecmwf_nodes_pa_into,
    dvinth2p_nodes_corder_pa_into,
    dvinth2p_nodes_pa,
    dvinth2p_nodes_pa_into,
    geopotential_height_hybrid_nd,
    hybrid_hydrostatic_nd,
    interp_hybrid_to_pressure_nd,
    interp_hybrid_to_pressure_reduce_nd,
)
from skybornbackend.interp.regrid import (
    bilinear_regrid,
    bilinear_regrid_nd,
    conservative_latitude_weights,
    conservative_longitude_weights,
    conservative_regrid,
    nearest_neighbor_indices,
    nearest_regrid_apply,
)


def test_regrid_functional():
    # Conservative weights sum to 1 along source dimension inside interior domain
    slon = np.linspace(0.0, 355.0, 72)
    slat = np.linspace(-87.5, 87.5, 36)
    tlon = np.linspace(5.0, 350.0, 36)
    tlat = np.linspace(-80.0, 80.0, 17)
    lw = conservative_longitude_weights(slon, tlon)
    aw = conservative_latitude_weights(slat, tlat)
    assert np.allclose(lw.sum(axis=1), 1.0, atol=1e-12)
    assert np.allclose(aw.sum(axis=1), 1.0, atol=1e-12)

    field = np.full((2, len(slon), len(slat)), 4.5, dtype=np.float64)
    out_cons = conservative_regrid(field, lw, aw)
    assert out_cons.shape == (2, len(tlon), len(tlat))
    assert np.allclose(out_cons, 4.5, atol=1e-12)

    out_bilin = bilinear_regrid_nd(field, slon, slat, tlon, tlat)
    assert out_bilin.shape == (2, len(tlon), len(tlat))
    assert np.allclose(out_bilin, 4.5, atol=1e-12)

    idx = nearest_neighbor_indices(slon, slat, tlon, tlat)
    for dt in (np.float64, np.float32, np.int32, bool):
        src_t = np.ones((2, len(slon), len(slat)), dtype=dt)
        res_t = nearest_regrid_apply(src_t, idx, len(tlon), len(tlat))
        assert res_t.dtype == dt and res_t.shape == (2, len(tlon), len(tlat))


def test_regrid_strided_and_reversed_1d_inputs():
    rng = np.random.default_rng(2027)

    # Reversed views ([::-1], negative stride) and strided views ([::2], stride > 1)
    # plus contiguous slices ([1:-1]) for all 6 regrid functions with 1D array inputs.
    slon_views = {
        "reversed": np.linspace(355.0, 0.0, 36)[::-1],
        "strided": np.linspace(0.0, 355.0, 72)[::2],
        "sliced": np.linspace(-5.0, 360.0, 38)[1:-1],
    }
    slat_views = {
        "reversed": np.linspace(85.0, -85.0, 18)[::-1],
        "strided": np.linspace(-85.0, 85.0, 36)[::2],
        "sliced": np.linspace(-88.0, 88.0, 20)[1:-1],
    }
    tlon_views = {
        "reversed": np.linspace(350.0, 5.0, 20)[::-1],
        "strided": np.linspace(5.0, 350.0, 40)[::2],
        "sliced": np.linspace(0.0, 355.0, 22)[1:-1],
    }
    tlat_views = {
        "reversed": np.linspace(80.0, -80.0, 11)[::-1],
        "strided": np.linspace(-80.0, 80.0, 22)[::2],
        "sliced": np.linspace(-85.0, 85.0, 13)[1:-1],
    }

    for kind in ("reversed", "strided", "sliced"):
        slon = slon_views[kind]
        slat = slat_views[kind]
        tlon = tlon_views[kind]
        tlat = tlat_views[kind]
        if kind in ("reversed", "strided"):
            assert not slon.flags.c_contiguous
            assert not slat.flags.c_contiguous
            assert not tlon.flags.c_contiguous
            assert not tlat.flags.c_contiguous
        else:
            assert slon.flags.c_contiguous

        slon_c = np.ascontiguousarray(slon)
        slat_c = np.ascontiguousarray(slat)
        tlon_c = np.ascontiguousarray(tlon)
        tlat_c = np.ascontiguousarray(tlat)

        aw = conservative_latitude_weights(slat, tlat)
        aw_ref = conservative_latitude_weights(slat_c, tlat_c)
        assert np.array_equal(aw, aw_ref, equal_nan=True)

        lw = conservative_longitude_weights(slon, tlon)
        lw_ref = conservative_longitude_weights(slon_c, tlon_c)
        assert np.array_equal(lw, lw_ref, equal_nan=True)

        field_2d = rng.standard_normal((len(slon), len(slat)))
        field_3d = rng.standard_normal((3, len(slon), len(slat)))
        field_3d[1, 2:5, 3:6] = np.nan

        b2 = bilinear_regrid(field_2d, slon, slat, tlon, tlat)
        b2_ref = bilinear_regrid(field_2d, slon_c, slat_c, tlon_c, tlat_c)
        assert np.array_equal(b2, b2_ref, equal_nan=True)

        bn = bilinear_regrid_nd(field_3d, slon, slat, tlon, tlat)
        bn_ref = bilinear_regrid_nd(field_3d, slon_c, slat_c, tlon_c, tlat_c)
        assert np.array_equal(bn, bn_ref, equal_nan=True)

        idx = nearest_neighbor_indices(slon, slat, tlon, tlat)
        idx_ref = nearest_neighbor_indices(slon_c, slat_c, tlon_c, tlat_c)
        assert np.array_equal(idx, idx_ref)

        # Exercise nearest_regrid_apply with reversed and strided 1D index views
        idx_rev = idx[::-1]
        assert not idx_rev.flags.c_contiguous
        applied_rev = nearest_regrid_apply(field_3d, idx_rev, len(tlon), len(tlat))
        applied_rev_ref = nearest_regrid_apply(field_3d, np.ascontiguousarray(idx_rev), len(tlon), len(tlat))
        assert np.array_equal(applied_rev, applied_rev_ref, equal_nan=True)

        idx_buf = np.empty(2 * len(idx), dtype=idx.dtype)
        idx_buf[::2] = idx
        idx_strided = idx_buf[::2]
        assert not idx_strided.flags.c_contiguous
        applied_strided = nearest_regrid_apply(field_3d, idx_strided, len(tlon), len(tlat))
        applied_strided_ref = nearest_regrid_apply(field_3d, idx, len(tlon), len(tlat))
        assert np.array_equal(applied_strided, applied_strided_ref, equal_nan=True)

    # Also verify zero-sized outer dimension path with non-contiguous indices
    zero_outer = np.empty((0, 4, 4), dtype=np.float64)
    idx_zero_rev = np.array([3, 2, 1, 0], dtype=np.intp)[::-1]
    assert not idx_zero_rev.flags.c_contiguous
    out_zero = nearest_regrid_apply(zero_outer, idx_zero_rev, 2, 2)
    assert out_zero.shape == (0, 2, 2)


def test_nearest_regrid_apply_rejects_object_dtypes_and_handles_zero_sizes():
    sentinel = object()
    indices = np.array([0, 0, 0, 0], dtype=np.intp)

    # Plain object dtype must be rejected without touching reference counts.
    obj_field = np.array([[sentinel]], dtype=object)
    before = sys.getrefcount(sentinel)
    with pytest.raises(TypeError, match="object"):
        nearest_regrid_apply(obj_field, indices, 2, 2)
    assert sys.getrefcount(sentinel) == before

    # Structured dtype containing a nested object field must also be rejected.
    struct_obj_dtype = np.dtype([("a", "i4"), ("obj", object)])
    struct_obj_field = np.array([[(1, sentinel)]], dtype=struct_obj_dtype)
    before_struct = sys.getrefcount(sentinel)
    with pytest.raises(TypeError, match="object"):
        nearest_regrid_apply(struct_obj_field, indices, 2, 2)
    assert sys.getrefcount(sentinel) == before_struct

    # Non-object structured dtype must continue to work via the native path.
    plain_struct_dtype = np.dtype([("a", "i4"), ("b", "f8")])
    plain_struct = np.array([[(1, 1.5), (2, 2.5)], [(3, 3.5), (4, 4.5)]], dtype=plain_struct_dtype)
    out_struct = nearest_regrid_apply(plain_struct, np.array([3, 0], dtype=np.intp), 1, 2)
    assert out_struct.dtype == plain_struct_dtype
    assert out_struct.shape == (1, 2)
    assert out_struct[0, 0]["a"] == 4 and out_struct[0, 1]["a"] == 1

    # Zero-itemsize dtype must not panic and must still validate index bounds.
    zero_item_field = np.empty((2, 2), dtype=np.dtype([]))
    out_zero_item = nearest_regrid_apply(zero_item_field, np.array([0, 3], dtype=np.intp), 1, 2)
    assert out_zero_item.dtype == np.dtype([])
    assert out_zero_item.shape == (1, 2)
    with pytest.raises(ValueError, match="out of bounds"):
        nearest_regrid_apply(zero_item_field, np.array([0, 4], dtype=np.intp), 1, 2)

    # Zero-sized outer dimension must not panic and must still validate index bounds.
    zero_outer_field = np.empty((0, 2, 2), dtype=np.float64)
    out_zero_outer = nearest_regrid_apply(zero_outer_field, np.array([0, 1], dtype=np.intp), 1, 2)
    assert out_zero_outer.dtype == np.float64
    assert out_zero_outer.shape == (0, 1, 2)
    with pytest.raises(ValueError, match="out of bounds"):
        nearest_regrid_apply(zero_outer_field, np.array([-1, 0], dtype=np.intp), 1, 2)


def test_differential_oracle_regrid():
    oracle = load_oracle("interp/regrid*.so")
    rng = np.random.default_rng(77)
    slon = np.linspace(0.0, 355.0, 72)
    slat = np.linspace(-88.0, 88.0, 36)
    tlon = np.linspace(2.5, 352.5, 40)
    tlat = np.linspace(-85.0, 85.0, 21)

    lw_r = conservative_longitude_weights(slon, tlon)
    lw_o = oracle.conservative_longitude_weights(slon, tlon)
    assert np.max(np.abs(lw_r - lw_o)) <= 1e-13

    aw_r = conservative_latitude_weights(slat, tlat)
    aw_o = oracle.conservative_latitude_weights(slat, tlat)
    assert np.max(np.abs(aw_r - aw_o)) <= 1e-13

    field_2d = rng.standard_normal((len(slon), len(slat)))
    field_3d = rng.standard_normal((4, len(slon), len(slat)))
    field_3d[1, 5:10, 8:14] = np.nan

    assert (
        np.max(
            np.abs(
                np.nan_to_num(conservative_regrid(field_3d, lw_r, aw_r))
                - np.nan_to_num(oracle.conservative_regrid(field_3d, lw_o, aw_o))
            )
        )
        <= 1e-13
    )
    assert np.array_equal(
        np.isnan(conservative_regrid(field_3d, lw_r, aw_r)),
        np.isnan(oracle.conservative_regrid(field_3d, lw_o, aw_o)),
    )

    b2_r = bilinear_regrid(field_2d, slon, slat, tlon, tlat)
    b2_o = oracle.bilinear_regrid(field_2d, slon, slat, tlon, tlat)
    assert np.max(np.abs(b2_r - b2_o)) <= 1e-13

    bn_r = bilinear_regrid_nd(field_3d, slon, slat, tlon, tlat)
    bn_o = oracle.bilinear_regrid_nd(field_3d, slon, slat, tlon, tlat)
    assert np.max(np.abs(np.nan_to_num(bn_r) - np.nan_to_num(bn_o))) <= 1e-13
    assert np.array_equal(np.isnan(bn_r), np.isnan(bn_o))

    idx_r = nearest_neighbor_indices(slon, slat, tlon, tlat)
    idx_o = oracle.nearest_neighbor_indices(slon, slat, tlon, tlat)
    assert np.array_equal(idx_r, idx_o)

    for arr in (
        field_3d,
        field_3d.astype(np.float32),
        rng.integers(-50, 50, size=field_3d.shape, dtype=np.int32),
        rng.random(field_3d.shape) > 0.5,
    ):
        a_r = nearest_regrid_apply(arr, idx_r, len(tlon), len(tlat))
        a_o = oracle.nearest_regrid_apply(arr, idx_o, len(tlon), len(tlat))
        assert a_r.dtype == a_o.dtype
        assert np.array_equal(a_r, a_o, equal_nan=True)


def test_regrid_periodic_regional_bounds_mask_and_na_thres():
    # Regional conservative weights with local bounds and unmapped_to_nan=True
    slon = np.deg2rad(np.array([245.0, 255.0, 265.0, 275.0]))
    slat = np.deg2rad(np.array([35.0, 45.0]))
    tlon = np.deg2rad(np.array([220.0, 250.0, 270.0, 310.0]))
    tlat = np.deg2rad(np.array([10.0, 40.0, 70.0]))

    wx = conservative_longitude_weights(slon, tlon, periodic=False, unmapped_to_nan=True)
    wl = conservative_latitude_weights(slat, tlat, unmapped_to_nan=True, infer_local_bounds=True)
    assert np.all(wx[0] == 0.0) and np.all(wx[-1] == 0.0)
    assert np.all(wl[0] == 0.0) and np.all(wl[-1] == 0.0)

    field = np.full((2, len(slon), len(slat)), 7.5, dtype=np.float64)
    out = conservative_regrid(field, wx, wl)
    assert np.all(np.isnan(out[:, 0, :])) and np.all(np.isnan(out[:, -1, :]))
    assert np.all(np.isnan(out[:, :, 0])) and np.all(np.isnan(out[:, :, -1]))
    assert np.allclose(out[:, 1:3, 1], 7.5, atol=1e-12)

    # Explicit bounds + skipna + na_thres + 2D mask (Fortran-ordered mask too)
    sb_x = np.array([0.0, 0.5, 1.0])
    tb_x = np.array([0.0, 1.0])
    sb_y = np.array([-0.5, 0.0, 0.5])
    tb_y = np.array([-0.5, 0.5])
    wx2 = conservative_longitude_weights(
        np.array([0.25, 0.75]),
        np.array([0.5]),
        src_bounds=sb_x,
        tgt_bounds=tb_x,
        periodic=False,
        unmapped_to_nan=True,
    )
    wl2 = conservative_latitude_weights(
        np.array([-0.25, 0.25]),
        np.array([0.0]),
        src_bounds=sb_y,
        tgt_bounds=tb_y,
        unmapped_to_nan=True,
        infer_local_bounds=True,
    )
    f2 = np.array([[np.nan, 2.0], [4.0, 6.0]], dtype=np.float64)
    assert np.isnan(conservative_regrid(f2, wx2, wl2, skipna=False)[0, 0])
    assert np.isnan(conservative_regrid(f2, wx2, wl2, skipna=True, na_thres=0.2)[0, 0])
    assert np.isclose(conservative_regrid(f2, wx2, wl2, skipna=True, na_thres=0.25)[0, 0], 4.0)

    clean = np.array([[100.0, 2.0], [200.0, 6.0]], dtype=np.float64)
    mask_f = np.asfortranarray(np.array([[False, True], [False, True]], dtype=bool))
    assert np.isnan(conservative_regrid(clean, wx2, wl2, skipna=True, na_thres=0.49, mask=mask_f)[0, 0])
    assert np.isclose(conservative_regrid(clean, wx2, wl2, skipna=True, na_thres=0.5, mask=mask_f)[0, 0], 4.0)

    # Periodic bilinear across 0/360 seam
    blon = np.deg2rad(np.array([0.0, 90.0, 180.0, 270.0]))
    blat = np.deg2rad(np.array([-45.0, 0.0, 45.0]))
    bfield = np.cos(blon)[:, None] + 2.0 * blat[None, :]
    b_out = bilinear_regrid(
        bfield,
        blon,
        blat,
        np.deg2rad(np.array([-45.0, 315.0])),
        np.deg2rad(np.array([0.0])),
        periodic=True,
        unmapped_to_nan=True,
    )
    assert np.allclose(b_out, 0.5, atol=1e-12)
    b_oob = bilinear_regrid(
        bfield,
        blon,
        blat,
        np.deg2rad(np.array([-45.0, 315.0])),
        np.deg2rad(np.array([0.0])),
        periodic=False,
        unmapped_to_nan=True,
    )
    assert np.all(np.isnan(b_oob))

    # Bilinear ND with skipna, na_thres, and 2D mask
    f3 = np.stack([f2, clean], axis=0)
    b_skip = bilinear_regrid_nd(
        f3,
        np.array([0.0, 1.0]),
        np.array([0.0, 1.0]),
        np.array([0.5]),
        np.array([0.5]),
        skipna=True,
        na_thres=0.5,
        mask=mask_f,
    )
    assert np.allclose(b_skip[:, 0, 0], 4.0, atol=1e-12)

    # Validation errors
    with pytest.raises(ValueError, match="na_thres"):
        conservative_regrid(clean, wx2, wl2, na_thres=1.2)
    with pytest.raises(ValueError, match="na_thres"):
        bilinear_regrid(
            clean, np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.array([0.5]), np.array([0.5]), na_thres=-0.1
        )
    with pytest.raises(ValueError, match="mask shape"):
        bilinear_regrid(
            clean,
            np.array([0.0, 1.0]),
            np.array([0.0, 1.0]),
            np.array([0.5]),
            np.array([0.5]),
            mask=np.ones((3, 2), dtype=bool),
        )
    with pytest.raises(ValueError, match="strictly increasing"):
        conservative_longitude_weights(
            np.array([0.25, 0.75]),
            np.array([0.5]),
            src_bounds=np.array([0.0, 0.8, 0.5]),
            periodic=False,
        )


def test_vinth2p_hybrid_pressures_and_geopotential_ci():
    case = sample_hybrid_profile(nlev=14, ncol=8, seed=11)
    p0 = case["p0"]
    hyai, hybi = case["hyai"], case["hybi"]
    hyam, hybm = case["hyam"], case["hybm"]
    psfc = case["psfc"]

    p_mid = dpressure_at_hybrid_levels_pa(psfc, hyam, hybm, p0)
    assert p_mid.shape == (14, 8)
    assert np.all(np.diff(p_mid, axis=0) > 0.0)

    p_buf = np.empty((14, 8), dtype=np.float64, order="F")
    dpressure_at_hybrid_levels_pa_into(psfc, p_buf, hyam, hybm, p0)
    assert np.allclose(p_mid, p_buf, atol=1e-14)

    dp = ddelta_pressure_hybrid_pa(psfc, hyai, hybi, p0)
    assert dp.shape == (13 + 1, 8)
    assert np.allclose(dp.sum(axis=0), psfc, atol=1e-11)

    dp_buf = np.empty((14, 8), dtype=np.float64, order="F")
    ddelta_pressure_hybrid_pa_into(psfc, dp_buf, hyai, hybi, p0)
    assert np.allclose(dp, dp_buf, atol=1e-14)

    # C-order geopotential height consistency with fused ND API
    nouter, nlev, ninner = 2, 14, 4
    t_c = np.ascontiguousarray(case["temp"].reshape(nlev, nouter, ninner).transpose(1, 0, 2))
    q_c = np.ascontiguousarray(case["q"].reshape(nlev, nouter, ninner).transpose(1, 0, 2))
    z3_c = np.empty_like(t_c)
    dgeopotential_height_hybrid_corder_pa_into(
        t_c.reshape(-1),
        q_c.reshape(-1),
        z3_c.reshape(-1),
        psfc,
        case["phis"],
        hyai,
        hybi,
        p0,
        nouter=nouter,
        nlev=nlev,
        ninner=ninner,
    )
    assert np.all(np.diff(z3_c, axis=1) < 0.0)

    # Modern ND APIs: float64 & float32, negative lev_axis, ERA5 (lat, lon, 1, lev) layout
    ps_2d = psfc.reshape(nouter, ninner)
    phis_2d = case["phis"].reshape(nouter, ninner)
    dp_nd = delta_pressure_hybrid_nd(ps_2d, hyai, hybi, p0=p0, lev_axis=1)
    assert dp_nd.shape == (nouter, nlev, ninner)
    assert np.allclose(dp_nd, dp.T.reshape(nouter, ninner, nlev).transpose(0, 2, 1), atol=1e-12)

    z_nd = geopotential_height_hybrid_nd(
        t_c, q_c, ps_2d, phis_2d, hyai, hybi, p0=p0, lev_axis=1, return_geopotential=False
    )
    assert np.allclose(z_nd, z3_c, atol=1e-12)

    # ERA5 (lat, lon, time, hybrid) float32 zero-transpose test
    t_era5 = np.ascontiguousarray(t_c.transpose(0, 2, 1)[:, :, None, :].astype(np.float32))
    q_era5 = np.ascontiguousarray(q_c.transpose(0, 2, 1)[:, :, None, :].astype(np.float32))
    ps_era5 = ps_2d[:, :, None].astype(np.float32)
    dp_era5, phi_era5 = hybrid_hydrostatic_nd(
        t_era5,
        q_era5,
        ps_era5,
        phis_2d.astype(np.float32),
        hyai,
        hybi,
        p0=p0,
        lev_axis=-1,
        return_geopotential=True,
    )
    assert dp_era5.dtype == np.float32 and phi_era5.dtype == np.float32
    assert dp_era5.shape == t_era5.shape and phi_era5.shape == t_era5.shape
    assert np.allclose(
        phi_era5[:, :, 0, :],
        (z3_c * 9.80665).transpose(0, 2, 1),
        rtol=1e-5,
        atol=1e-1,
    )


def test_vinth2p_interp_sigma2hybrid_and_streaming_reduce_ci():
    case = sample_hybrid_profile(nlev=16, ncol=12, seed=21)
    p0 = case["p0"]
    hyam, hybm = case["hyam"], case["hybm"]
    psfc = case["psfc"]
    plevo = np.array([10000.0, 25000.0, 50000.0, 70000.0, 85000.0, 92500.0, 100000.0])
    spvl = -999.0

    out_lin = dvinth2p_nodes_pa(case["temp"], hyam, hybm, p0, plevo, 1, psfc, spvl, 0)
    assert out_lin.shape == (len(plevo), 12)
    out_log = dvinth2p_nodes_pa(case["temp"], hyam, hybm, p0, plevo, 2, psfc, spvl, 1)
    assert np.all(out_log != spvl)

    out_ecmwf = dvinth2p_ecmwf_nodes_pa(
        case["temp"], hyam, hybm, p0, plevo, 2, psfc, spvl, 1, 1, case["tbot"], case["phis"]
    )
    assert out_ecmwf.shape == (len(plevo), 12)

    # Sigma2hybrid
    sigmai = np.linspace(0.05, 0.99, 16)
    sigmao = (hyam[:, None] * p0 + hybm[:, None] * psfc[None, :]) / psfc[None, :]
    s2h = dsigma2hybrid_nodes(case["temp"], sigmai, np.asfortranarray(sigmao), 1, spvl)
    assert s2h.shape == (16, 12)

    # ERA5-style (lat=3, lon=4, time=1, lev=16) interp + streaming reduction
    t_era5 = np.ascontiguousarray(case["temp"].T.reshape(3, 4, 1, 16))
    ps_era5 = psfc.reshape(3, 4, 1)
    p_nd = interp_hybrid_to_pressure_nd(
        t_era5, ps_era5, hyam, hybm, plevo, p0=p0, lev_axis=-1, intyp=1, kxtrp=False
    )
    assert p_nd.shape == (3, 4, 1, len(plevo))

    # Compare streaming zonal sum & mean (reduce_axis=1) against explicit NaN-aware reductions
    sum_stream = interp_hybrid_to_pressure_reduce_nd(
        t_era5,
        ps_era5,
        hyam,
        hybm,
        plevo,
        p0=p0,
        lev_axis=-1,
        reduce_axis=1,
        reduction="sum",
        intyp=1,
        kxtrp=False,
    )
    mean_stream = interp_hybrid_to_pressure_reduce_nd(
        t_era5,
        ps_era5,
        hyam,
        hybm,
        plevo,
        p0=p0,
        lev_axis=-1,
        reduce_axis=1,
        reduction="mean",
        intyp=1,
        kxtrp=False,
    )
    valid_count = np.sum(~np.isnan(p_nd), axis=1)
    expected_sum = np.where(valid_count > 0, np.nansum(p_nd, axis=1), np.nan)
    expected_mean = np.where(valid_count > 0, np.nansum(p_nd, axis=1) / np.maximum(valid_count, 1), np.nan)
    assert np.array_equal(np.isnan(sum_stream), np.isnan(expected_sum))
    assert np.allclose(np.nan_to_num(sum_stream), np.nan_to_num(expected_sum), atol=1e-12)
    assert np.allclose(np.nan_to_num(mean_stream), np.nan_to_num(expected_mean), atol=1e-12)


def test_int2p_and_isentropic_ci():
    pin = np.array([1000.0, 850.0, 700.0, 500.0, 300.0, 100.0])
    xin = 290.0 - 0.08 * (1000.0 - pin)
    pout = np.array([925.0, 775.0, 400.0, 50.0])
    xmsg = -9999.0

    xxout, ier = dinterp_pressure_1d(pin, xin, pout, 1, xmsg)
    assert ier == 0
    assert xxout.shape == pout.shape
    assert np.isclose(xxout[0], 0.5 * (xin[0] + xin[1]), atol=1e-12)
    assert xxout[-1] == xmsg

    # ND pressure interp across f32 & f64 with lev_axis=1 and lev_axis=-1
    data_nd = np.broadcast_to(xin[None, :, None], (3, len(pin), 4)).copy()
    out_nd = interp_pressure_nd(pin, data_nd, pout, lev_axis=1, linlog=1)
    assert out_nd.shape == (3, len(pout), 4)
    assert np.isnan(out_nd[:, -1, :]).all()
    assert np.allclose(out_nd[:, :3, :], xxout[:3][None, :, None], atol=1e-12)

    out_nd_f32 = interp_pressure_nd(
        pin.astype(np.float32),
        data_nd.transpose(0, 2, 1).astype(np.float32),
        pout.astype(np.float32),
        lev_axis=-1,
        linlog=2,
    )
    assert out_nd_f32.dtype == np.float32 and out_nd_f32.shape == (3, 4, len(pout))

    # Isentropic interpolation
    nouter, nlev, ninner = 2, 6, 3
    p_3d = np.broadcast_to((pin * 100.0)[None, :, None], (nouter, nlev, ninner)).copy()
    t_3d = np.broadcast_to((295.0 - 0.05 * (1000.0 - pin))[None, :, None], (nouter, nlev, ninner)).copy()
    theta_levels = np.array([295.0, 310.0, 330.0])
    out_iso = np.empty((nouter, len(theta_levels), ninner), dtype=np.float64)
    dinterp_to_isentropic_corder_into(
        t_3d.reshape(-1),
        t_3d.reshape(-1),
        p_3d.reshape(-1),
        theta_levels,
        out_iso.reshape(-1),
        100000.0,
        0.2854,
        -9999.0,
        0,
        nouter,
        nlev,
        ninner,
    )
    assert out_iso.shape == (nouter, len(theta_levels), ninner)

    out_iso_nd = interp_to_isentropic_nd(
        t_3d,
        t_3d,
        p_3d,
        theta_levels,
        lev_axis=1,
        p0=100000.0,
        kappa=0.2854,
        extrapolate=False,
        spvl=-9999.0,
    )
    assert np.allclose(out_iso_nd, out_iso, atol=1e-12)


def test_triple_and_rcm_ci():
    x = np.linspace(0.0, 3.0, 4)
    y = np.linspace(10.0, 12.0, 3)
    z = np.asfortranarray(np.arange(12.0, dtype=np.float64).reshape(4, 3))
    z[1, 1] = -99.0
    d, ld = grid2triple(x, y, z, -99.0)
    assert ld == 11
    assert d.shape == (12, 3)

    grid = triple2grid1(d[:ld, 0], d[:ld, 1], d[:ld, 2], x, y, zmsg=-99.0, domain=1.0, method=1)
    assert grid.shape == (4, 3)
    assert np.isclose(grid[0, 0], z[0, 0], atol=1e-12)
    assert grid[1, 1] == -99.0

    lat2d, lon2d, field = sample_curvilinear_grid(10, 12)
    lat2d_f = np.asfortranarray(lat2d.T)
    lon2d_f = np.asfortranarray(lon2d.T)
    fi_f = np.asfortranarray(field.T[:, :, None])
    pts_lat = np.array([28.0, 34.0])
    pts_lon = np.array([110.0, 118.0])
    fo_pts = drcm2points(lat2d_f, lon2d_f, fi_f, pts_lat, pts_lon, xmsg=-999.0, opt=0)
    assert fo_pts.shape == (2, 1) and np.all(np.isfinite(fo_pts))

    lat1d = np.linspace(22.0, 42.0, 6)
    lon1d = np.linspace(102.0, 126.0, 7)
    fo_reg = drcm2rgrid(lat2d_f, lon2d_f, fi_f, lat1d, lon1d, xmsg=-999.0, ncrit=1, opt=1)
    assert fo_reg.shape == (7, 6, 1)

    fo_rcm = drgrid2rcm(lat1d, lon1d, fo_reg, lat2d_f, lon2d_f, xmsg=-999.0, ncrit=1, opt=1)
    assert fo_rcm.shape == (12, 10, 1)


def test_grid2triple_concurrent_mutation_and_edge_cases():
    # Empty grids (ldmax == 0)
    for mx, ny in ((0, 0), (0, 4), (4, 0)):
        x_empty = np.arange(1, mx + 1, dtype=np.float64)
        y_empty = np.arange(1, ny + 1, dtype=np.float64)
        z_empty = np.asfortranarray(np.zeros((mx, ny), dtype=np.float64))
        out_empty, ld_empty = grid2triple(x_empty, y_empty, z_empty, -999.0)
        assert ld_empty == 0
        assert out_empty.shape == (0, 3)
        assert out_empty.flags["F_CONTIGUOUS"]

    # Small grid below GRID2TRIPLE_PAR_THRESHOLD across F-order, C-order, and strided views
    x_sm = np.arange(1, 9, dtype=np.float64)
    y_sm = np.arange(1, 7, dtype=np.float64)
    z_sm_base = np.arange(48.0, dtype=np.float64).reshape(8, 6)
    z_sm_base[2, 3] = -999.0
    d_ref, ld_ref = grid2triple(x_sm, y_sm, np.asfortranarray(z_sm_base), -999.0)
    d_c, ld_c = grid2triple(x_sm, y_sm, np.ascontiguousarray(z_sm_base), -999.0)
    z_sm_strided = np.repeat(z_sm_base, 2, axis=1)[:, ::2]
    d_s, ld_s = grid2triple(x_sm, y_sm, z_sm_strided, -999.0)
    assert ld_ref == ld_c == ld_s == 47
    assert np.array_equal(d_ref, d_c)
    assert np.array_equal(d_ref, d_s)

    # Large (512, 512) grids (>= GRID2TRIPLE_PAR_THRESHOLD) under concurrent mutation
    x = np.arange(1, 513, dtype=np.float64)
    y = np.arange(1, 513, dtype=np.float64)
    z_cases = [
        np.asfortranarray(np.ones((512, 512), dtype=np.float64)),
        np.ascontiguousarray(np.ones((512, 512), dtype=np.float64)),
        np.ones((512, 1024), dtype=np.float64)[:, ::2],
    ]
    for z in z_cases:
        z[0, 0] = -999.0
        stop = threading.Event()

        def mutator(arr: np.ndarray = z, evt: threading.Event = stop) -> None:
            flag = False
            while not evt.is_set():
                flag = not flag
                arr[100:, :] = -999.0 if flag else 1.0

        t = threading.Thread(target=mutator)
        t.start()
        try:
            for _ in range(30):
                out, ld = grid2triple(x, y, z, -999.0)
                assert out.shape == (512 * 512, 3)
                assert out.flags["F_CONTIGUOUS"]
                assert 0 <= ld <= 512 * 512
                if ld > 0:
                    xs = out[:ld, 0]
                    ys = out[:ld, 1]
                    zs = out[:ld, 2]
                    assert not np.any((xs < 1.0) | (xs > 512.0) | np.isnan(xs))
                    assert not np.any((ys < 1.0) | (ys > 512.0) | np.isnan(ys))
                    assert np.all(zs == 1.0)
                if ld < 512 * 512:
                    assert np.all(out[ld:, :] == 0.0)
        finally:
            stop.set()
            t.join()


def test_triple2grid1_concurrent_mutation_and_edge_cases():
    # Empty target grids
    xi_e = np.array([0.0, 1.0], dtype=np.float64)
    yi_e = np.array([0.0, 1.0], dtype=np.float64)
    zi_e = np.array([1.0, 2.0], dtype=np.float64)
    for mx, ny in ((0, 0), (0, 3), (3, 0)):
        with pytest.raises(ValueError, match="non-empty"):
            triple2grid1(
                xi_e,
                yi_e,
                zi_e,
                np.linspace(0.0, 1.0, mx),
                np.linspace(0.0, 1.0, ny),
                zmsg=-99.0,
            )
    out_empty_b = triple2grid1_batch(
        xi_e,
        yi_e,
        np.zeros((0, 2), dtype=np.float64),
        np.linspace(0.0, 1.0, 3),
        np.linspace(0.0, 1.0, 3),
        zmsg=-99.0,
    )
    assert out_empty_b.shape == (0, 3, 3)
    assert out_empty_b.flags["C_CONTIGUOUS"]

    # Detached execution (>= PAR_WORK_THRESHOLD) under concurrent input mutation
    n = 20_000
    rng = np.random.default_rng(0)
    xi = rng.uniform(0.0, 10.0, size=n)
    yi = rng.uniform(0.0, 10.0, size=n)
    zi = np.full(n, 1.0, dtype=np.float64)
    gx = np.linspace(0.0, 10.0, 16)
    gy = np.linspace(0.0, 10.0, 16)

    stop = threading.Event()

    def mutator_1d() -> None:
        flag = False
        while not stop.is_set():
            flag = not flag
            zi[:] = 2.0 if flag else 1.0

    t = threading.Thread(target=mutator_1d)
    t.start()
    try:
        for _ in range(15):
            out = triple2grid1(xi, yi, zi, gx, gy, zmsg=-99.0, domain=1.0, method=1)
            assert out.shape == (16, 16)
            assert out.flags["F_CONTIGUOUS"]
            assert np.all((out == 1.0) | (out == 2.0) | (out == -99.0))
    finally:
        stop.set()
        t.join()

    # Batched detached execution under concurrent mutation of zi (C-order and strided)
    zi_batch_cases = [
        np.full((2, n), 1.0, dtype=np.float64),
        np.full((2, n * 2), 1.0, dtype=np.float64)[:, ::2],
    ]
    for zi_b in zi_batch_cases:
        stop_b = threading.Event()

        def mutator_2d(arr: np.ndarray = zi_b, evt: threading.Event = stop_b) -> None:
            flag = False
            while not evt.is_set():
                flag = not flag
                arr[:] = 2.0 if flag else 1.0

        t_b = threading.Thread(target=mutator_2d)
        t_b.start()
        try:
            for _ in range(10):
                out_b = triple2grid1_batch(xi, yi, zi_b, gx, gy, zmsg=-99.0, domain=1.0, method=1)
                assert out_b.shape == (2, 16, 16)
                assert out_b.flags["C_CONTIGUOUS"]
                assert np.all((out_b == 1.0) | (out_b == 2.0) | (out_b == -99.0))
        finally:
            stop_b.set()
            t_b.join()


def test_triple2grid1_batch_and_rcm_corder_nan_native_ci():
    # triple2grid1_batch parity with triple2grid1 across methods and missing values
    gx = np.linspace(0.0, 4.0, 5)
    gy = np.linspace(10.0, 13.0, 4)
    xi = np.array([0.3, 1.0, 2.7, -0.2, 4.3])
    yi = np.array([10.4, 11.0, 12.2, 10.8, 12.5])
    zi = np.array(
        [
            [1.0, 2.0, 3.0, 4.0, 5.0],
            [-99.0, 10.0, 20.0, -99.0, -99.0],
            [9.0, -99.0, 8.0, 7.0, 6.0],
        ],
        dtype=np.float64,
    )
    for method in (0, 1):
        batch = triple2grid1_batch(xi, yi, zi, gx, gy, zmsg=-99.0, domain=1.0, method=method)
        assert batch.shape == (3, 5, 4) and batch.flags["C_CONTIGUOUS"]
        for b in range(3):
            ref = triple2grid1(xi, yi, zi[b], gx, gy, zmsg=-99.0, domain=1.0, method=method)
            assert np.allclose(batch[b], ref, rtol=1e-13, atol=1e-13)

    # NaN-native support on triple2grid1_batch
    zi_nan = np.where(zi == -99.0, np.nan, zi)
    batch_nan = triple2grid1_batch(xi, yi, zi_nan, gx, gy, zmsg=np.nan, domain=1.0, method=1)
    batch_sent = triple2grid1_batch(xi, yi, zi, gx, gy, zmsg=-99.0, domain=1.0, method=1)
    assert np.array_equal(np.isnan(batch_nan), batch_sent == -99.0)

    # C-order NaN-native RCM parity against legacy F-order sentinel entry points
    lat2d, lon2d, field2d = sample_curvilinear_grid(10, 12)
    fi_c = np.stack([field2d, field2d + 5.0], axis=0)
    fi_c[0, 3, 4] = np.nan
    fi_c[1, 5, 6] = np.nan

    fi_sent = np.where(np.isnan(fi_c), -999.0, fi_c)
    lat2d_f = np.asfortranarray(lat2d.T)
    lon2d_f = np.asfortranarray(lon2d.T)
    fi_f = np.asfortranarray(np.transpose(fi_sent, (2, 1, 0)))

    pts_lat = np.array([26.0, 33.0, 39.0])
    pts_lon = np.array([108.0, 115.0, 122.0])
    ref_pts = np.asarray(drcm2points(lat2d_f, lon2d_f, fi_f, pts_lat, pts_lon, xmsg=-999.0, opt=0)).T
    got_pts = drcm2points_corder(lat2d, lon2d, fi_c, pts_lat, pts_lon, opt=0)
    assert got_pts.shape == (2, 3) and got_pts.flags["C_CONTIGUOUS"]
    assert np.array_equal(np.isnan(got_pts), ref_pts == -999.0)
    valid = ref_pts != -999.0
    assert np.allclose(got_pts[valid], ref_pts[valid], rtol=1e-13, atol=1e-13)

    lat1d = np.linspace(22.0, 42.0, 6)
    lon1d = np.linspace(102.0, 126.0, 7)
    ref_reg = np.transpose(
        np.asarray(drcm2rgrid(lat2d_f, lon2d_f, fi_f, lat1d, lon1d, xmsg=-999.0, ncrit=1, opt=1)),
        (2, 1, 0),
    )
    got_reg = drcm2rgrid_corder(lat2d, lon2d, fi_c, lat1d, lon1d, ncrit=1, opt=1)
    assert got_reg.shape == (2, 6, 7) and got_reg.flags["C_CONTIGUOUS"]
    assert np.array_equal(np.isnan(got_reg), ref_reg == -999.0)
    valid_r = ref_reg != -999.0
    assert np.allclose(got_reg[valid_r], ref_reg[valid_r], rtol=1e-13, atol=1e-13)

    ref_reg_f = np.asfortranarray(np.transpose(ref_reg, (2, 1, 0)))
    ref_rcm = np.transpose(
        np.asarray(drgrid2rcm(lat1d, lon1d, ref_reg_f, lat2d_f, lon2d_f, xmsg=-999.0, ncrit=1, opt=1)),
        (2, 1, 0),
    )
    got_rcm = drgrid2rcm_corder(lat1d, lon1d, got_reg, lat2d, lon2d, ncrit=1, opt=1)
    assert got_rcm.shape == (2, 10, 12) and got_rcm.flags["C_CONTIGUOUS"]
    assert np.array_equal(np.isnan(got_rcm), ref_rcm == -999.0)
    valid_g = ref_rcm != -999.0
    assert np.allclose(got_rcm[valid_g], ref_rcm[valid_g], rtol=1e-13, atol=1e-13)

    # 2D input without leading dims
    got_2d = drcm2points_corder(lat2d, lon2d, fi_c[0], pts_lat, pts_lon, opt=0)
    assert got_2d.shape == (3,)
    assert np.allclose(got_2d, got_pts[0], equal_nan=True)


@pytest.mark.parametrize("intyp", [1, 2, 3])
@pytest.mark.parametrize("kxtrp", [0, 1])
def test_differential_oracle_vinth2p_all_14(intyp, kxtrp):
    oracle = load_oracle("interp/fortran/vinth2p_kernels*.so")
    case = sample_hybrid_profile(nlev=18, ncol=12, seed=202)
    p0 = case["p0"]
    hyai, hybi = case["hyai"], case["hybi"]
    hyam, hybm = case["hyam"], case["hybm"]
    psfc, phis, tbot = case["psfc"], case["phis"], case["tbot"]
    temp, q = case["temp"], case["q"]
    plevo = np.array([5000.0, 15000.0, 30000.0, 50000.0, 70000.0, 85000.0, 100000.0, 105000.0])
    spvl = -999.0

    # 1-2: pressure_at_hybrid_levels (_pa and _pa_into)
    p_r = dpressure_at_hybrid_levels_pa(psfc, hyam, hybm, p0)
    p_o = oracle.dpressure_at_hybrid_levels_pa(psfc, hyam, hybm, p0)
    assert np.allclose(p_r, p_o, rtol=1e-13, atol=1e-13)

    p_into_r = np.empty_like(p_r, order="F")
    p_into_o = np.empty_like(p_o, order="F")
    dpressure_at_hybrid_levels_pa_into(psfc, p_into_r, hyam, hybm, p0, ncol=12, nlev=18)
    oracle.dpressure_at_hybrid_levels_pa_into(psfc, p_into_o, hyam, hybm, p0, ncol=12, nlev=18)
    assert np.allclose(p_into_r, p_into_o, rtol=1e-13, atol=1e-13)

    # 3-4: delta_pressure_hybrid (_pa and _pa_into)
    dp_r = ddelta_pressure_hybrid_pa(psfc, hyai, hybi, p0, nlevo=18, ncol=12, nlev=19)
    dp_o = oracle.ddelta_pressure_hybrid_pa(psfc, hyai, hybi, p0, nlevo=18, ncol=12, nlev=19)
    assert np.allclose(dp_r, dp_o, rtol=1e-13, atol=1e-13)

    dp_into_r = np.empty_like(dp_r, order="F")
    dp_into_o = np.empty_like(dp_o, order="F")
    ddelta_pressure_hybrid_pa_into(psfc, dp_into_r, hyai, hybi, p0, nlevo=18, ncol=12, nlev=19)
    oracle.ddelta_pressure_hybrid_pa_into(psfc, dp_into_o, hyai, hybi, p0, nlevo=18, ncol=12, nlev=19)
    assert np.allclose(dp_into_r, dp_into_o, rtol=1e-13, atol=1e-13)

    # 5: geopotential_height_hybrid_corder_pa_into
    nouter, nlev, ninner = 3, 18, 4
    t_c = np.ascontiguousarray(temp.reshape(nlev, nouter, ninner).transpose(1, 0, 2))
    q_c = np.ascontiguousarray(q.reshape(nlev, nouter, ninner).transpose(1, 0, 2))
    z_r = np.empty_like(t_c)
    z_o = np.empty_like(t_c)
    dgeopotential_height_hybrid_corder_pa_into(
        t_c.reshape(-1),
        q_c.reshape(-1),
        z_r.reshape(-1),
        psfc,
        phis,
        hyai,
        hybi,
        p0,
        nouter=nouter,
        nlev=nlev,
        ninner=ninner,
    )
    oracle.dgeopotential_height_hybrid_corder_pa_into(
        t_c.reshape(-1),
        q_c.reshape(-1),
        z_o.reshape(-1),
        psfc,
        phis,
        hyai,
        hybi,
        p0,
        nouter=nouter,
        nlev=nlev,
        ninner=ninner,
    )
    assert np.allclose(z_r, z_o, rtol=1e-13, atol=1e-12)

    # 6-8: dvinth2p_nodes_pa, _into, _corder_pa_into
    v_r = dvinth2p_nodes_pa(temp, hyam, hybm, p0, plevo, intyp, psfc, spvl, kxtrp)
    v_o = oracle.dvinth2p_nodes_pa(temp, hyam, hybm, p0, plevo, intyp, psfc, spvl, kxtrp)
    assert np.allclose(v_r, v_o, rtol=1e-13, atol=1e-12)

    v_into_r = np.empty_like(v_r, order="F")
    v_into_o = np.empty_like(v_o, order="F")
    dvinth2p_nodes_pa_into(temp, v_into_r, hyam, hybm, p0, plevo, intyp, psfc, spvl, kxtrp)
    oracle.dvinth2p_nodes_pa_into(temp, v_into_o, hyam, hybm, p0, plevo, intyp, psfc, spvl, kxtrp)
    assert np.allclose(v_into_r, v_into_o, rtol=1e-13, atol=1e-12)

    vc_r = np.empty((nouter, len(plevo), ninner), dtype=np.float64)
    vc_o = np.empty((nouter, len(plevo), ninner), dtype=np.float64)
    dvinth2p_nodes_corder_pa_into(
        t_c.reshape(-1),
        vc_r.reshape(-1),
        hyam,
        hybm,
        p0,
        plevo,
        intyp,
        psfc,
        spvl,
        kxtrp,
        nouter,
        ninner,
    )
    oracle.dvinth2p_nodes_corder_pa_into(
        t_c.reshape(-1),
        vc_o.reshape(-1),
        hyam,
        hybm,
        p0,
        plevo,
        intyp,
        psfc,
        spvl,
        kxtrp,
        nouter,
        ninner,
    )
    assert np.allclose(vc_r, vc_o, rtol=1e-13, atol=1e-12)

    # 9-11: dvinth2p_ecmwf_nodes_pa, _into, _corder_pa_into across varflg in (-1, 0, 1)
    for varflg in (-1, 0, 1):
        ve_r = dvinth2p_ecmwf_nodes_pa(
            temp, hyam, hybm, p0, plevo, intyp, psfc, spvl, kxtrp, varflg, tbot, phis
        )
        ve_o = oracle.dvinth2p_ecmwf_nodes_pa(
            temp, hyam, hybm, p0, plevo, intyp, psfc, spvl, kxtrp, varflg, tbot, phis
        )
        assert np.allclose(ve_r, ve_o, rtol=1e-13, atol=1e-12)

        ve_into_r = np.empty_like(ve_r, order="F")
        ve_into_o = np.empty_like(ve_o, order="F")
        dvinth2p_ecmwf_nodes_pa_into(
            temp, ve_into_r, hyam, hybm, p0, plevo, intyp, psfc, spvl, kxtrp, varflg, tbot, phis
        )
        oracle.dvinth2p_ecmwf_nodes_pa_into(
            temp, ve_into_o, hyam, hybm, p0, plevo, intyp, psfc, spvl, kxtrp, varflg, tbot, phis
        )
        assert np.allclose(ve_into_r, ve_into_o, rtol=1e-13, atol=1e-12)

        vec_r = np.empty((nouter, len(plevo), ninner), dtype=np.float64)
        vec_o = np.empty((nouter, len(plevo), ninner), dtype=np.float64)
        dvinth2p_ecmwf_nodes_corder_pa_into(
            t_c.reshape(-1),
            vec_r.reshape(-1),
            hyam,
            hybm,
            p0,
            plevo,
            intyp,
            psfc,
            spvl,
            kxtrp,
            nouter,
            ninner,
            varflg,
            tbot,
            phis,
        )
        oracle.dvinth2p_ecmwf_nodes_corder_pa_into(
            t_c.reshape(-1),
            vec_o.reshape(-1),
            hyam,
            hybm,
            p0,
            plevo,
            intyp,
            psfc,
            spvl,
            kxtrp,
            nouter,
            ninner,
            varflg,
            tbot,
            phis,
        )
        assert np.allclose(vec_r, vec_o, rtol=1e-13, atol=1e-12)

    # 12-14: dsigma2hybrid_nodes, _into, _corder_into
    sigmai = np.linspace(0.02, 0.995, nlev)
    sigmao = np.asfortranarray((hyam[:, None] * p0 + hybm[:, None] * psfc[None, :]) / psfc[None, :])
    s_r = dsigma2hybrid_nodes(temp, sigmai, sigmao, intyp, spvl, nlevo=nlev)
    s_o = oracle.dsigma2hybrid_nodes(temp, sigmai, sigmao, intyp, spvl, nlevo=nlev)
    assert np.allclose(s_r, s_o, rtol=1e-13, atol=1e-12)

    s_into_r = np.empty_like(s_r, order="F")
    s_into_o = np.empty_like(s_o, order="F")
    dsigma2hybrid_nodes_into(temp, s_into_r, sigmai, sigmao, intyp, spvl, nlevo=nlev)
    oracle.dsigma2hybrid_nodes_into(temp, s_into_o, sigmai, sigmao, intyp, spvl, nlevo=nlev)
    assert np.allclose(s_into_r, s_into_o, rtol=1e-13, atol=1e-12)

    sc_r = np.empty((nouter, nlev, ninner), dtype=np.float64)
    sc_o = np.empty((nouter, nlev, ninner), dtype=np.float64)
    dsigma2hybrid_nodes_corder_into(
        t_c.reshape(-1),
        sc_r.reshape(-1),
        sigmai,
        hyam,
        hybm,
        p0,
        psfc,
        intyp,
        spvl,
        nouter,
        ninner,
        nlev,
    )
    oracle.dsigma2hybrid_nodes_corder_into(
        t_c.reshape(-1),
        sc_o.reshape(-1),
        sigmai,
        hyam,
        hybm,
        p0,
        psfc,
        intyp,
        spvl,
        nouter,
        ninner,
        nlev,
    )
    assert np.allclose(sc_r, sc_o, rtol=1e-13, atol=1e-12)

    # Verify modern ND APIs against legacy C-order oracles (both lev_axis=1 and ERA5 lev_axis=-1)
    ps_2d = psfc.reshape(nouter, ninner)
    phis_2d = phis.reshape(nouter, ninner)
    dp_nd = delta_pressure_hybrid_nd(ps_2d, hyai, hybi, p0=p0, lev_axis=1)
    assert np.allclose(dp_nd, dp_o.T.reshape(nouter, ninner, nlev).transpose(0, 2, 1), rtol=1e-13, atol=1e-12)

    z_nd = geopotential_height_hybrid_nd(t_c, q_c, ps_2d, phis_2d, hyai, hybi, p0=p0, lev_axis=1)
    assert np.allclose(z_nd, z_o, rtol=1e-13, atol=1e-12)

    v_nd = interp_hybrid_to_pressure_nd(
        t_c, ps_2d, hyam, hybm, plevo, p0=p0, lev_axis=1, intyp=intyp, kxtrp=bool(kxtrp), spvl=spvl
    )
    assert np.allclose(v_nd, vc_o, rtol=1e-13, atol=1e-12)

    # ERA5 (nouter, ninner, 1, nlev) non-trivial out= and negative lev_axis=-1
    t_era5 = np.ascontiguousarray(t_c.transpose(0, 2, 1)[:, :, None, :])
    q_era5 = np.ascontiguousarray(q_c.transpose(0, 2, 1)[:, :, None, :])
    ps_era5 = np.ascontiguousarray(ps_2d[:, :, None])
    out_era5 = np.empty((nouter, ninner, 1, len(plevo)), dtype=np.float64)
    interp_hybrid_to_pressure_nd(
        t_era5,
        ps_era5,
        hyam,
        hybm,
        plevo,
        p0=p0,
        lev_axis=-1,
        intyp=intyp,
        kxtrp=bool(kxtrp),
        spvl=spvl,
        out=out_era5,
    )
    assert np.allclose(out_era5[:, :, 0, :], vc_o.transpose(0, 2, 1), rtol=1e-13, atol=1e-12)

    # Fused hybrid_hydrostatic_nd & streaming interp_hybrid_to_pressure_reduce_nd parity vs oracle
    dp_fused, phi_fused = hybrid_hydrostatic_nd(
        t_era5, q_era5, ps_era5, phis_2d, hyai, hybi, p0=p0, lev_axis=-1, return_geopotential=True
    )
    assert np.allclose(dp_fused[:, :, 0, :], dp_o.T.reshape(nouter, ninner, nlev), rtol=1e-13, atol=1e-12)
    assert np.allclose(phi_fused[:, :, 0, :], (z_o * 9.80665).transpose(0, 2, 1), rtol=1e-13, atol=1e-12)

    sum_stream = interp_hybrid_to_pressure_reduce_nd(
        t_era5,
        ps_era5,
        hyam,
        hybm,
        plevo,
        p0=p0,
        lev_axis=-1,
        reduce_axis=1,
        reduction="sum",
        intyp=intyp,
        kxtrp=bool(kxtrp),
        spvl=None,
    )
    vc_masked = np.where(vc_o == spvl, np.nan, vc_o)
    valid_cnt = np.sum(~np.isnan(vc_masked), axis=2)
    expected_sum = np.where(valid_cnt > 0, np.nansum(vc_masked, axis=2), np.nan)[:, None, :]
    assert np.array_equal(np.isnan(sum_stream), np.isnan(expected_sum))
    assert np.allclose(np.nan_to_num(sum_stream), np.nan_to_num(expected_sum), rtol=1e-13, atol=1e-12)


@pytest.mark.parametrize("linlog", [1, 2, -1, -2])
def test_differential_oracle_int2p(linlog):
    oracle = load_oracle("interp/fortran/int2p_kernels*.so")
    rng = np.random.default_rng(305 + linlog)
    pin = np.array([1000.0, 925.0, 850.0, 700.0, 500.0, 300.0, 200.0, 100.0])
    xin = 250.0 + 30.0 * np.sin(pin / 300.0) + rng.normal(0.0, 0.5, size=len(pin))
    xin[3] = 1e36  # xmsg missing test
    pout = np.array([1050.0, 950.0, 800.0, 600.0, 400.0, 150.0, 50.0])
    xmsg = 1e36

    r_out, r_ier = dinterp_pressure_1d(pin, xin, pout, linlog, xmsg)
    o_out, o_ier = oracle.dinterp_pressure_1d(pin, xin, pout, linlog, xmsg)
    assert r_ier == o_ier == 0
    assert np.max(np.abs(r_out - o_out)) <= 1e-13

    # Reversed pressure order
    r_rev, r_rev_ier = dinterp_pressure_1d(
        pin[::-1].copy(), xin[::-1].copy(), pout[::-1].copy(), linlog, xmsg
    )
    o_rev, o_rev_ier = oracle.dinterp_pressure_1d(
        pin[::-1].copy(), xin[::-1].copy(), pout[::-1].copy(), linlog, xmsg
    )
    assert r_rev_ier == o_rev_ier == 0
    assert np.max(np.abs(r_rev - o_rev)) <= 1e-13


@pytest.mark.parametrize("kxtrp", [0, 1])
def test_differential_oracle_isentropic(kxtrp):
    oracle = load_oracle("interp/fortran/isentropic_kernels*.so")
    case = sample_hybrid_profile(nlev=12, ncol=6, seed=409 + kxtrp)
    nouter, nlev, ninner = 2, 12, 3
    p_f = dpressure_at_hybrid_levels_pa(case["psfc"], case["hyam"], case["hybm"], case["p0"])
    p_c = np.ascontiguousarray(p_f.reshape(nlev, nouter, ninner).transpose(1, 0, 2))
    t_c = np.ascontiguousarray(case["temp"].reshape(nlev, nouter, ninner).transpose(1, 0, 2))
    d_c = np.ascontiguousarray(case["q"].reshape(nlev, nouter, ninner).transpose(1, 0, 2))
    theta_levels = np.array([285.0, 300.0, 315.0, 330.0, 350.0, 380.0])
    spvl = -9999.0

    out_r = np.empty((nouter, len(theta_levels), ninner), dtype=np.float64)
    out_o = np.empty((nouter, len(theta_levels), ninner), dtype=np.float64)
    dinterp_to_isentropic_corder_into(
        d_c.reshape(-1),
        t_c.reshape(-1),
        p_c.reshape(-1),
        theta_levels,
        out_r.reshape(-1),
        100000.0,
        0.2854,
        spvl,
        kxtrp,
        nouter,
        nlev,
        ninner,
    )
    oracle.dinterp_to_isentropic_corder_into(
        d_c.reshape(-1),
        t_c.reshape(-1),
        p_c.reshape(-1),
        theta_levels,
        out_o.reshape(-1),
        100000.0,
        0.2854,
        spvl,
        kxtrp,
        nouter,
        nlev,
        ninner,
    )
    assert np.max(np.abs(out_r - out_o)) <= 1e-12


def test_differential_oracle_grid2triple_and_triple2grid():
    g2t_oracle = load_oracle("interp/fortran/grid2triple*.so")
    t2g_oracle = load_oracle("interp/fortran/triple2grid*.so")

    rng = np.random.default_rng(501)
    x = np.linspace(-10.0, 20.0, 11)
    y = np.linspace(30.0, 50.0, 9)
    z = np.asfortranarray(rng.standard_normal((11, 9)))
    zmsg = -999.0
    z[2, 3] = zmsg
    z[7, 0] = zmsg

    d_r, ld_r = grid2triple(x, y, z, zmsg)
    d_o, ld_o = g2t_oracle.grid2triple(x, y, z, zmsg)
    assert ld_r == ld_o
    assert np.max(np.abs(d_r[:ld_r] - d_o[:ld_o])) <= 1e-13

    # Uniform grid with great-circle distance (method=1) across domain and distmx
    gx = np.linspace(-12.0, 22.0, 13)
    gy = np.linspace(28.0, 52.0, 10)
    for domain in (0.0, 1.0, 2.0):
        for distmx in (1000.0, 1.0e20):
            gr_r = triple2grid1(
                d_r[:ld_r, 0],
                d_r[:ld_r, 1],
                d_r[:ld_r, 2],
                gx,
                gy,
                zmsg=zmsg,
                domain=domain,
                method=1,
                distmx=distmx,
            )
            gr_o = t2g_oracle.triple2grid1(
                d_o[:ld_o, 0],
                d_o[:ld_o, 1],
                d_o[:ld_o, 2],
                gx,
                gy,
                zmsg=zmsg,
                domain=domain,
                method=1,
                distmx=distmx,
            )
            assert np.max(np.abs(gr_r - gr_o)) <= 1e-13

    # Non-uniform grid (mflag=0, nflag=0) exercises both method=0 and method=1 cleanly
    gx_nu = np.array([-12.0, -9.0, -5.5, -2.0, 1.5, 5.2, 9.0, 13.5, 18.0, 22.0])
    gy_nu = np.array([28.0, 30.5, 33.0, 36.2, 39.5, 43.0, 47.0, 52.0])
    for method in (0, 1):
        for domain in (0.0, 1.0, 2.0):
            gr_r = triple2grid1(
                d_r[:ld_r, 0],
                d_r[:ld_r, 1],
                d_r[:ld_r, 2],
                gx_nu,
                gy_nu,
                zmsg=zmsg,
                domain=domain,
                method=method,
                distmx=1000.0,
            )
            gr_o = t2g_oracle.triple2grid1(
                d_o[:ld_o, 0],
                d_o[:ld_o, 1],
                d_o[:ld_o, 2],
                gx_nu,
                gy_nu,
                zmsg=zmsg,
                domain=domain,
                method=method,
                distmx=1000.0,
            )
            assert np.max(np.abs(gr_r - gr_o)) <= 1e-13


def test_differential_oracle_rcm2points_and_rcm2rgrid():
    p_oracle = load_oracle("interp/fortran/rcm2points*.so")
    r_oracle = load_oracle("interp/fortran/rcm2rgrid*.so")

    lat2d, lon2d, field = sample_curvilinear_grid(14, 16)
    lat2d_f = np.asfortranarray(lat2d.T)
    lon2d_f = np.asfortranarray(lon2d.T)
    fi_2 = np.asfortranarray(np.stack([field, field * 1.5 + 3.0], axis=0).transpose(2, 1, 0))
    xmsg = -999.0
    fi_2[3, 4, 0] = xmsg

    pts_lat = np.array([25.0, 32.5, 40.0, 5.0])  # includes out-of-domain point
    pts_lon = np.array([108.0, 116.0, 124.0, 90.0])

    # Note: Pass 3 intentionally fixes the legacy v0.1.0 Fortran unit mismatch
    # (`rcm2points.f90` compared degree distance `iu=2` against kilometer `dkm`),
    # so points > 5 deg great-circle distance no longer enter Pass 3 fallback.
    # The interior Pass 2 and far out-of-domain points here retain full parity.
    for opt in (0, 1, 2):
        po_r = drcm2points(lat2d_f, lon2d_f, fi_2, pts_lat, pts_lon, xmsg=xmsg, opt=opt)
        po_o = p_oracle.drcm2points(lat2d_f, lon2d_f, fi_2, pts_lat, pts_lon, xmsg=xmsg, opt=opt)
        assert np.max(np.abs(po_r - po_o)) <= 1e-13

    lat1d = np.linspace(22.0, 42.0, 8)
    lon1d = np.linspace(102.0, 126.0, 9)
    for opt in (0, 1):
        ro_r = drcm2rgrid(lat2d_f, lon2d_f, fi_2, lat1d, lon1d, xmsg=xmsg, ncrit=1, opt=opt)
        ro_o = r_oracle.drcm2rgrid(lat2d_f, lon2d_f, fi_2, lat1d, lon1d, xmsg=xmsg, ncrit=1, opt=opt)
        assert np.max(np.abs(ro_r - ro_o)) <= 1e-13

    reg_fi = np.asfortranarray(
        (np.sin(np.deg2rad(lat1d))[None, :] + np.cos(np.deg2rad(lon1d))[:, None])[:, :, None]
    )
    rcm_r = drgrid2rcm(lat1d, lon1d, reg_fi, lat2d_f, lon2d_f, xmsg=xmsg, ncrit=1, opt=1)
    rcm_o = r_oracle.drgrid2rcm(lat1d, lon1d, reg_fi, lat2d_f, lon2d_f, xmsg=xmsg, ncrit=1, opt=1)
    assert np.max(np.abs(rcm_r - rcm_o)) <= 1e-13


def test_regression_fortran_order_zero_lev_and_rcm_empty_trailing():
    # 1) F-contiguous inputs & F-contiguous `out=` buffers in vinth2p ND APIs
    case = sample_hybrid_profile(nlev=10, ncol=6, seed=707)
    nouter, nlev, ninner = 2, 10, 3
    p0 = case["p0"]
    hyai, hybi = case["hyai"], case["hybi"]
    hyam, hybm = case["hyam"], case["hybm"]
    ps_c = np.ascontiguousarray(case["psfc"].reshape(nouter, ninner))
    ps_f = np.asfortranarray(ps_c)
    phis_c = np.ascontiguousarray(case["phis"].reshape(nouter, ninner))
    phis_f = np.asfortranarray(phis_c)
    t_c = np.ascontiguousarray(case["temp"].reshape(nlev, nouter, ninner).transpose(1, 0, 2))
    t_f = np.asfortranarray(t_c)
    q_c = np.ascontiguousarray(case["q"].reshape(nlev, nouter, ninner).transpose(1, 0, 2))
    q_f = np.asfortranarray(q_c)
    plevo = np.array([20000.0, 50000.0, 85000.0])

    dp_ref = delta_pressure_hybrid_nd(ps_c, hyai, hybi, p0=p0, lev_axis=1)
    dp_from_f = delta_pressure_hybrid_nd(ps_f, hyai, hybi, p0=p0, lev_axis=1)
    assert np.allclose(dp_from_f, dp_ref, rtol=1e-14, atol=1e-14)
    dp_out_f = np.empty(dp_ref.shape, dtype=np.float64, order="F")
    delta_pressure_hybrid_nd(ps_f, hyai, hybi, p0=p0, lev_axis=1, out=dp_out_f)
    assert np.allclose(dp_out_f, dp_ref, rtol=1e-14, atol=1e-14)

    z_ref = geopotential_height_hybrid_nd(t_c, q_c, ps_c, phis_c, hyai, hybi, p0=p0, lev_axis=1)
    z_from_f = geopotential_height_hybrid_nd(t_f, q_f, ps_f, phis_f, hyai, hybi, p0=p0, lev_axis=1)
    assert np.allclose(z_from_f, z_ref, rtol=1e-14, atol=1e-14)
    z_out_f = np.empty(z_ref.shape, dtype=np.float64, order="F")
    geopotential_height_hybrid_nd(t_f, q_f, ps_f, phis_f, hyai, hybi, p0=p0, lev_axis=1, out=z_out_f)
    assert np.allclose(z_out_f, z_ref, rtol=1e-14, atol=1e-14)

    v_ref = interp_hybrid_to_pressure_nd(
        t_c, ps_c, hyam, hybm, plevo, p0=p0, lev_axis=1, intyp=1, kxtrp=False
    )
    v_from_f = interp_hybrid_to_pressure_nd(
        t_f, ps_f, hyam, hybm, plevo, p0=p0, lev_axis=1, intyp=1, kxtrp=False
    )
    assert np.allclose(v_from_f, v_ref, rtol=1e-14, atol=1e-14, equal_nan=True)
    v_out_f = np.empty(v_ref.shape, dtype=np.float64, order="F")
    interp_hybrid_to_pressure_nd(
        t_f, ps_f, hyam, hybm, plevo, p0=p0, lev_axis=1, intyp=1, kxtrp=False, out=v_out_f
    )
    assert np.allclose(v_out_f, v_ref, rtol=1e-14, atol=1e-14, equal_nan=True)

    r_ref = interp_hybrid_to_pressure_reduce_nd(
        t_c, ps_c, hyam, hybm, plevo, p0=p0, lev_axis=1, reduce_axis=2, reduction="sum", intyp=1, kxtrp=False
    )
    r_from_f = interp_hybrid_to_pressure_reduce_nd(
        t_f, ps_f, hyam, hybm, plevo, p0=p0, lev_axis=1, reduce_axis=2, reduction="sum", intyp=1, kxtrp=False
    )
    assert np.allclose(r_from_f, r_ref, rtol=1e-14, atol=1e-14, equal_nan=True)

    # 2) nlevi == 0 must not panic in legacy or ND vinth2p kernels
    out0_nd = interp_hybrid_to_pressure_nd(
        np.zeros((2, 0, 3)),
        np.full((2, 3), 1e5),
        np.array([]),
        np.array([]),
        np.array([5e4]),
        p0=1.0,
        lev_axis=1,
    )
    assert out0_nd.shape == (2, 1, 3) and np.all(np.isnan(out0_nd))

    out0_leg = dvinth2p_nodes_pa(
        np.zeros((0, 5000), order="F"),
        np.array([]),
        np.array([]),
        1.0,
        np.array([5e4, 7e4, 8.5e4, 1e5]),
        1,
        np.full(5000, 1e5),
        -999.0,
        0,
    )
    assert out0_leg.shape == (4, 5000) and np.all(out0_leg == -999.0)

    out0_ecmwf = dvinth2p_ecmwf_nodes_pa(
        np.zeros((0, 5000), order="F"),
        np.array([]),
        np.array([]),
        1.0,
        np.array([5e4, 7e4]),
        1,
        np.full(5000, 1e5),
        -999.0,
        1,
        0,
        np.full(5000, 280.0),
        np.zeros(5000),
    )
    assert out0_ecmwf.shape == (2, 5000) and np.all(out0_ecmwf == -999.0)

    # 3) 4D+ fi with zero-length trailing axis in rcm kernels must raise ValueError cleanly (no panic)
    lat2d = np.array([[20.0, 20.0, 20.0], [25.0, 25.0, 25.0], [30.0, 30.0, 30.0]], order="F")
    lon2d = np.array([[100.0, 105.0, 110.0], [100.0, 105.0, 110.0], [100.0, 105.0, 110.0]], order="F")
    bad_fi = np.ones((3, 3, 2, 0))
    with pytest.raises(ValueError):
        drcm2points(lat2d, lon2d, bad_fi, np.array([22.5]), np.array([102.5]))
    with pytest.raises(ValueError):
        drcm2rgrid(lat2d, lon2d, bad_fi, np.array([22.0, 26.0]), np.array([102.0, 106.0]))
    with pytest.raises(ValueError):
        drgrid2rcm(np.array([22.0, 26.0, 28.0]), np.array([102.0, 105.0, 108.0]), bad_fi, lat2d, lon2d)


def test_rcm_legacy_rejects_ndim_gt_3_with_corder_guidance():
    lat2d = np.array([[20.0, 20.0, 20.0], [25.0, 25.0, 25.0], [30.0, 30.0, 30.0]], order="F")
    lon2d = np.array([[100.0, 105.0, 110.0], [100.0, 105.0, 110.0], [100.0, 105.0, 110.0]], order="F")
    lat1d = np.array([22.0, 26.0, 28.0])
    lon1d = np.array([102.0, 105.0, 108.0])

    for ndim, shape in [(4, (3, 3, 2, 2)), (5, (3, 3, 2, 2, 2))]:
        fi_nd = np.arange(int(np.prod(shape)), dtype=np.float64).reshape(shape)
        with pytest.raises(ValueError, match=rf"at most 3D.*got {ndim}D.*drcm2points_corder"):
            drcm2points(lat2d, lon2d, fi_nd, np.array([22.5]), np.array([102.5]))
        with pytest.raises(ValueError, match=rf"at most 3D.*got {ndim}D.*drcm2rgrid_corder"):
            drcm2rgrid(lat2d, lon2d, fi_nd, np.array([22.0, 26.0]), np.array([102.0, 106.0]))
        with pytest.raises(ValueError, match=rf"at most 3D.*got {ndim}D.*drgrid2rcm_corder"):
            drgrid2rcm(lat1d, lon1d, fi_nd, lat2d, lon2d)

    # Arbitrary N-D C-order entry points remain supported for 4D arrays.
    lat2d_c = np.ascontiguousarray(lat2d.T)
    lon2d_c = np.ascontiguousarray(lon2d.T)
    fi_4d_c = np.arange(2 * 2 * 3 * 3, dtype=np.float64).reshape(2, 2, 3, 3)
    out_pts = drcm2points_corder(lat2d_c, lon2d_c, fi_4d_c, np.array([22.5, 27.5]), np.array([102.5, 107.5]))
    assert out_pts.shape == (2, 2, 2)
    out_rgrid = drcm2rgrid_corder(lat2d_c, lon2d_c, fi_4d_c, np.array([22.0, 26.0]), np.array([102.0, 106.0]))
    assert out_rgrid.shape == (2, 2, 2, 2)
    out_rcm = drgrid2rcm_corder(lat1d, lon1d, fi_4d_c, lat2d_c, lon2d_c)
    assert out_rcm.shape == (2, 2, 3, 3)


def test_rcm2points_pass3_five_degree_cap():
    """Verify Pass 3 enforces the 5-degree spherical cap (excluding distant longitudes)."""
    lat_1d = np.linspace(20.0, 32.0, 7, dtype=np.float64)
    lon_1d = np.linspace(100.0, 140.0, 21, dtype=np.float64)
    lon2d, lat2d = np.meshgrid(lon_1d, lat_1d)
    # Give points near lon=100 value 10.0 and points far east (lon>=120) value 1000.0.
    fi_c = np.where(lon2d <= 106.0, 10.0, 1000.0).astype(np.float64)
    # Target 2 deg south of southern edge at lon=100 -> forces Pass 3; all points
    # within 5 deg great-circle distance have lon <= 106 (value 10.0).
    pts_lat = np.array([18.0, 18.0], dtype=np.float64)
    pts_lon = np.array([100.0, 80.0], dtype=np.float64)  # second point is >5 deg away

    out_c = drcm2points_corder(lat2d, lon2d, fi_c, pts_lat, pts_lon, opt=0)
    assert np.isclose(out_c[0], 10.0, rtol=0.0, atol=1e-12)
    assert np.isnan(out_c[1])

    lat2d_f = np.asfortranarray(lat2d.T)
    lon2d_f = np.asfortranarray(lon2d.T)
    fi_f = np.asfortranarray(fi_c.T[:, :, None])
    out_f = drcm2points(lat2d_f, lon2d_f, fi_f, pts_lat, pts_lon, xmsg=-999.0, opt=0)
    assert np.isclose(out_f[0, 0], 10.0, rtol=0.0, atol=1e-12)
    assert out_f[1, 0] == -999.0


def _assert_no_partial_out_observed(
    out: np.ndarray,
    sentinel: float,
    invoke_fn,
) -> None:
    """Invoke ``invoke_fn`` while a background thread polls ``out`` for partial writes."""
    flat = out.ravel(order="K")
    assert np.shares_memory(flat, out)
    sample_idx = np.array([0, flat.size // 2, flat.size - 1], dtype=np.intp)
    stop = threading.Event()
    started = threading.Event()
    saw_partial = False

    def observer() -> None:
        nonlocal saw_partial
        started.set()
        while not stop.is_set():
            # Single C-level gather holding the GIL so all 3 samples are read atomically
            # with respect to GIL-holding copies into `out`.
            vals = flat[sample_idx]
            if bool(np.any(vals == sentinel)) and bool(np.any(vals > 0.0)):
                saw_partial = True
                return

    thread = threading.Thread(target=observer, daemon=True)
    thread.start()
    started.wait()
    try:
        invoke_fn()
    finally:
        stop.set()
        thread.join()

    assert not saw_partial, "Concurrent thread observed partial mid-call write in out buffer"


def test_detached_interp_out_buffers_no_partial_writes() -> None:
    """Detached interpolation kernels must not expose partial writes in caller out= buffers."""
    # 1. vinth2p.delta_pressure_hybrid_nd (work = 64 * 512 * 256 >> PAR_WORK_THRESHOLD)
    ps = np.full((512, 256), 101325.0, dtype=np.float64)
    hyai = np.linspace(0.0, 1.0, 65, dtype=np.float64)
    hybi = np.linspace(0.0, 1.0, 65, dtype=np.float64)
    out_dp = np.full((64, 512, 256), -1.0, dtype=np.float64)
    _assert_no_partial_out_observed(
        out_dp,
        -1.0,
        lambda: delta_pressure_hybrid_nd(ps, hyai, hybi, p0=100000.0, lev_axis=0, out=out_dp),
    )
    assert np.all(out_dp > 0.0)

    # 2. int2p.interp_pressure_nd (work = 256 * 256 * (32 + 16) >> PAR_WORK_THRESHOLD)
    pin_1d = np.linspace(1000.0, 100.0, 32, dtype=np.float64)
    xin = np.broadcast_to(np.linspace(200.0, 300.0, 32, dtype=np.float64)[:, None, None], (32, 256, 256))
    xin = np.ascontiguousarray(xin)
    pout = np.linspace(950.0, 150.0, 16, dtype=np.float64)
    out_p = np.full((16, 256, 256), -1.0, dtype=np.float64)
    _assert_no_partial_out_observed(
        out_p,
        -1.0,
        lambda: interp_pressure_nd(pin_1d, xin, pout, lev_axis=0, linlog=1, out=out_p),
    )
    assert np.all(out_p > 0.0)

    # 3. isentropic.interp_to_isentropic_nd (work = 128 * 128 * (24 + 12) >> PAR_WORK_THRESHOLD)
    pres_1d = np.linspace(100000.0, 10000.0, 24, dtype=np.float64)
    temp_1d = np.linspace(290.0, 210.0, 24, dtype=np.float64)
    temp = np.ascontiguousarray(np.broadcast_to(temp_1d[:, None, None], (24, 128, 128)))
    data = np.ascontiguousarray(np.full((24, 128, 128), 250.0, dtype=np.float64))
    theta_levels = np.linspace(300.0, 360.0, 12, dtype=np.float64)
    out_iso = np.full((12, 128, 128), -1.0, dtype=np.float64)
    _assert_no_partial_out_observed(
        out_iso,
        -1.0,
        lambda: interp_to_isentropic_nd(data, temp, pres_1d, theta_levels, lev_axis=0, out=out_iso),
    )
    assert np.all(np.isfinite(out_iso))
    assert np.allclose(out_iso, 250.0, atol=1e-12)
