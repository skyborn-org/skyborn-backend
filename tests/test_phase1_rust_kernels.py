"""Comprehensive Phase 1 Pure-Rust tests and differential parity verification."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from skybornbackend.calc.causality._causality_core import (
    ar1_filter_batch,
    liang_batch,
    liang_single,
)
from skybornbackend.calc.filter._lanczos_core import (
    apply_filter_1d,
    apply_filter_1d_batch,
    apply_filter_1d_periodic,
    apply_filter_2d,
    apply_filter_3d,
    compute_lanczos_weights,
)
from skybornbackend.gridfill._gridfill import (
    poisson_fill_corder,
    poisson_fill_grids,
    reduced_gaussian_poisson_fill,
    spherical_poisson_fill,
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


def _sample_gridfill_case(
    seed: int,
    nlat: int = 24,
    nlon: int = 48,
    ngrid: int = 3,
    include_full_masked_row: bool = True,
):
    rng = np.random.default_rng(seed)
    lat = np.linspace(-80.0, 80.0, nlat)[:, None]
    lon = np.linspace(0.0, 352.5, nlon)[None, :]
    base = 270.0 + 18.0 * np.cos(np.deg2rad(lat)) + 4.0 * np.sin(np.deg2rad(2.0 * lon))

    grids = np.empty((nlat, nlon, ngrid), dtype=np.float64)
    masks = np.zeros((nlat, nlon, ngrid), dtype=np.int32)
    for k in range(ngrid):
        field = base + (k + 1) * 2.5 + 0.5 * rng.standard_normal((nlat, nlon))
        mask = (rng.random((nlat, nlon)) < 0.28).astype(np.int32)
        if include_full_masked_row and nlat >= 6:
            mask[2, :] = 1
        # Keep edge missing cases present as well
        mask[0, 0] = 1
        mask[-1, -1] = 1
        # Leave at least one row valid
        mask[nlat // 2, :] = 0
        field[mask != 0] = -999.0 + k
        grids[:, :, k] = field
        masks[:, :, k] = mask
    return grids, masks


# ---------------------------------------------------------------------------
# CI-safe functional, symmetry, precision, and error checks
# ---------------------------------------------------------------------------


def test_gridfill_dawson_edge_cases_and_corder():
    grids, masks = _sample_gridfill_case(101, nlat=18, nlon=36, ngrid=2)
    # Zero missing fast path
    clean = grids.copy()
    zmask = np.zeros_like(masks)
    ni0, rm0 = poisson_fill_grids(clean, zmask, 0.6, 1e-6, 100, 1, 1, 0, 0.0)
    assert np.all(ni0 == 0)
    assert np.all(rm0 == 0.0)

    # C-order float32 & float64 NaN-driven parity against poisson_fill_grids
    c64 = np.transpose(grids, (2, 0, 1)).copy()
    c32 = c64.astype(np.float32)
    m_c = np.transpose(masks, (2, 0, 1)).copy()
    c64_nan = c64.copy()
    c64_nan[m_c != 0] = np.nan

    g_ref = grids.copy()
    ni_ref, rm_ref = poisson_fill_grids(g_ref, masks, 0.6, 1e-6, 500, 1, 1, 0, 0.0)
    ni_c, rm_c = poisson_fill_corder(
        c64, m_c, relaxc=0.6, tolerance=1e-6, itermax=500, cyclic=True, init_mode="zonal_mean"
    )
    # All-masked row filled with NaN (masks=None) must still converge cleanly with finite values
    ni_n, rm_n = poisson_fill_corder(
        c64_nan, None, relaxc=0.6, tolerance=1e-6, itermax=500, cyclic=True, init_mode="zonal_mean"
    )
    ni_32, _ = poisson_fill_corder(
        c32, m_c, relaxc=0.6, tolerance=1e-5, itermax=500, cyclic=True, init_mode="zonal_mean"
    )
    assert np.array_equal(ni_ref, ni_c)
    assert np.allclose(rm_ref, rm_c, atol=1e-14)
    assert np.allclose(np.transpose(g_ref, (2, 0, 1)), c64, atol=1e-14)
    assert np.all(ni_n > 0) and np.all(rm_n <= 1e-6) and np.all(np.isfinite(c64_nan))
    assert np.all(ni_32 > 0) and np.all(np.isfinite(c32))

    # Without all-masked rows, NaN-driven masks=None matches explicit mask identically
    g_no_full, m_no_full = _sample_gridfill_case(
        102, nlat=18, nlon=36, ngrid=2, include_full_masked_row=False
    )
    c_expl = np.transpose(g_no_full, (2, 0, 1)).copy()
    m_expl = np.transpose(m_no_full, (2, 0, 1)).copy()
    c_nan2 = c_expl.copy()
    c_nan2[m_expl != 0] = np.nan
    ni_e2, rm_e2 = poisson_fill_corder(
        c_expl, m_expl, relaxc=0.6, tolerance=1e-6, itermax=500, cyclic=True, init_mode="zonal_mean"
    )
    ni_n2, rm_n2 = poisson_fill_corder(
        c_nan2, None, relaxc=0.6, tolerance=1e-6, itermax=500, cyclic=True, init_mode="zonal_mean"
    )
    assert np.array_equal(ni_e2, ni_n2)
    assert np.allclose(rm_e2, rm_n2, atol=1e-14)
    assert np.allclose(c_expl, c_nan2, atol=1e-14)

    with pytest.raises(ValueError):
        poisson_fill_grids(
            np.zeros((2, 4, 1)), np.zeros((2, 4, 1), dtype=np.int32), 0.6, 1e-4, 10, 1, 1, 0, 0.0
        )


def test_gridfill_spherical_regular_gaussian_and_s2n_invariance():
    nlat, nlon = 25, 48
    # Regular grid with exact poles (0 and pi)
    colat = np.linspace(0.0, np.pi, nlat)
    rng = np.random.default_rng(7)
    mask = (rng.random((nlat, nlon)) < 0.25).astype(np.int32)
    mask[0, :] = 1  # Polar missing cap
    mask[nlat // 2, 0] = 0
    const = np.full((nlat, nlon), 12.75, dtype=np.float64)
    const[mask != 0] = np.nan
    ni_c, rm_c = spherical_poisson_fill(const, colat, masks=None, tolerance=1e-8, itermax=1000)
    assert int(ni_c[0]) > 0
    assert float(rm_c[0]) <= 1e-8
    assert np.allclose(const, 12.75, atol=1e-6)

    # Discrete maximum principle and S2N/N2S latitude flip invariance
    field = np.cos(colat)[:, None] * 10.0 + 3.0 * np.cos(np.linspace(0.0, 2.0 * np.pi, nlon, endpoint=False))[None, :]
    valid_min = float(np.min(field[mask == 0]))
    valid_max = float(np.max(field[mask == 0]))
    f_ns = field.copy()
    f_ns[mask != 0] = -100.0
    spherical_poisson_fill(f_ns, colat, masks=mask, tolerance=1e-9, itermax=1500)
    assert float(np.min(f_ns)) >= valid_min - 1e-7
    assert float(np.max(f_ns)) <= valid_max + 1e-7

    f_sn = field[::-1, :].copy()
    m_sn = mask[::-1, :].copy()
    f_sn[m_sn != 0] = -100.0
    spherical_poisson_fill(f_sn, colat[::-1].copy(), masks=m_sn, tolerance=1e-9, itermax=1500)
    assert np.allclose(f_ns, f_sn[::-1, :], atol=1e-7)

    # Full Gaussian colatitudes (no exact poles) & float32 batch
    roots, _ = np.polynomial.legendre.leggauss(24)
    gauss_colat = np.arccos(roots)[::-1].copy()
    g_batch = np.broadcast_to(
        (5.0 + np.sin(gauss_colat)[:, None] * np.ones((1, 48))).astype(np.float32),
        (2, 24, 48),
    ).copy()
    m_batch = np.zeros((2, 24, 48), dtype=np.int32)
    m_batch[:, 6:10, 10:18] = 1
    g_batch[m_batch != 0] = np.nan
    ni_g, _ = spherical_poisson_fill(g_batch, gauss_colat, masks=None, tolerance=1e-5, itermax=800)
    assert len(ni_g) == 2 and np.all(np.isfinite(g_batch))


def test_gridfill_reduced_gaussian_o24_o80_style():
    # ECMWF O24-like reduced Gaussian ring widths (pl[j])
    nlat_half = 16
    pl_half = np.array([16 + 4 * j for j in range(nlat_half)], dtype=np.int64)
    pl = np.concatenate([pl_half, pl_half[::-1]])
    nlat = len(pl)
    roots, _ = np.polynomial.legendre.leggauss(nlat)
    colat = np.arccos(roots)[::-1].copy()
    npoints = int(np.sum(pl))

    lats = []
    lons = []
    for c, nlon in zip(colat, pl):
        lats.append(np.full(int(nlon), c))
        lons.append(np.linspace(0.0, 2.0 * np.pi, int(nlon), endpoint=False))
    lat_pts = np.concatenate(lats)
    lon_pts = np.concatenate(lons)

    field = 280.0 + 15.0 * np.sin(lat_pts) + 6.0 * np.cos(lon_pts) * np.sin(lat_pts)
    rng = np.random.default_rng(42)
    mask = (rng.random(npoints) < 0.25).astype(np.int32)
    # Force an entire high-latitude ring missing
    mask[: int(pl[0])] = 1
    valid_min = float(np.min(field[mask == 0]))
    valid_max = float(np.max(field[mask == 0]))

    # Constant preservation
    c_arr = np.full((2, npoints), -7.25, dtype=np.float64)
    c_arr[0, mask != 0] = np.nan
    c_arr[1, mask != 0] = np.nan
    ni_c, rm_c = reduced_gaussian_poisson_fill(
        c_arr, pl, colat, masks=None, tolerance=1e-8, itermax=1000
    )
    assert np.all(ni_c > 0) and np.all(rm_c <= 1e-8)
    assert np.allclose(c_arr, -7.25, atol=1e-6)

    # Physical field + maximum principle + f32 batch
    f_work = field.copy()
    f_work[mask != 0] = 0.0
    ni, rm = reduced_gaussian_poisson_fill(
        f_work, pl, colat, masks=mask, tolerance=1e-7, itermax=1200
    )
    assert int(ni[0]) > 0 and float(rm[0]) <= 1e-7
    assert float(np.min(f_work)) >= valid_min - 1e-6
    assert float(np.max(f_work)) <= valid_max + 1e-6

    f32 = np.stack([field, field * 1.1]).astype(np.float32)
    f32[:, mask != 0] = np.nan
    ni32, _ = reduced_gaussian_poisson_fill(f32, pl, colat, masks=None, tolerance=1e-5, itermax=800)
    assert len(ni32) == 2 and np.all(np.isfinite(f32))


def test_regrid_causality_lanczos_functional():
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

    # Causality
    t = np.linspace(0.0, 20.0, 80)
    y1 = np.sin(t)
    y2 = np.cos(t)
    t21, tau21 = liang_batch(np.column_stack([y1, y1]), np.column_stack([y2, 0.5 * y2]), 1)
    s_t21, s_tau21, _, _, _ = liang_single(y1, y2, 1)
    assert np.isclose(t21[0], s_t21) and np.isclose(tau21[0], s_tau21)

    rng = np.random.default_rng(11)
    inn = rng.standard_normal((120, 4))
    ar1 = ar1_filter_batch(inn, 0.5, 40)
    assert ar1.shape == (40, 4) and ar1.flags.f_contiguous

    # Lanczos batched parity vs 1D loop
    w, ierr = compute_lanczos_weights(0.2, 11, 1)
    assert ierr == 0 and np.isclose(np.sum(w), 1.0)
    mat = rng.standard_normal((12, 64))
    bat_ref = apply_filter_1d_batch(mat, w, periodic=False)
    bat_per = apply_filter_1d_batch(mat, w, periodic=True)
    for r in range(mat.shape[0]):
        assert np.allclose(bat_ref[r], apply_filter_1d(mat[r], w), atol=1e-14)
        assert np.allclose(bat_per[r], apply_filter_1d_periodic(mat[r], w), atol=1e-14)

    f2d = rng.standard_normal((16, 20))
    out2d = apply_filter_2d(f2d, w, w)
    assert out2d.shape == f2d.shape
    f3d = rng.standard_normal((6, 10, 12))
    w3, _ = compute_lanczos_weights(0.25, 3, 1)
    out3d = apply_filter_3d(f3d, w3, w3, w3)
    assert out3d.shape == f3d.shape


# ---------------------------------------------------------------------------
# Live Differential Parity vs Legacy v0.1.0 Cython / C / Fortran .so Oracle
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cyclic", [0, 1])
@pytest.mark.parametrize("init_mode", [(1, 0, 0.0), (0, 1, 3.25), (0, 0, -4.5)])
@pytest.mark.parametrize("fortran_order", [False, True])
def test_differential_oracle_gridfill(cyclic, init_mode, fortran_order):
    oracle = _load_oracle("gridfill/_gridfill*.so")
    iz, iz_lin, iv = init_mode
    grids0, masks0 = _sample_gridfill_case(303 + cyclic * 10 + iz * 2 + iz_lin)
    if fortran_order:
        g_rust = np.asfortranarray(grids0.copy())
        g_orac = np.asfortranarray(grids0.copy())
        m_rust = np.asfortranarray(masks0.copy())
        m_orac = np.asfortranarray(masks0.copy())
    else:
        g_rust = np.ascontiguousarray(grids0.copy())
        g_orac = np.ascontiguousarray(grids0.copy())
        m_rust = np.ascontiguousarray(masks0.copy())
        m_orac = np.ascontiguousarray(masks0.copy())

    ni_r, rm_r = poisson_fill_grids(g_rust, m_rust, 0.6, 1e-6, 400, cyclic, iz, iz_lin, iv)
    ni_o, rm_o = oracle.poisson_fill_grids(g_orac, m_orac, 0.6, 1e-6, 400, cyclic, iz, iz_lin, iv)

    assert np.array_equal(ni_r, ni_o), f"numiter mismatch: {ni_r} vs {ni_o}"
    assert np.max(np.abs(rm_r - rm_o)) <= 1e-13
    assert np.max(np.abs(g_rust - g_orac)) <= 1e-13


def test_differential_oracle_regrid():
    oracle = _load_oracle("interp/regrid*.so")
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

    assert np.max(np.abs(np.nan_to_num(conservative_regrid(field_3d, lw_r, aw_r)) - np.nan_to_num(oracle.conservative_regrid(field_3d, lw_o, aw_o)))) <= 1e-13
    assert np.array_equal(np.isnan(conservative_regrid(field_3d, lw_r, aw_r)), np.isnan(oracle.conservative_regrid(field_3d, lw_o, aw_o)))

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


def test_differential_oracle_causality():
    oracle = _load_oracle("calc/causality/_causality_core*.so")
    rng = np.random.default_rng(99)
    y1 = np.sin(np.linspace(0.0, 20.0, 200)) + 0.1 * rng.standard_normal(200)
    y2 = np.roll(y1, 2) + 0.2 * rng.standard_normal(200)

    r_single = np.array(liang_single(y1, y2, 1))
    o_single = np.array(oracle.liang_single(y1, y2, 1))
    assert np.max(np.abs(r_single - o_single)) <= 1e-13

    m1 = rng.standard_normal((160, 25))
    m2 = rng.standard_normal((160, 25))
    rt, rtau = liang_batch(m1, m2, 2)
    ot, otau = oracle.liang_batch(np.asfortranarray(m1), np.asfortranarray(m2), 2)
    assert np.max(np.abs(rt - ot)) <= 1e-13
    assert np.max(np.abs(rtau - otau)) <= 1e-13

    inn = rng.standard_normal((220, 12))
    r_ar = ar1_filter_batch(inn, 0.72, 120)
    o_ar = oracle.ar1_filter_batch(np.asfortranarray(inn), 0.72, 120)
    assert np.max(np.abs(r_ar - o_ar)) <= 1e-13


def test_differential_oracle_lanczos():
    oracle = _load_oracle("calc/filter/_lanczos_core*.so")
    rng = np.random.default_rng(55)

    for pt in (1, 2):
        w_r, i_r = compute_lanczos_weights(0.18, 15, pt)
        w_o, i_o = oracle.compute_lanczos_weights(0.18, 15, pt)
        assert i_r == i_o == 0
        assert np.max(np.abs(w_r - w_o)) <= 1e-14

    w, _ = compute_lanczos_weights(0.2, 11, 1)
    s1 = rng.standard_normal(128)
    assert np.max(np.abs(apply_filter_1d(s1, w) - oracle.apply_filter_1d(s1, w))) <= 1e-13
    assert np.max(np.abs(apply_filter_1d_periodic(s1, w) - oracle.apply_filter_1d_periodic(s1, w))) <= 1e-13

    f2 = rng.standard_normal((24, 30))
    r2 = apply_filter_2d(f2, w, w)
    o2 = oracle.apply_filter_2d(np.asfortranarray(f2), w, w)
    assert np.max(np.abs(r2 - o2)) <= 1e-13

    w3, _ = compute_lanczos_weights(0.25, 5, 1)
    f3 = rng.standard_normal((8, 14, 16))
    r3 = apply_filter_3d(f3, w3, w3, w3)
    o3 = oracle.apply_filter_3d(np.asfortranarray(f3), w3, w3, w3)
    assert np.max(np.abs(r3 - o3)) <= 1e-13
