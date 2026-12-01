"""Pure-Rust gridfill kernel tests and differential parity checks."""

from __future__ import annotations

import numpy as np
import pytest

from _oracle_helpers import load_oracle, sample_gridfill_case
from skybornbackend.gridfill._gridfill import (
    poisson_fill_corder,
    poisson_fill_grids,
    reduced_gaussian_poisson_fill,
    spherical_poisson_fill,
)


def test_gridfill_poisson_edge_cases_and_corder():
    grids, masks = sample_gridfill_case(101, nlat=18, nlon=36, ngrid=2)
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
    g_no_full, m_no_full = sample_gridfill_case(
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
    field = (
        np.cos(colat)[:, None] * 10.0
        + 3.0 * np.cos(np.linspace(0.0, 2.0 * np.pi, nlon, endpoint=False))[None, :]
    )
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


@pytest.mark.parametrize("cyclic", [0, 1])
@pytest.mark.parametrize("init_mode", [(1, 0, 0.0), (0, 1, 3.25), (0, 0, -4.5)])
@pytest.mark.parametrize("fortran_order", [False, True])
def test_differential_oracle_gridfill(cyclic, init_mode, fortran_order):
    oracle = load_oracle("gridfill/_gridfill*.so")
    iz, iz_lin, iv = init_mode
    grids0, masks0 = sample_gridfill_case(303 + cyclic * 10 + iz * 2 + iz_lin)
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
