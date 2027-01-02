"""Comprehensive v2 tests for skyborn-backend gridfill (Poisson SOR parity + dynamic PDE + UV + plans)."""

from __future__ import annotations

import threading

import numpy as np
import pytest
from _oracle_helpers import load_oracle as _load_oracle

from skybornbackend.gridfill import _gridfill as gf


def _make_mask_2d(
    nlat: int,
    nlon: int,
    *,
    polar_cap: bool = True,
    continent_gap: bool = True,
    seed: int = 123,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mask = np.zeros((nlat, nlon), dtype=np.int32)
    if polar_cap:
        mask[: max(2, nlat // 10), :] = 1
        mask[-max(2, nlat // 12) :, :] = 1
    if continent_gap:
        i0, i1 = nlat // 4, (3 * nlat) // 4
        j0, j1 = nlon // 6, (5 * nlon) // 12
        mask[i0:i1, j0:j1] = 1
    scatter = rng.random((nlat, nlon)) < 0.05
    mask[scatter] = 1
    # Ensure plenty of valid anchor cells remain
    mask[nlat // 2, : max(4, nlon // 8)] = 0
    return mask


def _synthetic_spherical_field(
    colat_rad: np.ndarray,
    nlon: int,
    scale: float = 1.0,
    offset: float = 0.0,
) -> np.ndarray:
    lon = np.linspace(0.0, 2.0 * np.pi, nlon, endpoint=False)[None, :]
    theta = colat_rad[:, None]
    lat = 0.5 * np.pi - theta
    field = (
        np.cos(lat) * (1.2 * np.cos(lon) + 0.7 * np.sin(2.0 * lon))
        + 0.8 * np.sin(2.0 * lat) * np.cos(3.0 * lon - 0.4)
        + 0.5 * np.sin(lat)
    )
    return offset + scale * field


def _make_o_style_pl(nlat_half: int, start: int = 16, step: int = 4) -> np.ndarray:
    half = np.array([start + step * j for j in range(nlat_half)], dtype=np.int64)
    return np.concatenate([half, half[::-1]])


def _reduced_coords(pl: np.ndarray):
    nlat = len(pl)
    roots, _ = np.polynomial.legendre.leggauss(nlat)
    colat = np.arccos(roots)[::-1].copy()
    c_pts = []
    l_pts = []
    for c, m in zip(colat, pl):
        c_pts.append(np.full(int(m), c))
        l_pts.append(np.linspace(0.0, 2.0 * np.pi, int(m), endpoint=False))
    return colat, np.concatenate(c_pts), np.concatenate(l_pts)


def _lap_fd_sphere(field: np.ndarray, colat_rad: np.ndarray) -> np.ndarray:
    """Discrete spherical Laplacian proxy for checking boundary ringing."""
    dlon = 2.0 * np.pi / field.shape[-1]
    sin_t = np.maximum(np.sin(colat_rad), 1e-6)[:, None]
    d_lon2 = (np.roll(field, -1, axis=-1) - 2.0 * field + np.roll(field, 1, axis=-1)) / (
        dlon * dlon * sin_t * sin_t
    )
    d_lat = np.gradient(field, colat_rad, axis=-2)
    d_lat2 = np.gradient(sin_t * d_lat, colat_rad, axis=-2) / sin_t
    return d_lat2 + d_lon2


# ---------------------------------------------------------------------------
# 1. Planar 5-point Poisson SOR v0.1.0 Cython differential parity (single & shared-mask batch)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ngrid", [1, 4, 9])
@pytest.mark.parametrize("cyclic", [0, 1])
@pytest.mark.parametrize("shared_mask", [True, False])
def test_poisson_shared_and_varying_mask_oracle_parity(ngrid, cyclic, shared_mask):
    oracle = _load_oracle("gridfill/_gridfill*.so")
    rng = np.random.default_rng(100 + ngrid * 7 + cyclic)
    nlat, nlon = 24, 48
    lat = np.linspace(-80.0, 80.0, nlat)[:, None]
    lon = np.linspace(0.0, 352.5, nlon)[None, :]
    base = 280.0 + 15.0 * np.cos(np.deg2rad(lat)) + 3.5 * np.sin(np.deg2rad(2.0 * lon))

    grids = np.empty((nlat, nlon, ngrid), dtype=np.float64)
    masks = np.zeros((nlat, nlon, ngrid), dtype=np.int32)
    base_mask = _make_mask_2d(nlat, nlon, polar_cap=True, continent_gap=True, seed=55)
    for k in range(ngrid):
        f = base + (k + 1) * 1.7 + 0.4 * rng.standard_normal((nlat, nlon))
        if shared_mask:
            mk = base_mask.copy()
        else:
            mk = _make_mask_2d(nlat, nlon, polar_cap=(k % 2 == 0), continent_gap=True, seed=60 + k)
        f[mk != 0] = -999.0 + k
        grids[:, :, k] = f
        masks[:, :, k] = mk

    g_r = grids.copy()
    g_o = grids.copy()
    ni_r, rm_r = gf.poisson_fill_grids(g_r, masks, 0.6, 1e-6, 450, cyclic, 1, 0, 0.0)
    ni_o, rm_o = oracle.poisson_fill_grids(g_o, masks, 0.6, 1e-6, 450, cyclic, 1, 0, 0.0)
    assert np.array_equal(ni_r, ni_o)
    assert np.max(np.abs(rm_r - rm_o)) <= 1e-13
    assert np.max(np.abs(g_r - g_o)) <= 1e-13

    # C-order zero-copy f64 & NaN-driven parity
    c_r = np.transpose(grids, (2, 0, 1)).copy()
    m_c = np.transpose(masks, (2, 0, 1)).copy()
    ni_c, rm_c = gf.poisson_fill_corder(
        c_r, m_c, relaxc=0.6, tolerance=1e-6, itermax=450, cyclic=bool(cyclic), init_mode="zonal_mean"
    )
    assert np.array_equal(ni_c, ni_o)
    assert np.max(np.abs(rm_c - rm_o)) <= 1e-13
    assert np.max(np.abs(np.transpose(c_r, (1, 2, 0)) - g_o)) <= 1e-13


def test_poisson_edge_cases_all_masked_zero_missing_and_noncontig():
    oracle = _load_oracle("gridfill/_gridfill*.so")
    nlat, nlon, ngrid = 16, 32, 4
    rng = np.random.default_rng(7)
    base = rng.standard_normal((nlat, nlon, ngrid))

    # Zero missing
    zmask = np.zeros((nlat, nlon, ngrid), dtype=np.int32)
    g0 = base.copy()
    ni0, rm0 = gf.poisson_fill_grids(g0, zmask, 0.6, 1e-6, 200, 1, 1, 0, 0.0)
    assert np.all(ni0 == 0) and np.all(rm0 == 0.0) and np.array_equal(g0, base)

    # All masked slice
    amask = np.ones((nlat, nlon, ngrid), dtype=np.int32)
    ga_r = base.copy()
    ga_o = base.copy()
    ni_r, rm_r = gf.poisson_fill_grids(ga_r, amask, 0.6, 1e-6, 50, 1, 0, 0, 3.5)
    ni_o, rm_o = oracle.poisson_fill_grids(ga_o, amask, 0.6, 1e-6, 50, 1, 0, 0, 3.5)
    assert np.array_equal(ni_r, ni_o)
    assert np.allclose(rm_r, rm_o, atol=1e-13)
    assert np.allclose(ga_r, ga_o, atol=1e-13)

    # Non-contiguous rollaxis view
    c_raw = np.transpose(base, (2, 0, 1)).copy()
    m_raw = np.zeros_like(c_raw, dtype=np.int32)
    m_raw[:, 4:8, 6:12] = 1
    g_view_r = np.moveaxis(c_raw.copy(), 0, -1)
    g_view_o = np.moveaxis(c_raw.copy(), 0, -1)
    m_view = np.moveaxis(m_raw.copy(), 0, -1)
    assert not g_view_r.flags.c_contiguous
    ni_vr, rm_vr = gf.poisson_fill_grids(g_view_r, m_view, 0.6, 1e-6, 300, 1, 1, 0, 0.0)
    ni_vo, rm_vo = oracle.poisson_fill_grids(g_view_o, m_view, 0.6, 1e-6, 300, 1, 1, 0, 0.0)
    assert np.array_equal(ni_vr, ni_vo)
    assert np.max(np.abs(rm_vr - rm_vo)) <= 1e-13
    assert np.max(np.abs(g_view_r - g_view_o)) <= 1e-13


# ---------------------------------------------------------------------------
# 2. Dynamic Convergence, Scale Invariance & Large-Gap Auto Sizing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scale", [1e-5, 1e-3, 1.0, 1e5])
def test_spherical_scale_invariance_extreme_physical_units(scale):
    nlat, nlon = 37, 72
    colat = np.linspace(0.0, np.pi, nlat)
    truth = _synthetic_spherical_field(colat, nlon, scale=scale, offset=0.2 * scale)
    mask = _make_mask_2d(nlat, nlon, polar_cap=False, continent_gap=True, seed=11)
    work = truth.copy()
    work[mask != 0] = np.nan

    infos = gf.spherical_poisson_fill(
        work,
        colat,
        masks=None,
        method="harmonic",
        tol="auto",
        max_iter="auto",
        return_info=True,
    )
    assert isinstance(infos, list) and len(infos) == 1
    info = infos[0]
    assert info["converged"] is True
    assert info["rel_residual"] <= 1e-4
    assert info["n_iter"] > 5
    gap_rmse = float(np.sqrt(np.mean((work[mask != 0] - truth[mask != 0]) ** 2)))
    assert gap_rmse / scale < 0.35


def test_spherical_large_gap_auto_max_iter_converges():
    """Large D >= 60 gap on 129x256 grid must converge cleanly with max_iter='auto'."""
    nlat, nlon = 129, 256
    colat = np.linspace(0.0, np.pi, nlat)
    truth = _synthetic_spherical_field(colat, nlon, scale=20.0, offset=285.0)
    mask = np.zeros((nlat, nlon), dtype=np.int32)
    mask[30:95, 50:120] = 1  # ~65x70 gap (D >= 60)
    work = truth.copy()
    work[mask != 0] = np.nan

    infos = gf.spherical_poisson_fill(
        work,
        colat,
        method="harmonic",
        tol="auto",
        max_iter="auto",
        return_info=True,
    )
    info = infos[0]
    assert info["gap_radius"] >= 20
    assert info["converged"] is True
    assert info["rel_residual"] <= 1e-4
    assert np.all(np.isfinite(work))


# ---------------------------------------------------------------------------
# 3. Layered PDE Methods (Harmonic, Biharmonic, Blend, Screened) & Geometry
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pole_free", [False, True])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_spherical_methods_accuracy_max_principle_and_s2n(pole_free, dtype):
    nlat, nlon = 37, 72
    if pole_free:
        lat_deg = np.linspace(-87.5, 87.5, nlat)
        colat = np.deg2rad(90.0 - lat_deg)
    else:
        colat = np.linspace(0.0, np.pi, nlat)
    truth = _synthetic_spherical_field(colat, nlon, scale=15.0, offset=280.0).astype(dtype)
    mask = _make_mask_2d(nlat, nlon, polar_cap=True, continent_gap=True, seed=29)
    valid_min = float(np.min(truth[mask == 0]))
    valid_max = float(np.max(truth[mask == 0]))

    results = {}
    lap_truth = _lap_fd_sphere(truth.astype(np.float64), colat)
    for method in ("harmonic", "biharmonic", "blend", "screened"):
        arr = truth.copy()
        arr[mask != 0] = np.nan
        infos = gf.spherical_poisson_fill(
            arr,
            colat,
            method=method,
            tol="auto",
            max_iter="auto",
            return_info=True,
        )
        assert infos[0]["converged"] is True
        assert arr.dtype == dtype
        assert np.all(np.isfinite(arr))
        results[method] = arr

        if method in ("harmonic", "screened"):
            tol_bound = 1e-3 if dtype == np.float32 else 1e-6
            assert float(np.min(arr)) >= valid_min - tol_bound
            assert float(np.max(arr)) <= valid_max + tol_bound

    # Biharmonic / blend should reduce interior Laplacian ringing vs harmonic (exclude exact pole 0/pi rows)
    if dtype == np.float64:
        sl = slice(1, -1)
        lap_harm = float(
            np.sqrt(np.mean((_lap_fd_sphere(results["harmonic"], colat)[sl] - lap_truth[sl]) ** 2))
        )
        lap_biharm = float(
            np.sqrt(np.mean((_lap_fd_sphere(results["biharmonic"], colat)[sl] - lap_truth[sl]) ** 2))
        )
        lap_blend = float(
            np.sqrt(np.mean((_lap_fd_sphere(results["blend"], colat)[sl] - lap_truth[sl]) ** 2))
        )
        assert lap_biharm < lap_harm
        assert lap_blend < lap_harm

        # N2S vs S2N flip invariance for harmonic
        arr_ns = truth.copy()
        arr_ns[mask != 0] = np.nan
        gf.spherical_poisson_fill(arr_ns, colat, method="harmonic")

        arr_sn = truth[::-1, :].copy()
        arr_sn[mask[::-1, :] != 0] = np.nan
        gf.spherical_poisson_fill(arr_sn, colat[::-1].copy(), method="harmonic")
        assert np.allclose(arr_ns, arr_sn[::-1, :], atol=1e-4)


def test_spherical_vector_uv_3d_cartesian_cross_polar():
    nlat, nlon = 37, 72
    colat = np.linspace(0.0, np.pi, nlat)
    lon = np.linspace(0.0, 2.0 * np.pi, nlon, endpoint=False)
    # Uniform cross-polar flow of 25 m/s over the North Pole
    u_true = -25.0 * np.sin(lon)[None, :] * np.ones((nlat, 1))
    v_true = -25.0 * np.cos(lon)[None, :] * np.ones((nlat, 1))
    mask = np.zeros((nlat, nlon), dtype=np.int32)
    mask[:5, :] = 1  # Polar cap gap

    # Mismatched u and v masks should union cleanly
    u_in = u_true.copy()
    v_in = v_true.copy()
    u_in[mask != 0] = np.nan
    v_in[mask != 0] = np.nan
    u_in[15:18, 10:15] = np.nan
    v_in[16:19, 12:17] = np.nan

    # Component-wise baseline collapses near pole
    u_comp = u_in.copy()
    v_comp = v_in.copy()
    gf.spherical_poisson_fill(u_comp, colat, method="harmonic")
    gf.spherical_poisson_fill(v_comp, colat, method="harmonic")
    polar_err_comp = float(np.sqrt(np.mean((u_comp[:5] - u_true[:5]) ** 2 + (v_comp[:5] - v_true[:5]) ** 2)))

    # 3D Cartesian UV fill preserves cross-polar vector direction & magnitude
    u_vec = u_in.copy()
    v_vec = v_in.copy()
    gf.spherical_poisson_fill_uv(u_vec, v_vec, colat, lon, method="harmonic", return_info=True)
    assert np.all(np.isfinite(u_vec)) and np.all(np.isfinite(v_vec))
    polar_err_vec = float(np.sqrt(np.mean((u_vec[:5] - u_true[:5]) ** 2 + (v_vec[:5] - v_true[:5]) ** 2)))
    assert polar_err_vec < 0.25 * polar_err_comp


def test_reduced_gaussian_v2_methods_and_vector_uv():
    pl = _make_o_style_pl(16, start=16, step=4)
    colat, c_pts, l_pts = _reduced_coords(pl)
    npoints = int(pl.sum())

    # Scalar methods
    truth = 280.0 + 12.0 * np.sin(c_pts) * np.cos(l_pts) + 5.0 * np.cos(c_pts)
    rng = np.random.default_rng(42)
    mask = (rng.random(npoints) < 0.2).astype(np.int32)
    mask[: int(pl[0] + pl[1])] = 1  # High-lat polar ring gap

    for method in ("harmonic", "biharmonic", "blend", "screened"):
        arr = truth.copy()
        arr[mask != 0] = np.nan
        infos = gf.reduced_gaussian_poisson_fill(
            arr, pl, colat, method=method, tol="auto", max_iter="auto", return_info=True
        )
        assert np.all(np.isfinite(arr))
        info = infos[0]
        assert info["converged"] is True

    # Vector UV cross-polar on reduced Gaussian
    u_true = -20.0 * np.sin(l_pts)
    v_true = -20.0 * np.cos(l_pts)
    u_vec = u_true.copy()
    v_vec = v_true.copy()
    u_vec[mask != 0] = np.nan
    v_vec[mask != 0] = np.nan

    u_comp = u_vec.copy()
    v_comp = v_vec.copy()
    gf.reduced_gaussian_poisson_fill(u_comp, pl, colat, method="harmonic")
    gf.reduced_gaussian_poisson_fill(v_comp, pl, colat, method="harmonic")
    polar_comp = float(
        np.sqrt(
            np.mean(
                (u_comp[: int(pl[0])] - u_true[: int(pl[0])]) ** 2
                + (v_comp[: int(pl[0])] - v_true[: int(pl[0])]) ** 2
            )
        )
    )

    gf.reduced_gaussian_poisson_fill_uv(u_vec, v_vec, pl, colat, method="harmonic", return_info=True)
    polar_vec = float(
        np.sqrt(
            np.mean(
                (u_vec[: int(pl[0])] - u_true[: int(pl[0])]) ** 2
                + (v_vec[: int(pl[0])] - v_true[: int(pl[0])]) ** 2
            )
        )
    )
    assert np.all(np.isfinite(u_vec)) and np.all(np.isfinite(v_vec))
    assert polar_vec < 0.25 * polar_comp


def test_reusable_spherical_and_reduced_plans():
    nlat, nlon, nt = 25, 48, 6
    colat = np.linspace(0.0, np.pi, nlat)
    lon = np.linspace(0.0, 2.0 * np.pi, nlon, endpoint=False)
    mask = _make_mask_2d(nlat, nlon, polar_cap=True, continent_gap=True, seed=91)
    base = _synthetic_spherical_field(colat, nlon, scale=10.0, offset=270.0)
    batch = np.stack([base * (1.0 + 0.05 * k) for k in range(nt)], axis=0)
    batch[:, mask != 0] = np.nan

    plan = gf.SphericalPlan(colat, mask)
    b_plan = batch.copy()
    b_direct = batch.copy()
    plan.fill(b_plan, method="harmonic")
    gf.spherical_poisson_fill(
        b_direct, colat, masks=np.broadcast_to(mask, batch.shape).copy(), method="harmonic"
    )
    assert np.allclose(b_plan, b_direct, atol=1e-10)

    u_b = np.broadcast_to(-15.0 * np.sin(lon)[None, :], (nt, nlat, nlon)).copy()
    v_b = np.broadcast_to(-15.0 * np.cos(lon)[None, :], (nt, nlat, nlon)).copy()
    u_b[:, mask != 0] = np.nan
    v_b[:, mask != 0] = np.nan
    plan.fill_uv(u_b, v_b, lon, method="harmonic")
    assert np.all(np.isfinite(u_b)) and np.all(np.isfinite(v_b))

    # ReducedPlan
    pl = _make_o_style_pl(12, start=16, step=4)
    r_colat, r_c, r_l = _reduced_coords(pl)
    r_mask = np.zeros(int(pl.sum()), dtype=np.int32)
    r_mask[: int(pl[0])] = 1
    r_batch = np.stack(
        [(280.0 + 8.0 * np.sin(r_c) * np.cos(r_l)) * (1.0 + 0.03 * k) for k in range(nt)],
        axis=0,
    )
    r_batch[:, r_mask != 0] = np.nan
    r_plan = gf.ReducedPlan(pl, r_colat, r_mask)
    r_plan.fill(r_batch, method="harmonic")
    assert np.all(np.isfinite(r_batch))


def _run_with_concurrent_writer(writer_fn, solve_fn) -> None:
    """Run ``solve_fn`` while a background Python thread repeatedly calls ``writer_fn``."""
    stop = threading.Event()
    started = threading.Event()

    def _writer() -> None:
        started.set()
        while not stop.is_set():
            writer_fn()

    thread = threading.Thread(target=_writer)
    thread.start()
    started.wait()
    try:
        solve_fn()
    finally:
        stop.set()
        thread.join()


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_poisson_fill_corder_concurrent_mutation_isolation(dtype):
    nt, nlat, nlon = 1, 128, 128
    masks = np.zeros((nt, nlat, nlon), dtype=np.int32)
    masks[:, 16:112, 16:112] = 1
    grids = np.ones((nt, nlat, nlon), dtype=dtype)
    grids[masks == 1] = 0.0

    def _writer() -> None:
        grids[:, 64, 64] = 1e6

    resmax_out: list[np.ndarray] = []

    def _solve() -> None:
        _, resmax = gf.poisson_fill_corder(
            grids,
            masks,
            relaxc=0.6,
            tolerance=1e-12,
            itermax=400,
            cyclic=True,
            init_mode="constant",
            initial_value=0.0,
        )
        resmax_out.append(resmax)

    _run_with_concurrent_writer(_writer, _solve)
    assert float(np.max(np.abs(grids[:, 64, 63]))) <= 10.0
    assert float(np.max(resmax_out[0])) <= 10.0


def test_poisson_fill_grids_concurrent_mutation_isolation():
    nlat, nlon, ngrid = 128, 128, 1
    masks = np.zeros((nlat, nlon, ngrid), dtype=np.int32)
    masks[16:112, 16:112, :] = 1
    grids = np.ones((nlat, nlon, ngrid), dtype=np.float64)
    grids[masks == 1] = 0.0

    def _writer() -> None:
        grids[64, 64, :] = 1e6

    resmax_out: list[np.ndarray] = []

    def _solve() -> None:
        _, resmax = gf.poisson_fill_grids(grids, masks, 0.6, 1e-12, 400, 1, 0, 0, 0.0)
        resmax_out.append(resmax)

    _run_with_concurrent_writer(_writer, _solve)
    assert float(np.max(np.abs(grids[64, 63, :]))) <= 10.0
    assert float(np.max(resmax_out[0])) <= 10.0


def test_spherical_and_plan_concurrent_mutation_isolation():
    nlat, nlon = 64, 64
    colat = np.linspace(0.05, np.pi - 0.05, nlat, dtype=np.float64)
    lon = np.linspace(0.0, 2.0 * np.pi, nlon, endpoint=False, dtype=np.float64)
    masks = np.zeros((1, nlat, nlon), dtype=np.int32)
    masks[:, 12:52, 12:52] = 1

    # 1. spherical_poisson_fill (work = 1 * 64 * 64 * 100 >= 16384)
    grids = np.ones((1, nlat, nlon), dtype=np.float64)
    grids[masks == 1] = 0.0
    resmax_s: list[np.ndarray] = []

    def _write_s() -> None:
        grids[:, 32, 32] = 1e6

    def _solve_s() -> None:
        _, rm = gf.spherical_poisson_fill(
            grids,
            colat,
            masks=masks,
            tol=1e-12,
            max_iter=200,
            init_mode="constant",
            initial_value=0.0,
        )
        resmax_s.append(rm)

    _run_with_concurrent_writer(_write_s, _solve_s)
    assert float(np.max(np.abs(grids[:, 32, 31]))) <= 10.0
    assert float(np.max(resmax_s[0])) <= 10.0

    # 2. spherical_poisson_fill_uv
    u = np.ones((1, nlat, nlon), dtype=np.float64)
    v = np.ones((1, nlat, nlon), dtype=np.float64)
    u[masks == 1] = 0.0
    v[masks == 1] = 0.0
    resmax_uv: list[np.ndarray] = []

    def _write_uv() -> None:
        u[:, 32, 32] = 1e6
        v[:, 32, 32] = -1e6

    def _solve_uv() -> None:
        _, rm = gf.spherical_poisson_fill_uv(
            u,
            v,
            colat,
            lon,
            masks=masks,
            tol=1e-12,
            max_iter=200,
            init_mode="constant",
            initial_value=0.0,
        )
        resmax_uv.append(rm)

    _run_with_concurrent_writer(_write_uv, _solve_uv)
    assert float(np.max(np.abs(u[:, 32, 31]))) <= 10.0
    assert float(np.max(np.abs(v[:, 32, 31]))) <= 10.0
    assert float(np.max(resmax_uv[0])) <= 10.0

    # 3. SphericalPlan.fill and SphericalPlan.fill_uv
    plan = gf.SphericalPlan(colat, masks[0])
    gp = np.ones((1, nlat, nlon), dtype=np.float64)
    gp[masks == 1] = 0.0
    resmax_p: list[np.ndarray] = []
    _run_with_concurrent_writer(
        lambda: gp.__setitem__((slice(None), 32, 32), 1e6),
        lambda: resmax_p.append(
            plan.fill(gp, tol=1e-12, max_iter=200, init_mode="constant", initial_value=0.0)[1]
        ),
    )
    assert float(np.max(np.abs(gp[:, 32, 31]))) <= 10.0
    assert float(np.max(resmax_p[0])) <= 10.0

    up = np.ones((1, nlat, nlon), dtype=np.float64)
    vp = np.ones((1, nlat, nlon), dtype=np.float64)
    up[masks == 1] = 0.0
    vp[masks == 1] = 0.0
    resmax_puv: list[np.ndarray] = []

    def _write_puv() -> None:
        up[:, 32, 32] = 1e6
        vp[:, 32, 32] = -1e6

    _run_with_concurrent_writer(
        _write_puv,
        lambda: resmax_puv.append(
            plan.fill_uv(up, vp, lon, tol=1e-12, max_iter=200, init_mode="constant", initial_value=0.0)[1]
        ),
    )
    assert float(np.max(np.abs(up[:, 32, 31]))) <= 10.0
    assert float(np.max(np.abs(vp[:, 32, 31]))) <= 10.0
    assert float(np.max(resmax_puv[0])) <= 10.0


def test_reduced_and_plan_concurrent_mutation_isolation():
    pl = _make_o_style_pl(20, start=20, step=4)
    r_colat, _, _ = _reduced_coords(pl)
    npoints = int(pl.sum())
    r_mask = np.zeros(npoints, dtype=np.int32)
    mid = npoints // 2
    r_mask[mid - 400 : mid + 400] = 1

    # 1. reduced_gaussian_poisson_fill (work = 1 * npoints * 100 >= 16384)
    rg = np.ones((1, npoints), dtype=np.float64)
    rg[:, r_mask == 1] = 0.0
    rm_out: list[np.ndarray] = []
    _run_with_concurrent_writer(
        lambda: rg.__setitem__((slice(None), mid), 1e6),
        lambda: rm_out.append(
            gf.reduced_gaussian_poisson_fill(
                rg,
                pl,
                r_colat,
                masks=r_mask,
                tol=1e-12,
                max_iter=200,
                init_mode="constant",
                initial_value=0.0,
            )[1]
        ),
    )
    assert float(np.max(np.abs(rg[:, mid - 1]))) <= 10.0
    assert float(np.max(rm_out[0])) <= 10.0

    # 2. reduced_gaussian_poisson_fill_uv
    ru = np.ones((1, npoints), dtype=np.float64)
    rv = np.ones((1, npoints), dtype=np.float64)
    ru[:, r_mask == 1] = 0.0
    rv[:, r_mask == 1] = 0.0
    rm_uv: list[np.ndarray] = []

    def _write_ruv() -> None:
        ru[:, mid] = 1e6
        rv[:, mid] = -1e6

    _run_with_concurrent_writer(
        _write_ruv,
        lambda: rm_uv.append(
            gf.reduced_gaussian_poisson_fill_uv(
                ru,
                rv,
                pl,
                r_colat,
                masks=r_mask,
                tol=1e-12,
                max_iter=200,
                init_mode="constant",
                initial_value=0.0,
            )[1]
        ),
    )
    assert float(np.max(np.abs(ru[:, mid - 1]))) <= 10.0
    assert float(np.max(np.abs(rv[:, mid - 1]))) <= 10.0
    assert float(np.max(rm_uv[0])) <= 10.0

    # 3. ReducedPlan.fill and ReducedPlan.fill_uv
    r_plan = gf.ReducedPlan(pl, r_colat, r_mask)
    rpg = np.ones((1, npoints), dtype=np.float64)
    rpg[:, r_mask == 1] = 0.0
    rm_p: list[np.ndarray] = []
    _run_with_concurrent_writer(
        lambda: rpg.__setitem__((slice(None), mid), 1e6),
        lambda: rm_p.append(
            r_plan.fill(rpg, tol=1e-12, max_iter=200, init_mode="constant", initial_value=0.0)[1]
        ),
    )
    assert float(np.max(np.abs(rpg[:, mid - 1]))) <= 10.0
    assert float(np.max(rm_p[0])) <= 10.0

    rpu = np.ones((1, npoints), dtype=np.float64)
    rpv = np.ones((1, npoints), dtype=np.float64)
    rpu[:, r_mask == 1] = 0.0
    rpv[:, r_mask == 1] = 0.0
    rm_puv: list[np.ndarray] = []

    def _write_rpuv() -> None:
        rpu[:, mid] = 1e6
        rpv[:, mid] = -1e6

    _run_with_concurrent_writer(
        _write_rpuv,
        lambda: rm_puv.append(
            r_plan.fill_uv(rpu, rpv, tol=1e-12, max_iter=200, init_mode="constant", initial_value=0.0)[1]
        ),
    )
    assert float(np.max(np.abs(rpu[:, mid - 1]))) <= 10.0
    assert float(np.max(np.abs(rpv[:, mid - 1]))) <= 10.0
    assert float(np.max(rm_puv[0])) <= 10.0


def test_uv_bindings_reject_overlapping_buffers():
    nlat, nlon = 12, 24
    colat = np.linspace(0.1, np.pi - 0.1, nlat, dtype=np.float64)
    lon = np.linspace(0.0, 2.0 * np.pi, nlon, endpoint=False, dtype=np.float64)
    mask = np.zeros((nlat, nlon), dtype=np.int32)
    mask[4:6, 4:6] = 1

    buf = np.ones((3, nlat, nlon), dtype=np.float64)
    buf[:, 4:6, 4:6] = np.nan
    alias = np.frombuffer(buf.data, dtype=np.float64).reshape(buf.shape)

    # Identical buffer, partially overlapping slice views, and distinct-base memory alias
    with pytest.raises(ValueError):
        gf.spherical_poisson_fill_uv(buf[0], buf[0], colat, lon, masks=mask)
    with pytest.raises(ValueError):
        gf.spherical_poisson_fill_uv(buf[:2], buf[1:], colat, lon, masks=mask)
    with pytest.raises(ValueError):
        gf.spherical_poisson_fill_uv(buf[0], alias[0], colat, lon, masks=mask)

    s_plan = gf.SphericalPlan(colat, mask)
    with pytest.raises(ValueError):
        s_plan.fill_uv(buf[0], buf[0], lon)
    with pytest.raises(ValueError):
        s_plan.fill_uv(buf[:2], buf[1:], lon)
    with pytest.raises(ValueError):
        s_plan.fill_uv(buf[0], alias[0], lon)

    pl = _make_o_style_pl(8, start=12, step=4)
    r_colat, _, _ = _reduced_coords(pl)
    npoints = int(pl.sum())
    r_mask = np.zeros(npoints, dtype=np.int32)
    r_mask[10:20] = 1
    r_buf = np.ones((3, npoints), dtype=np.float64)
    r_buf[:, 10:20] = np.nan
    r_alias = np.frombuffer(r_buf.data, dtype=np.float64).reshape(r_buf.shape)

    with pytest.raises(ValueError):
        gf.reduced_gaussian_poisson_fill_uv(r_buf[0], r_buf[0], pl, r_colat, masks=r_mask)
    with pytest.raises(ValueError):
        gf.reduced_gaussian_poisson_fill_uv(r_buf[:2], r_buf[1:], pl, r_colat, masks=r_mask)
    with pytest.raises(ValueError):
        gf.reduced_gaussian_poisson_fill_uv(r_buf[0], r_alias[0], pl, r_colat, masks=r_mask)

    r_plan = gf.ReducedPlan(pl, r_colat, r_mask)
    with pytest.raises(ValueError):
        r_plan.fill_uv(r_buf[0], r_buf[0])
    with pytest.raises(ValueError):
        r_plan.fill_uv(r_buf[:2], r_buf[1:])
    with pytest.raises(ValueError):
        r_plan.fill_uv(r_buf[0], r_alias[0])


def test_global_mean_init_mode_batches_and_edge_cases():
    nlat, nlon, nt = 16, 32, 6
    colat = np.linspace(0.1, np.pi - 0.1, nlat, dtype=np.float64)
    lon = np.linspace(0.0, 2.0 * np.pi, nlon, endpoint=False, dtype=np.float64)
    mask = _make_mask_2d(nlat, nlon, polar_cap=True, continent_gap=True, seed=91)
    base = np.stack(
        [_synthetic_spherical_field(colat, nlon, scale=5.0 + k, offset=200.0 + 15.0 * k) for k in range(nt)]
    )
    base[:, mask != 0] = np.nan

    # 1. Poisson C-order batch matches per-slice constant(global_mean) bit-for-bit
    p_batch = base.copy()
    ni_b, rm_b = gf.poisson_fill_corder(
        p_batch, masks=mask, relaxc=0.6, tolerance=1e-6, itermax=100, cyclic=True, init_mode="global_mean"
    )
    for k in range(nt):
        mean_k = float(np.mean(base[k][mask == 0], dtype=np.float64))
        ref_k = base[k : k + 1].copy()
        ni_k, rm_k = gf.poisson_fill_corder(
            ref_k,
            masks=mask,
            relaxc=0.6,
            tolerance=1e-6,
            itermax=100,
            cyclic=True,
            init_mode="constant",
            initial_value=mean_k,
        )
        assert int(ni_b[k]) == int(ni_k[0])
        assert float(rm_b[k]) == pytest.approx(float(rm_k[0]), rel=0.0, abs=1e-12)
        assert np.allclose(p_batch[k], ref_k[0], rtol=0.0, atol=1e-12)
        single_k = base[k : k + 1].copy()
        gf.poisson_fill_corder(
            single_k,
            masks=mask,
            relaxc=0.6,
            tolerance=1e-6,
            itermax=100,
            cyclic=True,
            init_mode="global_mean",
        )
        assert np.array_equal(p_batch[k], single_k[0])

    # 2. Spherical PDE batch & SphericalPlan match per-slice constant(global_mean)
    s_batch = base.copy()
    s_infos = gf.spherical_poisson_fill(
        s_batch, colat, masks=mask, init_mode="global_mean", method="harmonic", tol=1e-7, return_info=True
    )
    s_plan = gf.SphericalPlan(colat, mask)
    sp_batch = base.copy()
    sp_infos = s_plan.fill(sp_batch, init_mode="global_mean", method="harmonic", tol=1e-7, return_info=True)
    assert np.array_equal(s_batch, sp_batch)
    assert len(s_infos) == nt and len(sp_infos) == nt
    for k in range(nt):
        single_k = base[k : k + 1].copy()
        s_plan.fill(single_k, init_mode="global_mean", method="harmonic", tol=1e-7, return_info=True)
        assert np.array_equal(s_batch[k], single_k[0])
        mean_k = float(np.mean(base[k][mask == 0], dtype=np.float64))
        ref_k = base[k : k + 1].copy()
        s_plan.fill(
            ref_k, init_mode="constant", initial_value=mean_k, method="harmonic", tol=1e-7, return_info=True
        )
        assert np.allclose(s_batch[k], ref_k[0], rtol=0.0, atol=1e-6)

    # 3. Spherical vector UV & float32 batch
    u_b = base.astype(np.float32)
    v_b = (0.5 * base + 3.0).astype(np.float32)
    gf.spherical_poisson_fill_uv(u_b, v_b, colat, lon, masks=mask, init_mode="global_mean", method="harmonic")
    assert np.isfinite(u_b).all() and np.isfinite(v_b).all()

    # 4. Reduced Gaussian batch & ReducedPlan
    pl = _make_o_style_pl(8, start=12, step=4)
    r_colat, _, _ = _reduced_coords(pl)
    npoints = int(pl.sum())
    r_mask = np.zeros(npoints, dtype=np.int32)
    r_mask[npoints // 4 : npoints // 2] = 1
    r_base = np.stack(
        [np.linspace(100.0 + 10.0 * k, 150.0 + 10.0 * k, npoints, dtype=np.float64) for k in range(nt)]
    )
    r_base[:, r_mask != 0] = np.nan
    r_batch = r_base.copy()
    gf.reduced_gaussian_poisson_fill(
        r_batch, pl, r_colat, masks=r_mask, init_mode="global_mean", method="harmonic", tol=1e-7
    )
    r_plan = gf.ReducedPlan(pl, r_colat, r_mask)
    rp_batch = r_base.copy()
    r_plan.fill(rp_batch, init_mode="global_mean", method="harmonic", tol=1e-7)
    assert np.array_equal(r_batch, rp_batch)
    for k in range(nt):
        single_k = r_base[k : k + 1].copy()
        r_plan.fill(single_k, init_mode="global_mean", method="harmonic", tol=1e-7)
        assert np.array_equal(r_batch[k], single_k[0])
        mean_k = float(np.mean(r_base[k][r_mask == 0], dtype=np.float64))
        ref_k = r_base[k : k + 1].copy()
        r_plan.fill(ref_k, init_mode="constant", initial_value=mean_k, method="harmonic", tol=1e-7)
        assert np.allclose(r_batch[k], ref_k[0], rtol=0.0, atol=1e-12)

    # 5. All-masked slice fills with 0.0; unknown init_mode error lists 'global_mean'
    all_mask = np.ones((nlat, nlon), dtype=np.int32)
    am = np.full((2, nlat, nlon), np.nan, dtype=np.float64)
    gf.poisson_fill_corder(am, masks=all_mask, init_mode="global_mean")
    assert np.array_equal(am, np.zeros_like(am))
    with pytest.raises(ValueError, match="global_mean"):
        gf.poisson_fill_corder(np.zeros((1, 3, 3), dtype=np.float64), init_mode="not_a_mode")
