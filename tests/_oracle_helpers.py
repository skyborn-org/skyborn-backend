"""Shared v0.1.0 Fortran/Cython oracle loader and sample data builders for tests."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest


def find_legacy_so(rel_glob: str) -> Path | None:
    """Locate pre-migration v0.1.0 extension in installed site-packages, if present."""
    oracle_lib = os.environ.get("SKYBORN_LEGACY_ORACLE_LIB", "").strip()
    if not oracle_lib:
        return None
    base = Path(oracle_lib)
    if not base.is_dir():
        return None
    matches = sorted(base.glob(f"python*/site-packages/skybornbackend/{rel_glob}"))
    if matches:
        return matches[0]
    direct = sorted(base.glob(rel_glob))
    return direct[0] if direct else None


def load_oracle(rel_glob: str):
    """Import a v0.1.0 compiled oracle extension or skip when running in CI."""
    so_path = find_legacy_so(rel_glob)
    if so_path is None:
        pytest.skip(f"Legacy oracle '{rel_glob}' not installed locally (CI environment)")
    init_name = so_path.name.split(".", 1)[0]
    spec = importlib.util.spec_from_file_location(init_name, str(so_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sample_gridfill_case(
    seed: int,
    nlat: int = 24,
    nlon: int = 48,
    ngrid: int = 3,
    include_full_masked_row: bool = True,
):
    """Build synthetic lat-lon grids with missing masks for gridfill tests."""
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


def sample_hybrid_profile(nlev: int = 12, ncol: int = 6, seed: int = 123):
    """Construct smooth ECMWF-like hybrid interface coefficients and profiles."""
    rng = np.random.default_rng(seed)
    eta_i = np.linspace(0.0, 1.0, nlev + 1)
    hybi = np.where(eta_i > 0.2, (np.maximum(eta_i - 0.2, 0.0) / 0.8) ** 1.6, 0.0)
    hybi[0] = 0.0
    hybi[-1] = 1.0
    p0 = 100000.0
    hyai = (eta_i - hybi) * p0
    hyam = 0.5 * (hyai[:-1] + hyai[1:])
    hybm = 0.5 * (hybi[:-1] + hybi[1:])

    psfc = 96000.0 + 6000.0 * rng.random(ncol)
    phis = 2000.0 * rng.random(ncol)
    lev_idx = np.linspace(0.0, 1.0, nlev)[:, None]
    temp = np.asfortranarray(210.0 + 75.0 * lev_idx + 3.0 * rng.standard_normal((nlev, ncol)))
    q = np.asfortranarray(np.clip(0.012 * (lev_idx**2) + 0.001 * rng.random((nlev, ncol)), 1e-6, 0.03))
    tbot = temp[-1, :].copy()
    return {
        "p0": 1.0,  # hyai/hyam already in Pa
        "hyai": hyai,
        "hybi": hybi,
        "hyam": hyam,
        "hybm": hybm,
        "psfc": psfc,
        "phis": phis,
        "temp": temp,
        "q": q,
        "tbot": tbot,
    }


def sample_curvilinear_grid(nlat: int = 10, nlon: int = 12):
    """Build a smooth 2D curvilinear lat/lon grid and test field."""
    j = np.linspace(0.0, 1.0, nlat)[:, None]
    i = np.linspace(0.0, 1.0, nlon)[None, :]
    lat2d = 20.0 + 25.0 * j + 1.5 * np.sin(np.pi * i)
    lon2d = 100.0 + 30.0 * i + 1.5 * np.sin(np.pi * j)
    field = np.sin(np.deg2rad(lat2d)) * 10.0 + np.cos(np.deg2rad(lon2d)) * 5.0
    return lat2d, lon2d, field


def sample_sounding_1d():
    """Return a sample 1D atmospheric sounding (pressure, temperature, dewpoint)."""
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


def sample_sounding_3d(nlat: int = 3, nlon: int = 4, order: str = "F"):
    """Return a 3D gridded atmospheric sounding in the requested memory order."""
    p1, t1, td1 = sample_sounding_1d()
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


def sample_gpi_inputs(nt: int = 2, nlat: int = 3, nlon: int = 4, order: str = "F"):
    """Return 3D and 4D tropical cyclone potential intensity test inputs."""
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
