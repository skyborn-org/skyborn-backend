"""Tests for pickle serialization, GIL release, and scoped Rayon worker pools."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import os
import pickle
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

import skybornbackend
from skybornbackend import get_workers, set_workers
from skybornbackend._backend_rs import _active_rayon_threads, _default_rayon_threads
from skybornbackend._backend_rs import gridfill as gf_rs
from skybornbackend._backend_rs import lanczos as lanczos_rs


def _make_spherical_inputs(nlat: int = 18, nlon: int = 36):
    colat = np.linspace(0.05, np.pi - 0.05, nlat, dtype=np.float64)
    mask = np.zeros((nlat, nlon), dtype=np.int32)
    mask[5:10, 10:18] = 1
    lat_grid = np.cos(colat)[:, None]
    lon_grid = np.sin(np.linspace(0.0, 2.0 * np.pi, nlon, endpoint=False))[None, :]
    field = (lat_grid + 0.5 * lon_grid).astype(np.float64)
    field[mask != 0] = np.nan
    return colat, mask, field


def _make_reduced_inputs(nlat: int = 16):
    half = nlat // 2
    pl_half = np.array([20 + 4 * i for i in range(half)], dtype=np.int64)
    pl = np.concatenate([pl_half, pl_half[::-1]])
    npoints = int(pl.sum())
    colat = np.linspace(0.05, np.pi - 0.05, nlat, dtype=np.float64)
    mask = np.zeros(npoints, dtype=np.int32)
    mask[npoints // 4 : npoints // 4 + 25] = 1
    field = np.sin(np.linspace(0.0, 4.0 * np.pi, npoints, dtype=np.float64))
    field[mask != 0] = np.nan
    return pl, colat, mask, field


@pytest.mark.parametrize("protocol", [4, 5])
def test_spherical_plan_pickle_roundtrip(protocol: int) -> None:
    colat, mask, field = _make_spherical_inputs()
    plan = gf_rs.SphericalPlan(colat, mask)

    payload = pickle.dumps(plan, protocol=protocol)
    restored = pickle.loads(payload)

    assert restored.nlat == plan.nlat
    assert restored.nlon == plan.nlon
    assert restored.gap_radius == plan.gap_radius
    assert restored.n_missing == plan.n_missing

    out_orig = field.copy()
    out_rest = field.copy()
    plan.fill(out_orig, method="harmonic")
    restored.fill(out_rest, method="harmonic")
    np.testing.assert_allclose(out_rest, out_orig, rtol=0.0, atol=1e-13)


@pytest.mark.parametrize("protocol", [4, 5])
def test_reduced_plan_pickle_roundtrip(protocol: int) -> None:
    pl, colat, mask, field = _make_reduced_inputs()
    plan = gf_rs.ReducedPlan(pl, colat, mask)

    payload = pickle.dumps(plan, protocol=protocol)
    restored = pickle.loads(payload)

    assert restored.nlat == plan.nlat
    assert restored.npoints == plan.npoints
    assert restored.gap_radius == plan.gap_radius
    assert restored.n_missing == plan.n_missing

    out_orig = field.copy()
    out_rest = field.copy()
    plan.fill(out_orig, method="harmonic")
    restored.fill(out_rest, method="harmonic")
    np.testing.assert_allclose(out_rest, out_orig, rtol=0.0, atol=1e-13)


def test_plans_unpickle_in_fresh_subprocess() -> None:
    colat, mask, _ = _make_spherical_inputs()
    pl, r_colat, r_mask, _ = _make_reduced_inputs()
    s_bytes = pickle.dumps(gf_rs.SphericalPlan(colat, mask), protocol=5)
    r_bytes = pickle.dumps(gf_rs.ReducedPlan(pl, r_colat, r_mask), protocol=5)

    code = (
        "import pickle, sys; "
        "s, r = pickle.loads(sys.stdin.buffer.read()); "
        "assert s.nlat == 18 and s.nlon == 36; "
        "assert r.nlat == 16 and r.n_missing == 25"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        input=pickle.dumps((pickle.loads(s_bytes), pickle.loads(r_bytes)), protocol=5),
        check=True,
        capture_output=True,
    )
    assert proc.returncode == 0


def test_plan_constructors_release_gil() -> None:
    # Large enough masks so plan construction takes measurable time while a Python heartbeat runs.
    nlat, nlon = 180, 360
    colat = np.linspace(0.01, np.pi - 0.01, nlat, dtype=np.float64)
    mask = np.zeros((nlat, nlon), dtype=np.int32)
    mask[30:150, 60:300] = 1

    half = 120
    pl_half = np.array([20 + 4 * i for i in range(half)], dtype=np.int64)
    pl = np.concatenate([pl_half, pl_half[::-1]])
    r_colat = np.linspace(0.01, np.pi - 0.01, pl.size, dtype=np.float64)
    r_mask = np.zeros(int(pl.sum()), dtype=np.int32)
    r_mask[::3] = 1

    def _run_with_heartbeat(build_fn) -> int:
        stop = threading.Event()
        ticks = 0

        def heartbeat() -> None:
            nonlocal ticks
            while not stop.is_set():
                ticks += 1
                time.sleep(0.0005)

        t = threading.Thread(target=heartbeat)
        t.start()
        try:
            for _ in range(3):
                build_fn()
        finally:
            stop.set()
            t.join()
        return ticks

    sph_ticks = _run_with_heartbeat(lambda: gf_rs.SphericalPlan(colat, mask))
    red_ticks = _run_with_heartbeat(lambda: gf_rs.ReducedPlan(pl, r_colat, r_mask))
    assert sph_ticks > 0
    assert red_ticks > 0


def test_set_workers_basic_and_validation() -> None:
    default_n = get_workers()
    assert default_n == _default_rayon_threads()
    assert _active_rayon_threads() == default_n

    with set_workers(1) as w1:
        assert w1 == 1
        assert get_workers() == 1
        assert _active_rayon_threads() == 1

        with set_workers(2) as w2:
            assert w2 == 2
            assert get_workers() == 2
            expected_rayon = min(2, max(os.cpu_count() or 1, default_n))
            assert _active_rayon_threads() == expected_rayon

        assert get_workers() == 1
        assert _active_rayon_threads() == 1

    assert get_workers() == default_n
    assert _active_rayon_threads() == default_n

    # Negative workers follow SciPy semantics: -1 == all CPUs.
    cpus = max(1, os.cpu_count() or 1)
    with set_workers(-1) as w_all:
        assert w_all == cpus
        assert get_workers() == cpus

    with set_workers(-cpus) as w_one:
        assert w_one == 1
        assert get_workers() == 1
        assert _active_rayon_threads() == 1

    # Validation errors.
    with pytest.raises(ValueError):
        set_workers(0)
    with pytest.raises(ValueError):
        set_workers(-(cpus + 1))
    with pytest.raises(TypeError):
        set_workers(True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        set_workers(1.5)  # type: ignore[arg-type]

    # Exception inside context restores previous state cleanly.
    with pytest.raises(RuntimeError):
        with set_workers(1):
            assert _active_rayon_threads() == 1
            raise RuntimeError("boom")
    assert get_workers() == default_n
    assert _active_rayon_threads() == default_n


def test_set_workers_kernels_and_concurrency_isolation() -> None:
    # Real backend kernels execute cleanly under scoped workers with identical results.
    data = np.sin(np.linspace(0.0, 20.0, 64 * 64, dtype=np.float64)).reshape(64, 64)
    weights = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float64)
    ref = lanczos_rs.apply_filter_2d(data, weights, weights)

    with set_workers(1):
        res1 = lanczos_rs.apply_filter_2d(data, weights, weights)
        assert _active_rayon_threads() == 1
    with set_workers(2):
        res2 = lanczos_rs.apply_filter_2d(data, weights, weights)
        assert _active_rayon_threads() == min(2, max(os.cpu_count() or 1, _default_rayon_threads()))

    np.testing.assert_allclose(res1, ref, rtol=0.0, atol=1e-13)
    np.testing.assert_allclose(res2, ref, rtol=0.0, atol=1e-13)

    # Thread isolation: concurrent threads maintain independent ContextVars.
    def worker_fn(n: int) -> tuple[int, int]:
        with set_workers(n):
            time.sleep(0.01)
            return get_workers(), _active_rayon_threads()

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(worker_fn, 1)
        f2 = pool.submit(worker_fn, 2)
        g1, r1 = f1.result()
        g2, r2 = f2.result()

    assert g1 == 1 and r1 == 1
    assert g2 == 2 and r2 == min(2, max(os.cpu_count() or 1, _default_rayon_threads()))
    assert get_workers() == _default_rayon_threads()

    # Async task isolation: concurrent asyncio tasks maintain independent ContextVars.
    async def run_async_check() -> tuple[tuple[int, int], tuple[int, int]]:
        async def task_fn(n: int) -> tuple[int, int]:
            with set_workers(n):
                await asyncio.sleep(0.01)
                return get_workers(), _active_rayon_threads()

        return await asyncio.gather(task_fn(1), task_fn(2))

    (ag1, ar1), (ag2, ar2) = asyncio.run(run_async_check())
    assert ag1 == 1 and ar1 == 1
    assert ag2 == 2 and ar2 == min(2, max(os.cpu_count() or 1, _default_rayon_threads()))
    assert skybornbackend.get_workers() == _default_rayon_threads()
