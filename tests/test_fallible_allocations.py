"""Regression tests verifying PyO3 array copies and buffers fail with MemoryError/OverflowError.

Zero-stride broadcast NumPy arrays occupy tiny memory in Python while presenting huge logical
shapes. These tests ensure ``skybornbackend._backend_rs`` routes shape products and owned
buffer allocations through checked arithmetic and fallible Rust allocations instead of aborting
the host Python process with ``SIGABRT``.
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from skybornbackend._backend_rs import (
    causality,
    gridfill,
    int2p,
    isentropic,
    lanczos,
    mann_kendall,
    regrid,
    vinth2p,
)

ALLOC_ERRORS = (MemoryError, OverflowError)


def _broadcast_1d(length: int = 10**12, dtype: np.dtype[np.floating] | type = np.float64) -> np.ndarray:
    return np.broadcast_to(np.zeros((1,), dtype=dtype), (length,))


def _broadcast_2d(
    rows: int = 10**6,
    cols: int = 10**6,
    dtype: np.dtype[np.floating] | type = np.float64,
) -> np.ndarray:
    return np.broadcast_to(np.zeros((1, 1), dtype=dtype), (rows, cols))


def _broadcast_3d(
    d0: int = 10**4,
    d1: int = 10**4,
    d2: int = 10**4,
    dtype: np.dtype[np.floating] | type = np.float64,
) -> np.ndarray:
    return np.broadcast_to(np.zeros((1, 1, 1), dtype=dtype), (d0, d1, d2))


def test_acceptance_broadcast_arrays_no_sigabrt_subprocess() -> None:
    """Run the acceptance reproduction in an isolated subprocess to prove zero SIGABRT."""
    script = """
import numpy as np
from skybornbackend._backend_rs import lanczos, regrid

x = np.broadcast_to(np.zeros((1,), dtype=np.float64), (10**12,))
try:
    regrid.conservative_latitude_weights(x, x)
except (MemoryError, OverflowError):
    pass
else:
    raise AssertionError("conservative_latitude_weights did not raise MemoryError/OverflowError")

data = np.broadcast_to(np.zeros((1, 1), dtype=np.float64), (10**6, 10**6))
w = np.ones((3,), dtype=np.float64)
try:
    lanczos.apply_filter_2d(data, w, w)
except (MemoryError, OverflowError):
    pass
else:
    raise AssertionError("apply_filter_2d did not raise MemoryError/OverflowError")
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"returncode={proc.returncode}, stderr={proc.stderr!r}"


def test_regrid_broadcast_raises_alloc_error() -> None:
    x = _broadcast_1d()
    with pytest.raises(ALLOC_ERRORS):
        regrid.conservative_latitude_weights(x, x)
    with pytest.raises(ALLOC_ERRORS):
        regrid.conservative_longitude_weights(x, x)

    field = _broadcast_2d()
    src_lon = np.linspace(0.0, 360.0, 4, endpoint=False)
    src_lat = np.linspace(-60.0, 60.0, 4)
    w = np.ones((2, 10**6), dtype=np.float64)
    # 2D broadcast field with huge logical dimensions for conservative_regrid
    w_bcast = _broadcast_2d(2, 10**6)
    with pytest.raises(ALLOC_ERRORS):
        regrid.conservative_regrid(field, w_bcast, w_bcast)

    # 3D broadcast field with matching small spatial dimensions for bilinear_regrid_nd
    field_3d = np.broadcast_to(np.zeros((1, 4, 4), dtype=np.float64), (10**11, 4, 4))
    with pytest.raises(ALLOC_ERRORS):
        regrid.bilinear_regrid_nd(field_3d, src_lon, src_lat, src_lon, src_lat)
    del w


def test_lanczos_broadcast_raises_alloc_error() -> None:
    w = np.ones((3,), dtype=np.float64)
    with pytest.raises(ALLOC_ERRORS):
        lanczos.apply_filter_1d(_broadcast_1d(), w)
    with pytest.raises(ALLOC_ERRORS):
        lanczos.apply_filter_1d_periodic(_broadcast_1d(), w)
    with pytest.raises(ALLOC_ERRORS):
        lanczos.apply_filter_1d_batch(_broadcast_2d(), w)
    with pytest.raises(ALLOC_ERRORS):
        lanczos.apply_filter_1d_batch_skipna(_broadcast_2d(), w)
    with pytest.raises(ALLOC_ERRORS):
        lanczos.apply_filter_2d(_broadcast_2d(), w, w)
    with pytest.raises(ALLOC_ERRORS):
        lanczos.apply_filter_3d(_broadcast_3d(), w, w, w)


def test_causality_broadcast_raises_alloc_error() -> None:
    x1 = _broadcast_1d()
    with pytest.raises(ALLOC_ERRORS):
        causality.liang_single(x1, x1, 1)

    x2 = _broadcast_2d()
    with pytest.raises(ALLOC_ERRORS):
        causality.liang_batch(x2, x2, 1)
    with pytest.raises(ALLOC_ERRORS):
        causality.ar1_filter_batch(x2, 0.5, 10)


def test_mann_kendall_broadcast_raises_alloc_error() -> None:
    x2 = _broadcast_2d()
    with pytest.raises(ALLOC_ERRORS):
        mann_kendall.mk_score_var_batch(x2, 0)
    with pytest.raises(ALLOC_ERRORS):
        mann_kendall.sen_slope_batch(x2)


def test_int2p_broadcast_raises_alloc_error() -> None:
    x1 = _broadcast_1d()
    pout = np.array([500.0], dtype=np.float64)
    with pytest.raises(ALLOC_ERRORS):
        int2p.dinterp_pressure_1d(x1, x1, pout, 1, -999.0)

    pin = np.array([1000.0, 500.0], dtype=np.float64)
    xin = np.broadcast_to(np.zeros((2, 1), dtype=np.float64), (2, 10**12))
    with pytest.raises(ALLOC_ERRORS):
        int2p.interp_pressure_nd(pin, xin, pout, lev_axis=0)


def test_isentropic_broadcast_raises_alloc_error() -> None:
    pres = np.array([100000.0, 50000.0], dtype=np.float64)
    data = np.broadcast_to(np.zeros((2, 1), dtype=np.float64), (2, 10**12))
    theta = np.array([300.0], dtype=np.float64)
    with pytest.raises(ALLOC_ERRORS):
        isentropic.interp_to_isentropic_nd(data, data, pres, theta, lev_axis=0)


def test_vinth2p_broadcast_raises_alloc_error() -> None:
    hyai = np.array([0.0, 0.5, 1.0], dtype=np.float64)
    hybi = np.array([0.0, 0.5, 1.0], dtype=np.float64)
    ps = _broadcast_2d()
    with pytest.raises(ALLOC_ERRORS):
        vinth2p.delta_pressure_hybrid_nd(ps, hyai, hybi, p0=100000.0, lev_axis=0)

    dati = np.broadcast_to(np.zeros((2, 1), dtype=np.float64), (2, 10**12))
    hbcofa = np.array([0.1, 0.5], dtype=np.float64)
    hbcofb = np.array([0.1, 0.5], dtype=np.float64)
    plevo = np.array([500.0], dtype=np.float64)
    psfc = _broadcast_1d()
    with pytest.raises(ALLOC_ERRORS):
        vinth2p.dvinth2p_nodes_pa(dati, hbcofa, hbcofb, 1000.0, plevo, 1, psfc, -999.0, 0)


def test_gridfill_broadcast_raises_alloc_error() -> None:
    # Writable zero-stride 3D view exercises non-contiguous packing in poisson_fill_grids.
    base_g = np.zeros((1,), dtype=np.float64)
    base_m = np.zeros((1,), dtype=np.int32)
    strided_g = np.lib.stride_tricks.as_strided(
        base_g, shape=(10**4, 10**4, 10**4), strides=(0, 0, 0), writeable=True
    )
    strided_m = np.lib.stride_tricks.as_strided(
        base_m, shape=(10**4, 10**4, 10**4), strides=(0, 0, 0), writeable=False
    )
    with pytest.raises(ALLOC_ERRORS):
        gridfill.poisson_fill_grids(strided_g, strided_m, 0.6, 1e-4, 10, 1, 0, 0, 0.0)

    # Zero-stride 1D colatitude exercises borrow_1d_slice in spherical_poisson_fill.
    small_g = np.zeros((4, 4), dtype=np.float64)
    with pytest.raises(ALLOC_ERRORS):
        gridfill.spherical_poisson_fill(small_g, _broadcast_1d())


def test_overflow_shape_product_raises_overflow_error() -> None:
    """Dimension products exceeding usize::MAX raise OverflowError rather than wrapping."""
    empty = np.zeros((1,), dtype=np.float64)
    out = np.zeros((1,), dtype=np.float64)
    with pytest.raises(OverflowError):
        isentropic.dinterp_to_isentropic_corder_into(
            empty,
            empty,
            empty,
            empty,
            out,
            100000.0,
            0.2854,
            -999.0,
            0,
            2**32,
            2**32,
            2,
        )
