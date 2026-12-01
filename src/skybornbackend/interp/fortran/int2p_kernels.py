"""Pure-Rust backend compiled via ``_backend_rs`` for pressure-coordinate interpolation."""

from __future__ import annotations

from skybornbackend._backend_rs.int2p import (
    dinterp_pressure_1d,
    interp_pressure_nd,
)

__all__ = [
    "dinterp_pressure_1d",
    "interp_pressure_nd",
]
