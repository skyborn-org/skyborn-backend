"""Pure-Rust backend compiled via ``_backend_rs`` for interpolation and regridding."""

from __future__ import annotations

from skybornbackend._backend_rs.regrid import (
    bilinear_regrid,
    bilinear_regrid_nd,
    conservative_latitude_weights,
    conservative_longitude_weights,
    conservative_regrid,
    nearest_neighbor_indices,
    nearest_regrid_apply,
)

SUPPORTS_EXTENDED_REGRID = True

__all__ = [
    "SUPPORTS_EXTENDED_REGRID",
    "conservative_latitude_weights",
    "conservative_longitude_weights",
    "conservative_regrid",
    "bilinear_regrid",
    "bilinear_regrid_nd",
    "nearest_neighbor_indices",
    "nearest_regrid_apply",
]
