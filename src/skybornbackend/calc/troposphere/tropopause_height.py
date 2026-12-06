"""Pure-Rust backend compiled via ``_backend_rs`` for WMO tropopause height calculations."""

from __future__ import annotations

from skybornbackend._backend_rs.troposphere import (
    tropopause_grid_2d,
    tropopause_grid_3d,
    tropopause_grid_4d,
    tropopause_grid_c_order,
    tropopause_profile_1d,
)

__all__ = [
    "tropopause_grid_2d",
    "tropopause_grid_3d",
    "tropopause_grid_4d",
    "tropopause_grid_c_order",
    "tropopause_profile_1d",
]
