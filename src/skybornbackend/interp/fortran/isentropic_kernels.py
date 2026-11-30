"""Pure-Rust backend compiled via ``_backend_rs`` for isentropic interpolation."""

from __future__ import annotations

from skybornbackend._backend_rs.isentropic import (
    dinterp_to_isentropic_corder_into,
    interp_to_isentropic_nd,
)

__all__ = [
    "dinterp_to_isentropic_corder_into",
    "interp_to_isentropic_nd",
]
