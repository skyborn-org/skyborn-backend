"""Pure-Rust backend compiled via ``_backend_rs`` for ``rcm2points``."""

from __future__ import annotations

from skybornbackend._backend_rs.rcm import drcm2points

__all__ = ["drcm2points"]
