"""Pure-Rust backend compiled via ``_backend_rs`` for ``triple2grid``."""

from __future__ import annotations

from skybornbackend._backend_rs.triple import triple2grid1, triple2grid1_batch

__all__ = ["triple2grid1", "triple2grid1_batch"]
