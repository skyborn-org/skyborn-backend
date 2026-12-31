"""Compiled Pure-Rust acceleration kernels for Skyborn."""

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version

try:
    from ._backend_rs import __version__
except ImportError:  # pragma: no cover
    try:
        __version__ = _pkg_version("skyborn-backend")
    except PackageNotFoundError:
        __version__ = "0.0.0+unknown"

from ._workers import get_workers, set_workers

__all__ = ["__version__", "get_workers", "set_workers"]
