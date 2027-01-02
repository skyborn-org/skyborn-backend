"""Thread-safe and async-task-safe Rayon worker pool controls.

Matches ``scipy.fft.get_workers`` / ``scipy.fft.set_workers`` semantics:
- Positive integers specify the exact number of Rayon worker threads (clamped
  internally by the Rust thread-pool cache to the logical CPU count).
- Negative integers count backwards from the CPU core count (``-1`` means all
  available cores, ``-2`` means all but one, etc.).
- ``0`` and out-of-range negative integers raise ``ValueError``.
- ``None`` on transform ``workers=`` arguments inherits the active context
  default (the global Rayon pool when no ``set_workers`` scope is active).
"""

from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar, Token
import operator
import os
import threading
from types import TracebackType

_WORKERS_VAR: ContextVar[int | None] = ContextVar("skyborn_workers", default=None)

_HOOK_LOCK = threading.Lock()
_ACTIVE_SCOPES = 0
_SCOPE_HOOKS: list[tuple[Callable[[], None], Callable[[], None]]] = []


def _register_worker_scope_hooks(
    on_enter: Callable[[], None],
    on_exit: Callable[[], None],
) -> None:
    """Register native extension enter/exit hooks and sync with any active scopes."""
    with _HOOK_LOCK:
        pair = (on_enter, on_exit)
        if pair in _SCOPE_HOOKS:
            return
        _SCOPE_HOOKS.append(pair)
        for _ in range(_ACTIVE_SCOPES):
            on_enter()


def _notify_enter() -> None:
    global _ACTIVE_SCOPES
    with _HOOK_LOCK:
        _ACTIVE_SCOPES += 1
        hooks = tuple(_SCOPE_HOOKS)
    for on_enter, _ in hooks:
        on_enter()


def _notify_exit() -> None:
    global _ACTIVE_SCOPES
    with _HOOK_LOCK:
        _ACTIVE_SCOPES = max(0, _ACTIVE_SCOPES - 1)
        hooks = tuple(_SCOPE_HOOKS)
    for _, on_exit in hooks:
        on_exit()


def _cpu_count() -> int:
    return max(1, os.cpu_count() or 1)


def _default_workers() -> int:
    try:
        from ._backend_rs import _default_rayon_threads

        return max(1, int(_default_rayon_threads()))
    except (ImportError, AttributeError):  # pragma: no cover
        return _cpu_count()


def canonicalize_workers(workers: int) -> int:
    """Validate and canonicalize a SciPy-style ``workers`` integer."""
    if isinstance(workers, bool):
        raise TypeError("workers must be an integer, not bool")
    try:
        val = operator.index(workers)
    except TypeError as exc:
        raise TypeError(
            f"workers must be an integer, got {type(workers).__name__}"
        ) from exc

    if val == 0:
        raise ValueError("workers must not be zero")
    if val < 0:
        cpus = _cpu_count()
        resolved = val + cpus + 1
        if resolved <= 0:
            raise ValueError(
                f"workers value out of range; got {val}, must not be less than {-cpus}"
            )
        return resolved
    return val


def get_workers() -> int:
    """Return the active Rayon worker count for the current thread/task."""
    active = _WORKERS_VAR.get()
    if active is None:
        return _default_workers()
    return active


class set_workers:
    """Context manager to bound Rayon worker threads in the current thread/task.

    Parameters
    ----------
    workers : int
        Number of worker threads to use within this ``with`` block. Negative
        values count from the CPU core count (``-1`` uses all cores). ``0``
        and out-of-range negative values raise ``ValueError``.
    """

    def __init__(self, workers: int) -> None:
        self._workers = canonicalize_workers(workers)
        self._tokens: list[Token[int | None]] = []

    def __enter__(self) -> int:
        token = _WORKERS_VAR.set(self._workers)
        self._tokens.append(token)
        _notify_enter()
        return self._workers

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        if self._tokens:
            token = self._tokens.pop()
            try:
                _WORKERS_VAR.reset(token)
            finally:
                _notify_exit()


def _init_backend_hooks() -> None:
    try:
        from ._backend_rs import _enter_worker_scope, _exit_worker_scope

        _register_worker_scope_hooks(_enter_worker_scope, _exit_worker_scope)
    except (ImportError, AttributeError):  # pragma: no cover
        pass


_init_backend_hooks()

__all__ = [
    "canonicalize_workers",
    "get_workers",
    "set_workers",
]
