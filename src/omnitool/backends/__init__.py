"""Execution backends and their registry (Phase 0 spec §5, Phase 1 spec §5, ADRs 0004, 0005).

The registry is keyed by ``(backend, method)``. :func:`available` lists the
backends that implement a method in this checkout; the test fixtures and the
public API consult it, so an unimplemented pair is neither parametrised nor
silently accepted. ``KNOWN`` is the full set of backend names the spec
reserves and ``METHODS`` the full set of methods, implemented or not.

A backend entry point solves **one chunk** of members (Phase 1 spec §4.3,
ADR 0014) and returns a :class:`ChunkResult`; the host loop over chunks, the
launch order and the write-back to the caller's indices live in
:mod:`omnitool.api`.
"""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module
from typing import NamedTuple

import numpy as np

__all__ = ["KNOWN", "METHODS", "ChunkResult", "available", "get", "get_group_sums"]

KNOWN: tuple[str, ...] = ("cpu", "cuda")
"""Backend names the spec reserves. ``cudasim`` is deferred by ADR 0005."""

METHODS: tuple[str, ...] = ("dopri5", "rodas5p")
"""Integration methods the specs define."""

# (backend, method) -> (module, attribute) of the chunk entry point.
_ENTRY_POINTS: dict[tuple[str, str], tuple[str, str]] = {
    ("cpu", "dopri5"): ("omnitool.backends.cpu", "solve_batch_cpu"),
    ("cpu", "rodas5p"): ("omnitool.backends.cpu", "solve_rodas5p_cpu"),
    ("cuda", "dopri5"): ("omnitool.backends.cuda", "solve_batch_cuda"),
    # Registered ahead of its driver loop (Phase 1 spec §11, step 6): the entry point
    # raises NotImplementedError, and the registration is what runs the Rodas5P tests
    # on cuda, where those that need solve_batch fail until the driver exists.
    ("cuda", "rodas5p"): ("omnitool.backends.cuda_rodas5p", "solve_rodas5p_cuda"),
}

# backend -> (module, attribute) of the group-sum function (Phase 1 spec §4.4, ADR 0012).
_GROUP_SUMS: dict[str, tuple[str, str]] = {
    "cpu": ("omnitool.backends.cpu", "group_sums_cpu"),
}


class ChunkResult(NamedTuple):
    """What a backend entry point returns for one chunk of ``n`` members (internal).

    Arrays are in the chunk's own member order; :func:`omnitool.solve_batch`
    writes them back to the caller's indices.
    """

    y: np.ndarray | None
    """``(n, n_save, n_state)``, or ``None`` when the state is not saved."""
    obs: np.ndarray | None
    """``(n, n_save, n_obs)``, or ``None`` without observables."""
    status: np.ndarray
    """``(n,)`` int32."""
    n_accepted: np.ndarray
    """``(n,)`` int32."""
    n_rejected: np.ndarray
    """``(n,)`` int32."""
    n_fev: np.ndarray
    """``(n,)`` int32."""
    h_last: np.ndarray
    """``(n,)`` real."""
    n_lu: np.ndarray
    """``(n,)`` int32; zero for DOPRI5."""
    n_solve: np.ndarray
    """``(n,)`` int32; zero for DOPRI5."""
    seconds: float
    """Wall time of the chunk's launch: on ``cpu`` the member loop; on ``cuda``
    from just before the kernel launch to just after the stream synchronisation."""


def _check_names(name: str, method: str) -> None:
    if name not in KNOWN:
        raise ValueError(f"backend must be one of {KNOWN}, got {name!r}")
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")


def available(method: str = "dopri5") -> tuple[str, ...]:
    """Backends that implement ``method`` in this checkout, in ``KNOWN`` order.

    A backend is available when the pair is registered here; ``cuda``
    additionally requires CuPy and a device at call time, which the test
    fixtures check separately.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    return tuple(name for name in KNOWN if (name, method) in _ENTRY_POINTS)


def get(name: str, method: str = "dopri5") -> Callable[..., ChunkResult]:
    """Return the chunk entry point of ``method`` on backend ``name``, or raise.

    ``ValueError`` for a backend name outside :data:`KNOWN` or a method
    outside :data:`METHODS`; ``NotImplementedError`` for a known pair that is
    not implemented in this checkout.
    """
    _check_names(name, method)
    if (name, method) not in _ENTRY_POINTS:
        raise NotImplementedError(
            f"method {method!r} on backend {name!r} is not implemented yet; "
            f"backends implementing it: {available(method)}"
        )
    module, attr = _ENTRY_POINTS[(name, method)]
    return getattr(import_module(module), attr)


def get_group_sums(name: str) -> Callable[..., np.ndarray]:
    """Return the group-sum function of backend ``name``, or raise.

    The function is called as ``group_sums(obs, groups, weights, n_groups)``
    and returns ``(n_groups, n_save, n_obs)`` in the dtype of ``obs``.
    ``ValueError`` for an unknown backend; ``NotImplementedError`` when the
    backend has none in this checkout.
    """
    if name not in KNOWN:
        raise ValueError(f"backend must be one of {KNOWN}, got {name!r}")
    if name not in _GROUP_SUMS:
        raise NotImplementedError(f"group sums on backend {name!r} are not implemented yet")
    module, attr = _GROUP_SUMS[name]
    return getattr(import_module(module), attr)
