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

__all__ = [
    "KNOWN",
    "METHODS",
    "ChunkResult",
    "available",
    "available_group_sums",
    "get",
    "get_group_sums",
    "has_bounded_launches",
]

KNOWN: tuple[str, ...] = ("cpu", "cuda")
"""Backend names the spec reserves. ``cudasim`` is deferred by ADR 0005."""

METHODS: tuple[str, ...] = ("dopri5", "rodas5p")
"""Integration methods the specs define."""

# (backend, method) -> (module, attribute) of the chunk entry point.
_ENTRY_POINTS: dict[tuple[str, str], tuple[str, str]] = {
    ("cpu", "dopri5"): ("omnitool.backends.cpu", "solve_batch_cpu"),
    ("cpu", "rodas5p"): ("omnitool.backends.cpu", "solve_rodas5p_cpu"),
    ("cuda", "dopri5"): ("omnitool.backends.cuda", "solve_batch_cuda"),
    ("cuda", "rodas5p"): ("omnitool.backends.cuda_rodas5p", "solve_rodas5p_cuda"),
}

# backend -> (module, attribute) of the group-sum function (Phase 1 spec §4.4, ADR 0012).
_GROUP_SUMS: dict[str, tuple[str, str]] = {
    "cpu": ("omnitool.backends.cpu", "group_sums_cpu"),
}

# Pairs whose entry point takes ``max_launch_steps`` (Phase 1 spec §4.3, ADR 0016).
_BOUNDED_LAUNCHES: frozenset[tuple[str, str]] = frozenset({("cuda", "rodas5p")})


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
    """Wall time of the chunk's launches: on ``cpu`` the member loop; on ``cuda``
    from just before the first kernel launch to just after the last stream
    synchronisation."""
    launch_seconds: tuple[float, ...] | None = None
    """Wall time of each launch of the chunk, in order (Phase 1 spec §4.3). ``None``
    from an entry point that makes one launch per chunk: the launch then lasted
    ``seconds``, and a chunk without members had none."""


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


def has_bounded_launches(name: str, method: str) -> bool:
    """Whether the entry point of ``method`` on ``name`` takes ``max_launch_steps``.

    Such an entry point is called with the keyword ``max_launch_steps`` (an
    ``int`` or ``None``) and returns the time of each launch in
    ``ChunkResult.launch_seconds`` (Phase 1 spec §4.3, ADR 0016). ``cpu`` has
    no launches, and DOPRI5 does not take the argument.
    """
    _check_names(name, method)
    return (name, method) in _BOUNDED_LAUNCHES


def available_group_sums() -> tuple[str, ...]:
    """Backends that have group sums in this checkout, in ``KNOWN`` order."""
    return tuple(name for name in KNOWN if name in _GROUP_SUMS)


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
