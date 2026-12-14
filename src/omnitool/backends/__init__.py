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
from typing import Any, NamedTuple

import numpy as np

__all__ = [
    "KNOWN",
    "METHODS",
    "ChunkResult",
    "GroupSums",
    "available",
    "available_group_sums",
    "get",
    "get_group_sums",
    "get_observable_store",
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
    "cuda": ("omnitool.backends.cuda_group_sums", "group_sums_cuda"),
}

# backend -> (module, attribute) of the store that keeps the observables of a whole
# batch where the backend's group sums read them (Phase 1 spec §4.4). A backend
# without one sums the host array of the per-member observables.
_OBSERVABLE_STORES: dict[str, tuple[str, str]] = {
    "cuda": ("omnitool.backends.cuda_group_sums", "DeviceObservables"),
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


class GroupSums(NamedTuple):
    """What a backend's group-sum function returns (internal; Phase 1 spec §4.4)."""

    obs_grouped: np.ndarray
    """``(n_groups, n_save, n_obs)`` in the dtype of the observables."""
    seconds: float
    """Wall time of the group sums: on ``cpu`` the host loop; on ``cuda`` from just
    before the launch, after the uploads and allocations have been synchronised, to
    just after the stream synchronisation. Exactly 0 when nothing was summed: a
    batch without members."""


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


def get_group_sums(name: str) -> Callable[..., GroupSums]:
    """Return the group-sum function of backend ``name``, or raise.

    The function is called as ``group_sums(obs, groups, weights, n_groups)``
    and returns a :class:`GroupSums`: the sums, ``(n_groups, n_save, n_obs)``
    in the dtype of ``obs``, and their wall time.
    ``obs`` is the host array ``(n_members, n_save, n_obs)`` in the caller's
    member order or, on a backend that has one, the batch's observable
    store (:func:`get_observable_store`). ``ValueError`` for an unknown
    backend; ``NotImplementedError`` when the backend has none in this
    checkout.
    """
    if name not in KNOWN:
        raise ValueError(f"backend must be one of {KNOWN}, got {name!r}")
    if name not in _GROUP_SUMS:
        raise NotImplementedError(f"group sums on backend {name!r} are not implemented yet")
    module, attr = _GROUP_SUMS[name]
    return getattr(import_module(module), attr)


def get_observable_store(name: str) -> Callable[..., Any] | None:
    """Return the observable store of backend ``name``, or ``None`` when it has none.

    With ``groups``, a backend that has a store keeps the observables of the
    whole batch in it until its group sums have run, once, after the last
    chunk (Phase 1 spec §4.4); on ``cuda`` that is a device array. The store
    is made as ``store(chunks, n_save, n_obs, n_groups, dtype)`` before the
    first chunk, from the chunks of the launch order, and raises
    ``ValueError`` there for group sums the backend cannot compute;
    ``store.chunk(j)`` is handed to the entry point of chunk ``j`` as the
    keyword ``obs_d``, and the store itself to the group-sum function in
    place of the host ``obs``. A backend without a store (``cpu``) sums the
    host array. ``ValueError`` for an unknown backend.
    """
    if name not in KNOWN:
        raise ValueError(f"backend must be one of {KNOWN}, got {name!r}")
    if name not in _OBSERVABLE_STORES:
        return None
    module, attr = _OBSERVABLE_STORES[name]
    return getattr(import_module(module), attr)
