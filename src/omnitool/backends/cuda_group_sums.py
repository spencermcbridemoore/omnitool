"""``cuda`` backend, group sums: ``group_sums.cu`` on a CUDA device (Phase 1 spec §4.4, ADR 0012).

With ``groups`` the per-member observables of the whole batch stay on the
device until the group-sum kernel has run, once, after the last chunk.
:class:`DeviceObservables` is the device array that holds them:
:func:`omnitool.solve_batch` makes one before the first chunk and hands each
chunk's part of it to :func:`omnitool.backends.cuda_rodas5p.solve_rodas5p_cuda`,
whose launches write the chunk's observables straight into it.
:func:`group_sums_cuda` then makes the one launch of the group-sum kernel.

The kernel source is rendered by :func:`omnitool.kernels.render_group_sums`
and compiled only through :func:`omnitool.backends.nvrtc.compile_module` (ADR
0004). Its only compile-time parameter is ``real_t``, so there is one module
per precision and device.

Every output element ``(group, save, obs)`` has one thread, which adds
``weights[m] * obs[m]`` over the members of its group in increasing caller
index (spec §4.4). The host hands each group its member list, so the order of
a sum is the caller's whatever the launch order, the chunking and the launch
bound were: the result is bitwise independent of ``sort_key``, ``chunk_size``
and ``max_launch_steps``. A launch lasts as long as its largest group.

CuPy is imported lazily so the package imports without it.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import numpy as np

from omnitool import kernels
from omnitool.backends import GroupSums, nvrtc
from omnitool.backends.cuda import THREADS_PER_BLOCK, _cupy, _grid

__all__ = ["DeviceObservables", "chunk_layout", "group_sums_cuda", "member_lists"]

_INT32_MAX = 2**31 - 1

# (dtype name, device id) -> loaded cupy.RawModule
_MODULES: dict[tuple[str, int], Any] = {}


def _check_outputs(n_groups: int, n_rows: int) -> None:
    """Refuse group sums that the kernel cannot be launched on.

    The number of groups is an ``int`` argument of the kernel, and a grid has
    at most ``2**31 - 1`` blocks of ``THREADS_PER_BLOCK`` threads, one thread
    per output element (the thread index itself is 64-bit). ``n_rows`` is
    ``n_save * n_obs``. The counts are taken as Python integers, so that a
    NumPy integer cannot wrap in the product.
    """
    n_groups, n_rows = int(n_groups), int(n_rows)
    if n_groups < 0:
        raise ValueError(f"n_groups must be non-negative, got {n_groups}")
    if n_groups > _INT32_MAX:
        raise ValueError(f"n_groups={n_groups} exceeds {_INT32_MAX} on the cuda backend")
    if _grid(n_groups * n_rows)[0] > _INT32_MAX:
        raise ValueError(
            f"{n_groups} groups of {n_rows} values are {n_groups * n_rows} output elements, "
            f"more than {_INT32_MAX} blocks of {THREADS_PER_BLOCK} threads on the cuda backend"
        )


def chunk_layout(
    chunks: Sequence[np.ndarray], n_rows: int
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]:
    """Where each member's observables lie in the batch's device array: ``(base, stride, spans)``.

    ``chunks`` are the chunks of the launch order (spec §4.3), arrays of
    caller indices that together hold every member exactly once, and
    ``n_rows = n_save * n_obs``. The array is the chunks' blocks one after
    another, each ``[n_rows, n_chunk]`` and member-fastest; ``spans[j]`` is
    the ``(first, end)`` of chunk ``j``'s block. ``base`` (int64) and
    ``stride`` (int32) are indexed by the caller's member index: row ``r`` of
    member ``m`` is element ``base[m] + r * stride[m]``. A host function: it
    needs neither CuPy nor a device.
    """
    n_rows = int(n_rows)
    parts = []
    for chunk in chunks:
        idx = np.asarray(chunk)
        if idx.ndim != 1 or (idx.size and idx.dtype.kind not in "iu"):
            raise ValueError("every chunk must be a one-dimensional array of member indices")
        parts.append(idx.astype(np.intp, copy=False) if idx.size else np.zeros(0, dtype=np.intp))
    sizes = [int(idx.shape[0]) for idx in parts]
    n_members = sum(sizes)
    if max(sizes, default=0) > _INT32_MAX:
        raise ValueError(f"a chunk of {max(sizes)} members exceeds {_INT32_MAX}")
    # The kernel reads wherever base and stride point: every member must have
    # exactly one place.
    seen = np.zeros(n_members, dtype=np.int64)
    for idx in parts:
        if idx.size and (int(idx.min()) < 0 or int(idx.max()) >= n_members):
            raise ValueError(f"a chunk holds a member index outside [0, {n_members})")
        np.add.at(seen, idx, 1)
    if np.any(seen != 1):
        raise ValueError("the chunks must hold every member of the batch exactly once")

    base = np.empty(n_members, dtype=np.int64)
    stride = np.empty(n_members, dtype=np.int32)
    spans: list[tuple[int, int]] = []
    offset = 0
    for idx, size in zip(parts, sizes, strict=True):
        base[idx] = offset + np.arange(size, dtype=np.int64)
        stride[idx] = size
        spans.append((offset, offset + n_rows * size))
        offset += n_rows * size
    return base, stride, spans


class DeviceObservables:
    """The observables of a whole batch, kept on the device (Phase 1 spec §4.4).

    ``chunks`` are the chunks of the launch order (spec §4.3): arrays of
    caller indices that together hold every member of the batch exactly once.
    The device array :attr:`data` is the chunks' blocks one after another,
    each ``[n_save, n_obs, n_chunk]`` and member-fastest, because that is how
    the driver addresses the observables of the chunk it is launched on: with
    the chunk's own member count. :meth:`chunk` is the part a chunk's launches
    write. Nothing is copied on the device, and the array takes
    ``n_save * n_obs * n_members`` reals.

    :attr:`base` and :attr:`stride`, both indexed by the caller's member
    index, say where a member's values are (:func:`chunk_layout`): observable
    row ``r = k * n_obs + o`` of member ``m`` is
    ``data[base[m] + r * stride[m]]``.

    ``n_groups`` is the number of groups the batch will be summed into. It is
    given here so that group sums the kernel cannot be launched on are
    refused when the store is made, before the first chunk, and not after
    the whole batch has been integrated.

    The array starts as NaN everywhere; the driver writes only the save times
    a member reaches.
    """

    def __init__(
        self,
        chunks: Sequence[np.ndarray],
        n_save: int,
        n_obs: int,
        n_groups: int,
        dtype: type[np.floating],
    ) -> None:
        if dtype not in kernels.C_TYPES:
            names = tuple(t.__name__ for t in kernels.C_TYPES)
            raise ValueError(f"dtype must be one of {names}, got {dtype}")
        if n_save < 1 or n_obs < 1:
            raise ValueError(f"n_save and n_obs must be at least 1, got {n_save} and {n_obs}")
        _check_outputs(n_groups, int(n_save) * int(n_obs))
        base, stride, spans = chunk_layout(chunks, int(n_save) * int(n_obs))
        n_members = int(base.shape[0])
        size = spans[-1][1] if spans else 0

        self.n_members = n_members
        self.n_save = int(n_save)
        self.n_obs = int(n_obs)
        self.n_groups = int(n_groups)
        self.dtype = dtype
        self.base = base
        """``(n_members,)`` int64: index in :attr:`data` of each member's row 0."""
        self.stride = stride
        """``(n_members,)`` int32: distance in :attr:`data` between a member's rows."""
        self._spans = spans
        cp = _cupy()
        self.data: Any = cp.full(size, cp.nan, dtype=dtype)
        """One-dimensional device array of ``n_save * n_obs * n_members`` reals."""

    def chunk(self, j: int) -> Any:
        """The part of :attr:`data` that chunk ``j`` writes, as a view of it."""
        first, end = self._spans[j]
        return self.data[first:end]

    @classmethod
    def from_host(cls, obs: np.ndarray, n_groups: int) -> DeviceObservables:
        """Upload host observables ``(n_members, n_save, n_obs)`` as one chunk in caller order.

        ``obs`` must be float32 or float64; nothing is cast. The launches of a
        solve do not come this way: it serves a caller that has the
        observables on the host, as the kernel's tests do.
        """
        host = np.asarray(obs)
        if host.ndim != 3:
            raise ValueError(f"obs must have shape (n_members, n_save, n_obs), got {host.shape}")
        if host.dtype.type not in kernels.C_TYPES:
            raise ValueError(f"obs must be float32 or float64, got dtype {host.dtype}")
        n_members, n_save, n_obs = host.shape
        kept = cls([np.arange(n_members)], n_save, n_obs, n_groups, host.dtype.type)
        kept.data.set(np.ascontiguousarray(host.transpose(1, 2, 0)).reshape(-1))
        return kept


def _module(dtype: type[np.floating]) -> Any:
    """The compiled group-sum module at ``dtype`` on the current device."""
    cp = _cupy()
    key = (np.dtype(dtype).name, cp.cuda.Device().id)
    mod = _MODULES.get(key)
    if mod is None:
        source = kernels.render_group_sums(dtype)
        mod = nvrtc.compile_module(source, f"group_sums_{kernels.C_TYPES[dtype]}")
        _MODULES[key] = mod
    return mod


def member_lists(
    groups: np.ndarray, n_members: int, n_groups: int
) -> tuple[np.ndarray, np.ndarray]:
    """Each group's member list, one after another: ``(start, listed)``.

    ``listed`` holds the caller indices of all members, sorted by group and,
    within a group, by increasing caller index: the order of the sum (spec
    §4.4). Group ``g`` owns ``listed[start[g]:start[g + 1]]``; ``start`` is
    ``(n_groups + 1,)`` int64.
    """
    n_groups = int(n_groups)
    g = np.asarray(groups)
    if g.dtype.kind not in "iu":
        raise ValueError(f"groups must have an integer dtype, got {g.dtype}")
    if g.shape != (n_members,):
        raise ValueError(f"groups must have shape ({n_members},), got {g.shape}")
    if n_groups < 0:
        raise ValueError(f"n_groups must be non-negative, got {n_groups}")
    # The kernel indexes its lists by these: a group outside the range would
    # send a thread outside them.
    if n_members and (int(g.min()) < 0 or int(g.max()) >= n_groups):
        raise ValueError(f"groups must lie in [0, {n_groups})")
    listed = np.argsort(g, kind="stable")
    start = np.zeros(n_groups + 1, dtype=np.int64)
    start[1:] = np.cumsum(np.bincount(g.astype(np.int64), minlength=n_groups))
    return start, listed


def group_sums_cuda(
    obs: DeviceObservables | np.ndarray,
    groups: np.ndarray,
    weights: np.ndarray,
    n_groups: int,
) -> GroupSums:
    """``obs_grouped[g] = sum_m weights[m] * obs[m]`` over the members of group ``g``.

    ``obs`` is the batch's :class:`DeviceObservables`, made for ``n_groups``
    groups, as :func:`omnitool.solve_batch` passes it; or a host array
    ``(n_members, n_save, n_obs)`` in the caller's member order, which is
    uploaded first (the kernel's tests come this way). ``groups`` is
    ``(n_members,)`` integer in ``[0, n_groups)`` and ``weights``
    ``(n_members,)`` in the dtype of the observables, both in the caller's
    member order; nothing is cast.

    Returns the sums, ``(n_groups, n_save, n_obs)`` in that dtype, with the
    wall time of the launch. Each element is accumulated on the device,
    sequentially over the members of its group in increasing caller index
    (spec §4.4, ADR 0012), in one launch with one thread per element. A
    member whose status is not ``SUCCESS`` contributes its NaN; a group
    without members is zero. The time runs from just before the launch,
    after the uploads of the lists and the allocations have been
    synchronised, to just after the stream synchronisation. Without members
    or without groups nothing is launched, the time is exactly 0, and a host
    array then reaches neither CuPy nor the device.
    """
    n_groups = int(n_groups)  # a NumPy integer could wrap in the products below
    if isinstance(obs, DeviceObservables):
        host = None
        n_members, n_save, n_obs, dtype = obs.n_members, obs.n_save, obs.n_obs, obs.dtype
        if n_groups != obs.n_groups:
            raise ValueError(
                f"n_groups={n_groups}, but the observables were kept for {obs.n_groups} groups"
            )
    else:
        host = np.asarray(obs)
        if host.ndim != 3:
            raise ValueError(f"obs must have shape (n_members, n_save, n_obs), got {host.shape}")
        if host.dtype.type not in kernels.C_TYPES:
            raise ValueError(f"obs must be float32 or float64, got dtype {host.dtype}")
        n_members, n_save, n_obs = host.shape
        dtype = host.dtype.type
    n_rows = n_save * n_obs
    n_out = n_rows * n_groups
    _check_outputs(n_groups, n_rows)  # before anything of n_groups entries is made
    start, listed = member_lists(groups, n_members, n_groups)
    w = np.asarray(weights)
    if w.shape != (n_members,):
        raise ValueError(f"weights must have shape ({n_members},), got {w.shape}")
    if w.dtype != np.dtype(dtype):
        raise ValueError(
            f"weights has dtype {w.dtype}, the observables are {np.dtype(dtype).name}"
        )
    if n_out == 0 or n_members == 0:
        return GroupSums(np.zeros((n_groups, n_save, n_obs), dtype=dtype), 0.0)

    cp = _cupy()
    kept = DeviceObservables.from_host(host, n_groups) if host is not None else obs
    assert isinstance(kept, DeviceObservables)
    kernel = _module(dtype).get_function("group_sums")
    start_d = cp.asarray(start)
    base_d = cp.asarray(np.ascontiguousarray(kept.base[listed]))
    stride_d = cp.asarray(np.ascontiguousarray(kept.stride[listed]))
    weights_d = cp.asarray(np.ascontiguousarray(w[listed]))
    # Group-fastest, [n_rows, n_groups]; every element is written by its own thread.
    out_d = cp.full(n_out, cp.nan, dtype=dtype)
    # Uploads and allocations finish before the timer starts (spec §4.4).
    stream = cp.cuda.get_current_stream()
    stream.synchronize()
    start = time.perf_counter()
    kernel(
        _grid(n_out),
        (THREADS_PER_BLOCK,),
        (
            np.int32(n_groups),
            np.int64(n_rows),
            start_d,
            base_d,
            stride_d,
            weights_d,
            kept.data,
            out_d,
        ),
    )
    stream.synchronize()
    seconds = time.perf_counter() - start
    sums = np.ascontiguousarray(
        cp.asnumpy(out_d).reshape(n_save, n_obs, n_groups).transpose(2, 0, 1)
    )
    return GroupSums(sums, seconds)
