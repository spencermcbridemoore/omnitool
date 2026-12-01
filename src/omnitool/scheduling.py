"""Host-side scheduling: launch order, chunks and lane utilisation.

Pure functions of NumPy arrays (Phase 1 spec §4.3, ADRs 0010 and 0014). They
are independent of the backend, so they are tested in CPU CI.
"""

from __future__ import annotations

import numpy as np

__all__ = ["WARP_SIZE", "lane_utilisation", "launch_order", "split_chunks"]

WARP_SIZE = 32
"""Lanes per warp; ``chunk_size`` must be a multiple of it."""


def launch_order(sort_key: np.ndarray | None, n_members: int) -> np.ndarray:
    """Caller indices in launch order: a stable argsort of ``sort_key``.

    Ties keep the caller's order. Without a key the launch order is the
    caller's order.
    """
    if sort_key is None:
        return np.arange(n_members, dtype=np.intp)
    return np.argsort(np.asarray(sort_key), kind="stable").astype(np.intp, copy=False)


def split_chunks(order: np.ndarray, chunk_size: int | None) -> list[np.ndarray]:
    """Consecutive chunks of ``chunk_size`` members of ``order``, the last possibly shorter.

    Without ``chunk_size`` there is one chunk holding the whole order, even
    when the order is empty.
    """
    if chunk_size is None:
        return [order]
    return [order[i : i + chunk_size] for i in range(0, order.shape[0], chunk_size)]


def lane_utilisation(attempts: np.ndarray) -> float:
    """Useful over warp-padded step attempts, from per-member attempts in launch order.

    The attempts are padded with zeros to a multiple of 32 and split into
    consecutive groups of 32 (the warps); the result is
    ``sum(s) / sum_over_warps(32 * max(s in warp))``, with integer sums and
    one float division. When the denominator is zero (no member, or no member
    made an attempt) the result is 1.0.
    """
    s = np.asarray(attempts).astype(np.int64).ravel()
    n_warps = -(-s.shape[0] // WARP_SIZE)
    padded = np.zeros(n_warps * WARP_SIZE, dtype=np.int64)
    padded[: s.shape[0]] = s
    useful = int(padded.sum())
    issued = WARP_SIZE * int(padded.reshape(n_warps, WARP_SIZE).max(axis=1, initial=0).sum())
    if issued == 0:
        return 1.0
    return useful / issued
