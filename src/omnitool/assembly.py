"""Host-side assembly tables of an ``AffineProblem`` (Phase 1 spec §4.2).

The union sparsity pattern of ``a0`` and every ``b[k]`` is computed once on
the host in row-major order, with a value table ``V[n_coeff + 1, nnz]``
(row 0 holds ``a0``, row ``k + 1`` holds ``b[k]``) and the dense forcing
table ``[c0; d[0..]]``. The kernel templater renders these as
``static const`` arrays; :func:`assemble` is the ``cpu`` entry point that
performs the member's assembly with the same arithmetic order.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numpy.typing import DTypeLike

__all__ = ["AssemblyTables", "assemble", "build_tables"]


class AssemblyTables(NamedTuple):
    """The tables of §4.2 in one precision."""

    rows: np.ndarray
    """``(nnz,)`` int32: row index of each pattern entry, row-major order."""
    cols: np.ndarray
    """``(nnz,)`` int32: column index of each pattern entry."""
    values: np.ndarray
    """``(n_coeff + 1, nnz)``: ``a0`` then each ``b[k]`` on the pattern."""
    forcing: np.ndarray
    """``(n_coeff + 1, n_state)``: ``c0`` then each ``d[k]``."""
    n_state: int


def build_tables(
    a0: np.ndarray,
    b: np.ndarray,
    c0: np.ndarray,
    d: np.ndarray,
    dtype: DTypeLike,
) -> AssemblyTables:
    """Build the assembly tables; the blocks are cast to ``dtype`` without a warning.

    The pattern is the set of positions where ``a0`` or any ``b[k]`` is
    nonzero in float64, listed in row-major order.
    """
    for name, block in (("a0", a0), ("b", b), ("c0", c0), ("d", d)):
        kind = np.asarray(block).dtype.kind
        if kind not in "fiu":
            raise ValueError(f"{name} must be real, got dtype kind {kind!r}")
    a0 = np.asarray(a0, dtype=np.float64)
    c0 = np.asarray(c0, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    d = np.asarray(d, dtype=np.float64)
    if a0.ndim != 2 or a0.shape[0] != a0.shape[1]:
        raise ValueError(f"a0 must be square, got shape {a0.shape}")
    n_state = a0.shape[0]
    if b.ndim != 3 or b.shape[1:] != (n_state, n_state):
        raise ValueError(f"b must have shape (n_coeff, {n_state}, {n_state}), got {b.shape}")
    n_coeff = b.shape[0]
    if d.shape != (n_coeff, n_state):
        raise ValueError(f"d must have shape ({n_coeff}, {n_state}), got {d.shape}")
    if c0.shape != (n_state,):
        raise ValueError(f"c0 must have shape ({n_state},), got {c0.shape}")

    blocks = np.concatenate([a0[None, :, :], b], axis=0)
    mask = np.any(blocks != 0.0, axis=0)
    rows, cols = np.nonzero(mask)  # row-major (C) order
    values = blocks[:, rows, cols].astype(dtype)
    forcing = np.concatenate([c0[None, :], d], axis=0).astype(dtype)
    return AssemblyTables(
        rows=rows.astype(np.int32),
        cols=cols.astype(np.int32),
        values=values,
        forcing=forcing,
        n_state=int(n_state),
    )


def assemble(tables: AssemblyTables, g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Assemble ``A = a0 + sum_k g_k b[k]`` and ``c = c0 + sum_k g_k d[k]`` for one member.

    ``val[e] = V[0][e] + sum_k g_k V[k+1][e]`` is accumulated sequentially in
    ``k`` in the tables' dtype and scattered into a dense
    ``(n_state, n_state)`` matrix; the forcing is accumulated the same way.
    ``g`` must be castable to the tables' dtype without loss (no silent
    downcast): pass it in the run's precision.
    """
    dtype = tables.values.dtype
    g = np.asarray(g)
    n_coeff = tables.values.shape[0] - 1
    if g.shape != (n_coeff,):
        raise ValueError(f"g must have shape ({n_coeff},), got {g.shape}")
    if n_coeff and not np.can_cast(g.dtype, dtype, casting="safe"):
        raise TypeError(f"g has dtype {g.dtype}, which does not cast safely to {dtype}")
    g = g.astype(dtype, copy=False)

    val = tables.values[0].copy()
    force = tables.forcing[0].copy()
    for k in range(n_coeff):
        val = val + g[k] * tables.values[k + 1]
        force = force + g[k] * tables.forcing[k + 1]

    a = np.zeros((tables.n_state, tables.n_state), dtype=dtype)
    a[tables.rows, tables.cols] = val
    return a, force
