"""The ``Problem`` and ``BatchResult`` types of the public API (spec §2)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

__all__ = ["AffineProblem", "BatchResult", "CoeffNumpy", "Problem", "RhsNumpy"]

RhsNumpy = Callable[[np.floating, np.ndarray, np.ndarray], np.ndarray]
"""``rhs_numpy(t, y, p) -> dydt`` with ``y`` and ``p`` one-dimensional arrays."""

CoeffNumpy = Callable[[np.floating, np.ndarray], tuple[np.ndarray, np.ndarray]]
"""``coeff_numpy(t, p) -> (g, dg)``, each ``(n_coeff,)``, for one member."""


@dataclass(frozen=True)
class Problem:
    """A right-hand side in two renderings: NumPy for the reference, C for the device.

    ``rhs_cuda`` is the body of
    ``void rhs(real_t t, const real_t* y, real_t* dydt, const real_t* p)``.
    Floating constants in it are written ``REAL(0.5)`` so that they take the
    precision of the build; a bare ``0.5`` would promote an FP32 kernel to
    double arithmetic.
    """

    name: str
    n_state: int
    n_params: int
    rhs_numpy: RhsNumpy
    rhs_cuda: str


@dataclass(frozen=True)
class AffineProblem:
    """An affine-linear system ``y' = A(t, p) y + c(t, p)`` (Phase 1 spec §2, ADR 0009).

    The matrix and the forcing are sums of shared blocks weighted by
    per-member scalar coefficients::

        A(t, p) = a0 + sum_k g_k(t, p) * b[k]
        c(t, p) = c0 + sum_k g_k(t, p) * d[k]
        df/dt   = sum_k dg_k(t, p) * (b[k] y + d[k])

    ``coeff_numpy(t, p) -> (g, dg)`` returns the ``n_coeff = b.shape[0]``
    coefficients of one member and their exact time derivatives; it computes
    in the dtype of ``p`` so that an FP32 run stays FP32. ``coeff_cuda`` is
    the body of
    ``void coeff(real_t t, const real_t* p, real_t* g, real_t* dg)``, with
    floating constants written ``REAL(0.5)`` as in :attr:`Problem.rhs_cuda`.
    ``n_coeff`` may be zero, in which case neither is ever called.

    With ``time_dependent=False`` the coefficients are evaluated once per
    member at ``t0``, ``dg`` is ignored and ``df/dt = 0``.

    The blocks are float64; ``solve_batch`` casts them to the requested
    precision without a warning.
    """

    name: str
    n_state: int
    n_params: int
    a0: np.ndarray
    """``(n_state, n_state)`` float64."""
    c0: np.ndarray
    """``(n_state,)`` float64."""
    b: np.ndarray
    """``(n_coeff, n_state, n_state)`` float64."""
    d: np.ndarray
    """``(n_coeff, n_state)`` float64."""
    coeff_numpy: CoeffNumpy
    coeff_cuda: str
    time_dependent: bool = True

    @property
    def n_coeff(self) -> int:
        """Number of coefficient functions, ``b.shape[0]``."""
        return int(np.shape(self.b)[0])


@dataclass(frozen=True)
class BatchResult:
    """Host-side results of ``solve_batch`` (Phase 0 spec §2, Phase 1 spec §2).

    Per-member arrays are in the caller's member order, whatever the launch
    order (``sort_key``), the chunking (``chunk_size``) and the bound on a
    launch (``max_launch_steps``).
    """

    y: np.ndarray | None
    """``(n_members, n_save, n_state)``: solution at the save times; ``None``
    with ``save_state=False``."""
    status: np.ndarray
    """``(n_members,)`` int32: :class:`omnitool.status.Status` codes."""
    n_accepted: np.ndarray
    """``(n_members,)`` int32: accepted steps."""
    n_rejected: np.ndarray
    """``(n_members,)`` int32: rejected steps."""
    n_fev: np.ndarray
    """``(n_members,)`` int32: right-hand-side evaluations."""
    h_last: np.ndarray
    """``(n_members,)`` real: last accepted step size."""
    n_lu: np.ndarray
    """``(n_members,)`` int32: LU factorisations (0 for DOPRI5)."""
    n_solve: np.ndarray
    """``(n_members,)`` int32: triangular solve pairs (0 for DOPRI5)."""
    obs: np.ndarray | None
    """``(n_members, n_save, n_obs)``: ``observables @ y`` at the save times, or ``None``."""
    obs_grouped: np.ndarray | None
    """``(n_groups, n_save, n_obs)``: weighted group sums of ``obs``, or ``None``."""
    lane_utilisation: float
    """Useful over warp-padded step attempts in launch order (Phase 1 spec §4.3)."""
    chunk_seconds: np.ndarray
    """``(n_chunks,)`` float64: wall time of each chunk's launches, from just before
    the first to just after the last (Phase 1 spec §4.3)."""
    chunk_launches: np.ndarray
    """``(n_chunks,)`` int32: launches of each chunk; 1 without ``max_launch_steps``
    and on ``cpu``, 0 for a chunk without members (Phase 1 spec §4.3, ADR 0016)."""
    launch_seconds: np.ndarray
    """``(n_launches,)`` float64: wall time of every launch of the batch, in order;
    its length is the sum of ``chunk_launches`` (Phase 1 spec §4.3)."""
    group_sum_seconds: float
    """Wall time of the group sums (Phase 1 spec §4.4): on ``cuda`` from just before
    the group-sum launch to just after the synchronisation, on ``cpu`` the host loop;
    exactly 0 without ``groups`` and for a batch without members."""
