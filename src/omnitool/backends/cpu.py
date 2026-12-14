"""``cpu`` backend: the NumPy references, one member at a time (spec §5).

:func:`solve_batch_cpu` (DOPRI5) and :func:`solve_rodas5p_cpu` (Rodas5P) each
solve one chunk of members (Phase 1 spec §4.3) and return a
:class:`omnitool.backends.ChunkResult` whose ``seconds`` is the wall time of
the member loop. Observables and group sums (Phase 1 spec §4.4, ADR 0012)
are plain loops in the order the device uses: over the states for
``W y``, over the members in increasing caller index for a group sum.
"""

from __future__ import annotations

import time

import numpy as np

from omnitool.backends import ChunkResult, GroupSums
from omnitool.problem import AffineProblem, Problem
from omnitool.reference import dopri5_numpy as ref
from omnitool.reference import rodas5p_numpy as ref_rodas5p

__all__ = ["group_sums_cpu", "observe", "solve_batch_cpu", "solve_rodas5p_cpu"]


def solve_batch_cpu(
    problem: Problem,
    y0: np.ndarray,
    params: np.ndarray,
    t0: float,
    t_end: float,
    t_save: np.ndarray,
    rtol: float,
    atol: float,
    dtype: type[np.floating],
    max_steps: int,
    h0: float | None,
    fixed_step: float | None,
) -> ChunkResult:
    n_members = y0.shape[0]
    n_save = t_save.shape[0]
    y = np.empty((n_members, n_save, problem.n_state), dtype=dtype)
    status = np.empty(n_members, dtype=np.int32)
    n_accepted = np.empty(n_members, dtype=np.int32)
    n_rejected = np.empty(n_members, dtype=np.int32)
    n_fev = np.empty(n_members, dtype=np.int32)
    h_last = np.empty(n_members, dtype=dtype)
    start = time.perf_counter()
    for m in range(n_members):
        r = ref.integrate(
            problem.rhs_numpy,
            y0[m],
            params[m],
            t0,
            t_end,
            t_save,
            rtol,
            atol,
            dtype,
            max_steps,
            h0,
            fixed_step,
        )
        y[m] = r.y
        status[m] = r.status
        n_accepted[m] = r.n_accepted
        n_rejected[m] = r.n_rejected
        n_fev[m] = r.n_fev
        h_last[m] = r.h_last
    seconds = time.perf_counter() - start
    zeros = np.zeros(n_members, dtype=np.int32)
    return ChunkResult(
        y=y,
        obs=None,
        status=status,
        n_accepted=n_accepted,
        n_rejected=n_rejected,
        n_fev=n_fev,
        h_last=h_last,
        n_lu=zeros,
        n_solve=zeros.copy(),
        seconds=seconds,
    )


def observe(observables: np.ndarray, y: np.ndarray) -> np.ndarray:
    """``W y`` at every save time of one member, summed over the states in order.

    ``observables`` is ``(n_obs, n_state)`` and ``y`` ``(n_save, n_state)``,
    both in the run's dtype; the result is ``(n_save, n_obs)``. The sum is an
    explicit loop over the states (not BLAS), so a member's observables depend
    on nothing but its own ``y``. A save time the member did not reach holds
    NaN in ``y`` and therefore NaN here.
    """
    out = np.zeros((y.shape[0], observables.shape[0]), dtype=y.dtype)
    for j in range(observables.shape[1]):
        out += y[:, j : j + 1] * observables[None, :, j]
    return out


def solve_rodas5p_cpu(
    problem: AffineProblem,
    y0: np.ndarray,
    params: np.ndarray,
    t0: float,
    t_end: float,
    t_save: np.ndarray,
    rtol: float,
    atol: float,
    dtype: type[np.floating],
    max_steps: int,
    h0: float | None,
    fixed_step: float | None,
    save_mode: str,
    observables: np.ndarray | None,
    save_state: bool,
) -> ChunkResult:
    """Rodas5P on one chunk of members of an ``AffineProblem`` (Phase 1 spec §3, §5).

    The shared blocks are cast to ``dtype`` here, without a warning (spec §2).
    On ``cpu`` ``n_lu`` is the number of step attempts and ``n_solve`` eight
    times that, by definition (spec §5).
    """
    n_members = y0.shape[0]
    n_save = t_save.shape[0]
    system = ref_rodas5p.make_system(
        problem.a0,
        problem.c0,
        problem.b,
        problem.d,
        problem.coeff_numpy,
        problem.time_dependent,
        dtype,
    )
    y = np.empty((n_members, n_save, problem.n_state), dtype=dtype) if save_state else None
    obs = (
        None
        if observables is None
        else np.empty((n_members, n_save, observables.shape[0]), dtype=dtype)
    )
    status = np.empty(n_members, dtype=np.int32)
    n_accepted = np.empty(n_members, dtype=np.int32)
    n_rejected = np.empty(n_members, dtype=np.int32)
    n_fev = np.empty(n_members, dtype=np.int32)
    h_last = np.empty(n_members, dtype=dtype)
    n_lu = np.empty(n_members, dtype=np.int32)
    n_solve = np.empty(n_members, dtype=np.int32)
    start = time.perf_counter()
    for m in range(n_members):
        r = ref_rodas5p.integrate(
            system,
            y0[m],
            params[m],
            t0,
            t_end,
            t_save,
            rtol,
            atol,
            dtype,
            max_steps,
            h0,
            fixed_step,
            save_mode,
        )
        if y is not None:
            y[m] = r.y
        if obs is not None and observables is not None:
            obs[m] = observe(observables, r.y)
        status[m] = r.status
        n_accepted[m] = r.n_accepted
        n_rejected[m] = r.n_rejected
        n_fev[m] = r.n_fev
        h_last[m] = r.h_last
        n_lu[m] = r.n_lu
        n_solve[m] = r.n_solve
    seconds = time.perf_counter() - start
    return ChunkResult(
        y=y,
        obs=obs,
        status=status,
        n_accepted=n_accepted,
        n_rejected=n_rejected,
        n_fev=n_fev,
        h_last=h_last,
        n_lu=n_lu,
        n_solve=n_solve,
        seconds=seconds,
    )


def group_sums_cpu(
    obs: np.ndarray, groups: np.ndarray, weights: np.ndarray, n_groups: int
) -> GroupSums:
    """``obs_grouped[g] = sum_m weights[m] * obs[m]`` over the members of group ``g``.

    ``obs`` is ``(n_members, n_save, n_obs)`` in the caller's member order.
    Each output element is accumulated sequentially over the members of its
    group in increasing caller index, the order of the device kernel (spec
    §4.4, ADR 0012); a member whose status is not ``SUCCESS`` contributes its
    NaN. A group without members is zero.

    Returns the sums with the wall time of the loop over the members; a
    batch without members has no loop and its time is exactly 0.
    """
    out = np.zeros((n_groups, obs.shape[1], obs.shape[2]), dtype=obs.dtype)
    if obs.shape[0] == 0:
        return GroupSums(out, 0.0)
    start = time.perf_counter()
    for m in range(obs.shape[0]):
        out[groups[m]] += weights[m] * obs[m]
    return GroupSums(out, time.perf_counter() - start)
