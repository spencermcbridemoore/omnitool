"""The verification layer of the cubie baseline: reference, cross-check, CPU rows.

Everything here is built from RydIQule and SciPy only, never from cubie, so
that it is independent of the code it judges (``AGENTS.md``, ADR 0003).

- **Reference.** Stock ``rydiqule.solve_time`` with ``method="Radau"`` and a
  block-diagonal ``jac_sparsity``, the call of
  ``docs/handoff/repo-seeds/stiffness_check.py``, at ``rtol = 3e-14,
  atol = 1e-16``. It is solved once per class (``sum_doppler=False``) and
  once summed; the summed run is RydIQule's own Doppler average and checks
  the weights this baseline sums with.
- **Cross-check.** A per-class SciPy DOP853 run at the same tolerances,
  built from the adapter's blocks. Its disagreement with the reference, per
  class and on the signal, is what the reference is known to.
- **Tolerances.** The research script's were ``1e-10, 1e-12`` for Radau and
  ``1e-11, 1e-13`` for DOP853, which agree to 2.6e-11 per class. By ruling
  of 2026-12-18 both were tightened so that a run at ``rtol = 1e-9`` can be
  judged: ``3e-14`` is just above the smallest ``rtol`` SciPy accepts
  (``100 * eps``), and the two then agree to 4.2e-14 per class.
- **CPU rows.** Stock RydIQule RK45 at its defaults, and Radau with the block
  sparsity at ``rtol = 1e-7, atol = 1e-9``: the two rows of
  ``stiffness_check.py``. Both are single-threaded; the caller pins the
  process and records the affinity (spec §10).
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np
import rydiqule as rq  # type: ignore[import-not-found]
import rydiqule.stack_solvers.scipy_solver as scipy_backend  # type: ignore[import-not-found]
import scipy.sparse as sp
from problem import END_TIME, NUM_PTS, DopplerProblem
from scipy.integrate import solve_ivp

REFERENCE_TOL = (3e-14, 1e-16)
"""``(rtol, atol)`` of the Radau reference (``stiffness_check.py`` has ``1e-10, 1e-12``)."""
CROSS_CHECK_TOL = (3e-14, 1e-16)
"""``(rtol, atol)`` of the per-class DOP853 cross-check (``stiffness_check.py`` has
``1e-11, 1e-13``)."""
RADAU_ROW_TOL = (1e-7, 1e-9)
"""``(rtol, atol)`` of the Radau CPU row, as in ``stiffness_check.py``."""
SPEED_CHECK_TOL = (1e-11, 1e-13)
"""``(rtol, atol)`` of the fixed DOP853 load that is timed around the CPU rows."""
WEIGHTS_IDENTITY_TOL = 1e-13
"""RydIQule's own Doppler sum against this baseline's weighted sum of its classes."""


@contextmanager
def counting_solve_ivp() -> Iterator[list[dict[str, int]]]:
    """Record the counters of every ``solve_ivp`` call RydIQule's SciPy backend makes.

    RydIQule does not return them. Its backend calls the module-level name
    ``solve_ivp``, which is wrapped for the length of the block and restored
    after it, as ``stiffness_check.py`` does. The solve itself is untouched.
    """
    log: list[dict[str, int]] = []
    original = scipy_backend.solve_ivp

    def wrapped(*args: Any, **kwargs: Any) -> Any:
        sol = original(*args, **kwargs)
        log.append({"nfev": int(sol.nfev), "njev": int(sol.njev), "nlu": int(sol.nlu)})
        return sol

    scipy_backend.solve_ivp = wrapped
    try:
        yield log
    finally:
        scipy_backend.solve_ivp = original


def block_sparsity(n_members: int, n_state: int) -> Any:
    """The block-diagonal Jacobian pattern (CSC): velocity classes are uncoupled."""
    return sp.block_diag([np.ones((n_state, n_state))] * n_members, format="csc")


@dataclass(frozen=True, eq=False)
class StockSolve:
    """One ``rydiqule.solve_time`` call over the whole Doppler stack.

    ``rho`` is ``(n_members, n_t, n_state)`` in member order for a per-class
    solve and ``(n_t, n_state)`` for a summed one. ``wall_s`` is the whole
    call, equations of motion included, as ``stiffness_check.py`` times it.
    """

    rho: np.ndarray
    wall_s: float
    counters: dict[str, int]
    summed: bool


def solve_stock(problem: DopplerProblem, *, summed: bool, **solver_kwargs: Any) -> StockSolve:
    """Stock ``rydiqule.solve_time`` on the problem's sensor, one slice.

    ``summed=True`` is the call a RydIQule user makes: the Doppler average.
    ``summed=False`` returns every class unweighted (``sum_doppler=False,
    weight_doppler=False``); the integration is the same one stacked solve
    either way. ``solver_kwargs`` go to ``scipy.integrate.solve_ivp``.
    """
    with counting_solve_ivp() as log:
        t0 = time.perf_counter()
        sol = rq.solve_time(
            problem.sensor,
            END_TIME,
            NUM_PTS,
            doppler=True,
            sum_doppler=summed,
            weight_doppler=summed,
            n_slices=1,
            **solver_kwargs,
        )
        wall = time.perf_counter() - t0
    if len(log) != 1:
        raise RuntimeError(f"expected one solve_ivp call from RydIQule, saw {len(log)}")
    rho = np.asarray(sol.rho, dtype=np.float64)
    expected = ["time", "density_matrix"] if summed else ["doppler_0", "time", "density_matrix"]
    if list(sol.axis_labels) != expected or tuple(sol.dm_basis) != problem.blocks.dm_basis:
        raise RuntimeError(f"unexpected axes {sol.axis_labels} or basis from RydIQule")
    if not np.array_equal(sol.t, problem.t_eval):
        raise RuntimeError("RydIQule's save times are not the problem's")
    if not summed:
        if not np.array_equal(sol.doppler_classes, problem.mesh.classes):
            raise RuntimeError("RydIQule's Doppler classes are not the adapter's")
        if not np.array_equal(np.asarray(sol.init_cond)[problem.order], problem.y0):
            raise RuntimeError("RydIQule's initial state is not the problem's")
        rho = np.ascontiguousarray(rho[problem.order])
    return StockSolve(rho=rho, wall_s=wall, counters=log[0], summed=summed)


def class_errors(y: np.ndarray, y_ref: np.ndarray) -> np.ndarray:
    """``max |y - y_ref|`` over the save times and states, one number per member."""
    return np.max(np.abs(y - y_ref), axis=(1, 2))


@dataclass(frozen=True, eq=False)
class Reference:
    """The Radau reference on the save grid, in member order.

    ``y`` is ``(n_members, n_t, n_state)``; ``signal`` is its Doppler-summed
    probe signal and ``swing`` the signal's peak-to-peak change over the run,
    the unit of every signal error. ``weights_identity`` is the largest
    difference between RydIQule's own summed solve and this baseline's
    weighted sum of the per-class solve.
    """

    y: np.ndarray
    signal: np.ndarray
    swing: float
    weights_identity: float
    wall_s: float
    wall_summed_s: float
    counters: dict[str, int]

    def signal_error(self, signal: np.ndarray) -> float:
        """``max_t |signal - reference|`` as a fraction of the reference's swing."""
        return float(np.max(np.abs(signal - self.signal)) / self.swing)


def reference_kwargs(problem: DopplerProblem, rtol: float, atol: float) -> dict[str, Any]:
    """Radau with the block-diagonal ``jac_sparsity``, as in ``stiffness_check.py``."""
    return {
        "method": "Radau",
        "jac_sparsity": block_sparsity(problem.n_members, problem.n_state),
        "rtol": rtol,
        "atol": atol,
    }


def compute_reference(problem: DopplerProblem) -> Reference:
    """The Radau reference per class, and RydIQule's own Doppler sum beside it."""
    rtol, atol = REFERENCE_TOL
    kwargs = reference_kwargs(problem, rtol, atol)
    per_class = solve_stock(problem, summed=False, **kwargs)
    summed = solve_stock(problem, summed=True, **kwargs)
    signal = problem.signal(per_class.rho)
    identity = float(np.max(np.abs(summed.rho @ problem.signal_row - signal)))
    if not identity <= WEIGHTS_IDENTITY_TOL:
        raise RuntimeError(
            f"RydIQule's Doppler sum differs from the weighted sum of its classes by "
            f"{identity:.2e}, above {WEIGHTS_IDENTITY_TOL:g}: the weights or the order are wrong"
        )
    return Reference(
        y=per_class.rho,
        signal=signal,
        swing=float(np.ptp(signal)),
        weights_identity=identity,
        wall_s=per_class.wall_s,
        wall_summed_s=summed.wall_s,
        counters=per_class.counters,
    )


def solve_dop853(
    problem: DopplerProblem, m: int, rtol: float, atol: float
) -> tuple[np.ndarray, int]:
    """Member ``m`` with SciPy DOP853 from the blocks: ``(n_t, n_state)`` and ``nfev``."""
    sol = solve_ivp(
        problem.rhs(m),
        (0.0, END_TIME),
        problem.y0[m],
        method="DOP853",
        rtol=rtol,
        atol=atol,
        t_eval=problem.t_eval,
    )
    if not sol.success:
        raise RuntimeError(f"DOP853 failed on member {m}: {sol.message}")
    return np.ascontiguousarray(sol.y.T), int(sol.nfev)


def cross_check(problem: DopplerProblem, ref: Reference) -> dict[str, Any]:
    """Per-class DOP853 from the blocks against the Radau reference.

    Returns the disagreement per class (``max |y_radau - y_dop853|`` over
    the save times and states) and on the signal, with ``y`` of the DOP853
    run under ``"y"``.
    """
    rtol, atol = CROSS_CHECK_TOL
    t0 = time.perf_counter()
    y = np.empty_like(ref.y)
    nfev = 0
    for m in range(problem.n_members):
        y[m], n = solve_dop853(problem, m, rtol, atol)
        nfev += n
    wall = time.perf_counter() - t0
    by_class = class_errors(y, ref.y)
    signal = problem.signal(y)
    worst = int(np.argmax(by_class))
    return {
        "what": (
            "SciPy DOP853 per class from the adapter's blocks (problem.rhs), "
            f"rtol={rtol:g}, atol={atol:g}, against the Radau reference"
        ),
        "rtol": rtol,
        "atol": atol,
        "class_disagreement": by_class,
        "class_disagreement_max": float(by_class[worst]),
        "class_disagreement_median": float(np.median(by_class)),
        "worst_member": worst,
        "worst_member_velocity_vp": float(problem.velocity[worst]),
        "signal_disagreement_abs": float(np.max(np.abs(signal - ref.signal))),
        "signal_disagreement_of_swing": ref.signal_error(signal),
        "nfev_total": nfev,
        "wall_s": wall,
        "y": y,
    }


CPU_ROWS: tuple[tuple[str, str], ...] = (
    ("rydiqule_rk45_default", "stock rydiqule.solve_time at its defaults: RK45, rtol=atol=1e-6"),
    (
        "rydiqule_radau_block_sparsity",
        "stock rydiqule.solve_time with method='Radau', a block-diagonal jac_sparsity, "
        f"rtol={RADAU_ROW_TOL[0]:g}, atol={RADAU_ROW_TOL[1]:g}",
    ),
)
"""Name and description of the two CPU rows, in the order they run."""


def cpu_row_kwargs(problem: DopplerProblem, name: str) -> dict[str, Any]:
    """``solve_ivp`` keyword arguments of a CPU row; none for RydIQule's defaults."""
    if name == "rydiqule_rk45_default":
        return {}
    if name == "rydiqule_radau_block_sparsity":
        return reference_kwargs(problem, *RADAU_ROW_TOL)
    raise ValueError(f"no CPU row named {name!r}")


def cpu_row(problem: DopplerProblem, ref: Reference, name: str) -> dict[str, Any]:
    """One CPU row: the timed stock call, and its errors against the reference.

    The timed call is the summed one, which is what a RydIQule user runs.
    The same solve is then made once more per class, untimed for the row,
    so that the error of every class can be recorded; the two integrations
    are identical and their signals must agree.
    """
    kwargs = cpu_row_kwargs(problem, name)
    timed = solve_stock(problem, summed=True, **kwargs)
    per_class = solve_stock(problem, summed=False, **kwargs)
    signal = timed.rho @ problem.signal_row
    identity = float(np.max(np.abs(signal - problem.signal(per_class.rho))))
    if not identity <= WEIGHTS_IDENTITY_TOL:
        raise RuntimeError(f"{name}: the summed and the per-class solve differ by {identity:.2e}")
    if per_class.counters != timed.counters:
        raise RuntimeError(f"{name}: the summed and the per-class solve took different steps")
    by_class = class_errors(per_class.rho, ref.y)
    worst = int(np.argmax(by_class))
    return {
        "name": name,
        "what": dict(CPU_ROWS)[name],
        "solver_kwargs": {k: v for k, v in kwargs.items() if k != "jac_sparsity"},
        "jac_sparsity": "block diagonal, one dense block per class" if kwargs else None,
        "threads": 1,
        "wall_s": timed.wall_s,
        "wall_per_class_call_s": per_class.wall_s,
        **timed.counters,
        "class_error": by_class,
        "class_error_max": float(by_class[worst]),
        "class_error_median": float(np.median(by_class)),
        "worst_member": worst,
        "worst_member_velocity_vp": float(problem.velocity[worst]),
        "signal_error_of_swing": ref.signal_error(signal),
        "summed_against_per_class": identity,
    }


def cpu_speed_check(problem: DopplerProblem) -> float:
    """Seconds of a fixed single-threaded load: the last member with DOP853, best of three.

    Timed before and after the CPU rows to show whether the core they ran on
    kept its speed (spec §10).
    """
    rtol, atol = SPEED_CHECK_TOL
    best = float("inf")
    for _ in range(3):
        t0 = time.perf_counter()
        solve_dop853(problem, problem.n_members - 1, rtol, atol)
        best = min(best, time.perf_counter() - t0)
    return best
