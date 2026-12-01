"""T14 — Rodas5P agreement with the reference under tolerance-scaled bounds.

``docs/PHASE1_SPEC.md`` §8, T14: adaptive runs, every save time of the §7
grid, ``status == SUCCESS`` and ``max|y - y_ref| <= K * unit`` per member,
``unit = rtol * ymax + atol`` with ``ymax = max|y_ref|`` over the member's
save grid. ``K = 10`` for L, S1, Q and PR; ``K = 200`` for D (§3.7). PR runs
on the manifold for the three ``lambda`` and off it for ``lambda = 1e5``.

In ``"dense"`` mode the same table holds except for PR with ``lambda = 1e5``
(on and off the manifold), where only the value at ``t_end`` is asserted,
``<= 10 * unit``: the interpolant is not error-controlled there (§3.6).

All comparisons are in float64. Every assertion message states the measured
error in units; each test also prints it (``pytest -rA`` shows it).
"""

from __future__ import annotations

import numpy as np
import pytest

import omnitool
import problems_affine as pa
from omnitool import Status

DTYPES = {"fp32": np.float32, "fp64": np.float64}
TOLERANCE_PAIRS = {
    "fp64": [(1e-7, 1e-9), (1e-10, 1e-12)],
    "fp32": [(1e-4, 1e-6), (2e-5, 1e-7)],
}
D_TOLERANCE_PAIRS = {
    "fp64": [(1e-7, 1e-9), (1e-10, 1e-14)],  # D at (1e-10, 1e-12) is not asserted (§8)
    "fp32": [(1e-4, 1e-6), (2e-5, 1e-7)],
}
K_SMOOTH = 10.0
K_D = 200.0
K_DENSE_END = 10.0

SMOOTH_CASES = (*pa.L_CASES, pa.S1, pa.Q, *pa.PR_CASES)
DENSE_END_ONLY = frozenset(c.name for c in pa.PR_CASES if float(c.params[0]) == 1e5)
"""PR with ``lambda = 1e5``, on and off the manifold: only ``t_end`` in ``"dense"`` mode."""

SAVE_MODES = ("clip", "dense")


def _run(
    backend: str,
    precision: str,
    problem: omnitool.AffineProblem,
    y0: np.ndarray,
    params: np.ndarray,
    t_end: float,
    t_save: np.ndarray,
    rtol: float,
    atol: float,
    save_mode: str,
) -> omnitool.BatchResult:
    dtype = DTYPES[precision]
    return omnitool.solve_batch(
        problem,
        y0.astype(dtype),
        params.astype(dtype),
        t_span=(0.0, t_end),
        t_save=t_save,
        rtol=rtol,
        atol=atol,
        precision=precision,
        backend=backend,
        save_mode=save_mode,
    )


@pytest.mark.parametrize("save_mode", SAVE_MODES)
@pytest.mark.parametrize("pair_index", [0, 1], ids=["tol0", "tol1"])
@pytest.mark.parametrize("case", SMOOTH_CASES, ids=[c.name for c in SMOOTH_CASES])
def test_t14_smooth_problems(
    rodas5p_backend: str, precision: str, case: pa.AffineCase, pair_index: int, save_mode: str
) -> None:
    rtol, atol = TOLERANCE_PAIRS[precision][pair_index]
    t_save = pa.save_grid(case)
    y_ref = pa.reference_on_grid(case, t_save)
    unit = rtol * float(np.max(np.abs(y_ref))) + atol
    res = _run(
        rodas5p_backend,
        precision,
        case.problem,
        case.y0[None, :],
        case.params.reshape(1, case.problem.n_params),
        case.t_end,
        t_save,
        rtol,
        atol,
        save_mode,
    )
    assert res.status[0] == Status.SUCCESS, f"status {Status(int(res.status[0])).name}"
    assert res.y is not None
    err = np.abs(res.y[0].astype(np.float64) - y_ref)
    attempts = int(res.n_accepted[0]) + int(res.n_rejected[0])
    if save_mode == "dense" and case.name in DENSE_END_ONLY:
        units = float(np.max(err[-1])) / unit
        units_all = float(np.max(err)) / unit
        print(
            f"T14 {case.name} {precision} ({rtol:g}, {atol:g}) {save_mode}: "
            f"{units:.3g} units at t_end (not asserted: {units_all:.3g} over the grid), "
            f"{attempts} attempts"
        )
        assert units <= K_DENSE_END, (
            f"error at t_end {units:.3g} units exceeds {K_DENSE_END:g} (unit {unit:.3e})"
        )
        return
    units = float(np.max(err)) / unit
    print(
        f"T14 {case.name} {precision} ({rtol:g}, {atol:g}) {save_mode}: "
        f"{units:.3g} units, {attempts} attempts"
    )
    assert units <= K_SMOOTH, (
        f"max error {units:.3g} units exceeds {K_SMOOTH:g} (unit {unit:.3e}, "
        f"worst at save index {int(np.argmax(np.max(err, axis=1)))})"
    )


@pytest.mark.slow
@pytest.mark.parametrize("save_mode", SAVE_MODES)
@pytest.mark.parametrize("pair_index", [0, 1], ids=["tol0", "tol1"])
def test_t14_problem_d(
    rodas5p_backend: str, precision: str, pair_index: int, save_mode: str
) -> None:
    """D's five shifts as one batch, the bound checked per member with ``K = 200``."""
    rtol, atol = D_TOLERANCE_PAIRS[precision][pair_index]
    cases = pa.D_CASES
    t_save = pa.save_grid(cases[0])
    y0, params = pa.batch(cases)
    res = _run(
        rodas5p_backend,
        precision,
        cases[0].problem,
        y0,
        params,
        cases[0].t_end,
        t_save,
        rtol,
        atol,
        save_mode,
    )
    assert res.y is not None
    failures = []
    for m, case in enumerate(cases):
        y_ref = pa.reference_on_grid(case, t_save)
        unit = rtol * float(np.max(np.abs(y_ref))) + atol
        units = float(np.max(np.abs(res.y[m].astype(np.float64) - y_ref))) / unit
        attempts = int(res.n_accepted[m]) + int(res.n_rejected[m])
        status = Status(int(res.status[m])).name
        print(
            f"T14 {case.name} {precision} ({rtol:g}, {atol:g}) {save_mode}: "
            f"{units:.3g} units, {attempts} attempts, {status}"
        )
        if res.status[m] != Status.SUCCESS:
            failures.append(f"{case.name}: status {status}")
        elif not units <= K_D:
            failures.append(f"{case.name}: {units:.3g} units > {K_D:g} (unit {unit:.3e})")
    assert not failures, "; ".join(failures)
