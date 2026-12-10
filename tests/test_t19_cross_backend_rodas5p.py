"""T19, device half — GPU-vs-CPU agreement for Rodas5P (``docs/PHASE1_SPEC.md`` §8).

"For every run of T14, each device backend agrees with ``cpu`` to
``max|Δy| <= 2 * K * unit`` and
``|attempts − attempts_cpu| <= max(3, 0.05 * attempts_cpu)``. For PR with
``lambda = 1e5`` in ``"dense"`` mode only the value at ``t_end`` is compared,
as in T14 ... Bitwise equality across backends is not asserted."

The runs, the tolerance pairs, ``K`` and ``unit`` are T14's, imported from
``tests/test_t14_tolerance_rodas5p.py`` so that the two cannot drift apart:
``unit = rtol * ymax + atol`` with ``ymax = max|y_ref|`` over the member's
save grid, ``K = 10`` for L, S1, Q and PR and ``K = 200`` for D. The two
bounds were never calibrated on a device (spec §8); they are asserted as
printed, and a failure is reported to the spec owner, not adjusted here.

The static half of T19 (the reference imports nothing of the backends) is in
``tests/test_t18_status_rodas5p.py``. With no device backend registered, no
device present, or the device backend excluded by ``--backend``, the
comparison is skipped, not xfailed, as in ``tests/test_t9_cross_backend.py``.

Each test prints the gap as a fraction of ``2 * K * unit`` and the attempt
counts of the two backends (``pytest -s``, or ``-rA``).
"""

from __future__ import annotations

import numpy as np
import pytest

import omnitool.backends
import problems_affine as pa
from conftest import cuda_available
from omnitool import Status
from test_t14_tolerance_rodas5p import (
    D_TOLERANCE_PAIRS,
    DENSE_END_ONLY,
    K_D,
    K_DENSE_END,
    K_SMOOTH,
    SAVE_MODES,
    SMOOTH_CASES,
    TOLERANCE_PAIRS,
    _run,
)

DEVICE_BACKENDS = [b for b in omnitool.backends.available("rodas5p") if b != "cpu"]
if not DEVICE_BACKENDS:
    pytest.skip(
        "no device backend implements rodas5p (T19 cross-backend)", allow_module_level=True
    )


@pytest.fixture(params=[pytest.param(b, marks=pytest.mark.gpu) for b in DEVICE_BACKENDS])
def device_backend(request: pytest.FixtureRequest) -> str:
    name = request.param
    wanted = request.config.getoption("--backend")
    if wanted and name not in wanted:
        pytest.skip(f"{name} excluded by --backend")
    if name == "cuda" and not cuda_available():
        pytest.skip("no CUDA device or CuPy not installed")
    return name


def _attempts(res: omnitool.BatchResult, m: int) -> int:
    return int(res.n_accepted[m]) + int(res.n_rejected[m])


def _attempt_bound(n_cpu: int) -> float:
    return max(3.0, 0.05 * n_cpu)


@pytest.mark.parametrize("save_mode", SAVE_MODES)
@pytest.mark.parametrize("pair_index", [0, 1], ids=["tol0", "tol1"])
@pytest.mark.parametrize("case", SMOOTH_CASES, ids=[c.name for c in SMOOTH_CASES])
def test_t19_smooth_problems(
    device_backend: str, precision: str, case: pa.AffineCase, pair_index: int, save_mode: str
) -> None:
    rtol, atol = TOLERANCE_PAIRS[precision][pair_index]
    t_save = pa.save_grid(case)
    y_ref = pa.reference_on_grid(case, t_save)
    unit = rtol * float(np.max(np.abs(y_ref))) + atol
    args = (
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
    cpu = _run("cpu", *args)
    dev = _run(device_backend, *args)
    assert cpu.status[0] == Status.SUCCESS, f"cpu: status {Status(int(cpu.status[0])).name}"
    assert dev.status[0] == Status.SUCCESS, (
        f"{device_backend}: status {Status(int(dev.status[0])).name}"
    )
    assert cpu.y is not None
    assert dev.y is not None
    diff = np.abs(dev.y[0].astype(np.float64) - cpu.y[0].astype(np.float64))
    end_only = save_mode == "dense" and case.name in DENSE_END_ONLY
    k = K_DENSE_END if end_only else K_SMOOTH
    gap = float(np.max(diff[-1])) if end_only else float(np.max(diff))
    bound = 2.0 * k * unit
    n_cpu, n_dev = _attempts(cpu, 0), _attempts(dev, 0)
    print(
        f"T19 {case.name} {precision} ({rtol:g}, {atol:g}) {save_mode}: gap "
        f"{gap / bound:.3g} of 2 K unit{' at t_end only' if end_only else ''}; attempts "
        f"{n_dev} on {device_backend}, {n_cpu} on cpu ({n_dev - n_cpu:+d}, "
        f"allowed {_attempt_bound(n_cpu):g})"
    )
    assert gap <= bound, (
        f"{device_backend} vs cpu: max|dy| = {gap:.3e} is {gap / bound:.3g} of "
        f"2 * {k:g} * unit = {bound:.3e}"
    )
    assert abs(n_dev - n_cpu) <= _attempt_bound(n_cpu), (
        f"{device_backend} made {n_dev} attempts, cpu {n_cpu}: difference {n_dev - n_cpu:+d} "
        f"beyond max(3, 5 %) = {_attempt_bound(n_cpu):g}"
    )


@pytest.mark.slow
@pytest.mark.parametrize("save_mode", SAVE_MODES)
@pytest.mark.parametrize("pair_index", [0, 1], ids=["tol0", "tol1"])
def test_t19_problem_d(
    device_backend: str, precision: str, pair_index: int, save_mode: str
) -> None:
    """D's five shifts as one batch, as in T14, each member held to both bounds."""
    rtol, atol = D_TOLERANCE_PAIRS[precision][pair_index]
    cases = pa.D_CASES
    t_save = pa.save_grid(cases[0])
    y0, params = pa.batch(cases)
    args = (precision, cases[0].problem, y0, params, cases[0].t_end, t_save, rtol, atol, save_mode)
    cpu = _run("cpu", *args)
    dev = _run(device_backend, *args)
    assert cpu.y is not None
    assert dev.y is not None
    failures = []
    for m, case in enumerate(cases):
        y_ref = pa.reference_on_grid(case, t_save)
        unit = rtol * float(np.max(np.abs(y_ref))) + atol
        bound = 2.0 * K_D * unit
        gap = float(np.max(np.abs(dev.y[m].astype(np.float64) - cpu.y[m].astype(np.float64))))
        n_cpu, n_dev = _attempts(cpu, m), _attempts(dev, m)
        print(
            f"T19 {case.name} {precision} ({rtol:g}, {atol:g}) {save_mode}: gap "
            f"{gap / bound:.3g} of 2 K unit; attempts {n_dev} on {device_backend}, {n_cpu} on "
            f"cpu ({n_dev - n_cpu:+d}, allowed {_attempt_bound(n_cpu):g})"
        )
        if cpu.status[m] != Status.SUCCESS or dev.status[m] != Status.SUCCESS:
            failures.append(
                f"{case.name}: status {Status(int(dev.status[m])).name} on {device_backend}, "
                f"{Status(int(cpu.status[m])).name} on cpu"
            )
            continue
        if not gap <= bound:
            failures.append(
                f"{case.name}: max|dy| = {gap:.3e} is {gap / bound:.3g} of 2 * {K_D:g} * unit"
            )
        if abs(n_dev - n_cpu) > _attempt_bound(n_cpu):
            failures.append(
                f"{case.name}: {n_dev} attempts on {device_backend}, {n_cpu} on cpu, beyond "
                f"max(3, 5 %) = {_attempt_bound(n_cpu):g}"
            )
    assert not failures, "; ".join(failures)
