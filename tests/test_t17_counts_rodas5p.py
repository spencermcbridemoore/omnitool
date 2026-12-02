"""T17 — Rodas5P step, evaluation and factorisation counts (``docs/PHASE1_SPEC.md`` §8).

Attempts are ``n_accepted + n_rejected``. Every row of the spec's table at
both precisions (FP64 at ``(1e-7, 1e-9)``, FP32 at ``(1e-4, 1e-6)``), in the
default ``"clip"`` mode; the counter identities ``n_lu == attempts``,
``n_solve == 8 * attempts`` and ``n_fev == 8 * attempts + 2`` (automatic
``h0``: ``hinit`` costs two evaluations, spec §3.5); and the three
``"dense"`` rows at FP64, where the save grid sets no floor on the steps.

On ``cpu`` at FP64 the attempts of every row, the ``"dense"`` rows included,
are also asserted to lie within ``max(2, 1 %)`` of the spec's measured value
(the FP64 counts do not depend on the order of floating-point operations;
the margin was calibrated on one platform). Other backends and FP32 are held
to the ranges only.
"""

from __future__ import annotations

import pytest

from omnitool import Status
from omnitool.problem import BatchResult
from problems_affine import (
    D_CASES,
    D_SHIFTS,
    L_BY_DELTA,
    PR_CASES,
    S1,
    AffineCase,
    Q,
    solve_affine,
)

TOLERANCES = {"fp64": (1e-7, 1e-9), "fp32": (1e-4, 1e-6)}
D_BY_SHIFT = {float(s): c for s, c in zip(D_SHIFTS, D_CASES, strict=True)}

# (case, FP64 range, FP64 measured, FP32 range, FP32 measured), spec T17 table.
# The FP64 measured value is an integer: on cpu it is also asserted, to
# max(2, 1 %). The FP32 one is message text only.
ROWS: list[tuple[AffineCase, tuple[int, int], int, tuple[int, int], str]] = [
    (L_BY_DELTA[0.0], (50, 100), 56, (50, 100), "53"),
    (L_BY_DELTA[2.0], (60, 180), 100, (50, 100), "53"),
    (L_BY_DELTA[20.0], (420, 1260), 701, (150, 460), "256"),
    (L_BY_DELTA[200.0], (2800, 8300), 4627, (760, 2300), "1271-1273"),
    (S1, (190, 560), 310, (70, 210), "116-117"),
    (Q, (56, 170), 93, (50, 100), "56"),
    (PR_CASES[0], (40, 80), 44, (40, 80), "44-45"),
    (PR_CASES[1], (40, 80), 44, (40, 80), "44-45"),
    (PR_CASES[2], (40, 80), 44, (40, 80), "44-45"),
    (PR_CASES[3], (55, 170), 92, (40, 110), "60"),
    (D_BY_SHIFT[0.0], (68, 200), 113, (40, 100), "41"),
    (D_BY_SHIFT[0.1], (240, 730), 404, (40, 100), "55"),
    (D_BY_SHIFT[0.4], (160, 490), 271, (40, 100), "41"),
    (D_BY_SHIFT[1.0], (43, 130), 72, (40, 100), "41"),
    (D_BY_SHIFT[2.0], (40, 80), 43, (40, 100), "41"),
]


def _params():
    out = []
    for case, r64, m64, r32, m32 in ROWS:
        for precision, rng, measured in (("fp64", r64, m64), ("fp32", r32, m32)):
            name = f"{case.name}-{precision}"
            out.append(pytest.param(case, precision, rng, measured, id=name))
    return out


def _attempts(res: BatchResult) -> int:
    return int(res.n_accepted[0]) + int(res.n_rejected[0])


def _check_cpu_margin(
    backend: str, precision: str, att: int, measured: int | str, label: str
) -> None:
    """On cpu at FP64 only: ``|attempts - measured| <= max(2, 1 %)`` (spec T17)."""
    if backend != "cpu" or precision != "fp64":
        return
    assert isinstance(measured, int), label
    margin = max(2.0, 0.01 * measured)
    assert abs(att - measured) <= margin, (
        f"{label}: {att} attempts differ from the spec's measured {measured} by "
        f"{att - measured:+d}, beyond max(2, 1 %) = {margin:g}"
    )


def _check_identities(res: BatchResult, label: str, extra_fev: int) -> None:
    att = _attempts(res)
    assert res.status[0] == Status.SUCCESS, f"{label}: status {Status(res.status[0]).name}"
    assert res.n_lu[0] == att, f"{label}: n_lu {res.n_lu[0]} != attempts {att}"
    assert res.n_solve[0] == 8 * att, f"{label}: n_solve {res.n_solve[0]} != 8 * {att}"
    assert res.n_fev[0] == 8 * att + extra_fev, (
        f"{label}: n_fev {res.n_fev[0]} != 8 * {att} + {extra_fev}"
    )
    acc, rej = int(res.n_accepted[0]), int(res.n_rejected[0])
    assert rej <= 0.4 * acc, (
        f"{label}: n_rejected {rej} > 0.4 * n_accepted {acc} (ratio {rej / acc:.3f}, "
        f"spec largest measured 0.24)"
    )


@pytest.mark.parametrize(("case", "precision", "rng", "measured"), _params())
def test_counts_clip(
    rodas5p_backend: str,
    case: AffineCase,
    precision: str,
    rng: tuple[int, int],
    measured: int | str,
) -> None:
    rtol, atol = TOLERANCES[precision]
    res = solve_affine(rodas5p_backend, case, precision=precision, rtol=rtol, atol=atol)
    label = f"{case.name} {precision}"
    att = _attempts(res)
    lo, hi = rng
    assert lo <= att <= hi, (
        f"{label}: {att} attempts outside [{lo}, {hi}] (spec measured {measured})"
    )
    _check_cpu_margin(rodas5p_backend, precision, att, measured, label)
    _check_identities(res, label, extra_fev=2)


@pytest.mark.parametrize(
    ("case", "rng", "measured"),
    [
        pytest.param(L_BY_DELTA[0.0], (21, 63), 35, id="L_delta0"),
        pytest.param(S1, (170, 520), 288, id="S1"),
        pytest.param(D_BY_SHIFT[2.0], (4, 15), 6, id="D_s2"),
    ],
)
def test_counts_dense_fp64(
    rodas5p_backend: str, case: AffineCase, rng: tuple[int, int], measured: int
) -> None:
    res = solve_affine(
        rodas5p_backend, case, precision="fp64", rtol=1e-7, atol=1e-9, save_mode="dense"
    )
    label = f"{case.name} dense fp64"
    att = _attempts(res)
    lo, hi = rng
    assert lo <= att <= hi, (
        f"{label}: {att} attempts outside [{lo}, {hi}] (spec measured {measured})"
    )
    _check_cpu_margin(rodas5p_backend, "fp64", att, measured, label)
    _check_identities(res, label, extra_fev=2)


def test_fev_with_given_h0(rodas5p_backend: str, precision: str) -> None:
    """With ``h0`` given, ``hinit`` is not called and costs nothing."""
    rtol, atol = TOLERANCES[precision]
    res = solve_affine(
        rodas5p_backend, L_BY_DELTA[2.0], precision=precision, rtol=rtol, atol=atol, h0=0.01
    )
    _check_identities(res, f"L_delta2 {precision} h0=0.01", extra_fev=0)
