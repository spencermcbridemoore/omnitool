"""T11 — Rodas5P convergence slope with a fixed step, on S1 and PR (``docs/PHASE1_SPEC.md`` §8).

FP64 is the order test: the endpoint error must fall as ``h^5``. FP32 is a
precision-consistency test against FP64 at the same steps; no FP32 slope is
asserted. Fixed-step runs save at ``(0, T)`` only, as the spec states: a
finer save grid would adjust steps to the save times in ``"clip"`` mode, so
they would no longer be uniform (the slopes then drop to 4.75 on S1 and 2.10
on PR).
"""

from __future__ import annotations

import numpy as np
import pytest

from problems_affine import S1, AffineCase, make_pr_case, reference_on_grid, solve_affine

PR1 = make_pr_case(1.0)  # on the manifold, y0 = 0
EPS32 = 2.0**-23
# Fixed-step runs: the tolerances only feed the (still computed) error norm.
TOLS = {"rtol": 1e-4, "atol": 1e-6}


def _endpoints(
    backend: str, case: AffineCase, precision: str, n_steps: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray]:
    """``(h, y(T))`` per step count, ``y`` upcast to float64."""
    hs, ys = [], []
    for n in n_steps:
        h = case.t_end / n
        res = solve_affine(
            backend,
            case,
            precision=precision,
            t_save=np.array([0.0, case.t_end]),
            fixed_step=h,
            **TOLS,
        )
        assert res.status[0] == 0, f"{case.name} N={n}: status {res.status[0]}"
        assert res.n_rejected[0] == 0, f"{case.name} N={n}: {res.n_rejected[0]} rejections"
        assert res.n_accepted[0] == n, f"{case.name} N={n}: {res.n_accepted[0]} steps"
        assert res.y is not None
        hs.append(h)
        ys.append(res.y[0, -1].astype(np.float64))
    return np.array(hs), np.array(ys)


def _slope(hs: np.ndarray, errs: np.ndarray) -> float:
    return float(np.polyfit(np.log(hs), np.log(errs), 1)[0])


def test_convergence_slope_s1_fp64(rodas5p_backend: str) -> None:
    n_steps = (80, 160, 320, 640, 1280)
    y_ref = reference_on_grid(S1, np.array([S1.t_end]))[0]
    hs, ys = _endpoints(rodas5p_backend, S1, "fp64", n_steps)
    errs = np.max(np.abs(ys - y_ref), axis=1)
    slope = _slope(hs, errs)
    assert 4.5 <= slope <= 5.5, f"S1 slope {slope:.3f} (spec 4.84), errors {errs}"
    assert errs[-1] < 1e-10, f"S1 err(N=1280) = {errs[-1]:.3e} (spec 1.4e-11)"


def test_convergence_slope_pr_fp64(rodas5p_backend: str) -> None:
    n_steps = (8, 16, 32, 64, 128)
    hs, ys = _endpoints(rodas5p_backend, PR1, "fp64", n_steps)
    errs = np.abs(ys[:, 0] - np.sin(PR1.t_end))
    slope = _slope(hs, errs)
    assert 4.5 <= slope <= 5.5, f"PR lambda=1 slope {slope:.3f} (spec 5.04), errors {errs}"


@pytest.mark.parametrize("case", [pytest.param(c, id=c.name) for c in (S1, PR1)])
def test_precision_consistency_fp32(rodas5p_backend: str, case: AffineCase) -> None:
    n_steps = (40, 80, 160, 320)
    ymax = float(np.max(np.abs(reference_on_grid(case))))
    _, y32 = _endpoints(rodas5p_backend, case, "fp32", n_steps)
    _, y64 = _endpoints(rodas5p_backend, case, "fp64", n_steps)
    gap = np.max(np.abs(y32 - y64), axis=1)
    bound = 300 * EPS32 * max(1.0, ymax)
    assert np.all(gap <= bound), (
        f"{case.name}: FP32/FP64 gap {gap / (EPS32 * max(1.0, ymax))} eps32 at N={n_steps}, "
        f"bound 300 (spec measured at most 46)"
    )
