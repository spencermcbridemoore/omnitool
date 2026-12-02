"""T13 — Rodas5P stiff accuracy and L-stability on Prothero–Robinson (``docs/PHASE1_SPEC.md`` §8).

(a) Stiff order at FP64 with a fixed step, on the manifold, ``lambda = 1e5``
(saving at ``(0, 2)`` only, as the spec states and as in T11). (b) L-stability:
one step from ``y0 = 1`` far off the manifold. (c) One huge step on the
manifold. (b) and (c) run at both precisions through the one-step entry
point.
"""

from __future__ import annotations

import numpy as np
import pytest

from entry_points_rodas5p import one_step
from problems_affine import make_pr_case, solve_affine

N_STEPS = (8, 16, 32, 64, 128)


def test_stiff_order_fp64(rodas5p_backend: str) -> None:
    case = make_pr_case(1e5)
    errs = []
    for n in N_STEPS:
        res = solve_affine(
            rodas5p_backend,
            case,
            precision="fp64",
            t_save=np.array([0.0, case.t_end]),
            fixed_step=case.t_end / n,
            rtol=1e-4,
            atol=1e-6,
        )
        assert res.status[0] == 0, f"N={n}: status {res.status[0]}"
        assert res.n_accepted[0] == n, f"N={n}: {res.n_accepted[0]} steps"
        assert res.y is not None
        errs.append(abs(float(res.y[0, -1, 0]) - np.sin(case.t_end)))
    for i in range(len(N_STEPS) - 1):
        ratio = np.log2(errs[i] / errs[i + 1])
        assert ratio >= 2.5, (
            f"N={N_STEPS[i]}->{N_STEPS[i + 1]}: log2 ratio {ratio:.3f} "
            f"(spec 3.02-3.04), errors {errs}"
        )
    assert errs[0] < 1e-8, f"err(N=8) = {errs[0]:.3e} (spec 9.8e-10)"
    assert errs[-1] < 1e-12, f"err(N=128) = {errs[-1]:.3e} (spec 2.2e-13)"


@pytest.mark.parametrize(
    ("lam", "h", "bound", "measured"),
    [
        pytest.param(1e6, 1.0, 1e-4, "1.25e-5", id="lam1e6-h1"),
        pytest.param(1e5, 0.1, 1e-2, "1.25e-3", id="lam1e5-h0.1"),
    ],
)
def test_l_stability_off_manifold(
    rodas5p_backend: str, precision: str, lam: float, h: float, bound: float, measured: str
) -> None:
    case = make_pr_case(lam, y0=1.0)
    y1, _ = one_step(rodas5p_backend, case, h, precision)
    err = abs(float(y1[0]) - np.sin(h))
    assert err <= bound, (
        f"lambda={lam:g}, h={h}, {precision}: |y1 - sin h| = {err:.3e} > {bound:g} "
        f"(spec measured {measured})"
    )


def test_huge_step_on_manifold(rodas5p_backend: str, precision: str) -> None:
    case = make_pr_case(1e6)
    y1, _ = one_step(rodas5p_backend, case, 1.0, precision)
    err = abs(float(y1[0]) - np.sin(1.0))
    assert err <= 1e-6, (
        f"lambda=1e6, h=1, {precision}: |y1 - sin h| = {err:.3e} > 1e-6 "
        f"(spec measured 2.9e-9 at FP64, 3.2e-8 at FP32)"
    )
