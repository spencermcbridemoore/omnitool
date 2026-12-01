"""T15 — Rodas5P dense-output accuracy (``docs/PHASE1_SPEC.md`` §8, §3.6).

One step from ``y0`` of size ``h``, then the quartic continuous extension at
``theta in {0.25, 0.5, 0.75}``. The error ratios are asserted at FP64 and
the bitwise endpoint values at both precisions (orchestrator ruling: the
spec names no precision for T15).
"""

from __future__ import annotations

import numpy as np
import pytest

from entry_points_rodas5p import dense_once, one_step
from problems_affine import L_BY_DELTA, S1, AffineCase

H_VALUES = (0.4, 0.2, 0.1, 0.05)
THETAS = (0.25, 0.5, 0.75)
CASES = [pytest.param(c, id=c.name) for c in (L_BY_DELTA[2.0], S1)]


@pytest.mark.parametrize("case", CASES)
def test_dense_error_ratio_fp64(rodas5p_backend: str, case: AffineCase) -> None:
    errs = []
    for h in H_VALUES:
        _, dense = dense_once(rodas5p_backend, case, h, THETAS, "fp64")
        ref = case.reference(np.array([th * h for th in THETAS]))
        errs.append(float(np.max(np.abs(dense - ref))))
    for i in range(len(H_VALUES) - 1):
        ratio = errs[i] / errs[i + 1]
        assert ratio >= 2**4.5, (
            f"{case.name} h={H_VALUES[i]}: e(h)/e(h/2) = {ratio:.2f} < 2^4.5 "
            f"(spec 31-32 on L, 46-78 on S1), errors {errs}"
        )


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("h", H_VALUES)
def test_dense_endpoints_bitwise(
    rodas5p_backend: str, precision: str, case: AffineCase, h: float
) -> None:
    y1, dense = dense_once(rodas5p_backend, case, h, (0.0, 1.0), precision)
    y1_step, _ = one_step(rodas5p_backend, case, h, precision)
    y0 = np.asarray(case.y0, dtype=y1.dtype)
    assert np.array_equal(y1, y1_step), "one step is deterministic"
    assert dense.dtype == y1.dtype
    assert np.array_equal(dense[0], y0), f"dense(0) = {dense[0]} != y_n = {y0}"
    assert np.array_equal(dense[1], y1), f"dense(1) = {dense[1]} != y_n+1 = {y1}"
