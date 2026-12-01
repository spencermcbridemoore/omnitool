"""T12 — Rodas5P error-estimator scaling and non-vanishing, one step (``docs/PHASE1_SPEC.md`` §8).

The estimate ``est = max|U_8|`` must scale as ``h^5``, must bound the true
one-step error, and must not vanish on a linear constant-coefficient problem
(L with ``Delta = 2`` and ``Delta = 0``) or on a pure quadrature (Q). The
FP32 variant compares the FP32 and FP64 estimates on L with ``Delta = 2``.
"""

from __future__ import annotations

import numpy as np
import pytest

from entry_points_rodas5p import one_step
from problems_affine import L_BY_DELTA, AffineCase, Q

H_VALUES = (0.5, 0.25, 0.125, 0.0625, 0.03125)
CASES = [pytest.param(c, id=c.name) for c in (L_BY_DELTA[2.0], L_BY_DELTA[0.0], Q)]


@pytest.mark.parametrize("case", CASES)
def test_estimator_scaling_and_bound(rodas5p_backend: str, case: AffineCase) -> None:
    est, true = [], []
    for h in H_VALUES:
        y1, u = one_step(rodas5p_backend, case, h, "fp64")
        y_exact = case.reference(np.array([h]))[0]
        est.append(float(np.max(np.abs(u[7]))))
        true.append(float(np.max(np.abs(y1 - y_exact))))
    for i in range(len(H_VALUES) - 1):
        ratio = np.log2(est[i] / est[i + 1])
        assert 4.5 <= ratio <= 5.5, (
            f"{case.name} h={H_VALUES[i]}: log2 ratio {ratio:.3f} "
            f"(spec 5.02-5.43 on L, 4.97-5.00 on Q), est={est}"
        )
    for h, e, t in zip(H_VALUES, est, true, strict=True):
        assert e >= t, f"{case.name} h={h}: estimate {e:.3e} below true error {t:.3e}"
        assert e > 1e-12, f"{case.name} h={h}: estimate {e:.3e} has vanished (spec min 6.2e-12)"


def test_estimator_fp32_matches_fp64(rodas5p_backend: str) -> None:
    case = L_BY_DELTA[2.0]
    for h in (1.0, 0.5, 0.25):
        _, u32 = one_step(rodas5p_backend, case, h, "fp32")
        _, u64 = one_step(rodas5p_backend, case, h, "fp64")
        assert u32.dtype == np.float32
        assert u64.dtype == np.float64
        e32 = float(np.max(np.abs(u32[7].astype(np.float64))))
        e64 = float(np.max(np.abs(u64[7])))
        rel = abs(e32 - e64) / e64
        assert rel <= 0.10, (
            f"h={h}: est_fp32 {e32:.4e} vs est_fp64 {e64:.4e}, relative difference "
            f"{100 * rel:.2f} % (bound 10 %, spec measured 0.1 %, 0.1 %, 2.2 %)"
        )
