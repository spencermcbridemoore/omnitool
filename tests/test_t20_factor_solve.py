"""T20 — factor-and-solve (``docs/PHASE1_SPEC.md`` §3.8, §7, §8).

The spec: "For every matrix ``M`` and right-hand side ``r`` of §7:
``max|M x − r| <= 2 n eps (norm_inf(M) max|x| + max|r|)``, evaluated in
float64 (measured at most 0.12 of ``n eps (...)``). ``TP`` and ``P3`` in
particular return the exact solution to ``4 eps``; an implementation without
pivoting returns ``x_1 = 0`` on ``TP``. The matrices ``[[1, 2], [2, 4]]`` and
the 3 × 3 zero matrix report a zero pivot."

Through the factor-and-solve entry point of ``tests/entry_points_rodas5p.py``
at both precisions. The residual is evaluated in float64 on the system as the
solver received it: the matrix and right-hand side cast to the run's dtype,
and ``x``, all promoted to float64; ``eps`` is the machine epsilon of the
run's dtype.

With ``pytest -s`` each matrix prints its residual as a ratio to
``n eps (norm_inf(M) max|x| + max|r|)`` (the spec measured at most 0.12),
and ``TP`` and ``P3`` print their error in units of ``eps max|x_exact|``.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

from entry_points_rodas5p import DTYPES, factor_solve_once
from omnitool import Status
from problems_affine import ZERO_PIVOT_MATRICES, lu_matrices, lu_rhs

LU_MATRICES = lu_matrices()
EXACT_NAMES = ("TP", "P3")


def _exact_solve(m: np.ndarray, r: np.ndarray) -> np.ndarray:
    """The exact solution of ``m x = r`` in rational arithmetic, rounded to float64.

    Every float is converted to ``Fraction`` exactly; Gaussian elimination
    with any nonzero pivot is then exact, so the pivot choice does not
    matter. Raises ``ZeroDivisionError`` if ``m`` is singular.
    """
    n = m.shape[0]
    a = [[Fraction(float(m[i, j])) for j in range(n)] + [Fraction(float(r[i]))] for i in range(n)]
    for k in range(n):
        p = next(i for i in range(k, n) if a[i][k] != 0)
        a[k], a[p] = a[p], a[k]
        for i in range(k + 1, n):
            f = a[i][k] / a[k][k]
            if f:
                a[i] = [a[i][j] - f * a[k][j] for j in range(n + 1)]
    x = [Fraction(0)] * n
    for i in reversed(range(n)):
        s = a[i][n] - sum((a[i][j] * x[j] for j in range(i + 1, n)), Fraction(0))
        x[i] = s / a[i][i]
    return np.array([float(v) for v in x], dtype=np.float64)


def _cast_system(m: np.ndarray, precision: str) -> tuple[np.ndarray, np.ndarray]:
    dtype = DTYPES[precision]
    return np.asarray(m, dtype=dtype), np.asarray(lu_rhs(m), dtype=dtype)


@pytest.mark.parametrize("name", list(LU_MATRICES))
def test_t20_residual(rodas5p_backend: str, precision: str, name: str) -> None:
    """``max|M x − r| <= 2 n eps (norm_inf(M) max|x| + max|r|)`` in float64."""
    dtype = DTYPES[precision]
    m, r = _cast_system(LU_MATRICES[name], precision)
    label = f"T20 {name} {precision}"

    x, status = factor_solve_once(rodas5p_backend, m, r, precision)
    assert status == Status.SUCCESS, f"{label}: status {status!r}, expected SUCCESS"
    assert x.dtype == dtype, f"{label}: x has dtype {x.dtype}"
    assert x.shape == r.shape, f"{label}: x has shape {x.shape}"

    n = m.shape[0]
    eps = float(np.finfo(dtype).eps)
    m64 = m.astype(np.float64)
    r64 = r.astype(np.float64)
    x64 = x.astype(np.float64)
    residual = float(np.max(np.abs(m64 @ x64 - r64)))
    norm_inf = float(np.max(np.sum(np.abs(m64), axis=1)))
    unit = n * eps * (norm_inf * float(np.max(np.abs(x64))) + float(np.max(np.abs(r64))))
    ratio = residual / unit
    print(f"\n{label}: residual {residual:.3e} = {ratio:.4f} of n eps (...) (spec: at most 0.12)")
    assert residual <= 2.0 * unit, (
        f"{label}: max|M x - r| = {residual:.3e} is {ratio:.4f} of n eps (...), bound 2"
    )


@pytest.mark.parametrize("name", EXACT_NAMES)
def test_t20_exact(rodas5p_backend: str, precision: str, name: str) -> None:
    """``TP`` and ``P3`` return the exact solution to ``4 eps``.

    The main session's reading of "return the exact solution to ``4 eps``":
    ``max|x − x_exact| <= 4 eps max|x_exact|``, with ``x_exact`` the exact
    rational solution of the system as the solver received it (the matrix
    and right-hand side cast to the run's dtype), rounded to float64.
    ``numpy.linalg.solve`` is not used for ``x_exact``: on ``cpu`` at FP64
    that would compare the solver with itself.

    ``TP`` is in the set because, in the spec's words, "an implementation
    without pivoting returns ``x_1 = 0`` on ``TP``"; that remark is the
    reason, not an assertion here.
    """
    dtype = DTYPES[precision]
    m, r = _cast_system(LU_MATRICES[name], precision)
    label = f"T20 exact {name} {precision}"

    x, status = factor_solve_once(rodas5p_backend, m, r, precision)
    assert status == Status.SUCCESS, f"{label}: status {status!r}, expected SUCCESS"
    assert x.dtype == dtype, f"{label}: x has dtype {x.dtype}"

    x_exact = _exact_solve(m, r)
    eps = float(np.finfo(dtype).eps)
    scale = float(np.max(np.abs(x_exact)))
    err = float(np.max(np.abs(x.astype(np.float64) - x_exact)))
    units = err / (eps * scale)
    print(f"\n{label}: max|x - x_exact| = {units:.4f} eps max|x_exact| (bound 4)")
    assert err <= 4.0 * eps * scale, (
        f"{label}: max|x - x_exact| = {err:.3e} = {units:.4f} eps max|x_exact| > 4"
    )


@pytest.mark.parametrize("name", list(ZERO_PIVOT_MATRICES))
def test_t20_zero_pivot(rodas5p_backend: str, precision: str, name: str) -> None:
    """``[[1, 2], [2, 4]]`` and the 3 × 3 zero matrix report a zero pivot."""
    m = ZERO_PIVOT_MATRICES[name]
    r = lu_rhs(m)
    label = f"T20 zero pivot {name} {precision}"

    _, status = factor_solve_once(rodas5p_backend, m, r, precision)
    print(f"\n{label}: status {Status(status).name}")
    assert status == Status.SINGULAR_MATRIX, (
        f"{label}: status {Status(status).name} ({status}), expected SINGULAR_MATRIX"
    )
