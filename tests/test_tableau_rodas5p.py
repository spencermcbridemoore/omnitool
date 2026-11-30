"""T10 — tableau identities for the Rodas5P transcription.

The coefficients are decimals from a numerical optimisation (ADR 0007), so
unlike the DOPRI5 tableau they cannot satisfy their order conditions
exactly. Everything structural is still asserted exactly, in ``Fraction``
arithmetic on the transcribed decimals, and the order conditions are
asserted to the tolerances of ``docs/PHASE1_SPEC.md`` §8, T10.

The checks are written from the paper, not from the Julia code the numbers
were copied from: G. Steinebach, BIT Numer. Math. 63:27 (2023). Its Table 2
lists the 17 order conditions up to order 5 for ODE problems, with the
abbreviations of its eqs. (2.1)–(2.2),

    β_ij = α_ij + γ_ij,  β_ij = 0 for i < j,  β_ii = γ_ii = γ,
    β_i = Σ_{j<=i} β_ij,     α_i = Σ_{j<i} α_ij,

"the sums in the tables are formed over all possible indices". The
transcribed arrays are in the transformed form of Hairer & Wanner II,
eq. (IV.7.25), and are converted back first:

    Γ = (I/γ − C)^{-1},  α = a Γ,  β = α + Γ,
    m = (a[8,1..7], 1),  b = m Γ,  m_hat = (a[7,1..6], 1, 0),  b_hat = m_hat Γ.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from fractions import Fraction as F

import numpy as np
import pytest

from omnitool.tableaus import rodas5p as tab

S = tab.N_STAGES

Vec = list[F]
Mat = list[list[F]]

# --------------------------------------------------------------------------
# Exact linear algebra on Fractions
# --------------------------------------------------------------------------


def _matmul(x: Mat, y: Mat) -> Mat:
    return [
        [sum((x[i][k] * y[k][j] for k in range(len(y))), F(0)) for j in range(len(y[0]))]
        for i in range(len(x))
    ]


def _matvec(x: Mat, v: Vec) -> Vec:
    return [sum((xi * vi for xi, vi in zip(row, v, strict=True)), F(0)) for row in x]


def _vecmat(v: Vec, x: Mat) -> Vec:
    return [sum((v[i] * x[i][j] for i in range(len(v))), F(0)) for j in range(len(x[0]))]


def _dot(v: Vec, w: Vec) -> F:
    return sum((vi * wi for vi, wi in zip(v, w, strict=True)), F(0))


def _mul(v: Vec, w: Vec) -> Vec:
    return [vi * wi for vi, wi in zip(v, w, strict=True)]


def _inverse(x: Mat) -> Mat:
    """Gauss–Jordan inverse of a square matrix, exact; no structure assumed."""
    n = len(x)
    aug = [[*row, *(F(int(i == j)) for j in range(n))] for i, row in enumerate(x)]
    for col in range(n):
        piv = next(r for r in range(col, n) if aug[r][col] != 0)
        aug[col], aug[piv] = aug[piv], aug[col]
        p = aug[col][col]
        aug[col] = [v / p for v in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                f = aug[r][col]
                aug[r] = [v - f * w for v, w in zip(aug[r], aug[col], strict=True)]
    return [row[n:] for row in aug]


# --------------------------------------------------------------------------
# The transcription, and its standard form
# --------------------------------------------------------------------------

GAMMA = tab.GAMMA
A_T: Mat = [list(row) for row in tab.A]  # the spec's `a`
C_T: Mat = [list(row) for row in tab.C]  # the spec's `C`
C_NODES: Vec = list(tab.C_NODES)  # the spec's `c`
D: Vec = list(tab.D)
H: Mat = [list(row) for row in tab.H]

GAMMA_M: Mat = _inverse([[F(int(i == j)) / GAMMA - C_T[i][j] for j in range(S)] for i in range(S)])
ALPHA: Mat = _matmul(A_T, GAMMA_M)
BETA: Mat = [[ALPHA[i][j] + GAMMA_M[i][j] for j in range(S)] for i in range(S)]
M: Vec = [*A_T[7][:7], F(1)]
B: Vec = _vecmat(M, GAMMA_M)
M_HAT: Vec = [*A_T[6][:6], F(1), F(0)]
B_HAT: Vec = _vecmat(M_HAT, GAMMA_M)

TOL_ORDER = F(1, 10**13)  # spec T10: 1e-13
TOL_DENSE = F(1, 10**12)  # spec T10: 1e-12

# --------------------------------------------------------------------------
# Table 2 of the paper: order conditions up to order 5 for ODE problems
# --------------------------------------------------------------------------

AL: Vec = [sum(row, F(0)) for row in ALPHA]  # α_i
BE: Vec = [sum(row, F(0)) for row in BETA]  # β_i, diagonal included
ONE: Vec = [F(1)] * S


def _al(p: int) -> Vec:
    return [x**p for x in AL]


# (number, order, left-hand side as the vector Φ with Σ b_i Φ_i, right-hand side)
TABLE_2: list[tuple[int, int, Vec, F]] = [
    # Σ b_i = 1
    (1, 1, ONE, F(1)),
    # Σ b_i β_i = 1/2
    (2, 2, BE, F(1, 2)),
    # Σ b_i α_i² = 1/3
    (3, 3, _al(2), F(1, 3)),
    # Σ b_i β_ij β_j = 1/6
    (4, 3, _matvec(BETA, BE), F(1, 6)),
    # Σ b_i α_i³ = 1/4
    (5, 4, _al(3), F(1, 4)),
    # Σ b_i α_i α_ij β_j = 1/8
    (6, 4, _mul(AL, _matvec(ALPHA, BE)), F(1, 8)),
    # Σ b_i β_ij α_j² = 1/12
    (7, 4, _matvec(BETA, _al(2)), F(1, 12)),
    # Σ b_i β_ij β_jk β_k = 1/24
    (8, 4, _matvec(BETA, _matvec(BETA, BE)), F(1, 24)),
    # Σ b_i α_i⁴ = 1/5
    (9, 5, _al(4), F(1, 5)),
    # Σ b_i α_i² α_ij β_j = 1/10
    (10, 5, _mul(_al(2), _matvec(ALPHA, BE)), F(1, 10)),
    # Σ b_i α_ij β_j α_ik β_k = 1/20
    (11, 5, _mul(_matvec(ALPHA, BE), _matvec(ALPHA, BE)), F(1, 20)),
    # Σ b_i α_i α_ij α_j² = 1/15
    (12, 5, _mul(AL, _matvec(ALPHA, _al(2))), F(1, 15)),
    # Σ b_i α_i α_ij β_jk β_k = 1/30
    (13, 5, _mul(AL, _matvec(ALPHA, _matvec(BETA, BE))), F(1, 30)),
    # Σ b_i β_ij α_j³ = 1/20
    (14, 5, _matvec(BETA, _al(3)), F(1, 20)),
    # Σ b_i β_ij α_j α_jk β_k = 1/40
    (15, 5, _matvec(BETA, _mul(AL, _matvec(ALPHA, BE))), F(1, 40)),
    # Σ b_i β_ij β_jk α_k² = 1/60
    (16, 5, _matvec(BETA, _matvec(BETA, _al(2))), F(1, 60)),
    # Σ b_i β_ij β_jk β_kl β_l = 1/120
    (17, 5, _matvec(BETA, _matvec(BETA, _matvec(BETA, BE))), F(1, 120)),
]


def residual(weights: Vec, number: int, theta: F = F(1)) -> F:
    """Σ w_i Φ_i − θ^order · rhs for condition ``number`` of Table 2."""
    no, order, phi, rhs = TABLE_2[number - 1]
    assert no == number
    return _dot(weights, phi) - theta**order * rhs


def test_table_2_is_complete() -> None:
    """17 conditions: 1, 1, 2, 4 and 9 of orders 1 to 5, as many as rooted trees."""
    assert [no for no, _, _, _ in TABLE_2] == list(range(1, 18))
    orders = [order for _, order, _, _ in TABLE_2]
    assert [orders.count(p) for p in range(1, 6)] == [1, 1, 2, 4, 9]


# --------------------------------------------------------------------------
# T10: structure, exactly
# --------------------------------------------------------------------------


def test_shapes() -> None:
    assert S == 8
    assert tab.ORDER == 5
    assert tab.ORDER_EMBEDDED == 4
    assert len(A_T) == len(C_T) == len(C_NODES) == len(D) == S
    assert all(len(row) == S for row in A_T)
    assert all(len(row) == S for row in C_T)
    assert len(H) == tab.N_DENSE == 3
    assert all(len(row) == S for row in H)


def test_transformed_arrays_are_strictly_lower_triangular() -> None:
    """`a` and `C` are strictly lower triangular; the eighth column of `C` is zero."""
    for i in range(S):
        for j in range(i, S):
            assert A_T[i][j] == 0, f"a[{i}][{j}]"
            assert C_T[i][j] == 0, f"C[{i}][{j}]"
    assert all(row[S - 1] == 0 for row in C_T)


def test_gamma_matrix_is_lower_triangular_with_diagonal_gamma() -> None:
    for i in range(S):
        assert GAMMA_M[i][i] == GAMMA, f"Γ[{i}][{i}] = {GAMMA_M[i][i]}"
        for j in range(i + 1, S):
            assert GAMMA_M[i][j] == 0, f"Γ[{i}][{j}]"


def test_alpha_is_strictly_lower_triangular() -> None:
    for i in range(S):
        for j in range(i, S):
            assert ALPHA[i][j] == 0, f"α[{i}][{j}]"


def test_row_sums_of_alpha_equal_c() -> None:
    """|Σ_j α_ij − c_i| <= 1e-13 for every row (spec: measured 4.0e-15)."""
    for i in range(S):
        assert abs(AL[i] - C_NODES[i]) <= TOL_ORDER, f"row {i}: {float(AL[i] - C_NODES[i]):.3e}"


def test_row_sums_of_gamma_equal_d() -> None:
    """|Σ_j Γ_ij − d_i| <= 1e-13 for every row (spec: measured 2.4e-15)."""
    for i in range(S):
        diff = sum(GAMMA_M[i], F(0)) - D[i]
        assert abs(diff) <= TOL_ORDER, f"row {i}: {float(diff):.3e}"


def test_rows_6_7_8_of_a() -> None:
    """Rows 6–8 share entries 1–5, and a[7,6] = a[8,6] = a[8,7] = 1 exactly."""
    assert A_T[5][:5] == A_T[6][:5] == A_T[7][:5]
    assert A_T[6][5] == 1
    assert A_T[7][5] == 1
    assert A_T[7][6] == 1


def test_stiff_accuracy() -> None:
    """b_i = β[8,i] and b_hat_i = β[7,i] exactly: the paper's (3.1) and (3.2)."""
    assert BETA[7] == B
    assert BETA[6] == B_HAT
    assert B[7] == GAMMA
    assert B_HAT[6] == GAMMA
    assert B_HAT[7] == 0


def test_stage_coupling_of_last_rows() -> None:
    """The paper's (3.3): α[8,i] = β[7,i], i = 1..7, and α[7,i] = β[6,i], i = 1..6."""
    assert ALPHA[7][:7] == BETA[6][:7]
    assert ALPHA[6][:6] == BETA[5][:6]


# --------------------------------------------------------------------------
# T10: order conditions, to the spec's tolerances
# --------------------------------------------------------------------------


@pytest.mark.parametrize("number", range(1, 18))
def test_order_conditions_b(number: int) -> None:
    """The 17 conditions of Table 2 hold for b to 1e-13 (spec: measured 5.5e-15)."""
    res = residual(B, number)
    assert abs(res) <= TOL_ORDER, f"condition {number}: residual {float(res):.3e}"


@pytest.mark.parametrize("number", range(1, 9))
def test_order_conditions_b_hat(number: int) -> None:
    """Conditions 1–8 hold for b_hat to 1e-13 (spec: measured 4.0e-15)."""
    res = residual(B_HAT, number)
    assert abs(res) <= TOL_ORDER, f"condition {number}: residual {float(res):.3e}"


def test_b_hat_fails_condition_9() -> None:
    """The embedded order is exactly 4: condition 9 fails by >= 1e-3 (measured 7.3e-3)."""
    assert abs(residual(B_HAT, 9)) >= F(1, 10**3)


# --------------------------------------------------------------------------
# T10: stability functions, in float64 from the same data
# --------------------------------------------------------------------------

BETA_F = np.array([[float(x) for x in row] for row in BETA], dtype=np.float64)
B_F = np.array([float(x) for x in B], dtype=np.float64)
B_HAT_F = np.array([float(x) for x in B_HAT], dtype=np.float64)


def stability(weights: np.ndarray, z: np.ndarray) -> np.ndarray:
    """R(z) = 1 + z wᵀ (I − z β)^{-1} 1 at every entry of ``z``."""
    z = np.asarray(z, dtype=np.complex128).reshape(-1)
    mats = np.eye(S)[None, :, :] - z[:, None, None] * BETA_F[None, :, :]
    x = np.linalg.solve(mats, np.ones((z.size, S, 1), dtype=np.complex128))[..., 0]
    return 1.0 + z * (x @ weights)


def test_stability_far_left() -> None:
    """|R(−1e8)| <= 1e-6 and |R_hat(−1e8)| <= 1e-7 (measured 1.25e-7, 2.2e-9)."""
    z = np.array([-1e8])
    assert abs(stability(B_F, z)[0]) <= 1e-6
    assert abs(stability(B_HAT_F, z)[0]) <= 1e-7


@pytest.mark.parametrize("weights", [B_F, B_HAT_F], ids=["b", "b_hat"])
def test_stability_on_imaginary_axis(weights: np.ndarray) -> None:
    """max |R(iy)| <= 1 + 1e-12 over y = logspace(−3, 6, 4001)."""
    y = np.logspace(-3, 6, 4001)
    assert np.max(np.abs(stability(weights, 1j * y))) <= 1.0 + 1e-12


def test_estimator_is_alive_at_minus_one() -> None:
    """|R(−1) − R_hat(−1)| >= 1e-5 (measured 9.4e-5)."""
    z = np.array([-1.0])
    assert abs(stability(B_F, z)[0] - stability(B_HAT_F, z)[0]) >= 1e-5


# --------------------------------------------------------------------------
# T10: continuous extension
# --------------------------------------------------------------------------


def dense_weights(theta: F) -> Vec:
    """w(θ) = θ m + θ (1 − θ) (H_1 + θ H_2 + θ² H_3), converted by Γ."""
    w = [
        theta * M[i] + theta * (1 - theta) * (H[0][i] + theta * H[1][i] + theta**2 * H[2][i])
        for i in range(S)
    ]
    return _vecmat(w, GAMMA_M)


@pytest.mark.parametrize("theta", [F(1, 4), F(1, 2), F(3, 4), F(1)], ids=str)
def test_dense_output_order_conditions(theta: F) -> None:
    """Conditions 1–8 with right-hand sides scaled by θ^n, to 1e-12 (measured 1.8e-14)."""
    weights = dense_weights(theta)
    for number in range(1, 9):
        res = residual(weights, number, theta)
        assert abs(res) <= TOL_DENSE, f"θ = {theta}, condition {number}: {float(res):.3e}"


def test_dense_weights_at_endpoints() -> None:
    assert dense_weights(F(0)) == [F(0)] * S
    assert dense_weights(F(1)) == B


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------

_LITERAL = re.compile(r"\(real_t\)(-?\d+(?:\.\d+)?(?:e[+-]?\d+)?)")


def _flat_coefficients() -> list[F]:
    out = [tab.GAMMA]
    for row in tab.A:
        out.extend(row)
    for row in tab.C:
        out.extend(row)
    out.extend(tab.C_NODES)
    out.extend(tab.D)
    for row in tab.H:
        out.extend(row)
    return out


@pytest.mark.parametrize("dtype", [np.float32, np.float64], ids=["fp32", "fp64"])
def test_rendered_header_within_one_ulp(dtype: type[np.floating]) -> None:
    """The rendered device header reproduces every coefficient to 1 ulp of real_t."""
    text = tab.render_c()
    literals = [dtype(tok) for tok in _LITERAL.findall(text)]
    exact = _flat_coefficients()
    assert len(literals) == len(exact) == 1 + 64 + 64 + 8 + 8 + 24
    for lit, frac in zip(literals, exact, strict=True):
        ref = dtype(float(frac))
        ulp = abs(float(np.spacing(ref)))
        assert abs(float(lit) - float(ref)) <= ulp, (lit, frac)
        # and against the transcribed decimal itself, not only its rounding
        assert abs(F(float(lit)) - frac) <= F(ulp), (lit, frac)
    assert "float" not in text.replace("(real_t)", "")
    assert "double" not in text


@pytest.mark.parametrize("dtype", [np.float32, np.float64], ids=["fp32", "fp64"])
def test_as_arrays_matches_decimals(dtype: type[np.floating]) -> None:
    arrs = tab.as_arrays(dtype)
    assert set(arrs) == {"gamma", "a", "C", "c", "d", "H"}
    assert arrs["a"].shape == arrs["C"].shape == (8, 8)
    assert arrs["c"].shape == arrs["d"].shape == (8,)
    assert arrs["H"].shape == (3, 8)
    assert arrs["gamma"].shape == ()
    assert all(arr.dtype == dtype for arr in arrs.values())
    checks: list[tuple[str, Callable[[], list[F]]]] = [
        ("a", lambda: [x for row in tab.A for x in row]),
        ("C", lambda: [x for row in tab.C for x in row]),
        ("c", lambda: list(tab.C_NODES)),
        ("d", lambda: list(tab.D)),
        ("H", lambda: [x for row in tab.H for x in row]),
        ("gamma", lambda: [tab.GAMMA]),
    ]
    for name, exact in checks:
        for x, frac in zip(arrs[name].reshape(-1), exact(), strict=True):
            assert x == dtype(float(frac)), (name, x, frac)
