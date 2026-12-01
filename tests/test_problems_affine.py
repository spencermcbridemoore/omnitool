"""Checks of the Phase 1 test problems themselves (``docs/PHASE1_SPEC.md`` §7).

The generator of problem D is checked against every number §7 lists, and
against physics that the quoted numbers do not encode (trace and
Hermiticity are preserved, ``y0`` is a steady state). The blocks of L, S1,
Q and PR are checked against their right-hand sides written independently.
"""

from __future__ import annotations

import re

import numpy as np
import pytest

import problems
import problems_affine as pa
from omnitool.tableaus.rodas5p import GAMMA

EPS64 = float(np.finfo(np.float64).eps)
D = pa.D_PROBLEM

# --------------------------------------------------------------------------
# Problem D: the generator checks of §7
# --------------------------------------------------------------------------


def test_d_a0_counts() -> None:
    assert np.count_nonzero(D.a0) == 17
    assert abs(float(np.sum(np.abs(D.a0))) - 163.0) <= 1e-12


def test_d_b_counts() -> None:
    assert D.b.shape == (6, 15, 15)
    assert [int(np.count_nonzero(bk)) for bk in D.b] == [6, 8, 6, 12, 12, 12]


def test_d_forcing() -> None:
    assert D.d.shape == (6, 15)
    assert np.all(D.c0 == 0.0)
    nz = np.argwhere(D.d != 0.0)
    assert nz.tolist() == [[3, 9]]
    assert D.d[3, 9] == 0.5


def test_d_union_pattern() -> None:
    mask = (D.a0 != 0.0) | np.any(D.b != 0.0, axis=0)
    assert int(mask.sum()) == 65
    assert np.all(np.diag(mask))


def test_d_blocks_reproduce_direct_evaluation() -> None:
    """``a0 + sum g_k b[k]`` and ``c0 + sum g_k d[k]`` against direct evaluation.

    100 coefficient points, each ``g_k`` uniform on ``[-7000, 7000]``
    (``default_rng(2026)``), which covers the members' largest coefficient
    (6500). Relative error is ``max|blocks - direct| / max|direct|`` per
    point, for ``A`` and ``c`` separately. Spec: ``<= 1e-14`` (measured 2.1e-16).
    """
    rng = np.random.default_rng(2026)
    worst = 0.0
    for _ in range(100):
        g = rng.uniform(-7000.0, 7000.0, size=6)
        a_dir, c_dir = pa.d_direct(g)
        a_blk = D.a0 + np.tensordot(g, D.b, axes=1)
        c_blk = D.c0 + g @ D.d
        worst = max(
            worst,
            float(np.max(np.abs(a_blk - a_dir)) / np.max(np.abs(a_dir))),
            float(np.max(np.abs(c_blk - c_dir)) / np.max(np.abs(c_dir))),
        )
    assert worst <= 1e-14, f"worst relative difference {worst:.3e}"


def _random_density_matrix(rng: np.random.Generator) -> np.ndarray:
    z = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    rho = z @ z.conj().T
    return rho / np.trace(rho).real


def test_d_master_equation_preserves_trace_and_hermiticity() -> None:
    """``drho`` is Hermitian and traceless, so the real 15-vector form is closed."""
    rng = np.random.default_rng(11)
    for _ in range(20):
        rho = _random_density_matrix(rng)
        g = rng.uniform(-100.0, 100.0, size=6)
        drho = pa.d_master_rhs(rho, g)
        scale = float(np.max(np.abs(drho)))
        assert abs(np.trace(drho)) <= 32 * EPS64 * scale
        assert np.max(np.abs(drho - drho.conj().T)) <= 32 * EPS64 * scale
        # The 15-variable parametrisation round-trips a unit-trace Hermitian rho.
        y = pa.d_rho_to_y(rho)
        assert np.max(np.abs(pa.d_y_to_rho(y) - rho)) <= 8 * EPS64


@pytest.mark.parametrize("case", pa.D_CASES, ids=[c.name for c in pa.D_CASES])
def test_d_y0_is_steady_state_with_last_coupling_off(case: pa.AffineCase) -> None:
    p_off = case.params.copy()
    p_off[5] = 0.0
    a, c = pa.affine_system(D, 0.0, p_off)
    resid = np.max(np.abs(a @ case.y0 + c))
    scale = np.max(np.abs(a)) * np.max(np.abs(case.y0)) + np.max(np.abs(c))
    assert resid <= 16 * 15 * EPS64 * scale, f"residual {resid:.3e}"
    # y0 is a physical state: populations in [0, 1].
    pops = np.append(1.0 - case.y0[:3].sum(), case.y0[:3])
    assert np.all(pops >= -1e-15)
    assert np.all(pops <= 1.0 + 1e-15)


def test_d_cases_parameters() -> None:
    assert [c.n_save for c in pa.D_CASES] == [41] * 5
    for s, c in zip(pa.D_SHIFTS, pa.D_CASES, strict=True):
        assert c.t_end == 4.0
        np.testing.assert_array_equal(
            c.params, [-2000.0 * s, 3250.0 * s, 0.0, 3.0, 15.0, 5.0, 0.3]
        )


# §7: largest state magnitudes and largest swings, members in shift order.
D_MAX_MAGNITUDE = (1.6e-1, 7.4e-3, 1.9e-3, 7.5e-4, 3.7e-4)
D_MAX_SWING = (1.6e-1, 1.4e-5, 1.8e-7, 1.4e-8, 2.1e-9)


@pytest.mark.slow
@pytest.mark.parametrize("index", range(5), ids=[c.name for c in pa.D_CASES])
def test_d_reference_cross_check(index: int) -> None:
    """Radau (``1e-13, 1e-16``) against DOP853 (``1e-13, 1e-17``), spec ``<= 1e-13``.

    Also the member statistics of §7 to 10 % relative: the largest ``|y|``
    over the save grid, and the largest swing ``max_t y_i - min_t y_i``.
    """
    case = pa.D_CASES[index]
    radau = pa.reference_on_grid(case)
    dop = pa.d_dop853_reference_on_grid(case)
    assert radau.shape == (41, 15)
    np.testing.assert_array_equal(radau[0], case.y0)
    diff = float(np.max(np.abs(radau - dop)))
    assert diff <= 1e-13, f"Radau vs DOP853 {diff:.3e}"

    magnitude = float(np.max(np.abs(radau)))
    swing = float(np.max(radau.max(axis=0) - radau.min(axis=0)))
    assert magnitude == pytest.approx(D_MAX_MAGNITUDE[index], rel=0.1)
    assert swing == pytest.approx(D_MAX_SWING[index], rel=0.1)


# --------------------------------------------------------------------------
# L, S1, Q, PR: the blocks reproduce the right-hand sides
# --------------------------------------------------------------------------


def _affine_rhs(problem, t: float, y: np.ndarray, p: np.ndarray) -> np.ndarray:
    a, c = pa.affine_system(problem, t, p)
    return a @ y + c


@pytest.mark.parametrize("case", pa.L_CASES, ids=[c.name for c in pa.L_CASES])
def test_l_blocks_reproduce_bloch_rhs(case: pa.AffineCase) -> None:
    assert case.problem.time_dependent is False
    rng = np.random.default_rng(1)
    for _ in range(20):
        t = float(rng.uniform(0.0, 10.0))
        y = rng.standard_normal(3)
        ref = problems.bloch_rhs(t, y, case.params)
        got = _affine_rhs(case.problem, t, y, case.params)
        scale = np.max(np.abs(case.params)) * (np.max(np.abs(y)) + 1.0)
        assert np.max(np.abs(got - ref)) <= 4 * EPS64 * scale


def test_s1_blocks_reproduce_chirp_rhs() -> None:
    rng = np.random.default_rng(2)
    for _ in range(50):
        t = float(rng.uniform(0.0, 10.0))
        y = rng.standard_normal(3)
        ref = problems.chirp_rhs(t, y, pa.S1.params)
        got = _affine_rhs(pa.S1.problem, t, y, pa.S1.params)
        scale = 6.0 * (np.max(np.abs(y)) + 1.0)
        assert np.max(np.abs(got - ref)) <= 4 * EPS64 * scale


@pytest.mark.parametrize("case", pa.PR_CASES, ids=[c.name for c in pa.PR_CASES])
def test_pr_blocks_reproduce_ode(case: pa.AffineCase) -> None:
    lam = float(case.params[0])
    rng = np.random.default_rng(3)
    for _ in range(50):
        t = float(rng.uniform(0.0, 2.0))
        y = rng.standard_normal(1)
        ref = -lam * (y - np.sin(t)) + np.cos(t)
        got = _affine_rhs(case.problem, t, y, case.params)
        scale = lam * (np.max(np.abs(y)) + 1.0) + 1.0
        assert np.max(np.abs(got - ref)) <= 4 * EPS64 * scale


def test_pr_reference_solves_ode() -> None:
    """The closed form satisfies the ODE (central difference, loose check)."""
    for case in pa.PR_CASES:
        lam = float(case.params[0])
        t = np.linspace(0.1, 1.9, 7)
        h = 1e-6 / max(1.0, lam) ** 0.5
        dy = (case.reference(t + h) - case.reference(t - h))[:, 0] / (2 * h)
        y = case.reference(t)[:, 0]
        rhs = -lam * (y - np.sin(t)) + np.cos(t)
        assert np.max(np.abs(dy - rhs)) <= 1e-5 * max(1.0, lam)
        assert case.reference(np.array([0.0]))[0, 0] == case.y0[0]


def test_q_blocks_reproduce_ode() -> None:
    rng = np.random.default_rng(4)
    for _ in range(50):
        t = float(rng.uniform(0.0, 10.0))
        y = rng.standard_normal(1)
        got = _affine_rhs(pa.Q.problem, t, y, pa.Q.params)
        assert np.max(np.abs(got - np.cos(t))) <= 2 * EPS64


# --------------------------------------------------------------------------
# Precision and shapes of every problem
# --------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.float32, np.float64], ids=["fp32", "fp64"])
@pytest.mark.parametrize("case", pa.ALL_CASES, ids=[c.name for c in pa.ALL_CASES])
def test_coeff_numpy_keeps_dtype(case: pa.AffineCase, dtype: type[np.floating]) -> None:
    problem = case.problem
    p = case.params.astype(dtype)
    assert p.shape == (problem.n_params,)
    g, dg = problem.coeff_numpy(dtype(0.7), p)
    assert g.dtype == np.dtype(dtype)
    assert dg.dtype == np.dtype(dtype)
    assert g.shape == (problem.n_coeff,)
    assert dg.shape == (problem.n_coeff,)


@pytest.mark.parametrize("case", pa.ALL_CASES, ids=[c.name for c in pa.ALL_CASES])
def test_case_shapes(case: pa.AffineCase) -> None:
    problem = case.problem
    n = problem.n_state
    assert problem.a0.shape == (n, n)
    assert problem.c0.shape == (n,)
    assert problem.b.shape == (problem.n_coeff, n, n)
    assert problem.d.shape == (problem.n_coeff, n)
    assert case.y0.shape == (n,)
    # Every floating constant of the C body is wrapped in REAL(...).
    bare = re.sub(r"REAL\([^)]*\)", "", problem.coeff_cuda)
    assert re.search(r"\d\.|\.\d|\de", bare) is None, bare
    grid = pa.save_grid(case)
    assert grid[0] == 0.0
    assert grid[-1] == case.t_end
    expected_n = 41 if case.problem in (pa.PR_PROBLEM, pa.D_PROBLEM) else 51
    assert grid.shape == (expected_n,)


@pytest.mark.parametrize("case", [*pa.L_CASES, pa.Q, *pa.PR_CASES], ids=lambda c: c.name)
def test_cheap_references_start_at_y0(case: pa.AffineCase) -> None:
    ref = pa.reference_on_grid(case)
    assert ref.shape == (case.n_save, case.problem.n_state)
    np.testing.assert_allclose(ref[0], case.y0, rtol=0, atol=1e-15)


def test_batch_stacks_cases() -> None:
    y0, params = pa.batch(pa.D_CASES)
    assert y0.shape == (5, 15)
    assert params.shape == (5, 7)
    y0, params = pa.batch([pa.Q, pa.Q])
    assert params.shape == (2, 0)
    with pytest.raises(ValueError, match="share one problem"):
        pa.batch([pa.Q, pa.S1])


# --------------------------------------------------------------------------
# LU matrices of §7
# --------------------------------------------------------------------------


def test_lu_matrices() -> None:
    mats = pa.lu_matrices()
    assert set(mats) == {
        "P3",
        "TP",
        "W8",
        "R15",
        "R35",
        "D_s0.4_h0.05",
        "D_s0.4_h4",
        "D_s2_h0.05",
        "D_s2_h4",
    }
    w8 = mats["W8"]
    assert np.all(np.diag(w8) == 1.0)
    assert np.all(w8[:, -1] == 1.0)
    for i in range(8):
        for j in range(7):
            assert w8[i, j] == (1.0 if i == j else -1.0 if i > j else 0.0)
    rng = np.random.default_rng(7)
    np.testing.assert_array_equal(mats["R15"], rng.standard_normal((15, 15)))
    np.testing.assert_array_equal(mats["R35"], rng.standard_normal((35, 35)))
    # Deterministic and fresh: the right-hand side does not depend on call order.
    r1 = pa.lu_rhs(mats["R15"])
    r2 = pa.lu_rhs(mats["R15"])
    np.testing.assert_array_equal(r1, r2)
    for s in (0.4, 2.0):
        a, _ = pa.affine_system(D, 0.0, pa.d_params(s))
        for h in (0.05, 4.0):
            m = mats[f"D_s{s:g}_h{h:g}"]
            np.testing.assert_array_equal(m, np.eye(15) * (1.0 / (h * float(GAMMA))) - a)
    for z in pa.ZERO_PIVOT_MATRICES.values():
        assert np.linalg.matrix_rank(z) < z.shape[0]
