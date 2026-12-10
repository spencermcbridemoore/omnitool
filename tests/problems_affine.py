"""Test problems L, S1, Q, PR and D of ``docs/PHASE1_SPEC.md`` §7, defined once.

Each :class:`AffineCase` bundles a single-member :class:`omnitool.AffineProblem`
with its initial state, parameters, end time, save-grid size and a
high-accuracy reference solution. The NumPy coefficient functions compute in
the dtype of ``p`` (constants are built with ``p.dtype.type(...)``) so an FP32
run stays FP32; the C bodies write floating constants as ``REAL(...)`` for
the same reason and are line-for-line parallel to the NumPy functions.

Problem D is built here by a generator with no physics package: the 4 × 4
ladder master equation of §7 is written literally in complex NumPy, the 15
real variables are mapped to ``rho`` with ``rho_00`` eliminated, and the
blocks come from unit perturbations of the six coefficients.

This module also holds the LU matrices of §7 used by T20.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

import omnitool
import problems
from omnitool.problem import AffineProblem, BatchResult
from omnitool.tableaus.rodas5p import GAMMA as RODAS5P_GAMMA

__all__ = [
    "ALL_CASES",
    "DEVICE_LAUNCH_STEPS",
    "D_CASES",
    "D_SHIFTS",
    "L_BY_DELTA",
    "L_CASES",
    "PR_CASES",
    "S1",
    "ZERO_PIVOT_MATRICES",
    "AffineCase",
    "Q",
    "batch",
    "d_direct",
    "d_dop853_reference_on_grid",
    "d_master_rhs",
    "lu_matrices",
    "lu_rhs",
    "make_d_case",
    "make_l_case",
    "make_pr_case",
    "reference_on_grid",
    "save_grid",
    "solve_affine",
    "solve_rodas5p",
]

Reference = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class AffineCase:
    name: str
    problem: AffineProblem
    y0: np.ndarray
    """``(n_state,)`` float64 initial state."""
    params: np.ndarray
    """``(n_params,)`` float64 parameters of the single member."""
    t_end: float
    n_save: int
    """Points of the save grid ``linspace(0, t_end, n_save)``."""
    reference: Reference
    """``reference(t) -> (len(t), n_state)`` float64 solution at times ``t``."""


def _zeros_dg(n: int, dtype: np.dtype) -> np.ndarray:
    return np.zeros(n, dtype=dtype)


# --------------------------------------------------------------------------
# L — Phase 0's constant-coefficient Bloch problem in affine form
# --------------------------------------------------------------------------

# Coefficient order (Gamma, Omega, Delta), blocks exactly as §7 prints them.
_BLOCH_B = np.array(
    [
        [[-0.5, 0.0, 0.0], [0.0, -0.5, 0.0], [0.0, 0.0, -1.0]],  # Gamma
        [[0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]],  # Omega
        [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]],  # Delta
    ]
)
_BLOCH_D = np.array([[0.0, 0.0, -1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])


def l_coeff(t, p):
    g = np.array([p[0], p[1], p[2]], dtype=p.dtype)
    dg = _zeros_dg(3, p.dtype)
    return g, dg


L_COEFF_CUDA = """
    g[0] = p[0];
    g[1] = p[1];
    g[2] = p[2];
    dg[0] = REAL(0.0);
    dg[1] = REAL(0.0);
    dg[2] = REAL(0.0);
"""

L_PROBLEM = AffineProblem(
    name="affine_bloch",
    n_state=3,
    n_params=3,
    a0=np.zeros((3, 3)),
    c0=np.zeros(3),
    b=_BLOCH_B,
    d=_BLOCH_D,
    coeff_numpy=l_coeff,
    coeff_cuda=L_COEFF_CUDA,
    time_dependent=False,
)


def make_l_case(delta: float, gamma: float = 1.0, omega: float = 1.0) -> AffineCase:
    phase0 = problems.make_bloch_case(delta, gamma=gamma, omega=omega)
    return AffineCase(
        name=f"L_delta{delta:g}",
        problem=L_PROBLEM,
        y0=np.array([0.0, 0.0, -1.0]),
        params=np.array([gamma, omega, delta]),
        t_end=10.0,
        n_save=51,
        reference=phase0.reference,
    )


L_CASES: tuple[AffineCase, ...] = tuple(make_l_case(d) for d in (0.0, 2.0, 20.0, 200.0))
L_BY_DELTA: dict[float, AffineCase] = {float(c.params[2]): c for c in L_CASES}


# --------------------------------------------------------------------------
# S1 — chirped Bloch, Delta(t) = 2 + 3 sin(1.5 t)
# --------------------------------------------------------------------------


def s1_coeff(t, p):
    r = p.dtype.type
    t = r(t)
    g = np.array([p[0], p[1], r(2.0) + r(3.0) * np.sin(r(1.5) * t)], dtype=p.dtype)
    dg = np.array([r(0.0), r(0.0), r(4.5) * np.cos(r(1.5) * t)], dtype=p.dtype)
    return g, dg


S1_COEFF_CUDA = """
    g[0] = p[0];
    g[1] = p[1];
    g[2] = REAL(2.0) + REAL(3.0) * sin(REAL(1.5) * t);
    dg[0] = REAL(0.0);
    dg[1] = REAL(0.0);
    dg[2] = REAL(4.5) * cos(REAL(1.5) * t);
"""

S1_PROBLEM = AffineProblem(
    name="affine_chirp",
    n_state=3,
    n_params=2,
    a0=np.zeros((3, 3)),
    c0=np.zeros(3),
    b=_BLOCH_B,
    d=_BLOCH_D,
    coeff_numpy=s1_coeff,
    coeff_cuda=S1_COEFF_CUDA,
)

S1 = AffineCase(
    name="S1",
    problem=S1_PROBLEM,
    y0=np.array([0.0, 0.0, -1.0]),
    params=np.array([1.0, 1.0]),
    t_end=10.0,
    n_save=51,
    reference=problems.S1.reference,  # DOP853 on Phase 0's chirp_rhs, an independent form
)


# --------------------------------------------------------------------------
# Q — pure quadrature, y' = cos t
# --------------------------------------------------------------------------


def q_coeff(t, p):
    r = p.dtype.type
    t = r(t)
    g = np.array([np.cos(t)], dtype=p.dtype)
    dg = np.array([-np.sin(t)], dtype=p.dtype)
    return g, dg


Q_COEFF_CUDA = """
    g[0] = cos(t);
    dg[0] = -sin(t);
"""

Q_PROBLEM = AffineProblem(
    name="quadrature",
    n_state=1,
    n_params=0,
    a0=np.zeros((1, 1)),
    c0=np.zeros(1),
    b=np.zeros((1, 1, 1)),
    d=np.ones((1, 1)),
    coeff_numpy=q_coeff,
    coeff_cuda=Q_COEFF_CUDA,
)


def _q_reference(t: np.ndarray) -> np.ndarray:
    t = np.atleast_1d(np.asarray(t, dtype=np.float64))
    return np.sin(t)[:, None]


Q = AffineCase(
    name="Q",
    problem=Q_PROBLEM,
    y0=np.zeros(1),
    params=np.zeros(0),
    t_end=10.0,
    n_save=51,
    reference=_q_reference,
)


# --------------------------------------------------------------------------
# PR — Prothero–Robinson, y' = -lambda (y - sin t) + cos t
# --------------------------------------------------------------------------


def pr_coeff(t, p):
    r = p.dtype.type
    t = r(t)
    lam = p[0]
    g = np.array([lam, lam * np.sin(t), np.cos(t)], dtype=p.dtype)
    dg = np.array([r(0.0), lam * np.cos(t), -np.sin(t)], dtype=p.dtype)
    return g, dg


PR_COEFF_CUDA = """
    const real_t lam = p[0];
    g[0] = lam;
    g[1] = lam * sin(t);
    g[2] = cos(t);
    dg[0] = REAL(0.0);
    dg[1] = lam * cos(t);
    dg[2] = -sin(t);
"""

PR_PROBLEM = AffineProblem(
    name="prothero_robinson",
    n_state=1,
    n_params=1,
    a0=np.zeros((1, 1)),
    c0=np.zeros(1),
    b=np.array([[[-1.0]], [[0.0]], [[0.0]]]),
    d=np.array([[0.0], [1.0], [1.0]]),
    coeff_numpy=pr_coeff,
    coeff_cuda=PR_COEFF_CUDA,
)


def make_pr_case(lam: float, y0: float = 0.0) -> AffineCase:
    """PR with stiffness ``lam``; ``y0 = 0`` is on the manifold, ``y0 = 1`` off it."""

    def reference(t: np.ndarray) -> np.ndarray:
        t = np.atleast_1d(np.asarray(t, dtype=np.float64))
        return (np.sin(t) + np.exp(-lam * t) * y0)[:, None]

    where = "on" if y0 == 0.0 else "off"
    return AffineCase(
        name=f"PR_lam{lam:g}_{where}",
        problem=PR_PROBLEM,
        y0=np.array([y0]),
        params=np.array([lam]),
        t_end=2.0,
        n_save=41,
        reference=reference,
    )


PR_CASES: tuple[AffineCase, ...] = (
    make_pr_case(1.0),
    make_pr_case(1e2),
    make_pr_case(1e5),
    make_pr_case(1e5, y0=1.0),
)


# --------------------------------------------------------------------------
# D — 15-state stiff four-level ladder
# --------------------------------------------------------------------------

D_N_LEVELS = 4
D_N_STATE = 15
D_N_COEFF = 6
D_DECAYS: tuple[tuple[int, int, float], ...] = ((1, 0, 38.0), (2, 1, 0.3), (3, 2, 0.1))
"""``(i, j, G_ij)`` for each decay ``i -> j``."""
D_GAMMA_TRANSIT = 0.6
D_COHERENCES: tuple[tuple[int, int], ...] = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
"""Pairs ``(i, j)``, ``i < j``, in the order of the real and imaginary parts of ``y``."""


def d_hamiltonian(g: np.ndarray) -> np.ndarray:
    """``Hm`` of §7 for a coefficient vector ``g`` of length 6."""
    h = np.zeros((D_N_LEVELS, D_N_LEVELS), dtype=np.complex128)
    h[1, 1] = -g[0]
    h[2, 2] = -(g[0] + g[1])
    h[3, 3] = -(g[0] + g[1] + g[2])
    for k, (i, j) in zip((3, 4, 5), ((0, 1), (1, 2), (2, 3)), strict=True):
        h[i, j] += g[k] / 2.0
        h[j, i] += g[k] / 2.0
    return h


def d_master_rhs(rho: np.ndarray, g: np.ndarray) -> np.ndarray:
    """``drho/dt`` of the ladder master equation of §7, written literally."""
    h = d_hamiltonian(g)
    out = -1j * (h @ rho - rho @ h)
    for i, j, gamma_ij in D_DECAYS:
        lop = np.zeros((D_N_LEVELS, D_N_LEVELS))
        lop[j, i] = 1.0  # L = |j><i|
        ltl = lop.T @ lop
        out = out + gamma_ij * (lop @ rho @ lop.T - (ltl @ rho + rho @ ltl) / 2.0)
    ground = np.zeros((D_N_LEVELS, D_N_LEVELS))
    ground[0, 0] = 1.0
    out = out + D_GAMMA_TRANSIT * (ground * np.trace(rho) - rho)
    return out


def d_y_to_rho(y: np.ndarray) -> np.ndarray:
    """The Hermitian unit-trace ``rho`` of a real 15-vector."""
    rho = np.zeros((D_N_LEVELS, D_N_LEVELS), dtype=np.complex128)
    rho[1, 1], rho[2, 2], rho[3, 3] = y[0], y[1], y[2]
    rho[0, 0] = 1.0 - y[0] - y[1] - y[2]
    for n, (i, j) in enumerate(D_COHERENCES):
        rho[i, j] = y[3 + n] + 1j * y[9 + n]
        rho[j, i] = y[3 + n] - 1j * y[9 + n]
    return rho


def d_rho_to_y(rho: np.ndarray) -> np.ndarray:
    """The real 15 variables of a (derivative of a) density matrix."""
    y = np.empty(D_N_STATE)
    y[0], y[1], y[2] = rho[1, 1].real, rho[2, 2].real, rho[3, 3].real
    for n, (i, j) in enumerate(D_COHERENCES):
        y[3 + n] = rho[i, j].real
        y[9 + n] = rho[i, j].imag
    return y


def d_direct(g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``A(g)``, ``c(g)`` by direct evaluation on the zero state and the 15 unit states."""
    g = np.asarray(g, dtype=np.float64)

    def f(y: np.ndarray) -> np.ndarray:
        return d_rho_to_y(d_master_rhs(d_y_to_rho(y), g))

    c = f(np.zeros(D_N_STATE))
    a = np.empty((D_N_STATE, D_N_STATE))
    for col in range(D_N_STATE):
        e = np.zeros(D_N_STATE)
        e[col] = 1.0
        a[:, col] = f(e) - c
    return a, c


def _d_blocks() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    a0, c0 = d_direct(np.zeros(D_N_COEFF))
    b = np.empty((D_N_COEFF, D_N_STATE, D_N_STATE))
    d = np.empty((D_N_COEFF, D_N_STATE))
    for k in range(D_N_COEFF):
        e = np.zeros(D_N_COEFF)
        e[k] = 1.0
        ak, ck = d_direct(e)
        b[k] = ak - a0
        d[k] = ck - c0
    return a0, c0, b, d


def d_coeff(t, p):
    r = p.dtype.type
    t = r(t)
    pi = r(np.pi)
    g5 = p[5] * (r(1.0) + p[6] * np.sin(pi * t))
    dg5 = p[5] * p[6] * pi * np.cos(pi * t)
    g = np.array([p[0], p[1], p[2], p[3], p[4], g5], dtype=p.dtype)
    dg = np.array([r(0.0), r(0.0), r(0.0), r(0.0), r(0.0), dg5], dtype=p.dtype)
    return g, dg


D_COEFF_CUDA = """
    const real_t pi = REAL(3.141592653589793238462643383279503);
    g[0] = p[0];
    g[1] = p[1];
    g[2] = p[2];
    g[3] = p[3];
    g[4] = p[4];
    g[5] = p[5] * (REAL(1.0) + p[6] * sin(pi * t));
    dg[0] = REAL(0.0);
    dg[1] = REAL(0.0);
    dg[2] = REAL(0.0);
    dg[3] = REAL(0.0);
    dg[4] = REAL(0.0);
    dg[5] = p[5] * p[6] * pi * cos(pi * t);
"""

_D_A0, _D_C0, _D_B, _D_D = _d_blocks()

D_PROBLEM = AffineProblem(
    name="ladder15",
    n_state=D_N_STATE,
    n_params=7,
    a0=_D_A0,
    c0=_D_C0,
    b=_D_B,
    d=_D_D,
    coeff_numpy=d_coeff,
    coeff_cuda=D_COEFF_CUDA,
)

D_SHIFTS: tuple[float, ...] = (0.0, 0.1, 0.4, 1.0, 2.0)
D_T_END = 4.0


def d_params(shift: float) -> np.ndarray:
    """``(-2000 s, 3250 s, 0, 3, 15, 5, 0.3)``."""
    return np.array([-2000.0 * shift, 3250.0 * shift, 0.0, 3.0, 15.0, 5.0, 0.3])


def affine_system(
    problem: AffineProblem, t: float, params: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``A(t, p)``, ``c(t, p)`` in float64 from the blocks and ``coeff_numpy``."""
    p = np.asarray(params, dtype=np.float64)
    g, _ = problem.coeff_numpy(np.float64(t), p)
    n = problem.n_state
    a = problem.a0 + (g @ problem.b.reshape(g.shape[0], n * n)).reshape(n, n)
    c = problem.c0 + g @ problem.d
    return a, c


def _segmented_solve(
    problem: AffineProblem,
    params: np.ndarray,
    y0: np.ndarray,
    t: np.ndarray,
    method: str,
    rtol: float,
    atol: float,
    use_jac: bool,
) -> np.ndarray:
    """Integrate from one requested time to the next, restarting the solver each time.

    Every returned value is a step endpoint, never SciPy's dense output.
    """
    t = np.atleast_1d(np.asarray(t, dtype=np.float64))
    if t.ndim != 1 or (t.size and t[0] < 0.0) or np.any(np.diff(t) < 0.0):
        raise ValueError("reference times must be non-negative and non-decreasing")

    def fun(s, y):
        a, c = affine_system(problem, s, params)
        return a @ y + c

    def jac(s, y):
        return affine_system(problem, s, params)[0]

    out = np.empty((t.shape[0], problem.n_state))
    y = np.asarray(y0, dtype=np.float64).copy()
    t_prev = 0.0
    for i, ti in enumerate(t):
        if ti > t_prev:
            span = (t_prev, float(ti))
            if use_jac:
                sol = solve_ivp(fun, span, y, method=method, rtol=rtol, atol=atol, jac=jac)
            else:
                sol = solve_ivp(fun, span, y, method=method, rtol=rtol, atol=atol)
            assert sol.success, sol.message
            y = sol.y[:, -1].copy()
            t_prev = float(ti)
        out[i] = y
    return out


def make_d_case(shift: float) -> AffineCase:
    params = d_params(shift)
    p_off = params.copy()
    p_off[5] = 0.0
    a, c = affine_system(D_PROBLEM, 0.0, p_off)
    y0 = np.linalg.solve(a, -c)

    def reference(t: np.ndarray) -> np.ndarray:
        """SciPy Radau with the analytic Jacobian at ``rtol = 1e-13, atol = 1e-16``."""
        return _segmented_solve(D_PROBLEM, params, y0, t, "Radau", 1e-13, 1e-16, True)

    return AffineCase(
        name=f"D_s{shift:g}",
        problem=D_PROBLEM,
        y0=y0,
        params=params,
        t_end=D_T_END,
        n_save=41,
        reference=reference,
    )


D_CASES: tuple[AffineCase, ...] = tuple(make_d_case(s) for s in D_SHIFTS)

ALL_CASES: tuple[AffineCase, ...] = (*L_CASES, S1, Q, *PR_CASES, *D_CASES)


# --------------------------------------------------------------------------
# Helpers shared by the acceptance tests
# --------------------------------------------------------------------------


def save_grid(case: AffineCase) -> np.ndarray:
    """``linspace(0, T, n_save)``: 51 points for L, S1, Q; 41 for PR, D (§7)."""
    return np.linspace(0.0, case.t_end, case.n_save)


_REFERENCE_CACHE: dict[tuple[str, bytes], np.ndarray] = {}
_DOP853_CACHE: dict[tuple[str, bytes], np.ndarray] = {}


def reference_on_grid(case: AffineCase, t: np.ndarray | None = None) -> np.ndarray:
    """``case.reference(t)``, memoised; ``t`` defaults to the case's save grid."""
    t = save_grid(case) if t is None else np.asarray(t, dtype=np.float64)
    key = (case.name, t.tobytes())
    if key not in _REFERENCE_CACHE:
        _REFERENCE_CACHE[key] = case.reference(t)
    return _REFERENCE_CACHE[key]


def d_dop853_reference_on_grid(case: AffineCase, t: np.ndarray | None = None) -> np.ndarray:
    """SciPy DOP853 at ``rtol = 1e-13, atol = 1e-17`` on a D case, segment by segment."""
    if case.problem is not D_PROBLEM:
        raise ValueError(f"{case.name} is not a problem-D case")
    t = save_grid(case) if t is None else np.asarray(t, dtype=np.float64)
    key = (case.name, t.tobytes())
    if key not in _DOP853_CACHE:
        _DOP853_CACHE[key] = _segmented_solve(
            case.problem, case.params, case.y0, t, "DOP853", 1e-13, 1e-17, False
        )
    return _DOP853_CACHE[key]


def batch(cases: tuple[AffineCase, ...] | list[AffineCase]) -> tuple[np.ndarray, np.ndarray]:
    """Stack single-member cases of one problem into ``(y0, params)`` batch arrays."""
    if not cases:
        raise ValueError("no cases")
    problem = cases[0].problem
    if any(c.problem is not problem for c in cases):
        raise ValueError("all cases must share one problem")
    y0 = np.stack([c.y0 for c in cases])
    params = np.stack([c.params for c in cases]).reshape(len(cases), problem.n_params)
    return y0, params


DEVICE_LAUNCH_STEPS = 256
"""``max_launch_steps`` of every Rodas5P solve on a device backend, unless a test
states another value (``docs/PHASE1_SPEC.md`` §8): the workstation's GPU drives
the display, and 256 step attempts of the 15-state kernel are about 0.09 s there
in FP64. T16(f) shows that the value cannot change a result."""


def solve_rodas5p(
    problem: AffineProblem,
    y0: np.ndarray,
    params: np.ndarray,
    *,
    backend: str,
    **kwargs,
) -> BatchResult:
    """``omnitool.solve_batch`` for a Rodas5P test, with the device tests' launch budget.

    On a device backend ``max_launch_steps`` defaults to
    :data:`DEVICE_LAUNCH_STEPS`; a test that states a value, ``None``
    included, passes it and is obeyed. On ``cpu`` nothing is added. Every
    test that solves an ``AffineProblem`` on a backend fixture goes through
    this function.
    """
    if backend != "cpu":
        kwargs.setdefault("max_launch_steps", DEVICE_LAUNCH_STEPS)
    return omnitool.solve_batch(problem, y0, params, backend=backend, **kwargs)


def solve_affine(
    backend: str,
    case: AffineCase,
    *,
    precision: str,
    t_save: np.ndarray | None = None,
    **kwargs,
) -> BatchResult:
    """Run one member of ``case`` on ``backend``."""
    if t_save is None:
        t_save = save_grid(case)
    return solve_rodas5p(
        case.problem,
        case.y0[None, :],
        case.params.reshape(1, case.problem.n_params),
        t_span=(0.0, case.t_end),
        t_save=t_save,
        precision=precision,
        backend=backend,
        **kwargs,
    )


# --------------------------------------------------------------------------
# LU matrices of §7 (used by T20)
# --------------------------------------------------------------------------

LU_D_SHIFTS: tuple[float, ...] = (0.4, 2.0)
LU_D_STEPS: tuple[float, ...] = (0.05, 4.0)


def lu_matrices() -> dict[str, np.ndarray]:
    """The named float64 matrices of §7: ``P3``, ``TP``, ``W8``, ``R15``, ``R35`` and D's ``M``.

    ``M = I / (h γ) - A`` of problem D with ``A`` evaluated at ``t = 0``,
    keyed ``"D_s{s}_h{h}"`` for ``s in {0.4, 2}`` and ``h in {0.05, 4}``.
    """
    out: dict[str, np.ndarray] = {
        "P3": np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]),
        "TP": np.array([[1e-20, 1.0], [1.0, 1.0]]),
    }
    w8 = np.eye(8) - np.tril(np.ones((8, 8)), k=-1)
    w8[:, -1] = 1.0
    out["W8"] = w8
    rng = np.random.default_rng(7)
    out["R15"] = rng.standard_normal((15, 15))
    out["R35"] = rng.standard_normal((35, 35))
    gamma = float(RODAS5P_GAMMA)
    for s in LU_D_SHIFTS:
        a, _ = affine_system(D_PROBLEM, 0.0, d_params(s))
        for h in LU_D_STEPS:
            out[f"D_s{s:g}_h{h:g}"] = np.eye(D_N_STATE) * (1.0 / (h * gamma)) - a
    return out


def lu_rhs(m: np.ndarray) -> np.ndarray:
    """``M x`` for a standard normal ``x`` from a fresh ``default_rng(3)``."""
    x = np.random.default_rng(3).standard_normal(m.shape[0])
    return m @ x


ZERO_PIVOT_MATRICES: dict[str, np.ndarray] = {
    "rank1_2x2": np.array([[1.0, 2.0], [2.0, 4.0]]),
    "zero_3x3": np.zeros((3, 3)),
}
"""The two matrices of T20 that must report a zero pivot."""
