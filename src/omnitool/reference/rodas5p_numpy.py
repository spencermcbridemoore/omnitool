"""Plain-NumPy Rodas5P reference for affine-linear systems, one member at a time.

This is the ``cpu`` path of ``method="rodas5p"`` and the oracle of the
verification layer for Phase 1 (ADR 0003, ``docs/PHASE1_SPEC.md`` §5). It is
written from the spec's §3, Steinebach (BIT Numer. Math. 63:27, 2023) and
Hairer & Wanner, *Solving ODEs II* (HW II), not from any kernel, and shares
only the tableau module with the device code. It imports ``numpy``,
``omnitool.tableaus`` and the standard library, nothing else: the blocks and
the coefficient function of an ``AffineProblem`` are passed in as plain
arguments (:func:`make_system`).

Everything is computed in the requested ``dtype``: the blocks, the state, the
time, the step size, the tableau and every controller constant, so that an
FP32 run mirrors an FP32 device run rather than an FP64 run rounded at the
end. Linear solves go through ``numpy.linalg.solve`` only, which keeps
``float32`` in ``float32``.

The system of one member (spec §2)::

    A(t, p) = a0 + sum_k g_k(t, p) b[k]
    c(t, p) = c0 + sum_k g_k(t, p) d[k]
    f(t, y) = A y + c,   df/dy = A,   df/dt = sum_k dg_k(t, p) (b[k] y + d[k])

Numerics (spec §3):

- one step in the transformed form of HW II eq. (IV.7.25) (spec §3.2): with
  ``M = I (1 / (h γ)) - A(t_n)`` and ``f_t`` the exact time derivative at
  ``(t_n, y_n)``, for ``i = 1..8``
  ``Y_i = y_n + sum_{j<i} a_ij U_j`` and
  ``M U_i = A(t_n + c_i h) Y_i + c(t_n + c_i h) + sum_{j<i} (C_ij / h) U_j
  + h d_i f_t``; then ``y_{n+1} = Y_8 + U_8`` and the error vector is
  ``U_8`` (the embedded solution is ``Y_8``);
- error norm ``err = sqrt(mean((U_8,i / sc_i)^2))``,
  ``sc_i = atol + rtol max(|y_n,i|, |y_n+1,i|)``; accept when ``err <= 1``;
- Gustafsson's predictive controller (HW II §IV.8) as one function,
  :func:`controller` (spec §3.4, tested by T24): ``q = 5``, ``safe = 0.9``
  and ``fac`` clamped to ``[1/6, 5]``, ``h_new = h / fac``;
  ``err_acc = max(err, 1e-2)``; no growth on the first accepted step after a
  rejection, and no shrinking below ``h_before`` after an accepted step
  adjusted to a save time in ``"clip"`` mode;
- initial step by Hairer's ``hinit`` (HNW I §II.4, eq. 4.14, in the form of
  Hairer's ``dopri5.f``, exponent 1/5, two evaluations of ``f``) followed by
  the floor ``h >= 100 * 16 eps max(|t0|, 1)`` (spec §3.5);
- save times by ``"clip"`` (steps land on every save time) or ``"dense"``
  (steps clipped to ``t_end`` only, the quartic continuous extension at the
  save times) (spec §3.6, ADR 0013);
- ``STEP_TOO_SMALL`` when ``|h| < 16 eps max(|t|, 1)`` before an attempt;
  a non-finite entry of ``M`` gives ``NON_FINITE`` and a
  ``numpy.linalg.LinAlgError`` gives ``SINGULAR_MATRIX`` (spec §3.8).
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from omnitool.tableaus import rodas5p as tab

__all__ = [
    "MAX_STEPS",
    "NON_FINITE",
    "NOT_RUN",
    "SINGULAR_MATRIX",
    "STEP_TOO_SMALL",
    "SUCCESS",
    "AffineSystem",
    "MemberResult",
    "coefficients",
    "controller",
    "dense_eval",
    "error_norm",
    "hinit",
    "initial_step_floor",
    "integrate",
    "make_system",
    "rhs",
    "step",
    "system",
    "time_derivative",
]

# Status codes, Phase 0 spec §6 and Phase 1 spec §6 (mirrored by
# omnitool.status.Status; a test checks).
NOT_RUN = -1
SUCCESS = 0
MAX_STEPS = 1
STEP_TOO_SMALL = 2
NON_FINITE = 3
SINGULAR_MATRIX = 4

# Controller constants, spec §3.4.
Q = 5  # embedded order plus one
SAFE = 0.9
FAC_MIN_DEN = 6  # fac >= 1/6: the step grows by at most 6
FAC_MAX = 5  # fac <= 5: the step shrinks by at most 5
ERR_ACC_FLOOR = 1e-2
STEP_FLOOR_EPS = 16
INITIAL_FLOOR_FACTOR = 100  # spec §3.5
STRETCH = 1.01  # spec §3.6, Phase 0's rule

SAVE_MODES = ("clip", "dense")

Coeff = Callable[[np.floating, np.ndarray], tuple[np.ndarray, np.ndarray]]


@dataclass(frozen=True)
class AffineSystem:
    """The shared blocks of one problem, cast to ``dtype``, and its coefficient function."""

    a0: np.ndarray
    """``(n_state, n_state)``."""
    c0: np.ndarray
    """``(n_state,)``."""
    b: np.ndarray
    """``(n_coeff, n_state, n_state)``."""
    d: np.ndarray
    """``(n_coeff, n_state)``."""
    coeff: Coeff | None
    """``coeff(t, p) -> (g, dg)``, each ``(n_coeff,)``; never called if ``n_coeff == 0``."""
    time_dependent: bool
    n_coeff: int

    @property
    def n_state(self) -> int:
        return int(self.a0.shape[0])

    @property
    def dtype(self) -> type[np.floating]:
        return self.a0.dtype.type


def make_system(
    a0: np.ndarray,
    c0: np.ndarray,
    b: np.ndarray,
    d: np.ndarray,
    coeff: Coeff | None,
    time_dependent: bool = True,
    dtype: type[np.floating] = np.float64,
) -> AffineSystem:
    """Cast the blocks to ``dtype`` and bundle them with the coefficient function."""
    a0 = np.asarray(a0, dtype=dtype)
    n = a0.shape[0]
    b = np.asarray(b, dtype=dtype).reshape(-1, n, n)
    n_coeff = b.shape[0]
    return AffineSystem(
        a0=a0,
        c0=np.asarray(c0, dtype=dtype).reshape(n),
        b=b,
        d=np.asarray(d, dtype=dtype).reshape(n_coeff, n),
        coeff=coeff,
        time_dependent=bool(time_dependent),
        n_coeff=int(n_coeff),
    )


class MemberResult(NamedTuple):
    """Result for one member; the cpu backend stacks these into a BatchResult."""

    y: np.ndarray
    """``(n_save, n_state)``; NaN from the first unreached save time on."""
    status: int
    n_accepted: int
    n_rejected: int
    n_fev: int
    """Evaluations of ``A(t) Y + c(t)`` actually made."""
    n_lu: int
    """Factorisations: one per step attempt (spec §5)."""
    n_solve: int
    """Solve pairs: eight per step attempt (spec §5)."""
    h_last: float
    """Size of the last accepted step as taken (0 if none)."""


class _Consts(NamedTuple):
    a: np.ndarray
    C: np.ndarray
    c: np.ndarray
    d: np.ndarray
    H: np.ndarray
    gamma: np.floating
    one: np.floating
    zero: np.floating


def _consts(dtype: type[np.floating]) -> _Consts:
    arrs = tab.as_arrays(dtype)
    return _Consts(
        a=arrs["a"],
        C=arrs["C"],
        c=arrs["c"],
        d=arrs["d"],
        H=arrs["H"],
        gamma=dtype(arrs["gamma"][()]),
        one=dtype(1),
        zero=dtype(0),
    )


class _CtrlConsts(NamedTuple):
    one: np.floating
    inv_q: np.floating
    safe: np.floating
    fac_min: np.floating
    fac_max: np.floating
    err_acc_floor: np.floating


@functools.cache
def _ctrl_consts(dtype: type[np.floating]) -> _CtrlConsts:
    """The constants of spec §3.4 in ``dtype``, built once per dtype."""
    one = dtype(1)
    return _CtrlConsts(
        one=one,
        inv_q=one / dtype(Q),
        safe=dtype(SAFE),
        fac_min=one / dtype(FAC_MIN_DEN),
        fac_max=dtype(FAC_MAX),
        err_acc_floor=dtype(ERR_ACC_FLOOR),
    )


# --------------------------------------------------------------------------
# The member's system
# --------------------------------------------------------------------------


def coefficients(
    sys: AffineSystem, t: np.floating, p: np.ndarray, dtype: type[np.floating] = np.float64
) -> tuple[np.ndarray, np.ndarray]:
    """``(g, dg)`` of the member at time ``t``, in ``dtype``.

    With ``n_coeff == 0`` the coefficient function is not called and both are
    empty. ``dg`` is returned as the function gives it; callers ignore it for
    a problem with ``time_dependent=False``.
    """
    if sys.n_coeff == 0 or sys.coeff is None:
        empty = np.zeros(0, dtype=dtype)
        return empty, empty.copy()
    g, dg = sys.coeff(dtype(t), np.asarray(p, dtype=dtype))
    g = np.asarray(g, dtype=dtype).reshape(sys.n_coeff)
    dg = np.asarray(dg, dtype=dtype).reshape(sys.n_coeff)
    return g, dg


def system(sys: AffineSystem, g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``A = a0 + sum_k g_k b[k]`` and ``c = c0 + sum_k g_k d[k]``, summed in order of ``k``."""
    a = sys.a0.copy()
    c = sys.c0.copy()
    for k in range(sys.n_coeff):
        a = a + g[k] * sys.b[k]
        c = c + g[k] * sys.d[k]
    return a, c


def time_derivative(sys: AffineSystem, dg: np.ndarray, y: np.ndarray) -> np.ndarray:
    """``f_t = sum_k dg_k (b[k] y + d[k])``, summed in order of ``k``."""
    ft = np.zeros_like(y)
    for k in range(sys.n_coeff):
        ft = ft + dg[k] * (sys.b[k] @ y + sys.d[k])
    return ft


def rhs(a: np.ndarray, c: np.ndarray, y: np.ndarray) -> np.ndarray:
    """``f = A y + c``: one evaluation in the sense of ``n_fev``."""
    return a @ y + c


class _Evaluator:
    """``A(t), c(t)`` of one member, memoised by stage time within one attempt."""

    def __init__(
        self,
        sys: AffineSystem,
        p: np.ndarray,
        dtype: type[np.floating],
        g_fixed: np.ndarray | None,
    ) -> None:
        self.sys = sys
        self.p = p
        self.dtype = dtype
        self.fixed: tuple[np.ndarray, np.ndarray] | None = None
        if not sys.time_dependent or sys.n_coeff == 0:
            if g_fixed is None:
                g_fixed = np.zeros(0, dtype=dtype) if sys.n_coeff == 0 else None
            if g_fixed is not None:
                self.fixed = system(sys, g_fixed)
        self.g_fixed = g_fixed

    def at(self, t: np.floating) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """``(A, c, dg)`` at ``t``; ``dg`` is ``None`` when ``f_t = 0``."""
        if self.fixed is not None:
            return self.fixed[0], self.fixed[1], None
        g, dg = coefficients(self.sys, t, self.p, self.dtype)
        if not self.sys.time_dependent:
            # time_dependent=False without a frozen g: the start time of the
            # call is taken as t0 (the one-step entry point does this).
            self.fixed = system(self.sys, g)
            return self.fixed[0], self.fixed[1], None
        a, c = system(self.sys, g)
        return a, c, dg


# --------------------------------------------------------------------------
# One step, the error norm, the dense output
# --------------------------------------------------------------------------


def _step(
    ev: _Evaluator,
    cs: _Consts,
    t: np.floating,
    y: np.ndarray,
    h: np.floating,
    dtype: type[np.floating],
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """One attempt; returns ``(y_new, U, status, n_fev)``."""
    n = y.shape[0]
    u = np.zeros((tab.N_STAGES, n), dtype=dtype)

    # 1. J = A(t_n) and f_t at (t_n, y_n).
    cache: dict[float, tuple[np.ndarray, np.ndarray, np.ndarray | None]] = {}
    a_n, c_n, dg_n = ev.at(t)
    cache[float(t)] = (a_n, c_n, dg_n)
    ft = None if dg_n is None else time_derivative(ev.sys, dg_n, y)

    # 2. M = I (1 / (h γ)) - J: one multiplication, one division.
    shift = cs.one / (h * cs.gamma)
    m = np.eye(n, dtype=dtype) * shift - a_n
    if not np.all(np.isfinite(m)):
        return y, u, NON_FINITE, 0

    # 3. The eight stages.
    n_fev = 0
    y_i = y
    for i in range(tab.N_STAGES):
        y_i = y.copy() if i == 0 else y + cs.a[i, :i] @ u[:i]
        t_i = t + cs.c[i] * h
        key = float(t_i)
        if key not in cache:
            cache[key] = ev.at(t_i)
        a_i, c_i, _ = cache[key]
        r = rhs(a_i, c_i, y_i)
        n_fev += 1
        if i > 0:
            r = r + (cs.C[i, :i] / h) @ u[:i]
        if ft is not None:
            r = r + (h * cs.d[i]) * ft
        try:
            u[i] = np.linalg.solve(m, r)
        except np.linalg.LinAlgError:
            return y, u, SINGULAR_MATRIX, n_fev

    # 4. y_{n+1} = Y_8 + U_8 (y_i is Y_8 here); the error vector is U_8.
    y_new = y_i + u[tab.N_STAGES - 1]
    return y_new, u, SUCCESS, n_fev


def step(
    sys: AffineSystem,
    t: np.floating,
    y: np.ndarray,
    h: np.floating,
    p: np.ndarray,
    dtype: type[np.floating] = np.float64,
    g_fixed: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """One Rodas5P step attempt of spec §3.2 from ``(t, y)`` with step ``h``.

    Returns ``(y_new, U, status)``: ``U`` is the ``(8, n_state)`` array of the
    stage vectors and ``U[7]`` the error vector. ``status`` is ``SUCCESS``,
    ``NON_FINITE`` (a non-finite entry of ``M``, before any solve) or
    ``SINGULAR_MATRIX`` (``numpy.linalg.LinAlgError``); on a failure
    ``y_new`` is ``y`` and ``U`` holds the stages completed so far.

    For a problem with ``time_dependent=False`` the coefficients are
    ``g_fixed`` if given, else they are evaluated at ``t`` (the member's
    ``t0`` when this is a first step).
    """
    cs = _consts(dtype)
    y = np.asarray(y, dtype=dtype)
    ev = _Evaluator(sys, np.asarray(p, dtype=dtype), dtype, g_fixed)
    y_new, u, status, _ = _step(ev, cs, dtype(t), y, dtype(h), dtype)
    return y_new, u, status


def error_norm(
    err_vec: np.ndarray,
    y_old: np.ndarray,
    y_new: np.ndarray,
    rtol: np.floating,
    atol: np.floating,
) -> np.floating:
    """Scaled RMS norm of the error vector (spec §3.3)."""
    sc = atol + rtol * np.maximum(np.abs(y_old), np.abs(y_new))
    q = err_vec / sc
    return np.sqrt(np.mean(q * q))


def dense_eval(
    y_old: np.ndarray,
    y_new: np.ndarray,
    u: np.ndarray,
    theta: np.floating,
    dtype: type[np.floating] = np.float64,
) -> np.ndarray:
    """Quartic continuous extension of spec §3.6 at ``theta`` in ``[0, 1]``.

    ``K_m = sum_i H_mi U_i`` and
    ``y(θ) = (1 - θ) y_n + θ (y_{n+1} + (1 - θ) (K_1 + θ (K_2 + θ K_3)))``.
    ``theta = 0`` returns ``y_n`` and ``theta = 1`` returns ``y_{n+1}``
    bitwise (spec T15); the polynomial would reproduce them only up to the
    sign of a zero.
    """
    if theta == 0:
        return np.array(y_old, dtype=dtype, copy=True)
    if theta == 1:
        return np.array(y_new, dtype=dtype, copy=True)
    hh = tab.as_arrays(dtype)["H"]
    k = hh @ np.asarray(u, dtype=dtype)
    th = dtype(theta)
    th1 = dtype(1) - th
    return th1 * y_old + th * (y_new + th1 * (k[0] + th * (k[1] + th * k[2])))


# --------------------------------------------------------------------------
# Step-size controller
# --------------------------------------------------------------------------


def controller(
    err: np.floating | float,
    h: np.floating | float,
    h_acc: np.floating | float | None,
    err_acc: np.floating | float | None,
    after_reject: bool,
    h_before: np.floating | float | None,
    dtype: type[np.floating] = np.float64,
) -> tuple[bool, np.floating, np.floating | None, np.floating | None]:
    """Gustafsson's predictive controller of spec §3.4, one attempt.

    ``err`` is the error norm of the attempt and ``h`` its step as taken;
    ``h_acc`` and ``err_acc`` are those of the most recent accepted step of
    the member, or ``None`` if it has none; ``after_reject`` says the attempt
    immediately before was rejected; ``h_before`` is the step the controller
    had proposed before this one was adjusted to a save time, or ``None`` if
    it was not adjusted. All arithmetic is in ``dtype``.

    Returns ``(accept, h_new, h_acc, err_acc)``; the last two are the state
    after the call: on an accepted step ``h_acc = h`` and
    ``err_acc = max(err, 1e-2)``, on a rejection the state as passed in.
    ``fixed_step`` is the caller's business: it bypasses this function.
    """
    k = _ctrl_consts(dtype)
    err = dtype(err)
    h = dtype(h)
    h_acc = None if h_acc is None else dtype(h_acc)
    err_acc = None if err_acc is None else dtype(err_acc)
    accept = bool(err <= k.one)
    fac = min(max(err**k.inv_q / k.safe, k.fac_min), k.fac_max)
    if not accept:
        return False, dtype(h / fac), h_acc, err_acc
    if h_acc is not None and err_acc is not None:
        fac_gus = (h_acc / h) * (err * err / err_acc) ** k.inv_q / k.safe
        fac_gus = min(max(fac_gus, k.fac_min), k.fac_max)
        fac = max(fac, fac_gus)
    h_new = h / fac
    if after_reject:
        h_new = min(h_new, h)
    elif h_before is not None:
        h_new = max(h_new, dtype(h_before))
    return True, dtype(h_new), h, max(err, k.err_acc_floor)


# --------------------------------------------------------------------------
# Initial step
# --------------------------------------------------------------------------


def hinit(
    f: Callable[[np.floating, np.ndarray], np.ndarray],
    t0: np.floating,
    y0: np.ndarray,
    t_end: np.floating,
    rtol: np.floating,
    atol: np.floating,
    dtype: type[np.floating] = np.float64,
) -> tuple[np.floating, int]:
    """Hairer's initial step guess (HNW I §II.4, eq. 4.14), exponent 1/5.

    In the form of Hairer's ``dopri5.f`` that Phase 0 uses: unnormalised sums
    of squares, thresholds ``1e-10`` on them, and ``h <= |t_end - t0|``.
    ``f(t, y)`` is evaluated twice, at ``(t0, y0)`` and after an explicit Euler
    step. Returns ``(h, n_fev)`` with ``n_fev = 2``. The floor of spec §3.5 is
    applied by the caller (:func:`initial_step_floor`).
    """
    one = dtype(1)
    hmax = abs(dtype(t_end) - dtype(t0))
    f0 = f(t0, y0)
    sk = atol + rtol * np.abs(y0)
    dnf = np.sum((f0 / sk) ** 2)
    dny = np.sum((y0 / sk) ** 2)
    if dnf <= dtype(1e-10) or dny <= dtype(1e-10):
        h = dtype(1e-6)
    else:
        h = np.sqrt(dny / dnf) * dtype(0.01)
    h = min(h, hmax)
    y1 = y0 + h * f0
    f1 = f(t0 + h, y1)
    der2 = np.sqrt(np.sum(((f1 - f0) / sk) ** 2)) / h
    der12 = max(abs(der2), np.sqrt(dnf))
    if der12 <= dtype(1e-15):
        h1 = max(dtype(1e-6), abs(h) * dtype(1e-3))
    else:
        h1 = (dtype(0.01) / der12) ** (one / dtype(tab.ORDER))
    h = min(dtype(100) * abs(h), h1, hmax)
    return dtype(h), 2


def initial_step_floor(t0: np.floating, dtype: type[np.floating] = np.float64) -> np.floating:
    """``100 * 16 * eps * max(|t0|, 1)`` (spec §3.5)."""
    eps = dtype(np.finfo(dtype).eps)
    return dtype(INITIAL_FLOOR_FACTOR) * dtype(STEP_FLOOR_EPS) * eps * max(abs(t0), dtype(1))


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------


def integrate(
    sys: AffineSystem,
    y0: np.ndarray,
    p: np.ndarray,
    t0: float,
    t_end: float,
    t_save: np.ndarray,
    rtol: float,
    atol: float,
    dtype: type[np.floating] = np.float64,
    max_steps: int = 100_000,
    h0: float | None = None,
    fixed_step: float | None = None,
    save_mode: str = "clip",
) -> MemberResult:
    """Integrate one member from ``t0`` to ``t_end``, saving at ``t_save``.

    ``t_save`` is strictly increasing with ``t_save[0] == t0`` and
    ``t_save[-1] == t_end`` (validated by the public API, not here).
    ``fixed_step`` bypasses the controller: every step has that size, except
    that steps are still adjusted to the save times (``"clip"``) or to
    ``t_end`` (``"dense"``), and nothing is rejected unless it is not finite.
    ``h0`` is used as given; otherwise the initial step is :func:`hinit`
    followed by the floor of spec §3.5.
    """
    if save_mode not in SAVE_MODES:
        raise ValueError(f"save_mode must be one of {SAVE_MODES}, got {save_mode!r}")
    clip = save_mode == "clip"
    cs = _consts(dtype)
    eps = dtype(np.finfo(dtype).eps)
    floor_eps = dtype(STEP_FLOOR_EPS) * eps
    stretch = dtype(STRETCH)
    y = np.asarray(y0, dtype=dtype).copy()
    p = np.asarray(p, dtype=dtype)
    t_save = np.asarray(t_save, dtype=dtype)
    n_save = t_save.shape[0]
    out = np.full((n_save, y.shape[0]), np.nan, dtype=dtype)

    t = dtype(t0)
    t_end_d = dtype(t_end)
    rtol_d = dtype(rtol)
    atol_d = dtype(atol)
    fixed = None if fixed_step is None else dtype(fixed_step)

    n_accepted = 0
    n_rejected = 0
    n_fev = 0
    h_last = cs.zero
    status = NOT_RUN

    def result() -> MemberResult:
        n_lu = n_accepted + n_rejected
        return MemberResult(
            out, status, n_accepted, n_rejected, n_fev, n_lu, 8 * n_lu, float(h_last)
        )

    save_idx = 0
    while save_idx < n_save and t_save[save_idx] <= t:
        out[save_idx] = y
        save_idx += 1

    if not np.all(np.isfinite(y)):
        status = NON_FINITE
        return result()

    # time_dependent=False: the coefficients are evaluated once, at t0.
    g_fixed = None
    if not sys.time_dependent and sys.n_coeff > 0:
        g_fixed, _ = coefficients(sys, t, p, dtype)
    ev = _Evaluator(sys, p, dtype, g_fixed)

    if fixed is not None:
        h = fixed
    elif h0 is not None:
        h = dtype(h0)
    else:

        def f(ts: np.floating, ys: np.ndarray) -> np.ndarray:
            a, c, _ = ev.at(ts)
            return rhs(a, c, ys)

        h, extra = hinit(f, t, y, t_end_d, rtol_d, atol_d, dtype)
        n_fev += extra
        h = max(h, initial_step_floor(t, dtype))

    rejected_last = False  # the attempt immediately before was rejected
    # The controller's state: None until the member has an accepted step.
    h_acc: np.floating | None = None
    err_acc: np.floating | None = None

    while True:
        if t >= t_end_d:
            status = SUCCESS
            break
        if n_accepted + n_rejected >= max_steps:
            status = MAX_STEPS
            break
        if abs(h) < floor_eps * max(abs(t), cs.one):
            status = STEP_TOO_SMALL
            break

        # Adjust the step to the next save time ("clip") or to t_end ("dense").
        target = t_save[save_idx] if clip else t_end_d
        adjusted = False
        h_before = h
        if t + stretch * h >= target:
            h = target - t
            adjusted = True

        y_new, u, st, fev = _step(ev, cs, t, y, h, dtype)
        n_fev += fev
        if st != SUCCESS:
            n_rejected += 1
            status = st
            break
        err = error_norm(u[tab.N_STAGES - 1], y, y_new, rtol_d, atol_d)
        if not np.isfinite(err) or not np.all(np.isfinite(y_new)):
            n_rejected += 1
            status = NON_FINITE
            break

        if fixed is not None:
            accept, h_new = True, fixed
        else:
            accept, h_new, h_acc, err_acc = controller(
                err,
                h,
                h_acc,
                err_acc,
                rejected_last,
                h_before if clip and adjusted else None,
                dtype,
            )

        if accept:
            n_accepted += 1
            t_new = target if adjusted else t + h
            # Save times reached by this step.
            while save_idx < n_save and t_save[save_idx] <= t_new:
                ts = t_save[save_idx]
                if ts == t_new:
                    out[save_idx] = y_new
                else:
                    out[save_idx] = dense_eval(y, y_new, u, (ts - t) / h, dtype)
                save_idx += 1
            h_last = h
            rejected_last = False
            t = t_new
            y = y_new
        else:
            n_rejected += 1
            rejected_last = True
        h = dtype(h_new)

    return result()
