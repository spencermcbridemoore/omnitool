"""Per-backend dispatch for the Rodas5P test entry points (``docs/PHASE1_SPEC.md`` §4.1).

The one-step assertions of T12, T13(b), T13(c) and T15 need a single step
and a single dense evaluation from a member's initial state, T24 needs
one call of the step-size controller of spec §3.4, and T20 one
factor-and-solve of a given matrix and right-hand side (spec §3.8). On
``cpu`` the step, dense and controller entry points go through the NumPy
reference, and the factor-and-solve is written directly with NumPy in this
file without it. On ``cuda`` each goes through the kernel's own test entry
point (:mod:`omnitool.backends.cuda_rodas5p`), one member per launch. Any
backend without a branch raises ``NotImplementedError`` rather than skipping
silently.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from omnitool import Status
from omnitool.reference import rodas5p_numpy as ref
from problems_affine import AffineCase

__all__ = ["DTYPES", "controller_once", "dense_once", "factor_solve_once", "one_step"]

DTYPES: dict[str, type[np.floating]] = {"fp32": np.float32, "fp64": np.float64}


def _not_built(backend: str) -> NotImplementedError:
    return NotImplementedError(f"the Rodas5P test entry points have no {backend!r} branch")


def _require_success(status: int, what: str) -> None:
    if status != Status.SUCCESS:
        raise RuntimeError(f"{what} ended with status {status}")


def _cpu_step(
    case: AffineCase, h: float, dtype: type[np.floating], t: float
) -> tuple[np.ndarray, np.ndarray]:
    pr = case.problem
    system = ref.make_system(pr.a0, pr.c0, pr.b, pr.d, pr.coeff_numpy, pr.time_dependent, dtype)
    y0 = np.asarray(case.y0, dtype=dtype)
    p = np.asarray(case.params, dtype=dtype)
    y_new, u, status = ref.step(system, dtype(t), y0, dtype(h), p, dtype)
    if status != ref.SUCCESS:
        raise RuntimeError(f"one step of {case.name} with h={h} ended with status {status}")
    return y_new, u


def _cuda_member(case: AffineCase) -> tuple[np.ndarray, np.ndarray]:
    """The case as a batch of one member: ``(1, n_state)`` and ``(1, n_params)``."""
    return case.y0[None, :], case.params.reshape(1, case.problem.n_params)


def one_step(
    backend: str, case: AffineCase, h: float, precision: str, t: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """One Rodas5P step of size ``h`` from ``(t, case.y0)`` with ``case.params``.

    Returns ``(y_new, U)``, shapes ``(n_state,)`` and ``(8, n_state)``, in the
    run's dtype; ``U[7]`` is the error vector (spec §3.2).
    """
    dtype = DTYPES[precision]
    if backend == "cpu":
        return _cpu_step(case, h, dtype, t)
    if backend == "cuda":
        from omnitool.backends import cuda_rodas5p

        y0, params = _cuda_member(case)
        y_new, u, _, status = cuda_rodas5p.step_cuda(case.problem, y0, params, t, h, dtype)
        _require_success(int(status[0]), f"one step of {case.name} with h={h}")
        return y_new[0], u[0]
    raise _not_built(backend)


def dense_once(
    backend: str, case: AffineCase, h: float, theta: Sequence[float], precision: str
) -> tuple[np.ndarray, np.ndarray]:
    """One step of size ``h`` from ``(0, case.y0)``, then the interpolant at each ``theta``.

    Returns ``(y_new, dense)`` with ``dense`` of shape ``(len(theta), n_state)``,
    in the run's dtype (spec §3.6).
    """
    dtype = DTYPES[precision]
    if backend == "cpu":
        y_new, u = _cpu_step(case, h, dtype, 0.0)
        y0 = np.asarray(case.y0, dtype=dtype)
        dense = np.stack([ref.dense_eval(y0, y_new, u, dtype(th), dtype) for th in theta])
        return y_new, dense
    if backend == "cuda":
        from omnitool.backends import cuda_rodas5p

        y0, params = _cuda_member(case)
        y_new, dense, status = cuda_rodas5p.dense_cuda(
            case.problem, y0, params, 0.0, h, np.asarray(theta, dtype=dtype), dtype
        )
        _require_success(int(status[0]), f"one step of {case.name} with h={h}")
        return y_new[0], dense[0]
    raise _not_built(backend)


def controller_once(
    backend: str,
    precision: str,
    err: float,
    h: float,
    h_acc: float | None,
    err_acc: float | None,
    after_reject: bool,
    h_before: float | None,
) -> tuple[bool, np.floating, np.floating | None, np.floating | None]:
    """One call of the step-size controller of spec §3.4 (T24).

    The non-``None`` inputs are cast to the run's dtype; ``None`` means no
    earlier accepted step (``h_acc``, ``err_acc``) or a step not adjusted to
    a save time (``h_before``). Returns ``(accept, h_new, h_acc, err_acc)``,
    the last two being the controller's state after the call, in the run's
    dtype (``None`` stays ``None``).
    """
    dtype = DTYPES[precision]

    def cast(x: float | None) -> np.floating | None:
        return None if x is None else dtype(x)

    if backend == "cpu":
        return ref.controller(
            dtype(err),
            dtype(h),
            cast(h_acc),
            cast(err_acc),
            bool(after_reject),
            cast(h_before),
            dtype,
        )
    if backend == "cuda":
        from omnitool.backends import cuda_rodas5p

        # The device carries "none" as a flag beside the value: has_acc for
        # the state, adjusted for h_before. A value behind a cleared flag is
        # not read, so zero stands in for it.
        if (h_acc is None) != (err_acc is None):
            raise ValueError("h_acc and err_acc are both None or both given")

        def one(x: float | None) -> np.ndarray:
            return np.array([0.0 if x is None else x], dtype=dtype)

        accept, h_new, has_acc, h_acc_out, err_acc_out = cuda_rodas5p.controller_cuda(
            one(err),
            one(h),
            np.array([bool(after_reject)]),
            np.array([h_before is not None]),
            one(h_before),
            np.array([h_acc is not None]),
            one(h_acc),
            one(err_acc),
            dtype,
        )
        if not has_acc[0]:
            return bool(accept[0]), h_new[0], None, None
        return bool(accept[0]), h_new[0], h_acc_out[0], err_acc_out[0]
    raise _not_built(backend)


def factor_solve_once(
    backend: str, m: np.ndarray, r: np.ndarray, precision: str
) -> tuple[np.ndarray, int]:
    """One factor-and-solve of ``m x = r`` (spec §3.8, T20).

    ``m`` (``n x n``) and ``r`` (``n``) are cast to the run's dtype. Returns
    ``(x, status)``: ``x`` of shape ``(n,)`` in the run's dtype, all NaN
    unless ``status`` is ``Status.SUCCESS``; ``status`` is an ``int`` equal
    to a member of ``omnitool.Status`` (``NON_FINITE`` or
    ``SINGULAR_MATRIX`` otherwise).
    """
    dtype = DTYPES[precision]
    m_cast = np.asarray(m, dtype=dtype)
    r_cast = np.asarray(r, dtype=dtype)
    if backend == "cpu":
        # Spec §3.8, the cpu sentence: LAPACK factorises; a non-finite entry of
        # M ends the member with NON_FINITE before the solve, and a LinAlgError
        # maps to SINGULAR_MATRIX. Written here with NumPy, not through the
        # reference.
        nan = np.full(r_cast.shape, np.nan, dtype=dtype)
        if not np.all(np.isfinite(m_cast)):
            return nan, int(Status.NON_FINITE)
        try:
            x = np.linalg.solve(m_cast, r_cast)
        except np.linalg.LinAlgError:
            return nan, int(Status.SINGULAR_MATRIX)
        assert x.dtype == dtype, f"numpy.linalg.solve returned {x.dtype}, run dtype {dtype}"
        return x, int(Status.SUCCESS)
    if backend == "cuda":
        from omnitool.backends import cuda_rodas5p

        x, status = cuda_rodas5p.factor_solve_cuda(m_cast[None, :, :], r_cast[None, :], dtype)
        return x[0], int(status[0])
    raise _not_built(backend)
