"""Per-backend dispatch for the Rodas5P test entry points (``docs/PHASE1_SPEC.md`` §4.1).

The one-step assertions of T12, T13(b), T13(c) and T15 need a single step
and a single dense evaluation from a member's initial state. On ``cpu`` they
go through the NumPy reference; the ``cuda`` entry points are added here, in
one place, in step 6 of the spec's order of work. Any backend without a
branch raises ``NotImplementedError`` rather than skipping silently.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from omnitool.reference import rodas5p_numpy as ref
from problems_affine import AffineCase

__all__ = ["DTYPES", "dense_once", "one_step"]

DTYPES: dict[str, type[np.floating]] = {"fp32": np.float32, "fp64": np.float64}


def _not_built(backend: str) -> NotImplementedError:
    return NotImplementedError(
        f"the Rodas5P test entry points have no {backend!r} branch yet "
        "(docs/PHASE1_SPEC.md §11, step 6)"
    )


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
    raise _not_built(backend)
