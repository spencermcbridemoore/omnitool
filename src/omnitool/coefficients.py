"""Host-side check of a coefficient function's time derivative (Phase 1 spec §2, ADR 0009).

A wrong ``dg`` lowers Rodas5P from order 5 to about 2 with no failure
status (spec T11), so :func:`check_coefficients` compares it with a central
difference of ``g`` before a run.
"""

from __future__ import annotations

import numpy as np

from omnitool.problem import AffineProblem

__all__ = ["check_coefficients"]


def check_coefficients(
    problem: AffineProblem,
    params: np.ndarray,
    t: float | np.ndarray,
    rel: float = 1e-6,
) -> None:
    """Compare ``dg`` with a central difference of ``g`` at every member and time.

    For each member (row of ``params``) and each time ``t_i``, in float64,
    with ``s = 1e-5 * max(1, |t_i|)``::

        fd_k = (g_k(t_i + s) - g_k(t_i - s)) / (2 s)

    and :class:`ValueError` naming the coefficient ``k``, the member and the
    time is raised when ``|dg_k - fd_k| > rel * max(1, |g_k|, |dg_k|)``, or
    when that comparison is not finite (a NaN in ``g``, ``dg`` or the
    difference).

    Parameters
    ----------
    problem
        The affine problem whose ``coeff_numpy`` is checked. With
        ``n_coeff == 0`` the function returns at once and ``coeff_numpy`` is
        never called.
    params
        ``(n_members, n_params)``, or a 1-D array taken as one member.
    t
        A scalar or a 1-D array of times.
    rel
        Relative tolerance of the comparison.
    """
    n_coeff = problem.n_coeff
    if n_coeff == 0:
        return None

    p = np.asarray(params, dtype=np.float64)
    if p.ndim == 1:
        p = p[None, :]
    if p.ndim != 2:
        raise ValueError(f"params must be 1-D or 2-D, got shape {p.shape}")
    if p.shape[1] != problem.n_params:
        raise ValueError(f"params has {p.shape[1]} columns, problem has {problem.n_params}")

    times = np.asarray(t, dtype=np.float64)
    if times.ndim == 0:
        times = times[None]
    if times.ndim != 1:
        raise ValueError(f"t must be a scalar or 1-D, got shape {times.shape}")

    def evaluate(ti: float, row: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        g, dg = problem.coeff_numpy(np.float64(ti), row)
        g = np.asarray(g, dtype=np.float64)
        dg = np.asarray(dg, dtype=np.float64)
        if g.shape != (n_coeff,) or dg.shape != (n_coeff,):
            raise ValueError(
                f"coeff_numpy returned shapes {g.shape} and {dg.shape}, expected ({n_coeff},)"
            )
        return g, dg

    for m in range(p.shape[0]):
        row = p[m]
        for ti in times:
            ti = float(ti)
            s = 1e-5 * max(1.0, abs(ti))
            g, dg = evaluate(ti, row)
            g_plus, _ = evaluate(ti + s, row)
            g_minus, _ = evaluate(ti - s, row)
            fd = (g_plus - g_minus) / (2.0 * s)
            diff = np.abs(dg - fd)
            bound = rel * np.maximum(1.0, np.maximum(np.abs(g), np.abs(dg)))
            bad = ~(diff <= bound)
            if np.any(bad):
                k = int(np.flatnonzero(bad)[0])
                raise ValueError(
                    f"{problem.name}: coefficient k={k} has dg={dg[k]!r} but the central "
                    f"difference gives {fd[k]!r} (|difference| {diff[k]!r} > bound "
                    f"{bound[k]!r}) for member {m} at t={ti!r}"
                )
    return None
