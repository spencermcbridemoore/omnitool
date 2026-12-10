"""The 64-member Rodas5P batches of T16(a) and T22, with T22's ``W``, groups and weights.

Defined once (``docs/PHASE1_SPEC.md`` §8, T16(a), T22) so the scheduling and
observables tests cannot drift apart:

- the L batch: the four ``Delta`` of problem L cycled through the members,
  member ``i`` with ``Omega`` (parameter 1 of ``(Gamma, Omega, Delta)``)
  multiplied by ``1 + 1e-3 i``;
- the D batch: the five shifts of problem D cycled through the members,
  member ``i`` with the modulation depth ``p_6`` multiplied by ``1 + 1e-3 i``;

so no two members of a batch are alike (spec T16(a)). T22's ``W`` is
``default_rng(0).standard_normal((2, n_state))``, its weights are
``default_rng(1).random(64)`` and its groups ``i mod 4``, as the spec states.
Every array is returned in the run's dtype, cast here, so the API never sees
a lossy cast.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

import problems_affine as pa
from omnitool import AffineProblem, BatchResult

__all__ = [
    "DTYPES",
    "D_DEPTH",
    "L_OMEGA",
    "N_GROUPS",
    "N_MEMBERS",
    "PERTURBATION",
    "PER_MEMBER",
    "TOLERANCES",
    "RodasBatch",
    "d_batch",
    "groups",
    "l_batch",
    "observables",
    "solve",
    "weights",
]

N_MEMBERS = 64
PERTURBATION = 1e-3
N_GROUPS = 4
TOLERANCES: dict[str, tuple[float, float]] = {"fp64": (1e-7, 1e-9), "fp32": (1e-4, 1e-6)}
DTYPES: dict[str, type[np.floating]] = {"fp32": np.float32, "fp64": np.float64}
PER_MEMBER: tuple[str, ...] = (
    "y",
    "obs",
    "status",
    "n_accepted",
    "n_rejected",
    "n_fev",
    "n_lu",
    "n_solve",
    "h_last",
)
"""Every per-member field of a ``BatchResult`` (Phase 0 spec §2, Phase 1 spec §2)."""


@dataclass(frozen=True)
class RodasBatch:
    problem: AffineProblem
    y0: np.ndarray
    """``(n_members, n_state)`` in the run's dtype."""
    params: np.ndarray
    """``(n_members, n_params)`` in the run's dtype."""
    t_end: float
    t_save: np.ndarray
    """float64 save grid of §7."""
    shift: np.ndarray
    """``(n_members,)`` float64 natural sort key: ``Delta`` for L, the shift for D."""


def _cycled(
    cases: tuple[pa.AffineCase, ...],
    keys: tuple[float, ...],
    dtype: type[np.floating],
    n_members: int,
    perturbed: int | None,
) -> RodasBatch:
    """Cycle ``cases`` through ``n_members``; scale column ``perturbed`` of the parameters.

    With ``perturbed`` an index, member ``i`` has that parameter multiplied by
    ``1 + 1e-3 i`` (in float64, before the cast); with ``None`` the members
    are the cases themselves. ``keys`` are the natural sort keys of the cases.
    """
    members = [cases[i % len(cases)] for i in range(n_members)]
    y0, params = pa.batch(members)
    if perturbed is not None:
        params = params.copy()
        params[:, perturbed] *= 1.0 + PERTURBATION * np.arange(n_members)
    return RodasBatch(
        problem=cases[0].problem,
        y0=y0.astype(dtype),
        params=params.astype(dtype),
        t_end=cases[0].t_end,
        t_save=pa.save_grid(cases[0]),
        shift=np.array([keys[i % len(keys)] for i in range(n_members)], dtype=np.float64),
    )


L_OMEGA = 1
"""Column of ``Omega`` in L's parameters ``(Gamma, Omega, Delta)``."""
D_DEPTH = 6
"""Column of the modulation depth ``p_6`` in D's parameters."""


def l_batch(dtype: type[np.floating], n_members: int = N_MEMBERS) -> RodasBatch:
    """Problem L, ``Delta in {0, 2, 20, 200}`` cycled, ``Omega`` scaled by ``1 + 1e-3 i``.

    ``shift`` is the unperturbed ``Delta`` of each member.
    """
    deltas = tuple(float(c.params[2]) for c in pa.L_CASES)
    return _cycled(pa.L_CASES, deltas, dtype, n_members, perturbed=L_OMEGA)


def d_batch(
    dtype: type[np.floating], n_members: int = N_MEMBERS, perturb: bool = True
) -> RodasBatch:
    """Problem D, the five shifts cycled; with ``perturb``, ``p_6`` scaled by ``1 + 1e-3 i``."""
    return _cycled(
        pa.D_CASES, pa.D_SHIFTS, dtype, n_members, perturbed=D_DEPTH if perturb else None
    )


def observables(n_state: int, dtype: type[np.floating]) -> np.ndarray:
    """T22's random ``W``, ``(2, n_state)``, seed 0, cast to the run's dtype."""
    return np.random.default_rng(0).standard_normal((2, n_state)).astype(dtype)


def groups(n_members: int = N_MEMBERS) -> np.ndarray:
    """T22's groups ``i mod 4``."""
    return np.arange(n_members) % N_GROUPS


def weights(dtype: type[np.floating], n_members: int = N_MEMBERS) -> np.ndarray:
    """T22's weights, uniform on ``[0, 1)``, seed 1, cast to the run's dtype."""
    return np.random.default_rng(1).random(n_members).astype(dtype)


def solve(
    batch: RodasBatch,
    backend: str,
    precision: str,
    perm: np.ndarray | None = None,
    **kw: Any,
) -> BatchResult:
    """Solve ``batch`` at T16(a)'s tolerances for ``precision``.

    With ``perm`` the members are passed in the order ``perm``; per-member
    keyword arrays (``sort_key``, ``groups``, ``weights``) are permuted with
    them. On a device backend the solve carries the launch budget of spec §8
    unless ``max_launch_steps`` is given (:func:`problems_affine.solve_rodas5p`).
    """
    rtol, atol = TOLERANCES[precision]
    y0, params = batch.y0, batch.params
    if perm is not None:
        y0, params = y0[perm], params[perm]
        for name in ("sort_key", "groups", "weights"):
            if kw.get(name) is not None:
                kw[name] = np.asarray(kw[name])[perm]
    return pa.solve_rodas5p(
        batch.problem,
        y0,
        params,
        t_span=(0.0, batch.t_end),
        t_save=batch.t_save,
        rtol=rtol,
        atol=atol,
        precision=precision,
        backend=backend,
        **kw,
    )
