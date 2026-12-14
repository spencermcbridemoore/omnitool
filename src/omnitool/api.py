"""The public entry point ``solve_batch``: validation, scheduling and dispatch.

Phase 0 spec §2 defines the contract for a :class:`~omnitool.problem.Problem`
integrated by DOPRI5; Phase 1 spec §2 adds the
:class:`~omnitool.problem.AffineProblem` integrated by Rodas5P, and §4.3-§4.4
the launch order, chunking, bounded launches, observables and group sums. The
host loop over chunks lives here, above the backends: a backend entry point
solves one chunk, in as many launches as it needs, and returns a
:class:`omnitool.backends.ChunkResult`. With ``groups``, a backend that has an
observable store keeps the observables of the whole batch in it, across the
chunks, until its group sums have run once after the last chunk (§4.4).
"""

from __future__ import annotations

import warnings

import numpy as np

import omnitool.backends as backends
from omnitool import scheduling
from omnitool.problem import AffineProblem, BatchResult, Problem

__all__ = ["CUDA_MAX_STATES", "PRECISIONS", "SAVE_MODES", "solve_batch"]

PRECISIONS: dict[str, type[np.floating]] = {"fp32": np.float32, "fp64": np.float64}

SAVE_MODES: tuple[str, ...] = ("clip", "dense")
"""Save-time policies of Phase 1 spec §3.6 (ADR 0013)."""

CUDA_MAX_STATES = 35
"""Largest ``n_state`` of an ``AffineProblem`` on ``cuda`` in the first cut (ADR 0008)."""

_TIME_INDEPENDENCE_MEMBERS = 16
"""Members whose coefficients are compared at ``t0`` and ``t_end`` (Phase 1 spec §2)."""


def _cast_checked(name: str, arr: np.ndarray, dtype: type[np.floating]) -> np.ndarray:
    out = np.ascontiguousarray(arr, dtype=dtype)
    if (
        np.result_type(arr).kind == "f"
        and np.finfo(np.result_type(arr)).bits > np.finfo(dtype).bits
    ):
        back = out.astype(np.result_type(arr))
        if not np.array_equal(back, np.asarray(arr), equal_nan=True):
            warnings.warn(
                f"{name} loses information when cast to {dtype.__name__}",
                UserWarning,
                stacklevel=3,
            )
    return out


def _is_real(arr: np.ndarray) -> bool:
    return arr.dtype.kind in "fiu"


def _check_affine_blocks(problem: AffineProblem, dtype: type[np.floating]) -> None:
    n = problem.n_state
    a0_shape = np.shape(problem.a0)
    c0_shape = np.shape(problem.c0)
    b_shape = np.shape(problem.b)
    d_shape = np.shape(problem.d)
    for name in ("a0", "c0", "b", "d"):
        kind = np.asarray(getattr(problem, name)).dtype.kind
        if kind not in "fiu":
            raise ValueError(f"{name} must be real, got dtype kind {kind!r}")
    if a0_shape != (n, n):
        raise ValueError(f"a0 must have shape ({n}, {n}), got {a0_shape}")
    if c0_shape != (n,):
        raise ValueError(f"c0 must have shape ({n},), got {c0_shape}")
    if len(b_shape) != 3 or b_shape[1:] != (n, n):
        raise ValueError(f"b must have shape (n_coeff, {n}, {n}), got {b_shape}")
    if len(d_shape) != 2 or d_shape[1] != n:
        raise ValueError(f"d must have shape (n_coeff, {n}), got {d_shape}")
    if d_shape[0] != b_shape[0]:
        raise ValueError(f"b and d must have the same n_coeff, got {b_shape[0]} and {d_shape[0]}")
    # The blocks become constants of the kernel source in the run's precision
    # (Phase 1 spec §2), so it is the cast values that must be finite: a float64
    # entry beyond the range of float32 is an infinity there. The cast itself is
    # silent, as the spec says of the blocks.
    for name in ("a0", "c0", "b", "d"):
        with np.errstate(over="ignore"):
            cast = np.asarray(getattr(problem, name), dtype=np.float64).astype(dtype)
        if not np.all(np.isfinite(cast)):
            raise ValueError(
                f"{name} must be finite as {dtype.__name__}: the blocks become constants "
                "of the kernel source"
            )


def _check_time_independent(
    problem: AffineProblem, params: np.ndarray, t0: float, t_end: float
) -> None:
    """``time_dependent=False``: ``g`` must agree at ``t0`` and ``t_end`` (Phase 1 spec §2)."""
    for m in range(min(_TIME_INDEPENDENCE_MEMBERS, params.shape[0])):
        p = np.asarray(params[m], dtype=np.float64)
        g_start, _ = problem.coeff_numpy(np.float64(t0), p)
        g_end, _ = problem.coeff_numpy(np.float64(t_end), p)
        # A NaN parameter must reach the solver; it is not this check's business.
        if not np.array_equal(np.asarray(g_start), np.asarray(g_end), equal_nan=True):
            raise ValueError(
                f"problem {problem.name!r} declares time_dependent=False, but its "
                f"coefficients g differ between t0={t0} and t_end={t_end} for member {m}"
            )


def solve_batch(
    problem: Problem | AffineProblem,
    y0: np.ndarray,
    params: np.ndarray,
    t_span: tuple[float, float],
    t_save: np.ndarray,
    rtol: float = 1e-7,
    atol: float = 1e-9,
    precision: str = "fp64",
    backend: str = "cuda",
    max_steps: int = 100_000,
    h0: float | None = None,
    fixed_step: float | None = None,
    method: str | None = None,
    save_mode: str | None = None,
    sort_key: np.ndarray | None = None,
    chunk_size: int | None = None,
    max_launch_steps: int | None = None,
    observables: np.ndarray | None = None,
    save_state: bool = True,
    groups: np.ndarray | None = None,
    weights: np.ndarray | None = None,
) -> BatchResult:
    """Integrate every member of a batch with per-member adaptive stepping.

    A :class:`~omnitool.problem.Problem` is integrated by DOPRI5
    (``method="dopri5"``, ``docs/PHASE0_SPEC.md`` §2); an
    :class:`~omnitool.problem.AffineProblem` by Rodas5P
    (``method="rodas5p"``, ``docs/PHASE1_SPEC.md`` §2-§4). ``method=None``
    picks the method of the problem type; ``save_mode=None`` picks
    ``"dense"`` for DOPRI5 and ``"clip"`` for Rodas5P (ADR 0013).

    ``sort_key`` sets the launch order (a stable argsort, ADR 0010) and
    ``chunk_size``, a positive multiple of 32, splits it into consecutive
    launches (ADR 0014); neither changes any per-member result, which is
    always returned in the caller's member order. ``max_launch_steps``, a
    positive integer, bounds the step attempts a member makes in one launch
    (ADR 0016): a chunk is then launched again, its members' state kept on
    the device, until every member has finished. A launch lasts as long as
    its slowest member, so this is what keeps a launch short; it changes no
    result either. It is built for Rodas5P on ``cuda``, has no effect on
    ``cpu``, and DOPRI5 does not take it. The caller chooses the value.
    ``observables``, ``save_state=False``, ``groups`` and ``weights`` (ADR
    0012) are available for Rodas5P only.

    Two things a ``SUCCESS`` from ``method="rodas5p"`` does not promise
    (``docs/PHASE1_SPEC.md`` §3.6 and §3.7):

    - ``save_mode="dense"`` is not error-controlled. The interpolant's error
      is about ``2e-4 h^5 |y^(5)|`` whatever the stiffness, while on a stiff
      member sitting on its slow manifold the controller takes steps far
      larger than the interpolant can follow: on the Prothero-Robinson test
      problem with ``lambda = 1e5`` at ``(rtol, atol) = (1e-7, 1e-9)`` the
      interpolated save times are wrong by 400 times ``rtol * ymax + atol``
      with status ``SUCCESS``. Use it only when stiff members move little
      between save times; ``"clip"``, the default, lands a step on every save
      time, so every saved value is a step endpoint.
    - The error estimate does not see a weakly damped oscillation once
      ``omega * h`` exceeds about 5: Rodas5P, like every L-stable one-step
      method, then damps an oscillation that the exact solution keeps, and
      nothing flags it. An oscillation whose amplitude is only a few orders
      above ``atol`` can therefore be lost; on the 15-state stiff test problem
      the error reaches about 60 times ``rtol * ymax + atol``. Tighten
      ``atol`` relative to the amplitude that matters.

    See the two specs for the contract on shapes, casting and error
    conditions.
    """
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {tuple(PRECISIONS)}, got {precision!r}")
    if backend not in backends.KNOWN:
        raise ValueError(f"backend must be one of {backends.KNOWN}, got {backend!r}")
    dtype = PRECISIONS[precision]
    eps = float(np.finfo(dtype).eps)
    if rtol < 100 * eps:
        raise ValueError(f"rtol={rtol} is below 100 * eps({precision}) = {100 * eps:.3g}")
    if atol < 0:
        raise ValueError(f"atol must be non-negative, got {atol}")
    if max_steps < 1:
        raise ValueError("max_steps must be at least 1")
    if fixed_step is not None and fixed_step <= 0:
        raise ValueError("fixed_step must be positive")
    if h0 is not None and h0 <= 0:
        raise ValueError("h0 must be positive")

    t0, t_end = (float(t) for t in t_span)
    if not t_end > t0:
        raise ValueError(f"t_end must exceed t0, got t_span={t_span}")
    t_save_arr = np.asarray(t_save, dtype=np.float64)
    if t_save_arr.ndim != 1 or t_save_arr.shape[0] < 2:
        raise ValueError("t_save must be one-dimensional with at least two entries")
    if not np.all(np.diff(t_save_arr) > 0):
        raise ValueError("t_save must be strictly increasing")
    if t_save_arr[0] != t0 or t_save_arr[-1] != t_end:
        raise ValueError("t_save must start at t0 and end at t_end")

    # Method and save mode (Phase 1 spec §2, ADR 0013).
    affine = isinstance(problem, AffineProblem)
    if method is None:
        method = "rodas5p" if affine else "dopri5"
    if method not in backends.METHODS:
        raise ValueError(f"method must be one of {backends.METHODS}, got {method!r}")
    if method == "rodas5p" and not affine:
        raise ValueError("method='rodas5p' needs an AffineProblem, got a Problem")
    if method == "dopri5" and affine:
        raise ValueError("method='dopri5' does not run on an AffineProblem in Phase 1")
    if save_mode is None:
        save_mode = "dense" if method == "dopri5" else "clip"
    if save_mode not in SAVE_MODES:
        raise ValueError(f"save_mode must be one of {SAVE_MODES}, got {save_mode!r}")
    if save_mode == "clip" and method == "dopri5":
        raise ValueError("save_mode='clip' is not offered for method='dopri5' (ADR 0013)")

    y0_arr = np.asarray(y0)
    params_arr = np.asarray(params)
    if y0_arr.ndim != 2 or y0_arr.shape[1] != problem.n_state:
        raise ValueError(f"y0 must have shape (n_members, {problem.n_state}), got {y0_arr.shape}")
    if params_arr.ndim != 2 or params_arr.shape[1] != problem.n_params:
        raise ValueError(
            f"params must have shape (n_members, {problem.n_params}), got {params_arr.shape}"
        )
    if params_arr.shape[0] != y0_arr.shape[0]:
        raise ValueError("y0 and params must have the same number of members")
    n_members = y0_arr.shape[0]
    n_state = problem.n_state

    if isinstance(problem, AffineProblem):
        _check_affine_blocks(problem, dtype)
        if backend == "cuda" and n_state > CUDA_MAX_STATES:
            raise ValueError(
                f"n_state={n_state} exceeds {CUDA_MAX_STATES} on the cuda backend "
                "(ADR 0008: dense LU per member, first cut)"
            )

    # Scheduling (Phase 1 spec §4.3).
    sort_key_arr: np.ndarray | None = None
    if sort_key is not None:
        raw_key = np.asarray(sort_key)
        if not _is_real(raw_key):
            raise ValueError(f"sort_key must be real, got dtype {raw_key.dtype}")
        if raw_key.shape != (n_members,):
            raise ValueError(f"sort_key must have shape ({n_members},), got {raw_key.shape}")
        if raw_key.dtype.kind == "f" and np.any(np.isnan(raw_key)):
            raise ValueError("sort_key contains NaN")
        sort_key_arr = raw_key  # sorted in its own dtype: no rounding of integer keys
    if chunk_size is not None and (
        isinstance(chunk_size, bool)
        or not isinstance(chunk_size, int | np.integer)
        or chunk_size <= 0
        or chunk_size % scheduling.WARP_SIZE != 0
    ):
        raise ValueError(
            f"chunk_size must be a positive multiple of {scheduling.WARP_SIZE}, got {chunk_size!r}"
        )
    chunk = None if chunk_size is None else int(chunk_size)
    if max_launch_steps is not None and (
        isinstance(max_launch_steps, bool)
        or not isinstance(max_launch_steps, int | np.integer)
        or max_launch_steps <= 0
    ):
        raise ValueError(f"max_launch_steps must be a positive integer, got {max_launch_steps!r}")
    launch_steps = None if max_launch_steps is None else int(max_launch_steps)

    # Outputs (Phase 1 spec §4.4, ADR 0012).
    obs_arr: np.ndarray | None = None
    if observables is not None:
        obs_arr = np.asarray(observables)
        if not _is_real(obs_arr):
            raise ValueError(f"observables must be real, got dtype {obs_arr.dtype}")
        if obs_arr.ndim != 2 or obs_arr.shape[0] < 1 or obs_arr.shape[1] != n_state:
            raise ValueError(
                f"observables must have shape (n_obs, {n_state}) with n_obs >= 1, "
                f"got {obs_arr.shape}"
            )
        # W becomes constants of the kernel source in the run's precision (spec §2,
        # §4.4), so, as for the blocks, it is the cast values that must be finite.
        with np.errstate(over="ignore"):
            obs_cast = np.asarray(obs_arr, dtype=np.float64).astype(dtype)
        if not np.all(np.isfinite(obs_cast)):
            raise ValueError(
                f"observables must be finite as {dtype.__name__}: they become constants "
                "of the kernel source"
            )
    if not save_state and observables is None:
        raise ValueError("save_state=False needs observables")
    if groups is not None and observables is None:
        raise ValueError("groups needs observables")
    if weights is not None and groups is None:
        raise ValueError("weights needs groups")
    groups_arr: np.ndarray | None = None
    n_groups = 0
    if groups is not None:
        groups_arr = np.asarray(groups)
        if groups_arr.dtype.kind not in "iu":
            raise ValueError(f"groups must have an integer dtype, got {groups_arr.dtype}")
        if groups_arr.shape != (n_members,):
            raise ValueError(f"groups must have shape ({n_members},), got {groups_arr.shape}")
        if np.any(groups_arr < 0):
            raise ValueError("groups must be non-negative")
        n_groups = int(groups_arr.max()) + 1 if n_members > 0 else 0
    weights_arr: np.ndarray | None = None
    if weights is not None:
        weights_arr = np.asarray(weights)
        if not _is_real(weights_arr):
            raise ValueError(f"weights must be real, got dtype {weights_arr.dtype}")
        if weights_arr.shape != (n_members,):
            raise ValueError(f"weights must have shape ({n_members},), got {weights_arr.shape}")

    if isinstance(problem, AffineProblem) and not problem.time_dependent and problem.n_coeff > 0:
        _check_time_independent(problem, params_arr, t0, t_end)

    if method == "dopri5" and (
        observables is not None or not save_state or groups is not None or weights is not None
    ):
        raise NotImplementedError(
            "observables, save_state=False, groups and weights are implemented for "
            "method='rodas5p' only in Phase 1"
        )
    if method == "dopri5" and launch_steps is not None:
        raise NotImplementedError(
            "max_launch_steps is implemented for method='rodas5p' only (ADR 0016)"
        )

    y0_c = _cast_checked("y0", y0_arr, dtype)
    params_c = _cast_checked("params", params_arr, dtype)
    t_save_c = t_save_arr.astype(dtype)
    obs_c = None if obs_arr is None else _cast_checked("observables", obs_arr, dtype)
    weights_c = None if weights_arr is None else _cast_checked("weights", weights_arr, dtype)

    # Last: may raise NotImplementedError for a method, or for group sums, that a
    # backend does not have yet; nothing has been launched by then.
    run = backends.get(backend, method)
    group_sums = None if groups_arr is None else backends.get_group_sums(backend)
    # Only an entry point with launches to bound takes the bound (ADR 0016).
    bounded = (
        {"max_launch_steps": launch_steps}
        if backends.has_bounded_launches(backend, method)
        else {}
    )

    n_save = t_save_c.shape[0]
    y = np.empty((n_members, n_save, n_state), dtype=dtype) if save_state else None
    obs = None if obs_c is None else np.empty((n_members, n_save, obs_c.shape[0]), dtype=dtype)
    status = np.empty(n_members, dtype=np.int32)
    n_accepted = np.empty(n_members, dtype=np.int32)
    n_rejected = np.empty(n_members, dtype=np.int32)
    n_fev = np.empty(n_members, dtype=np.int32)
    h_last = np.empty(n_members, dtype=dtype)
    n_lu = np.empty(n_members, dtype=np.int32)
    n_solve = np.empty(n_members, dtype=np.int32)

    order = scheduling.launch_order(sort_key_arr, n_members)
    chunks = scheduling.split_chunks(order, chunk)
    # With groups, a backend that has a store keeps the observables of the whole
    # batch in it until the group sums have run, once, after the last chunk (spec
    # §4.4): on cuda a device array that every chunk's launches write into.
    kept = None
    if groups_arr is not None and n_members > 0:
        assert obs_c is not None
        new_store = backends.get_observable_store(backend)
        if new_store is not None:
            kept = new_store(chunks, t_save_c.shape[0], obs_c.shape[0], n_groups, dtype)
    chunk_seconds = np.empty(len(chunks), dtype=np.float64)
    chunk_launches = np.empty(len(chunks), dtype=np.int32)
    launch_seconds: list[float] = []
    for j, idx in enumerate(chunks):
        if method == "dopri5":
            res = run(
                problem, y0_c[idx], params_c[idx], t0, t_end, t_save_c, rtol, atol, dtype,
                max_steps, h0, fixed_step,
            )  # fmt: skip
        else:
            keep = {} if kept is None else {"obs_d": kept.chunk(j)}
            res = run(
                problem, y0_c[idx], params_c[idx], t0, t_end, t_save_c, rtol, atol, dtype,
                max_steps, h0, fixed_step, save_mode, obs_c, save_state, **bounded, **keep,
            )  # fmt: skip
        if y is not None:
            assert res.y is not None
            y[idx] = res.y
        if obs is not None:
            assert res.obs is not None
            obs[idx] = res.obs
        status[idx] = res.status
        n_accepted[idx] = res.n_accepted
        n_rejected[idx] = res.n_rejected
        n_fev[idx] = res.n_fev
        h_last[idx] = res.h_last
        n_lu[idx] = res.n_lu
        n_solve[idx] = res.n_solve
        chunk_seconds[j] = res.seconds
        # One launch per chunk unless the entry point says otherwise; none without members.
        launches = res.launch_seconds
        if launches is None:
            launches = (res.seconds,) if idx.shape[0] > 0 else ()
        chunk_launches[j] = len(launches)
        launch_seconds.extend(launches)

    attempts = n_accepted.astype(np.int64) + n_rejected.astype(np.int64)
    utilisation = scheduling.lane_utilisation(attempts[order])

    obs_grouped = None
    group_sum_seconds = 0.0
    if groups_arr is not None:
        assert obs is not None
        assert group_sums is not None
        w = np.ones(n_members, dtype=dtype) if weights_c is None else weights_c
        sums = group_sums(obs if kept is None else kept, groups_arr, w, n_groups)
        obs_grouped = sums.obs_grouped
        group_sum_seconds = float(sums.seconds)

    return BatchResult(
        y=y,
        status=status,
        n_accepted=n_accepted,
        n_rejected=n_rejected,
        n_fev=n_fev,
        h_last=h_last,
        n_lu=n_lu,
        n_solve=n_solve,
        obs=obs,
        obs_grouped=obs_grouped,
        lane_utilisation=utilisation,
        chunk_seconds=chunk_seconds,
        chunk_launches=chunk_launches,
        launch_seconds=np.array(launch_seconds, dtype=np.float64),
        group_sum_seconds=group_sum_seconds,
    )
