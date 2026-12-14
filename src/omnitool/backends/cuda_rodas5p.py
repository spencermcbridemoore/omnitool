"""``cuda`` backend, Rodas5P: ``rodas5p.cu`` on a CUDA device (Phase 1 spec §4-§5).

The kernel source is rendered by :func:`omnitool.kernels.render_rodas5p` and
compiled only through :func:`omnitool.backends.nvrtc.compile_module` (ADR
0004). Device arrays are member-fastest, as in :mod:`omnitool.backends.cuda`,
whose launch configuration and device helpers this module shares.

:func:`solve_rodas5p_cuda` solves one chunk of members and returns a
:class:`omnitool.backends.ChunkResult`. With ``max_launch_steps`` it launches
the chunk again and again, each launch bounded to that many step attempts
per member, while the members' state stays in device arrays (spec §4.3, ADR
0016); without it the chunk is one launch of the same kernel with a bound
that cannot be reached.

Besides it there are thin wrappers over the kernel's five test entry points
(spec §4.1): :func:`assemble_cuda`, :func:`factor_solve_cuda`,
:func:`step_cuda`, :func:`dense_cuda` and :func:`controller_cuda`. Unlike
``solve_batch`` they cast their inputs to ``dtype`` without checking for
loss. They do check every shape the kernel indexes by, before anything
reaches the device. Each of their launches is one step, one solve or one
evaluation per member.

CuPy is imported lazily so the package imports without it.
"""

from __future__ import annotations

import hashlib
import time
from typing import Any

import numpy as np

from omnitool import assembly, kernels
from omnitool.api import CUDA_MAX_STATES
from omnitool.backends import ChunkResult, nvrtc
from omnitool.backends.cuda import THREADS_PER_BLOCK, _cupy, _grid, _to_device
from omnitool.problem import AffineProblem
from omnitool.status import Status
from omnitool.tableaus import rodas5p as tab

__all__ = [
    "assemble_cuda",
    "controller_cuda",
    "dense_cuda",
    "factor_solve_cuda",
    "solve_rodas5p_cuda",
    "step_cuda",
]

_INT32_MAX = 2**31 - 1
# n_fev = 2 + 8 * (accepted + rejected) is an int32 on the device and in BatchResult.
_MAX_STEPS_LIMIT = (_INT32_MAX - 2) // 8
# The member index is an int; the last block is padded to THREADS_PER_BLOCK threads.
_MAX_MEMBERS = _INT32_MAX - THREADS_PER_BLOCK
# "No bound" is a bound that max_steps keeps out of reach (spec §4.1).
_NO_LAUNCH_BOUND = _INT32_MAX

# (digest of the problem, observables and precision, device id) -> loaded cupy.RawModule
_MODULES: dict[tuple[str, int], Any] = {}


def solve_rodas5p_cuda(
    problem: AffineProblem,
    y0: np.ndarray,
    params: np.ndarray,
    t0: float,
    t_end: float,
    t_save: np.ndarray,
    rtol: float,
    atol: float,
    dtype: type[np.floating],
    max_steps: int,
    h0: float | None,
    fixed_step: float | None,
    save_mode: str,
    observables: np.ndarray | None,
    save_state: bool,
    max_launch_steps: int | None = None,
    obs_d: Any | None = None,
) -> ChunkResult:
    """Rodas5P on one chunk of members of an ``AffineProblem`` (Phase 1 spec §3, §4).

    The chunk is launched until every member has finished: once without
    ``max_launch_steps``, otherwise with each launch bounded to that many
    step attempts per member (spec §4.3, ADR 0016). Between launches the
    members' state stays on the device; the outputs are downloaded after the
    last one. ``launch_seconds`` of the result holds the wall time of every
    launch, from just before it to just after the stream synchronisation,
    and ``seconds`` runs from just before the first launch, after the uploads
    and allocations have been synchronised, to just after the last
    synchronisation. A chunk without members launches nothing and touches
    neither CuPy nor the device.

    ``obs_d`` is the chunk's part of the batch's observables when they stay
    on the device for the group sums (spec §4.4;
    :meth:`omnitool.backends.cuda_group_sums.DeviceObservables.chunk`): a
    contiguous device array of ``n_save * n_obs * n_members`` reals, NaN
    everywhere, that the launches write as ``[n_save, n_obs, n_members]``.
    Without it the observables have a device array of the chunk's own. Either
    way the chunk's observables are downloaded into the result.

    ``y0``, ``params`` and ``observables`` are already in ``dtype``; the
    shared blocks are cast to it here, without a warning (spec §2).
    """
    n_members = _check_batch(problem, params, y0)
    n_save = t_save.shape[0]
    n_state = problem.n_state
    n_obs = 0 if observables is None else int(observables.shape[0])
    if max_steps > _MAX_STEPS_LIMIT:
        raise ValueError(
            f"max_steps={max_steps} exceeds {_MAX_STEPS_LIMIT} on the cuda backend: "
            "n_fev is an int32 counter"
        )
    if n_members > _MAX_MEMBERS:
        raise ValueError(f"n_members={n_members} exceeds {_MAX_MEMBERS} on the cuda backend")
    bound = _NO_LAUNCH_BOUND if max_launch_steps is None else min(max_launch_steps, _INT32_MAX)
    if bound < 1:
        raise ValueError(f"max_launch_steps must be a positive integer, got {max_launch_steps!r}")
    if obs_d is not None:
        # The launches write n_save * n_obs * n_members reals wherever it points.
        wanted = n_save * n_obs * n_members
        if (
            n_obs == 0
            or obs_d.dtype != np.dtype(dtype)
            or obs_d.size != wanted
            or not obs_d.flags.c_contiguous
        ):
            raise ValueError(
                f"obs_d must be a contiguous device array of {wanted} {np.dtype(dtype).name} "
                f"values for observables, got {obs_d.size} of dtype {obs_d.dtype}"
            )
    if n_members == 0:
        none = np.zeros(0, dtype=np.int32)
        return ChunkResult(
            y=np.empty((0, n_save, n_state), dtype=dtype) if save_state else None,
            obs=None if observables is None else np.empty((0, n_save, n_obs), dtype=dtype),
            status=none,
            n_accepted=none.copy(),
            n_rejected=none.copy(),
            n_fev=none.copy(),
            h_last=np.zeros(0, dtype=dtype),
            n_lu=none.copy(),
            n_solve=none.copy(),
            seconds=0.0,
            launch_seconds=(),
        )

    cp = _cupy()
    kernel = _module(problem, dtype, observables).get_function("rodas5p_solve")
    modes = kernels.rodas5p_modes()
    if fixed_step is not None:
        step_mode, h_given = modes["STEP_FIXED"], fixed_step
    elif h0 is not None:
        step_mode, h_given = modes["STEP_H0"], h0
    else:
        step_mode, h_given = modes["STEP_AUTO"], 0.0
    save_code = {"clip": modes["SAVE_CLIP"], "dense": modes["SAVE_DENSE"]}[save_mode]

    # The state array: y0 now, the members' state after every launch (spec §4.1).
    y_d = _to_device(y0, dtype)
    params_d = _to_device(params, dtype)
    t_save_d = cp.asarray(np.ascontiguousarray(t_save, dtype=dtype))
    t_d = cp.zeros(n_members, dtype=dtype)
    h_d = cp.zeros(n_members, dtype=dtype)
    h_acc_d = cp.zeros(n_members, dtype=dtype)
    err_acc_d = cp.zeros(n_members, dtype=dtype)
    h_last_d = cp.zeros(n_members, dtype=dtype)
    flags_d = cp.zeros(n_members, dtype=np.int32)
    save_idx_d = cp.zeros(n_members, dtype=np.int32)
    not_run = int(Status.NOT_RUN)
    status_d = cp.full(n_members, not_run, dtype=np.int32)
    n_accepted_d = cp.zeros(n_members, dtype=np.int32)
    n_rejected_d = cp.zeros(n_members, dtype=np.int32)
    n_fev_d = cp.zeros(n_members, dtype=np.int32)
    n_lu_d = cp.zeros(n_members, dtype=np.int32)
    n_solve_d = cp.zeros(n_members, dtype=np.int32)
    # NaN everywhere; the kernel writes only the save times a member reaches.
    # An output that is not wanted is one unread, unwritten element (spec §4.4).
    out_d = (
        cp.full((n_save, n_state, n_members), cp.nan, dtype=dtype)
        if save_state
        else cp.zeros(1, dtype=dtype)
    )
    if obs_d is None:
        obs_d = (
            cp.full((n_save, n_obs, n_members), cp.nan, dtype=dtype)
            if n_obs
            else cp.zeros(1, dtype=dtype)
        )

    def launch(resume: int) -> None:
        kernel(
            _grid(n_members),
            (THREADS_PER_BLOCK,),
            (
                np.int32(n_members),
                np.int32(n_save),
                np.int32(resume),
                np.int32(bound),
                dtype(t0),
                dtype(t_end),
                t_save_d,
                dtype(rtol),
                dtype(atol),
                np.int32(max_steps),
                np.int32(step_mode),
                dtype(h_given),
                np.int32(save_code),
                np.int32(1 if save_state else 0),
                params_d,
                y_d,
                t_d,
                h_d,
                h_acc_d,
                err_acc_d,
                flags_d,
                save_idx_d,
                status_d,
                n_accepted_d,
                n_rejected_d,
                n_fev_d,
                n_lu_d,
                n_solve_d,
                h_last_d,
                out_d,
                obs_d,
            ),
        )

    # Every unfinished member makes at least one attempt per launch, or finishes.
    launch_limit = max_steps // bound + 2
    launch_seconds: list[float] = []
    # Uploads and allocations finish before the chunk's timer starts (spec §4.3).
    stream = cp.cuda.get_current_stream()
    stream.synchronize()
    chunk_start = time.perf_counter()
    chunk_end = chunk_start
    resume = 0
    while True:
        start = time.perf_counter()
        launch(resume)
        stream.synchronize()
        chunk_end = time.perf_counter()
        launch_seconds.append(chunk_end - start)
        resume = 1
        if not bool(cp.any(status_d == not_run)):  # the status read of ADR 0016
            break
        if len(launch_seconds) >= launch_limit:
            raise RuntimeError(
                f"members are still unfinished after {len(launch_seconds)} launches of "
                f"{bound} attempts with max_steps={max_steps}: the kernel made no progress"
            )

    return ChunkResult(
        y=np.ascontiguousarray(cp.asnumpy(out_d).transpose(2, 0, 1)) if save_state else None,
        obs=(
            np.ascontiguousarray(
                cp.asnumpy(obs_d).reshape(n_save, n_obs, n_members).transpose(2, 0, 1)
            )
            if n_obs
            else None
        ),
        status=cp.asnumpy(status_d),
        n_accepted=cp.asnumpy(n_accepted_d),
        n_rejected=cp.asnumpy(n_rejected_d),
        n_fev=cp.asnumpy(n_fev_d),
        h_last=cp.asnumpy(h_last_d),
        n_lu=cp.asnumpy(n_lu_d),
        n_solve=cp.asnumpy(n_solve_d),
        seconds=chunk_end - chunk_start,
        launch_seconds=tuple(launch_seconds),
    )


def _blank_problem(n_state: int) -> AffineProblem:
    """An ``n_state`` problem with zero blocks and no coefficients.

    The factor-and-solve and controller entry points use nothing of the
    problem but ``N_STATE``; this is the problem their module is built for.
    """

    def no_coeff(t: np.floating, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return np.zeros(0, dtype=p.dtype), np.zeros(0, dtype=p.dtype)

    return AffineProblem(
        name=f"blank{n_state}",
        n_state=n_state,
        n_params=0,
        a0=np.zeros((n_state, n_state)),
        c0=np.zeros(n_state),
        b=np.zeros((0, n_state, n_state)),
        d=np.zeros((0, n_state)),
        coeff_numpy=no_coeff,
        coeff_cuda="",
        time_dependent=False,
    )


def _module(
    problem: AffineProblem, dtype: type[np.floating], observables: np.ndarray | None = None
) -> Any:
    """The compiled kernel module for ``problem`` at ``dtype`` on the current device.

    The shared blocks are cast to ``dtype`` here, without a warning (spec §2).
    ``observables``, already in ``dtype``, is rendered into the source (spec
    §4.4), so each ``W`` is a module of its own.
    """
    _check_problem(problem)
    cp = _cupy()
    obs = None if observables is None else np.ascontiguousarray(observables, dtype=dtype)
    digest = hashlib.sha256()
    for part in (
        b"" if obs is None else repr(obs.shape).encode() + obs.tobytes(),
        problem.coeff_cuda.encode(),
        repr((problem.n_state, problem.n_params, bool(problem.time_dependent))).encode(),
        repr(np.shape(problem.b)).encode(),
        np.ascontiguousarray(problem.a0, dtype=np.float64).tobytes(),
        np.ascontiguousarray(problem.c0, dtype=np.float64).tobytes(),
        np.ascontiguousarray(problem.b, dtype=np.float64).tobytes(),
        np.ascontiguousarray(problem.d, dtype=np.float64).tobytes(),
        np.dtype(dtype).name.encode(),
    ):
        digest.update(len(part).to_bytes(8, "little"))
        digest.update(part)
    key = (digest.hexdigest(), cp.cuda.Device().id)
    mod = _MODULES.get(key)
    if mod is None:
        tables = assembly.build_tables(problem.a0, problem.b, problem.c0, problem.d, dtype)
        source = kernels.render_rodas5p(
            problem.coeff_cuda, problem.n_params, tables, problem.time_dependent, dtype, obs
        )
        name = f"rodas5p_{problem.name}_{kernels.C_TYPES[dtype]}"
        mod = nvrtc.compile_module(source, "".join(c if c.isalnum() else "_" for c in name))
        _MODULES[key] = mod
    return mod


def _check_problem(problem: AffineProblem) -> None:
    """Refuse a problem the first cut does not run, or whose blocks disagree with ``n_state``.

    The kernel takes ``N_STATE`` from the blocks while the wrappers size
    their device arrays from ``problem.n_state``, so the two must agree
    (``build_tables`` checks the other blocks against ``a0``).
    """
    n = problem.n_state
    if n > CUDA_MAX_STATES:
        raise ValueError(
            f"n_state={n} exceeds {CUDA_MAX_STATES} on the cuda backend "
            "(ADR 0008: dense LU per member, first cut)"
        )
    if np.shape(problem.a0) != (n, n):
        raise ValueError(f"a0 must have shape ({n}, {n}), got {np.shape(problem.a0)}")


def _check_batch(problem: AffineProblem, params: np.ndarray, y: np.ndarray | None = None) -> int:
    """Refuse a batch whose shapes the kernel would index out of bounds; return ``n_members``.

    The kernel reads ``N_PARAMS`` rows of ``params_d`` and ``N_STATE`` rows of
    ``y_d`` for every member, whatever the arrays hold.
    """
    _check_problem(problem)
    if params.ndim != 2 or params.shape[1] != problem.n_params:
        raise ValueError(
            f"params must have shape (n_members, {problem.n_params}), got {params.shape}"
        )
    n_members = int(params.shape[0])
    if y is not None and y.shape != (n_members, problem.n_state):
        raise ValueError(f"y must have shape ({n_members}, {problem.n_state}), got {y.shape}")
    return n_members


def _launch(kernel: Any, n_members: int, args: tuple[Any, ...]) -> None:
    """One launch over ``n_members`` threads, synchronised; nothing for an empty batch."""
    if n_members > 0:
        kernel(_grid(n_members), (THREADS_PER_BLOCK,), args)
    _cupy().cuda.get_current_stream().synchronize()


def assemble_cuda(
    problem: AffineProblem,
    params: np.ndarray,
    t: float,
    dtype: type[np.floating] = np.float64,
) -> tuple[np.ndarray, np.ndarray]:
    """``A(t, p)`` and ``c(t, p)`` as the device assembles them (spec §4.2, T23).

    ``params`` is ``(n_members, n_params)``. Returns ``(a, c)`` with shapes
    ``(n_members, n_state, n_state)`` and ``(n_members, n_state)`` in
    ``dtype``; the matrix is the member's pattern values scattered into a
    dense one.
    """
    n_members = _check_batch(problem, params)
    cp = _cupy()
    n = problem.n_state
    kernel = _module(problem, dtype).get_function("rodas5p_assemble_once")
    params_d = _to_device(params, dtype)
    a_d = cp.full((n * n, n_members), cp.nan, dtype=dtype)
    c_d = cp.full((n, n_members), cp.nan, dtype=dtype)
    _launch(kernel, n_members, (np.int32(n_members), dtype(t), params_d, a_d, c_d))
    return (
        np.ascontiguousarray(cp.asnumpy(a_d).T).reshape(n_members, n, n),
        np.ascontiguousarray(cp.asnumpy(c_d).T),
    )


def factor_solve_cuda(
    m: np.ndarray,
    r: np.ndarray,
    dtype: type[np.floating] = np.float64,
) -> tuple[np.ndarray, np.ndarray]:
    """One device factor-and-solve of ``m x = r`` per member (spec §3.8, T20).

    ``m`` is ``(n_members, n, n)`` and ``r`` ``(n_members, n)``. Returns
    ``(x, status)``: ``x`` is ``(n_members, n)`` in ``dtype``, NaN for a
    member whose status is not ``SUCCESS``; ``status`` is ``(n_members,)``
    int32 (``NON_FINITE`` for a pivot that is not finite, ``SINGULAR_MATRIX``
    for a pivot equal to zero).
    """
    if m.ndim != 3 or m.shape[1] != m.shape[2] or m.shape[1] < 1:
        raise ValueError(f"m must have shape (n_members, n, n) with n >= 1, got {m.shape}")
    n_members, n = m.shape[0], m.shape[1]
    if r.shape != (n_members, n):
        raise ValueError(f"r must have shape ({n_members}, {n}), got {r.shape}")
    problem = _blank_problem(n)
    _check_problem(problem)
    cp = _cupy()
    kernel = _module(problem, dtype).get_function("rodas5p_factor_solve_once")
    mat_d = _to_device(m.reshape(n_members, n * n), dtype)
    rhs_d = _to_device(r, dtype)
    x_d = cp.full((n, n_members), cp.nan, dtype=dtype)
    status_d = cp.full(n_members, int(Status.NOT_RUN), dtype=np.int32)
    _launch(kernel, n_members, (np.int32(n_members), mat_d, rhs_d, x_d, status_d))
    return np.ascontiguousarray(cp.asnumpy(x_d).T), cp.asnumpy(status_d)


def step_cuda(
    problem: AffineProblem,
    y: np.ndarray,
    params: np.ndarray,
    t: float,
    h: float,
    dtype: type[np.floating] = np.float64,
    rtol: float = 1e-7,
    atol: float = 1e-9,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """One device ``step()`` of size ``h`` from ``(t, y)`` for every member (spec §3.2).

    ``y`` is ``(n_members, n_state)`` and ``params`` ``(n_members, n_params)``.
    Returns ``(y_new, u, err, status)``: ``y_new`` ``(n_members, n_state)``;
    ``u`` ``(n_members, 8, n_state)``, the stage vectors ``U_i``, of which
    ``u[:, 7]`` is the error vector; ``err`` ``(n_members,)``, the error norm
    of spec §3.3 for the given ``rtol`` and ``atol``; and ``status``
    ``(n_members,)`` int32, the outcome of the factorisation. The first three
    are NaN for a member whose status is not ``SUCCESS``.
    """
    n_members = _check_batch(problem, params, y)
    cp = _cupy()
    n = problem.n_state
    kernel = _module(problem, dtype).get_function("rodas5p_step_once")
    y_d = _to_device(y, dtype)
    params_d = _to_device(params, dtype)
    y_new_d = cp.full((n, n_members), cp.nan, dtype=dtype)
    u_d = cp.full((tab.N_STAGES, n, n_members), cp.nan, dtype=dtype)
    err_d = cp.full(n_members, cp.nan, dtype=dtype)
    status_d = cp.full(n_members, int(Status.NOT_RUN), dtype=np.int32)
    _launch(
        kernel,
        n_members,
        (
            np.int32(n_members),
            dtype(t),
            dtype(h),
            dtype(rtol),
            dtype(atol),
            y_d,
            params_d,
            y_new_d,
            u_d,
            err_d,
            status_d,
        ),
    )
    return (
        np.ascontiguousarray(cp.asnumpy(y_new_d).T),
        np.ascontiguousarray(cp.asnumpy(u_d).transpose(2, 0, 1)),
        cp.asnumpy(err_d),
        cp.asnumpy(status_d),
    )


def dense_cuda(
    problem: AffineProblem,
    y: np.ndarray,
    params: np.ndarray,
    t: float,
    h: float,
    theta: np.ndarray,
    dtype: type[np.floating] = np.float64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One device step of size ``h`` from ``(t, y)``, then ``dense()`` at each ``theta``.

    Returns ``(y_new, dense, status)`` with shapes ``(n_members, n_state)``,
    ``(n_members, n_theta, n_state)`` and ``(n_members,)`` (spec §3.6); the
    first two are NaN for a member whose status is not ``SUCCESS``.
    """
    n_members = _check_batch(problem, params, y)
    theta_h = np.ascontiguousarray(np.atleast_1d(theta), dtype=dtype)
    if theta_h.ndim != 1:
        raise ValueError(f"theta must be one-dimensional, got shape {theta_h.shape}")
    n_theta = theta_h.shape[0]
    cp = _cupy()
    n = problem.n_state
    kernel = _module(problem, dtype).get_function("rodas5p_dense_once")
    y_d = _to_device(y, dtype)
    params_d = _to_device(params, dtype)
    theta_d = cp.asarray(theta_h)
    y_new_d = cp.full((n, n_members), cp.nan, dtype=dtype)
    dense_d = cp.full((n_theta, n, n_members), cp.nan, dtype=dtype)
    status_d = cp.full(n_members, int(Status.NOT_RUN), dtype=np.int32)
    _launch(
        kernel,
        n_members,
        (
            np.int32(n_members),
            np.int32(n_theta),
            dtype(t),
            dtype(h),
            theta_d,
            y_d,
            params_d,
            y_new_d,
            dense_d,
            status_d,
        ),
    )
    return (
        np.ascontiguousarray(cp.asnumpy(y_new_d).T),
        np.ascontiguousarray(cp.asnumpy(dense_d).transpose(2, 0, 1)),
        cp.asnumpy(status_d),
    )


def controller_cuda(
    err: np.ndarray,
    h: np.ndarray,
    after_reject: np.ndarray,
    adjusted: np.ndarray,
    h_before: np.ndarray,
    has_acc: np.ndarray,
    h_acc: np.ndarray,
    err_acc: np.ndarray,
    dtype: type[np.floating] = np.float64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """One evaluation of the device ``controller()`` per member (spec §3.4, T24).

    Every argument is ``(n_members,)``. ``err`` is the error norm of an
    attempt of size ``h``; ``after_reject`` says whether the member's
    previous attempt was a rejection; ``adjusted`` whether the step was
    adjusted to a save time, in which case ``h_before`` is the step the
    controller had proposed (it is not read otherwise). ``has_acc``,
    ``h_acc`` and ``err_acc`` are the controller's state: whether an earlier
    step was accepted, and the step size and error norm of the most recent
    one (not read without one).

    Returns ``(accept, h_new, has_acc, h_acc, err_acc)``: ``accept`` and
    ``has_acc`` are boolean, the others in ``dtype``; the last three are the
    state after the call.
    """
    shapes = {
        np.shape(x) for x in (err, h, after_reject, adjusted, h_before, has_acc, h_acc, err_acc)
    }
    if len(shapes) != 1 or len(next(iter(shapes))) != 1:
        raise ValueError(f"every argument must have the same shape (n_members,), got {shapes}")
    n_members = int(np.shape(err)[0])
    cp = _cupy()

    def real(x: np.ndarray) -> Any:
        return cp.asarray(np.ascontiguousarray(x, dtype=dtype))

    def flag(x: np.ndarray) -> Any:
        return cp.asarray(np.ascontiguousarray(np.asarray(x, dtype=bool), dtype=np.int32))

    kernel = _module(_blank_problem(1), dtype).get_function("rodas5p_controller_once")
    has_acc_d = flag(has_acc)
    h_acc_d = real(h_acc)
    err_acc_d = real(err_acc)
    accept_d = cp.full(n_members, -1, dtype=np.int32)
    h_new_d = cp.full(n_members, cp.nan, dtype=dtype)
    _launch(
        kernel,
        n_members,
        (
            np.int32(n_members),
            real(err),
            real(h),
            flag(after_reject),
            flag(adjusted),
            real(h_before),
            has_acc_d,
            h_acc_d,
            err_acc_d,
            accept_d,
            h_new_d,
        ),
    )
    return (
        cp.asnumpy(accept_d) != 0,
        cp.asnumpy(h_new_d),
        cp.asnumpy(has_acc_d) != 0,
        cp.asnumpy(h_acc_d),
        cp.asnumpy(err_acc_d),
    )
