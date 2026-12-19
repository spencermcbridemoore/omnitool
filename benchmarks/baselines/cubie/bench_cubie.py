"""The cubie baseline of omnitool Phase 1 (ADR 0011, ADR 0017, spec §10).

Runs the 561-class Doppler problem of ``problem.py`` through cubie
(https://github.com/cubiepy/cubie, MIT; pinned at 0.19.2), one member per
velocity class, float64, cubie's fast-math off, members sorted by the
magnitude of their Doppler shift, with the algorithms ``rodas3p`` and
``ros34pw2`` of ADR 0011 and, by ruling of 2026-12-18, cubie's own
``rodas5p`` as the like-for-like row against omnitool's Rodas5P. cubie is a
benchmark baseline, not a source: nothing of it is copied here, and nothing
of omnitool or its tests imports this folder.

Rules followed here (``AGENTS.md``, ADR 0011, ADR 0017, spec §10):

- **The equations are the adapter's.** The text handed to cubie is printed
  from the blocks of ``omnitool.adapters.rydiqule.extract_blocks``, number by
  number. The one thing typed here is the RF envelope as an expression
  (:data:`ENVELOPE_REAL`), because cubie takes symbols and RydIQule holds a
  callable; it is checked against that callable at 64 random times.
- **Checks before any solve.** The text handed to cubie, evaluated on the
  host, must reproduce ``A(t, p) y + c(t, p)`` from the blocks at 50 random
  points to ``1e-13`` relative; on the CPU simulator the same is asked of the
  right-hand side cubie generated from it; and cubie on its CPU simulator
  must reproduce the reference on four classes at a tight tolerance. A
  failed check ends the run and no manifest is written.
- **The verification layer is not cubie's.** The reference, its cross-check
  and the CPU rows are ``reference.py``: RydIQule and SciPy only.
- **Never ``ros3p``**, which ``algorithm="rosenbrock"`` resolves to: its
  embedded error estimate vanishes on every linear problem
  (``docs/handoff/cubie-deep-dive-results.md``).
- **cubie's cache** (generated source, compiled kernels) is kept in
  ``.cubie_cache/`` in this folder, which git ignores.
- **Every run writes a manifest** under ``benchmarks/results/``: the pin,
  cubie's settings, the checks, and for every run the error of every class
  against the reference, the error of the Doppler-summed signal as a
  fraction of its swing, and cubie's own counters.

Commands:

``host``
    The reference with its cross-check and the two CPU rows. No cubie, no
    GPU. Pin the process to performance cores with ``--cpu-affinity``; the
    rows are single-threaded. It writes the reference into
    ``.reference_cache/`` for the other commands.
``simulator``
    The checks, and cubie on its CPU simulator (``NUMBA_ENABLE_CUDASIM=1``,
    every CUDA device hidden from the process): steps, rejections, linear
    solves and errors, with no GPU contact of any kind. Simulator times are
    not timings and are recorded only to say what the run cost.

``ladder``
    The first launches on a GPU, and the only command here that touches one.
    For each algorithm at one tolerance: a cold compile, then one member over
    a span doubled from one save interval to the whole run, then the members
    doubled to all 561. It follows spec §10's launch limit and temperature
    rule and the workstation's GPU rules, all of them in :func:`ladder` and
    :class:`Launcher`:

    - before any device contact, and again before each algorithm's kernel,
      it exits while another Python process is on the device and reads the
      free device memory; a kernel whose expected reservation would leave
      less than 4 GiB free is recorded as not run and nothing of it is
      launched;
    - the first launch of a kernel is the smallest of the ladder; every
      later one is predicted as twice the launch before it and is not made
      when that prediction is not under 0.75 s;
    - the temperature is read before and after every launch, and a reading
      above 80 C ends the process;
    - a launch that took more than 0.75 s, a launch that raised, a member
      that failed, a solve that cubie split into several launches and an
      output that misses the reference each end the process;
    - no launch is made twice and nothing is retried. A stop writes no
      manifest; every reading and every launch is printed as it happens.

    The sweep and the replication are not in this file: they are ruled after
    the ladder's report.
"""

from __future__ import annotations

import argparse
import datetime as dt
import functools
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import traceback
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import problem as pb
import reference as rf
import scipy

import omnitool

REPO = pb.REPO
HERE = Path(__file__).resolve().parent
if str(REPO / "benchmarks") not in sys.path:
    sys.path.insert(0, str(REPO / "benchmarks"))
# The provenance helpers, the affinity and the GPU queries of the project's own benchmark.
import bench_rodas5p as shared  # type: ignore[import-not-found]  # noqa: E402

phase0 = shared.phase0

CUBIE_PIN: dict[str, str] = {"cubie": "0.19.2", "cubie-numba-cuda-mlir": "0.6.0.1"}
"""The releases this baseline is pinned to (ADR 0017: "Pin 0.19.2")."""
PIN_RECORDED: tuple[str, ...] = (
    "cubie", "cubie-numba-cuda-mlir", "cuda-bindings", "cuda-core", "cuda-pathfinder",
    "cuda-toolkit", "nvidia-cuda-crt", "nvidia-cuda-nvcc", "nvidia-cuda-nvrtc",
    "nvidia-cuda-runtime", "nvidia-nvfatbin", "nvidia-nvjitlink", "nvidia-nvvm", "numpy",
    "scipy", "sympy", "rydiqule",
)  # fmt: skip
"""Distributions whose installed versions go into every manifest."""
ALGORITHMS: tuple[str, ...] = ("rodas3p", "ros34pw2", "rodas5p")
"""The two algorithms of ADR 0011 and, by ruling of 2026-12-18, cubie's ``rodas5p``.
``ros3p`` is never run (see the module docstring)."""
JIT_FLAGS: dict[str, bool] = {
    "nsz": False, "contract": True, "arcp": False, "afn": False, "reassoc": False, "ftz": False,
}  # fmt: skip
"""cubie's fast-math off (its default has nsz, arcp, afn and ftz on). FMA contraction
stays allowed, as in omnitool's own kernels (ADR 0002)."""
SAVE_EVERY = pb.END_TIME / (pb.NUM_PTS - 1)
"""cubie saves at ``t0 + k * save_every``; the problem's grid is ``linspace(0, 4, 401)``."""
OUTPUT_TYPES: tuple[str, ...] = ("state", "time", "iteration_counters")
COUNTER_ROWS: tuple[str, ...] = ("newton_iterations", "linear_solves", "steps", "rejected_steps")
"""Rows of cubie's ``iteration_counters`` (0.19.2, ``integrators/loops/ode_loop.py``):
``steps`` counts every attempt, accepted or rejected."""
CACHE_DIR = HERE / ".cubie_cache"
REFERENCE_CACHE = HERE / ".reference_cache" / "reference.npz"

STATE_NAMES_FORMAT = "y{:02d}"
"""State ``i`` of ``dm_basis`` is ``y00, y01, ...``: cubie orders its states by name."""
PARAMETER_NAME = "v"
"""The member's one parameter: its velocity in units of ``vP``."""
ENVELOPE_NAME = "f_re"
ENVELOPE_REAL = "1.0 + 0.3*sin({omega!r}*t)"
"""The real part of the RF envelope as cubie takes it; ``omega`` is ``2 pi * 0.5`` from the
ladder module's ``TWO_PI``. It is the twin of ``rydiqule_ladder.rf_envelope`` and is checked
against that callable. The envelope is real, so the imaginary time block gets no term."""
ENVELOPE_TOL = 4e-16
"""The expression against RydIQule's callable: two roundings of a value near one."""
EQUATION_TOL = 1e-13
"""The equations handed to cubie against the blocks, relative (the brief, and AD1's bound)."""
EQUATION_POINTS = 50
ENVELOPE_POINTS = 64
SIMULATOR_CHECK_TOL = (1e-8, 1e-10)
"""``(rtol, atol)`` of the check that cubie on its CPU simulator reproduces the reference."""
SIMULATOR_CHECK_UNITS = 100.0
"""That check's bound, in units of ``rtol * max|y_ref| + atol`` of the class: a wrong
problem misses by many thousands of units, a right one by a few. The gate on the output
of every device launch uses the same bound at the launch's own tolerance."""

LAUNCH_LIMIT_S: float = shared.LAUNCH_LIMIT_S
"""Spec §10 and the workstation's GPU rules: every launch stays under 0.75 s."""
MAX_TEMPERATURE_C: int = shared.MAX_TEMPERATURE_C
"""A reading above 80 C stops all GPU work (enforced by ``bench_rodas5p.TemperatureLog``)."""
MIN_FREE_DEVICE_MIB: int = shared.MIN_FREE_DEVICE_BYTES // 2**20
"""Device memory that must stay free (the workstation's GPU rules): 4 GiB."""
PREDICTION_FACTOR = 2.0
"""A launch is predicted as this many times the launch before it (spec §10's doubling
rule). Each rung of the ladder at most doubles the steps or the members of the last."""
EXPECTED_RESERVATION_MIB = 4096
"""Device memory a cubie kernel is assumed to reserve, until it has been measured: about
five times what omnitool's own 15-state FP64 driver reserves on this GPU (840 MiB). With
the 4 GiB that must stay free, a kernel is not launched with under 8 GiB free."""
LADDER_RTOL = 1e-5
"""The ladder's tolerance: on the simulator every member takes one step per save
interval at it, with no rejection, so the steps of every rung are known in advance."""
SAVE_TIME_TOL = 1e-11
"""Microseconds a saved time may lie from the save grid. cubie's saved times are the
grid's to rounding: 4.1e-14 us at most was measured. No state of the reference changes
faster than 0.13 per microsecond, so the measured deviations move a state by about
5e-15, below what the reference is known to (4.2e-14), and this bound allows about
1e-12."""
SCHEMA = 1


# --------------------------------------------------------------------------
# The equations, as text for cubie
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class CubieEquations:
    """The problem as handed to cubie.

    ``lines`` are ``lhs = rhs`` strings: the envelope first, then one
    derivative per state in ``dm_basis`` order. ``states`` are cubie's state
    names in that order and ``parameter`` the name of the swept parameter.
    """

    lines: tuple[str, ...]
    states: tuple[str, ...]
    parameter: str

    def sha256(self) -> str:
        return hashlib.sha256("\n".join(self.lines).encode()).hexdigest()


def envelope_expression() -> str:
    """:data:`ENVELOPE_REAL` with the ladder module's angular frequency."""
    return ENVELOPE_REAL.format(omega=float(pb.rydiqule_ladder.TWO_PI * 0.5))


def cubie_equations(problem: pb.DopplerProblem) -> CubieEquations:
    """Print the blocks as equations for ``cubie.create_ODE_system``.

    Row ``i`` reads ``dy_i = sum_j (a0_ij + b_ij[doppler] * v + b_ij[time]
    * f_re) * y_j + c0_i + ...``. Every number is ``repr`` of the block's
    float64, which round-trips exactly; entries that are zero are left out.
    """
    blocks = problem.blocks
    n = blocks.n_state
    states = tuple(STATE_NAMES_FORMAT.format(i) for i in range(n))
    # The coefficient g_k of each block, as cubie will read it (COEFFICIENT_LABELS).
    symbols = {"doppler_0": PARAMETER_NAME, "rf_time_real": ENVELOPE_NAME, "rf_time_imag": None}
    g = [symbols[co.label] for co in blocks.coefficients]

    def scaled(base: float, block_values: np.ndarray) -> list[str]:
        parts = [repr(float(base))] if base != 0.0 else []
        for symbol, value in zip(g, block_values, strict=True):
            if symbol is not None and value != 0.0:
                parts.append(f"{float(value)!r}*{symbol}")
        return parts

    lines = [f"{ENVELOPE_NAME} = {envelope_expression()}"]
    for i in range(n):
        terms = []
        for j in range(n):
            parts = scaled(blocks.a0[i, j], blocks.b[:, i, j])
            if parts:
                terms.append(f"({' + '.join(parts)})*{states[j]}")
        terms += scaled(blocks.c0[i], blocks.d[:, i])
        lines.append(f"d{states[i]} = {' + '.join(terms) if terms else '0.0'}")
    return CubieEquations(lines=tuple(lines), states=states, parameter=PARAMETER_NAME)


def evaluate_equations(eqs: CubieEquations, t: float, v: float, y: np.ndarray) -> np.ndarray:
    """The right-hand side of ``eqs`` at one point, by Python's own arithmetic.

    The lines are read in order, so an auxiliary (the envelope) is known
    before the derivatives that use it. Only names this module wrote occur
    in them: the states, the parameter, ``t`` and ``sin``.
    """
    names: dict[str, Any] = {"sin": math.sin, "t": float(t), eqs.parameter: float(v)}
    names.update({name: float(value) for name, value in zip(eqs.states, y, strict=True)})
    for line in eqs.lines:
        lhs, rhs = (part.strip() for part in line.split("=", 1))
        names[lhs] = eval(rhs, {"__builtins__": {}}, names)
    return np.array([names[f"d{name}"] for name in eqs.states], dtype=np.float64)


def random_points(
    problem: pb.DopplerProblem, rng: np.random.Generator, count: int
) -> list[tuple[float, float, np.ndarray]]:
    """``(t, v, y)`` over the run's times, the mesh's velocities and states in ``[-1, 1]``."""
    v_max = float(np.abs(problem.velocity).max())
    return [
        (
            float(rng.uniform(0.0, pb.END_TIME)),
            float(rng.uniform(-v_max, v_max)),
            rng.uniform(-1.0, 1.0, problem.n_state),
        )
        for _ in range(count)
    ]


def relative_deviation(x: np.ndarray, ref: np.ndarray) -> float:
    """Largest absolute difference relative to the largest reference entry (as AD1)."""
    return float(np.max(np.abs(x - ref)) / np.max(np.abs(ref)))


def check_envelope(problem: pb.DopplerProblem, rng: np.random.Generator) -> dict[str, Any]:
    """The envelope expression against RydIQule's ``time_dependence`` callable.

    At :data:`ENVELOPE_POINTS` random times the expression must equal the
    callable's real part to :data:`ENVELOPE_TOL`, and the callable's
    imaginary part must be exactly zero.
    """
    expression = envelope_expression()
    worst = worst_imag = 0.0
    for t in rng.uniform(0.0, pb.END_TIME, ENVELOPE_POINTS):
        value = eval(expression, {"__builtins__": {}}, {"sin": math.sin, "t": float(t)})
        f = complex(problem.envelope(float(t)))
        worst = max(worst, abs(value - f.real))
        worst_imag = max(worst_imag, abs(f.imag))
    return {
        "what": (
            "the envelope expression handed to cubie against RydIQule's time_dependence "
            "callable of the RF coupling, absolute, and the callable's imaginary part"
        ),
        "expression": expression,
        "points": ENVELOPE_POINTS,
        "worst": worst,
        "worst_imaginary": worst_imag,
        "bound": ENVELOPE_TOL,
        "passed": bool(worst <= ENVELOPE_TOL and worst_imag == 0.0),
    }


def check_equation_text(
    problem: pb.DopplerProblem,
    eqs: CubieEquations,
    points: list[tuple[float, float, np.ndarray]],
) -> dict[str, Any]:
    """The text handed to cubie, evaluated on the host, against the blocks."""
    worst = 0.0
    for t, v, y in points:
        a, c = problem.system(t, v)
        worst = max(worst, relative_deviation(evaluate_equations(eqs, t, v, y), a @ y + c))
    return {
        "what": (
            "the equations as handed to cubie, evaluated on the host by Python, against "
            "A(t, p) y + c(t, p) assembled from the adapter's blocks; largest absolute "
            "difference relative to the largest entry"
        ),
        "points": len(points),
        "worst": worst,
        "bound": EQUATION_TOL,
        "passed": bool(worst <= EQUATION_TOL),
    }


# --------------------------------------------------------------------------
# cubie
# --------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class CubieSolve:
    """What one ``Solver.solve`` call returned, in the caller's member order.

    ``y`` is ``(n, n_save, n_state)`` with the states in ``dm_basis`` order
    and ``t`` is ``(n, n_save)``: the times cubie saved each member at. A
    step that cubie cuts short to reach a save time ends at ``t + dt``, not
    at the grid's own value, so these differ from the grid, and between
    members, in their last bits (:data:`SAVE_TIME_TOL`). The counters are
    cubie's own, summed over the save intervals. ``events`` are cubie's CUDA
    events of the call in seconds (host times on the simulator) and
    ``wall_s`` the whole call.
    """

    y: np.ndarray
    t: np.ndarray
    status: np.ndarray
    steps: np.ndarray
    rejected: np.ndarray
    linear_solves: np.ndarray
    newton_iterations: np.ndarray
    wall_s: float
    events: dict[str, float]
    chunks: int


def installed_versions() -> dict[str, str | None]:
    """Installed version of every distribution of :data:`PIN_RECORDED`."""
    out: dict[str, str | None] = {}
    for name in PIN_RECORDED:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def require_pin() -> dict[str, str | None]:
    """Exit unless the pinned releases are the ones installed; return every version."""
    versions = installed_versions()
    wrong = {k: versions.get(k) for k, v in CUBIE_PIN.items() if versions.get(k) != v}
    if wrong:
        sys.exit(f"this baseline is pinned to {CUBIE_PIN}; installed: {wrong}")
    return versions


class Cubie:
    """cubie with the baseline's system, on its CPU simulator unless told otherwise.

    cubie reads its switches when it is imported, so they are set first: the
    cache root inside this folder and, for the simulator (the default),
    ``NUMBA_ENABLE_CUDASIM=1`` with ``CUDA_VISIBLE_DEVICES=-1``, so that the
    process cannot open a CUDA device even by accident. ``simulator=False``
    is the device: only the ``ladder`` command asks for it, after its
    checks. The object refuses to exist if cubie was imported before it, if
    a device is asked for while the simulator's switch is set, or if cubie
    reports the other mode than the one asked for.
    """

    def __init__(
        self, problem: pb.DopplerProblem, eqs: CubieEquations, *, simulator: bool = True
    ) -> None:
        if "cubie" in sys.modules:
            raise RuntimeError("cubie was imported before its switches were set")
        os.environ["CUBIE_CACHE_DIR"] = str(CACHE_DIR)
        if simulator:
            os.environ["NUMBA_ENABLE_CUDASIM"] = "1"
            os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        elif os.environ.get("NUMBA_ENABLE_CUDASIM") is not None:
            raise RuntimeError(
                "NUMBA_ENABLE_CUDASIM is set in the environment: a device run would be, or "
                "would be taken for, a simulator run"
            )
        # By name: a type checker would take ``import cubie`` for this folder.
        cubie: Any = importlib.import_module("cubie")
        reported = bool(importlib.import_module("cubie._cudasim_extensions").CUDA_SIMULATION)
        if reported != simulator:
            raise RuntimeError(f"cubie reports simulator={reported}, asked for {simulator}")
        cache_root = Path(importlib.import_module("cubie.cache_root").get_cache_root())
        if cache_root != CACHE_DIR:
            raise RuntimeError(f"cubie's cache root is {cache_root}, not {CACHE_DIR}")
        self.module = cubie
        self.simulator = simulator
        self.problem = problem
        self.eqs = eqs
        self.system = cubie.create_ODE_system(
            dxdt=list(eqs.lines),
            precision=np.float64,
            states=dict.fromkeys(eqs.states, 0.0),
            parameters={eqs.parameter: 0.0},
            name="omnitool_ladder_doppler",
            strict=True,
            swept_parameters=[eqs.parameter],
        )
        if tuple(self.system.states.names) != eqs.states or self.system.mass is not None:
            raise RuntimeError(
                f"cubie built another system than it was handed: states "
                f"{self.system.states.names}, mass {self.system.mass}"
            )
        if tuple(self.system.swept_parameters) != (eqs.parameter,):
            raise RuntimeError(f"cubie sweeps {self.system.swept_parameters}")

    def check_generated(self, points: list[tuple[float, float, np.ndarray]]) -> dict[str, Any]:
        """The right-hand side cubie generated, called on the host, against the blocks.

        Possible on the simulator only, where cubie's device functions are
        Python callables. It covers what cubie's parser made of the text:
        the numbers, the order of the states and the envelope.
        """
        dxdt = self.system.dxdt_fn
        worst = 0.0
        nothing = np.zeros(1)
        for t, v, y in points:
            out = np.zeros(self.problem.n_state)
            dxdt(np.array(y), np.array([v]), nothing, nothing, out, t)
            a, c = self.problem.system(t, v)
            worst = max(worst, relative_deviation(out, a @ y + c))
        return {
            "what": (
                "the right-hand side cubie generated from the equations (system.dxdt_fn on "
                "the CPU simulator), against A(t, p) y + c(t, p) from the adapter's blocks; "
                "largest absolute difference relative to the largest entry"
            ),
            "points": len(points),
            "worst": worst,
            "bound": EQUATION_TOL,
            "passed": bool(worst <= EQUATION_TOL),
        }

    def solver(self, algorithm: str, rtol: float, atol: float) -> Any:
        """A ``cubie.Solver`` for one algorithm and tolerance, fast-math off."""
        if algorithm not in ALGORITHMS:
            raise ValueError(f"the baseline runs {ALGORITHMS}, not {algorithm!r}")
        return self.module.Solver(
            self.system,
            algorithm=algorithm,
            rtol=rtol,
            atol=atol,
            save_every=SAVE_EVERY,
            output_types=list(OUTPUT_TYPES),
            time_logging_level="silent",
            **JIT_FLAGS,
        )

    def compile(self, solver: Any, members: np.ndarray) -> dict[str, Any]:
        """Compile the kernel the given members run, without launching it.

        ``Solver.compile`` allocates one-element device arrays and builds
        the kernel (cubie 0.19.2: ``dispatcher.compile_for``); it launches
        nothing. The members' velocities are passed with
        ``fix_constant_parameters=False``, as :meth:`solve` passes them:
        without parameters cubie would compile the velocity in at its
        default and build another kernel than the solves run. Returns the
        seconds it took and whether cubie's disk cache already held the
        kernel; a cold compile is one it did not hold.
        """
        members = np.asarray(members, dtype=np.int64)
        params = np.ascontiguousarray(self.problem.velocity[members][None, :])
        cached = bool(solver.kernel.kernel_is_cached())
        t_start = time.perf_counter()
        solver.compile(parameters=params, fix_constant_parameters=False)
        seconds = time.perf_counter() - t_start
        swept = tuple(self.system.swept_parameters)
        if swept != (self.eqs.parameter,):
            raise RuntimeError(f"cubie compiled a parameter in: swept {swept}")
        return {"seconds": seconds, "kernel_was_cached": cached}

    def solve(
        self, solver: Any, members: np.ndarray, *, t0: float = 0.0, duration: float = pb.END_TIME
    ) -> CubieSolve:
        """Solve the given members in one ``Solver.solve`` call, from their initial states.

        ``fix_constant_parameters=False`` keeps the velocity a parameter of
        the run. By cubie's default a parameter that holds one value over a
        batch is compiled into the code as a number, so a batch of one member
        (or of members with one velocity) would run other generated code, and
        on a device another kernel, than the 561 classes do. The method
        refuses a result whose system no longer sweeps the velocity.
        """
        problem = self.problem
        members = np.asarray(members, dtype=np.int64)
        y0 = np.ascontiguousarray(problem.y0[members].T)
        params = np.ascontiguousarray(problem.velocity[members][None, :])
        t_start = time.perf_counter()
        result = solver.solve(
            y0,
            params,
            duration=duration,
            t0=t0,
            grid_type="verbatim",
            nan_error_trajectories=False,
            fix_constant_parameters=False,
        )
        wall = time.perf_counter() - t_start
        swept, fixed = tuple(self.system.swept_parameters), dict(result.fixed_parameter_values)
        if swept != (self.eqs.parameter,) or fixed:
            raise RuntimeError(f"cubie compiled a parameter in: swept {swept}, fixed {fixed}")
        # The result's buffers are reused by the next solve: copy what is kept.
        legend = {name: index for index, name in result.time_domain_legend.items()}
        order = [legend[name] for name in self.eqs.states]
        y = np.array(np.transpose(np.asarray(result.time_domain_array)[:, order, :], (2, 0, 1)))
        times = np.asarray(result.time)
        counters = np.asarray(result.iteration_counters)
        if counters.shape[1] != len(COUNTER_ROWS) or y.shape[0] != members.shape[0]:
            raise RuntimeError(f"unexpected outputs from cubie: {counters.shape}, {y.shape}")
        totals = counters.sum(axis=0).astype(np.int64)
        kernel = solver.kernel
        events = {e.name: float(e.elapsed_time_ms()) * 1e-3 for e in kernel._cuda_events}
        events["gpu_workload"] = float(kernel._gpu_workload_event.elapsed_time_ms()) * 1e-3
        return CubieSolve(
            y=y,
            t=np.array(times.T),
            status=np.array(result.status_codes, dtype=np.int64),
            steps=totals[COUNTER_ROWS.index("steps")],
            rejected=totals[COUNTER_ROWS.index("rejected_steps")],
            linear_solves=totals[COUNTER_ROWS.index("linear_solves")],
            newton_iterations=totals[COUNTER_ROWS.index("newton_iterations")],
            wall_s=wall,
            events=events,
            chunks=int(kernel.chunks),
        )

    def solve_one_by_one(self, solver: Any, members: np.ndarray) -> CubieSolve:
        """Every member in its own ``Solver.solve`` call, joined in the order given.

        For the CPU simulator only. It runs the threads of a batch as Python
        threads, and a batch of a few members over the whole run takes
        hundreds of times longer per step than one member alone. A member's
        arithmetic does not depend on the batch it is in.
        """
        parts = [self.solve(solver, np.array([m])) for m in np.asarray(members)]
        events: dict[str, float] = {}
        for part in parts:
            for name, seconds in part.events.items():
                events[name] = events.get(name, 0.0) + seconds
        return CubieSolve(
            y=np.concatenate([part.y for part in parts]),
            t=np.concatenate([part.t for part in parts]),
            status=np.concatenate([part.status for part in parts]),
            steps=np.concatenate([part.steps for part in parts]),
            rejected=np.concatenate([part.rejected for part in parts]),
            linear_solves=np.concatenate([part.linear_solves for part in parts]),
            newton_iterations=np.concatenate([part.newton_iterations for part in parts]),
            wall_s=float(sum(part.wall_s for part in parts)),
            events=events,
            chunks=max(part.chunks for part in parts),
        )


def jsonable(value: Any) -> Any:
    """``value`` as JSON can hold it: arrays as lists, types by name, the rest by ``str``."""
    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, float):
        return shared.finite_or_none(value)
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())  # a zero-dimensional array gives a scalar
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple | set | frozenset):
        return [jsonable(v) for v in value]
    if isinstance(value, type):
        return value.__name__
    return str(value)


def settings_record(solver: Any) -> dict[str, Any]:
    """Every setting in effect for a solver (cubie's ``EffectiveSettings``), without the unset."""
    effective = solver.effective.as_kwargs()
    return {k: jsonable(v) for k, v in sorted(effective.items()) if v is not None}


# --------------------------------------------------------------------------
# Accuracy and step counts of a run: pure functions
# --------------------------------------------------------------------------


def save_time_deviation(t: np.ndarray, grid: np.ndarray, t0: float = 0.0) -> float:
    """Largest ``|t - (t0 + grid)|`` of saved times ``(n, n_save)`` over the grid's first rows."""
    return float(np.max(np.abs(t - (t0 + grid[: t.shape[1]]))))


def tolerance_units(y_ref: np.ndarray, rtol: float, atol: float) -> np.ndarray:
    """``rtol * max|y_ref| + atol`` of each member, the maximum over its save grid."""
    return rtol * np.max(np.abs(y_ref), axis=(1, 2)) + atol


def accuracy_record(
    problem: pb.DopplerProblem,
    ref: rf.Reference,
    disagreement: np.ndarray,
    members: np.ndarray,
    y: np.ndarray,
) -> dict[str, Any]:
    """The error of every member solved, and of the signal when all were.

    ``disagreement`` is the cross-check's per-member disagreement of the
    reference: an error below a few times it says nothing about the solver.
    """
    members = np.asarray(members, dtype=np.int64)
    by_class = rf.class_errors(y, ref.y[members])
    worst = int(np.argmax(by_class))
    record: dict[str, Any] = {
        "members": members.tolist(),
        "class_error": by_class.tolist(),
        "class_error_max": float(by_class[worst]),
        "class_error_median": float(np.median(by_class)),
        "worst_member": int(members[worst]),
        "worst_member_velocity_vp": float(problem.velocity[members[worst]]),
        "worst_member_over_reference_disagreement": float(
            by_class[worst] / disagreement[members[worst]]
        ),
        "signal_error_of_swing": None,
        "signal_error_note": "the signal needs every class; not all were solved",
    }
    if members.shape[0] == problem.n_members and np.array_equal(np.sort(members), members):
        record["signal_error_of_swing"] = ref.signal_error(problem.signal(y))
        record["signal_error_note"] = (
            "max over the save times of |signal - reference|, over the reference's swing"
        )
    return record


def counters_record(run: CubieSolve, members: np.ndarray, algorithm_stages: int) -> dict[str, Any]:
    """cubie's own counters of a run, per member and in total."""
    members = np.asarray(members, dtype=np.int64)
    slowest = int(np.argmax(run.steps))
    return {
        "what": (
            "cubie's iteration_counters summed over the save intervals: steps are attempts "
            "(accepted and rejected), rejected the rejected ones, linear_solves the stage "
            "solves of its LU"
        ),
        "steps": run.steps.tolist(),
        "rejected": run.rejected.tolist(),
        "linear_solves": run.linear_solves.tolist(),
        "newton_iterations_total": int(run.newton_iterations.sum()),
        "steps_total": int(run.steps.sum()),
        "rejected_total": int(run.rejected.sum()),
        "linear_solves_total": int(run.linear_solves.sum()),
        "steps_max": int(run.steps[slowest]),
        "slowest_member": int(members[slowest]),
        "linear_solves_per_step": algorithm_stages,
        "linear_solves_are_stages_times_steps": bool(
            np.array_equal(run.linear_solves, algorithm_stages * run.steps)
        ),
    }


def predicted_steps(
    measured: dict[float, int], rtol: float, *, n_save: int, estimator_order: int
) -> dict[str, Any]:
    """Steps of a member at ``rtol``, predicted from its measured steps at other tolerances.

    cubie lands a step on every save time, so a member whose free step is
    ``h`` save intervals long takes ``ceil(1 / h)`` steps in each interval,
    and ``n_save`` steps when the save grid alone limits it. A measurement
    of ``s0`` steps per interval at ``rtol0`` therefore puts ``1 / h0`` in
    ``(s0 - 1, s0]``, and ``1 / h`` scales as ``rtol ** (-1 /
    estimator_order)``, ``estimator_order`` being the order of the error
    estimate (embedded order plus one).

    The prediction is made from the measured tolerance nearest to ``rtol``
    (in decades) among those the save grid did not limit, and is a range:
    plan with ``steps_high``. When the save grid limited every measurement
    the tightest one is used, and a tighter ``rtol`` then has no upper end
    (``steps_high`` is ``None``).
    """
    intervals = n_save - 1
    if rtol in measured:
        return {"from_rtol": rtol, "steps_low": measured[rtol], "steps_high": measured[rtol]}
    free = [r for r, steps in measured.items() if steps > n_save]
    base = min(free, key=lambda r: abs(math.log(r / rtol))) if free else min(measured)
    per_interval = (measured[base] - 1) / intervals
    scale = (base / rtol) ** (1.0 / estimator_order)
    low = max(1, math.ceil((per_interval - 1.0) * scale - 1e-9))
    high = max(1, math.ceil(per_interval * scale - 1e-9))
    bounded = bool(free) or scale <= 1.0
    return {
        "from_rtol": base,
        "steps_low": low * intervals + 1,
        "steps_high": high * intervals + 1 if bounded else None,
    }


# --------------------------------------------------------------------------
# The reference cache
# --------------------------------------------------------------------------


def problem_inputs_sha256(problem: pb.DopplerProblem) -> str:
    """Hash of everything a solve of the problem is given."""
    b = problem.blocks
    return phase0.sha256_arrays(
        b.a0, b.c0, b.b, b.d, problem.velocity, problem.y0, problem.t_eval, problem.weights,
        problem.signal_row,
    )  # fmt: skip


def reference_key(problem: pb.DopplerProblem) -> str:
    """What a cached reference must have been computed from to be used."""
    versions = installed_versions()
    return (
        f"{problem_inputs_sha256(problem)}:{rf.REFERENCE_TOL}:{rf.CROSS_CHECK_TOL}:"
        f"rydiqule-{versions['rydiqule']}:scipy-{versions['scipy']}:numpy-{versions['numpy']}"
    )


def save_reference(
    problem: pb.DopplerProblem, ref: rf.Reference, cross: dict[str, Any], path: Path
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        key=np.array(reference_key(problem)),
        y=ref.y,
        signal=ref.signal,
        scalars=np.array([ref.swing, ref.weights_identity, ref.wall_s, ref.wall_summed_s]),
        counters=np.array(json.dumps(ref.counters)),
        class_disagreement=cross["class_disagreement"],
        signal_disagreement_of_swing=np.array(cross["signal_disagreement_of_swing"]),
    )


def load_reference(
    problem: pb.DopplerProblem, path: Path
) -> tuple[rf.Reference, np.ndarray, dict[str, Any]]:
    """The reference the ``host`` command left, its cross-check, and how it was read.

    Exits when there is none, or when it was computed from another problem
    or with other versions: the verification layer comes first.
    """
    if not path.exists():
        sys.exit(f"{path} does not exist: run the host command first")
    with np.load(path) as stored:
        if str(stored["key"]) != reference_key(problem):
            sys.exit(f"{path} was computed from another problem: run the host command again")
        swing, identity, wall, wall_summed = (float(x) for x in stored["scalars"])
        ref = rf.Reference(
            y=np.array(stored["y"]),
            signal=np.array(stored["signal"]),
            swing=swing,
            weights_identity=identity,
            wall_s=wall,
            wall_summed_s=wall_summed,
            counters=json.loads(str(stored["counters"])),
        )
        disagreement = np.array(stored["class_disagreement"])
        signal_disagreement = float(stored["signal_disagreement_of_swing"])
    info = reference_record(ref)
    info.update(
        read_from=repo_relative(path),
        class_disagreement_max=float(disagreement.max()),
        signal_disagreement_of_swing=signal_disagreement,
    )
    return ref, disagreement, info


def reference_record(ref: rf.Reference) -> dict[str, Any]:
    rtol, atol = rf.REFERENCE_TOL
    return {
        "what": (
            "stock rydiqule.solve_time, method='Radau', block-diagonal jac_sparsity, "
            f"rtol={rtol:g}, atol={atol:g}, n_slices=1, per class (sum_doppler=False, "
            "weight_doppler=False); the signal is its weighted sum"
        ),
        "rtol": rtol,
        "atol": atol,
        "sha256": phase0.sha256_arrays(ref.y, ref.signal),
        "signal_swing": ref.swing,
        "signal_min": float(ref.signal.min()),
        "signal_max": float(ref.signal.max()),
        "weights_identity": ref.weights_identity,
        "weights_identity_what": (
            "RydIQule's own Doppler sum (sum_doppler=True) against the weighted sum of its "
            "per-class solve with the adapter's weights, largest absolute difference"
        ),
        "wall_s": ref.wall_s,
        "wall_summed_s": ref.wall_summed_s,
        **ref.counters,
    }


# --------------------------------------------------------------------------
# Provenance
# --------------------------------------------------------------------------

SOURCES: tuple[Path, ...] = (
    HERE / "bench_cubie.py",
    HERE / "problem.py",
    HERE / "reference.py",
    REPO / "tests" / "adapters" / "rydiqule_ladder.py",
    REPO / "src" / "omnitool" / "adapters" / "rydiqule.py",
)
"""The files a result depends on, besides the lock file."""


def repo_relative(path: Path) -> str:
    """``path`` relative to the repository, with forward slashes; as given when outside it."""
    resolved = path.resolve()
    if resolved.is_relative_to(REPO):
        return resolved.relative_to(REPO).as_posix()
    return resolved.as_posix()


def own_process_on_gpu() -> bool:
    """Whether ``nvidia-smi`` lists this process with a context on a GPU."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return False
    return str(os.getpid()) in {line.strip() for line in out.splitlines()}


def hardware_record(affinity: dict[str, Any], gpu_used: bool = False) -> dict[str, Any]:
    try:
        smi: Any = phase0.nvidia_smi()
    except (OSError, subprocess.CalledProcessError):
        smi = None
    return {
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "cpu_model": phase0.cpu_model(),
        "cpu_threads": os.cpu_count(),
        "cpu_affinity": affinity,
        "nvidia_smi": smi,
        "nvidia_smi_note": (
            "the GPU this command ran on"
            if gpu_used
            else "the machine's GPU, for the record; this command made no use of it"
        ),
    }


def problem_record(problem: pb.DopplerProblem) -> dict[str, Any]:
    ladder = pb.rydiqule_ladder
    rates = ("K_PROBE", "K_COUPLE", "VP", "RABI_RF", "RABI_PROBE", "RABI_COUPLE", "GAMMA_P",
             "GAMMA_RYD", "GAMMA_TRANSIT")  # fmt: skip
    return {
        "name": (
            "the 561-class Doppler run of docs/handoff/repo-seeds/stiffness_check.py with "
            "step 1's rates (tests/adapters/rydiqule_ladder.py, ADR 0017)"
        ),
        "n_members": problem.n_members,
        "n_state": problem.n_state,
        "t_span": [0.0, pb.END_TIME],
        "t_save": f"linspace(0, {pb.END_TIME:g}, {pb.NUM_PTS})",
        "units": "Mrad/s, microseconds",
        "rates": {name: float(getattr(ladder, name)) for name in rates},
        "rf_envelope": "rydiqule_ladder.rf_envelope: 30 % amplitude modulation at 0.5 MHz",
        "members": (
            "one per class of RydIQule's default Doppler mesh, sorted by the magnitude of the "
            "Doppler shift (a stable sort; the mesh is symmetric only to rounding, so the "
            "order within a pair of opposite velocities follows their last bits)"
        ),
        "velocity_vp": problem.velocity.tolist(),
        "doppler_shift_mrad_s_max": float(problem.shift.max()),
        "initial_state": (
            "rydiqule.solve_steady_state(sensor, doppler=True, weight_doppler=False, "
            "sum_doppler=False): RydIQule's default for solve_time, the steady state with "
            "the RF coupling at its t = 0 value"
        ),
        "steady_state_deviation": pb.steady_state_deviation(problem),
        "signal": {
            "element": "Im(rho_01), through rydiqule.sensor_utils.get_rho_ij",
            "state_label": problem.signal_label,
            "state_index": problem.signal_index,
            "sign": problem.signal_sign,
            "weights": "omnitool.adapters.rydiqule.doppler_mesh (RydIQule's own)",
        },
        "picked_members": dict(problem.picked_members()),
        "inputs_sha256": problem_inputs_sha256(problem),
    }


def base_manifest(
    kind: str,
    argv: list[str],
    args: argparse.Namespace,
    affinity: dict[str, Any],
    problem: pb.DopplerProblem,
    out_dir: Path,
    *,
    gpu_used: bool = False,
) -> dict[str, Any]:
    """What every manifest of this baseline holds (``AGENTS.md``'s list)."""
    return {
        "schema": SCHEMA,
        "kind": kind,
        "script": "benchmarks/baselines/cubie/bench_cubie.py",
        "sources_sha256": {
            path.relative_to(REPO).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in SOURCES
        },
        "timestamp_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "omnitool_version": omnitool.__version__,
        "git": phase0.git_state(out_dir),
        "command_line": shared.command_line_record(argv, args),
        "lock": {
            "file": "benchmarks/baselines/cubie/uv.lock",
            "sha256": hashlib.sha256((HERE / "uv.lock").read_bytes()).hexdigest(),
        },
        "container_digest": None,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "environment": hardware_record(affinity, gpu_used),
        "versions": installed_versions(),
        "problem": problem_record(problem),
        "precision": "FP64",
        "dtype": "float64",
    }


def write_manifest(manifest: dict[str, Any], out_dir: Path) -> Path:
    """Write ``manifest.json`` as strict JSON with LF line ends; exit on a non-finite number."""
    not_finite = shared.non_finite_keys(manifest)
    if not_finite:
        sys.exit(f"the manifest holds numbers that are not finite at {not_finite}; not written")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "manifest.json"
    text = json.dumps(manifest, indent=2, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def prepare_out_dir(args: argparse.Namespace, kind: str) -> Path:
    """The results directory of a run; an existing one needs ``--force`` and is emptied."""
    today = dt.datetime.now(dt.UTC).date().isoformat()
    out_dir = REPO / "benchmarks" / "results" / f"{today}-cubie-{kind}"
    if args.out is not None:
        out_dir = Path(args.out).resolve()
    if out_dir.exists():
        if not args.force:
            sys.exit(f"{out_dir} exists; pass --force to overwrite or --out for another directory")
        (out_dir / "manifest.json").unlink(missing_ok=True)
        for stale in (out_dir / "raw").glob("*.npz"):
            stale.unlink()
    return out_dir


# --------------------------------------------------------------------------
# host: the reference, its cross-check and the CPU rows
# --------------------------------------------------------------------------


def run_host(argv: list[str], args: argparse.Namespace) -> None:
    out_dir = prepare_out_dir(args, "host")
    affinity = shared.cpu_affinity(args.cpu_affinity)
    problem = pb.build()
    print(
        f"problem: {problem.n_members} members, {problem.n_state} states; signal "
        f"{problem.signal_sign:+g} * {problem.signal_label}; affinity {affinity['mask']} "
        f"({affinity['logical_cpus']} logical CPUs)"
    )
    manifest = base_manifest("host", argv, args, affinity, problem, out_dir)

    ref = rf.compute_reference(problem)
    print(
        f"reference: Radau {ref.wall_s:.2f} s, nfev {ref.counters['nfev']}; swing "
        f"{ref.swing:.6e}; weights identity {ref.weights_identity:.1e}"
    )
    cross = rf.cross_check(problem, ref)
    print(
        f"cross-check: DOP853 {cross['wall_s']:.1f} s; per class at most "
        f"{cross['class_disagreement_max']:.2e} (member {cross['worst_member']}), signal "
        f"{cross['signal_disagreement_abs']:.2e} = {cross['signal_disagreement_of_swing']:.2e} "
        "of the swing"
    )
    save_reference(problem, ref, cross, REFERENCE_CACHE)

    before = rf.cpu_speed_check(problem)
    rows = []
    for name, _ in rf.CPU_ROWS:
        row = rf.cpu_row(problem, ref, name)
        rows.append(row)
        print(
            f"{name}: {row['wall_s']:.2f} s, nfev {row['nfev']}; per class at most "
            f"{row['class_error_max']:.2e}, signal {row['signal_error_of_swing']:.2e} of the swing"
        )
    after = rf.cpu_speed_check(problem)
    steady = 0.8 <= after / before <= 1.25
    print(
        f"cpu speed check: {before:.3f} s before, {after:.3f} s after the rows"
        + ("" if steady else "  NOT STEADY: the rows did not all run at one speed")
    )

    if not args.no_raw:
        raw = out_dir / "raw"
        raw.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(raw / "reference.npz", y=ref.y, signal=ref.signal)
        np.savez_compressed(raw / "cross-check-dop853.npz", y=cross["y"])
    manifest.update(
        {
            "fma": "not applicable: NumPy and SciPy on the host",
            "fast_math": False,
            "seed": {"entropy": None, "use": "none: the host run draws no random numbers"},
            "gpu_work": "none: RydIQule and SciPy on the host; cubie is not imported",
            "reference": reference_record(ref),
            "reference_cache": REFERENCE_CACHE.relative_to(REPO).as_posix(),
            "cross_check": {k: jsonable(v) for k, v in cross.items() if k != "y"},
            "cross_check_sha256": phase0.sha256_arrays(cross["y"]),
            "cpu_rows": [jsonable(row) for row in rows],
            "cpu_rows_note": (
                "one timed run each of the stock call a RydIQule user makes (the Doppler "
                "average), single-threaded, the whole call; the errors come from the same "
                "solve made once more per class"
            ),
            "cpu_speed_check": {
                "what": (
                    "best of three DOP853 solves of the last member, before and after the "
                    "CPU rows; steady when the two agree within 25 %"
                ),
                "before_s": before,
                "after_s": after,
                "after_over_before": after / before,
                "steady": steady,
            },
        }
    )
    print(f"wrote {write_manifest(manifest, out_dir)}")


# --------------------------------------------------------------------------
# simulator: the checks, and cubie on its CPU simulator
# --------------------------------------------------------------------------

ESTIMATOR_ORDER: dict[str, int] = {"rodas3p": 3, "ros34pw2": 3, "rodas5p": 5}
"""Order of the error estimate, embedded order plus one (cubie 0.19.2's tableaus:
``rodas3p`` and ``ros34pw2`` are 3(2) pairs, ``rodas5p`` is 5(4)). Used only to predict
step counts."""
STAGES: dict[str, int] = {"rodas3p": 5, "ros34pw2": 4, "rodas5p": 8}
"""Stages, which is linear solves per step with cubie's LU. Checked against its counters."""


def simulator_run(
    cubie: Cubie,
    ref: rf.Reference,
    disagreement: np.ndarray,
    algorithm: str,
    rtol: float,
    atol: float,
    members: np.ndarray,
) -> tuple[dict[str, Any], CubieSolve]:
    """One algorithm and tolerance on the simulator: the record and the solve."""
    problem = cubie.problem
    solver = cubie.solver(algorithm, rtol, atol)
    try:
        settings = settings_record(solver)
        run = cubie.solve_one_by_one(solver, members)
    finally:
        solver.close()
    failed = np.flatnonzero(run.status != 0)
    deviation = save_time_deviation(run.t, problem.t_eval)
    if not deviation <= SAVE_TIME_TOL:
        raise RuntimeError(
            f"{algorithm} rtol={rtol:g}: cubie saved {deviation:.2e} us away from the save "
            f"grid, above {SAVE_TIME_TOL:g}"
        )
    record = {
        "algorithm": algorithm,
        "rtol": rtol,
        "atol": atol,
        "settings": settings,
        "n_members": int(members.shape[0]),
        "members_failed": int(failed.shape[0]),
        "status_codes": sorted({int(s) for s in run.status}),
        "save_time_deviation": deviation,
        "save_time_deviation_what": (
            "largest |t_saved - t_grid| over the members and the save times, in "
            "microseconds: cubie saves the time a member reached, which is the grid's to "
            "rounding; the errors below compare its state at that time with the reference "
            "at the grid's"
        ),
        "accuracy": accuracy_record(problem, ref, disagreement, members, run.y),
        "counters": counters_record(run, members, STAGES[algorithm]),
        "outputs_sha256": phase0.sha256_arrays(
            run.y, run.status, run.steps, run.rejected, run.linear_solves
        ),
        "simulator_wall_s": run.wall_s,
    }
    return record, run


def simulator_job(
    job: tuple[str, float, float, np.ndarray],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """One algorithm and tolerance in a process of its own (``--processes``).

    The process builds the problem, reads the reference and imports cubie
    on its simulator for itself; the parent has already made the checks.
    Returns the run's record and the arrays that go under ``raw/``.
    """
    algorithm, rtol, atol, members = job
    problem = pb.build()
    ref, disagreement, _ = load_reference(problem, REFERENCE_CACHE)
    cubie = Cubie(problem, cubie_equations(problem))
    record, run = simulator_run(cubie, ref, disagreement, algorithm, rtol, atol, members)
    if own_process_on_gpu():
        raise RuntimeError("a simulator process holds a context on the GPU")
    return record, raw_arrays(members, run)


def raw_arrays(members: np.ndarray, run: CubieSolve) -> dict[str, Any]:
    return {
        "members": np.asarray(members),
        "y": run.y,
        "status": run.status,
        "steps": run.steps,
        "rejected": run.rejected,
        "linear_solves": run.linear_solves,
    }


def clean_atol(rtol: float, atol_over_rtol: float) -> float:
    """``rtol * atol_over_rtol`` without the last-bit noise of the product (1e-07, not
    1.0000000000000001e-07), so that the manifest and cubie hold the number as it is meant."""
    return float(f"{rtol * atol_over_rtol:.12g}")


def run_simulator(argv: list[str], args: argparse.Namespace) -> None:
    out_dir = prepare_out_dir(args, "simulator")
    affinity = shared.cpu_affinity(args.cpu_affinity)
    versions = require_pin()
    seed_seq = np.random.SeedSequence(args.seed)
    rng = np.random.default_rng(seed_seq)
    problem = pb.build()
    ref, disagreement, reference_info = load_reference(problem, REFERENCE_CACHE)
    eqs = cubie_equations(problem)
    manifest = base_manifest("simulator", argv, args, affinity, problem, out_dir)

    # The checks that need no cubie come before cubie is imported.
    checks, points = host_checks(problem, eqs, rng)

    cubie = Cubie(problem, eqs)
    checks["equations_as_generated"] = cubie.check_generated(points)
    print(
        f"check equations_as_generated: {checks['equations_as_generated']['worst']:.2e} "
        f"(bound {EQUATION_TOL:g})"
    )
    if not checks["equations_as_generated"]["passed"]:
        sys.exit(f"CHECK FAILED: equations_as_generated: {checks['equations_as_generated']}")

    picked = problem.picked_members()
    picked_members = np.array([m for _, m in picked])
    check_rtol, check_atol = SIMULATOR_CHECK_TOL
    units = tolerance_units(ref.y[picked_members], check_rtol, check_atol)
    on_simulator = []
    for algorithm in ALGORITHMS:
        record, run = simulator_run(
            cubie, ref, disagreement, algorithm, check_rtol, check_atol, picked_members
        )
        in_units = np.array(record["accuracy"]["class_error"]) / units
        passed = bool(record["members_failed"] == 0 and np.all(in_units <= SIMULATOR_CHECK_UNITS))
        on_simulator.append(
            {
                "algorithm": algorithm,
                "classes": [label for label, _ in picked],
                "members": picked_members.tolist(),
                "class_error": record["accuracy"]["class_error"],
                "class_error_in_units": in_units.tolist(),
                "steps": record["counters"]["steps"],
                "passed": passed,
            }
        )
        print(
            f"check reference on the simulator, {algorithm}: "
            f"{', '.join(f'{u:.3g}' for u in in_units)} units (bound {SIMULATOR_CHECK_UNITS:g})"
        )
        if not passed:
            sys.exit(f"CHECK FAILED: {algorithm} on the simulator: {on_simulator[-1]}")
    checks["reference_on_simulator"] = {
        "what": (
            "cubie on its CPU simulator against the Radau reference on the four classes of "
            "stiffness_check.py's first table; error in units of rtol * max|y_ref| + atol "
            "of the class"
        ),
        "rtol": check_rtol,
        "atol": check_atol,
        "bound_units": SIMULATOR_CHECK_UNITS,
        "algorithms": on_simulator,
    }

    members = picked_members if args.members == "picked" else np.arange(problem.n_members)
    jobs = [
        (algorithm, rtol, clean_atol(rtol, args.atol_over_rtol), members)
        for algorithm in args.algorithms
        for rtol in args.rtol
    ]
    if args.processes > 1:
        # The simulator is single-threaded Python: one process per algorithm and tolerance.
        with ProcessPoolExecutor(max_workers=min(args.processes, len(jobs))) as pool:
            results = list(pool.map(simulator_job, jobs))
    else:
        results = []
        for algorithm, rtol, atol, _ in jobs:
            record, run = simulator_run(cubie, ref, disagreement, algorithm, rtol, atol, members)
            results.append((record, raw_arrays(members, run)))

    runs = []
    raw = None if args.no_raw else out_dir / "raw"
    for record, arrays in results:
        runs.append(record)
        algorithm, rtol, atol = record["algorithm"], record["rtol"], record["atol"]
        acc, cnt = record["accuracy"], record["counters"]
        signal = acc["signal_error_of_swing"]
        print(
            f"{algorithm} rtol={rtol:g} atol={atol:g}: {record['n_members']} members, "
            f"{record['members_failed']} failed; steps at most {cnt['steps_max']} (member "
            f"{cnt['slowest_member']}), rejected {cnt['rejected_total']}; class error at "
            f"most {acc['class_error_max']:.2e} (member {acc['worst_member']})"
            + ("" if signal is None else f"; signal {signal:.2e} of the swing")
        )
        if record["members_failed"]:
            sys.exit(f"RUN FAILED: {algorithm} rtol={rtol:g}: status {record['status_codes']}")
        if not cnt["linear_solves_are_stages_times_steps"]:
            sys.exit(f"RUN FAILED: {algorithm}: linear solves are not stages times steps")
        if raw is not None:
            raw.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(raw / f"simulator-{algorithm}-rtol{rtol:g}.npz", **arrays)

    predictions = []
    for algorithm in args.algorithms:
        of_algorithm = [r for r in runs if r["algorithm"] == algorithm]
        measured = {r["rtol"]: r["counters"]["steps_max"] for r in of_algorithm}
        for rtol in args.predict:
            predictions.append(
                {
                    "algorithm": algorithm,
                    "rtol": rtol,
                    **predicted_steps(
                        measured,
                        rtol,
                        n_save=pb.NUM_PTS,
                        estimator_order=ESTIMATOR_ORDER[algorithm],
                    ),
                }
            )
    if own_process_on_gpu():
        sys.exit("this process holds a context on the GPU; the simulator run is void")
    manifest.update(
        {
            "fma": "not applicable: cubie's CPU simulator runs its device functions in Python",
            "fast_math": False,
            "seed": {
                "entropy": int(seed_seq.entropy),  # type: ignore[arg-type]
                "use": "the random points of the envelope and equation checks",
            },
            "gpu_work": (
                "none: cubie ran on its CPU simulator (NUMBA_ENABLE_CUDASIM=1) with every "
                "CUDA device hidden from the process (CUDA_VISIBLE_DEVICES=-1); nvidia-smi "
                "listed no context of this process at the end"
            ),
            "reference": reference_info,
            "cubie": {
                "pin": {name: versions[name] for name in CUBIE_PIN},
                "simulator": True,
                "cache_dir": CACHE_DIR.relative_to(REPO).as_posix(),
                "jit_flags": JIT_FLAGS,
                "jit_flags_note": (
                    "cubie's fast-math off; contraction (FMA) stays allowed. They have no "
                    "effect on the simulator and are recorded as what a device run is given"
                ),
                "output_types": list(OUTPUT_TYPES),
                "save_every": SAVE_EVERY,
                "equations": list(eqs.lines),
                "equations_sha256": eqs.sha256(),
                "states": dict(zip(eqs.states, problem.blocks.dm_basis, strict=True)),
                "parameter": f"{eqs.parameter}: the member's velocity in units of vP",
                "fix_constant_parameters": False,
                "fix_constant_parameters_note": (
                    "passed to every Solver.solve: the velocity stays a parameter of the run. "
                    "cubie's default compiles a parameter that holds one value over a batch "
                    "into the code, which for a batch of one member is other generated code "
                    "than the 561 classes run"
                ),
                "one_member_per_solve": (
                    "every member is solved in its own Solver.solve call: the simulator "
                    "runs the threads of a batch as Python threads and is hundreds of "
                    "times slower per step on a batch"
                ),
            },
            "checks": checks,
            "runs": runs,
            "predicted_steps": {
                "what": (
                    "steps of the slowest member at tolerances that were not run, from the "
                    "runs above (predicted_steps in the script); a tolerance that was run "
                    "is repeated as measured"
                ),
                "predictions": predictions,
            },
            "simulator_wall_note": (
                "simulator_wall_s is the host time the CPU simulator took. It is not a "
                "timing of cubie and enters no comparison"
            ),
            "not_run": [
                {
                    "what": "every device run",
                    "reason_kind": "not asked",
                    "reason": "this command runs cubie on its CPU simulator only",
                }
            ],
        }
    )
    print(f"wrote {write_manifest(manifest, out_dir)}")


# --------------------------------------------------------------------------
# ladder: the first launches on a device, under the guards
# --------------------------------------------------------------------------

STATUS_RUN = "run"
STATUS_NOT_RUN: str = shared.STATUS_NOT_RUN
REASON_LAUNCH: str = shared.REASON_LAUNCH
"""Not run: the launch was predicted at or above the limit (spec §10)."""
REASON_MEMORY: str = shared.REASON_MEMORY
"""Not run: less than :data:`MIN_FREE_DEVICE_MIB` would have stayed free."""


@dataclass(frozen=True)
class Rung:
    """One launch of the ladder: the first ``members`` members over ``[0, span]``."""

    members: int
    span: float

    @property
    def n_save(self) -> int:
        """Save points of the span, the initial one included."""
        return round(self.span / SAVE_EVERY) + 1

    @property
    def label(self) -> str:
        return f"{self.members} x {self.span:g} us"


def ladder_rungs(n_members: int) -> tuple[Rung, ...]:
    """The rungs of one algorithm's ladder, smallest first.

    One member (the resonant class, first in the sorted order) over a span
    doubled from one save interval until the whole run is reached; then the
    whole run with the members doubled from 2 until all are in. A rung has
    at most twice the save intervals, or twice the members, of the rung
    before it, which is what :data:`PREDICTION_FACTOR` predicts from.
    """
    spans = []
    span = SAVE_EVERY
    while span < pb.END_TIME:
        spans.append(span)
        span *= 2.0
    spans.append(pb.END_TIME)
    sizes = []
    size = 2
    while size < n_members:
        sizes.append(size)
        size *= 2
    sizes.append(n_members)
    return (*(Rung(1, s) for s in spans), *(Rung(n, pb.END_TIME) for n in sizes))


def launch_seconds(run: CubieSolve) -> float:
    """The longest kernel launch of one solve, in seconds.

    cubie times each chunk's kernel with CUDA events on its stream; a solve
    of the ladder is one chunk. When cubie recorded no kernel event, the
    wall time of the whole call stands in, which is longer.
    """
    kernels = [s for name, s in run.events.items() if name.startswith("kernel_chunk_")]
    longest = max(kernels, default=0.0)
    return longest if longest > 0.0 else run.wall_s


class Launcher:
    """The one way a launch is made on a device: the guards of a launch are here.

    ``temperatures`` is a ``bench_rodas5p.TemperatureLog``. Its
    ``before_solve`` and ``after_solve`` read the GPU's temperature, print
    it, and end the process on a reading above 80 C.
    """

    def __init__(self, temperatures: Any, *, limit_s: float = LAUNCH_LIMIT_S) -> None:
        self.temperatures = temperatures
        self.limit_s = limit_s
        self.made: list[str] = []
        self.refused: list[str] = []
        self.longest_s = 0.0

    def launch(
        self,
        label: str,
        solve: Callable[[], CubieSolve],
        predicted_s: float | None,
        *,
        smallest: bool = False,
    ) -> CubieSolve | None:
        """Make the launch ``solve()`` once, or refuse it; return its result or ``None``.

        In this order:

        1. A label that was launched before ends the process: nothing is
           launched twice.
        2. A launch without a prediction is made only as the ``smallest``
           of a ladder; any other ends the process.
        3. A launch whose prediction is not under the limit is **not
           made**: ``None`` is returned and the device is not touched, not
           even for a temperature reading.
        4. The temperature is read; above 80 C the process ends before
           the launch.
        5. ``solve()`` is called, once. If it raises, the traceback is
           printed and the process ends: nothing is retried.
        6. The temperature is read again; above 80 C the process ends.
        7. A solve that cubie split into several launches, a launch that
           took more than the limit, and a member with a non-zero status
           each end the process.
        """
        if label in self.made:
            sys.exit(f"LAUNCH STOP ({label}): this launch was made before; nothing is repeated")
        if predicted_s is None:
            if not smallest:
                sys.exit(
                    f"LAUNCH STOP ({label}): no prediction; only the smallest launch of a "
                    "ladder is made without one"
                )
        elif not predicted_s < self.limit_s:
            print(
                f"  NOT LAUNCHED ({label}): predicted {predicted_s:.3f} s, not under "
                f"{self.limit_s} s"
            )
            self.refused.append(label)
            return None
        before, waited = self.temperatures.before_solve(label, predicted_s or 0.0)
        self.made.append(label)
        run = stop_on_error(f"LAUNCH FAILED ({label})", solve)
        seconds = launch_seconds(run)
        self.longest_s = max(self.longest_s, seconds)
        self.temperatures.after_solve(label, before, waited, seconds)
        if run.chunks != 1:
            sys.exit(
                f"LAUNCH STOP ({label}): cubie split the solve into {run.chunks} launches; "
                "stopping all GPU work"
            )
        if seconds > self.limit_s:
            sys.exit(
                f"LAUNCH STOP ({label}): the launch took {seconds:.3f} s, above "
                f"{self.limit_s} s; stopping all GPU work"
            )
        failed = np.flatnonzero(run.status != 0)
        if failed.size:
            codes = sorted({int(code) for code in run.status[failed]})
            sys.exit(
                f"RUN FAILED ({label}): {failed.size} of {run.status.shape[0]} members ended "
                f"with cubie status {codes}; stopping all GPU work"
            )
        return run


def stop_on_error(what: str, call: Callable[[], Any]) -> Any:
    """Call ``call`` once. If it raises, print the traceback and end the process.

    For everything that touches the device: bringing it up, a compile, a
    launch. Nothing is retried and nothing further is launched.
    """
    try:
        return call()
    except Exception as exc:
        traceback.print_exc()
        sys.exit(f"{what}: {type(exc).__name__}: {exc}; stopping all GPU work, nothing is retried")


def memory_guard(when: str, expected_mib: int) -> dict[str, Any]:
    """Read the device memory; say whether a kernel may be launched (GPU rule 4).

    ``enough`` is false when a kernel reserving ``expected_mib`` would leave
    less than :data:`MIN_FREE_DEVICE_MIB` free.
    """
    now = shared.gpu_memory_mib()
    would_stay_free = now["free"] - expected_mib
    enough = would_stay_free >= MIN_FREE_DEVICE_MIB
    print(
        f"  memory ({when}): {now['free']} MiB free, {now['used']} MiB used; a kernel "
        f"reserving {expected_mib} MiB would leave {would_stay_free} MiB"
        + ("" if enough else f", under {MIN_FREE_DEVICE_MIB} MiB: nothing is launched")
    )
    return {
        "when": when,
        **now,
        "expected_reservation_mib": expected_mib,
        "would_stay_free_mib": would_stay_free,
        "enough": enough,
    }


def not_run_rung(rung: Rung, kind: str, reason: str) -> dict[str, Any]:
    """A rung recorded as not run on this GPU, with the kind and the reason (spec §10)."""
    return {
        "members": rung.members,
        "span": rung.span,
        "n_save": rung.n_save,
        "status": STATUS_NOT_RUN,
        "reason_kind": kind,
        "reason": reason,
    }


def rung_record(
    rung: Rung,
    run: CubieSolve,
    predicted_s: float | None,
    around: dict[str, Any],
    checked: dict[str, Any],
) -> dict[str, Any]:
    """A rung that was launched: its times, cubie's counters, the temperatures, the check."""
    seconds = launch_seconds(run)
    slowest = int(run.steps.max())
    return {
        "members": rung.members,
        "span": rung.span,
        "n_save": rung.n_save,
        "status": STATUS_RUN,
        "predicted_s": predicted_s,
        "kernel_s": seconds,
        "wall_s": run.wall_s,
        "events_s": dict(run.events),
        "chunks": run.chunks,
        "steps_max": slowest,
        "steps_total": int(run.steps.sum()),
        "rejected_total": int(run.rejected.sum()),
        "linear_solves_total": int(run.linear_solves.sum()),
        "kernel_s_per_step": seconds / slowest,
        "celsius_before": around["celsius_before"],
        "celsius_after": around["celsius_after"],
        "waited_s": around["waited_s"],
        "check": checked,
        "outputs_sha256": phase0.sha256_arrays(
            run.y, run.status, run.steps, run.rejected, run.linear_solves
        ),
    }


def ladder(
    make_device: Callable[[], Any],
    algorithms: Sequence[str],
    rungs: Sequence[Rung],
    temperatures: Any,
    *,
    expected_reservation_mib: int = EXPECTED_RESERVATION_MIB,
    check: Callable[[str, Rung, CubieSolve], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Every launch of the ladder, through the guards; returns what the manifest records.

    ``make_device()`` returns the device: an object with ``compile(algorithm)``
    (builds the kernel, launches nothing), ``launch(algorithm, rung)`` (one
    launch, returns a :class:`CubieSolve`) and ``release(algorithm)``. The
    command passes cubie on the device; the tests pass a stand-in.

    Before any device contact (``make_device`` is not called until then):
    the one-user check, a temperature reading and the free-memory check.
    Before each algorithm's kernel: the one-user check and the free-memory
    check again. Every launch goes through :meth:`Launcher.launch`; the
    first rung of an algorithm is its smallest and has no prediction, and
    every later rung is predicted as :data:`PREDICTION_FACTOR` times the
    launch before it. When a rung is refused, it and the larger rungs after
    it are recorded as not run and the next algorithm starts from its own
    smallest rung. ``check(algorithm, rung, run)`` judges the output of
    every launch and ends the process on a failure.

    Nothing here catches a stop: a temperature above 80 C, another Python
    process on the device, a launch above the limit, a failed launch and a
    failed check all end the process where they are found, and so does an
    error while the device is brought up or a kernel is compiled.
    """
    shared.require_only_user("before any device contact")
    user_checks = 1
    temperatures.read("before any device contact")
    memory = [memory_guard("before any device contact", expected_reservation_mib)]
    launcher = Launcher(temperatures)
    records: list[dict[str, Any]] = []

    def without_memory(algorithm: str, sample: dict[str, Any]) -> dict[str, Any]:
        reason = (
            f"{sample['free']} MiB free {sample['when']}; a kernel assumed to reserve "
            f"{expected_reservation_mib} MiB would leave {sample['would_stay_free_mib']} MiB, "
            f"under {MIN_FREE_DEVICE_MIB} MiB"
        )
        return {
            "algorithm": algorithm,
            "status": STATUS_NOT_RUN,
            "reason_kind": REASON_MEMORY,
            "reason": reason,
            "rungs": [not_run_rung(rung, REASON_MEMORY, reason) for rung in rungs],
        }

    # Without the memory for a kernel no device is made: nothing is compiled or launched.
    device: Any = None
    device_seconds = None
    if memory[0]["enough"]:
        t_start = time.perf_counter()
        device = stop_on_error("DEVICE FAILED", make_device)
        device_seconds = time.perf_counter() - t_start
        memory.append({"when": "after the device was brought up", **shared.gpu_memory_mib()})
    for algorithm in algorithms:
        if device is None:
            records.append(without_memory(algorithm, memory[0]))
            continue
        shared.require_only_user(f"before the {algorithm} kernel")
        user_checks += 1
        before = memory_guard(f"before the {algorithm} kernel", expected_reservation_mib)
        memory.append(before)
        if not before["enough"]:
            records.append(without_memory(algorithm, before))
            continue
        compiled = stop_on_error(
            f"COMPILE FAILED ({algorithm})", functools.partial(device.compile, algorithm)
        )
        print(
            f"  compile ({algorithm}): {compiled['seconds']:.2f} s"
            + (" (the disk cache held the kernel)" if compiled["kernel_was_cached"] else "")
        )
        memory.append({"when": f"after compiling {algorithm}", **shared.gpu_memory_mib()})
        rung_records: list[dict[str, Any]] = []
        previous: float | None = None
        for index, rung in enumerate(rungs):
            label = f"{algorithm}, {rung.label}"
            predicted = None if previous is None else PREDICTION_FACTOR * previous
            solve = functools.partial(device.launch, algorithm, rung)
            run = launcher.launch(label, solve, predicted, smallest=index == 0)
            if run is None:
                reason = (
                    f"predicted {predicted:.3f} s ({PREDICTION_FACTOR:g} times the launch "
                    f"before it), not under {LAUNCH_LIMIT_S} s"
                )
                rung_records += [not_run_rung(r, REASON_LAUNCH, reason) for r in rungs[index:]]
                break
            previous = launch_seconds(run)
            checked = {} if check is None else check(algorithm, rung, run)
            rung_records.append(
                rung_record(rung, run, predicted, temperatures.solves[-1], checked)
            )
            print(
                f"  {label}: kernel {previous * 1e3:.3f} ms, wall {run.wall_s * 1e3:.3f} ms, "
                f"steps at most {int(run.steps.max())}"
            )
        after = {"when": f"after the {algorithm} ladder", **shared.gpu_memory_mib()}
        memory.append(after)
        device.release(algorithm)
        records.append(
            {
                "algorithm": algorithm,
                "status": STATUS_RUN,
                "compile": compiled,
                "memory_used_delta_mib": after["used"] - before["used"],
                "rungs": rung_records,
            }
        )
    temperatures.read(shared.AFTER_GPU_WORK)
    used = [sample["used"] for sample in memory]
    return {
        "algorithms": records,
        "memory": {
            "what": (
                "nvidia-smi memory of the whole device, other applications included; above "
                "the first sample it is this process's CUDA context and what cubie holds"
            ),
            "expected_reservation_mib": expected_reservation_mib,
            "samples": memory,
            "peak_used_mib_above_start": max(used) - used[0],
            "least_free_mib": min(sample["free"] for sample in memory),
        },
        "device_seconds": device_seconds,
        "gpu_work": {
            "what": "every launch of the run; each was made once",
            "launches": len(launcher.made),
            "launches_made": list(launcher.made),
            "launches_refused": list(launcher.refused),
            "longest_launch_s": launcher.longest_s,
            "compiles": sum(1 for record in records if "compile" in record),
            "one_user_checks": user_checks,
        },
    }


class CubieDevice:
    """cubie as :func:`ladder` drives it: one solver per algorithm at one tolerance."""

    def __init__(self, cubie: Cubie, rtol: float, atol: float) -> None:
        self.cubie = cubie
        self.rtol = rtol
        self.atol = atol
        self.solvers: dict[str, Any] = {}
        self.settings: dict[str, dict[str, Any]] = {}

    def compile(self, algorithm: str) -> dict[str, Any]:
        """Build the solver and compile its kernel for the whole problem; no launch.

        ``solver_seconds`` is the construction of the ``cubie.Solver``, which is
        host work; ``seconds`` is ``Solver.compile`` after it.
        """
        t_start = time.perf_counter()
        solver = self.cubie.solver(algorithm, self.rtol, self.atol)
        solver_seconds = time.perf_counter() - t_start
        self.solvers[algorithm] = solver
        self.settings[algorithm] = settings_record(solver)
        compiled = self.cubie.compile(solver, np.arange(self.cubie.problem.n_members))
        return {**compiled, "solver_seconds": solver_seconds}

    def launch(self, algorithm: str, rung: Rung) -> CubieSolve:
        """One ``Solver.solve`` of the rung's members over its span: one launch."""
        return self.cubie.solve(
            self.solvers[algorithm], np.arange(rung.members), duration=rung.span
        )

    def release(self, algorithm: str) -> None:
        self.solvers.pop(algorithm).close()


def launch_check(
    problem: pb.DopplerProblem,
    ref: rf.Reference,
    rtol: float,
    atol: float,
    kept: dict[str, tuple[Rung, CubieSolve]],
) -> Callable[[str, Rung, CubieSolve], dict[str, Any]]:
    """The check of every launch's output against the reference.

    The launch must return the rung's save points, within
    :data:`SAVE_TIME_TOL` of the grid, and every member within
    :data:`SIMULATOR_CHECK_UNITS` units of ``rtol * max|y_ref| + atol`` of
    the reference over the rung's span. A failure ends the process. The
    last launch of each algorithm is kept in ``kept`` for the raw outputs.
    """

    def check(algorithm: str, rung: Rung, run: CubieSolve) -> dict[str, Any]:
        label = f"{algorithm}, {rung.label}"
        expected = (rung.members, rung.n_save, problem.n_state)
        if run.y.shape != expected:
            sys.exit(f"GATE FAILED ({label}): cubie returned {run.y.shape}, expected {expected}")
        deviation = save_time_deviation(run.t, problem.t_eval)
        if not deviation <= SAVE_TIME_TOL:
            sys.exit(
                f"GATE FAILED ({label}): saved {deviation:.2e} us from the grid, above "
                f"{SAVE_TIME_TOL:g}"
            )
        y_ref = ref.y[: rung.members, : rung.n_save]
        errors = rf.class_errors(run.y, y_ref)
        in_units = errors / tolerance_units(y_ref, rtol, atol)
        worst = int(np.argmax(in_units))
        if not in_units[worst] <= SIMULATOR_CHECK_UNITS:
            sys.exit(
                f"GATE FAILED ({label}): member {worst} misses the reference by "
                f"{errors[worst]:.3e} = {in_units[worst]:.4g} units, above "
                f"{SIMULATOR_CHECK_UNITS:g}; stopping all GPU work"
            )
        kept[algorithm] = (rung, run)
        whole = rung.members == problem.n_members and rung.n_save == problem.t_eval.shape[0]
        return {
            "class_error_max": float(errors.max()),
            "class_error_units_max": float(in_units[worst]),
            "worst_member": worst,
            "bound_units": SIMULATOR_CHECK_UNITS,
            "save_time_deviation": deviation,
            "signal_error_of_swing": ref.signal_error(problem.signal(run.y)) if whole else None,
        }

    return check


def simulator_evidence(path: Path, eqs: CubieEquations) -> dict[str, Any]:
    """What a ``simulator`` manifest says about the equations this run hands to cubie.

    A process has cubie either on its simulator or on the device, so the
    checks that need the simulator (the generated right-hand side, the
    reference on four classes) cannot be made in a device run. This reads
    them from the manifest of a simulator run and exits unless that run
    checked the very equations of this one and passed. It also returns the
    steps of the slowest member of every all-class run in it, by algorithm
    and tolerance.
    """
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("kind") != "simulator":
        sys.exit(f"{path} is not the manifest of a simulator run")
    if manifest["cubie"]["equations_sha256"] != eqs.sha256():
        sys.exit(f"{path} checked other equations than this run hands to cubie")
    checks = manifest["checks"]
    passed = {
        "equations_as_generated": bool(checks["equations_as_generated"]["passed"]),
        "reference_on_simulator": all(
            bool(entry["passed"]) for entry in checks["reference_on_simulator"]["algorithms"]
        ),
    }
    if not all(passed.values()):
        sys.exit(f"{path}: the simulator checks did not pass: {passed}")
    n_members = manifest["problem"]["n_members"]
    steps = [
        {"algorithm": r["algorithm"], "rtol": r["rtol"], "steps_max": r["counters"]["steps_max"]}
        for r in manifest["runs"]
        if r["n_members"] == n_members
    ]
    return {
        "what": (
            "the checks that need cubie's CPU simulator, made by the simulator run named "
            "here on the same equations (sha256 compared), and its step counts"
        ),
        "manifest": repo_relative(path),
        "manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "equations_sha256": eqs.sha256(),
        "checks_passed": passed,
        "checked_algorithms": [
            entry["algorithm"] for entry in checks["reference_on_simulator"]["algorithms"]
        ],
        "steps_of_the_slowest_member": steps,
    }


def predicted_full_launches(
    algorithm_record: dict[str, Any], steps: Sequence[dict[str, Any]], n_members: int
) -> dict[str, Any] | None:
    """Predicted launch of the whole problem at every tolerance the simulator ran.

    The time per step is the kernel time of the algorithm's largest
    whole-span rung that was launched, over the steps of its slowest
    member; a launch of all classes at a tolerance is predicted as that
    times the steps of the slowest member at that tolerance (simulator).
    ``None`` when no whole-span rung was launched.
    """
    whole = [
        r
        for r in algorithm_record.get("rungs", [])
        if r["status"] == STATUS_RUN and r["span"] == pb.END_TIME
    ]
    if not whole:
        return None
    top = max(whole, key=lambda r: r["members"])
    per_step = top["kernel_s_per_step"]
    return {
        "from_members": top["members"],
        "from_all_members": top["members"] == n_members,
        "kernel_s_per_step": per_step,
        "launches": [
            {
                "rtol": entry["rtol"],
                "steps_max": entry["steps_max"],
                "predicted_launch_s": entry["steps_max"] * per_step,
                "under_the_limit": bool(entry["steps_max"] * per_step < LAUNCH_LIMIT_S),
            }
            for entry in steps
            if entry["algorithm"] == algorithm_record["algorithm"]
        ],
    }


def driver_cuda_version() -> str | None:
    """The CUDA version the driver reports in ``nvidia-smi``'s header, or ``None``."""
    try:
        header = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    found = re.search(r"CUDA(?: UMD)? Version:\s*([0-9.]+)", header)
    return None if found is None else found.group(1)


def host_checks(
    problem: pb.DopplerProblem, eqs: CubieEquations, rng: np.random.Generator
) -> tuple[dict[str, Any], list[tuple[float, float, np.ndarray]]]:
    """The checks that need no cubie: the envelope and the equations as text.

    Returns their records and the random points, for the checks that
    follow; exits on a failure.
    """
    checks = {"envelope": check_envelope(problem, rng)}
    points = random_points(problem, rng, EQUATION_POINTS)
    checks["equations_as_text"] = check_equation_text(problem, eqs, points)
    for name, record in checks.items():
        print(f"check {name}: {record['worst']:.2e} (bound {record['bound']:g})")
        if not record["passed"]:
            sys.exit(f"CHECK FAILED: {name}: {record}")
    return checks, points


def run_ladder(argv: list[str], args: argparse.Namespace) -> None:
    out_dir = prepare_out_dir(args, "ladder")
    affinity = shared.cpu_affinity(args.cpu_affinity)
    versions = require_pin()
    # GPU rule 1, before this process does anything else; ladder() checks again before
    # the device is made and before each kernel.
    shared.require_only_user("at the start")
    seed_seq = np.random.SeedSequence(args.seed)
    rng = np.random.default_rng(seed_seq)
    problem = pb.build()
    ref, _, reference_info = load_reference(problem, REFERENCE_CACHE)
    eqs = cubie_equations(problem)
    manifest = base_manifest("ladder", argv, args, affinity, problem, out_dir, gpu_used=True)
    checks, _ = host_checks(problem, eqs, rng)
    evidence = None
    if args.simulator_manifest is not None:
        evidence = simulator_evidence(Path(args.simulator_manifest), eqs)
    rtol, atol = args.rtol, clean_atol(args.rtol, args.atol_over_rtol)
    cache_cleared = False
    if args.clear_cache and CACHE_DIR.exists():
        shutil.rmtree(CACHE_DIR)  # this folder's own cache of cubie, nothing else
        cache_cleared = True
    temperatures = shared.TemperatureLog(args.solve_cool_to, None, None)
    devices: list[CubieDevice] = []

    def make_device() -> CubieDevice:
        devices.append(CubieDevice(Cubie(problem, eqs, simulator=False), rtol, atol))
        return devices[0]

    kept: dict[str, tuple[Rung, CubieSolve]] = {}
    rungs = ladder_rungs(problem.n_members)
    print(
        f"ladder: {', '.join(args.algorithms)} at rtol={rtol:g} atol={atol:g}; {len(rungs)} "
        f"rungs each, from {rungs[0].label} to {rungs[-1].label}"
    )
    result = ladder(
        make_device,
        args.algorithms,
        rungs,
        temperatures,
        expected_reservation_mib=args.expected_reservation_mib,
        check=launch_check(problem, ref, rtol, atol, kept),
    )

    raw = None if args.no_raw else out_dir / "raw"
    for record in result["algorithms"]:
        algorithm = record["algorithm"]
        if devices and algorithm in devices[0].settings:
            record["settings"] = devices[0].settings[algorithm]
        steps = [] if evidence is None else evidence["steps_of_the_slowest_member"]
        record["predicted_full_launches"] = predicted_full_launches(
            record, steps, problem.n_members
        )
        if algorithm not in kept:
            continue
        rung, run = kept[algorithm]
        record["against_simulator"] = None
        sim_file = (
            None
            if args.simulator_raw is None
            else Path(args.simulator_raw) / f"simulator-{algorithm}-rtol{rtol:g}.npz"
        )
        whole = rung.members == problem.n_members and rung.span == pb.END_TIME
        if sim_file is not None and sim_file.exists() and whole:
            with np.load(sim_file) as stored:
                record["against_simulator"] = {
                    "what": (
                        "the whole-problem launch against cubie's CPU simulator at the same "
                        "tolerance: largest |y_device - y_simulator|, and whether every "
                        "member took the same steps. Not bitwise: the device may contract "
                        "to FMA"
                    ),
                    "file_sha256": hashlib.sha256(sim_file.read_bytes()).hexdigest(),
                    "max_abs_difference": float(np.max(np.abs(run.y - stored["y"]))),
                    "same_steps": bool(np.array_equal(run.steps, stored["steps"])),
                }
        if raw is not None:
            raw.mkdir(parents=True, exist_ok=True)
            name = f"ladder-{algorithm}-{rung.members}x{rung.span:g}us.npz"
            np.savez_compressed(raw / name, **raw_arrays(np.arange(rung.members), run))

    manifest["environment"]["cuda_driver_version"] = driver_cuda_version()
    manifest.update(
        {
            "fma": "contraction allowed (cubie's contract flag on)",
            "fast_math": False,
            "seed": {
                "entropy": int(seed_seq.entropy),  # type: ignore[arg-type]
                "use": "the random points of the envelope and equation checks",
            },
            "reference": reference_info,
            "cubie": {
                "pin": {name: versions[name] for name in CUBIE_PIN},
                "simulator": devices[0].cubie.simulator if devices else None,
                "cache_dir": CACHE_DIR.relative_to(REPO).as_posix(),
                "cache_cleared_before_the_run": cache_cleared,
                "jit_flags": JIT_FLAGS,
                "jit_flags_note": "cubie's fast-math off; contraction (FMA) stays allowed",
                "output_types": list(OUTPUT_TYPES),
                "save_every": SAVE_EVERY,
                "equations": list(eqs.lines),
                "equations_sha256": eqs.sha256(),
                "states": dict(zip(eqs.states, problem.blocks.dm_basis, strict=True)),
                "parameter": f"{eqs.parameter}: the member's velocity in units of vP",
                "fix_constant_parameters": False,
            },
            "checks": checks,
            "simulator_checks": evidence
            if evidence is not None
            else {"what": "no simulator manifest was given; see every rung's own check"},
            "rtol": rtol,
            "atol": atol,
            "limits": {
                "launch_limit_s": LAUNCH_LIMIT_S,
                "prediction_rule": (
                    f"the first rung of an algorithm is its smallest and has no prediction; "
                    f"every later rung is predicted as {PREDICTION_FACTOR:g} times the "
                    "launch before it and is not made when that is not under the limit"
                ),
                "launch_stop_rule": (
                    "a launch above launch_limit_s, a launch that raised, a member that "
                    "failed, a solve split into several launches and an output that misses "
                    "the reference end the process: nothing further is launched, nothing is "
                    "retried and no manifest is written"
                ),
                "one_user_rule": (
                    "the script exits while nvidia-smi lists another Python process on the "
                    "device: at the start, before the device is made and before each kernel"
                ),
                "min_free_device_mib": MIN_FREE_DEVICE_MIB,
                "expected_reservation_mib": args.expected_reservation_mib,
                "max_temperature_c": MAX_TEMPERATURE_C,
                "solve_cool_to_c": args.solve_cool_to,
                "temperature_rule": (
                    "read before and after every launch; a reading above max_temperature_c "
                    "ends the process. Before a launch the script waits until the GPU is at "
                    "or below solve_cool_to_c; null means no wait was asked for"
                ),
                "check_bound_units": SIMULATOR_CHECK_UNITS,
            },
            "timing": {
                "kernel_s": (
                    "cubie's own CUDA event of the kernel on its stream "
                    "(solver.kernel._cuda_events, 'kernel_chunk_0'); the launch limit is "
                    "applied to it"
                ),
                "wall_s": (
                    "time.perf_counter around Solver.solve, which returns after cubie has "
                    "synchronised its stream and written the outputs back"
                ),
                "events_s": (
                    "cubie's CUDA events of the solve: h2d_transfer_chunk_0, kernel_chunk_0, "
                    "d2h_transfer_chunk_0 and gpu_workload around them"
                ),
                "compile": (
                    "Solver.compile() for the whole problem's parameters, before the first "
                    "launch; it launches nothing. kernel_was_cached says whether cubie's "
                    "disk cache held the kernel: a cold compile is one it did not. "
                    "solver_seconds is the construction of the cubie.Solver before it, "
                    "and device_seconds the import of cubie and the creation of its "
                    "system from the equations: both are host work that precedes a "
                    "first solve and are no part of any launch"
                ),
                "kernel_s_per_step": "kernel_s over the steps of the rung's slowest member",
            },
            "ladder": result["algorithms"],
            "device_seconds": result["device_seconds"],
            "device_memory": result["memory"],
            "gpu_work": result["gpu_work"],
            "gpu_temperature_c": temperatures.record(),
            "not_run": [
                {"algorithm": record["algorithm"], **rung}
                for record in result["algorithms"]
                for rung in record["rungs"]
                if rung["status"] == STATUS_NOT_RUN
            ],
        }
    )
    work = result["gpu_work"]
    print(
        f"\nGPU work: {work['launches']} launches, {len(work['launches_refused'])} refused, "
        f"longest {work['longest_launch_s'] * 1e3:.2f} ms; temperature "
        f"{manifest['gpu_temperature_c']['before']} C before, "
        f"{manifest['gpu_temperature_c']['max']} C at most"
    )
    print(f"wrote {write_manifest(manifest, out_dir)}")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def _floats(text: str) -> tuple[float, ...]:
    return tuple(float(v) for v in text.split(","))


def _affinity(text: str) -> int:
    mask = int(text, 0)
    if mask <= 0:
        raise argparse.ArgumentTypeError("--cpu-affinity must name at least one logical CPU")
    return mask


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--out", default=None, help="results directory (default: by date)")
        p.add_argument("--force", action="store_true", help="overwrite the results directory")
        p.add_argument("--no-raw", action="store_true", help="do not save raw arrays under raw/")
        p.add_argument(
            "--cpu-affinity",
            type=_affinity,
            default=None,
            metavar="MASK",
            help="pin the process to these logical CPUs (bit i is CPU i, for example 0xffff)",
        )

    host = commands.add_parser("host", help="the reference, its cross-check and the CPU rows")
    common(host)

    sim = commands.add_parser("simulator", help="the checks, and cubie on its CPU simulator")
    common(sim)
    sim.add_argument(
        "--algorithms",
        type=lambda s: tuple(s.split(",")),
        default=ALGORITHMS,
        help="comma-separated, among %(default)s",
    )
    sim.add_argument(
        "--rtol", type=_floats, default=(1e-5, 1e-7), help="comma-separated (default: 1e-5,1e-7)"
    )
    sim.add_argument(
        "--atol-over-rtol", type=float, default=0.01, help="atol = rtol times this (default: 0.01)"
    )
    sim.add_argument(
        "--members",
        choices=("picked", "all"),
        default="picked",
        help="the four classes of stiffness_check.py's first table, or all 561",
    )
    sim.add_argument(
        "--predict",
        type=_floats,
        default=(),
        metavar="RTOL",
        help="comma-separated tolerances to predict the slowest member's steps for",
    )
    sim.add_argument(
        "--seed", type=int, default=None, help="SeedSequence entropy (default: fresh)"
    )
    sim.add_argument(
        "--processes",
        type=int,
        default=1,
        help="processes to spread the algorithms and tolerances over (default: 1); the "
        "simulator is single-threaded Python and nothing here is timed",
    )
    rungs = commands.add_parser(
        "ladder", help="the first launches on a GPU: the only command that touches one"
    )
    common(rungs)
    rungs.add_argument(
        "--algorithms",
        type=lambda s: tuple(s.split(",")),
        default=ALGORITHMS,
        help="comma-separated, among %(default)s",
    )
    rungs.add_argument(
        "--rtol", type=float, default=LADDER_RTOL, help="one tolerance (default: %(default)s)"
    )
    rungs.add_argument(
        "--atol-over-rtol", type=float, default=0.01, help="atol = rtol times this (default: 0.01)"
    )
    rungs.add_argument(
        "--expected-reservation-mib",
        type=int,
        default=EXPECTED_RESERVATION_MIB,
        metavar="MIB",
        help="device memory a kernel is assumed to reserve until it is measured "
        "(default: %(default)s)",
    )
    rungs.add_argument(
        "--solve-cool-to",
        type=int,
        default=None,
        metavar="CELSIUS",
        help="before every launch, wait until the GPU is at or below this (default: no wait)",
    )
    rungs.add_argument(
        "--clear-cache",
        action="store_true",
        help="empty this folder's cache of cubie first, so that every compile is cold",
    )
    rungs.add_argument(
        "--simulator-manifest",
        default=None,
        metavar="PATH",
        help="the manifest of a simulator run of all classes: its checks must have "
        "passed on the same equations, and its step counts give the predicted launches",
    )
    rungs.add_argument(
        "--simulator-raw",
        default=None,
        metavar="DIR",
        help="the raw/ folder of that simulator run, to compare the whole-problem launch with",
    )
    rungs.add_argument(
        "--seed", type=int, default=None, help="SeedSequence entropy (default: fresh)"
    )
    args = parser.parse_args(argv)
    if args.command in ("simulator", "ladder"):
        unknown = [a for a in args.algorithms if a not in ALGORITHMS]
        if unknown:
            parser.error(f"the baseline runs {ALGORITHMS}, not {unknown}")
        if not (math.isfinite(args.atol_over_rtol) and args.atol_over_rtol > 0.0):
            parser.error("--atol-over-rtol must be positive and finite")
    if args.command == "ladder":
        if not (math.isfinite(args.rtol) and args.rtol > 0.0):
            parser.error("--rtol must be positive and finite")
        if args.expected_reservation_mib < 0:
            parser.error("--expected-reservation-mib must not be negative")
        cool = args.solve_cool_to
        if cool is not None and not 0 < cool <= MAX_TEMPERATURE_C:
            parser.error(f"--solve-cool-to must be above 0 and at most {MAX_TEMPERATURE_C}")
    if args.command == "simulator":
        if args.processes < 1:
            parser.error("--processes must be at least 1")
        if any(not (math.isfinite(r) and r > 0.0) for r in (*args.rtol, *args.predict)):
            parser.error("tolerances must be positive and finite")
    return args


def main(argv: list[str] | None = None) -> None:
    given = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(given)
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(line_buffering=True)
    if args.command == "host":
        run_host(given, args)
    elif args.command == "simulator":
        run_simulator(given, args)
    else:
        run_ladder(given, args)


if __name__ == "__main__":
    main()
