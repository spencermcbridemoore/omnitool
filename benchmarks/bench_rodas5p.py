"""Phase 1 benchmark: Rodas5P on problem D at one precision (spec §10).

Solves the 15-state stiff ladder D of ``tests/problems_affine.py`` with the
five shifts cycled over the members, for ``n_members`` in
``{1024, 16384, 262144}``, in both save modes, with and without
``sort_key = shift``, with one observable (the first row of T22's ``W``) and
``save_state=False``, on the ``cuda`` backend, and writes ``manifest.json``
under ``benchmarks/results/<date>-rodas5p-<precision>/``. It is modelled on
``bench_dopri5.py`` and shares that script's provenance helpers.

Rules followed here (``AGENTS.md``, ADRs 0002, 0010, 0014 and 0016, spec §10):

- **Gate before timing.** The first launch of the process is the smallest
  the procedure knows, one launch of 1024 members stopped after 16 attempts;
  it is read only as a safety check. Then, before anything is timed for the
  benchmark, the first 1024 members are solved on ``cuda`` in each save mode
  with the state saved, every launch bounded to 16 attempts, and must meet
  T14: every member ``SUCCESS`` and
  ``max |y - y_ref| <= 200 * (rtol * ymax + atol)`` against D's reference.
  Each configuration is gated again, on a seeded sample of its members (all
  of them up to 4096) with its own launch settings, before its timed solves,
  and every timed solve must end with every member ``SUCCESS``. If a gate
  fails the script exits before writing a manifest.
- **Every launch stays under 0.75 s** (spec §10). For each configuration the
  script times one launch of a 1024-member chunk bounded to 16 attempts,
  takes the largest power of two ``max_launch_steps`` whose predicted launch
  stays under 0.25 s, and then chooses ``chunk_size`` by doubling from 1024
  while twice the longest launch of the last chunk size is below 0.75 s. The
  longest launch of a chunk size is measured on the one chunk of the launch
  order with the most work, solved on its own, so the first launch of every
  new size is a single chunk. A configuration whose calibration launch
  already exceeds 0.75 s is recorded as not run on this GPU, and nothing
  further is launched; any other launch above 0.75 s stops the run. That
  stop is read when a ``solve_batch`` call returns, so it cannot hold back
  the launches left in that call: that is why the first launch of the
  process and the first launch of every chunk size are single launches.
- **Compile time is separate**, and the stream is synchronised before every
  timer stops. Kernel time is the sum of ``BatchResult.launch_seconds``. The
  timed call is ``omnitool.solve_batch`` itself, so the launch path is the
  backend's own; the host-to-device and device-to-host transfers happen
  inside it and are reported together with the rest of the host work as
  "outside the chunks", not separately.
- **One GPU user, little load.** The script refuses to start, and to go on
  to the next configuration, while another Python process is on the device,
  checks free device memory before each
  size, and makes one untimed and at most five timed solves per
  configuration. It reads the temperature before and after every device
  solve and prints every reading as it is taken; a reading above 80 C stops
  the run. Before each configuration it waits until the GPU is at or below
  65 C; ``--solve-cool-to`` and ``--long-solve-cool-to`` make it wait before
  each solve as well. Sizes given to ``--thermal-not-run`` are recorded as
  not run on this GPU for a thermal reason and nothing of them is launched.
  A timed solve may therefore start
  from an idle GPU; the waits are outside every timer and are recorded.
- **CPU baselines** on the same machine, after the GPU work: the ``cpu``
  backend at the same precision and tolerances, and (FP64 only) SciPy Radau
  with the analytic Jacobian at matched achieved accuracy, the loosest
  tolerance of a sweep whose error is no larger than omnitool's on the same
  members. They run only for sizes up to a cap (1024 members by default),
  over the whole batch, so a ratio is always between runs of the same
  members; a larger size has no baseline and nothing is extrapolated to it.
  The tolerance SciPy Radau needs to match omnitool shift by shift is
  recorded with its time, as information, without a ratio. Both baselines
  are single-threaded, so the core they run on decides their time: on a CPU
  with performance and efficiency cores ``--cpu-affinity`` pins the process
  to the former (the manifest records the affinity either way), and a short
  fixed solve is timed before and after the baselines to show whether the
  CPU kept its speed.
- Raw outputs go to ``raw/`` next to the manifest and are ignored by git;
  the manifest carries their sha256.

Run one precision per invocation. The exact command lines of the runs are in
``benchmarks/README.md``. On the workstation do not run FP64 without the
options given there: the bare command launches the 262144-member FP64
configurations.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import scipy
from scipy.integrate import solve_ivp

import omnitool
from omnitool import BatchResult, Status, scheduling
from omnitool.api import PRECISIONS, SAVE_MODES
from omnitool.backends import nvrtc

REPO = Path(__file__).resolve().parents[1]
# Spec §7 defines the test problems once, in tests/problems_affine.py, and T22's
# W in tests/batches_rodas5p.py; the benchmark reuses both, and the provenance
# helpers of the Phase 0 script beside this file.
for _path in (REPO / "tests", REPO / "benchmarks"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
import bench_dopri5 as phase0  # noqa: E402

import batches_rodas5p as br  # noqa: E402
import problems_affine as pa  # noqa: E402

METHOD = "rodas5p"
SIZES_DEFAULT: tuple[int, ...] = (1024, 16384, 262144)
TOLERANCES: dict[str, tuple[float, float]] = {"fp64": (1e-7, 1e-9), "fp32": (1e-4, 1e-6)}
"""The first T14 pair of problem D at each precision."""
BOUND_FACTOR = 200.0
"""T14 for problem D: ``err <= BOUND_FACTOR * (rtol * ymax + atol)``."""
MAX_STEPS = 100_000
"""``solve_batch``'s default; passed explicitly so the manifest can state it."""
GATE_SAMPLE_MAX = 4096
"""Members of a configuration whose trajectories are checked against the reference."""

LAUNCH_LIMIT_S = 0.75
"""Spec §10 and the workstation's GPU rules: every launch stays under this. It is the
limit of the doubling rule; a launch above it stops the run; a calibration launch
above it records the configuration as not run on this GPU."""
LAUNCH_BUDGET_S = 0.25
"""Spec §10: the predicted launch of ``max_launch_steps`` attempts stays under this."""
CALIBRATION_MEMBERS = 1024
"""Members of the calibration launch, and the chunk size the doubling starts from."""
CALIBRATION_ATTEMPTS = 16
"""Attempts the calibration launch is bounded to."""
MAX_LAUNCH_STEPS_CAP = 2**30
"""The budget is an int32 on the device; no power of two above this is taken."""

MIN_FREE_DEVICE_BYTES = 4 * 2**30
"""Device memory that must stay free (the workstation's GPU rules)."""
MAX_TEMPERATURE_C = 80
"""The run stops when the GPU is hotter than this (the workstation's GPU rules)."""
COOL_DOWN_TO_C = 65
"""Before each configuration the script waits until the GPU is at or below this. The
waits before a single solve are run parameters (``--solve-cool-to``,
``--long-solve-cool-to``) and have no value here."""
COOL_DOWN_POLL_S = 5.0
"""Seconds between two temperature readings while it waits."""
COOL_DOWN_MAX_WAIT_S = 600.0
"""The run stops when the GPU has not cooled down after this long."""
MAX_REPEATS = 5
"""Timed solves per configuration, at most (the workstation's GPU rules)."""
DRIVER_RESERVATION_MIB: dict[str, int] = {"fp64": 840, "fp32": 120}
"""Device memory the 15-state Rodas5P driver reserves for thread-local storage,
measured on the RTX 4090 in step 6 (``docs/handoff/02-phase1-step6-handoff.md``)."""

CPU_MAX_MEMBERS_DEFAULT = 1024
"""The CPU baselines run only for sizes up to this many members, over the whole
batch (the cap as in Phase 0); a 1024-member batch takes under a minute here."""
RADAU_SWEEP_RTOL: tuple[float, ...] = (
    1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6, 3e-7, 1e-7, 3e-8, 1e-8, 3e-9, 1e-9,
)  # fmt: skip
"""SciPy Radau's tolerance sweep, loosest first; ``atol`` keeps omnitool's ratio to ``rtol``."""

MANIFEST_KEYS: tuple[str, ...] = (
    "schema", "script", "script_sha256", "timestamp_utc", "omnitool_version", "git",
    "command_line",
    "uv_lock_sha256", "environment", "problem", "method", "precision", "dtype", "rtol", "atol",
    "max_steps", "step_mode", "observables", "save_state", "nvrtc_options", "fma", "fast_math",
    "seed", "limits", "timing", "compile_s", "reference", "pilot_launch", "pre_gate",
    "gpu_temperature_c", "device_memory", "gpu_work", "cpu_baselines", "configurations",
)  # fmt: skip
"""Top-level keys of a manifest (Phase 0 spec §9, Phase 1 spec §10, ``AGENTS.md``)."""
CONFIGURATION_KEYS: tuple[str, ...] = (
    "n_members", "method", "save_mode", "sort_key_used", "status", "inputs_sha256",
    "device_memory", "launch_budget", "max_launch_steps", "chunk_search", "chunk_size",
    "n_chunks", "n_launches", "longest_launch_s", "total_launch_s", "lane_utilisation",
    "n_lu_total", "n_solve_total", "gate", "gpu", "device_work", "gpu_temperature_c",
)  # fmt: skip
"""Keys of a configuration that ran (spec §10's additions among them)."""
NOT_RUN_KEYS: tuple[str, ...] = (
    "n_members", "method", "save_mode", "sort_key_used", "status", "reason_kind", "reason",
)  # fmt: skip
"""Keys of a configuration recorded as not run on this GPU."""
NESTED_KEYS: dict[str, tuple[str, ...]] = {
    "git": ("commit", "dirty"),
    "command_line": ("argv", "options"),
    "environment": (
        "nvidia_smi", "cupy", "cuda_runtime", "cuda_driver", "nvrtc", "gpu_arch", "cpu_model",
        "cpu_threads", "cpu_affinity",
    ),
    "seed": ("entropy",),
    "gpu_temperature_c": ("before", "after_gpu_work", "after", "max"),
    "gpu_work": ("solves", "launches", "longest_launch_s"),
}  # fmt: skip
"""Keys the manifest's records must hold in turn."""
CONFIGURATION_NESTED_KEYS: dict[str, tuple[str, ...]] = {
    "launch_budget": ("calibration_launch_s", "max_launch_steps"),
    "gate": ("n_checked", "max_error", "worst_units"),
    "gpu": ("repeats", "runs", "summary", "outputs_sha256"),
    "device_work": ("solves", "launches", "longest_launch_s"),
}
"""Keys the records of a configuration that ran must hold in turn."""
STATUS_RUN = "run"
STATUS_NOT_RUN = "not run on this GPU"
REASON_LAUNCH = "launch time"
"""Not run: a calibration launch exceeded the margin (spec §10)."""
REASON_MEMORY = "device memory"
"""Not run: less than :data:`MIN_FREE_DEVICE_BYTES` would have stayed free."""
REASON_THERMAL = "thermal"
"""Not run: named by ``--thermal-not-run``; the reason is the run's ``--thermal-note``."""
AFTER_GPU_WORK = "after the GPU work"
"""Label of the temperature reading taken right after the last device solve."""
SCHEMA = 2
"""Version of the manifest's key set. 1: the manifests of 2026-12-15. 2: adds
``command_line``; the wait totals have two parts; the Radau sweep says how many
members failed; ``gpu_work`` no longer holds ``other_python_processes_found``."""


# --------------------------------------------------------------------------
# The launch budget and the chunk size (spec §10): pure functions
# --------------------------------------------------------------------------


def launch_budget(
    calibration_launch_s: float,
    *,
    attempts: int = CALIBRATION_ATTEMPTS,
    budget_s: float = LAUNCH_BUDGET_S,
    limit_s: float = LAUNCH_LIMIT_S,
) -> int | None:
    """``max_launch_steps`` from the time of one launch bounded to ``attempts`` attempts.

    The largest power of two ``K`` whose predicted launch, ``K / attempts``
    times the measured one, stays under ``budget_s``. ``None`` when the
    measured launch itself exceeds ``limit_s`` (the configuration is then not
    run on this GPU) or when not even one attempt per launch fits the budget.
    """
    if not (math.isfinite(calibration_launch_s) and calibration_launch_s > 0.0):
        raise ValueError(f"a launch time must be positive and finite, got {calibration_launch_s}")
    if calibration_launch_s > limit_s:
        return None
    per_attempt = calibration_launch_s / attempts
    if not per_attempt < budget_s:
        return None
    k = 1
    while 2 * k <= MAX_LAUNCH_STEPS_CAP and 2 * k * per_attempt < budget_s:
        k *= 2
    return k


def choose_chunk_size(
    n_members: int,
    longest_launch: Callable[[int], float],
    *,
    start: int = CALIBRATION_MEMBERS,
    limit_s: float = LAUNCH_LIMIT_S,
) -> tuple[int, list[tuple[int, float]]]:
    """``chunk_size`` by doubling from ``start`` (spec §10).

    ``longest_launch(size)`` launches chunks of ``size`` members and returns
    the longest launch in seconds. The size doubles while twice the longest
    launch of the last size is below ``limit_s`` and the last size does not
    already hold the whole batch; a size is therefore launched only when the
    one before it predicts it under the limit. Returns the size reached and
    every ``(size, longest launch)`` measured, in order.
    """
    size = start
    history: list[tuple[int, float]] = []
    while True:
        longest = float(longest_launch(size))
        history.append((size, longest))
        if size >= n_members or not 2.0 * longest < limit_s:
            return size, history
        size *= 2


def chunk_loads(
    attempts: np.ndarray, chunk_size: int, max_launch_steps: int
) -> tuple[np.ndarray, np.ndarray]:
    """What the first launch of each chunk of a launch order has to do.

    ``attempts`` are the members' step attempts in launch order. For every
    consecutive chunk of ``chunk_size`` members, returns its depth (the most
    attempts a member makes in the first launch, at most
    ``max_launch_steps``) and its load (the warp-padded attempts of that
    launch: 32 times the deepest lane of every warp, summed). A launch that
    is latency-bound lasts as long as its depth; one that is throughput-bound
    lasts as long as its load.
    """
    a = np.minimum(np.asarray(attempts, dtype=np.int64).ravel(), max_launch_steps)
    warp = scheduling.WARP_SIZE
    depth: list[int] = []
    load: list[int] = []
    for first in range(0, a.shape[0], chunk_size):
        c = a[first : first + chunk_size]
        n_warps = -(-c.shape[0] // warp)
        padded = np.zeros(n_warps * warp, dtype=np.int64)
        padded[: c.shape[0]] = c
        depth.append(int(c.max()))
        load.append(warp * int(padded.reshape(n_warps, warp).max(axis=1).sum()))
    return np.array(depth, dtype=np.int64), np.array(load, dtype=np.int64)


def probe_chunks(attempts: np.ndarray, chunk_size: int, max_launch_steps: int) -> list[int]:
    """Indices of the chunks whose first launch is expected to be the longest.

    The deepest chunk (ties: the largest load) and the chunk with the largest
    load (ties: the deepest), the first of each: one index when they agree.
    """
    depth, load = chunk_loads(attempts, chunk_size, max_launch_steps)
    n = depth.shape[0]
    if n == 0:
        return []
    deepest = max(range(n), key=lambda j: (int(depth[j]), int(load[j])))
    heaviest = max(range(n), key=lambda j: (int(load[j]), int(depth[j])))
    return sorted({deepest, heaviest})


def chunk_device_bytes(
    n_members: int,
    *,
    n_state: int,
    n_params: int,
    n_save: int,
    n_obs: int,
    itemsize: int,
    save_state: bool,
) -> int:
    """Bytes of the device arrays ``solve_rodas5p_cuda`` holds for one chunk.

    The member state and parameters, the save times, five reals and eight
    int32 per member that cross launches, the observables and, with
    ``save_state``, the saved state. The driver's thread-local reservation is
    not in it (:data:`DRIVER_RESERVATION_MIB`).
    """
    reals = n_members * (n_state + n_params + 5) + n_save
    reals += n_save * n_state * n_members if save_state else 1
    reals += n_save * n_obs * n_members if n_obs else 1
    return reals * itemsize + 8 * 4 * n_members


def device_bytes_needed(n_members: int, precision: str) -> int:
    """Upper estimate of the device memory one size of problem D needs.

    The driver's reservation, a chunk as large as the whole batch for the
    timed solves, and a gate sample of up to 4096 members with the state
    saved.
    """
    shape: dict[str, int] = {
        "n_state": pa.D_PROBLEM.n_state,
        "n_params": pa.D_PROBLEM.n_params,
        "n_save": pa.D_CASES[0].n_save,
        "n_obs": 1,
        "itemsize": np.dtype(PRECISIONS[precision]).itemsize,
    }
    timed = chunk_device_bytes(n_members, save_state=False, **shape)
    gated = chunk_device_bytes(min(n_members, GATE_SAMPLE_MAX), save_state=True, **shape)
    return DRIVER_RESERVATION_MIB[precision] * 2**20 + timed + gated


def would_stay_free(free_bytes: int, need_bytes: int, held_bytes: int) -> int:
    """Device memory left free after a size, given what this process already holds.

    ``need_bytes`` is the whole estimate of the size; ``held_bytes`` of it
    (the driver's reservation after the first launch, the pool's blocks) are
    already taken out of ``free_bytes`` and are not needed a second time.
    """
    return free_bytes - max(0, need_bytes - held_bytes)


def cool_to_for(
    predicted_busy_s: float,
    solve_cool_to: int | None,
    long_solve_cool_to: int | None,
    long_solve_s: float | None,
) -> int | None:
    """The temperature the GPU must have cooled to before a solve, or ``None`` for no wait.

    ``solve_cool_to`` before every solve; ``long_solve_cool_to`` instead
    before a solve predicted to keep the device busy for more than
    ``long_solve_s``. Each is a run parameter, ``None`` when not given.
    """
    if (
        long_solve_cool_to is not None
        and long_solve_s is not None
        and predicted_busy_s > long_solve_s
    ):
        return long_solve_cool_to
    return solve_cool_to


def has_baseline(n_members: int, cap: int) -> bool:
    """Whether the CPU baselines run for a batch of ``n_members``: only up to the cap.

    A baseline always runs the whole batch; a size above the cap has none.
    """
    return n_members <= cap


def matched_tolerance(sweep: list[dict[str, Any]], target_units: float) -> dict[str, Any] | None:
    """The loosest entry of a tolerance sweep whose error is no larger than ``target_units``.

    ``sweep`` is ordered loosest first; an entry counts only when every
    member succeeded. ``None`` when no entry reaches the target.
    """
    for entry in sweep:
        if (
            entry["all_success"]
            and entry["worst_units"] is not None
            and entry["worst_units"] <= target_units
        ):
            return entry
    return None


def matched_tolerance_per_member(
    sweep: list[dict[str, Any]], target_units_by_shift: dict[str, float]
) -> dict[str, Any] | None:
    """The loosest entry of a sweep whose error is no larger than the target for every shift.

    The stricter reading of "matched accuracy": member by member instead of
    the worst member. ``None`` when no entry reaches every target.
    """
    for entry in sweep:
        units = entry["units_by_shift"]
        if entry["all_success"] and all(
            units[shift] is not None and units[shift] <= target
            for shift, target in target_units_by_shift.items()
        ):
            return entry
    return None


# --------------------------------------------------------------------------
# The batch, the observable, the reference and the gate
# --------------------------------------------------------------------------


def build_batch(
    n_members: int, dtype: type[np.floating]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Problem D with the five shifts cycled: ``(y0, params, shift, shift_index)``.

    ``y0`` and ``params`` are in ``dtype``; member ``m`` has shift
    ``D_SHIFTS[m % 5]``, which is also the natural ``sort_key``.
    """
    y0_cases, params_cases = pa.batch(pa.D_CASES)
    shift_index = np.arange(n_members) % len(pa.D_SHIFTS)
    return (
        np.ascontiguousarray(y0_cases[shift_index], dtype=dtype),
        np.ascontiguousarray(params_cases[shift_index], dtype=dtype),
        np.asarray(pa.D_SHIFTS, dtype=np.float64)[shift_index],
        shift_index,
    )


def observable(dtype: type[np.floating]) -> np.ndarray:
    """The first row of T22's ``W``, ``(1, n_state)`` in the run's dtype."""
    return np.ascontiguousarray(br.observables(pa.D_PROBLEM.n_state, dtype)[:1])


def reference_grid(t_save: np.ndarray, cache: Path | None) -> tuple[np.ndarray, dict[str, Any]]:
    """D's reference on the save grid, ``(5, n_save, n_state)``, and how it was obtained.

    SciPy Radau at ``rtol = 1e-13, atol = 1e-16`` restarted at every save
    time (spec §7), about a minute of host time. With ``cache`` the array is
    read from that ``.npz`` when its key matches, and written there
    otherwise. The key covers the cases, the grid, the module that defines
    the reference (``tests/problems_affine.py``) and the SciPy version.
    """
    y0_cases, params_cases = pa.batch(pa.D_CASES)
    definition = hashlib.sha256(Path(pa.__file__).read_bytes()).hexdigest()
    arrays = phase0.sha256_arrays(t_save, y0_cases, params_cases)
    key = f"{arrays}:{definition}:scipy-{scipy.__version__}"
    if cache is not None and cache.exists():
        with np.load(cache) as stored:
            if str(stored["key"]) == key:
                y_ref = np.array(stored["y_ref"])
                return y_ref, _reference_info(y_ref, None, True)
    t0 = time.perf_counter()
    y_ref = np.stack([pa.reference_on_grid(case, t_save) for case in pa.D_CASES])
    seconds = time.perf_counter() - t0
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, y_ref=y_ref, key=np.array(key))
    return y_ref, _reference_info(y_ref, seconds, False)


def _reference_info(y_ref: np.ndarray, seconds: float | None, cached: bool) -> dict[str, Any]:
    return {
        "what": (
            "SciPy Radau, analytic Jacobian, rtol=1e-13, atol=1e-16, restarted at every "
            "save time (tests/problems_affine.py, spec section 7)"
        ),
        "sha256": phase0.sha256_arrays(y_ref),
        "seconds": seconds,
        "read_from_cache": cached,
    }


def shift_key(index: int) -> str:
    return f"{pa.D_SHIFTS[index]:g}"


def accuracy(
    y: np.ndarray, shift_index: np.ndarray, y_ref: np.ndarray, rtol: float, atol: float
) -> dict[str, Any]:
    """Achieved accuracy of ``y`` against D's reference, in T14's terms.

    ``y`` is ``(n, n_save, n_state)`` and ``shift_index`` the members' index
    into ``D_SHIFTS``. The unit of a member is ``rtol * ymax + atol`` with
    ``ymax`` the largest reference magnitude of its shift over the save grid;
    its error is ``max |y - y_ref|`` over the grid and the states.
    """
    ymax = np.max(np.abs(y_ref), axis=(1, 2))
    unit = rtol * ymax + atol
    err = np.max(np.abs(np.asarray(y, dtype=np.float64) - y_ref[shift_index]), axis=(1, 2))
    in_units = err / unit[shift_index]
    # A NaN error (a row that was never written) must come out as the worst member.
    worst = int(np.argmax(np.where(np.isnan(in_units), np.inf, in_units)))
    present = sorted({int(i) for i in shift_index})
    return {
        "rule": (
            "max |y - y_ref| <= 200 * (rtol * ymax + atol), ymax per shift over the save "
            "grid, every member SUCCESS (T14)"
        ),
        "n_checked": int(err.shape[0]),
        "max_error": float(np.max(err)),
        "worst_units": float(in_units[worst]),
        "worst_fraction_of_bound": float(in_units[worst] / BOUND_FACTOR),
        "worst_member": worst,
        "worst_shift": float(pa.D_SHIFTS[int(shift_index[worst])]),
        "worst_member_error": float(err[worst]),
        "worst_member_bound": float(BOUND_FACTOR * unit[int(shift_index[worst])]),
        "units_by_shift": {
            shift_key(i): float(np.max(in_units[shift_index == i])) for i in present
        },
        "max_error_by_shift": {
            shift_key(i): float(np.max(err[shift_index == i])) for i in present
        },
    }


def require_success(status: np.ndarray, label: str) -> None:
    """Exit unless every member finished ``SUCCESS``."""
    bad = np.flatnonzero(np.asarray(status) != int(Status.SUCCESS))
    if bad.size:
        names = sorted({Status(int(c)).name for c in np.asarray(status)[bad]})
        sys.exit(
            f"RUN FAILED ({label}): {bad.size} of {np.asarray(status).shape[0]} members "
            f"not SUCCESS: {names}"
        )


def gate(
    y: np.ndarray,
    status: np.ndarray,
    shift_index: np.ndarray,
    y_ref: np.ndarray,
    rtol: float,
    atol: float,
    label: str,
) -> dict[str, Any]:
    """Assert T14 on the given members; return what the manifest records."""
    require_success(status, f"gate, {label}")
    record = accuracy(y, shift_index, y_ref, rtol, atol)
    if not record["worst_units"] <= BOUND_FACTOR:
        sys.exit(
            f"GATE FAILED ({label}): member {record['worst_member']} "
            f"(shift {record['worst_shift']:g}) error {record['worst_member_error']:.3e} = "
            f"{record['worst_units']:.4g} units exceeds {BOUND_FACTOR:g} units "
            f"(bound {record['worst_member_bound']:.3e})"
        )
    return record


def attempts_by_shift(res: BatchResult, shift_index: np.ndarray, label: str) -> dict[str, int]:
    """Step attempts of each shift present; exits when members of one shift differ.

    A member's arithmetic does not depend on its lane (T16), so members with
    the same parameters make the same attempts on one backend.
    """
    attempts = res.n_accepted.astype(np.int64) + res.n_rejected.astype(np.int64)
    out: dict[str, int] = {}
    for i in sorted({int(i) for i in shift_index}):
        a = attempts[shift_index == i]
        if int(a.min()) != int(a.max()):
            sys.exit(
                f"RUN FAILED ({label}): members of shift {shift_key(i)} made between "
                f"{int(a.min())} and {int(a.max())} attempts; batch-order invariance is broken"
            )
        out[shift_key(i)] = int(a[0])
    return out


# --------------------------------------------------------------------------
# Hashing, timing split and the manifest's records: pure functions
# --------------------------------------------------------------------------


def inputs_sha256(
    y0: np.ndarray,
    params: np.ndarray,
    t_save: np.ndarray,
    obs_w: np.ndarray,
    sort_key: np.ndarray | None,
    rtol: float,
    atol: float,
    save_mode: str,
) -> str:
    h = hashlib.sha256()
    for a in (y0, params, t_save, obs_w, *(() if sort_key is None else (sort_key,))):
        h.update(np.ascontiguousarray(a).tobytes())
    h.update(repr((float(rtol), float(atol), MAX_STEPS, save_mode, sort_key is not None)).encode())
    return h.hexdigest()


def outputs_sha256(res: BatchResult) -> str:
    """Hash of every per-member output present, in the caller's member order."""
    fields = (
        res.y, res.obs, res.status, res.n_accepted, res.n_rejected, res.n_fev, res.n_lu,
        res.n_solve, res.h_last,
    )  # fmt: skip
    return phase0.sha256_arrays(*(a for a in fields if a is not None))


def timing_split(res: BatchResult, total_s: float) -> dict[str, float]:
    """The split of one timed ``solve_batch`` call (see the manifest's ``timing``)."""
    kernel = float(np.sum(res.launch_seconds))
    chunks = float(np.sum(res.chunk_seconds))
    return {
        "total_s": float(total_s),
        "kernel_s": kernel,
        "between_launches_s": chunks - kernel,
        "outside_chunks_s": float(total_s) - chunks,
        "not_kernel_s": float(total_s) - kernel,
        "longest_launch_s": float(np.max(res.launch_seconds, initial=0.0)),
    }


def gpu_record(
    runs: list[tuple[BatchResult, float]], shift_index: np.ndarray, warmup: str, label: str
) -> dict[str, Any]:
    """What the manifest records of a configuration's timed solves."""
    res = runs[-1][0]
    splits = [timing_split(r, total) for r, total in runs]
    return {
        "repeats": len(runs),
        "warmup": warmup,
        "runs": splits,
        "summary": {k: phase0.summarise([s[k] for s in splits]) for k in splits[0]},
        "outputs_sha256": outputs_sha256(res),
        "lane_utilisation": float(res.lane_utilisation),
        "n_chunks": int(res.chunk_seconds.shape[0]),
        "n_launches": int(res.launch_seconds.shape[0]),
        "chunk_launches": {
            "min": int(res.chunk_launches.min()),
            "max": int(res.chunk_launches.max()),
        },
        "n_lu_total": int(res.n_lu.astype(np.int64).sum()),
        "n_solve_total": int(res.n_solve.astype(np.int64).sum()),
        "n_fev_total": int(res.n_fev.astype(np.int64).sum()),
        "n_accepted_total": int(res.n_accepted.astype(np.int64).sum()),
        "n_rejected_total": int(res.n_rejected.astype(np.int64).sum()),
        "attempts_by_shift": attempts_by_shift(res, shift_index, label),
    }


def configuration_record(
    *,
    n_members: int,
    save_mode: str,
    sort_key_used: bool,
    inputs_hash: str,
    device_memory: dict[str, Any],
    budget: dict[str, Any],
    chunk_search: list[dict[str, Any]],
    chunk_size: int,
    gate_record: dict[str, Any],
    gpu: dict[str, Any],
    device_work: dict[str, Any],
    temperature_c: int | None,
) -> dict[str, Any]:
    """A configuration that ran: Phase 0's fields and spec §10's additions."""
    return {
        "n_members": n_members,
        "method": METHOD,
        "save_mode": save_mode,
        "sort_key_used": sort_key_used,
        "sort_key": "shift" if sort_key_used else None,
        "status": STATUS_RUN,
        "inputs_sha256": inputs_hash,
        "device_memory": device_memory,
        "launch_budget": budget,
        "max_launch_steps": budget["max_launch_steps"],
        "chunk_search": chunk_search,
        "chunk_size": chunk_size,
        "n_chunks": gpu["n_chunks"],
        "n_launches": gpu["n_launches"],
        "longest_launch_s": gpu["summary"]["longest_launch_s"]["max"],
        "total_launch_s": gpu["summary"]["kernel_s"]["median"],
        "lane_utilisation": gpu["lane_utilisation"],
        "n_lu_total": gpu["n_lu_total"],
        "n_solve_total": gpu["n_solve_total"],
        "gate": gate_record,
        "gpu": gpu,
        "device_work": device_work,
        "gpu_temperature_c": temperature_c,
        "cpu_baselines": None,
    }


def not_run_record(
    n_members: int, save_mode: str, sort_key_used: bool, reason: str, kind: str, **extra: Any
) -> dict[str, Any]:
    """A configuration recorded as not run on this GPU (spec §10).

    ``kind`` is :data:`REASON_LAUNCH`, :data:`REASON_MEMORY` or
    :data:`REASON_THERMAL`; ``reason`` says what happened.
    """
    return {
        "n_members": n_members,
        "method": METHOD,
        "save_mode": save_mode,
        "sort_key_used": sort_key_used,
        "status": STATUS_NOT_RUN,
        "reason_kind": kind,
        "reason": reason,
        **extra,
    }


def _lacking(
    record: dict[str, Any], keys: tuple[str, ...], nested: dict[str, tuple[str, ...]], at: str
) -> list[str]:
    out = [f"{at}{k}" for k in keys if record.get(k) is None]
    for k, inner in nested.items():
        if isinstance(record.get(k), dict):
            out += [f"{at}{k}.{j}" for j in inner if record[k].get(j) is None]
    return out


def missing_keys(manifest: dict[str, Any]) -> list[str]:
    """Keys a manifest lacks or holds as ``None``; empty when complete.

    The top level, the records it must hold in turn (:data:`NESTED_KEYS`),
    and every configuration with the records of one that ran.
    """
    missing = _lacking(manifest, MANIFEST_KEYS, NESTED_KEYS, "")
    for i, cfg in enumerate(manifest.get("configurations") or []):
        at = f"configurations[{i}]."
        if cfg.get("status") == STATUS_RUN:
            missing += _lacking(cfg, CONFIGURATION_KEYS, CONFIGURATION_NESTED_KEYS, at)
        else:
            missing += _lacking(cfg, NOT_RUN_KEYS, {}, at)
    return missing


def finite_or_none(value: float) -> float | None:
    """``value`` as a float, or ``None`` when it is not finite: JSON has no NaN or infinity."""
    return float(value) if math.isfinite(value) else None


def non_finite_keys(record: Any, at: str = "") -> list[str]:
    """Where a record holds a number that is not finite; empty when it is strict JSON.

    Walks dictionaries and lists; a path reads like
    ``cpu_baselines.scipy_radau.sweep[3].worst_units``.
    """
    if isinstance(record, dict):
        return [
            where
            for key, value in record.items()
            for where in non_finite_keys(value, f"{at}.{key}" if at else str(key))
        ]
    if isinstance(record, list | tuple):
        return [
            where
            for i, value in enumerate(record)
            for where in non_finite_keys(value, f"{at}[{i}]")
        ]
    if isinstance(record, float | np.floating) and not math.isfinite(record):
        return [at]
    return []


def command_line_record(argv: list[str], args: argparse.Namespace) -> dict[str, Any]:
    """The arguments a run was given and the value of every option after parsing."""
    return {
        "what": (
            "argv: the arguments the run was given, as given; options: every option after "
            "parsing, defaults included. Paths are as typed, not resolved"
        ),
        "argv": list(argv),
        "options": {
            name: list(value) if isinstance(value, tuple) else value
            for name, value in sorted(vars(args).items())
        },
    }


def limits_record(
    solve_cool_to: int | None = None,
    long_solve_cool_to: int | None = None,
    long_solve_s: float | None = None,
) -> dict[str, Any]:
    """The limits the run was made under; the three arguments are the run's parameters."""
    return {
        "launch_limit_s": LAUNCH_LIMIT_S,
        "launch_budget_s": LAUNCH_BUDGET_S,
        "calibration": (
            f"one launch of the first {CALIBRATION_MEMBERS} members of the launch order, "
            f"stopped after {CALIBRATION_ATTEMPTS} attempts (max_launch_steps = max_steps = "
            f"{CALIBRATION_ATTEMPTS}); its outputs are discarded"
        ),
        "max_launch_steps_rule": (
            "the largest power of two K with K / 16 times the calibration launch under "
            "launch_budget_s; a calibration launch above launch_limit_s means not run"
        ),
        "chunk_size_rule": (
            f"doubled from {CALIBRATION_MEMBERS} while twice the longest launch of the last "
            "chunk size is below launch_limit_s; the longest launch of a size is measured "
            "on the chunk of the launch order with the most work, solved on its own"
        ),
        "launch_stop_rule": (
            "a launch above launch_limit_s stops the run and no manifest is written (a "
            "calibration launch above it records not run instead). It is read when a "
            "solve_batch call returns, so the launches left in that call still run; the "
            "first launch of the process and the first launch of every chunk size are "
            "single launches for that reason"
        ),
        "one_user_rule": (
            "the script does not start, and does not go on to the next configuration, "
            "while nvidia-smi lists another Python process on the device"
        ),
        "min_free_device_bytes": MIN_FREE_DEVICE_BYTES,
        "max_temperature_c": MAX_TEMPERATURE_C,
        "cool_down_to_c": COOL_DOWN_TO_C,
        "solve_cool_to_c": solve_cool_to,
        "long_solve_cool_to_c": long_solve_cool_to,
        "long_solve_s": long_solve_s,
        "cool_down_rule": (
            "the temperature is read before and after every device solve, and a reading "
            "above max_temperature_c stops the run. Before each configuration the script "
            "waits until the GPU is at or below cool_down_to_c. Before each solve it waits "
            "until the GPU is at or below solve_cool_to_c, or long_solve_cool_to_c when the "
            "solve is predicted to keep the device busy for more than long_solve_s; null "
            "means that wait was not asked for"
        ),
        "max_timed_solves": MAX_REPEATS,
    }


def timing_record() -> dict[str, str]:
    return {
        "clock": "time.perf_counter; the CUDA stream is synchronised before every stop",
        "timed_call": (
            "omnitool.solve_batch(backend='cuda') with the configuration's sort_key, "
            "chunk_size and max_launch_steps, one observable and save_state=False"
        ),
        "warmup": (
            "one untimed solve per configuration before the timed ones: the last chunk-size "
            "probe when it held the whole batch, a solve of the batch otherwise"
        ),
        "compile": (
            "excluded from every solve; compile_s is the first build of the kernel module "
            "in this process (render, NVRTC, cubin load), after the CUDA context exists; "
            "NVRTC may serve a source it has compiled before from its own cache"
        ),
        "total_s": "the whole solve_batch call",
        "kernel_s": (
            "sum of BatchResult.launch_seconds: every launch from just before it to just "
            "after the stream synchronisation"
        ),
        "between_launches_s": (
            "sum of chunk_seconds minus kernel_s: the status reads between the launches of "
            "a chunk (ADR 0016); zero when every chunk is one launch"
        ),
        "outside_chunks_s": (
            "total_s minus the sum of chunk_seconds: validation, casts and the sort, each "
            "chunk's device allocations and host-to-device uploads, its last status read, "
            "the device-to-host downloads, the host transposes and the write-back to the "
            "caller's order. H2D and D2H are not separated: they happen inside the backend's "
            "launch loop, which holds no timers there and which this script does not duplicate"
        ),
        "not_kernel_s": "total_s minus kernel_s: everything that is not kernel",
        "longest_launch_s": "the longest single launch of the solve",
        "configuration.longest_launch_s": (
            "the longest launch of the configuration's timed solves, the maximum over them; "
            "device_work.longest_launch_s also covers its calibration, probes, gate and "
            "warm-up"
        ),
        "configuration.total_launch_s": "the median over the timed solves of kernel_s",
        "celsius_before, celsius_after, waited_s": (
            "of a timed solve: the GPU's temperature right before and right after it, and "
            "how long the script waited for the GPU to cool before it. The readings and the "
            "wait are outside every timer; after a wait the solve starts from an idle GPU"
        ),
    }


# --------------------------------------------------------------------------
# The GPU: queries, guards and the one solve path
# --------------------------------------------------------------------------


def _smi(*args: str) -> str:
    return subprocess.run(
        ["nvidia-smi", *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def gpu_query(*fields: str) -> list[str]:
    """``nvidia-smi --query-gpu`` for the first GPU, one string per field."""
    out = _smi(f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits")
    return [v.strip() for v in out.splitlines()[0].split(",")]


def gpu_temperature() -> int:
    return int(gpu_query("temperature.gpu")[0])


def gpu_memory_mib() -> dict[str, int]:
    used, free, total = gpu_query("memory.used", "memory.free", "memory.total")
    return {"used": int(used), "free": int(free), "total": int(total)}


def cpu_affinity(mask: int | None = None) -> dict[str, Any]:
    """Pin this process to the logical CPUs of ``mask``, if given; report its affinity.

    Bit ``i`` of the mask is logical CPU ``i``. The CPU baselines are
    single-threaded Python: on a CPU with performance and efficiency cores
    the operating system may run them on either, and the efficiency cores of
    the workstation's i9-13900K are 2.6 times slower on them.
    """
    current: int | None = None
    if sys.platform == "win32":
        import ctypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        kernel32.GetProcessAffinityMask.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
        ]
        handle = kernel32.GetCurrentProcess()
        if mask is not None and not kernel32.SetProcessAffinityMask(handle, mask):
            sys.exit(
                f"--cpu-affinity {mask:#x} could not be set (error {ctypes.get_last_error()})"
            )
        process, system = ctypes.c_size_t(), ctypes.c_size_t()
        if kernel32.GetProcessAffinityMask(handle, ctypes.byref(process), ctypes.byref(system)):
            current = int(process.value)
    else:
        setter = getattr(os, "sched_setaffinity", None)
        getter = getattr(os, "sched_getaffinity", None)
        if mask is not None:
            if setter is None:
                sys.exit("--cpu-affinity is not supported on this platform")
            setter(0, {i for i in range(mask.bit_length()) if mask >> i & 1})
        if getter is not None:
            current = sum(1 << i for i in getter(0))
    return {
        "requested": None if mask is None else f"{mask:#x}",
        "mask": None if current is None else f"{current:#x}",
        "logical_cpus": None if current is None else bin(current).count("1"),
        "note": (
            "bit i is logical CPU i; the logical CPUs this process may run on. The CPU "
            "baselines are single-threaded and take whichever of them the system gives"
        ),
    }


def python_gpu_processes() -> list[str]:
    """Python processes with a context on the GPU, as ``pid name`` (GPU rule 1)."""
    out = _smi("--query-compute-apps=pid,process_name", "--format=csv,noheader")
    found = []
    for line in out.splitlines():
        pid, _, name = line.partition(",")
        if "python" in name.lower() and pid.strip() != str(os.getpid()):
            found.append(f"{pid.strip()} {name.strip()}")
    return found


def require_only_user(when: str) -> None:
    """Exit while another Python process is on the device (GPU rule 1)."""
    busy = python_gpu_processes()
    if busy:
        sys.exit(
            f"another Python process is on the GPU ({when}: {'; '.join(busy)}): one user at a time"
        )


class TemperatureLog:
    """GPU temperatures read during the run; a reading above the limit stops it.

    ``samples`` are the labelled readings of the run's milestones; ``solves``
    holds one entry per device solve, with the reading before and after it.
    Every reading is also printed as it is taken, so a run that stops leaves
    them in its log. The waits before a solve come from the run's parameters
    (:func:`cool_to_for`).
    """

    def __init__(
        self,
        solve_cool_to: int | None = None,
        long_solve_cool_to: int | None = None,
        long_solve_s: float | None = None,
    ) -> None:
        self.solve_cool_to = solve_cool_to
        self.long_solve_cool_to = long_solve_cool_to
        self.long_solve_s = long_solve_s
        self.samples: list[dict[str, Any]] = []
        self.solves: list[dict[str, Any]] = []
        self.highest: int | None = None
        self._before_wait: int | None = None
        self._waited_in_cool_down = 0.0

    def threshold(self, predicted_busy_s: float) -> int | None:
        """What the GPU must have cooled to before a solve of that predicted kernel time."""
        return cool_to_for(
            predicted_busy_s, self.solve_cool_to, self.long_solve_cool_to, self.long_solve_s
        )

    def _take(self, when: str) -> int:
        celsius = gpu_temperature()
        print(f"    temperature {celsius} C: {when}", flush=True)
        self.highest = celsius if self.highest is None else max(self.highest, celsius)
        return celsius

    def _stop_if_hot(self, celsius: int, when: str) -> None:
        if celsius > MAX_TEMPERATURE_C:
            sys.exit(
                f"TEMPERATURE STOP ({when}): the GPU is at {celsius} C, above "
                f"{MAX_TEMPERATURE_C} C; stopping all GPU work"
            )

    def _wait(self, when: str, cool_to: int | None) -> tuple[int, int, float]:
        """Wait until the GPU is at or below ``cool_to``: first reading, last, seconds waited.

        With ``cool_to`` ``None`` there is one reading and no wait.
        """
        first = celsius = self._take(when)
        self._stop_if_hot(celsius, when)
        waited = 0.0
        while cool_to is not None and celsius > cool_to:
            if waited >= COOL_DOWN_MAX_WAIT_S:
                sys.exit(
                    f"TEMPERATURE STOP ({when}): the GPU is still at {celsius} C after "
                    f"{waited:.0f} s of waiting for {cool_to} C; stopping all GPU work"
                )
            time.sleep(COOL_DOWN_POLL_S)
            waited += COOL_DOWN_POLL_S
            celsius = self._take(f"{when}, waited {waited:.0f} s for {cool_to} C")
            self._stop_if_hot(celsius, when)
        return first, celsius, waited

    def read(self, when: str) -> int:
        celsius = self._take(when)
        self.samples.append({"when": when, "celsius": celsius})
        self._stop_if_hot(celsius, when)
        return celsius

    def cool_down(self, when: str, cool_to: int = COOL_DOWN_TO_C) -> int:
        """Wait until the GPU is at or below ``cool_to``; return its temperature.

        The first reading and, after a wait, the last are recorded. The run
        stops when the GPU has not cooled down in :data:`COOL_DOWN_MAX_WAIT_S`.
        """
        first, last, waited = self._wait(when, cool_to)
        self._waited_in_cool_down += waited
        self.samples.append({"when": when, "celsius": first})
        if waited:
            self.samples.append({"when": f"{when}, after waiting {waited:.0f} s", "celsius": last})
        return last

    def before_solve(self, label: str, predicted_busy_s: float) -> tuple[int, float]:
        """Read the temperature before a device solve, waiting if the run asks for it.

        Returns the temperature the solve starts at and the seconds waited.
        """
        first, celsius, waited = self._wait(f"before {label}", self.threshold(predicted_busy_s))
        self._before_wait = first if waited else None
        return celsius, waited

    def after_solve(self, label: str, before: int, waited: float, kernel_s: float) -> int:
        """Read the temperature right after a device solve and record the solve's entry."""
        celsius = self._take(f"after {label}, {kernel_s:.3f} s of kernel")
        entry = {
            "solve": label,
            "celsius_before": before,
            "celsius_after": celsius,
            "waited_s": waited,
            "kernel_s": kernel_s,
        }
        if waited:
            entry["celsius_before_wait"] = self._before_wait
        self.solves.append(entry)
        self._stop_if_hot(celsius, f"after {label}")
        return celsius

    def record(self) -> dict[str, Any]:
        values = [s["celsius"] for s in self.samples]
        after_gpu = [s["celsius"] for s in self.samples if s["when"] == AFTER_GPU_WORK]
        before_solves = float(sum(e["waited_s"] for e in self.solves))
        return {
            "before": values[0],
            "after_gpu_work": after_gpu[-1] if after_gpu else None,
            "after": values[-1],
            "max": self.highest,
            "note": (
                "before: the first reading of the run; after_gpu_work: right after the "
                "last device solve; after: the last reading, after the CPU baselines; max: "
                "over every reading taken, those during a wait included; waited_s_total: "
                "every wait of the run for the GPU to cool, the sum of the two parts below; "
                "the rest after each configuration (--pause) is not a wait and is not in it"
            ),
            "waited_s_total": before_solves + self._waited_in_cool_down,
            "waited_s_before_solves": before_solves,
            "waited_s_before_configurations": self._waited_in_cool_down,
            "samples": self.samples,
            "solves": self.solves,
        }


class Device:
    """The ``cuda`` backend for one precision: the compile timer and the one solve path."""

    def __init__(
        self,
        precision: str,
        rtol: float,
        atol: float,
        t_save: np.ndarray,
        obs_w: np.ndarray,
        temperatures: TemperatureLog,
    ) -> None:
        import cupy as cp  # type: ignore[import-not-found]

        from omnitool.backends import cuda_rodas5p

        self.cp = cp
        self.precision = precision
        self.rtol = rtol
        self.atol = atol
        self.t_save = t_save
        self.obs_w = obs_w
        self.temperatures = temperatures
        self.stream = cp.cuda.get_current_stream()
        self.n_solves = 0
        self.n_launches = 0
        self.longest_launch_s = 0.0
        self._span: dict[str, Any] = {}
        self.begin_span()
        # The context exists before the compile timer starts.
        cp.zeros(1, dtype=PRECISIONS[precision])
        self.stream.synchronize()
        t0 = time.perf_counter()
        module = cuda_rodas5p._module(pa.D_PROBLEM, PRECISIONS[precision], obs_w)
        module.get_function("rodas5p_solve")  # loads the cubin
        self.stream.synchronize()
        self.compile_s = time.perf_counter() - t0

    def begin_span(self) -> None:
        """Start counting the device work of one configuration."""
        self._span = {"solves": 0, "launches": 0, "longest_launch_s": 0.0, "hottest_c": 0}

    def span(self) -> dict[str, Any]:
        """Every device solve since :meth:`begin_span`."""
        return {
            "what": (
                "every device solve of this configuration: the calibration launch, the "
                "chunk-size probes, the gate, the warm-up and the timed solves"
            ),
            **self._span,
        }

    def held_bytes(self) -> int:
        """Device memory this process is known to hold: the pool, and after the first
        launch the driver's thread-local reservation."""
        reserved = DRIVER_RESERVATION_MIB[self.precision] * 2**20 if self.n_launches else 0
        return self.pool_bytes() + reserved

    def solve(
        self,
        y0: np.ndarray,
        params: np.ndarray,
        *,
        save_mode: str,
        chunk_size: int,
        max_launch_steps: int,
        label: str,
        sort_key: np.ndarray | None = None,
        save_state: bool = False,
        max_steps: int = MAX_STEPS,
        calibration: bool = False,
        predicted_busy_s: float = 0.0,
    ) -> tuple[BatchResult, float]:
        """One ``solve_batch`` on ``cuda``; returns the result and the call's wall time.

        Every device solve of the script goes through here, so every one is
        bounded, chunked and checked: a launch above :data:`LAUNCH_LIMIT_S`
        stops the run, and so does a member that is not ``SUCCESS``. The
        ``calibration`` launch is the exception on both counts: its members
        are stopped by ``max_steps``, and when it exceeds
        :data:`LAUNCH_LIMIT_S` the caller records the configuration as not
        run (spec §10) and launches nothing further.

        The temperature is read before and after the solve, outside its
        timer: the solve waits when the run's parameters ask for it
        (:meth:`TemperatureLog.threshold` of its predicted kernel time), and
        a reading above :data:`MAX_TEMPERATURE_C` stops the run.
        """
        before, waited = self.temperatures.before_solve(label, predicted_busy_s)
        self.stream.synchronize()
        t0 = time.perf_counter()
        res = omnitool.solve_batch(
            pa.D_PROBLEM,
            y0,
            params,
            t_span=(0.0, pa.D_T_END),
            t_save=self.t_save,
            rtol=self.rtol,
            atol=self.atol,
            precision=self.precision,
            backend="cuda",
            max_steps=max_steps,
            save_mode=save_mode,
            sort_key=sort_key,
            chunk_size=chunk_size,
            max_launch_steps=max_launch_steps,
            observables=self.obs_w,
            save_state=save_state,
        )
        self.stream.synchronize()
        total = time.perf_counter() - t0
        longest = float(np.max(res.launch_seconds, initial=0.0))
        self.n_solves += 1
        self.n_launches += int(res.launch_seconds.shape[0])
        self.longest_launch_s = max(self.longest_launch_s, longest)
        self._span["solves"] += 1
        self._span["launches"] += int(res.launch_seconds.shape[0])
        self._span["longest_launch_s"] = max(self._span["longest_launch_s"], longest)
        kernel = float(np.sum(res.launch_seconds))
        after = self.temperatures.after_solve(label, before, waited, kernel)
        self._span["hottest_c"] = max(self._span["hottest_c"], after)
        if longest > LAUNCH_LIMIT_S and not calibration:
            sys.exit(
                f"LAUNCH STOP ({label}): a launch took {longest:.3f} s, above "
                f"{LAUNCH_LIMIT_S} s (chunk_size={chunk_size}, "
                f"max_launch_steps={max_launch_steps}, {y0.shape[0]} members); "
                "stopping all GPU work"
            )
        if not calibration:
            require_success(res.status, label)
        return res, total

    def pool_bytes(self) -> int:
        return int(self.cp.get_default_memory_pool().total_bytes())


def memory_check(
    n_members: int, precision: str, label: str, held_bytes: int = 0
) -> dict[str, Any] | None:
    """Device memory before a size (GPU rule 4): the record, or ``None`` when it does not fit.

    ``held_bytes`` is what this process already holds of the estimate
    (:meth:`Device.held_bytes`); the free memory read here no longer contains it.
    """
    need = device_bytes_needed(n_members, precision)
    now = gpu_memory_mib()
    free_after = would_stay_free(now["free"] * 2**20, need, held_bytes)
    record = {
        "estimated_bytes": need,
        "estimate": (
            "the driver's thread-local reservation, a chunk as large as the batch for the "
            "timed solves and a gate sample with the state saved"
        ),
        "already_held_bytes": held_bytes,
        "free_mib_before": now["free"],
        "used_mib_before": now["used"],
        "would_stay_free_bytes": free_after,
    }
    print(
        f"  memory ({label}): needs about {need / 2**20:.0f} MiB, {now['free']} MiB free, "
        f"{free_after / 2**30:.1f} GiB would stay free"
    )
    return record if free_after >= MIN_FREE_DEVICE_BYTES else None


# --------------------------------------------------------------------------
# One configuration on the GPU
# --------------------------------------------------------------------------


def save_raw(path: Path, **arrays: np.ndarray | None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    present: dict[str, Any] = {k: v for k, v in arrays.items() if v is not None}
    np.savez_compressed(path, **present)


def run_configuration(
    dev: Device,
    *,
    n_members: int,
    save_mode: str,
    sort_key_used: bool,
    batch: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    y_ref: np.ndarray,
    pre_attempts: dict[str, int],
    device_memory: dict[str, Any],
    rng: np.random.Generator,
    repeats: int,
    raw_dir: Path | None,
) -> tuple[dict[str, Any], str | None]:
    """Budget, chunk size, gate and timed solves of one configuration.

    Returns its manifest record and the hash of its outputs (``None`` when it
    was not run).
    """
    y0, params, shift, shift_index = batch
    order_name = "sorted" if sort_key_used else "cycled"
    label = f"n={n_members} {save_mode} {order_name}"
    sort_key = shift if sort_key_used else None
    order = scheduling.launch_order(sort_key, n_members)
    dev.begin_span()

    # 1. max_launch_steps from one launch of a 1024-member chunk bounded to 16 attempts.
    first = order[:CALIBRATION_MEMBERS]
    cal, _ = dev.solve(
        y0[first],
        params[first],
        save_mode=save_mode,
        chunk_size=CALIBRATION_MEMBERS,
        max_launch_steps=CALIBRATION_ATTEMPTS,
        max_steps=CALIBRATION_ATTEMPTS,
        calibration=True,
        label=f"calibration, {label}",
    )
    deepest = int((cal.n_accepted.astype(np.int64) + cal.n_rejected).max())
    if cal.launch_seconds.shape[0] != 1 or deepest != CALIBRATION_ATTEMPTS:
        sys.exit(
            f"CALIBRATION FAILED ({label}): expected one launch of {CALIBRATION_ATTEMPTS} "
            f"attempts, got {cal.launch_seconds.shape[0]} launches and at most {deepest} attempts"
        )
    t_cal = float(cal.launch_seconds[0])
    k = launch_budget(t_cal)
    budget: dict[str, Any] = {
        "calibration_members": int(first.shape[0]),
        "calibration_attempts": CALIBRATION_ATTEMPTS,
        "calibration_launch_s": t_cal,
        "max_launch_steps": k,
        "predicted_launch_s": None if k is None else k / CALIBRATION_ATTEMPTS * t_cal,
    }
    if k is None:
        print(f"  {label}: calibration launch {t_cal:.3f} s: not run on this GPU")
        reason = (
            f"the {CALIBRATION_MEMBERS}-member launch of {CALIBRATION_ATTEMPTS} attempts took "
            f"{t_cal:.3f} s, above the margin"
        )
        return not_run_record(
            n_members, save_mode, sort_key_used, reason, REASON_LAUNCH, launch_budget=budget
        ), None

    # 2. chunk_size by doubling; each size is measured on its heaviest chunk alone.
    attempts_launch = np.array([pre_attempts[shift_key(int(i))] for i in shift_index[order]])
    chunk_search: list[dict[str, Any]] = []

    def longest_launch(size: int) -> float:
        chunks = scheduling.split_chunks(order, size)
        probed = probe_chunks(attempts_launch, size, k)
        # The procedure's own prediction: the budget for the first size, then twice the last.
        predicted = (
            2.0 * chunk_search[-1]["longest_launch_s"]
            if chunk_search
            else budget["predicted_launch_s"]
        )
        longest, launches, members = 0.0, 0, 0
        for j in probed:
            idx = chunks[j]
            res, _ = dev.solve(
                y0[idx],
                params[idx],
                save_mode=save_mode,
                chunk_size=size,
                max_launch_steps=k,
                predicted_busy_s=predicted,
                label=f"probe of chunk_size {size}, {label}",
            )
            longest = max(longest, float(res.launch_seconds.max()))
            launches += int(res.launch_seconds.shape[0])
            members += int(idx.shape[0])
        chunk_search.append(
            {
                "chunk_size": size,
                "n_chunks": len(chunks),
                "probed_chunks": probed,
                "probed_members": members,
                "launches": launches,
                "longest_launch_s": longest,
            }
        )
        return longest

    chunk_size, _ = choose_chunk_size(n_members, longest_launch, limit_s=LAUNCH_LIMIT_S)
    probe_was_whole_batch = chunk_search[-1]["n_chunks"] == 1
    # Upper estimates of the kernel time of the solves to come, for the cool-down.
    chunk_launch_s = chunk_search[-1]["longest_launch_s"]
    whole_solve_s = chunk_search[-1]["n_chunks"] * chunk_launch_s

    # 3. The gate, with this configuration's launch settings.
    sample = np.sort(rng.choice(n_members, size=min(n_members, GATE_SAMPLE_MAX), replace=False))
    gated, _ = dev.solve(
        y0[sample],
        params[sample],
        save_mode=save_mode,
        sort_key=None if sort_key is None else sort_key[sample],
        chunk_size=chunk_size,
        max_launch_steps=k,
        save_state=True,
        predicted_busy_s=-(-sample.shape[0] // chunk_size) * chunk_launch_s,
        label=f"gate, {label}",
    )
    assert gated.y is not None
    gate_record = gate(
        gated.y, gated.status, shift_index[sample], y_ref, dev.rtol, dev.atol, f"cuda {label}"
    )
    gate_record["worst_member"] = int(sample[gate_record["worst_member"]])
    gate_record["n_members"] = n_members
    gate_record["sample"] = "all members" if sample.shape[0] == n_members else "seeded"
    gate_record["attempts_by_shift"] = attempts_by_shift(
        gated, shift_index[sample], f"gate, {label}"
    )

    # 4. One untimed solve, then the timed ones.
    def solve_whole(what: str) -> tuple[BatchResult, float]:
        return dev.solve(
            y0,
            params,
            save_mode=save_mode,
            sort_key=sort_key,
            chunk_size=chunk_size,
            max_launch_steps=k,
            predicted_busy_s=whole_solve_s,
            label=f"{what}, {label}",
        )

    reference_hash: str | None = None
    if probe_was_whole_batch:
        warmup = "the last chunk-size probe, which held the whole batch"
    else:
        warmup = "one untimed solve of the batch"
        reference_hash = outputs_sha256(solve_whole("warm-up")[0])
    runs: list[tuple[BatchResult, float]] = []
    for _ in range(repeats):
        res, total = solve_whole("timed solve")
        digest = outputs_sha256(res)
        if reference_hash is None:
            reference_hash = digest
        elif digest != reference_hash:
            sys.exit(f"RUN FAILED ({label}): cuda outputs changed between solves")
        runs.append((res, total))
    gpu = gpu_record(runs, shift_index, warmup, label)
    for split, around in zip(gpu["runs"], dev.temperatures.solves[-repeats:], strict=True):
        split.update({k: around[k] for k in ("celsius_before", "celsius_after", "waited_s")})
    gpu["cool_down"] = {
        "predicted_solve_s": whole_solve_s,
        "cool_to_c": dev.temperatures.threshold(whole_solve_s),
    }
    made_by = {"gate": gate_record["attempts_by_shift"], "timed": gpu["attempts_by_shift"]}
    for name, made in made_by.items():
        if made != pre_attempts:
            sys.exit(
                f"RUN FAILED ({label}): the {name} solve made {made} attempts by shift, "
                f"the first gate {pre_attempts}; results depend on the launch settings"
            )
    if raw_dir is not None:
        last = runs[-1][0]
        save_raw(
            raw_dir / f"cuda-n{n_members}-{save_mode}-{order_name}.npz",
            obs=last.obs, status=last.status, n_accepted=last.n_accepted,
            n_rejected=last.n_rejected, n_fev=last.n_fev, n_lu=last.n_lu, n_solve=last.n_solve,
            h_last=last.h_last,
        )  # fmt: skip
    record = configuration_record(
        n_members=n_members,
        save_mode=save_mode,
        sort_key_used=sort_key_used,
        inputs_hash=inputs_sha256(
            y0,
            params,
            dev.t_save.astype(y0.dtype),
            dev.obs_w,
            sort_key,
            dev.rtol,
            dev.atol,
            save_mode,
        ),
        device_memory=device_memory,
        budget=budget,
        chunk_search=chunk_search,
        chunk_size=chunk_size,
        gate_record=gate_record,
        gpu=gpu,
        device_work=dev.span(),
        temperature_c=None,
    )
    s = gpu["summary"]
    print(
        f"  {label}: K={k} chunk={chunk_size} chunks={gpu['n_chunks']} "
        f"launches={gpu['n_launches']}  kernel {s['kernel_s']['median'] * 1e3:.2f} ms "
        f"(longest launch {s['longest_launch_s']['max'] * 1e3:.2f} ms)  total "
        f"{s['total_s']['median'] * 1e3:.2f} ms  lanes {gpu['lane_utilisation']:.3f}  "
        f"gate {gate_record['worst_units']:.3g} units"
    )
    return record, gpu["outputs_sha256"]


# --------------------------------------------------------------------------
# CPU baselines (after the GPU work)
# --------------------------------------------------------------------------


def solve_cpu_backend(
    y0: np.ndarray,
    params: np.ndarray,
    t_save: np.ndarray,
    rtol: float,
    atol: float,
    precision: str,
    save_mode: str,
    obs_w: np.ndarray,
) -> tuple[BatchResult, float]:
    """The ``cpu`` backend over the given members; the state is saved so it can be gated."""
    t0 = time.perf_counter()
    res = omnitool.solve_batch(
        pa.D_PROBLEM,
        y0,
        params,
        t_span=(0.0, pa.D_T_END),
        t_save=t_save,
        rtol=rtol,
        atol=atol,
        precision=precision,
        backend="cpu",
        max_steps=MAX_STEPS,
        save_mode=save_mode,
        observables=obs_w,
        save_state=True,
    )
    return res, time.perf_counter() - t0


def solve_radau(
    y0: np.ndarray, params: np.ndarray, t_save: np.ndarray, rtol: float, atol: float
) -> tuple[np.ndarray, np.ndarray, dict[str, int], float]:
    """SciPy Radau with the analytic Jacobian, one ``solve_ivp`` call per member.

    Outputs on the save grid come from SciPy's own dense output
    (``t_eval``). Returns ``(y, success, counters, wall seconds)`` with ``y``
    ``(n, n_save, n_state)`` in float64; the timer spans the whole loop.
    """
    problem = pa.D_PROBLEM
    n = y0.shape[0]
    y = np.full((n, t_save.shape[0], problem.n_state), np.nan)
    success = np.zeros(n, dtype=bool)
    counters = {"nfev": 0, "njev": 0, "nlu": 0}
    t0 = time.perf_counter()
    for m in range(n):
        p = np.asarray(params[m], dtype=np.float64)

        def fun(t: float, state: np.ndarray, p: np.ndarray = p) -> np.ndarray:
            a, c = pa.affine_system(problem, t, p)
            return a @ state + c

        def jac(t: float, state: np.ndarray, p: np.ndarray = p) -> np.ndarray:
            return pa.affine_system(problem, t, p)[0]

        sol = solve_ivp(
            fun,
            (0.0, pa.D_T_END),
            np.asarray(y0[m], dtype=np.float64),
            method="Radau",
            t_eval=t_save,
            rtol=rtol,
            atol=atol,
            jac=jac,
        )
        success[m] = bool(sol.success)
        if sol.success:
            y[m] = sol.y.T
        counters["nfev"] += int(sol.nfev)
        counters["njev"] += int(sol.njev)
        counters["nlu"] += int(sol.nlu)
    return y, success, counters, time.perf_counter() - t0


def radau_sweep(
    t_save: np.ndarray, y_ref: np.ndarray, rtol: float, atol: float
) -> list[dict[str, Any]]:
    """Radau's achieved error on the five distinct members over the tolerance sweep.

    Errors are in the units of omnitool's run, ``rtol * ymax + atol`` with
    omnitool's ``rtol`` and ``atol``, so they compare directly with its gate.
    An entry with a failed member says how many failed and holds ``None`` for
    every figure that is not finite; it is never a matched tolerance.
    """
    y0_cases, params_cases = pa.batch(pa.D_CASES)
    index = np.arange(len(pa.D_CASES))
    sweep = []
    for radau_rtol in RADAU_SWEEP_RTOL:
        radau_atol = radau_rtol * atol / rtol
        y, success, counters, wall = solve_radau(
            y0_cases, params_cases, t_save, radau_rtol, radau_atol
        )
        acc = accuracy(y, index, y_ref, rtol, atol)
        failed = int((~success).sum())
        by_shift = {k: finite_or_none(v) for k, v in acc["units_by_shift"].items()}
        sweep.append(
            {
                "rtol": radau_rtol,
                "atol": radau_atol,
                "all_success": failed == 0,
                "members_failed": failed,
                "worst_units": finite_or_none(acc["worst_units"]),
                "units_by_shift": by_shift,
                "max_error": finite_or_none(acc["max_error"]),
                "wall_s_five_members": wall,
                **counters,
            }
        )
    return sweep


def cpu_speed_check(
    precision: str, rtol: float, atol: float, t_save: np.ndarray, obs_w: np.ndarray
) -> float:
    """Seconds the ``cpu`` backend takes for the five distinct members (clip): a fixed load."""
    y0, params, _, _ = build_batch(len(pa.D_SHIFTS), PRECISIONS[precision])
    best = math.inf
    for _ in range(3):
        _, wall = solve_cpu_backend(y0, params, t_save, rtol, atol, precision, "clip", obs_w)
        best = min(best, wall)
    return best


def run_cpu_baselines(
    *,
    precision: str,
    rtol: float,
    atol: float,
    t_save: np.ndarray,
    y_ref: np.ndarray,
    obs_w: np.ndarray,
    member_counts: list[int],
    targets: dict[str, float],
    targets_by_shift: dict[str, dict[str, float]],
    raw_dir: Path | None,
) -> dict[str, Any]:
    """Both CPU baselines, with the CPU's speed checked before and after them.

    The check is the best of three solves of the five distinct members on the
    ``cpu`` backend. A baseline is one timed run of single-threaded Python,
    so a change of the core it runs on changes its time: the two readings
    show whether that happened.
    """
    before = cpu_speed_check(precision, rtol, atol, t_save, obs_w)
    out = _run_cpu_baselines(
        precision=precision, rtol=rtol, atol=atol, t_save=t_save, y_ref=y_ref, obs_w=obs_w,
        member_counts=member_counts, targets=targets, targets_by_shift=targets_by_shift,
        raw_dir=raw_dir,
    )  # fmt: skip
    after = cpu_speed_check(precision, rtol, atol, t_save, obs_w)
    steady = 0.8 <= after / before <= 1.25
    out["cpu_speed_check"] = {
        "what": (
            "best of three solves of the five distinct members on the cpu backend (clip), "
            "before and after the baselines; steady when the two agree within 25 %"
        ),
        "before_s": before,
        "after_s": after,
        "after_over_before": after / before,
        "steady": steady,
    }
    print(
        f"  cpu speed check: {before:.3f} s before, {after:.3f} s after the baselines"
        + ("" if steady else "  NOT STEADY: the baselines did not all run at one speed")
    )
    return out


def _run_cpu_baselines(
    *,
    precision: str,
    rtol: float,
    atol: float,
    t_save: np.ndarray,
    y_ref: np.ndarray,
    obs_w: np.ndarray,
    member_counts: list[int],
    targets: dict[str, float],
    targets_by_shift: dict[str, dict[str, float]],
    raw_dir: Path | None,
) -> dict[str, Any]:
    """Both CPU baselines over the whole batch of ``n`` members, for every ``n`` given.

    ``targets`` maps a save mode to omnitool's achieved error on ``cuda`` in
    units, the accuracy SciPy Radau has to match for the run that enters a
    ratio; ``targets_by_shift`` holds the same error shift by shift, for the
    stricter match that is recorded as information.
    """
    dtype = PRECISIONS[precision]
    cpu_runs = []
    for n in member_counts:
        y0, params, _, shift_index = build_batch(n, dtype)
        for save_mode in SAVE_MODES:
            res, wall = solve_cpu_backend(
                y0, params, t_save, rtol, atol, precision, save_mode, obs_w
            )
            assert res.y is not None
            label = f"cpu backend n={n} {save_mode}"
            cpu_runs.append(
                {
                    "n_members": n,
                    "save_mode": save_mode,
                    "wall_s": wall,
                    "gate": gate(res.y, res.status, shift_index, y_ref, rtol, atol, label),
                    "attempts_by_shift": attempts_by_shift(res, shift_index, label),
                    "outputs_sha256": outputs_sha256(res),
                }
            )
            print(f"  {label}: {wall:.2f} s, {cpu_runs[-1]['gate']['worst_units']:.3g} units")
            if raw_dir is not None:
                save_raw(raw_dir / f"cpu-n{n}-{save_mode}.npz", y=res.y, obs=res.obs,
                         status=res.status, n_accepted=res.n_accepted,
                         n_rejected=res.n_rejected, n_fev=res.n_fev, n_lu=res.n_lu,
                         n_solve=res.n_solve, h_last=res.h_last)  # fmt: skip
    out: dict[str, Any] = {
        "cpu_backend": {
            "what": (
                "omnitool.solve_batch(backend='cpu'): the NumPy reference of Rodas5P, one "
                "member at a time in Python, at the same precision and tolerances; the state "
                "is saved so that the run is gated by T14; one timed run"
            ),
            "runs": cpu_runs,
        },
        "scipy_radau": None,
    }
    if precision != "fp64":
        return out

    sweep = radau_sweep(t_save, y_ref, rtol, atol)
    matched: dict[str, Any] = {}
    for save_mode in SAVE_MODES:
        entry = matched_tolerance(sweep, targets[save_mode])
        matched[save_mode] = {
            "omnitool_worst_units": targets[save_mode],
            "rtol": None if entry is None else entry["rtol"],
            "atol": None if entry is None else entry["atol"],
            "radau_worst_units": None if entry is None else entry["worst_units"],
        }
    matched_per_member: dict[str, Any] = {}
    for save_mode in SAVE_MODES:
        entry = matched_tolerance_per_member(sweep, targets_by_shift[save_mode])
        matched_per_member[save_mode] = {
            "omnitool_units_by_shift": targets_by_shift[save_mode],
            "rtol": None if entry is None else entry["rtol"],
            "atol": None if entry is None else entry["atol"],
            "radau_units_by_shift": None if entry is None else entry["units_by_shift"],
        }
    wanted = [*matched.values(), *matched_per_member.values()]
    radau_runs = []
    for radau_rtol in sorted({m["rtol"] for m in wanted if m["rtol"] is not None}, reverse=True):
        radau_atol = radau_rtol * atol / rtol
        for n in member_counts:
            y0, params, _, shift_index = build_batch(n, np.float64)
            y, success, counters, wall = solve_radau(y0, params, t_save, radau_rtol, radau_atol)
            if not success.all():
                sys.exit(f"RUN FAILED (SciPy Radau n={n}): {int((~success).sum())} members failed")
            radau_runs.append(
                {
                    "n_members": n,
                    "rtol": radau_rtol,
                    "atol": radau_atol,
                    "wall_s": wall,
                    "accuracy": accuracy(y, shift_index, y_ref, rtol, atol),
                    "outputs_sha256": phase0.sha256_arrays(y),
                    **counters,
                }
            )
            print(
                f"  SciPy Radau n={n} rtol={radau_rtol:g}: {wall:.2f} s, "
                f"{radau_runs[-1]['accuracy']['worst_units']:.3g} units"
            )
            if raw_dir is not None:
                save_raw(raw_dir / f"radau-n{n}-rtol{radau_rtol:g}.npz", y=y)
    out["scipy_radau"] = {
        "what": (
            "scipy.integrate.solve_ivp(method='Radau') with the analytic Jacobian A(t, p), "
            "one call per member in a Python loop, float64, outputs on the save grid from "
            "SciPy's dense output (t_eval); right-hand side and Jacobian are assembled from "
            "the same blocks in NumPy; one timed run"
        ),
        "matching_rule": (
            "the loosest tolerance of the sweep whose worst error over the five shifts, in "
            "units of omnitool's rtol * ymax + atol, is no larger than omnitool's on cuda in "
            "that save mode; atol = rtol * (omnitool's atol / rtol)"
        ),
        "per_member_rule": (
            "information only, no ratio is formed with it: the loosest tolerance of the "
            "sweep whose error is no larger than omnitool's for every one of the five shifts"
        ),
        "sweep": sweep,
        "matched": matched,
        "matched_per_member": matched_per_member,
        "runs": radau_runs,
    }
    return out


def attach_baselines(manifest: dict[str, Any], baselines: dict[str, Any], cap: int) -> None:
    """Give every configuration at or below the cap its baseline runs and the plain ratios.

    A baseline ran the whole batch of such a configuration, so a ratio is
    between runs of the same members. A configuration above the cap keeps
    ``cpu_baselines = None``: nothing is extrapolated to it.
    """
    radau = baselines["scipy_radau"]
    for cfg in manifest["configurations"]:
        if cfg["status"] != STATUS_RUN or not has_baseline(cfg["n_members"], cap):
            continue
        n, mode = cfg["n_members"], cfg["save_mode"]
        kernel = cfg["gpu"]["summary"]["kernel_s"]["median"]
        total = cfg["gpu"]["summary"]["total_s"]["median"]
        entry: dict[str, Any] = {
            "n_members": n,
            "ratio_rule": "CPU wall time over GPU time, both over the whole batch",
        }
        cpu = next(
            r
            for r in baselines["cpu_backend"]["runs"]
            if r["n_members"] == n and r["save_mode"] == mode
        )
        entry["cpu_backend"] = {
            "wall_s": cpu["wall_s"],
            "worst_units": cpu["gate"]["worst_units"],
            "omnitool_worst_units": cfg["gate"]["worst_units"],
            "ratio_wall_over_gpu_kernel": cpu["wall_s"] / kernel,
            "ratio_wall_over_gpu_total": cpu["wall_s"] / total,
        }
        entry["scipy_radau"] = None
        entry["scipy_radau_matched_per_member"] = None
        if radau is None:
            cfg["cpu_baselines"] = entry
            continue

        def radau_run(rtol: float, n: int = n, radau: dict[str, Any] = radau) -> dict[str, Any]:
            return next(r for r in radau["runs"] if r["n_members"] == n and r["rtol"] == rtol)

        if radau["matched"][mode]["rtol"] is not None:
            run = radau_run(radau["matched"][mode]["rtol"])
            entry["scipy_radau"] = {
                "rtol": run["rtol"],
                "atol": run["atol"],
                "wall_s": run["wall_s"],
                "worst_units": run["accuracy"]["worst_units"],
                "omnitool_worst_units": cfg["gate"]["worst_units"],
                "ratio_wall_over_gpu_kernel": run["wall_s"] / kernel,
                "ratio_wall_over_gpu_total": run["wall_s"] / total,
            }
        if radau["matched_per_member"][mode]["rtol"] is not None:
            run = radau_run(radau["matched_per_member"][mode]["rtol"])
            entry["scipy_radau_matched_per_member"] = {
                "note": "information only; no ratio is formed with it",
                "rtol": run["rtol"],
                "atol": run["atol"],
                "wall_s": run["wall_s"],
                "units_by_shift": run["accuracy"]["units_by_shift"],
                "omnitool_units_by_shift": cfg["gate"]["units_by_shift"],
            }
        cfg["cpu_baselines"] = entry


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    p.add_argument("--precision", choices=tuple(PRECISIONS), required=True)
    p.add_argument(
        "--sizes",
        type=lambda s: tuple(int(v) for v in s.split(",")),
        default=SIZES_DEFAULT,
        help="comma-separated n_members (default: %(default)s)",
    )
    p.add_argument(
        "--repeats",
        type=int,
        default=MAX_REPEATS,
        choices=range(1, MAX_REPEATS + 1),
        help="timed solves per configuration (default: %(default)s, the most allowed)",
    )
    p.add_argument(
        "--cpu-max-members",
        type=int,
        default=CPU_MAX_MEMBERS_DEFAULT,
        help="run the CPU baselines only for sizes up to this, over the whole batch "
        "(default: %(default)s)",
    )
    p.add_argument("--skip-cpu-baselines", action="store_true", help="GPU configurations only")
    p.add_argument("--seed", type=int, default=None, help="SeedSequence entropy (default: fresh)")
    p.add_argument("--out", default=None, help="results directory (default: by date)")
    p.add_argument("--force", action="store_true", help="overwrite an existing results directory")
    p.add_argument("--no-raw", action="store_true", help="do not save raw outputs under raw/")
    p.add_argument(
        "--reference-cache",
        default=None,
        help="an .npz to read D's reference from, or to write it to (default: recompute)",
    )
    p.add_argument(
        "--pause",
        type=float,
        default=1.0,
        help="seconds the GPU rests between configurations (default: %(default)s)",
    )
    p.add_argument(
        "--cpu-affinity",
        type=lambda s: int(s, 0),
        default=None,
        metavar="MASK",
        help="pin the process to these logical CPUs (bit i is CPU i, for example 0xffff), so "
        "that the single-threaded CPU baselines run on performance cores (default: unchanged)",
    )
    p.add_argument(
        "--solve-cool-to",
        type=int,
        default=None,
        metavar="CELSIUS",
        help="before every device solve, wait until the GPU is at or below this "
        "(default: no wait before a solve)",
    )
    p.add_argument(
        "--long-solve-cool-to",
        type=int,
        default=None,
        metavar="CELSIUS",
        help="the same before a solve predicted to keep the device busy for more than "
        "--long-solve-s seconds",
    )
    p.add_argument(
        "--long-solve-s",
        type=float,
        default=None,
        metavar="SECONDS",
        help="predicted kernel time above which --long-solve-cool-to applies",
    )
    p.add_argument(
        "--thermal-not-run",
        type=lambda s: tuple(int(v) for v in s.split(",")),
        default=(),
        metavar="SIZES",
        help="comma-separated sizes among --sizes whose configurations are recorded as not "
        "run on this GPU for a thermal reason; nothing of them is launched",
    )
    p.add_argument(
        "--thermal-note",
        default=None,
        metavar="TEXT",
        help="the reason recorded with --thermal-not-run, verbatim",
    )
    args = p.parse_args(argv)
    if (args.long_solve_cool_to is None) != (args.long_solve_s is None):
        p.error("--long-solve-cool-to and --long-solve-s go together")
    for name in ("solve_cool_to", "long_solve_cool_to"):
        value = getattr(args, name)
        if value is not None and not 0 < value <= MAX_TEMPERATURE_C:
            p.error(f"--{name.replace('_', '-')} must be above 0 and at most {MAX_TEMPERATURE_C}")
    if args.cpu_affinity is not None and args.cpu_affinity <= 0:
        p.error("--cpu-affinity must name at least one logical CPU")
    if args.thermal_not_run and not args.thermal_note:
        p.error("--thermal-not-run needs --thermal-note: the reason goes into the manifest")
    if any(n not in args.sizes for n in args.thermal_not_run):
        p.error("--thermal-not-run names a size that is not among --sizes")
    return args


def main(argv: list[str] | None = None) -> None:
    given = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(given)
    if any(n < CALIBRATION_MEMBERS for n in args.sizes):
        sys.exit(
            f"--sizes must be at least {CALIBRATION_MEMBERS}: the procedure calibrates on a "
            f"{CALIBRATION_MEMBERS}-member chunk"
        )
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(line_buffering=True)  # the log holds every line as soon as it is written
    affinity = cpu_affinity(args.cpu_affinity)
    precision: str = args.precision
    dtype = PRECISIONS[precision]
    rtol, atol = TOLERANCES[precision]
    seed_seq = np.random.SeedSequence(args.seed)
    rng = np.random.default_rng(seed_seq)

    today = dt.datetime.now(dt.UTC).date().isoformat()
    # --out and --reference-cache stay as typed in args, for the manifest's command line.
    out_dir = REPO / "benchmarks" / "results" / f"{today}-rodas5p-{precision}"
    if args.out is not None:
        out_dir = Path(args.out)
    cache = None if args.reference_cache is None else Path(args.reference_cache)
    if out_dir.exists():
        if not args.force:
            sys.exit(f"{out_dir} exists; pass --force to overwrite or --out for another directory")
        # A run that fails must not leave an earlier manifest beside its own raw files.
        (out_dir / "manifest.json").unlink(missing_ok=True)
        for stale in (out_dir / "raw").glob("*.npz"):
            stale.unlink()
    raw_dir = None if args.no_raw else out_dir / "raw"

    # GPU rule 1, before this process touches the device.
    require_only_user("at the start")
    user_checks = 1
    cooling = (args.solve_cool_to, args.long_solve_cool_to, args.long_solve_s)
    temperatures = TemperatureLog(*cooling)
    temperatures.read("before the run")
    memory_before = gpu_memory_mib()

    print(f"omnitool {omnitool.__version__}  {METHOD}  {precision}  rtol={rtol}  atol={atol}")
    env = phase0.environment()
    env["cpu_affinity"] = affinity
    print(f"GPU: {env['nvidia_smi']}  CuPy {env['cupy']}  NVRTC {env['nvrtc']}")
    print(
        f"CPU: {env['cpu_model']} ({env['cpu_threads']} threads), affinity {affinity['mask']} "
        f"({affinity['logical_cpus']} logical CPUs)"
    )

    case0 = pa.D_CASES[0]
    t_save = pa.save_grid(case0)
    y_ref, reference_info = reference_grid(t_save, cache)
    how = "read from the cache" if reference_info["read_from_cache"] else "computed"
    print(f"reference: {how}, sha256 {reference_info['sha256'][:16]}")
    obs_w = observable(dtype)

    first_memory = memory_check(CALIBRATION_MEMBERS, precision, "first launches")
    if first_memory is None:
        sys.exit("less than 4 GiB of device memory would stay free; nothing was launched")
    require_only_user("before the first launch")  # the reference took a while
    user_checks += 1
    dev = Device(precision, rtol, atol, t_save, obs_w, temperatures)
    print(f"compile: {dev.compile_s:.3f} s (NVRTC {env['nvrtc']}, {env['gpu_arch']})")

    # The first launch of the process: one launch of 1024 members stopped after 16
    # attempts, the smallest the procedure knows. It is read only as a safety check: the
    # first gate makes launches of this kind, and a launch cannot be stopped once
    # solve_batch has been called. Above the margin nothing further is launched.
    y0_first, params_first, _, index_first = build_batch(CALIBRATION_MEMBERS, dtype)
    halted: str | None = None
    pilot, _ = dev.solve(
        y0_first,
        params_first,
        save_mode=SAVE_MODES[0],
        chunk_size=CALIBRATION_MEMBERS,
        max_launch_steps=CALIBRATION_ATTEMPTS,
        max_steps=CALIBRATION_ATTEMPTS,
        calibration=True,
        label="first launch",
    )
    pilot_s = float(np.max(pilot.launch_seconds))
    if pilot_s > LAUNCH_LIMIT_S:
        halted = (
            f"the first {CALIBRATION_MEMBERS}-member launch of {CALIBRATION_ATTEMPTS} attempts "
            f"took {pilot_s:.3f} s, above the margin; nothing further was launched"
        )
        print(f"first launch {pilot_s:.3f} s: nothing is run on this GPU")
    pilot_record = {
        "what": (
            f"the first launch of the process: {CALIBRATION_MEMBERS} members stopped after "
            f"{CALIBRATION_ATTEMPTS} attempts; a safety check before the first gate, not a "
            "benchmark figure"
        ),
        "launch_s": pilot_s,
        "launches": int(pilot.launch_seconds.shape[0]),
    }

    # The first gate, before anything is timed for the benchmark: 1024 members, the state
    # saved, every launch bounded to the calibration's 16 attempts.
    pre_gate: dict[str, Any] = {}
    pre_attempts: dict[str, dict[str, int]] = {}
    if halted is not None:
        pre_gate = {"status": STATUS_NOT_RUN, "reason_kind": REASON_LAUNCH, "reason": halted}
    for save_mode in SAVE_MODES if halted is None else ():
        res, _ = dev.solve(
            y0_first,
            params_first,
            save_mode=save_mode,
            chunk_size=CALIBRATION_MEMBERS,
            max_launch_steps=CALIBRATION_ATTEMPTS,
            save_state=True,
            label=f"first gate, {save_mode}",
        )
        assert res.y is not None
        label = f"cuda first gate, {save_mode}"
        record = gate(res.y, res.status, index_first, y_ref, rtol, atol, label)
        pre_attempts[save_mode] = attempts_by_shift(res, index_first, label)
        record.update(
            n_members=CALIBRATION_MEMBERS,
            max_launch_steps=CALIBRATION_ATTEMPTS,
            chunk_size=CALIBRATION_MEMBERS,
            attempts_by_shift=pre_attempts[save_mode],
        )
        pre_gate[save_mode] = record
        print(
            f"first gate {save_mode}: {record['worst_units']:.4g} units "
            f"({100 * record['worst_fraction_of_bound']:.1f}% of the bound), attempts "
            f"{list(pre_attempts[save_mode].values())}"
        )

    manifest: dict[str, Any] = {
        "schema": SCHEMA,
        "script": "benchmarks/bench_rodas5p.py",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "command_line": command_line_record(given, args),
        "timestamp_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "omnitool_version": omnitool.__version__,
        "git": phase0.git_state(out_dir),
        "uv_lock_sha256": hashlib.sha256((REPO / "uv.lock").read_bytes()).hexdigest(),
        "environment": env,
        "problem": {
            "name": "D: 15-state stiff four-level ladder (tests/problems_affine.py, "
            "Phase 1 spec section 7)",
            "n_state": pa.D_PROBLEM.n_state,
            "n_params": pa.D_PROBLEM.n_params,
            "n_coeff": int(pa.D_PROBLEM.b.shape[0]),
            "shift_cycle": list(pa.D_SHIFTS),
            "shift_rule": "member m gets shift_cycle[m % 5]",
            "params_rule": "(-2000 s, 3250 s, 0, 3, 15, 5, 0.3)",
            "y0": "the steady state with the last coupling off, solved in float64 on the host",
            "t_span": [0.0, case0.t_end],
            "t_save": f"linspace(0, {case0.t_end:g}, {t_save.shape[0]})",
        },
        "method": METHOD,
        "precision": precision,
        "dtype": np.dtype(dtype).name,
        "rtol": rtol,
        "atol": atol,
        "max_steps": MAX_STEPS,
        "step_mode": "AUTO (hinit)",
        "observables": {
            "rule": "the first row of T22's W: default_rng(0).standard_normal((2, 15))[:1]",
            "n_obs": int(obs_w.shape[0]),
            "sha256": phase0.sha256_arrays(obs_w),
        },
        "save_state": False,
        "nvrtc_options": [*nvrtc.NVRTC_OPTIONS, f"-arch={env['gpu_arch']}"],
        "fma": "contraction allowed (-fmad=true)",
        "fast_math": False,
        "seed": {
            "entropy": int(seed_seq.entropy),  # type: ignore[arg-type]
            "use": "selects the members checked by each configuration's gate; inputs are "
            "deterministic",
        },
        "limits": limits_record(*cooling),
        "timing": timing_record(),
        "compile_s": dev.compile_s,
        "reference": reference_info,
        "pilot_launch": pilot_record,
        "pre_gate": pre_gate,
        "gpu_temperature_c": None,
        "device_memory": None,
        "gpu_work": None,
        "cpu_baselines": None,
        "configurations": [],
    }

    memory_samples = [{"when": "before the run", **memory_before}]
    hashes: dict[tuple[int, str], str] = {}
    for n_members in args.sizes:
        print(f"\n== n_members = {n_members}")
        if n_members in args.thermal_not_run:
            print(f"  not run on this GPU for a thermal reason: {args.thermal_note}")
            for save_mode in SAVE_MODES:
                for sort_key_used in (False, True):
                    manifest["configurations"].append(
                        not_run_record(
                            n_members, save_mode, sort_key_used, args.thermal_note, REASON_THERMAL
                        )
                    )
            continue
        temperatures.read(f"before n_members={n_members}")
        device_memory = memory_check(
            n_members, precision, f"n_members={n_members}", dev.held_bytes()
        )
        batch = build_batch(n_members, dtype)
        for save_mode in SAVE_MODES:
            for sort_key_used in (False, True):
                if halted is not None:
                    cfg = not_run_record(
                        n_members, save_mode, sort_key_used, halted, REASON_LAUNCH
                    )
                    manifest["configurations"].append(cfg)
                    continue
                if device_memory is None:
                    reason = "less than 4 GiB of device memory would stay free"
                    cfg = not_run_record(
                        n_members, save_mode, sort_key_used, reason, REASON_MEMORY
                    )
                    manifest["configurations"].append(cfg)
                    continue
                order_name = "sorted" if sort_key_used else "cycled"
                require_only_user(f"before n={n_members} {save_mode} {order_name}")
                user_checks += 1
                temperatures.cool_down(f"before n={n_members} {save_mode} {order_name}")
                cfg, digest = run_configuration(
                    dev,
                    n_members=n_members,
                    save_mode=save_mode,
                    sort_key_used=sort_key_used,
                    batch=batch,
                    y_ref=y_ref,
                    pre_attempts=pre_attempts[save_mode],
                    device_memory=device_memory,
                    rng=rng,
                    repeats=args.repeats,
                    raw_dir=raw_dir,
                )
                if digest is not None:
                    # Results are bitwise independent of sort_key (T16).
                    if hashes.setdefault((n_members, save_mode), digest) != digest:
                        sys.exit(
                            f"RUN FAILED (n={n_members} {save_mode}): outputs differ with and "
                            "without sort_key"
                        )
                    cfg["gpu_temperature_c"] = temperatures.read(
                        f"after n={n_members} {save_mode} {order_name}"
                    )
                else:
                    # A launch above the limit: stop all GPU work (the GPU rules).
                    halted = (
                        "an earlier calibration launch exceeded the margin; nothing "
                        "further was launched"
                    )
                manifest["configurations"].append(cfg)
                time.sleep(args.pause)
        memory_samples.append(
            {
                "when": f"after n_members={n_members}",
                **gpu_memory_mib(),
                "cupy_pool_bytes": dev.pool_bytes(),
            }
        )
    temperatures.read(AFTER_GPU_WORK)
    used = [s["used"] for s in memory_samples]
    manifest["device_memory"] = {
        "what": (
            "nvidia-smi memory of the whole device, other applications included. Above "
            "the starting level it is this process's CUDA context, the driver's "
            "thread-local reservation and the CuPy pool, which keeps its blocks, so a "
            "reading after a size is the process's high-water mark so far"
        ),
        "driver_reservation_mib_expected": DRIVER_RESERVATION_MIB[precision],
        "first_check": first_memory,
        "samples": memory_samples,
        "peak_used_mib_above_start": max(used) - used[0],
        "least_free_mib": min(s["free"] for s in memory_samples),
    }
    manifest["gpu_work"] = {
        "what": "every device solve of the run, the first launch and the first gates included",
        "solves": dev.n_solves,
        "launches": dev.n_launches,
        "longest_launch_s": dev.longest_launch_s,
        "one_user_checks": user_checks,
        "one_user_checks_note": (
            "the script exits at the first check that finds another Python process on the "
            "device, so a manifest exists only when none of the checks found one"
        ),
    }

    cap = args.cpu_max_members
    ran = [c for c in manifest["configurations"] if c["status"] == STATUS_RUN]
    counts = sorted({c["n_members"] for c in ran if has_baseline(c["n_members"], cap)})
    if args.skip_cpu_baselines:
        manifest["cpu_baselines"] = {"skipped": "--skip-cpu-baselines"}
    elif not counts:
        manifest["cpu_baselines"] = {"skipped": f"no size at or below cap_members = {cap} ran"}
    else:
        print("\n== CPU baselines")
        baselines = run_cpu_baselines(
            precision=precision, rtol=rtol, atol=atol, t_save=t_save, y_ref=y_ref, obs_w=obs_w,
            member_counts=counts,
            targets={mode: pre_gate[mode]["worst_units"] for mode in SAVE_MODES},
            targets_by_shift={mode: pre_gate[mode]["units_by_shift"] for mode in SAVE_MODES},
            raw_dir=raw_dir,
        )  # fmt: skip
        baselines["cap_members"] = cap
        baselines["cpu_affinity"] = affinity
        baselines["cap_rule"] = (
            "the baselines run only for sizes up to cap_members, over the whole batch; a "
            "larger size has no baseline and no ratio, and nothing is extrapolated to it"
        )
        manifest["cpu_baselines"] = baselines
        attach_baselines(manifest, baselines, cap)

    temperatures.read("after the run")
    manifest["gpu_temperature_c"] = temperatures.record()
    lacking = missing_keys(manifest)
    if lacking:
        sys.exit(f"the manifest lacks {lacking}; nothing was written")
    not_finite = non_finite_keys(manifest)
    if not_finite:
        sys.exit(
            f"the manifest holds numbers that are not finite at {not_finite}; nothing was written"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    text = json.dumps(manifest, indent=2, allow_nan=False) + "\n"
    manifest_path.write_text(text, encoding="utf-8", newline="\n")  # the repository is LF
    print(
        f"\nGPU work: {dev.n_solves} solves, {dev.n_launches} launches, longest "
        f"{dev.longest_launch_s * 1e3:.1f} ms; temperature "
        f"{manifest['gpu_temperature_c']['before']} C before, "
        f"{manifest['gpu_temperature_c']['after_gpu_work']} C after the GPU work "
        f"(max {manifest['gpu_temperature_c']['max']} C)"
    )
    print(f"wrote {manifest_path}")


if __name__ == "__main__":
    main()
