"""The pure functions of ``benchmarks/bench_rodas5p.py`` (Phase 1 spec §10); no device.

The launch budget from a timing, the chunk doubling rule on synthetic launch
times, the choice of the chunk a size is measured on, the device-memory
estimate, the gate, and the keys of the manifest's records. ``main`` itself
runs over stand-ins for the device and for ``nvidia-smi``: these tests import
no CuPy and start no process. The script is loaded from its file:
``benchmarks/`` is not a package.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import itertools
import json
import math
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import batches_rodas5p as br
import omnitool
import problems_affine as pa
from omnitool import Status, scheduling


def _load_script() -> Any:
    path = Path(__file__).resolve().parents[1] / "benchmarks" / "bench_rodas5p.py"
    spec = importlib.util.spec_from_file_location("bench_rodas5p", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["bench_rodas5p"] = module
    spec.loader.exec_module(module)
    return module


bench = _load_script()

SPEC_ATTEMPTS = (113, 404, 271, 72, 43)
"""Spec T16(d): FP64 attempts of problem D by shift."""


# --------------------------------------------------------------------------
# max_launch_steps from the calibration launch
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("launch_s", "expected"),
    [
        (5e-3, 512),  # 512 / 16 * 5 ms = 0.16 s; 1024 would predict 0.32 s
        (0.0078125, 256),  # 512 would predict exactly 0.25 s, which is not under it
        (0.0078, 512),
        (3e-4, 8192),
        (0.25, 8),
        (0.75, 4),  # a launch equal to the limit does not exceed it
        (0.7500001, None),  # above the 0.75 s margin: not run on this GPU
        (2.0, None),
    ],
)
def test_launch_budget_from_a_timing(launch_s: float, expected: int | None) -> None:
    assert bench.launch_budget(launch_s) == expected


def test_launch_budget_is_the_largest_power_of_two_under_the_budget() -> None:
    for launch_s in np.geomspace(1e-5, 0.75, 200):
        k = bench.launch_budget(float(launch_s))
        assert k is not None
        assert k & (k - 1) == 0, "not a power of two"
        assert k / 16 * launch_s < bench.LAUNCH_BUDGET_S
        assert 2 * k / 16 * launch_s >= bench.LAUNCH_BUDGET_S


def test_launch_budget_is_capped_and_refuses_what_is_not_a_time() -> None:
    assert bench.launch_budget(1e-15) == bench.MAX_LAUNCH_STEPS_CAP
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="positive and finite"):
            bench.launch_budget(bad)


def test_launch_budget_without_room_for_one_attempt() -> None:
    # Only reachable with a limit above the default: 16 attempts in 5 s is 0.31 s each.
    assert bench.launch_budget(5.0, limit_s=10.0) is None


# --------------------------------------------------------------------------
# chunk_size by doubling
# --------------------------------------------------------------------------


def _recording(model):
    calls: list[int] = []

    def longest_launch(size: int) -> float:
        calls.append(size)
        return model(size)

    return longest_launch, calls


def test_the_limits_are_those_of_spec_section_10() -> None:
    # Every launch under 0.75 s: the limit of the doubling rule and the stop line.
    assert bench.LAUNCH_LIMIT_S == 0.75
    assert bench.LAUNCH_BUDGET_S == 0.25
    assert (bench.CALIBRATION_MEMBERS, bench.CALIBRATION_ATTEMPTS) == (1024, 16)


def test_chunk_doubling_on_linear_launch_times() -> None:
    probe, calls = _recording(lambda size: size * 1e-4)
    size, history = bench.choose_chunk_size(262144, probe)
    # 1024: 0.10 s, 2048: 0.20 s, 4096: 0.41 s; twice 0.41 s is not below 0.75 s.
    assert size == 4096
    assert calls == [1024, 2048, 4096]
    assert history == [(1024, 0.1024), (2048, 0.2048), (4096, 0.4096)]
    # The limit is a parameter of the rule: with 0.4 s, twice 0.20 s is not below it.
    probe, calls = _recording(lambda size: size * 1e-4)
    size, history = bench.choose_chunk_size(262144, probe, limit_s=0.4)
    assert size == 2048
    assert calls == [1024, 2048]
    assert history == [(1024, 0.1024), (2048, 0.2048)]


def test_chunk_doubling_stops_at_the_whole_batch() -> None:
    probe, calls = _recording(lambda size: 0.1)
    assert bench.choose_chunk_size(16384, probe)[0] == 16384
    assert calls == [1024, 2048, 4096, 8192, 16384]
    probe, calls = _recording(lambda size: 0.1)
    assert bench.choose_chunk_size(1024, probe)[0] == 1024
    assert calls == [1024]
    probe, calls = _recording(lambda size: 0.1)
    assert bench.choose_chunk_size(5000, probe)[0] == 8192  # the first size holding 5000
    assert calls == [1024, 2048, 4096, 8192]


def test_chunk_doubling_needs_twice_the_launch_strictly_below_the_limit() -> None:
    probe, calls = _recording(lambda size: 0.375)
    assert bench.choose_chunk_size(262144, probe)[0] == 1024
    assert calls == [1024]
    probe, calls = _recording(lambda size: 0.3749 if size == 1024 else 0.7)
    assert bench.choose_chunk_size(262144, probe)[0] == 2048
    assert calls == [1024, 2048]


def test_chunk_doubling_never_launches_a_size_predicted_over_the_limit() -> None:
    # Flat while latency-bound, then linear: the shape measured on a device.
    def model(size: int) -> float:
        return max(0.12, size * 2.2e-5)

    probe, _ = _recording(model)
    size, history = bench.choose_chunk_size(262144, probe)
    assert size == 32768  # 0.72 s: the size the rule ends on can launch for almost the limit
    for (_, before), (_, after) in itertools.pairwise(history):
        assert 2.0 * before < bench.LAUNCH_LIMIT_S  # the prediction that allowed the launch
        assert after < bench.LAUNCH_LIMIT_S  # holds whenever a launch at most doubles


# --------------------------------------------------------------------------
# The chunk a size is measured on
# --------------------------------------------------------------------------


def test_chunk_loads_are_warp_padded_first_launch_attempts() -> None:
    depth, load = bench.chunk_loads(np.array([1] * 32 + [3] * 32), 64, 1000)
    assert depth.tolist() == [3]
    assert load.tolist() == [32 + 96]
    depth, load = bench.chunk_loads(np.array([1, 3] * 32), 64, 1000)
    assert load.tolist() == [192]  # every warp waits for a member of 3
    depth, load = bench.chunk_loads(np.ones(33, dtype=np.int32), 64, 1000)
    assert load.tolist() == [64]  # the last warp is padded
    depth, load = bench.chunk_loads(np.array([400] * 64), 32, 256)
    assert depth.tolist() == [256, 256]  # a launch makes at most max_launch_steps
    assert load.tolist() == [32 * 256, 32 * 256]


def test_probe_chunk_of_the_cycled_and_the_sorted_batch() -> None:
    n = 10240
    cycled = np.array(SPEC_ATTEMPTS)[np.arange(n) % 5]
    assert bench.probe_chunks(cycled, 1024, 512) == [0]  # every chunk is alike: the first
    ordered = np.sort(np.arange(n) % 5, kind="stable")
    by_shift = np.array(SPEC_ATTEMPTS)[ordered]  # 2048 members of each shift in turn
    assert bench.probe_chunks(by_shift, 1024, 512) == [2]  # the first chunk of 404 attempts
    assert bench.probe_chunks(by_shift, 4096, 512) == [0]  # 113 and 404 against 271, 72, 43
    assert bench.probe_chunks(by_shift, 16384, 512) == [0]  # one chunk
    # Bounded to 256 attempts the chunks of 404 and of 271 tie; the first is taken.
    assert bench.probe_chunks(by_shift, 1024, 256) == [2]
    assert bench.probe_chunks(np.array([], dtype=np.int64), 1024, 512) == []


def test_probe_chunks_returns_both_when_depth_and_load_disagree() -> None:
    one_deep = [400] + [10] * 63  # the deepest lane
    all_moderate = [300] * 64  # the most warp-padded work
    assert bench.probe_chunks(np.array(one_deep + all_moderate), 64, 1000) == [0, 1]


# --------------------------------------------------------------------------
# Device memory, baseline members, matched tolerance
# --------------------------------------------------------------------------


def test_chunk_device_bytes_counts_the_arrays_of_a_chunk() -> None:
    shape = {"n_state": 15, "n_params": 7, "n_save": 41, "n_obs": 1, "itemsize": 8}
    # y, params and five reals per member, the save times, a placeholder for the
    # unsaved state, the observables; eight int32 per member.
    reals = 1024 * (15 + 7 + 5) + 41 + 1 + 41 * 1 * 1024
    assert bench.chunk_device_bytes(1024, save_state=False, **shape) == reals * 8 + 32 * 1024
    with_state = reals - 1 + 41 * 15 * 1024
    assert bench.chunk_device_bytes(1024, save_state=True, **shape) == with_state * 8 + 32 * 1024
    half = dict(shape, itemsize=4)
    assert bench.chunk_device_bytes(1024, save_state=False, **half) == reals * 4 + 32 * 1024


def test_device_bytes_needed_is_the_reservation_plus_a_batch_and_a_gate_sample() -> None:
    for precision, reserved in (("fp64", 840), ("fp32", 120)):
        small = bench.device_bytes_needed(1024, precision)
        large = bench.device_bytes_needed(262144, precision)
        assert small > reserved * 2**20
        assert large > small
        assert large < reserved * 2**20 + 2**28  # the arrays are small beside the reservation


def test_would_stay_free_does_not_need_twice_what_the_process_holds() -> None:
    mib = 2**20
    # Before the first launch nothing is held: the whole estimate comes off.
    assert bench.would_stay_free(6000 * mib, 846 * mib, 0) == 5154 * mib
    # After it the reservation is already out of the free reading; only the rest is needed.
    assert bench.would_stay_free(4800 * mib, 1000 * mib, 843 * mib) == 4643 * mib
    assert bench.would_stay_free(4800 * mib, 846 * mib, 900 * mib) == 4800 * mib
    # 4 GiB must stay free: this case passes only because the held part is not counted twice.
    assert bench.would_stay_free(4800 * mib, 846 * mib, 843 * mib) >= bench.MIN_FREE_DEVICE_BYTES
    assert 4800 * mib - 846 * mib < bench.MIN_FREE_DEVICE_BYTES


def test_baselines_run_only_for_sizes_up_to_the_cap() -> None:
    assert bench.CPU_MAX_MEMBERS_DEFAULT == 1024
    assert bench.has_baseline(1024, 1024)
    assert not bench.has_baseline(16384, 1024)
    assert not bench.has_baseline(262144, 1024)


def test_matched_tolerance_is_the_loosest_that_reaches_the_target() -> None:
    sweep = [
        {"rtol": 1e-5, "all_success": True, "worst_units": 732.0},
        {"rtol": 1e-6, "all_success": True, "worst_units": 80.2},
        {"rtol": 3e-7, "all_success": False, "worst_units": 10.0},  # a member failed
        {"rtol": 1e-7, "all_success": True, "worst_units": 33.1},
        {"rtol": 3e-8, "all_success": True, "worst_units": 9.4},
    ]
    assert bench.matched_tolerance(sweep, 57.6)["rtol"] == 1e-7
    assert bench.matched_tolerance(sweep, 33.1)["rtol"] == 1e-7  # no larger than
    assert bench.matched_tolerance(sweep, 800.0)["rtol"] == 1e-5
    assert bench.matched_tolerance(sweep, 5.0) is None


def test_matched_tolerance_per_member_needs_every_shift() -> None:
    sweep = [
        {"rtol": 1e-7, "all_success": True, "units_by_shift": {"0": 0.14, "0.4": 33.1}},
        {"rtol": 3e-8, "all_success": False, "units_by_shift": {"0": 0.01, "0.4": 1.0}},
        {"rtol": 1e-8, "all_success": True, "units_by_shift": {"0": 0.04, "0.4": 9.4}},
    ]
    # The worst shift is matched at 1e-7, but shift 0 is not: 0.14 against 0.06.
    target = {"0": 0.06, "0.4": 57.6}
    assert bench.matched_tolerance_per_member(sweep, target)["rtol"] == 1e-8
    assert bench.matched_tolerance_per_member(sweep, {"0": 0.14, "0.4": 33.1})["rtol"] == 1e-7
    assert bench.matched_tolerance_per_member(sweep, {"0": 0.03, "0.4": 57.6}) is None


def test_attach_baselines_gives_ratios_only_where_a_baseline_ran() -> None:
    def configuration(n: int) -> dict[str, Any]:
        summary = {"kernel_s": {"median": 0.125}, "total_s": {"median": 0.25}}
        return {
            "status": bench.STATUS_RUN,
            "n_members": n,
            "save_mode": "clip",
            "gpu": {"summary": summary},
            "gate": {"worst_units": 57.6, "units_by_shift": {"0": 0.06}},
            "cpu_baselines": None,
        }

    manifest = {
        "configurations": [
            configuration(1024),
            configuration(16384),
            bench.not_run_record(262144, "clip", False, "reason", bench.REASON_THERMAL),
        ]
    }
    radau_run = {"n_members": 1024, "atol": 1e-9, "accuracy": {"worst_units": 33.1}}
    baselines = {
        "cpu_backend": {
            "runs": [
                {"n_members": 1024, "save_mode": "dense", "wall_s": 1.0, "gate": {}},
                {
                    "n_members": 1024,
                    "save_mode": "clip",
                    "wall_s": 37.5,
                    "gate": {"worst_units": 57.6},
                },
            ]
        },
        "scipy_radau": {
            "matched": {"clip": {"rtol": 1e-7}},
            "matched_per_member": {"clip": {"rtol": 3e-8}},
            "runs": [
                {**radau_run, "rtol": 1e-7, "wall_s": 50.0},
                {
                    "n_members": 1024,
                    "rtol": 3e-8,
                    "atol": 3e-10,
                    "wall_s": 90.0,
                    "accuracy": {"units_by_shift": {"0": 0.04}},
                },
            ],
        },
    }
    bench.attach_baselines(manifest, baselines, 1024)
    small, large, not_run = manifest["configurations"]
    assert small["cpu_baselines"]["cpu_backend"]["ratio_wall_over_gpu_kernel"] == 300.0
    assert small["cpu_baselines"]["cpu_backend"]["ratio_wall_over_gpu_total"] == 150.0
    radau = small["cpu_baselines"]["scipy_radau"]
    assert (radau["rtol"], radau["wall_s"], radau["worst_units"]) == (1e-7, 50.0, 33.1)
    assert radau["omnitool_worst_units"] == 57.6
    assert radau["ratio_wall_over_gpu_kernel"] == 400.0
    per_member = small["cpu_baselines"]["scipy_radau_matched_per_member"]
    assert (per_member["rtol"], per_member["wall_s"]) == (3e-8, 90.0)
    assert not any("ratio" in key for key in per_member)  # information only
    assert large["cpu_baselines"] is None  # above the cap: nothing is extrapolated
    assert "cpu_baselines" not in not_run


# --------------------------------------------------------------------------
# The batch and the gate
# --------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_build_batch_is_problem_d_with_the_shifts_cycled(dtype: type[np.floating]) -> None:
    y0, params, shift, shift_index = bench.build_batch(37, dtype)
    same = br.d_batch(dtype, 37, perturb=False)
    assert y0.dtype == dtype
    assert params.dtype == dtype
    assert np.array_equal(y0, same.y0)
    assert np.array_equal(params, same.params)
    assert np.array_equal(shift, same.shift)
    assert np.array_equal(shift_index, np.arange(37) % 5)
    w = bench.observable(dtype)
    assert w.shape == (1, pa.D_PROBLEM.n_state)
    assert np.array_equal(w[0], br.observables(pa.D_PROBLEM.n_state, dtype)[0])


def _synthetic_reference() -> np.ndarray:
    rng = np.random.default_rng(5)
    scale = np.array([1.6e-1, 7.4e-3, 1.9e-3, 7.5e-4, 3.7e-4])  # spec §7's magnitudes
    return rng.uniform(-1.0, 1.0, (5, 41, 15)) * scale[:, None, None]


def test_gate_measures_the_error_in_t14_units() -> None:
    rtol, atol = 1e-7, 1e-9
    y_ref = _synthetic_reference()
    shift_index = np.arange(12) % 5
    unit = rtol * np.max(np.abs(y_ref), axis=(1, 2)) + atol
    y = y_ref[shift_index].copy()
    y[3, 7, 2] += 50.0 * unit[3]
    y[6, 0, 0] -= 20.0 * unit[1]
    status = np.zeros(12, dtype=np.int32)
    record = bench.gate(y, status, shift_index, y_ref, rtol, atol, "test")
    assert record["worst_units"] == pytest.approx(50.0, rel=1e-6)
    assert record["worst_fraction_of_bound"] == pytest.approx(0.25, rel=1e-6)
    assert record["worst_member"] == 3
    assert record["worst_shift"] == 1.0
    assert record["n_checked"] == 12
    assert record["units_by_shift"]["0.1"] == pytest.approx(20.0, rel=1e-6)
    assert record["units_by_shift"]["2"] == 0.0
    assert set(record["units_by_shift"]) == {"0", "0.1", "0.4", "1", "2"}
    json.dumps(record)


def test_gate_refuses_an_error_above_200_units_a_failed_member_and_an_unwritten_row() -> None:
    rtol, atol = 1e-4, 1e-6
    y_ref = _synthetic_reference()
    shift_index = np.arange(10) % 5
    unit = rtol * np.max(np.abs(y_ref), axis=(1, 2)) + atol
    success = np.zeros(10, dtype=np.int32)

    at_the_bound = y_ref[shift_index].copy()
    at_the_bound[4, 40, 14] += 199.9 * unit[4]
    assert bench.gate(at_the_bound, success, shift_index, y_ref, rtol, atol, "t")["worst_units"]

    beyond = y_ref[shift_index].copy()
    beyond[4, 40, 14] += 201.0 * unit[4]
    with pytest.raises(SystemExit, match="GATE FAILED"):
        bench.gate(beyond, success, shift_index, y_ref, rtol, atol, "t")

    failed = success.copy()
    failed[2] = int(Status.MAX_STEPS)
    with pytest.raises(SystemExit, match=r"1 of 10 members not SUCCESS: \['MAX_STEPS'\]"):
        bench.gate(y_ref[shift_index], failed, shift_index, y_ref, rtol, atol, "t")

    unwritten = y_ref[shift_index].copy()
    unwritten[9, 30:, :] = np.nan
    with pytest.raises(SystemExit, match="GATE FAILED"):
        bench.gate(unwritten, success, shift_index, y_ref, rtol, atol, "t")


# --------------------------------------------------------------------------
# The manifest's records, from a solve on the cpu backend
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def cpu_result() -> tuple[omnitool.BatchResult, np.ndarray]:
    """Ten members of problem D at FP32 on ``cpu``, as the timed call makes it."""
    y0, params, shift, shift_index = bench.build_batch(10, np.float32)
    res = omnitool.solve_batch(
        pa.D_PROBLEM,
        y0,
        params,
        t_span=(0.0, pa.D_T_END),
        t_save=pa.save_grid(pa.D_CASES[0]),
        rtol=1e-4,
        atol=1e-6,
        precision="fp32",
        backend="cpu",
        sort_key=shift,
        chunk_size=32,
        max_launch_steps=512,
        observables=bench.observable(np.float32),
        save_state=False,
    )
    return res, shift_index


def _configuration(res: omnitool.BatchResult, shift_index: np.ndarray) -> dict[str, Any]:
    gpu = bench.gpu_record([(res, 1.0), (res, 1.5)], shift_index, "one untimed solve", "test")
    return bench.configuration_record(
        n_members=10,
        save_mode="clip",
        sort_key_used=True,
        inputs_hash="0" * 64,
        device_memory={"estimated_bytes": 1},
        budget={"calibration_launch_s": 5e-3, "max_launch_steps": 512},
        chunk_search=[{"chunk_size": 1024, "longest_launch_s": 0.1}],
        chunk_size=1024,
        gate_record={"worst_units": 5.2, "max_error": 1e-6, "n_checked": 10},
        gpu=gpu,
        device_work={"solves": 9, "launches": 9, "longest_launch_s": 0.1},
        temperature_c=50,
    )


def test_timing_split_adds_up(cpu_result: tuple[omnitool.BatchResult, np.ndarray]) -> None:
    res, _ = cpu_result
    split = bench.timing_split(res, 2.0)
    assert split["total_s"] == 2.0
    assert split["kernel_s"] == pytest.approx(float(res.launch_seconds.sum()))
    assert split["longest_launch_s"] == float(res.launch_seconds.max())
    parts = split["kernel_s"] + split["between_launches_s"] + split["outside_chunks_s"]
    assert parts == pytest.approx(2.0)
    assert split["not_kernel_s"] == pytest.approx(2.0 - split["kernel_s"])


def test_configuration_record_has_the_keys_of_spec_section_10(
    cpu_result: tuple[omnitool.BatchResult, np.ndarray],
) -> None:
    res, shift_index = cpu_result
    cfg = _configuration(res, shift_index)
    assert set(bench.CONFIGURATION_KEYS) <= set(cfg)
    # Spec §10: the method, the save mode, whether a sort key was used,
    # lane_utilisation, the totals of n_lu and n_solve, max_launch_steps,
    # chunk_size, the numbers of chunks and launches, the longest and the
    # total launch time; and the gate's achieved accuracy.
    section_10 = {
        "method", "save_mode", "sort_key_used", "lane_utilisation", "n_lu_total",
        "n_solve_total", "max_launch_steps", "chunk_size", "n_chunks", "n_launches",
        "longest_launch_s", "total_launch_s", "gate",
    }  # fmt: skip
    assert section_10 <= set(bench.CONFIGURATION_KEYS)
    attempts = res.n_accepted.astype(np.int64) + res.n_rejected
    assert cfg["method"] == "rodas5p"
    assert cfg["status"] == bench.STATUS_RUN
    assert cfg["sort_key_used"] is True
    assert cfg["max_launch_steps"] == 512
    assert cfg["n_lu_total"] == int(attempts.sum())
    assert cfg["n_solve_total"] == 8 * int(attempts.sum())
    assert cfg["lane_utilisation"] == res.lane_utilisation
    assert cfg["n_chunks"] == 1
    assert cfg["n_launches"] == 1
    assert cfg["longest_launch_s"] == float(res.launch_seconds.max())
    assert cfg["total_launch_s"] == pytest.approx(float(res.launch_seconds.sum()))
    gpu = cfg["gpu"]
    assert gpu["repeats"] == 2
    assert gpu["summary"]["total_s"] == {"median": 1.25, "min": 1.0, "max": 1.5}
    assert {"kernel_s", "between_launches_s", "outside_chunks_s", "not_kernel_s"} <= set(
        gpu["summary"]
    )
    assert gpu["outputs_sha256"] == bench.outputs_sha256(res)
    assert set(gpu["attempts_by_shift"]) == {"0", "0.1", "0.4", "1", "2"}
    json.dumps(cfg)  # every value is plain JSON


def test_missing_keys_checks_the_manifest_and_every_configuration(
    cpu_result: tuple[omnitool.BatchResult, np.ndarray],
) -> None:
    res, shift_index = cpu_result
    # Phase 0 spec §9 and AGENTS.md: commit and dirty flag (git), the lock file's
    # hash, the environment with nvidia-smi, precision, FMA flag, seed, the
    # timing split, compile time; this script's additions.
    phase_0 = {
        "git", "uv_lock_sha256", "environment", "precision", "fma", "fast_math",
        "nvrtc_options", "seed", "timing", "compile_s", "rtol", "atol",
    }  # fmt: skip
    assert phase_0 <= set(bench.MANIFEST_KEYS)
    ours = {"method", "gpu_temperature_c", "cpu_baselines", "limits", "gpu_work", "pre_gate"}
    assert ours <= set(bench.MANIFEST_KEYS)
    # AGENTS.md: the nvidia-smi query, driver and CUDA versions, CPU model and threads.
    assert {
        "nvidia_smi",
        "cuda_runtime",
        "cuda_driver",
        "nvrtc",
        "cpu_model",
        "cpu_threads",
    } <= set(bench.NESTED_KEYS["environment"])
    assert set(bench.NESTED_KEYS["git"]) == {"commit", "dirty"}
    assert {"before", "after"} <= set(bench.NESTED_KEYS["gpu_temperature_c"])

    not_run = bench.not_run_record(
        1024, "dense", False, "the calibration launch took 0.8 s", bench.REASON_LAUNCH
    )
    assert not_run["status"] == bench.STATUS_NOT_RUN
    assert not_run["reason_kind"] == "launch time"
    # A thermal reason is a kind of its own, distinct from the launch time and the memory.
    kinds = {bench.REASON_LAUNCH, bench.REASON_MEMORY, bench.REASON_THERMAL}
    assert kinds == {"launch time", "device memory", "thermal"}
    assert "reason_kind" in bench.NOT_RUN_KEYS
    manifest: dict[str, Any] = dict.fromkeys(bench.MANIFEST_KEYS, "stated")
    for key, inner in bench.NESTED_KEYS.items():
        manifest[key] = dict.fromkeys(inner, "stated")
    manifest["save_state"] = False  # a value that is false is not a value that is missing
    manifest["configurations"] = [_configuration(res, shift_index), not_run]
    assert bench.missing_keys(manifest) == []

    del manifest["uv_lock_sha256"]
    manifest["compile_s"] = None  # present, but nothing in it
    del manifest["git"]["dirty"]
    manifest["environment"]["nvidia_smi"] = None
    del manifest["configurations"][0]["lane_utilisation"]
    del manifest["configurations"][0]["gpu"]["outputs_sha256"]
    manifest["configurations"][0]["gate"]["worst_units"] = None
    del manifest["configurations"][1]["reason"]
    assert bench.missing_keys(manifest) == [
        "uv_lock_sha256",
        "compile_s",
        "git.dirty",
        "environment.nvidia_smi",
        "configurations[0].lane_utilisation",
        "configurations[0].gate.worst_units",
        "configurations[0].gpu.outputs_sha256",
        "configurations[1].reason",
    ]


def test_limits_and_timing_records_state_the_procedure() -> None:
    limits = bench.limits_record()
    assert limits["launch_limit_s"] == 0.75
    assert limits["launch_budget_s"] == 0.25
    assert "launch_limit_s" in limits["chunk_size_rule"]
    assert "launch_limit_s" in limits["launch_stop_rule"]
    assert not any("alarm" in key or "doubling" in key for key in limits)  # one limit
    assert limits["cool_down_to_c"] == 65
    assert "before and after every device solve" in limits["cool_down_rule"]
    # The waits before a solve are parameters of the run; none has a value of its own.
    assert (limits["solve_cool_to_c"], limits["long_solve_cool_to_c"]) == (None, None)
    assert limits["long_solve_s"] is None
    chosen = bench.limits_record(60, 50, 0.5)
    assert (chosen["solve_cool_to_c"], chosen["long_solve_cool_to_c"]) == (60, 50)
    assert chosen["long_solve_s"] == 0.5
    assert limits["max_temperature_c"] == 80
    assert limits["min_free_device_bytes"] == 4 * 2**30
    assert limits["max_timed_solves"] == 5
    timing = bench.timing_record()
    assert "H2D and D2H are not separated" in timing["outside_chunks_s"]
    assert "launch_seconds" in timing["kernel_s"]
    json.dumps({"limits": limits, "timing": timing})


def _temperatures(monkeypatch: pytest.MonkeyPatch, readings: list[int]) -> list[float]:
    """Feed ``readings`` to the script's temperature query; return the sleeps it makes."""
    left = iter(readings)
    sleeps: list[float] = []
    monkeypatch.setattr(bench, "gpu_temperature", lambda: next(left))
    monkeypatch.setattr(bench.time, "sleep", sleeps.append)
    return sleeps


def test_cool_down_waits_until_65_c(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps = _temperatures(monkeypatch, [64, 71, 68, 65, 60])
    log = bench.TemperatureLog()
    assert log.cool_down("before a") == 64  # cool already: no wait
    assert sleeps == []
    assert log.cool_down("before b") == 65  # 71, 68, then 65: two waits
    assert sleeps == [bench.COOL_DOWN_POLL_S] * 2
    assert log.read("after") == 60
    record = log.record()
    assert [s["celsius"] for s in record["samples"]] == [64, 71, 65, 60]
    assert record["samples"][2]["when"] == "before b, after waiting 10 s"
    assert (record["before"], record["after"], record["max"]) == (64, 60, 71)
    assert record["after_gpu_work"] is None  # no reading carried that label


def test_the_wait_before_a_solve_comes_from_the_run_s_parameters() -> None:
    # No parameter, no wait: the script chooses no threshold of its own.
    assert bench.cool_to_for(0.1, None, None, None) is None
    assert bench.cool_to_for(2.7, None, None, None) is None
    # One threshold before every solve.
    assert bench.cool_to_for(0.1, 65, None, None) == 65
    assert bench.cool_to_for(2.7, 65, None, None) == 65
    # A lower one before a solve predicted to be longer than the given time.
    assert bench.cool_to_for(0.25, 65, 55, 0.25) == 65  # not longer than
    assert bench.cool_to_for(0.26, 65, 55, 0.25) == 55
    assert bench.cool_to_for(0.1, None, 55, 0.25) is None
    assert bench.cool_to_for(2.7, None, 55, 0.25) == 55
    log = bench.TemperatureLog(65, 55, 1.0)
    assert (log.threshold(0.5), log.threshold(2.7)) == (65, 55)
    assert bench.TemperatureLog().threshold(2.7) is None


def test_the_temperature_is_read_around_every_solve(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    sleeps = _temperatures(monkeypatch, [50, 52, 70, 61, 54, 71])
    log = bench.TemperatureLog(65, 55, 1.0)
    log.read("before the run")
    # A short solve at 52 C starts at once and ends at 70 C.
    before, waited = log.before_solve("probe", 0.1)
    assert (before, waited, sleeps) == (52, 0.0, [])
    assert log.after_solve("probe", before, waited, 0.1) == 70
    # A long one waits for 55 C: 61 C, then 54 C.
    before, waited = log.before_solve("timed solve", 2.7)
    assert (before, waited) == (54, bench.COOL_DOWN_POLL_S)
    assert sleeps == [bench.COOL_DOWN_POLL_S]
    assert log.after_solve("timed solve", before, waited, 2.7) == 71
    record = log.record()
    assert record["solves"] == [
        {
            "solve": "probe",
            "celsius_before": 52,
            "celsius_after": 70,
            "waited_s": 0.0,
            "kernel_s": 0.1,
        },
        {
            "solve": "timed solve",
            "celsius_before": 54,
            "celsius_after": 71,
            "waited_s": bench.COOL_DOWN_POLL_S,
            "kernel_s": 2.7,
            "celsius_before_wait": 61,
        },
    ]
    assert record["max"] == 71  # the readings around the solves count
    assert record["waited_s_total"] == bench.COOL_DOWN_POLL_S
    assert [s["celsius"] for s in record["samples"]] == [50]  # milestones only
    json.dumps(record)
    # Every reading is printed as it is taken, the one that started a wait included.
    assert capsys.readouterr().out.splitlines() == [
        "    temperature 50 C: before the run",
        "    temperature 52 C: before probe",
        "    temperature 70 C: after probe, 0.100 s of kernel",
        "    temperature 61 C: before timed solve",
        "    temperature 54 C: before timed solve, waited 5 s for 55 C",
        "    temperature 71 C: after timed solve, 2.700 s of kernel",
    ]


def test_the_reading_that_starts_a_wait_counts_for_the_maximum(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _temperatures(monkeypatch, [50, 66, 55, 60, 52])
    log = bench.TemperatureLog(65)
    log.read("before the run")
    before, waited = log.before_solve("timed solve", 0.1)  # 66 C: waits; 55 C: starts
    log.after_solve("timed solve", before, waited, 0.1)
    log.read("after the run")
    record = log.record()
    assert record["solves"][0]["celsius_before_wait"] == 66
    assert (record["solves"][0]["celsius_before"], record["solves"][0]["celsius_after"]) == (
        55,
        60,
    )
    assert record["max"] == 66  # the hottest reading of the run was taken before a wait


def test_without_a_parameter_a_solve_does_not_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps = _temperatures(monkeypatch, [78, 79])
    log = bench.TemperatureLog()
    before, waited = log.before_solve("timed solve", 2.7)
    assert (before, waited, sleeps) == (78, 0.0, [])
    assert log.after_solve("timed solve", before, waited, 2.7) == 79  # read, and under 80 C


def test_a_reading_above_80_c_after_a_solve_stops_the_run(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _temperatures(monkeypatch, [60, 87])
    log = bench.TemperatureLog(65)
    before, waited = log.before_solve("timed solve, n=262144 clip cycled", 2.7)
    with pytest.raises(SystemExit, match=r"after timed solve, n=262144 clip cycled.*87 C"):
        log.after_solve("timed solve, n=262144 clip cycled", before, waited, 2.7)
    # Both readings are recorded and printed before the stop: a stopped run keeps them.
    assert log.solves[-1] == {
        "solve": "timed solve, n=262144 clip cycled",
        "celsius_before": 60,
        "celsius_after": 87,
        "waited_s": 0.0,
        "kernel_s": 2.7,
    }
    assert capsys.readouterr().out.splitlines() == [
        "    temperature 60 C: before timed solve, n=262144 clip cycled",
        "    temperature 87 C: after timed solve, n=262144 clip cycled, 2.700 s of kernel",
    ]
    # Before a solve as well: nothing is launched on a GPU that is already too hot.
    _temperatures(monkeypatch, [81])
    with pytest.raises(SystemExit, match="TEMPERATURE STOP"):
        bench.TemperatureLog().before_solve("probe", 0.1)


def test_temperature_record_keeps_the_reading_after_the_gpu_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _temperatures(monkeypatch, [50, 62, 44])
    log = bench.TemperatureLog()
    log.read("before the run")
    log.read(bench.AFTER_GPU_WORK)
    log.read("after the run")  # after the CPU baselines: the GPU has idled for minutes
    record = log.record()
    assert (record["before"], record["after_gpu_work"], record["after"]) == (50, 62, 44)
    assert record["max"] == 62


def test_temperature_above_80_c_stops_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    _temperatures(monkeypatch, [80, 81])
    log = bench.TemperatureLog()
    assert log.read("at the limit") == 80
    with pytest.raises(SystemExit, match="81 C"):
        log.read("above it")
    _temperatures(monkeypatch, [70, 82])
    with pytest.raises(SystemExit, match="TEMPERATURE STOP"):
        bench.TemperatureLog().cool_down("while waiting")


def test_cool_down_gives_up_when_the_gpu_stays_warm(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps = _temperatures(monkeypatch, [70] * 1000)
    with pytest.raises(SystemExit, match="still at 70 C"):
        bench.TemperatureLog().cool_down("warm")
    assert sum(sleeps) == bench.COOL_DOWN_MAX_WAIT_S


def test_cpu_affinity_reports_and_pins_the_process() -> None:
    now = bench.cpu_affinity()
    assert set(now) == {"requested", "mask", "logical_cpus", "note"}
    assert now["requested"] is None
    if now["mask"] is None:  # a platform without process affinity
        return
    mask = int(now["mask"], 16)
    assert now["logical_cpus"] == bin(mask).count("1") >= 1
    # Pinning to the CPUs the process already has changes nothing and is recorded.
    same = bench.cpu_affinity(mask)
    assert (same["requested"], same["mask"]) == (now["mask"], now["mask"])
    # Pinning to one of them takes effect; the test then gives the process its CPUs back.
    one = mask & -mask
    try:
        assert bench.cpu_affinity(one)["mask"] == f"{one:#x}"
        assert bench.cpu_affinity()["logical_cpus"] == 1
    finally:
        bench.cpu_affinity(mask)
    assert bench.cpu_affinity()["mask"] == now["mask"]
    json.dumps(now)


def test_cpu_baselines_carry_a_speed_check(monkeypatch: pytest.MonkeyPatch) -> None:
    t_save = pa.save_grid(pa.D_CASES[0])
    w = bench.observable(np.float32)
    assert bench.cpu_speed_check("fp32", 1e-4, 1e-6, t_save, w) > 0.0
    # The baselines themselves are stood in for: they need D's reference, a minute of Radau.
    seen: dict[str, Any] = {}

    def stand_in(**kwargs: Any) -> dict[str, Any]:
        seen.update(kwargs)
        return {"cpu_backend": {"runs": []}, "scipy_radau": None}

    monkeypatch.setattr(bench, "_run_cpu_baselines", stand_in)
    baselines = bench.run_cpu_baselines(
        precision="fp32", rtol=1e-4, atol=1e-6, t_save=t_save, y_ref=np.zeros(1), obs_w=w,
        member_counts=[1024], targets={"clip": 5.2}, targets_by_shift={"clip": {}}, raw_dir=None,
    )  # fmt: skip
    assert seen["member_counts"] == [1024]
    assert seen["targets"] == {"clip": 5.2}
    check = baselines["cpu_speed_check"]
    assert set(check) == {"what", "before_s", "after_s", "after_over_before", "steady"}
    assert check["before_s"] > 0.0
    assert check["after_s"] > 0.0
    assert check["after_over_before"] == check["after_s"] / check["before_s"]
    assert isinstance(check["steady"], bool)
    assert baselines["cpu_backend"] == {"runs": []}
    json.dumps(baselines)


def test_outputs_hash_follows_the_outputs(
    cpu_result: tuple[omnitool.BatchResult, np.ndarray],
) -> None:
    res, _ = cpu_result
    assert res.obs is not None
    changed = res.obs.copy()
    changed[0, 0, 0] = np.nextafter(changed[0, 0, 0], np.float32(np.inf))
    other = dataclasses.replace(res, obs=changed)
    assert bench.outputs_sha256(other) != bench.outputs_sha256(res)
    assert bench.outputs_sha256(dataclasses.replace(res)) == bench.outputs_sha256(res)


def test_attempts_by_shift_refuses_members_of_one_shift_that_differ(
    cpu_result: tuple[omnitool.BatchResult, np.ndarray],
) -> None:
    res, shift_index = cpu_result
    made = bench.attempts_by_shift(res, shift_index, "test")
    attempts = res.n_accepted.astype(np.int64) + res.n_rejected
    assert made == {bench.shift_key(i): int(attempts[i]) for i in range(5)}
    accepted = res.n_accepted.copy()
    accepted[7] += 1  # member 7 has the shift of member 2
    with pytest.raises(SystemExit, match="batch-order invariance"):
        bench.attempts_by_shift(dataclasses.replace(res, n_accepted=accepted), shift_index, "t")


class _Stream:
    def synchronize(self) -> None:
        pass


def _stand_in_device(
    monkeypatch: pytest.MonkeyPatch,
    result: omnitool.BatchResult,
    readings: list[int],
) -> Any:
    """A ``Device`` whose ``solve_batch`` returns ``result`` and whose GPU reads ``readings``."""
    _temperatures(monkeypatch, readings)
    monkeypatch.setattr(bench.omnitool, "solve_batch", lambda *args, **kwargs: result)
    dev = object.__new__(bench.Device)
    dev.precision, dev.rtol, dev.atol = "fp32", 1e-4, 1e-6
    dev.t_save = pa.save_grid(pa.D_CASES[0])
    dev.obs_w = bench.observable(np.float32)
    dev.temperatures = bench.TemperatureLog()
    dev.stream = _Stream()
    dev.n_solves, dev.n_launches, dev.longest_launch_s = 0, 0, 0.0
    dev.begin_span()
    return dev


def _solve(dev: Any, **kwargs: Any) -> Any:
    y0, params, _, _ = bench.build_batch(10, np.float32)
    return dev.solve(
        y0, params, save_mode="clip", chunk_size=1024, max_launch_steps=512, label="t", **kwargs
    )


def test_a_launch_above_0_75_s_stops_the_run(
    monkeypatch: pytest.MonkeyPatch, cpu_result: tuple[omnitool.BatchResult, np.ndarray]
) -> None:
    res, _ = cpu_result
    at_the_limit = dataclasses.replace(res, launch_seconds=np.array([0.1, 0.75]))
    dev = _stand_in_device(monkeypatch, at_the_limit, [50] * 4)
    assert _solve(dev)[0] is at_the_limit  # a launch equal to the limit does not exceed it
    assert (dev.n_solves, dev.n_launches, dev.longest_launch_s) == (1, 2, 0.75)
    over = dataclasses.replace(res, launch_seconds=np.array([0.1, 0.76]))
    dev = _stand_in_device(monkeypatch, over, [50] * 4)
    with pytest.raises(SystemExit, match=r"LAUNCH STOP \(t\): a launch took 0.760 s"):
        _solve(dev)
    # The calibration launch is the one exception: the caller records "not run" (spec §10).
    dev = _stand_in_device(monkeypatch, over, [50] * 4)
    assert _solve(dev, calibration=True)[0] is over


def test_a_member_that_is_not_success_stops_the_run(
    monkeypatch: pytest.MonkeyPatch, cpu_result: tuple[omnitool.BatchResult, np.ndarray]
) -> None:
    res, _ = cpu_result
    status = res.status.copy()
    status[3] = int(Status.MAX_STEPS)
    failed = dataclasses.replace(res, status=status)
    dev = _stand_in_device(monkeypatch, failed, [50] * 4)
    with pytest.raises(SystemExit, match=r"1 of 10 members not SUCCESS: \['MAX_STEPS'\]"):
        _solve(dev)
    # The calibration launch stops its members by max_steps on purpose.
    dev = _stand_in_device(monkeypatch, failed, [50] * 4)
    assert _solve(dev, calibration=True)[0] is failed


def test_a_reading_above_80_c_stops_the_run_whatever_the_solve_returned(
    monkeypatch: pytest.MonkeyPatch, cpu_result: tuple[omnitool.BatchResult, np.ndarray]
) -> None:
    res, _ = cpu_result
    dev = _stand_in_device(monkeypatch, res, [50, 81])
    with pytest.raises(SystemExit, match=r"TEMPERATURE STOP \(after t\): the GPU is at 81 C"):
        _solve(dev)
    dev = _stand_in_device(monkeypatch, res, [81])  # before the solve: nothing is launched
    with pytest.raises(SystemExit, match=r"TEMPERATURE STOP \(before t\)"):
        _solve(dev)
    assert dev.n_solves == 0
    dev = _stand_in_device(monkeypatch, res, [50, 80])
    _solve(dev)
    assert dev.span()["hottest_c"] == 80  # 80 C is the limit, not above it


def test_memory_check_refuses_a_size_that_would_leave_less_than_4_gib(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def free(mib: int) -> None:
        reading = {"used": 24564 - mib, "free": mib, "total": 24564}
        monkeypatch.setattr(bench, "gpu_memory_mib", lambda: reading)

    need = bench.device_bytes_needed(1024, "fp64")  # about 846 MiB
    free(20000)
    record = bench.memory_check(1024, "fp64", "test")
    assert record is not None
    assert record["estimated_bytes"] == need
    assert record["would_stay_free_bytes"] == 20000 * 2**20 - need
    free(4500)
    assert bench.memory_check(1024, "fp64", "test") is None  # 4500 - 846 MiB is under 4 GiB
    held = bench.memory_check(1024, "fp64", "test", held_bytes=need)
    assert held is not None  # the process already holds what the size needs
    assert held["would_stay_free_bytes"] == 4500 * 2**20


def test_the_one_user_check_names_other_python_processes(monkeypatch: pytest.MonkeyPatch) -> None:
    listing = "\n".join(
        [
            "2440, [Insufficient Permissions]",
            "11320, C:\\Windows\\explorer.exe",
            f"{bench.os.getpid()}, C:\\envs\\omnitool\\python.exe",  # this process
            "4242, C:\\envs\\other\\Python.exe",
        ]
    )
    monkeypatch.setattr(bench, "_smi", lambda *args: listing)
    assert bench.python_gpu_processes() == ["4242 C:\\envs\\other\\Python.exe"]
    with pytest.raises(SystemExit, match="one user at a time"):
        bench.require_only_user("before n=1024 clip cycled")
    monkeypatch.setattr(bench, "_smi", lambda *args: listing.rsplit("\n", 1)[0])
    assert bench.python_gpu_processes() == []
    bench.require_only_user("alone")  # no other Python process: goes on


def test_arguments() -> None:
    args = bench.parse_args(["--precision", "fp64"])
    assert args.sizes == (1024, 16384, 262144)
    assert args.repeats == 5
    assert args.cpu_max_members == bench.CPU_MAX_MEMBERS_DEFAULT
    assert bench.parse_args(["--precision", "fp32", "--sizes", "1024,16384"]).sizes == (
        1024,
        16384,
    )
    with pytest.raises(SystemExit):
        bench.parse_args(["--precision", "fp64", "--repeats", "6"])  # at most 5 timed solves
    with pytest.raises(SystemExit):
        bench.parse_args(["--precision", "fp64", "--allow-busy-gpu"])  # one user, no way round
    with pytest.raises(SystemExit, match="at least 1024"):
        bench.main(["--precision", "fp64", "--sizes", "512"])  # exits before any device use
    # The waits before a solve have no default; the two long-solve options go together.
    assert (args.solve_cool_to, args.long_solve_cool_to, args.long_solve_s) == (None, None, None)
    chosen = bench.parse_args(
        ["--precision", "fp64", "--solve-cool-to", "65", "--long-solve-cool-to", "55",
         "--long-solve-s", "0.25"]
    )  # fmt: skip
    assert (chosen.solve_cool_to, chosen.long_solve_cool_to, chosen.long_solve_s) == (65, 55, 0.25)
    for bad in (
        ["--long-solve-cool-to", "55"],
        ["--long-solve-s", "1"],
        ["--solve-cool-to", "81"],  # above the 80 C at which the run stops
        ["--thermal-not-run", "262144"],  # no reason given
        ["--thermal-not-run", "4096", "--thermal-note", "reason"],  # not among the sizes
    ):
        with pytest.raises(SystemExit):
            bench.parse_args(["--precision", "fp64", *bad])
    skipped = bench.parse_args(
        ["--precision", "fp64", "--thermal-not-run", "262144", "--thermal-note", "87 C on 12-14"]
    )
    assert skipped.thermal_not_run == (262144,)
    assert skipped.thermal_note == "87 C on 12-14"
    assert args.thermal_not_run == ()
    # The CPU affinity is a mask of logical CPUs, unchanged unless asked for.
    assert args.cpu_affinity is None
    assert (
        bench.parse_args(["--precision", "fp64", "--cpu-affinity", "0xffff"]).cpu_affinity == 65535
    )
    with pytest.raises(SystemExit):
        bench.parse_args(["--precision", "fp64", "--cpu-affinity", "0"])
    assert bench.TOLERANCES == {"fp64": (1e-7, 1e-9), "fp32": (1e-4, 1e-6)}
    assert bench.BOUND_FACTOR == 200.0


# --------------------------------------------------------------------------
# Strict JSON, the Radau sweep with a failed member, the waits
# --------------------------------------------------------------------------


def _strict(text: str) -> Any:
    """Parse strict JSON: ``NaN``, ``Infinity`` and ``-Infinity`` are refused."""

    def refuse(constant: str) -> None:
        raise AssertionError(f"{constant} is not JSON")

    return json.loads(text, parse_constant=refuse)


def test_non_finite_keys_names_every_number_strict_json_cannot_hold() -> None:
    record = {
        "a": 1.5,
        "b": {"c": math.inf, "d": [0.5, math.nan, {"e": -math.inf}]},
        "f": np.float64("nan"),
        "g": (1.0, np.float32("inf")),
        "h": [None, "NaN", True, 3, np.float64(2.0)],
    }
    assert bench.non_finite_keys(record) == ["b.c", "b.d[1]", "b.d[2].e", "f", "g[1]"]
    assert bench.non_finite_keys({"a": 1.5, "h": record["h"]}) == []
    assert bench.finite_or_none(1.5) == 1.5
    assert type(bench.finite_or_none(np.float64(1.5))) is float
    assert [bench.finite_or_none(v) for v in (math.nan, math.inf, -math.inf)] == [None] * 3
    # What the check is for: Python writes these as tokens that are not JSON.
    with pytest.raises(AssertionError, match="NaN is not JSON"):
        _strict(json.dumps({"a": math.nan}))
    with pytest.raises(ValueError, match="not JSON compliant"):
        json.dumps({"a": math.inf}, allow_nan=False)


def test_a_failed_member_of_the_radau_sweep_leaves_no_number_that_is_not_finite(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    y_ref = _synthetic_reference()

    def stand_in(
        y0: np.ndarray, params: np.ndarray, t_save: np.ndarray, rtol: float, atol: float
    ) -> tuple[np.ndarray, np.ndarray, dict[str, int], float]:
        # As solve_radau leaves it: the rows of a member that failed are never written.
        y, success = y_ref.copy(), np.ones(5, dtype=bool)
        if rtol > 1e-5:
            y[[1, 3]], success[[1, 3]] = np.nan, False
        return y, success, {"nfev": 1, "njev": 1, "nlu": 1}, 0.5

    monkeypatch.setattr(bench, "solve_radau", stand_in)
    sweep = bench.radau_sweep(pa.save_grid(pa.D_CASES[0]), y_ref, 1e-7, 1e-9)
    assert [entry["rtol"] for entry in sweep] == list(bench.RADAU_SWEEP_RTOL)
    failed = [entry for entry in sweep if entry["rtol"] > 1e-5]
    assert len(failed) == 4
    for entry in failed:
        assert entry["all_success"] is False
        assert entry["members_failed"] == 2
        assert entry["worst_units"] is None
        assert entry["max_error"] is None
        # Null for the shifts that failed, the figure for the others.
        assert entry["units_by_shift"] == {"0": 0.0, "0.1": None, "0.4": 0.0, "1": None, "2": 0.0}
    for entry in sweep[4:]:
        assert (entry["all_success"], entry["members_failed"]) == (True, 0)
        assert (entry["worst_units"], entry["max_error"]) == (0.0, 0.0)
    assert bench.non_finite_keys(sweep) == []
    assert _strict(json.dumps(sweep, allow_nan=False)) == sweep
    # However loose the target, an entry with a failed member is never the matched tolerance.
    assert bench.matched_tolerance(sweep, math.inf)["rtol"] == 1e-5
    every_shift = dict.fromkeys(failed[0]["units_by_shift"], math.inf)
    assert bench.matched_tolerance_per_member(sweep, every_shift)["rtol"] == 1e-5


def test_an_entry_without_a_finite_error_is_never_the_matched_tolerance() -> None:
    sweep = [
        {  # a member failed
            "rtol": 1e-5,
            "all_success": False,
            "worst_units": None,
            "units_by_shift": {"0": 0.01, "0.4": None},
        },
        {  # every member reported success, and a value is not finite
            "rtol": 1e-6,
            "all_success": True,
            "worst_units": None,
            "units_by_shift": {"0": 0.01, "0.4": None},
        },
        {
            "rtol": 1e-7,
            "all_success": True,
            "worst_units": 33.1,
            "units_by_shift": {"0": 0.14, "0.4": 33.1},
        },
    ]
    assert bench.matched_tolerance(sweep, 1e9)["rtol"] == 1e-7
    assert bench.matched_tolerance_per_member(sweep, {"0": 1e9, "0.4": 1e9})["rtol"] == 1e-7
    assert bench.matched_tolerance(sweep, 1.0) is None
    assert bench.matched_tolerance_per_member(sweep, {"0": 1.0, "0.4": 1.0}) is None


def test_waited_s_total_is_every_wait_of_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps = _temperatures(monkeypatch, [50, 70, 66, 64, 67, 62, 60, 58, 68, 59, 63])
    log = bench.TemperatureLog(60)
    log.read("before the run")
    assert log.cool_down("before a configuration") == 64  # 70, 66, then 64: two waits
    assert log.cool_down("before the next one") == 62  # 67, then 62: one more
    before, waited = log.before_solve("a", 0.1)  # 60 C: at the threshold, no wait
    log.after_solve("a", before, waited, 0.1)
    before, waited = log.before_solve("b", 0.1)  # 68, then 59: one wait
    log.after_solve("b", before, waited, 0.1)
    record = log.record()
    poll = bench.COOL_DOWN_POLL_S
    # The two parts differ, and the waits before the configurations add up.
    assert record["waited_s_before_configurations"] == 3 * poll
    assert record["waited_s_before_solves"] == poll
    assert record["waited_s_total"] == 4 * poll == sum(sleeps)
    assert "waited_s_total" in record["note"]
    assert "--pause" in record["note"]  # the rest after a configuration is not a wait
    # A run without a wait records three zeros, not a missing key.
    _temperatures(monkeypatch, [50, 51])
    quiet = bench.TemperatureLog()
    quiet.read("before the run")
    quiet.cool_down("before a configuration")
    waits = ("waited_s_total", "waited_s_before_solves", "waited_s_before_configurations")
    assert [quiet.record()[key] for key in waits] == [0.0, 0.0, 0.0]


# --------------------------------------------------------------------------
# main, over stand-ins for the device and for nvidia-smi
# --------------------------------------------------------------------------

STAND_IN_ATTEMPTS = np.array([41, 55, 49, 44, 42])
"""Step attempts of the stand-in's members, by shift: more than the calibration's 16."""
FAST_S = 0.004
"""A launch of the stand-in."""
SLOW_S = 0.8
"""A launch of the stand-in above the 0.75 s margin."""
ENVIRONMENT: dict[str, Any] = {
    "nvidia_smi": {"name": "stand-in"},
    "cupy": "none",
    "cuda_runtime": 0,
    "cuda_driver": 0,
    "nvrtc": "none",
    "gpu_arch": "sm_00",
    "cpu_model": "stand-in",
    "cpu_threads": 1,
}
COMMON = ["--repeats", "1", "--no-raw", "--pause", "0"]
"""Arguments of the runs of ``main`` below; precision, sizes and ``--out`` come with each."""
BOTH_PRECISIONS = pytest.mark.parametrize("precision", ["fp32", "fp64"])


class _Smi:
    """Stands in for ``nvidia-smi``: the three queries the script makes, and no process."""

    def __init__(self) -> None:
        self.free_mib = 20000
        self.celsius = 50

    def __call__(self, *args: str) -> str:
        query = args[0]
        if query.startswith("--query-compute-apps"):
            return ""  # no other process on the device
        values = {
            "temperature.gpu": self.celsius,
            "memory.used": 24564 - self.free_mib,
            "memory.free": self.free_mib,
            "memory.total": 24564,
        }
        return ", ".join(str(values[f]) for f in query.removeprefix("--query-gpu=").split(","))


class _Solver:
    """Stands in for ``omnitool.solve_batch`` on ``cuda``: results from a table, no device.

    A member's outputs depend on its shift alone: the reference of its shift
    as the state and ``STAND_IN_ATTEMPTS`` step attempts, stopped by
    ``max_steps``. Every launch lasts ``FAST_S``. ``slow`` numbers, among the
    solves bounded to the calibration's 16 attempts, the one whose launch
    lasts ``SLOW_S``: 0 is the first launch of the process, ``j`` the
    calibration launch of the ``j``-th configuration that reaches it.
    """

    def __init__(self, y_ref: np.ndarray, smi: _Smi) -> None:
        self.y_ref = y_ref
        self.smi = smi
        self.slow: int | None = None
        self.calls: list[dict[str, Any]] = []

    def __call__(
        self, problem: Any, y0: np.ndarray, params: np.ndarray, **kw: Any
    ) -> omnitool.BatchResult:
        assert kw["backend"] == "cuda", "only the device is stood in for"
        if not self.calls:  # the driver takes its reservation at the first launch
            self.smi.free_mib -= bench.DRIVER_RESERVATION_MIB[kw["precision"]]
        cases = pa.batch(pa.D_CASES)[1].astype(params.dtype)
        index = np.argmax((params[:, None, :] == cases[None, :, :]).all(axis=2), axis=1)
        n = y0.shape[0]
        made = np.minimum(STAND_IN_ATTEMPTS[index], kw["max_steps"]).astype(np.int32)
        finished = STAND_IN_ATTEMPTS[index] <= kw["max_steps"]
        order = scheduling.launch_order(kw["sort_key"], n)
        chunks = scheduling.split_chunks(order, kw["chunk_size"])
        launches = np.array(
            [-(-int(made[c].max()) // kw["max_launch_steps"]) for c in chunks], dtype=np.int32
        )
        bounded = kw["max_steps"] == bench.CALIBRATION_ATTEMPTS
        number = sum(call["bounded"] for call in self.calls)
        seconds = SLOW_S if bounded and number == self.slow else FAST_S
        self.calls.append({"members": n, "bounded": bounded, "seconds": seconds})
        y = self.y_ref.astype(y0.dtype)
        return omnitool.BatchResult(
            y=y[index] if kw["save_state"] else None,
            status=np.where(finished, int(Status.SUCCESS), int(Status.MAX_STEPS)).astype(np.int32),
            n_accepted=made,
            n_rejected=np.zeros_like(made),
            n_fev=made,
            h_last=np.ones(n, dtype=y0.dtype),
            n_lu=made,
            n_solve=8 * made,
            obs=(y @ kw["observables"].T)[index],
            obs_grouped=None,
            lane_utilisation=scheduling.lane_utilisation(made[order]),
            chunk_seconds=launches * seconds,
            chunk_launches=launches,
            launch_seconds=np.full(int(launches.sum()), seconds),
            group_sum_seconds=0.0,
        )


class _DeviceWithoutCupy(bench.Device):
    """``Device`` with its own ``solve`` and counters, without a context and a compile."""

    def __init__(
        self,
        precision: str,
        rtol: float,
        atol: float,
        t_save: np.ndarray,
        obs_w: np.ndarray,
        temperatures: Any,
    ) -> None:
        self.cp = None
        self.precision, self.rtol, self.atol = precision, rtol, atol
        self.t_save, self.obs_w, self.temperatures = t_save, obs_w, temperatures
        self.stream = _Stream()
        self.n_solves, self.n_launches, self.longest_launch_s = 0, 0, 0.0
        self.begin_span()
        self.compile_s = 0.125

    def pool_bytes(self) -> int:
        return 0


@pytest.fixture
def stand_ins(monkeypatch: pytest.MonkeyPatch) -> types.SimpleNamespace:
    """What ``main`` needs of the machine, stood in for: ``solver``, ``smi`` and ``sleeps``.

    No CuPy (importing it fails), no process (starting one fails, so neither
    ``nvidia-smi`` nor ``git`` runs), no minute of Radau for the reference and
    no sleep.
    """
    y_ref = _synthetic_reference()
    smi = _Smi()
    solver = _Solver(y_ref, smi)
    sleeps: list[float] = []

    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError(f"main started a process: {args}")

    monkeypatch.setattr(bench.subprocess, "Popen", refuse)
    monkeypatch.setitem(sys.modules, "cupy", None)
    monkeypatch.setattr(bench, "_smi", smi)
    monkeypatch.setattr(bench, "Device", _DeviceWithoutCupy)
    monkeypatch.setattr(
        bench,
        "omnitool",
        types.SimpleNamespace(solve_batch=solver, __version__=omnitool.__version__),
    )
    monkeypatch.setattr(
        bench,
        "time",
        types.SimpleNamespace(perf_counter=bench.time.perf_counter, sleep=sleeps.append),
    )
    reference = (y_ref, bench._reference_info(y_ref, 1.0, False))
    monkeypatch.setattr(bench, "reference_grid", lambda t_save, cache: reference)
    monkeypatch.setattr(bench.phase0, "environment", lambda: dict(ENVIRONMENT))
    monkeypatch.setattr(
        bench.phase0, "git_state", lambda exclude: {"commit": "0" * 40, "dirty": False}
    )
    return types.SimpleNamespace(solver=solver, smi=smi, sleeps=sleeps)


def _written(out: Path, argv: list[str]) -> dict[str, Any]:
    """The manifest ``main`` wrote to ``out``: strict JSON, complete, with its command line."""
    manifest = _strict((out / "manifest.json").read_text(encoding="utf-8"))
    assert bench.missing_keys(manifest) == []
    assert bench.non_finite_keys(manifest) == []
    assert manifest["schema"] == bench.SCHEMA == 2
    assert manifest["command_line"]["argv"] == argv
    return manifest


def _by_size(manifest: dict[str, Any]) -> dict[int, list[dict[str, Any]]]:
    """The configurations of a manifest by size: four of each, one per save mode and order."""
    out: dict[int, list[dict[str, Any]]] = {}
    for cfg in manifest["configurations"]:
        out.setdefault(cfg["n_members"], []).append(cfg)
    every = set(itertools.product(bench.SAVE_MODES, (False, True)))
    for configurations in out.values():
        assert len(configurations) == 4
        assert {(c["save_mode"], c["sort_key_used"]) for c in configurations} == every
    return out


def _device_solves(manifest: dict[str, Any], solver: _Solver) -> list[str]:
    """The label of every device solve of the run, one per call of the stand-in."""
    labels = [entry["solve"] for entry in manifest["gpu_temperature_c"]["solves"]]
    assert len(labels) == len(solver.calls) == manifest["gpu_work"]["solves"]
    return labels


@BOTH_PRECISIONS
def test_main_records_a_size_as_not_run_for_a_thermal_reason_and_launches_nothing_of_it(
    stand_ins: types.SimpleNamespace, tmp_path: Path, precision: str
) -> None:
    note = 'Ruled on 2026-12-14: 87 C was read, so it is "not run" on this GPU.'
    out = tmp_path / "run"
    argv = ["--precision", precision, *COMMON, "--skip-cpu-baselines", "--out", str(out)]
    argv += ["--sizes", "1024,4096,2048", "--thermal-not-run", "4096", "--thermal-note", note]
    bench.main(argv)
    manifest = _written(out, argv)
    by_size = _by_size(manifest)
    assert list(by_size) == [1024, 4096, 2048]
    for cfg in by_size[4096]:
        assert cfg["status"] == bench.STATUS_NOT_RUN
        assert cfg["reason_kind"] == "thermal"
        assert cfg["reason"] == note  # verbatim
    # The other sizes run, the one after it included.
    assert all(cfg["status"] == bench.STATUS_RUN for cfg in by_size[1024] + by_size[2048])
    # Nothing of the size is launched: no solve names it, none is larger than 2048 members,
    # and neither its temperature nor its memory was read.
    labels = _device_solves(manifest, stand_ins.solver)
    assert any("n=2048" in label for label in labels)
    assert not any("4096" in label for label in labels)
    assert max(call["members"] for call in stand_ins.solver.calls) == 2048
    readings = manifest["gpu_temperature_c"]["samples"] + manifest["device_memory"]["samples"]
    assert not any("4096" in sample["when"] for sample in readings)
    assert stand_ins.sleeps == [0.0] * 8  # the pause after each configuration that ran
    assert manifest["cpu_baselines"] == {"skipped": "--skip-cpu-baselines"}
    temperature = manifest["gpu_temperature_c"]
    parts = temperature["waited_s_before_solves"] + temperature["waited_s_before_configurations"]
    assert temperature["waited_s_total"] == parts == 0.0
    assert manifest["gpu_work"]["one_user_checks"] == 2 + 8  # two at the start, one each
    assert "other_python_processes_found" not in manifest["gpu_work"]


@BOTH_PRECISIONS
def test_main_writes_the_manifest_when_the_first_launch_exceeds_the_margin(
    stand_ins: types.SimpleNamespace, tmp_path: Path, precision: str
) -> None:
    stand_ins.solver.slow = 0  # the first launch of the process
    out = tmp_path / "run"
    argv = ["--precision", precision, *COMMON, "--sizes", "1024,2048", "--out", str(out)]
    bench.main(argv)
    manifest = _written(out, argv)
    # Exactly one device solve was made, of one launch.
    assert _device_solves(manifest, stand_ins.solver) == ["first launch"]
    work = manifest["gpu_work"]
    assert (work["solves"], work["launches"], work["longest_launch_s"]) == (1, 1, SLOW_S)
    assert manifest["pilot_launch"]["launch_s"] == SLOW_S
    # The first gate and every configuration are not run, for the launch time.
    pre_gate = manifest["pre_gate"]
    assert (pre_gate["status"], pre_gate["reason_kind"]) == (bench.STATUS_NOT_RUN, "launch time")
    assert "took 0.800 s, above the margin; nothing further was launched" in pre_gate["reason"]
    by_size = _by_size(manifest)
    assert list(by_size) == [1024, 2048]
    for cfg in manifest["configurations"]:
        assert cfg["status"] == bench.STATUS_NOT_RUN
        assert (cfg["reason_kind"], cfg["reason"]) == ("launch time", pre_gate["reason"])
    assert stand_ins.sleeps == []
    # Nothing ran, so there is nothing for a baseline to be compared with.
    assert manifest["cpu_baselines"] == {"skipped": "no size at or below cap_members = 1024 ran"}


@BOTH_PRECISIONS
def test_main_launches_nothing_after_a_calibration_launch_above_the_margin(
    stand_ins: types.SimpleNamespace, tmp_path: Path, precision: str
) -> None:
    stand_ins.solver.slow = 3  # the calibration launch of the third configuration
    out = tmp_path / "run"
    argv = ["--precision", precision, *COMMON, "--skip-cpu-baselines", "--out", str(out)]
    argv += ["--sizes", "1024,2048"]
    bench.main(argv)
    manifest = _written(out, argv)
    _by_size(manifest)
    earlier, third, later = (
        manifest["configurations"][:2],
        manifest["configurations"][2],
        manifest["configurations"][3:],
    )
    assert [cfg["status"] for cfg in earlier] == [bench.STATUS_RUN] * 2
    assert (third["status"], third["reason_kind"]) == (bench.STATUS_NOT_RUN, "launch time")
    own = "the 1024-member launch of 16 attempts took 0.800 s, above the margin"
    assert third["reason"] == own
    assert third["launch_budget"]["calibration_launch_s"] == SLOW_S
    assert third["launch_budget"]["max_launch_steps"] is None
    assert len(later) == 5  # the last of that size and the whole next size
    for cfg in later:
        assert (cfg["status"], cfg["reason_kind"]) == (bench.STATUS_NOT_RUN, "launch time")
        assert cfg["reason"] == (
            "an earlier calibration launch exceeded the margin; nothing further was launched"
        )
    # Nothing is launched after it: the slow launch is the last call of the stand-in.
    labels = _device_solves(manifest, stand_ins.solver)
    assert labels[-1] == f"calibration, n=1024 {bench.SAVE_MODES[1]} cycled"
    assert [call["seconds"] == SLOW_S for call in stand_ins.solver.calls[-2:]] == [False, True]
    assert not any("n=2048" in label for label in labels)
    assert manifest["gpu_work"]["longest_launch_s"] == SLOW_S


@BOTH_PRECISIONS
def test_main_does_not_launch_a_size_that_would_leave_less_than_4_gib_free(
    stand_ins: types.SimpleNamespace, tmp_path: Path, precision: str
) -> None:
    # Once the driver holds its reservation, a few MiB more than 4 GiB are free (9 at FP32,
    # 18 at FP64): the arrays of 1024 and of 2048 members fit, those of 4096 members do not.
    mib = 2**20
    reserved = bench.DRIVER_RESERVATION_MIB[precision]
    arrays = {n: bench.device_bytes_needed(n, precision) - reserved * mib for n in (2048, 4096)}
    spare = {"fp32": 9, "fp64": 18}[precision]
    assert arrays[2048] < spare * mib < arrays[4096]
    stand_ins.smi.free_mib = 4096 + reserved + spare
    out = tmp_path / "run"
    argv = ["--precision", precision, *COMMON, "--skip-cpu-baselines", "--out", str(out)]
    argv += ["--sizes", "1024,4096,2048"]
    bench.main(argv)
    manifest = _written(out, argv)
    by_size = _by_size(manifest)
    for cfg in by_size[4096]:
        assert cfg["status"] == bench.STATUS_NOT_RUN
        assert cfg["reason_kind"] == "device memory"
        assert cfg["reason"] == "less than 4 GiB of device memory would stay free"
    for cfg in by_size[1024] + by_size[2048]:
        assert cfg["status"] == bench.STATUS_RUN
        assert cfg["device_memory"]["would_stay_free_bytes"] >= bench.MIN_FREE_DEVICE_BYTES
    # Nothing of it is launched, and the size after it runs.
    labels = _device_solves(manifest, stand_ins.solver)
    assert any("n=2048" in label for label in labels)
    assert not any("4096" in label for label in labels)
    assert max(call["members"] for call in stand_ins.solver.calls) == 2048


def test_main_records_its_command_line_as_given(
    stand_ins: types.SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Run as a script: the arguments come from sys.argv, and the two paths are relative.
    argv = ["--precision", "fp32", "--sizes", "1024", "--repeats", "2", "--seed", "7"]
    argv += ["--out", "results/run", "--reference-cache", "cache/d.npz", "--skip-cpu-baselines"]
    argv += ["--no-raw", "--solve-cool-to", "65", "--thermal-not-run", "1024"]
    argv += ["--thermal-note", "a note"]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["benchmarks/bench_rodas5p.py", *argv])
    bench.main()
    manifest = _written(tmp_path / "results" / "run", argv)
    record = manifest["command_line"]
    assert record["argv"] == argv  # as given
    assert record["options"] == {  # every option after parsing, defaults included
        "cpu_affinity": None,
        "cpu_max_members": 1024,
        "force": False,
        "long_solve_cool_to": None,
        "long_solve_s": None,
        "no_raw": True,
        "out": "results/run",  # as typed, not resolved
        "pause": 1.0,
        "precision": "fp32",
        "reference_cache": "cache/d.npz",
        "repeats": 2,
        "seed": 7,
        "sizes": [1024],
        "skip_cpu_baselines": True,
        "solve_cool_to": 65,
        "thermal_not_run": [1024],
        "thermal_note": "a note",
    }
    assert set(record["options"]) == set(vars(bench.parse_args(argv)))
    # The record is required: a manifest without it, or without a part of it, is refused.
    del manifest["command_line"]["argv"]
    assert bench.missing_keys(manifest) == ["command_line.argv"]
    del manifest["command_line"]
    assert bench.missing_keys(manifest) == ["command_line"]
    # The list passed to main is recorded the same way.
    out = tmp_path / "second"
    given = ["--precision", "fp64", *COMMON, "--sizes", "1024", "--out", str(out)]
    given += ["--thermal-not-run", "1024", "--thermal-note", "x"]
    bench.main(given)
    assert _written(out, given)["command_line"]["options"]["out"] == str(out)


def test_main_names_a_number_that_is_not_finite_and_writes_nothing(
    stand_ins: types.SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def baselines(**kwargs: Any) -> dict[str, Any]:
        runs = [
            {"n_members": n, "save_mode": mode, "wall_s": 1.0, "gate": {"worst_units": 1.0}}
            for n in kwargs["member_counts"]
            for mode in bench.SAVE_MODES
        ]
        check = {"before_s": 0.0, "after_s": 1.0, "after_over_before": math.inf}
        return {"cpu_backend": {"runs": runs}, "scipy_radau": None, "cpu_speed_check": check}

    monkeypatch.setattr(bench, "run_cpu_baselines", baselines)
    out = tmp_path / "run"
    argv = ["--precision", "fp32", *COMMON, "--sizes", "1024", "--out", str(out)]
    where = r"\['cpu_baselines\.cpu_speed_check\.after_over_before'\]"
    with pytest.raises(SystemExit, match=f"not finite at {where}; nothing was written"):
        bench.main(argv)
    assert len(stand_ins.solver.calls) > 3  # the run was made; only its record is refused
    assert not out.exists()
    # Behind that check stands the serialiser: were the check to miss the number, json
    # would refuse it, and there would still be no manifest.
    monkeypatch.setattr(bench, "non_finite_keys", lambda record: [])
    with pytest.raises(ValueError, match="not JSON compliant"):
        bench.main(argv)
    assert not (out / "manifest.json").exists()
