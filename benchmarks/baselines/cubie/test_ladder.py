"""The guards of the ``ladder`` command, proved with a stand-in for the device.

No GPU. A launch is made by an object that records what it was asked and
returns a made-up result, and the three things the script asks ``nvidia-smi``
(other Python processes, device memory, temperature) are answered from a
script, as ``tests/test_bench_rodas5p.py`` does for the project's own
benchmark. Every stand-in writes to one list of events, so a test can read
the order in which things happened. One test at the end runs the same ladder
through cubie itself, on its CPU simulator.

What is proved, and where:

- a launch whose prediction is not under 0.75 s is not made:
  ``test_a_launch_predicted_at_or_above_the_limit_is_not_made``;
- the temperature is read before and after every launch, and a reading above
  80 C stops everything: ``test_the_temperature_is_read_around_every_launch``,
  ``test_a_reading_above_80_c_stops_everything``;
- a launch that took more than 0.75 s stops everything:
  ``test_a_launch_above_the_limit_stops_everything``;
- the one-user check and the free-memory check run before the first launch:
  ``test_one_user_and_memory_checks_come_before_any_device_contact`` and the
  three tests after it;
- nothing is retried: ``test_nothing_is_retried`` and
  ``test_no_launch_is_made_twice``.
"""

from __future__ import annotations

import itertools
import json
import os
import sys
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import bench_cubie as bc
import numpy as np
import problem as pb
import pytest
import reference as rf
from scipy.integrate import solve_ivp

A, B = "rodas3p", "ros34pw2"
RUNGS = (bc.Rung(1, 0.01), bc.Rung(1, 0.02), bc.Rung(2, 0.02), bc.Rung(4, 0.02), bc.Rung(8, 0.02))
"""A short ladder with the shape of the real one: the span doubles, then the members."""
OTHER_PYTHON = "4242, C:\\envs\\other\\python.exe"


def made_up_result(
    rung: bc.Rung, kernel_s: float, *, status: int = 0, chunks: int = 1
) -> bc.CubieSolve:
    """What a launch of ``rung`` returns when its kernel took ``kernel_s``."""
    n, n_save = rung.members, rung.n_save
    return bc.CubieSolve(
        y=np.zeros((n, n_save, 15)),
        t=np.zeros((n, n_save)),
        status=np.full(n, status, dtype=np.int64),
        steps=np.full(n, n_save, dtype=np.int64),
        rejected=np.zeros(n, dtype=np.int64),
        linear_solves=np.full(n, 5 * n_save, dtype=np.int64),
        newton_iterations=np.zeros(n, dtype=np.int64),
        wall_s=kernel_s + 2e-3,
        events={
            "h2d_transfer_chunk_0": 1e-4,
            "kernel_chunk_0": kernel_s,
            "d2h_transfer_chunk_0": 1e-4,
            "gpu_workload": kernel_s + 2e-4,
        },
        chunks=chunks,
    )


class StandInDevice:
    """Records every call. ``kernel_s(algorithm, rung)`` scripts a launch: a kernel
    time in seconds, a ready-made result, or an exception to raise."""

    def __init__(
        self, events: list[str], kernel_s: Callable[[str, bc.Rung], Any] = lambda a, r: 1e-3
    ) -> None:
        self.events = events
        self.kernel_s = kernel_s

    def compile(self, algorithm: str) -> dict[str, Any]:
        self.events.append(f"compile {algorithm}")
        return {"seconds": 2.0, "kernel_was_cached": False}

    def launch(self, algorithm: str, rung: bc.Rung) -> bc.CubieSolve:
        self.events.append(f"launch {algorithm}, {rung.label}")
        scripted = self.kernel_s(algorithm, rung)
        if isinstance(scripted, Exception):
            raise scripted
        if isinstance(scripted, bc.CubieSolve):
            return scripted
        return made_up_result(rung, scripted)

    def release(self, algorithm: str) -> None:
        self.events.append(f"release {algorithm}")


def stand_in_gpu(
    monkeypatch: pytest.MonkeyPatch,
    events: list[str],
    *,
    readings: Iterable[int] | None = None,
    free_mib: Iterable[int] | int = 20000,
    others: Iterable[str] | None = None,
) -> None:
    """Answer the script's three ``nvidia-smi`` questions from a script.

    ``readings`` are the temperatures in the order they are read (50 C for
    ever when not given); ``free_mib`` the free device memory of each memory
    reading (the last value repeats); ``others`` the process listing of each
    one-user check (the last repeats; no other process when not given).
    """
    temps = itertools.repeat(50) if readings is None else iter(readings)
    free = [free_mib] if isinstance(free_mib, int) else list(free_mib)
    listings = [""] if others is None else list(others)
    counts = {"memory": 0, "one-user": 0}

    def temperature() -> int:
        events.append("temperature")
        return next(temps)

    def memory() -> dict[str, int]:
        events.append("memory")
        now = free[min(counts["memory"], len(free) - 1)]
        counts["memory"] += 1
        return {"used": 24564 - now, "free": now, "total": 24564}

    def smi(*args: str) -> str:
        assert args[0].startswith("--query-compute-apps")
        events.append("one-user")
        listing = listings[min(counts["one-user"], len(listings) - 1)]
        counts["one-user"] += 1
        return listing

    monkeypatch.setattr(bc.shared, "gpu_temperature", temperature)
    monkeypatch.setattr(bc.shared, "gpu_memory_mib", memory)
    monkeypatch.setattr(bc.shared, "_smi", smi)
    monkeypatch.setattr(bc.shared.time, "sleep", lambda seconds: events.append("sleep"))


def climb(
    events: list[str],
    device: StandInDevice,
    algorithms: tuple[str, ...] = (A,),
    rungs: tuple[bc.Rung, ...] = RUNGS,
    **kwargs: Any,
) -> dict[str, Any]:
    def make_device() -> StandInDevice:
        events.append("make device")
        return device

    return bc.ladder(make_device, algorithms, rungs, bc.shared.TemperatureLog(), **kwargs)


def launches(events: list[str]) -> list[str]:
    return [e for e in events if e.startswith("launch ")]


def by_rung(times: dict[str, Any], default: Any = 1e-3) -> Callable[[str, bc.Rung], Any]:
    """Script the launches by ``"<algorithm>, <rung label>"``."""
    return lambda algorithm, rung: times.get(f"{algorithm}, {rung.label}", default)


# ------------------------------------------------------------- the plan itself


def test_the_limits_are_the_workstations() -> None:
    assert bc.LAUNCH_LIMIT_S == 0.75
    assert bc.MAX_TEMPERATURE_C == 80
    assert bc.MIN_FREE_DEVICE_MIB == 4096
    assert bc.PREDICTION_FACTOR == 2.0
    assert bc.LADDER_RTOL == 1e-5


def test_ladder_rungs_double_the_span_and_then_the_members() -> None:
    rungs = bc.ladder_rungs(561)
    assert len(rungs) == 20
    assert [r.members for r in rungs[:10]] == [1] * 10
    assert [r.span for r in rungs[:10]] == [
        0.01,
        0.02,
        0.04,
        0.08,
        0.16,
        0.32,
        0.64,
        1.28,
        2.56,
        4.0,
    ]
    assert [r.n_save for r in rungs[:10]] == [2, 3, 5, 9, 17, 33, 65, 129, 257, 401]
    assert [r.members for r in rungs[10:]] == [2, 4, 8, 16, 32, 64, 128, 256, 512, 561]
    assert all(r.span == pb.END_TIME for r in rungs[10:])
    assert rungs[0].label == "1 x 0.01 us"
    # No rung has more than twice the save intervals times members of the one before it.
    work = [(r.n_save - 1) * r.members for r in rungs]
    assert all(later <= 2 * earlier for earlier, later in itertools.pairwise(work))
    assert bc.ladder_rungs(4)[-2:] == (bc.Rung(2, 4.0), bc.Rung(4, 4.0))


def test_launch_seconds_is_cubies_kernel_event() -> None:
    run = made_up_result(RUNGS[0], 0.25)
    assert bc.launch_seconds(run) == 0.25  # not the wall time, not the workload event
    two = bc.CubieSolve(**{**vars(run), "events": {"kernel_chunk_0": 0.1, "kernel_chunk_1": 0.3}})
    assert bc.launch_seconds(two) == 0.3
    none = bc.CubieSolve(**{**vars(run), "events": {"gpu_workload": 0.0}})
    assert bc.launch_seconds(none) == run.wall_s  # no kernel event: the longer wall time


# ------------------------------------------------- the order of a good ladder


def test_the_guards_run_in_order(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    stand_in_gpu(monkeypatch, events)
    out = climb(events, StandInDevice(events), (A, B), RUNGS[:3])

    def one_algorithm(name: str) -> list[str]:
        around_launches = [
            step
            for rung in RUNGS[:3]
            for step in ("temperature", f"launch {name}, {rung.label}", "temperature")
        ]
        return [
            "one-user", "memory", f"compile {name}", "memory", *around_launches, "memory",
            f"release {name}",
        ]  # fmt: skip

    assert events == [
        "one-user", "temperature", "memory",  # before any device contact
        "make device", "memory",
        *one_algorithm(A),
        *one_algorithm(B),
        "temperature",  # after the GPU work
    ]  # fmt: skip
    work = out["gpu_work"]
    assert (work["launches"], work["compiles"], work["one_user_checks"]) == (6, 2, 3)
    assert work["launches_refused"] == []
    assert work["longest_launch_s"] == 1e-3
    first, second, third = out["algorithms"][0]["rungs"]
    assert [r["status"] for r in (first, second, third)] == ["run"] * 3
    # The smallest rung has no prediction; every later one is twice the launch before it.
    assert (first["predicted_s"], second["predicted_s"], third["predicted_s"]) == (
        None,
        2e-3,
        2e-3,
    )
    assert (first["kernel_s"], first["kernel_s_per_step"]) == (1e-3, 1e-3 / 2)
    assert (first["celsius_before"], first["celsius_after"]) == (50, 50)
    assert out["algorithms"][0]["compile"] == {"seconds": 2.0, "kernel_was_cached": False}
    assert out["memory"]["samples"][0]["when"] == "before any device contact"
    json.dumps(bc.jsonable(out), allow_nan=False)


def test_the_temperature_is_read_around_every_launch(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    stand_in_gpu(monkeypatch, events)
    climb(events, StandInDevice(events), (A, B))
    assert len(launches(events)) == 2 * len(RUNGS)
    for index, event in enumerate(events):
        if event.startswith("launch "):
            assert events[index - 1] == "temperature", event
            assert events[index + 1] == "temperature", event


# ---------------------------------- a predicted launch at or above the limit


def test_a_launch_predicted_at_or_above_the_limit_is_not_made(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    stand_in_gpu(monkeypatch, events)
    # 0.1 s, then 0.19 s (predicted 0.2), then 0.375 s (predicted 0.38): the fourth rung is
    # predicted at 0.75 s, which is not under the limit.
    times = {f"{A}, {RUNGS[1].label}": 0.19, f"{A}, {RUNGS[2].label}": 0.375}
    device = StandInDevice(events, by_rung({f"{A}, {RUNGS[0].label}": 0.1, **times}))
    out = climb(events, device, (A, B))

    assert launches(events)[:3] == [f"launch {A}, {rung.label}" for rung in RUNGS[:3]]
    assert not any(e.startswith(f"launch {A}, {RUNGS[3].label}") for e in events)
    assert not any(e.startswith(f"launch {A}, {RUNGS[4].label}") for e in events)
    # The refused launch touched nothing: after the third launch's reading comes the memory
    # reading that ends the algorithm's ladder, with no temperature reading between.
    third = events.index(f"launch {A}, {RUNGS[2].label}")
    assert events[third + 1 : third + 4] == ["temperature", "memory", f"release {A}"]
    rungs = out["algorithms"][0]["rungs"]
    assert [r["status"] for r in rungs] == ["run"] * 3 + [bc.STATUS_NOT_RUN] * 2
    assert rungs[2]["predicted_s"] == pytest.approx(0.38)
    assert {r["reason_kind"] for r in rungs[3:]} == {"launch time"}
    assert "predicted 0.750 s" in rungs[3]["reason"]
    assert "not under 0.75 s" in rungs[3]["reason"]
    assert out["gpu_work"]["launches_refused"] == [f"{A}, {RUNGS[3].label}"]
    # The next algorithm starts again from its own smallest rung and runs all five.
    assert [r["status"] for r in out["algorithms"][1]["rungs"]] == ["run"] * 5
    assert out["gpu_work"]["launches"] == 3 + 5


def test_a_launch_predicted_just_under_the_limit_is_made(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    stand_in_gpu(monkeypatch, events)
    device = StandInDevice(events, by_rung({f"{A}, {RUNGS[0].label}": 0.3749}))
    out = climb(events, device, rungs=RUNGS[:2])
    assert len(launches(events)) == 2  # predicted 0.7498 s
    assert out["algorithms"][0]["rungs"][1]["predicted_s"] == pytest.approx(0.7498)


def test_the_launcher_refuses_what_it_cannot_predict(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    events: list[str] = []
    stand_in_gpu(monkeypatch, events)
    launcher = bc.Launcher(bc.shared.TemperatureLog())
    calls: list[str] = []

    def solve() -> bc.CubieSolve:
        calls.append("solve")
        return made_up_result(RUNGS[0], 1e-3)

    for predicted in (0.75, 0.76, 5.0, float("inf"), float("nan")):
        assert launcher.launch(f"at {predicted}", solve, predicted) is None
    assert "NOT LAUNCHED (at 0.75): predicted 0.750 s, not under 0.75 s" in capsys.readouterr().out
    # Without a prediction only the smallest launch of a ladder is made.
    with pytest.raises(SystemExit, match="no prediction"):
        launcher.launch("no prediction", solve, None)
    assert (calls, events) == ([], [])  # nothing was launched and nothing was read
    assert launcher.launch("smallest", solve, None, smallest=True) is not None
    assert launcher.launch("predicted", solve, 0.7499) is not None
    assert calls == ["solve", "solve"]
    assert (launcher.made, len(launcher.refused)) == (["smallest", "predicted"], 5)


# -------------------------------------------------------------- temperature


def test_a_reading_above_80_c_stops_everything(monkeypatch: pytest.MonkeyPatch) -> None:
    # After the first launch: 50 C before any contact, 60 C before the launch, 81 C after.
    events: list[str] = []
    stand_in_gpu(monkeypatch, events, readings=[50, 60, 81])
    with pytest.raises(SystemExit, match=r"TEMPERATURE STOP \(after .*\): the GPU is at 81 C"):
        climb(events, StandInDevice(events), (A, B))
    assert launches(events) == [f"launch {A}, {RUNGS[0].label}"]
    assert events[-2:] == [f"launch {A}, {RUNGS[0].label}", "temperature"]  # nothing after it

    # Before the second launch: it is not made.
    events = []
    stand_in_gpu(monkeypatch, events, readings=[50, 60, 61, 81])
    with pytest.raises(SystemExit, match=r"TEMPERATURE STOP \(before .*\)"):
        climb(events, StandInDevice(events), (A, B))
    assert launches(events) == [f"launch {A}, {RUNGS[0].label}"]
    assert events[-1] == "temperature"

    # Before any device contact: no device is made.
    events = []
    stand_in_gpu(monkeypatch, events, readings=[81])
    with pytest.raises(SystemExit, match="TEMPERATURE STOP"):
        climb(events, StandInDevice(events))
    assert events == ["one-user", "temperature"]

    # 80 C is the limit, not above it.
    events = []
    stand_in_gpu(monkeypatch, events, readings=itertools.repeat(80))
    climb(events, StandInDevice(events))
    assert len(launches(events)) == len(RUNGS)


# ------------------------------------------------- a launch above the limit


def test_a_launch_above_the_limit_stops_everything(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    stand_in_gpu(monkeypatch, events)
    # Predicted at 0.2 s, so it is made; it takes 0.76 s.
    times = {f"{A}, {RUNGS[0].label}": 0.1, f"{A}, {RUNGS[1].label}": 0.76}
    with pytest.raises(SystemExit, match=r"LAUNCH STOP \(.*\): the launch took 0.760 s"):
        climb(events, StandInDevice(events, by_rung(times)), (A, B))
    assert len(launches(events)) == 2
    # The temperature after it was still read; then nothing: no launch, no compile.
    assert events[-2:] == [f"launch {A}, {RUNGS[1].label}", "temperature"]
    assert f"compile {B}" not in events

    # A launch of exactly 0.75 s does not exceed the limit. The next rung is then
    # predicted at 1.5 s and is not made, which is not a stop.
    events = []
    stand_in_gpu(monkeypatch, events)
    times[f"{A}, {RUNGS[1].label}"] = 0.75
    out = climb(events, StandInDevice(events, by_rung(times)))
    assert [r["status"] for r in out["algorithms"][0]["rungs"]] == ["run"] * 2 + [
        bc.STATUS_NOT_RUN
    ] * 3
    assert out["gpu_work"]["longest_launch_s"] == 0.75


def test_the_limit_applies_to_the_first_launch_too(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    stand_in_gpu(monkeypatch, events)
    with pytest.raises(SystemExit, match=r"the launch took 2\.000 s"):
        climb(events, StandInDevice(events, lambda a, r: 2.0), (A, B))
    assert launches(events) == [f"launch {A}, {RUNGS[0].label}"]


# ------------------------------------------- one user, and the device memory


def test_one_user_and_memory_checks_come_before_any_device_contact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    stand_in_gpu(monkeypatch, events)
    climb(events, StandInDevice(events))
    first_contact = events.index("make device")
    assert events[:first_contact] == ["one-user", "temperature", "memory"]
    first_launch = next(i for i, e in enumerate(events) if e.startswith("launch "))
    # And again before the kernel: both checks, then the compile, then the first launch.
    assert events[first_contact + 1 : first_launch] == [
        "memory", "one-user", "memory", f"compile {A}", "memory", "temperature",
    ]  # fmt: skip


def test_another_python_process_on_the_device_stops_before_any_contact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    stand_in_gpu(monkeypatch, events, others=[OTHER_PYTHON])
    with pytest.raises(SystemExit, match="one user at a time"):
        climb(events, StandInDevice(events))
    assert events == ["one-user"]  # no reading, no device, no compile, no launch

    # One that appears before the second algorithm's kernel stops there.
    events = []
    stand_in_gpu(monkeypatch, events, others=["", "", OTHER_PYTHON])
    with pytest.raises(SystemExit, match=f"before the {B} kernel"):
        climb(events, StandInDevice(events), (A, B), RUNGS[:2])
    assert len(launches(events)) == 2
    assert f"compile {B}" not in events
    assert events[-1] == "one-user"

    # This process itself, and programs that are not Python, do not count.
    events = []
    listing = f"{os.getpid()}, C:\\envs\\cubie\\python.exe\n11320, C:\\Windows\\explorer.exe"
    stand_in_gpu(monkeypatch, events, others=[listing])
    climb(events, StandInDevice(events), rungs=RUNGS[:1])
    assert len(launches(events)) == 1


def test_too_little_free_memory_means_no_device_and_no_launch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    # 8191 MiB free: a kernel assumed to reserve 4096 MiB would leave 4095, under 4096.
    stand_in_gpu(monkeypatch, events, free_mib=8191)
    out = climb(events, StandInDevice(events), (A, B))
    assert events == ["one-user", "temperature", "memory", "temperature"]
    for record in out["algorithms"]:
        assert record["status"] == bc.STATUS_NOT_RUN
        assert record["reason_kind"] == "device memory"
        assert {r["reason_kind"] for r in record["rungs"]} == {"device memory"}
        assert len(record["rungs"]) == len(RUNGS)
        assert "8191 MiB free" in record["reason"]
        assert "would leave 4095 MiB" in record["reason"]
    assert out["gpu_work"]["launches"] == 0
    assert out["memory"]["samples"][0]["enough"] is False

    # 8192 MiB leaves exactly 4096: enough.
    events = []
    stand_in_gpu(monkeypatch, events, free_mib=8192)
    out = climb(events, StandInDevice(events), rungs=RUNGS[:1])
    assert out["gpu_work"]["launches"] == 1

    # The assumption is a parameter of the run.
    events = []
    stand_in_gpu(monkeypatch, events, free_mib=8191)
    out = climb(events, StandInDevice(events), rungs=RUNGS[:1], expected_reservation_mib=1000)
    assert out["gpu_work"]["launches"] == 1
    assert out["memory"]["expected_reservation_mib"] == 1000


def test_memory_is_checked_again_before_each_kernel(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    # Readings: before any contact, after the device came up, before A, after compiling A,
    # after A's ladder, before B.
    stand_in_gpu(monkeypatch, events, free_mib=[20000, 20000, 20000, 19000, 15000, 5000])
    out = climb(events, StandInDevice(events), (A, B), RUNGS[:2])
    first, second = out["algorithms"]
    assert first["status"] == "run"
    assert first["memory_used_delta_mib"] == 5000  # from before its kernel to after its ladder
    assert (second["status"], second["reason_kind"]) == (bc.STATUS_NOT_RUN, "device memory")
    assert f"compile {B}" not in events
    assert len(launches(events)) == 2
    assert out["memory"]["peak_used_mib_above_start"] == 15000
    assert out["memory"]["least_free_mib"] == 5000


# -------------------------------------------------------- nothing is retried


def assert_no_launch_twice(events: list[str]) -> None:
    made = launches(events)
    assert len(made) == len(set(made)), made


def test_nothing_is_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    second = f"{A}, {RUNGS[1].label}"

    # A launch that raises.
    events: list[str] = []
    stand_in_gpu(monkeypatch, events)
    failing = StandInDevice(events, by_rung({second: RuntimeError("CUDA_ERROR_LAUNCH_FAILED")}))
    with pytest.raises(
        SystemExit,
        match=r"LAUNCH FAILED \(.*\): RuntimeError: CUDA_ERROR_LAUNCH_FAILED; stopping all GPU "
        "work, nothing is retried",
    ):
        climb(events, failing, (A, B))
    assert launches(events) == [f"launch {A}, {RUNGS[0].label}", f"launch {second}"]
    assert events[-1] == f"launch {second}"  # the process ends where the launch failed
    assert_no_launch_twice(events)

    # A member that cubie reports as failed.
    events = []
    stand_in_gpu(monkeypatch, events)
    step_too_small = made_up_result(RUNGS[1], 1e-3, status=8)
    with pytest.raises(SystemExit, match=r"RUN FAILED \(.*\): 1 of 1 members .* status \[8\]"):
        climb(events, StandInDevice(events, by_rung({second: step_too_small})), (A, B))
    assert len(launches(events)) == 2
    assert_no_launch_twice(events)

    # A solve that cubie split into two launches.
    events = []
    stand_in_gpu(monkeypatch, events)
    split = made_up_result(RUNGS[1], 1e-3, chunks=2)
    with pytest.raises(SystemExit, match="cubie split the solve into 2 launches"):
        climb(events, StandInDevice(events, by_rung({second: split})), (A, B))
    assert len(launches(events)) == 2

    # An output that misses the reference.
    events = []
    stand_in_gpu(monkeypatch, events)

    def check(algorithm: str, rung: bc.Rung, run: bc.CubieSolve) -> dict[str, Any]:
        if rung == RUNGS[1]:
            sys.exit("GATE FAILED (stand-in)")
        return {}

    with pytest.raises(SystemExit, match="GATE FAILED"):
        climb(events, StandInDevice(events), (A, B), check=check)
    assert len(launches(events)) == 2
    assert f"compile {B}" not in events


def test_a_compile_error_or_a_device_that_does_not_come_up_stops_everything(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class BrokenCompile(StandInDevice):
        def compile(self, algorithm: str) -> dict[str, Any]:
            self.events.append(f"compile {algorithm}")
            raise RuntimeError("NVVM_ERROR_COMPILATION")

    events: list[str] = []
    stand_in_gpu(monkeypatch, events)
    with pytest.raises(
        SystemExit,
        match=r"COMPILE FAILED \(rodas3p\): RuntimeError: NVVM_ERROR_COMPILATION; stopping all "
        "GPU work, nothing is retried",
    ):
        climb(events, BrokenCompile(events), (A, B))
    # It ends at the compile: no launch, and the second algorithm is not tried.
    assert events == [
        "one-user", "temperature", "memory", "make device", "memory", "one-user", "memory",
        f"compile {A}",
    ]  # fmt: skip
    assert "Traceback" in capsys.readouterr().err  # the error itself is printed

    events = []
    stand_in_gpu(monkeypatch, events)

    def no_device() -> StandInDevice:
        events.append("make device")
        raise OSError("no CUDA driver")

    with pytest.raises(SystemExit, match="DEVICE FAILED: OSError: no CUDA driver"):
        bc.ladder(no_device, (A, B), RUNGS, bc.shared.TemperatureLog())
    assert events == ["one-user", "temperature", "memory", "make device"]


def test_no_launch_is_made_twice(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    stand_in_gpu(monkeypatch, events)
    launcher = bc.Launcher(bc.shared.TemperatureLog())
    calls: list[str] = []

    def solve() -> bc.CubieSolve:
        calls.append("solve")
        return made_up_result(RUNGS[0], 1e-3)

    assert launcher.launch("a launch", solve, None, smallest=True) is not None
    with pytest.raises(SystemExit, match="made before; nothing is repeated"):
        launcher.launch("a launch", solve, 1e-3)
    assert calls == ["solve"]

    # A launch that raised counts as made: asking again ends the process, the solve is
    # not called a second time.
    def broken() -> bc.CubieSolve:
        calls.append("broken")
        raise OSError("driver reset")

    with pytest.raises(SystemExit, match="LAUNCH FAILED"):
        launcher.launch("broken", broken, 1e-3)
    with pytest.raises(SystemExit, match="made before"):
        launcher.launch("broken", broken, 1e-3)
    assert calls == ["solve", "broken"]

    # And over a whole ladder of two algorithms every launch is made exactly once.
    events = []
    stand_in_gpu(monkeypatch, events)
    out = climb(events, StandInDevice(events), (A, B))
    assert_no_launch_twice(events)
    assert out["gpu_work"]["launches"] == len(launches(events)) == 2 * len(RUNGS)
    assert out["gpu_work"]["launches_made"] == [
        e.removeprefix("launch ") for e in launches(events)
    ]


# ------------------------------------------------- the check of every launch


def small_reference(problem: pb.DopplerProblem, n_save: int = 3) -> rf.Reference:
    """Two members over the first save points, by DOP853 from the blocks."""
    t = problem.t_eval[:n_save]
    y = np.stack(
        [
            solve_ivp(
                problem.rhs(m), (0.0, t[-1]), problem.y0[m], method="DOP853", rtol=1e-12,
                atol=1e-14, t_eval=t,
            ).y.T
            for m in range(2)
        ]
    )  # fmt: skip
    return rf.Reference(
        y=y, signal=np.zeros(n_save), swing=1.0, weights_identity=0.0, wall_s=0.0,
        wall_summed_s=0.0, counters={},
    )  # fmt: skip


def test_launch_check_judges_every_output(problem: pb.DopplerProblem) -> None:
    ref = small_reference(problem)
    kept: dict[str, Any] = {}
    check = bc.launch_check(problem, ref, 1e-5, 1e-7, kept)
    rung = bc.Rung(2, 0.02)
    good = made_up_result(rung, 1e-3)
    good = bc.CubieSolve(
        **{**vars(good), "y": ref.y.copy(), "t": np.tile(problem.t_eval[:3], (2, 1))}
    )
    record = check(A, rung, good)
    assert record["class_error_max"] == 0.0
    assert (record["bound_units"], record["signal_error_of_swing"]) == (100.0, None)
    assert kept[A] == (rung, good)

    unit = 1e-5 * np.abs(ref.y[0]).max() + 1e-7
    off = ref.y.copy()
    off[0, 2, 3] += 101.0 * unit
    with pytest.raises(SystemExit, match=r"GATE FAILED \(.*\): member 0 misses the reference"):
        check(A, rung, bc.CubieSolve(**{**vars(good), "y": off}))
    off[0, 2, 3] = ref.y[0, 2, 3] + 99.0 * unit
    assert check(A, rung, bc.CubieSolve(**{**vars(good), "y": off}))["class_error_units_max"] < 100

    late = np.tile(problem.t_eval[:3], (2, 1))
    late[1, 2] += 2e-11
    with pytest.raises(SystemExit, match="from the grid"):
        check(A, rung, bc.CubieSolve(**{**vars(good), "t": late}))
    with pytest.raises(SystemExit, match=r"cubie returned \(2, 2, 15\), expected \(2, 3, 15\)"):
        check(A, rung, bc.CubieSolve(**{**vars(good), "y": ref.y[:, :2]}))


# ------------------------------------------------ what the report is made of


def test_predicted_full_launches() -> None:
    record = {
        "algorithm": A,
        "rungs": [
            {"status": "run", "span": 0.01, "members": 1, "kernel_s_per_step": 9.0},
            {"status": "run", "span": 4.0, "members": 1, "kernel_s_per_step": 1e-4},
            {"status": "run", "span": 4.0, "members": 256, "kernel_s_per_step": 2e-4},
            {"status": bc.STATUS_NOT_RUN, "span": 4.0, "members": 561},
        ],
    }
    steps = [
        {"algorithm": A, "rtol": 1e-5, "steps_max": 401},
        {"algorithm": A, "rtol": 1e-9, "steps_max": 3750},
        {"algorithm": B, "rtol": 1e-5, "steps_max": 401},
    ]
    out = bc.predicted_full_launches(record, steps, 561)
    assert out is not None
    # From the largest whole-run rung that was launched, which here is not the whole problem.
    assert (out["from_members"], out["from_all_members"]) == (256, False)
    assert out["kernel_s_per_step"] == 2e-4
    assert [(x["rtol"], x["under_the_limit"]) for x in out["launches"]] == [
        (1e-5, True), (1e-9, False),
    ]  # fmt: skip
    assert out["launches"][0]["predicted_launch_s"] == pytest.approx(0.0802)
    assert out["launches"][1]["predicted_launch_s"] == pytest.approx(0.75)  # not under
    record["rungs"] = record["rungs"][:1]
    assert bc.predicted_full_launches(record, steps, 561) is None


def test_simulator_evidence_must_be_of_these_equations(
    eqs: bc.CubieEquations, tmp_path: Path
) -> None:
    manifest = {
        "kind": "simulator",
        "cubie": {"equations_sha256": eqs.sha256()},
        "checks": {
            "equations_as_generated": {"passed": True},
            "reference_on_simulator": {
                "algorithms": [{"algorithm": A, "passed": True}, {"algorithm": B, "passed": True}]
            },
        },
        "problem": {"n_members": 561},
        "runs": [
            {"algorithm": A, "rtol": 1e-5, "n_members": 561, "counters": {"steps_max": 401}},
            {"algorithm": A, "rtol": 1e-7, "n_members": 4, "counters": {"steps_max": 801}},
        ],
    }
    path = tmp_path / "manifest.json"

    def written(**changes: Any) -> Path:
        path.write_text(json.dumps({**manifest, **changes}), encoding="utf-8")
        return path

    evidence = bc.simulator_evidence(written(), eqs)
    # Only the runs of all classes give the slowest member of the problem.
    assert evidence["steps_of_the_slowest_member"] == [
        {"algorithm": A, "rtol": 1e-5, "steps_max": 401}
    ]
    assert evidence["checks_passed"] == {
        "equations_as_generated": True, "reference_on_simulator": True,
    }  # fmt: skip
    assert evidence["checked_algorithms"] == [A, B]
    with pytest.raises(SystemExit, match="other equations"):
        bc.simulator_evidence(written(cubie={"equations_sha256": "0" * 64}), eqs)
    with pytest.raises(SystemExit, match="not the manifest of a simulator run"):
        bc.simulator_evidence(written(kind="host"), eqs)
    failed = {**manifest["checks"], "equations_as_generated": {"passed": False}}
    with pytest.raises(SystemExit, match="did not pass"):
        bc.simulator_evidence(written(checks=failed), eqs)


def test_ladder_command_line() -> None:
    args = bc.parse_args(["ladder"])
    assert args.algorithms == ("rodas3p", "ros34pw2", "rodas5p")
    assert (args.rtol, args.atol_over_rtol) == (1e-5, 0.01)
    assert (args.expected_reservation_mib, args.solve_cool_to, args.clear_cache) == (
        4096,
        None,
        False,
    )
    assert (args.simulator_manifest, args.simulator_raw) == (None, None)
    args = bc.parse_args(
        ["ladder", "--algorithms", "rodas5p", "--solve-cool-to", "65", "--clear-cache"]
    )
    assert (args.algorithms, args.solve_cool_to, args.clear_cache) == (("rodas5p",), 65, True)
    for bad in (
        ["ladder", "--algorithms", "ros3p"],
        ["ladder", "--rtol", "0"],
        ["ladder", "--solve-cool-to", "81"],
        ["ladder", "--expected-reservation-mib", "-1"],
        ["ladder", "--atol-over-rtol", "nan"],
    ):
        with pytest.raises(SystemExit):
            bc.parse_args(bad)


# ------------------------------------------- cubie itself, on its simulator


def test_a_device_cubie_cannot_be_built_in_a_test_process(
    monkeypatch: pytest.MonkeyPatch, problem: pb.DopplerProblem, eqs: bc.CubieEquations,
    cubie: bc.Cubie,
) -> None:  # fmt: skip
    assert cubie.simulator
    with pytest.raises(RuntimeError, match="imported before its switches were set"):
        bc.Cubie(problem, eqs, simulator=False)
    # Even in a process that had not imported cubie, the simulator's switch forbids a device.
    for name in [m for m in sys.modules if m == "cubie" or m.startswith("cubie.")]:
        monkeypatch.delitem(sys.modules, name)
    with pytest.raises(RuntimeError, match="NUMBA_ENABLE_CUDASIM is set"):
        bc.Cubie(problem, eqs, simulator=False)
    assert "cubie" not in sys.modules  # the refusal came before the import


def test_the_ladder_through_cubie_on_its_simulator(
    monkeypatch: pytest.MonkeyPatch, problem: pb.DopplerProblem, cubie: bc.Cubie
) -> None:
    """The real ``CubieDevice`` and the real check, three small rungs, no stand-in device.

    The simulator is slow on batches, so the spans are two save intervals at
    most and the largest rung has two members.
    """
    events: list[str] = []
    stand_in_gpu(monkeypatch, events)
    rtol, atol = bc.LADDER_RTOL, 1e-7
    rungs = (bc.Rung(1, 0.01), bc.Rung(1, 0.02), bc.Rung(2, 0.02))
    kept: dict[str, Any] = {}
    device = bc.CubieDevice(cubie, rtol, atol)
    generated = bc.CACHE_DIR / "omnitool_ladder_doppler"
    out = bc.ladder(
        lambda: device,
        ("rodas5p",),
        rungs,
        bc.shared.TemperatureLog(),
        check=bc.launch_check(problem, small_reference(problem), rtol, atol, kept),
    )
    (record,) = out["algorithms"]
    assert [r["status"] for r in record["rungs"]] == ["run"] * 3
    assert record["compile"]["seconds"] >= 0.0
    assert isinstance(record["compile"]["kernel_was_cached"], bool)
    # One step per save interval and one more, as the ladder's tolerance promises.
    assert [r["steps_max"] for r in record["rungs"]] == [2, 3, 3]
    assert [r["linear_solves_total"] for r in record["rungs"]] == [16, 24, 48]
    assert all(r["check"]["class_error_units_max"] <= 100.0 for r in record["rungs"])
    assert all(r["chunks"] == 1 for r in record["rungs"])
    assert kept["rodas5p"][0] == rungs[-1]
    assert device.solvers == {}  # released
    assert device.settings["rodas5p"]["algorithm"] == "rodas5p"
    # The compile and the three solves all ran the one generated source: the velocity
    # stayed a parameter of the run.
    assert tuple(cubie.system.swept_parameters) == ("v",)
    assert len([p for p in generated.iterdir() if p.suffix == ".py"]) == 1
    assert out["gpu_work"]["launches"] == 3
    json.dumps(bc.jsonable(out), allow_nan=False)


def test_the_ladder_command_writes_its_manifest(
    monkeypatch: pytest.MonkeyPatch,
    problem: pb.DopplerProblem,
    eqs: bc.CubieEquations,
    cubie: bc.Cubie,
    tmp_path: Path,
) -> None:
    """``run_ladder`` from its command line to its manifest, with nothing of the device.

    The simulator's cubie stands in for the device's, three small rungs for
    the twenty, and a small reference for the cached one; ``nvidia-smi``'s
    answers are scripted. What is tested is the command itself: its checks,
    its use of the simulator's manifest, and that the manifest it writes is
    complete and strict JSON, so that a real run is not lost to its record.
    """
    events: list[str] = []
    stand_in_gpu(monkeypatch, events)
    made: list[bool] = []

    def simulator_for_the_device(p: Any, e: Any, *, simulator: bool) -> bc.Cubie:
        made.append(simulator)
        return cubie

    monkeypatch.setattr(bc, "Cubie", simulator_for_the_device)
    monkeypatch.setattr(bc, "ladder_rungs", lambda n: (bc.Rung(1, 0.01), bc.Rung(2, 0.02)))
    info = {"sha256": "0" * 64, "what": "a small stand-in reference"}
    monkeypatch.setattr(
        bc, "load_reference", lambda p, path: (small_reference(problem), np.zeros(561), info)
    )
    evidence = {
        "kind": "simulator",
        "cubie": {"equations_sha256": eqs.sha256()},
        "checks": {
            "equations_as_generated": {"passed": True},
            "reference_on_simulator": {"algorithms": [{"algorithm": "rodas5p", "passed": True}]},
        },
        "problem": {"n_members": 561},
        "runs": [
            {
                "algorithm": "rodas5p",
                "rtol": 1e-5,
                "n_members": 561,
                "counters": {"steps_max": 401},
            }
        ],
    }
    (tmp_path / "simulator.json").write_text(json.dumps(evidence), encoding="utf-8")
    out_dir = tmp_path / "ladder"
    argv = [
        "ladder", "--algorithms", "rodas5p,ros34pw2", "--out", str(out_dir), "--seed", "7",
        "--simulator-manifest", str(tmp_path / "simulator.json"),
    ]  # fmt: skip
    bc.run_ladder(argv, bc.parse_args(argv))

    assert made == [False]  # the command asks for the device, once
    text = (out_dir / "manifest.json").read_text(encoding="utf-8")
    manifest = json.loads(text, parse_constant=lambda name: pytest.fail(f"not strict: {name}"))
    for key in (
        "schema", "kind", "script", "sources_sha256", "timestamp_utc", "git", "command_line",
        "lock", "environment", "versions", "problem", "precision", "fma", "fast_math", "seed",
        "reference", "cubie", "checks", "simulator_checks", "rtol", "atol", "limits", "timing",
        "ladder", "device_memory", "gpu_work", "gpu_temperature_c", "not_run",
    ):  # fmt: skip
        assert manifest[key] is not None, key
    assert (manifest["kind"], manifest["precision"], manifest["fast_math"]) == (
        "ladder",
        "FP64",
        False,
    )
    assert (manifest["rtol"], manifest["atol"]) == (1e-5, 1e-7)
    assert manifest["command_line"]["argv"] == argv
    assert manifest["cubie"]["pin"] == bc.CUBIE_PIN
    assert manifest["cubie"]["simulator"] is True  # recorded as it was, not as it was asked
    assert manifest["cubie"]["fix_constant_parameters"] is False
    assert manifest["checks"]["equations_as_text"]["passed"]
    assert manifest["simulator_checks"]["checks_passed"]["equations_as_generated"]
    limits = manifest["limits"]
    assert (limits["launch_limit_s"], limits["max_temperature_c"]) == (0.75, 80)
    assert (limits["min_free_device_mib"], limits["expected_reservation_mib"]) == (4096, 4096)
    assert [a["algorithm"] for a in manifest["ladder"]] == ["rodas5p", "ros34pw2"]
    for record in manifest["ladder"]:
        assert [r["status"] for r in record["rungs"]] == ["run", "run"]
        assert record["settings"]["algorithm"] == record["algorithm"]
        assert record["settings"]["ftz"] is False
        assert record["compile"]["seconds"] >= 0.0
        # No rung spans the whole run here, so there is no time per step to predict from.
        assert record["predicted_full_launches"] is None
        last = record["rungs"][-1]
        assert (last["members"], last["n_save"], last["steps_max"]) == (2, 3, 3)
        assert set(last["events_s"]) >= {"kernel_chunk_0", "gpu_workload"}
        assert last["check"]["class_error_units_max"] <= 100.0
    assert manifest["gpu_work"]["launches"] == 4
    assert manifest["not_run"] == []
    assert len(manifest["gpu_temperature_c"]["solves"]) == 4
    assert sorted(p.name for p in (out_dir / "raw").iterdir()) == [
        "ladder-rodas5p-2x0.02us.npz", "ladder-ros34pw2-2x0.02us.npz",
    ]  # fmt: skip
    # The command made the one-user check before anything else.
    assert events[0] == "one-user"
    assert events[1:6] == ["one-user", "temperature", "memory", "memory", "one-user"]
    assert manifest["device_seconds"] >= 0.0
    assert all(a["compile"]["solver_seconds"] >= 0.0 for a in manifest["ladder"])
