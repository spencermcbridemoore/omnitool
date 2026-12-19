"""The cubie baseline's own checks (ADR 0011: they live here, not under ``tests/``).

They run in the baseline's environment, from this folder::

    .venv/Scripts/python -m pytest

Host only. ``conftest.py`` switches cubie to its CPU simulator and hides every
CUDA device from the process before anything is imported, and checks at the
end that the process never opened one. Nothing here is timed. The guards of
the device command are in ``test_ladder.py``.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
from pathlib import Path
from typing import Any

import bench_cubie as bc
import numpy as np
import problem as pb
import pytest
import reference as rf
import rydiqule as rq  # type: ignore[import-not-found]
from scipy.integrate import solve_ivp

HERE = Path(__file__).resolve().parent


def points(problem: pb.DopplerProblem, seed: int = 20261218) -> list[Any]:
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    return bc.random_points(problem, rng, bc.EQUATION_POINTS)


# ------------------------------------------------------------------ the problem


def test_problem_is_the_561_class_run(problem: pb.DopplerProblem) -> None:
    assert (problem.n_members, problem.n_state) == (561, 15)
    np.testing.assert_array_equal(problem.t_eval, np.linspace(0.0, 4.0, 401))
    assert sorted(problem.order.tolist()) == list(range(561))
    # Sorted by the magnitude of the Doppler shift: the resonant class, then pairs of
    # opposite velocities. RydIQule's mesh is symmetric only to rounding, so which of a
    # pair comes first follows the last bits of its velocities.
    assert np.all(np.diff(problem.shift) >= 0.0)
    assert problem.velocity[0] == 0.0
    np.testing.assert_allclose(problem.velocity[1::2], -problem.velocity[2::2], rtol=1e-13)
    assert np.all(problem.velocity[1::2] * problem.velocity[2::2] < 0.0)
    np.testing.assert_array_equal(problem.velocity, problem.mesh.velocities[problem.order, 0])
    np.testing.assert_array_equal(problem.weights, problem.mesh.weights[problem.order])
    assert problem.shift[-1] == pytest.approx(2.0 * pb.rydiqule_ladder.K_PROBE * 242.0)
    assert [float(problem.velocity[m]) for _, m in problem.picked_members()] == [0, 0.4, 1, 2]
    assert problem.params().shape == (561, 1)


def test_initial_state_is_rydiqules_steady_state_at_t0(problem: pb.DopplerProblem) -> None:
    assert pb.steady_state_deviation(problem) <= pb.STEADY_STATE_TOL
    # Not the state with the RF coupling off: that one differs on resonance.
    b = problem.blocks
    off = np.linalg.solve(b.a0, -b.c0)
    assert np.abs(off - problem.y0[0]).max() > 1e-3


def test_host_right_hand_side_is_the_blocks(problem: pb.DopplerProblem) -> None:
    rng = np.random.default_rng(1)
    for m in (0, 1, 400, 560):
        fun = problem.rhs(m)
        for _ in range(5):
            t, y = float(rng.uniform(0, 4)), rng.uniform(-1, 1, problem.n_state)
            a, c = problem.system(t, float(problem.velocity[m]))
            assert bc.relative_deviation(fun(t, y), a @ y + c) <= 1e-14


def test_signal_is_rydiqules_im_rho_01_by_label(problem: pb.DopplerProblem) -> None:
    assert (problem.signal_label, problem.signal_sign) == ("10_imag", -1.0)
    assert problem.blocks.dm_basis[problem.signal_index] == "10_imag"
    y = np.random.default_rng(2).uniform(-1, 1, (561, 3, 15))
    expected = np.tensordot(problem.weights, rq.sensor_utils.get_rho_ij(y, 0, 1).imag, axes=1)
    np.testing.assert_allclose(problem.signal(y), expected, rtol=0, atol=1e-16)


# ------------------------------------------------- the equations handed to cubie


def test_equations_reproduce_the_blocks(
    problem: pb.DopplerProblem, eqs: bc.CubieEquations
) -> None:
    record = bc.check_equation_text(problem, eqs, points(problem))
    assert record["points"] == 50
    assert record["passed"]
    assert record["worst"] <= 1e-13


def test_envelope_expression_is_the_ladders_callable(problem: pb.DopplerProblem) -> None:
    record = bc.check_envelope(problem, np.random.default_rng(3))
    assert record["passed"]
    assert record["worst_imaginary"] == 0.0
    assert problem.envelope is pb.rydiqule_ladder.rf_envelope


def test_equations_hold_every_nonzero_entry_once(
    problem: pb.DopplerProblem, eqs: bc.CubieEquations
) -> None:
    b = problem.blocks
    assert eqs.states == tuple(f"y{i:02d}" for i in range(15))
    assert len(eqs.lines) == 16
    assert eqs.lines[0].startswith("f_re = 1.0 + 0.3*sin(3.141592653589793*t)")
    # The Doppler and the real time block; the imaginary time block multiplies zero.
    used = (b.a0 != 0) | (b.b[0] != 0) | (b.b[1] != 0)
    for i, line in enumerate(eqs.lines[1:]):
        lhs, rhs = line.split(" = ")
        assert lhs == f"dy{i:02d}"
        assert [f"y{j:02d}" in rhs for j in range(15)] == used[i].tolist()
    # Every number of the blocks is in the text once, digit for digit: repr round-trips.
    in_blocks = np.concatenate([x[x != 0] for x in (b.a0, b.b[0], b.b[1], b.c0, b.d[0], b.d[1])])
    literal = re.compile(r"(?<![\w.])-?\d+\.\d+(?:e[+-]?\d+)?")
    in_text = [float(tok) for tok in literal.findall("\n".join(eqs.lines[1:]))]
    assert sorted(in_text) == sorted(in_blocks.tolist())


def test_equation_check_sees_a_wrong_number_and_a_wrong_place(
    problem: pb.DopplerProblem, eqs: bc.CubieEquations
) -> None:
    """The evaluation at 50 points is relative to the largest term, so it sees a number
    that is off by more than about 1e-10 of itself, a wrong sign and a wrong state; the
    test above holds the digits."""
    mutations = (
        ("3167.7725923697085*v)*y08", "3167.7726*v)*y08"),  # 2.4e-9 off
        ("(-2.5*f_re)*y12", "(2.5*f_re)*y12"),  # a sign
        ("(1.5707963267948966)*y07", "(1.5707963267948966)*y06"),  # a state
    )
    for old, new in mutations:
        lines = list(eqs.lines)
        assert old in lines[6], old
        lines[6] = lines[6].replace(old, new, 1)
        wrong = bc.CubieEquations(tuple(lines), eqs.states, eqs.parameter)
        assert not bc.check_equation_text(problem, wrong, points(problem))["passed"], old


# ---------------------------------------------------- cubie on its CPU simulator


def test_cubie_runs_on_its_simulator_with_its_cache_here(cubie: bc.Cubie) -> None:
    assert cubie.simulator
    assert os.environ["CUBIE_CACHE_DIR"] == str(HERE / ".cubie_cache")
    assert tuple(cubie.system.states.names) == cubie.eqs.states
    assert cubie.module.__version__ == bc.CUBIE_PIN["cubie"]
    assert bc.require_pin()["cubie-numba-cuda-mlir"] == bc.CUBIE_PIN["cubie-numba-cuda-mlir"]


def test_right_hand_side_cubie_generated_is_the_blocks(
    problem: pb.DopplerProblem, cubie: bc.Cubie
) -> None:
    record = cubie.check_generated(points(problem))
    assert record["passed"]
    assert record["worst"] <= 1e-13


@pytest.mark.parametrize("algorithm", bc.ALGORITHMS)
def test_short_solve_on_the_simulator(
    problem: pb.DopplerProblem, cubie: bc.Cubie, algorithm: str
) -> None:
    """Half a microsecond of two members against DOP853 from the blocks."""
    rtol, atol = bc.SIMULATOR_CHECK_TOL
    span, n_save = 0.5, 51
    members = np.array([0, 400])
    solver = cubie.solver(algorithm, rtol, atol)
    try:
        settings = bc.settings_record(solver)
        runs = [cubie.solve(solver, members[[i]], duration=span) for i in range(2)]
    finally:
        solver.close()
    assert settings["algorithm"] == algorithm
    assert settings["precision"] == "float64"
    assert settings["linear_correction_type"] == "lu"
    for flag, value in bc.JIT_FLAGS.items():
        assert settings[flag] is value
    json.dumps(settings, allow_nan=False)
    for m, run in zip(members, runs, strict=True):
        assert run.y.shape == (1, n_save, 15)
        assert run.t.shape == (1, n_save)
        assert bc.save_time_deviation(run.t, problem.t_eval) <= 1e-13
        assert run.status.tolist() == [0]
        assert run.steps[0] >= n_save - 1
        assert run.linear_solves[0] == bc.STAGES[algorithm] * run.steps[0]
        assert run.newton_iterations[0] == 0
        exact = solve_ivp(
            problem.rhs(int(m)), (0.0, span), problem.y0[m], method="DOP853", rtol=1e-12,
            atol=1e-14, t_eval=problem.t_eval[:n_save],
        ).y.T  # fmt: skip
        unit = rtol * np.abs(exact).max() + atol
        assert np.abs(run.y[0] - exact).max() <= bc.SIMULATOR_CHECK_UNITS * unit


def test_one_member_runs_the_code_of_the_batch(cubie: bc.Cubie) -> None:
    """A batch of one keeps the velocity a run-time parameter.

    By cubie's default a parameter that holds one value over a batch is
    compiled in, and every member alone would get generated code of its own.
    """
    generated = HERE / ".cubie_cache" / "omnitool_ladder_doppler"
    solver = cubie.solver("rodas3p", 1e-5, 1e-7)
    try:
        first = cubie.solve(solver, np.array([3]), duration=0.05)
        before = sorted(path.name for path in generated.iterdir())
        second = cubie.solve(solver, np.array([400]), duration=0.05)
        assert sorted(path.name for path in generated.iterdir()) == before
    finally:
        solver.close()
    assert tuple(cubie.system.swept_parameters) == ("v",)
    assert first.status.tolist() == second.status.tolist() == [0]
    assert not np.array_equal(first.y, second.y)


def test_ros3p_is_never_run(cubie: bc.Cubie) -> None:
    assert "ros3p" not in bc.ALGORITHMS
    assert "rosenbrock" not in bc.ALGORITHMS
    with pytest.raises(ValueError, match="the baseline runs"):
        cubie.solver("ros3p", 1e-6, 1e-8)
    with pytest.raises(SystemExit):
        bc.parse_args(["simulator", "--algorithms", "ros3p"])


# ------------------------------------------------------------ pure functions


def test_predicted_steps() -> None:
    kw = {"n_save": 401, "estimator_order": 3}
    measured = {1e-5: 401, 1e-7: 801}
    # A tolerance that was run is repeated as measured.
    assert bc.predicted_steps(measured, 1e-7, **kw) == {
        "from_rtol": 1e-7, "steps_low": 801, "steps_high": 801,
    }  # fmt: skip
    # Two steps per interval at 1e-7: the free step is in [1/2, 1) of an interval. One
    # decade tighter it shrinks by 10^(1/3) = 2.154: 3 to 5 steps per interval.
    assert bc.predicted_steps(measured, 1e-8, **kw) == {
        "from_rtol": 1e-7, "steps_low": 1201, "steps_high": 2001,
    }  # fmt: skip
    assert bc.predicted_steps(measured, 1e-9, **kw) == {
        "from_rtol": 1e-7, "steps_low": 2001, "steps_high": 4001,
    }  # fmt: skip
    # One decade looser it grows past the interval: the save grid alone limits it.
    assert bc.predicted_steps(measured, 1e-6, **kw) == {
        "from_rtol": 1e-7, "steps_low": 401, "steps_high": 401,
    }  # fmt: skip
    # Every measurement limited by the save grid: no upper end for a tighter tolerance.
    limited = {1e-4: 401, 1e-5: 401}
    assert bc.predicted_steps(limited, 1e-7, **kw) == {
        "from_rtol": 1e-5, "steps_low": 401, "steps_high": None,
    }  # fmt: skip
    assert bc.predicted_steps(limited, 1e-3, **kw)["steps_high"] == 401


def test_tolerance_units_and_clean_atol() -> None:
    y_ref = np.zeros((2, 3, 4))
    y_ref[0, 1, 2] = -0.5
    np.testing.assert_allclose(bc.tolerance_units(y_ref, 1e-6, 1e-8), [5.1e-7, 1e-8], rtol=1e-12)
    assert bc.clean_atol(1e-5, 0.01) == 1e-7
    assert bc.clean_atol(1e-9, 0.01) == 1e-11
    assert 1e-5 * 0.01 != 1e-7  # which is why


def test_accuracy_record(problem: pb.DopplerProblem) -> None:
    rng = np.random.default_rng(4)
    y_ref = rng.uniform(-1, 1, (561, 5, 15))
    signal = problem.signal(y_ref)
    ref = rf.Reference(
        y=y_ref, signal=signal, swing=float(np.ptp(signal)), weights_identity=0.0, wall_s=0.0,
        wall_summed_s=0.0, counters={},
    )  # fmt: skip
    disagreement = np.full(561, 1e-11)
    y = y_ref.copy()
    y[7, 2, 3] += 1e-6
    all_members = np.arange(561)
    record = bc.accuracy_record(problem, ref, disagreement, all_members, y)
    assert record["worst_member"] == 7
    assert record["class_error_max"] == pytest.approx(1e-6, rel=1e-6)
    assert record["worst_member_over_reference_disagreement"] == pytest.approx(1e5, rel=1e-6)
    assert len(record["class_error"]) == 561
    assert record["signal_error_of_swing"] == pytest.approx(
        1e-6 * problem.weights[7] / np.ptp(signal), rel=1e-6
    )
    # A subset has class errors and no signal.
    some = np.array([7, 9])
    partial = bc.accuracy_record(problem, ref, disagreement, some, y[some])
    assert partial["worst_member"] == 7
    assert partial["signal_error_of_swing"] is None


def test_jsonable_and_strict_manifests(tmp_path: Path) -> None:
    value = {"a": np.float64(1.5), "b": np.arange(3), "c": np.array(2.0), "d": np.float64,
             "e": (1, "x"), "f": float("nan"), 3: None}  # fmt: skip
    assert bc.jsonable(value) == {
        "a": 1.5, "b": [0, 1, 2], "c": 2.0, "d": "float64", "e": [1, "x"], "f": None, "3": None,
    }  # fmt: skip
    path = bc.write_manifest({"x": 1.0, "y": [1, 2]}, tmp_path / "out")
    assert path.read_bytes() == b'{\n  "x": 1.0,\n  "y": [\n    1,\n    2\n  ]\n}\n'
    with pytest.raises(SystemExit, match="not finite"):
        bc.write_manifest({"x": float("inf")}, tmp_path / "out2")
    assert not (tmp_path / "out2").exists()


def test_reference_cache_round_trip(problem: pb.DopplerProblem, tmp_path: Path) -> None:
    rng = np.random.default_rng(5)
    y = rng.uniform(-1, 1, (561, 2, 15))
    signal = problem.signal(y)
    ref = rf.Reference(
        y=y, signal=signal, swing=float(np.ptp(signal)), weights_identity=1e-18, wall_s=1.0,
        wall_summed_s=2.0, counters={"nfev": 3, "njev": 4, "nlu": 5},
    )  # fmt: skip
    cross = {"class_disagreement": np.full(561, 2e-11), "signal_disagreement_of_swing": 1e-9}
    # Inside the repository, as the real cache is: the record names it relative to the root.
    path = HERE / ".reference_cache" / f"test-{tmp_path.name}.npz"
    try:
        bc.save_reference(problem, ref, cross, path)
        loaded, disagreement, info = bc.load_reference(problem, path)
        np.testing.assert_array_equal(loaded.y, y)
        np.testing.assert_array_equal(loaded.signal, signal)
        assert (loaded.swing, loaded.wall_s, loaded.counters) == (ref.swing, 1.0, ref.counters)
        np.testing.assert_array_equal(disagreement, cross["class_disagreement"])
        assert info["class_disagreement_max"] == 2e-11
        assert info["read_from"].startswith("benchmarks/baselines/cubie/.reference_cache/")
        with np.load(path) as stored:
            arrays = dict(stored)
        arrays["key"] = np.array("another problem")
        np.savez(path, **arrays)
        with pytest.raises(SystemExit, match="another problem"):
            bc.load_reference(problem, path)
    finally:
        path.unlink(missing_ok=True)
    with pytest.raises(SystemExit, match="run the host command first"):
        bc.load_reference(problem, path)


def test_counting_solve_ivp_restores_rydiqules_backend() -> None:
    import rydiqule.stack_solvers.scipy_solver as backend  # type: ignore[import-not-found]

    original = backend.solve_ivp
    with rf.counting_solve_ivp() as log:
        assert backend.solve_ivp is not original
        sol = backend.solve_ivp(lambda t, y: -y, (0.0, 1.0), [1.0])
        assert log == [{"nfev": int(sol.nfev), "njev": 0, "nlu": 0}]
    assert backend.solve_ivp is original

    def failing_solve() -> None:
        with rf.counting_solve_ivp():
            raise RuntimeError("stop")

    with pytest.raises(RuntimeError, match="stop"):
        failing_solve()
    assert backend.solve_ivp is original


def test_block_sparsity_is_one_dense_block_per_class() -> None:
    pattern = rf.block_sparsity(3, 2).toarray()
    expected = np.kron(np.eye(3), np.ones((2, 2)))
    np.testing.assert_array_equal(pattern, expected)


def test_cpu_rows_are_the_two_of_stiffness_check(problem: pb.DopplerProblem) -> None:
    assert [name for name, _ in rf.CPU_ROWS] == [
        "rydiqule_rk45_default", "rydiqule_radau_block_sparsity",
    ]  # fmt: skip
    assert rf.cpu_row_kwargs(problem, "rydiqule_rk45_default") == {}
    radau = rf.cpu_row_kwargs(problem, "rydiqule_radau_block_sparsity")
    assert (radau["method"], radau["rtol"], radau["atol"]) == ("Radau", 1e-7, 1e-9)
    assert radau["jac_sparsity"].shape == (561 * 15, 561 * 15)
    # Tightened from the research script's 1e-10 / 1e-12 and 1e-11 / 1e-13 by ruling.
    assert (rf.REFERENCE_TOL, rf.CROSS_CHECK_TOL) == ((3e-14, 1e-16), (3e-14, 1e-16))
    assert rf.SPEED_CHECK_TOL == (1e-11, 1e-13)
    with pytest.raises(ValueError, match="no CPU row"):
        rf.cpu_row_kwargs(problem, "cubie")


def test_command_line() -> None:
    args = bc.parse_args(["simulator"])
    assert args.algorithms == ("rodas3p", "ros34pw2", "rodas5p")
    assert (args.rtol, args.atol_over_rtol, args.members) == ((1e-5, 1e-7), 0.01, "picked")
    assert (args.processes, args.predict, args.cpu_affinity) == (1, (), None)
    args = bc.parse_args(["host", "--cpu-affinity", "0xffff", "--force"])
    assert isinstance(args, argparse.Namespace)
    assert (args.command, args.cpu_affinity, args.force) == ("host", 0xFFFF, True)
    for bad in (["simulator", "--rtol", "0"], ["simulator", "--processes", "0"],
                ["host", "--cpu-affinity", "0"], []):  # fmt: skip
        with pytest.raises(SystemExit):
            bc.parse_args(bad)


# ------------------------------------------------- independence (ADR 0011, 0003)


def _imports(path: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module.split(".")[0])
    return names


def test_verification_layer_does_not_import_cubie() -> None:
    for name in ("problem.py", "reference.py"):
        imported = _imports(HERE / name)
        assert not imported & {"cubie", "bench_cubie", "numba_cuda_mlir", "importlib"}, name
    assert "cubie" not in _imports(HERE / "bench_cubie.py")  # only by name, inside Cubie


def test_package_and_its_tests_do_not_import_the_baseline() -> None:
    for folder in (pb.REPO / "src", pb.REPO / "tests"):
        for path in folder.rglob("*.py"):
            imported = _imports(path)
            assert not imported & {"bench_cubie", "cubie", "baselines", "reference"}, path
            assert "problem" not in imported, path  # tests/ has problems.py, not problem.py
