"""T18 — Rodas5P status codes (``docs/PHASE1_SPEC.md`` §8 and §6), and the static half of T19.

The header/enum agreement is checked by ``test_t8_status.py``; here the
reference module's own integer constants are checked against the enum.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from omnitool import Status
from omnitool.problem import AffineProblem
from omnitool.reference import rodas5p_numpy as ref
from omnitool.tableaus.rodas5p import as_arrays
from problems_affine import (
    L_BY_DELTA,
    S1,
    make_l_case,
    save_grid,
    solve_affine,
    solve_rodas5p,
)

TOLERANCES = {"fp64": (1e-7, 1e-9), "fp32": (1e-4, 1e-6)}
DTYPES = {"fp32": np.float32, "fp64": np.float64}
REFERENCE = Path(__file__).resolve().parents[1] / "src" / "omnitool" / "reference"
REFERENCE_FILE = REFERENCE / "rodas5p_numpy.py"


@pytest.mark.parametrize("launch_steps", [None, 30], ids=["usual_launches", "launches_of_30"])
def test_max_steps_reports_and_leaves_nan(
    rodas5p_backend: str, precision: str, launch_steps: int | None
) -> None:
    """``max_steps`` counts a member's attempts over all launches (spec §4.3).

    With ``max_launch_steps = 30`` the hundred attempts are spread over four
    launches on a device backend; the outcome is the same.
    """
    case = L_BY_DELTA[200.0]
    rtol, atol = TOLERANCES[precision]
    bound: dict[str, Any] = {} if launch_steps is None else {"max_launch_steps": launch_steps}
    res = solve_affine(rodas5p_backend, case, precision=precision, rtol=rtol, atol=atol,
                       max_steps=100, **bound)  # fmt: skip
    att = int(res.n_accepted[0]) + int(res.n_rejected[0])
    assert res.status[0] == Status.MAX_STEPS, f"status {Status(res.status[0]).name}"
    assert att == 100, f"{att} attempts"
    assert res.y is not None
    finite = np.all(np.isfinite(res.y[0]), axis=1)
    assert finite[0], "t0 is always reached"
    assert not finite[-1], "t_end was not reached"
    first_nan = int(np.argmin(finite))
    assert np.all(finite[:first_nan]), f"reached save times are not a prefix: {finite}"
    assert np.all(np.isnan(res.y[0, first_nan:])), f"not NaN from save index {first_nan} on"


def test_nan_initial_state(rodas5p_backend: str, precision: str) -> None:
    case = L_BY_DELTA[2.0]
    rtol, atol = TOLERANCES[precision]
    res = solve_rodas5p(
        case.problem,
        np.array([[np.nan, 0.0, -1.0]]),
        case.params[None, :],
        t_span=(0.0, case.t_end),
        t_save=save_grid(case),
        rtol=rtol,
        atol=atol,
        precision=precision,
        backend=rodas5p_backend,
    )
    att = int(res.n_accepted[0]) + int(res.n_rejected[0])
    assert res.status[0] == Status.NON_FINITE, f"status {Status(res.status[0]).name}"
    assert att <= 1, f"{att} attempts"


@pytest.mark.parametrize(
    ("case", "params"),
    [
        pytest.param(L_BY_DELTA[2.0], np.array([1.0, np.nan, 2.0]), id="L_omega_nan"),
        pytest.param(S1, np.array([np.nan, 1.0]), id="S1_gamma_nan"),
    ],
)
def test_nan_parameter(rodas5p_backend: str, precision: str, case, params: np.ndarray) -> None:
    rtol, atol = TOLERANCES[precision]
    res = solve_rodas5p(
        case.problem,
        case.y0[None, :],
        params[None, :],
        t_span=(0.0, case.t_end),
        t_save=save_grid(case),
        rtol=rtol,
        atol=atol,
        precision=precision,
        backend=rodas5p_backend,
    )
    assert res.status[0] == Status.NON_FINITE, f"status {Status(res.status[0]).name}"


def _never_called(t, p):
    raise AssertionError("coeff must not be called when n_coeff == 0")


def test_singular_step_matrix(rodas5p_backend: str, precision: str) -> None:
    """``a0 = [[v]]``, ``v = 1 / (0.5 γ)`` in the run's precision: ``M = 0`` at ``h = 0.5``."""
    dtype = DTYPES[precision]
    gamma = as_arrays(dtype)["gamma"][()]
    v = dtype(1) / (dtype(0.5) * gamma)
    problem = AffineProblem(
        name="singular_step_matrix",
        n_state=1,
        n_params=0,
        a0=np.array([[float(v)]]),  # exact in float64, so the cast back gives v again
        c0=np.zeros(1),
        b=np.zeros((0, 1, 1)),
        d=np.zeros((0, 1)),
        coeff_numpy=_never_called,
        coeff_cuda="",
    )
    rtol, atol = TOLERANCES[precision]
    res = solve_rodas5p(
        problem,
        np.ones((1, 1)),
        np.zeros((1, 0)),
        t_span=(0.0, 1.0),
        t_save=np.array([0.0, 1.0]),
        rtol=rtol,
        atol=atol,
        fixed_step=0.5,
        precision=precision,
        backend=rodas5p_backend,
    )
    assert res.status[0] == Status.SINGULAR_MATRIX, f"status {Status(res.status[0]).name}"
    assert res.n_accepted[0] == 0, f"{res.n_accepted[0]} accepted steps"


@pytest.mark.parametrize("delta", [0.0, 2.0, 20.0, 200.0])
def test_member_at_rest(rodas5p_backend: str, precision: str, delta: float) -> None:
    case = make_l_case(delta, omega=0.0)
    rtol, atol = TOLERANCES[precision]
    res = solve_affine(rodas5p_backend, case, precision=precision, rtol=rtol, atol=atol)
    assert res.status[0] == Status.SUCCESS, f"status {Status(res.status[0]).name}"
    assert res.y is not None
    y0 = case.y0.astype(DTYPES[precision])
    diff = float(np.max(np.abs(res.y[0].astype(np.float64) - y0)))
    assert np.array_equal(res.y[0], np.broadcast_to(y0, res.y[0].shape)), (
        f"y != y0 at some save time, max difference {diff:.3e}"
    )


@pytest.mark.parametrize("save_mode", ["clip", "dense"])
@pytest.mark.parametrize(
    ("t_save", "pair"),
    [
        pytest.param((0.0, 0.5, 0.5 + 1e-9, 1.0), (1, 2), id="in_the_middle"),
        pytest.param((0.0, 0.5, 1.0 - 1e-9, 1.0), (2, 3), id="at_the_end"),
    ],
)
def test_save_times_that_coincide_in_the_runs_precision(
    rodas5p_backend: str, t_save: tuple[float, ...], pair: tuple[int, int], save_mode: str
) -> None:
    """Spec T18 and §3.6: distinct in float64, equal after the cast to FP32.

    L with ``Delta = 2`` on ``t_span = (0, 1)`` at FP32 ``(1e-4, 1e-6)``:
    ``SUCCESS`` in both save modes, every row finite, and the two coinciding
    rows bitwise equal. The attempt counts (the spec measured 7 in ``"clip"``
    and 6 in ``"dense"`` on ``cpu``) are printed, not asserted.
    """
    case = L_BY_DELTA[2.0]
    grid = np.array(t_save)
    first, second = pair
    assert np.all(np.diff(grid) > 0), "the grid is strictly increasing in float64"
    assert np.float32(grid[first]) == np.float32(grid[second]), "and coincides in float32"
    res = solve_rodas5p(
        case.problem,
        case.y0[None, :],
        case.params[None, :],
        t_span=(0.0, 1.0),
        t_save=grid,
        rtol=1e-4,
        atol=1e-6,
        precision="fp32",
        backend=rodas5p_backend,
        save_mode=save_mode,
    )
    att = int(res.n_accepted[0]) + int(res.n_rejected[0])
    print(f"\nT18 coinciding save times {t_save} {save_mode} on {rodas5p_backend}: {att} attempts")
    assert res.status[0] == Status.SUCCESS, f"status {Status(res.status[0]).name}"
    assert res.y is not None
    assert res.y.dtype == np.float32
    assert np.all(np.isfinite(res.y[0])), f"rows with a non-finite entry: {res.y[0]}"
    assert res.y[0, first].tobytes() == res.y[0, second].tobytes(), (
        f"rows {first} and {second} differ: {res.y[0, first]} and {res.y[0, second]}"
    )


def test_reference_constants_match_enum() -> None:
    names = ("NOT_RUN", "SUCCESS", "MAX_STEPS", "STEP_TOO_SMALL", "NON_FINITE", "SINGULAR_MATRIX")
    assert {n: getattr(ref, n) for n in names} == {s.name: int(s) for s in Status}


# ---------------------------------------------------------------------------
# T19, static half: the reference imports only numpy, the tableau, the stdlib
# ---------------------------------------------------------------------------


def _imported_modules(path: Path) -> set[str]:
    """Absolute names of every imported module, ``from a import b`` giving ``a.b`` and ``a``."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, f"relative import in {path}"
            assert node.module is not None
            names.add(node.module)
            names.update(f"{node.module}.{alias.name}" for alias in node.names)
    return names


def test_reference_imports_only_numpy_tableau_and_stdlib() -> None:
    names = _imported_modules(REFERENCE_FILE)
    forbidden = ("omnitool.backends", "scipy", "omnitool.reference.dopri5_numpy")
    for name in names:
        assert name != "scipy", f"imports {name}"
        assert not name.startswith(forbidden), f"imports {name}"
    allowed_omnitool = {"omnitool.tableaus", "omnitool.tableaus.rodas5p"}
    for name in names:
        top = name.split(".")[0]
        if top == "numpy" or top in sys.stdlib_module_names or top == "__future__":
            continue
        assert name in allowed_omnitool, f"{REFERENCE_FILE.name} imports {name}"
