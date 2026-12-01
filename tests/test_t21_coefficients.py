"""T21 — coefficient check (``docs/PHASE1_SPEC.md`` §2 and §8).

``check_coefficients`` passes on S1, Q, PR and D at 64 times uniform on
``[0, T]`` (seed 0), and raises ``ValueError`` naming coefficient 2 when
S1's ``dg`` is replaced by ``(0, 0, 4.5 sin(1.5 t))``. With
``time_dependent=False`` set on S1, ``solve_batch`` raises ``ValueError`` on
every backend: the check is host validation, so it needs neither a device
nor a backend that implements the method.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

import omnitool
import omnitool.backends
import problems_affine as pa
from omnitool import check_coefficients
from omnitool.problem import AffineProblem

GROUPS: dict[str, tuple[pa.AffineCase, ...]] = {
    "S1": (pa.S1,),
    "Q": (pa.Q,),
    "PR": pa.PR_CASES,
    "D": pa.D_CASES,
}


@pytest.mark.parametrize("name", list(GROUPS))
def test_passes_on_spec_problems(name: str) -> None:
    cases = GROUPS[name]
    _, params = pa.batch(cases)
    t = np.random.default_rng(0).uniform(0.0, cases[0].t_end, 64)
    assert check_coefficients(cases[0].problem, params, t) is None


def _wrong_s1_coeff(t, p):
    g, _ = pa.s1_coeff(t, p)
    r = p.dtype.type
    t = r(t)
    dg = np.array([r(0.0), r(0.0), r(4.5) * np.sin(r(1.5) * t)], dtype=p.dtype)
    return g, dg


def test_wrong_derivative_raises_naming_coefficient_2() -> None:
    bad = dataclasses.replace(pa.S1.problem, coeff_numpy=_wrong_s1_coeff)
    t = np.random.default_rng(0).uniform(0.0, pa.S1.t_end, 64)
    with pytest.raises(ValueError, match=r"coefficient k=2\b"):
        check_coefficients(bad, pa.S1.params, t)


def _never_called(t, p):
    raise AssertionError("coeff_numpy must not be called when n_coeff == 0")


def test_no_coefficients_returns_without_calling() -> None:
    problem = AffineProblem(
        name="no_coeff",
        n_state=2,
        n_params=1,
        a0=-np.eye(2),
        c0=np.zeros(2),
        b=np.zeros((0, 2, 2)),
        d=np.zeros((0, 2)),
        coeff_numpy=_never_called,
        coeff_cuda="",
    )
    assert check_coefficients(problem, np.ones((3, 1)), np.linspace(0, 1, 5)) is None


def test_scalar_time_and_one_dimensional_params() -> None:
    assert check_coefficients(pa.S1.problem, pa.S1.params, 0.3) is None
    assert check_coefficients(pa.Q.problem, np.zeros(0), 2.0) is None


def _nan_coeff(t, p):
    g, dg = pa.s1_coeff(t, p)
    g[1] = np.nan
    return g, dg


def test_non_finite_comparison_raises() -> None:
    bad = dataclasses.replace(pa.S1.problem, coeff_numpy=_nan_coeff)
    with pytest.raises(ValueError, match=r"coefficient k=1\b"):
        check_coefficients(bad, pa.S1.params, 1.0)


def test_error_names_member_and_time() -> None:
    bad = dataclasses.replace(pa.S1.problem, coeff_numpy=_wrong_s1_coeff)
    params = np.array([[1.0, 1.0], [2.0, 0.5]])
    with pytest.raises(ValueError, match=r"member 0 at t=1\.0"):
        check_coefficients(bad, params, np.array([1.0]))


def test_wrong_parameter_count_raises() -> None:
    with pytest.raises(ValueError, match="columns"):
        check_coefficients(pa.S1.problem, np.ones((2, 3)), 0.0)


@pytest.mark.parametrize("backend_name", omnitool.backends.KNOWN)
@pytest.mark.parametrize("precision_name", ["fp32", "fp64"])
def test_time_dependent_false_on_s1_raises(backend_name: str, precision_name: str) -> None:
    """T21, third part: ``g`` of S1 differs between ``t0`` and ``t_end``."""
    frozen = dataclasses.replace(pa.S1.problem, time_dependent=False)
    with pytest.raises(ValueError, match="time_dependent=False"):
        omnitool.solve_batch(
            frozen,
            pa.S1.y0[None, :],
            pa.S1.params[None, :],
            t_span=(0.0, pa.S1.t_end),
            t_save=pa.save_grid(pa.S1),
            rtol=1e-4,
            atol=1e-6,
            precision=precision_name,
            backend=backend_name,
        )
