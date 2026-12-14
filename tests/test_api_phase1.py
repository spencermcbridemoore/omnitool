"""Phase 1 API validation and the backend registry (Phase 1 spec §2, §4.3, §4.4, T16(e), T21).

A call that passes validation runs on ``cpu``, which implements
``method="rodas5p"``; the inline problems are tiny, so
:func:`_passes_validation` solves them and checks that every member returns
``Status.SUCCESS``. Nothing here needs a device: what is tested on ``cuda``
is raised during validation or by the registry, or is an empty batch, which
launches nothing.
"""

from __future__ import annotations

import warnings
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

import omnitool
import omnitool.backends as backends
import omnitool.scheduling
from omnitool import AffineProblem, Problem, Status
from problems import S2
from problems_affine import DEVICE_LAUNCH_STEPS

T_SAVE = np.array([0.0, 0.5, 1.0])
N_MEMBERS = 4


def _const_coeff(t: np.floating, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.array([p[0]], dtype=p.dtype), np.zeros(1, dtype=p.dtype)


def _ramp_coeff(t: np.floating, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``g = p0 * t``: depends on ``t`` unless ``p0 == 0``."""
    return np.array([p[0] * t], dtype=p.dtype), np.array([p[0]], dtype=p.dtype)


def _affine(n_state: int = 2, coeff: Any = _const_coeff, time_dependent: bool = False):
    """A small decaying system ``y' = (a0 + g b[0]) y + g d[0]`` with one coefficient."""
    return AffineProblem(
        name="inline",
        n_state=n_state,
        n_params=1,
        a0=-np.eye(n_state),
        c0=np.zeros(n_state),
        b=-0.5 * np.eye(n_state)[None, :, :],
        d=np.ones((1, n_state)),
        coeff_numpy=coeff,
        coeff_cuda="g[0] = p[0]; dg[0] = REAL(0.0);",
        time_dependent=time_dependent,
    )


AFFINE = _affine()


def _call(problem: AffineProblem | Problem, **kw: Any) -> omnitool.BatchResult:
    n_members = kw.pop("n_members", N_MEMBERS)
    y0 = kw.pop("y0", np.zeros((n_members, problem.n_state)))
    params = kw.pop("params", np.ones((n_members, problem.n_params)))
    args: dict[str, Any] = {
        "t_span": (0.0, 1.0),
        "t_save": T_SAVE,
        "rtol": 1e-6,
        "atol": 1e-9,
        "precision": "fp64",
        "backend": "cpu",
        **kw,
    }
    if isinstance(problem, AffineProblem) and args["backend"] != "cpu":
        # Spec §8: every Rodas5P solve on a device backend carries the budget, also
        # the calls here, none of which gets as far as a launch.
        args.setdefault("max_launch_steps", DEVICE_LAUNCH_STEPS)
    return omnitool.solve_batch(problem, y0, params, **args)


def _passes_validation(problem: AffineProblem, **kw: Any) -> None:
    """The call is valid: it runs on ``cpu`` and every member returns ``SUCCESS``."""
    assert "cpu" in backends.available("rodas5p")
    res = _call(problem, **kw)
    assert np.all(res.status == Status.SUCCESS), res.status


# --------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------


def test_registry_is_keyed_by_backend_and_method() -> None:
    assert backends.METHODS == ("dopri5", "rodas5p")
    assert backends.available() == ("cpu", "cuda")
    assert backends.available("dopri5") == ("cpu", "cuda")
    assert backends.available("rodas5p") == ("cpu", "cuda")
    assert callable(backends.get("cpu"))
    assert callable(backends.get("cpu", "dopri5"))
    assert callable(backends.get("cpu", "rodas5p"))
    assert callable(backends.get("cuda", "rodas5p"))
    assert callable(backends.get_group_sums("cpu"))
    # Looked up without CuPy or a device, like every entry point.
    assert callable(backends.get_group_sums("cuda"))
    assert backends.available_group_sums() == ("cpu", "cuda")
    # Only cuda keeps a batch's observables in a store of its own (spec §4.4).
    assert backends.get_observable_store("cpu") is None
    assert callable(backends.get_observable_store("cuda"))
    # Only Rodas5P on cuda has launches to bound (ADR 0016).
    assert backends.has_bounded_launches("cuda", "rodas5p")
    assert not backends.has_bounded_launches("cpu", "rodas5p")
    assert not backends.has_bounded_launches("cuda", "dopri5")
    assert not backends.has_bounded_launches("cpu", "dopri5")


def test_registry_errors() -> None:
    with pytest.raises(ValueError, match="backend must be one of"):
        backends.get("numba")
    with pytest.raises(ValueError, match="method must be one of"):
        backends.get("cpu", "radau")
    with pytest.raises(ValueError, match="method must be one of"):
        backends.available("radau")
    with pytest.raises(ValueError, match="backend must be one of"):
        backends.get_group_sums("numba")
    with pytest.raises(ValueError, match="backend must be one of"):
        backends.get_observable_store("numba")
    with pytest.raises(ValueError, match="backend must be one of"):
        backends.has_bounded_launches("numba", "rodas5p")
    with pytest.raises(ValueError, match="method must be one of"):
        backends.has_bounded_launches("cuda", "radau")


def test_group_sums_a_backend_lacks_are_refused_before_anything_is_launched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A backend without group sums: raised by the registry, before the first chunk.

    Every backend has them since step 7 (spec §11), so the registry entry of
    ``cuda`` is taken away for this test. Nothing reaches a device.
    """
    monkeypatch.delitem(backends._GROUP_SUMS, "cuda")
    assert backends.available_group_sums() == ("cpu",)
    with pytest.raises(NotImplementedError, match="group sums on backend 'cuda'"):
        backends.get_group_sums("cuda")
    with pytest.raises(NotImplementedError, match="group sums on backend 'cuda'"):
        _call(AFFINE, backend="cuda", observables=np.eye(2), groups=np.zeros(N_MEMBERS, dtype=int))


def test_more_groups_than_the_cuda_kernel_takes_are_refused_before_the_first_chunk() -> None:
    """The device limit on the number of groups is raised when the store is made.

    That is before the first chunk and before CuPy is imported, so no member is
    integrated first and the test needs no device.
    """
    groups = np.array([0, 0, 0, 2**31])
    with pytest.raises(ValueError, match="n_groups=2147483649 exceeds 2147483647"):
        _call(AFFINE, backend="cuda", observables=np.eye(2), groups=groups)


@pytest.mark.parametrize("chunk_size", [None, 32])
def test_empty_batch_on_cuda_launches_nothing(chunk_size: int | None) -> None:
    """A batch without members needs neither CuPy nor a device, chunked or not."""
    res = _call(AFFINE, backend="cuda", n_members=0, chunk_size=chunk_size)
    assert res.y is not None
    assert res.y.shape == (0, T_SAVE.shape[0], 2)
    assert res.status.shape == (0,)
    assert res.lane_utilisation == 1.0
    assert res.launch_seconds.shape == (0,)
    assert res.group_sum_seconds == 0.0
    # Without chunk_size there is one chunk, here an empty one; with it there is none.
    assert res.chunk_launches.tolist() == ([0] if chunk_size is None else [])


@pytest.mark.parametrize("chunk_size", [None, 32])
def test_empty_batch_with_groups_on_cuda_launches_nothing(chunk_size: int | None) -> None:
    """No member, so no group: the group sums are empty, without CuPy or a device."""
    res = _call(
        AFFINE, backend="cuda", n_members=0, chunk_size=chunk_size, observables=np.eye(2),
        groups=np.zeros(0, dtype=int), weights=np.zeros(0),
    )  # fmt: skip
    assert res.obs is not None
    assert res.obs.shape == (0, T_SAVE.shape[0], 2)
    assert res.obs_grouped is not None
    assert res.obs_grouped.shape == (0, T_SAVE.shape[0], 2)
    assert res.obs_grouped.dtype == np.float64
    assert res.launch_seconds.shape == (0,)
    # No member, so nothing is summed: exactly 0 (spec §4.4).
    assert isinstance(res.group_sum_seconds, float)
    assert res.group_sum_seconds == 0.0


# --------------------------------------------------------------------------
# Method and save mode
# --------------------------------------------------------------------------


def test_rodas5p_with_problem_raises() -> None:
    with pytest.raises(ValueError, match="needs an AffineProblem"):
        _call(S2.problem, method="rodas5p", save_mode="dense")


def test_dopri5_with_affine_problem_raises() -> None:
    with pytest.raises(ValueError, match="does not run on an AffineProblem"):
        _call(AFFINE, method="dopri5")


def test_unknown_method_raises() -> None:
    with pytest.raises(ValueError, match="method must be one of"):
        _call(AFFINE, method="radau")


def test_clip_with_dopri5_raises() -> None:
    with pytest.raises(ValueError, match="not offered for method='dopri5'"):
        _call(S2.problem, save_mode="clip")


@pytest.mark.parametrize("problem", [S2.problem, AFFINE], ids=["Problem", "AffineProblem"])
def test_unknown_save_mode_raises(problem: Problem | AffineProblem) -> None:
    with pytest.raises(ValueError, match="save_mode must be one of"):
        _call(problem, save_mode="interpolate")


def test_unknown_backend_name_raises_value_error_for_affine() -> None:
    with pytest.raises(ValueError, match="backend must be one of"):
        _call(AFFINE, backend="numba")


@pytest.mark.parametrize("save_mode", [None, "clip", "dense"])
def test_affine_defaults_and_both_save_modes_are_accepted(save_mode: str | None) -> None:
    _passes_validation(AFFINE, save_mode=save_mode)
    _passes_validation(AFFINE, method="rodas5p", save_mode=save_mode)


# --------------------------------------------------------------------------
# AffineProblem blocks
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"a0": np.zeros((2, 3))}, "a0 must have shape"),
        ({"a0": np.zeros(4)}, "a0 must have shape"),
        ({"c0": np.zeros(3)}, "c0 must have shape"),
        ({"b": np.zeros((1, 2, 3))}, "b must have shape"),
        ({"b": np.zeros((2, 2))}, "b must have shape"),
        ({"d": np.zeros((1, 3))}, "d must have shape"),
        ({"d": np.zeros(2)}, "d must have shape"),
        ({"d": np.zeros((2, 2))}, "same n_coeff"),
    ],
)
def test_block_shapes_must_agree(change: dict[str, np.ndarray], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _call(replace(AFFINE, **change))


def test_zero_coefficients_are_allowed() -> None:
    problem = replace(AFFINE, b=np.zeros((0, 2, 2)), d=np.zeros((0, 2)))
    _passes_validation(problem)


def test_more_than_35_states_on_cuda_names_adr_0008() -> None:
    """Raised during validation, so it needs no device."""
    with pytest.raises(ValueError, match="ADR 0008"):
        _call(_affine(n_state=36), backend="cuda")


class _ReachedTheBackend(Exception):
    """Raised in place of a backend entry point: validation let the call through."""


def test_35_states_on_cuda_passes_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    """35 states is the limit, not beyond it; no kernel is built to show that."""

    def entry_point(*args: Any, **kwargs: Any) -> None:
        raise _ReachedTheBackend

    monkeypatch.setattr(backends, "get", lambda name, method="dopri5": entry_point)
    with pytest.raises(_ReachedTheBackend):
        _call(_affine(n_state=35), backend="cuda")


@pytest.mark.parametrize("backend_name", backends.KNOWN)
@pytest.mark.parametrize("block", ["a0", "c0", "b", "d"])
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf], ids=["nan", "inf", "-inf"])
def test_non_finite_block_raises_on_every_backend(
    backend_name: str, block: str, bad: float
) -> None:
    """Spec §2: the blocks become constants of the kernel source. Raised in validation."""
    value = np.array(getattr(AFFINE, block), dtype=np.float64)
    value.flat[value.size - 1] = bad
    with pytest.raises(ValueError, match=f"{block} must be finite"):
        _call(replace(AFFINE, **{block: value}), backend=backend_name)


@pytest.mark.parametrize("backend_name", backends.KNOWN)
@pytest.mark.parametrize("block", ["a0", "c0", "b", "d"])
def test_block_that_overflows_the_runs_precision_raises(
    backend_name: str, block: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The constants of the kernel source are the blocks as cast (spec §2).

    ``-1e39`` is finite in float64 and an infinity in float32: at FP32 it is
    refused, without the cast's overflow warning; at FP64 it passes
    validation and reaches the backend, which is replaced here so that
    nothing is solved.
    """
    value = np.array(getattr(AFFINE, block), dtype=np.float64)
    value.flat[0] = -1e39
    problem = replace(AFFINE, **{block: value})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match=f"{block} must be finite as float32"):
            _call(problem, backend=backend_name, precision="fp32", rtol=1e-4, atol=1e-6)

    def entry_point(*args: Any, **kwargs: Any) -> None:
        raise _ReachedTheBackend

    monkeypatch.setattr(backends, "get", lambda name, method="dopri5": entry_point)
    with pytest.raises(_ReachedTheBackend):
        _call(problem, backend=backend_name, precision="fp64")


# --------------------------------------------------------------------------
# sort_key and chunk_size (§4.3, T16(e))
# --------------------------------------------------------------------------


@pytest.mark.parametrize("problem", [S2.problem, AFFINE], ids=["Problem", "AffineProblem"])
def test_sort_key_with_nan_raises(problem: Problem | AffineProblem) -> None:
    key = np.array([0.0, np.nan, 1.0, 2.0])
    with pytest.raises(ValueError, match="NaN"):
        _call(problem, sort_key=key)


@pytest.mark.parametrize(
    "key", [np.zeros(3), np.zeros(5), np.zeros((4, 1)), np.zeros((2, 2))], ids=str
)
def test_sort_key_shape_raises(key: np.ndarray) -> None:
    with pytest.raises(ValueError, match="sort_key must have shape"):
        _call(AFFINE, sort_key=key)


def test_sort_key_must_be_real() -> None:
    with pytest.raises(ValueError, match="sort_key must be real"):
        _call(AFFINE, sort_key=np.zeros(N_MEMBERS, dtype=complex))


def test_sort_key_with_infinities_is_accepted() -> None:
    _passes_validation(AFFINE, sort_key=np.array([np.inf, -np.inf, 0.0, 1]))


@pytest.mark.parametrize("problem", [S2.problem, AFFINE], ids=["Problem", "AffineProblem"])
@pytest.mark.parametrize("chunk_size", [48, 0, -32, 16, 32.0, True, "32"])
def test_chunk_size_must_be_a_positive_multiple_of_32(
    problem: Problem | AffineProblem, chunk_size: Any
) -> None:
    with pytest.raises(ValueError, match="chunk_size must be a positive multiple of 32"):
        _call(problem, chunk_size=chunk_size)


@pytest.mark.parametrize("chunk_size", [32, 64, np.int64(128)])
def test_valid_chunk_size_is_accepted(chunk_size: int) -> None:
    _passes_validation(AFFINE, chunk_size=chunk_size)


# --------------------------------------------------------------------------
# max_launch_steps and the launch fields of the result (§4.3, T16(f), ADR 0016)
# --------------------------------------------------------------------------


@pytest.mark.parametrize("problem", [S2.problem, AFFINE], ids=["Problem", "AffineProblem"])
@pytest.mark.parametrize("max_launch_steps", [0, -1, 2.5, True, "7", np.float64(8.0)])
def test_max_launch_steps_must_be_a_positive_integer(
    problem: Problem | AffineProblem, max_launch_steps: Any
) -> None:
    with pytest.raises(ValueError, match="max_launch_steps must be a positive integer"):
        _call(problem, max_launch_steps=max_launch_steps)


@pytest.mark.parametrize("backend_name", backends.KNOWN)
def test_max_launch_steps_with_dopri5_is_not_implemented(backend_name: str) -> None:
    """DOPRI5 does not take it (ADR 0016). Raised before the backend is looked up."""
    with pytest.raises(NotImplementedError, match="max_launch_steps is implemented for"):
        _call(S2.problem, backend=backend_name, max_launch_steps=64)


@pytest.mark.parametrize("max_launch_steps", [1, 7, np.int64(1000)])
def test_max_launch_steps_has_no_effect_on_cpu(max_launch_steps: int) -> None:
    """On ``cpu`` the argument is validated and nothing else: there are no launches."""
    plain = _call(AFFINE)
    bounded = _call(AFFINE, max_launch_steps=max_launch_steps)
    assert np.all(bounded.status == Status.SUCCESS)
    for name in ("y", "status", "n_accepted", "n_rejected", "n_fev", "n_lu", "n_solve", "h_last"):
        assert np.array_equal(getattr(bounded, name), getattr(plain, name)), name
    assert bounded.lane_utilisation == plain.lane_utilisation
    assert bounded.chunk_launches.tolist() == [1]
    # The members make more attempts than the two small bounds allow in a launch.
    assert int(np.min(plain.n_accepted + plain.n_rejected)) > 7


@pytest.mark.parametrize("problem", [S2.problem, AFFINE], ids=["Problem", "AffineProblem"])
@pytest.mark.parametrize(("chunk_size", "n_chunks"), [(None, 1), (32, 3)])
def test_launch_fields_on_cpu(
    problem: Problem | AffineProblem, chunk_size: int | None, n_chunks: int
) -> None:
    """One launch per chunk that has members; ``launch_seconds`` is ``chunk_seconds`` (§4.3)."""
    res = _call(problem, n_members=70, chunk_size=chunk_size)
    assert res.chunk_launches.dtype == np.int32
    assert res.launch_seconds.dtype == np.float64
    assert res.chunk_launches.tolist() == [1] * n_chunks
    assert res.launch_seconds.shape == (n_chunks,)
    assert np.array_equal(res.launch_seconds, res.chunk_seconds)
    assert np.all(res.launch_seconds > 0)


@pytest.mark.parametrize("problem", [S2.problem, AFFINE], ids=["Problem", "AffineProblem"])
@pytest.mark.parametrize("chunk_size", [None, 32])
def test_launch_fields_of_an_empty_batch_on_cpu(
    problem: Problem | AffineProblem, chunk_size: int | None
) -> None:
    """A chunk without members has no launch (§4.3)."""
    res = _call(problem, n_members=0, chunk_size=chunk_size)
    assert res.chunk_launches.tolist() == ([0] if chunk_size is None else [])
    assert res.launch_seconds.shape == (0,)
    assert res.chunk_seconds.shape == res.chunk_launches.shape


@pytest.mark.parametrize("problem", [S2.problem, AFFINE], ids=["Problem", "AffineProblem"])
def test_group_sum_seconds_is_zero_without_groups(problem: Problem | AffineProblem) -> None:
    """Spec §2, §4.4: without ``groups`` the field is exactly 0, for both methods."""
    res = _call(problem)
    assert isinstance(res.group_sum_seconds, float)
    assert res.group_sum_seconds == 0.0
    if isinstance(problem, AffineProblem):
        observed = _call(problem, observables=np.eye(2))
        assert observed.obs_grouped is None
        assert observed.group_sum_seconds == 0.0


@pytest.mark.parametrize("weights", [None, np.array([0.5, 1.0, 2.0, 4.0])], ids=["unit", "given"])
def test_group_sum_seconds_on_cpu(weights: np.ndarray | None) -> None:
    """Spec §4.4: with ``groups`` it is the time of the host loop, finite and positive."""
    res = _call(AFFINE, observables=np.eye(2), groups=np.array([0, 1, 0, 1]), weights=weights)
    assert res.obs_grouped is not None
    assert isinstance(res.group_sum_seconds, float)
    assert np.isfinite(res.group_sum_seconds)
    assert res.group_sum_seconds > 0.0


@pytest.mark.parametrize("chunk_size", [None, 32])
def test_group_sum_seconds_of_an_empty_batch_on_cpu(chunk_size: int | None) -> None:
    """A batch without members has no host loop: exactly 0, with ``groups`` given."""
    res = _call(
        AFFINE, n_members=0, chunk_size=chunk_size, observables=np.eye(2),
        groups=np.zeros(0, dtype=int),
    )  # fmt: skip
    assert res.obs_grouped is not None
    assert res.obs_grouped.shape == (0, T_SAVE.shape[0], 2)
    assert isinstance(res.group_sum_seconds, float)
    assert res.group_sum_seconds == 0.0


# --------------------------------------------------------------------------
# Observables, save_state, groups and weights (§4.4)
# --------------------------------------------------------------------------

W = np.array([[1.0, 0.0], [0.5, 0.5]])
GROUPS = np.array([0, 1, 0, 2])


def test_save_state_false_without_observables_raises() -> None:
    with pytest.raises(ValueError, match="save_state=False needs observables"):
        _call(AFFINE, save_state=False)


def test_groups_without_observables_raises() -> None:
    with pytest.raises(ValueError, match="groups needs observables"):
        _call(AFFINE, groups=GROUPS)


def test_weights_without_groups_raises() -> None:
    with pytest.raises(ValueError, match="weights needs groups"):
        _call(AFFINE, observables=W, weights=np.ones(N_MEMBERS))


@pytest.mark.parametrize(
    "observables",
    [np.zeros((0, 2)), np.zeros(2), np.zeros((1, 3)), np.zeros((1, 2, 1))],
    ids=["no_rows", "1d", "wrong_n_state", "3d"],
)
def test_observables_shape_raises(observables: np.ndarray) -> None:
    with pytest.raises(ValueError, match="observables must have shape"):
        _call(AFFINE, observables=observables)


@pytest.mark.parametrize("backend_name", backends.KNOWN)
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf], ids=["nan", "inf", "-inf"])
def test_non_finite_observables_raise_on_every_backend(backend_name: str, bad: float) -> None:
    """Spec §2: ``W`` becomes constants of the kernel source. Raised in validation.

    So no backend is looked up and, on ``cuda``, nothing reaches a device.
    """
    w = np.eye(2)
    w[1, 0] = bad
    with pytest.raises(ValueError, match="observables must be finite"):
        _call(AFFINE, backend=backend_name, observables=w)
    with pytest.raises(ValueError, match="observables must be finite"):
        _call(
            AFFINE, backend=backend_name, observables=w, save_state=False,
            groups=np.zeros(N_MEMBERS, dtype=int),
        )  # fmt: skip


@pytest.mark.parametrize("backend_name", backends.KNOWN)
def test_observables_that_overflow_the_runs_precision_raise(
    backend_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The constants of the kernel source are the observables as cast (spec §2).

    ``-1e39`` is finite in float64 and an infinity in float32: at FP32 it is
    refused, without the cast's overflow warning and before its lossy-cast
    warning; at FP64 it passes validation and reaches the backend, which is
    replaced here so that nothing is solved.
    """
    w = np.eye(2)
    w[0, 1] = -1e39
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="observables must be finite as float32"):
            _call(
                AFFINE, backend=backend_name, precision="fp32", rtol=1e-4, atol=1e-6,
                observables=w,
            )  # fmt: skip

    def entry_point(*args: Any, **kwargs: Any) -> None:
        raise _ReachedTheBackend

    monkeypatch.setattr(backends, "get", lambda name, method="dopri5": entry_point)
    with pytest.raises(_ReachedTheBackend):
        _call(AFFINE, backend=backend_name, precision="fp64", observables=w)


def test_observables_must_be_real() -> None:
    with pytest.raises(ValueError, match="observables must be real"):
        _call(AFFINE, observables=W.astype(complex))


def test_negative_group_raises() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        _call(AFFINE, observables=W, groups=np.array([0, -1, 0, 1]))


def test_groups_must_be_integer() -> None:
    with pytest.raises(ValueError, match="integer dtype"):
        _call(AFFINE, observables=W, groups=GROUPS.astype(np.float64))


def test_groups_shape_raises() -> None:
    with pytest.raises(ValueError, match="groups must have shape"):
        _call(AFFINE, observables=W, groups=GROUPS[:3])


def test_weights_shape_raises() -> None:
    with pytest.raises(ValueError, match="weights must have shape"):
        _call(AFFINE, observables=W, groups=GROUPS, weights=np.ones(3))


def test_weights_must_be_real() -> None:
    with pytest.raises(ValueError, match="weights must be real"):
        _call(AFFINE, observables=W, groups=GROUPS, weights=np.ones(N_MEMBERS, dtype=complex))


def test_full_output_request_passes_validation() -> None:
    _passes_validation(
        AFFINE, observables=W, save_state=False, groups=GROUPS, weights=np.ones(N_MEMBERS)
    )
    _passes_validation(AFFINE, observables=W, groups=GROUPS)


@pytest.mark.parametrize(
    "kw",
    [
        {"observables": W},
        {"observables": W, "save_state": False},
        {"observables": W, "groups": GROUPS},
        {"observables": W, "groups": GROUPS, "weights": np.ones(N_MEMBERS)},
    ],
    ids=["observables", "no_state", "groups", "weights"],
)
def test_outputs_with_dopri5_are_not_implemented(kw: dict[str, Any]) -> None:
    with pytest.raises(NotImplementedError, match="method='rodas5p' only"):
        _call(S2.problem, **kw)


def test_output_validation_precedes_dopri5_not_implemented() -> None:
    with pytest.raises(ValueError, match="observables must have shape"):
        _call(S2.problem, observables=np.zeros((1, 3)))


# --------------------------------------------------------------------------
# time_dependent=False (§2, T21)
# --------------------------------------------------------------------------


@pytest.mark.parametrize("backend_name", backends.KNOWN)
def test_t21_time_dependent_g_with_flag_off_raises_on_every_backend(backend_name: str) -> None:
    problem = _affine(coeff=_ramp_coeff, time_dependent=False)
    with pytest.raises(ValueError, match="time_dependent=False"):
        _call(problem, backend=backend_name)


def test_constant_g_with_flag_off_passes_validation() -> None:
    _passes_validation(_affine(coeff=_const_coeff, time_dependent=False))


def test_time_dependent_g_with_flag_on_is_not_checked() -> None:
    _passes_validation(_affine(coeff=_ramp_coeff, time_dependent=True))


def test_nan_parameter_is_not_the_checks_business() -> None:
    """The NaN reaches the solver, which ends that member with ``NON_FINITE`` (T18)."""
    params = np.ones((N_MEMBERS, 1))
    params[1, 0] = np.nan
    res = _call(_affine(coeff=_const_coeff, time_dependent=False), params=params)
    assert res.status[1] == Status.NON_FINITE
    assert np.all(res.status[[0, 2, 3]] == Status.SUCCESS)


@pytest.mark.parametrize(("member", "checked"), [(15, True), (16, False)])
def test_only_the_first_16_members_are_checked(member: int, checked: bool) -> None:
    params = np.zeros((20, 1))
    params[member, 0] = 1.0  # g = p0 * t varies in time only for this member
    problem = _affine(coeff=_ramp_coeff, time_dependent=False)
    kw: dict[str, Any] = {"n_members": 20, "params": params}
    if checked:
        with pytest.raises(ValueError, match="member 15"):
            _call(problem, **kw)
    else:
        _passes_validation(problem, **kw)


def test_check_sees_the_callers_float64_parameters() -> None:
    """At FP32 the check evaluates the caller's float64 values, not the cast ones.

    The check makes the first two calls per member (``t0`` and ``t_end``); the
    solver's calls that follow are in the run's precision.
    """
    seen: list[np.dtype] = []

    def coeff(t: np.floating, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        seen.append(p.dtype)
        return _const_coeff(t, p)

    _passes_validation(
        _affine(coeff=coeff, time_dependent=False), precision="fp32", rtol=1e-4, atol=1e-6
    )
    n_check = 2 * N_MEMBERS
    assert len(seen) > n_check
    assert all(dt == np.float64 for dt in seen[:n_check])
    assert all(dt == np.float32 for dt in seen[n_check:])


def test_complex_block_raises() -> None:
    with pytest.raises(ValueError, match="a0 must be real"):
        _call(replace(AFFINE, a0=1j * np.eye(2)))


def _never_called(t: np.floating, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    raise AssertionError("coeff_numpy must not be called when n_coeff == 0")


def test_zero_coefficients_never_call_coeff_in_validation() -> None:
    """Spec §2: with ``n_coeff == 0`` the coefficient function is never called."""
    problem = replace(
        AFFINE,
        b=np.zeros((0, 2, 2)),
        d=np.zeros((0, 2)),
        coeff_numpy=_never_called,
        time_dependent=False,
    )
    _passes_validation(problem)


def test_integer_sort_key_is_not_rounded(monkeypatch: pytest.MonkeyPatch) -> None:
    """``sort_key`` reaches the argsort in its own dtype (spec §4.3)."""
    seen: list[np.ndarray] = []
    real = omnitool.scheduling.launch_order

    def spy(sort_key: np.ndarray | None, n_members: int) -> np.ndarray:
        assert sort_key is not None
        seen.append(sort_key)
        return real(sort_key, n_members)

    monkeypatch.setattr(omnitool.scheduling, "launch_order", spy)
    big = 2**62
    key = np.array([big + 1, big, big + 3, big + 2], dtype=np.int64)
    res = omnitool.solve_batch(
        S2.problem,
        np.tile(S2.y0, (4, 1)),
        np.zeros((4, 0)),
        t_span=(0.0, 1.0),
        t_save=T_SAVE,
        rtol=1e-4,
        atol=1e-6,
        backend="cpu",
        sort_key=key,
    )
    assert seen[0].dtype == np.int64
    assert np.all(res.status == 0)
