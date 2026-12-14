"""T22 — observables and group sums (``docs/PHASE1_SPEC.md`` §4.4, §8, ADR 0012).

On the D batch of T16(a), both precisions, with T22's random ``W`` of shape
``(2, n_state)`` (seed 0):

- ``|obs - y W^T| <= n_state * eps * (|y| |W|^T)`` elementwise, evaluated in
  float64 from the returned ``y`` and the ``W`` actually passed;
- ``obs`` with ``save_state=False`` is bitwise equal to ``obs`` with
  ``save_state=True``, and ``result.y is None``;
- ``group_sum_seconds`` is finite and positive with ``groups`` and exactly 0
  without;
- with ``groups = i mod 4`` and weights uniform on ``[0, 1)`` (seed 1):
  ``obs_grouped`` is bitwise independent of ``sort_key``; it equals a
  sequential float64 host sum in caller order to
  ``<= n_g * eps * sum|w obs|`` per element; after a permutation of the
  caller's members (groups and weights with them) it changes by at most the
  same bound.

Plus small direct tests of the group-sum semantics of §4.4 and of the lossy
cast warning for ``observables`` and ``weights``.

The first two assertions pass no ``groups`` and run on every backend that
implements Rodas5P. Every test that passes ``groups`` takes the
``group_sum_backend`` fixture, over the backends that have group sums (spec
§8): ``cpu``, and ``cuda`` since step 7 of the order of work (§11).
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import batches_rodas5p as br
import problems_affine as pa
from omnitool import BatchResult, Status


def _ratio(diff: np.ndarray, bound: np.ndarray) -> float:
    """Largest ``diff / bound``; an element with a zero bound must have a zero difference."""
    assert np.all(diff[bound == 0] == 0), "nonzero difference where the bound is zero"
    pos = bound > 0
    return float(np.max(diff[pos] / bound[pos])) if np.any(pos) else 0.0


def _host_group_sums(
    obs: np.ndarray, groups: np.ndarray, weights: np.ndarray, n_groups: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sequential float64 sum in caller order, ``sum|w obs|`` and the group sizes."""
    obs64 = obs.astype(np.float64)
    w64 = weights.astype(np.float64)
    total = np.zeros((n_groups, *obs.shape[1:]))
    absolute = np.zeros_like(total)
    for m in range(obs.shape[0]):
        total[groups[m]] += w64[m] * obs64[m]
        absolute[groups[m]] += np.abs(w64[m] * obs64[m])
    sizes = np.bincount(groups, minlength=n_groups)
    return total, absolute, sizes


@pytest.mark.slow
def test_t22_observables_on_d_batch(rodas5p_backend: str, precision: str) -> None:
    dtype = br.DTYPES[precision]
    eps = float(np.finfo(dtype).eps)
    batch = br.d_batch(dtype)
    n_state = batch.problem.n_state
    w = br.observables(n_state, dtype)

    full = br.solve(batch, rodas5p_backend, precision, observables=w)
    assert np.all(full.status == Status.SUCCESS)
    assert full.y is not None
    assert full.obs is not None
    assert full.obs_grouped is None
    assert isinstance(full.group_sum_seconds, float)
    assert full.group_sum_seconds == 0.0  # without groups: exactly 0 (spec T22)
    assert full.obs.shape == (br.N_MEMBERS, batch.t_save.shape[0], 2)
    assert full.obs.dtype == np.dtype(dtype)

    # obs against y W^T in float64.
    y64 = full.y.astype(np.float64)
    w64 = w.astype(np.float64)
    obs_err = np.abs(full.obs.astype(np.float64) - y64 @ w64.T)
    obs_bound = n_state * eps * (np.abs(y64) @ np.abs(w64).T)
    obs_ratio = _ratio(obs_err, obs_bound)
    print(f"T22 {precision} on {rodas5p_backend}: obs {obs_ratio:.3g} of its bound")
    assert obs_ratio <= 1.0, f"obs: {obs_ratio:.3g} of n_state * eps * (|y| |W|^T)"

    # save_state=False.
    no_state = br.solve(batch, rodas5p_backend, precision, observables=w, save_state=False)
    assert no_state.y is None
    assert no_state.obs is not None
    assert no_state.group_sum_seconds == 0.0
    assert np.array_equal(no_state.obs, full.obs), "obs depends on save_state"
    for name in br.PER_MEMBER:
        if name not in ("y", "obs"):
            assert np.array_equal(getattr(no_state, name), getattr(full, name)), name


@pytest.mark.slow
def test_t22_group_sums_on_d_batch(group_sum_backend: str, precision: str) -> None:
    dtype = br.DTYPES[precision]
    eps = float(np.finfo(dtype).eps)
    batch = br.d_batch(dtype)
    w = br.observables(batch.problem.n_state, dtype)
    groups = br.groups()
    weights = br.weights(dtype)
    out = {"observables": w, "groups": groups, "weights": weights}

    full = br.solve(batch, group_sum_backend, precision, **out)
    assert np.all(full.status == Status.SUCCESS)
    assert full.obs is not None
    assert full.obs_grouped is not None
    assert full.obs_grouped.shape == (br.N_GROUPS, batch.t_save.shape[0], 2)
    assert full.obs_grouped.dtype == np.dtype(dtype)
    # With groups: finite and positive (spec T22).
    assert isinstance(full.group_sum_seconds, float)
    assert np.isfinite(full.group_sum_seconds)
    assert full.group_sum_seconds > 0.0

    # obs_grouped is bitwise independent of sort_key.
    by_shift = br.solve(batch, group_sum_backend, precision, sort_key=batch.shift, **out)
    assert by_shift.obs_grouped is not None
    assert np.isfinite(by_shift.group_sum_seconds)
    assert by_shift.group_sum_seconds > 0.0
    assert by_shift.obs_grouped.dtype == full.obs_grouped.dtype
    assert by_shift.obs_grouped.shape == full.obs_grouped.shape
    assert by_shift.obs_grouped.tobytes() == full.obs_grouped.tobytes(), (
        "obs_grouped depends on sort_key"
    )

    # obs_grouped against a sequential float64 host sum in caller order.
    host, absolute, sizes = _host_group_sums(full.obs, groups, weights, br.N_GROUPS)
    assert np.all(sizes == br.N_MEMBERS // br.N_GROUPS)
    sum_bound = sizes[:, None, None] * eps * absolute
    host_ratio = _ratio(np.abs(full.obs_grouped.astype(np.float64) - host), sum_bound)
    assert host_ratio <= 1.0, (
        f"obs_grouped vs host sum: {host_ratio:.3g} of n_g * eps * sum|w obs|"
    )

    # A permutation of the caller's members, groups and weights permuted with them.
    perm = np.random.default_rng(0).permutation(br.N_MEMBERS)
    permuted = br.solve(batch, group_sum_backend, precision, perm=perm, **out)
    assert permuted.obs_grouped is not None
    assert np.isfinite(permuted.group_sum_seconds)
    assert permuted.group_sum_seconds > 0.0
    perm_diff = np.abs(
        permuted.obs_grouped.astype(np.float64) - full.obs_grouped.astype(np.float64)
    )
    perm_ratio = _ratio(perm_diff, sum_bound)
    print(
        f"T22 {precision} on {group_sum_backend}: obs_grouped vs host sum {host_ratio:.3g}, "
        f"after a permutation "
        f"{perm_ratio:.3g} of n_g * eps * sum|w obs| "
        f"(n_g = {int(sizes[0])}; spec 0.006 for 561-member sums); group_sum_seconds "
        f"{1e6 * full.group_sum_seconds:.1f}, {1e6 * by_shift.group_sum_seconds:.1f} and "
        f"{1e6 * permuted.group_sum_seconds:.1f} us"
    )
    assert perm_ratio <= 1.0, f"permuted obs_grouped: {perm_ratio:.3g} of n_g * eps * sum|w obs|"


# --------------------------------------------------------------------------
# Small direct tests on problem L (a few dozen steps per member)
# --------------------------------------------------------------------------

L_PROBLEM = pa.L_CASES[0].problem
L_T_SAVE = pa.save_grid(pa.L_CASES[0])


def _l_members(deltas: list[float], dtype: type[np.floating]) -> tuple[np.ndarray, np.ndarray]:
    y0 = np.tile(pa.L_CASES[0].y0, (len(deltas), 1)).astype(dtype)
    params = np.array([[1.0, 1.0, d] for d in deltas]).astype(dtype)
    return y0, params


def _solve_l(
    backend: str, precision: str, y0: np.ndarray, params: np.ndarray, **kw: object
) -> BatchResult:
    rtol, atol = br.TOLERANCES[precision]
    return pa.solve_rodas5p(
        L_PROBLEM,
        y0,
        params,
        t_span=(0.0, 10.0),
        t_save=L_T_SAVE,
        rtol=rtol,
        atol=atol,
        precision=precision,
        backend=backend,
        **kw,  # type: ignore[arg-type]
    )


@pytest.mark.parametrize("failure", ["nan_parameter", "max_steps"])
def test_failed_member_contributes_nan(
    group_sum_backend: str, precision: str, failure: str
) -> None:
    dtype = br.DTYPES[precision]
    if failure == "nan_parameter":
        y0, params = _l_members([0.0, 0.0, 0.0, 0.0], dtype)
        params[1, 1] = np.nan
        kw: dict[str, object] = {}
    else:  # Delta = 200 needs thousands of attempts, Delta = 0 about 55 (T17)
        y0, params = _l_members([0.0, 200.0, 0.0, 0.0], dtype)
        kw = {"max_steps": 100}
    groups = np.array([0, 0, 1, 1])
    w = br.observables(L_PROBLEM.n_state, dtype)
    res = _solve_l(
        group_sum_backend, precision, y0, params, observables=w, groups=groups,
        weights=np.ones(4, dtype=dtype), **kw,
    )  # fmt: skip
    assert res.status[1] != Status.SUCCESS
    assert np.all(res.status[[0, 2, 3]] == Status.SUCCESS)
    assert res.obs is not None
    assert res.obs_grouped is not None
    bad = np.isnan(res.obs[1])
    assert np.any(bad), "the failed member has no NaN observable"
    assert np.all(np.isnan(res.obs_grouped[0][bad])), "the failed member's NaN is lost"
    assert np.all(np.isfinite(res.obs_grouped[0][~bad]))
    assert np.all(np.isfinite(res.obs_grouped[1]))


def test_groups_without_weights_is_unit_weights_and_empty_group_is_zero(
    group_sum_backend: str, precision: str
) -> None:
    dtype = br.DTYPES[precision]
    y0, params = _l_members([0.0, 2.0, 0.0, 2.0], dtype)
    w = br.observables(L_PROBLEM.n_state, dtype)
    groups = np.array([0, 2, 0, 2])  # group 1 has no member
    unweighted = _solve_l(group_sum_backend, precision, y0, params, observables=w, groups=groups)
    unit = _solve_l(
        group_sum_backend, precision, y0, params, observables=w, groups=groups,
        weights=np.ones(4, dtype=dtype),
    )  # fmt: skip
    assert np.all(unweighted.status == Status.SUCCESS)
    assert unweighted.obs_grouped is not None
    assert unit.obs_grouped is not None
    assert unweighted.obs_grouped.shape == (3, L_T_SAVE.shape[0], 2)
    assert np.array_equal(unweighted.obs_grouped, unit.obs_grouped)
    assert np.all(unweighted.obs_grouped[1] == 0)
    assert np.all(np.isfinite(unweighted.obs_grouped))
    assert np.any(unweighted.obs_grouped[0] != 0)


def test_lossy_cast_of_observables_and_weights_warns_but_blocks_do_not(
    group_sum_backend: str,
) -> None:
    """At FP32: float64 ``observables`` and ``weights`` warn; the shared blocks never do."""
    case = pa.D_CASES[-1]  # s = 2: about 41 attempts at FP32 (T17)
    problem = case.problem
    assert not np.array_equal(problem.a0.astype(np.float32).astype(np.float64), problem.a0)
    y0 = case.y0[None, :].astype(np.float32)
    params = case.params[None, :].astype(np.float32)
    w64 = br.observables(problem.n_state, np.float64)
    weights64 = np.array([0.1])
    args = {
        "t_span": (0.0, case.t_end),
        "t_save": pa.save_grid(case),
        "rtol": 1e-4,
        "atol": 1e-6,
        "precision": "fp32",
        "backend": group_sum_backend,
        "groups": np.array([0]),
    }
    with pytest.warns(UserWarning, match="loses information") as record:
        pa.solve_rodas5p(problem, y0, params, observables=w64, weights=weights64, **args)
    messages = [str(r.message) for r in record]
    assert any("observables loses information" in m for m in messages), messages
    assert any("weights loses information" in m for m in messages), messages

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = pa.solve_rodas5p(
            problem, y0, params, observables=w64.astype(np.float32),
            weights=weights64.astype(np.float32), **args,
        )  # fmt: skip
    assert res.status[0] == Status.SUCCESS
