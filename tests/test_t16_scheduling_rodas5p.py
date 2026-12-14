"""T16 (a), (b), (d), (e), (f) — batch-order and scheduling invariance for Rodas5P.

``docs/PHASE1_SPEC.md`` §4.3, §8, ADRs 0010, 0014 and 0016. Part (c) (the
pure ``lane_utilisation`` function) is in ``tests/test_scheduling.py``; the
DOPRI5 sentence of (e) is in ``tests/test_t16_scheduling_dopri5.py``;
``chunk_size`` 48 and 0 raising, and the values of ``max_launch_steps`` that
raise, are in ``tests/test_api_phase1.py``.

The batches, ``W``, groups and weights come from ``tests/batches_rodas5p.py``.
Assertions that share solves live in one test function. (e) and (f) pass
``groups``, so they take the ``group_sum_backend`` fixture, over the backends
that have group sums (spec §8): each asserts its per-member outputs and
``obs_grouped`` on the same solves, as the spec words it.

On a device backend every solve here carries the launch budget of spec §8
(``max_launch_steps = 256``) except those of (f), which state their own.
"""

from __future__ import annotations

import numpy as np
import pytest

import batches_rodas5p as br
from omnitool import BatchResult, Status, scheduling

D_ATTEMPTS_PER_SHIFT_SPEC = (113, 404, 271, 72, 43)
"""Spec T16(d): the measured FP64 attempts per shift, reported next to ours."""


def _assert_same_members(a: BatchResult, b: BatchResult, what: str) -> None:
    for name in br.PER_MEMBER:
        x, y = getattr(a, name), getattr(b, name)
        if x is None or y is None:
            assert x is None, f"{what}: {name}"
            assert y is None, f"{what}: {name}"
            continue
        assert np.array_equal(x, y, equal_nan=True), f"{what}: {name} differs"


def _assert_same_group_sums(a: BatchResult, b: BatchResult, what: str) -> None:
    """``obs_grouped`` holds the same bits in both results."""
    x, y = a.obs_grouped, b.obs_grouped
    assert x is not None, what
    assert y is not None, what
    assert x.dtype == y.dtype, f"{what}: obs_grouped dtype differs"
    assert x.shape == y.shape, f"{what}: obs_grouped shape differs"
    assert x.tobytes() == y.tobytes(), f"{what}: obs_grouped differs"


def _unpermute(res: BatchResult, perm: np.ndarray) -> dict[str, np.ndarray | None]:
    inv = np.argsort(perm)
    return {
        name: (None if getattr(res, name) is None else getattr(res, name)[inv])
        for name in br.PER_MEMBER
    }


def _assert_permutation_invariant(
    direct: BatchResult, permuted: BatchResult, perm: np.ndarray
) -> None:
    back = _unpermute(permuted, perm)
    for name in br.PER_MEMBER:
        x, y = getattr(direct, name), back[name]
        assert x is not None, name
        assert y is not None, name
        assert np.array_equal(x, y, equal_nan=True), f"permuted: {name} differs"


def _permutation() -> np.ndarray:
    return np.random.default_rng(0).permutation(br.N_MEMBERS)


@pytest.mark.slow
def test_t16a_l_batch_permutation(rodas5p_backend: str, precision: str) -> None:
    dtype = br.DTYPES[precision]
    batch = br.l_batch(dtype)
    assert batch.params.dtype == dtype
    assert len(np.unique(batch.params, axis=0)) == br.N_MEMBERS, "two members are alike"
    w = br.observables(batch.problem.n_state, dtype)
    perm = _permutation()
    direct = br.solve(batch, rodas5p_backend, precision, observables=w)
    permuted = br.solve(batch, rodas5p_backend, precision, perm=perm, observables=w)
    assert np.all(direct.status == Status.SUCCESS)
    _assert_permutation_invariant(direct, permuted, perm)
    assert len(np.unique(direct.n_accepted)) > 1, "n_accepted is constant across the batch"


@pytest.mark.slow
def test_t16ab_d_batch_permutation_and_sort_key(rodas5p_backend: str, precision: str) -> None:
    dtype = br.DTYPES[precision]
    batch = br.d_batch(dtype)
    assert batch.params.dtype == dtype
    assert len(np.unique(batch.params, axis=0)) == br.N_MEMBERS, "two members are alike"
    w = br.observables(batch.problem.n_state, dtype)
    perm = _permutation()
    direct = br.solve(batch, rodas5p_backend, precision, observables=w)
    assert np.all(direct.status == Status.SUCCESS)

    # (a) permuted members, un-permuted outputs.
    permuted = br.solve(batch, rodas5p_backend, precision, perm=perm, observables=w)
    _assert_permutation_invariant(direct, permuted, perm)
    assert len(np.unique(direct.n_accepted)) > 1, "n_accepted is constant across the batch"

    # (b) sort_key = None (the direct run), the shift, a random key.
    by_shift = br.solve(batch, rodas5p_backend, precision, observables=w, sort_key=batch.shift)
    _assert_same_members(direct, by_shift, "sort_key=shift")
    random_key = np.random.default_rng(0).random(br.N_MEMBERS)
    by_random = br.solve(batch, rodas5p_backend, precision, observables=w, sort_key=random_key)
    _assert_same_members(direct, by_random, "sort_key=random")


@pytest.mark.slow
def test_t16d_lane_utilisation_on_problem_d(rodas5p_backend: str) -> None:
    precision = "fp64"  # spec: FP64 (1e-7, 1e-9), the T16(a) tolerances at FP64
    assert br.TOLERANCES[precision] == (1e-7, 1e-9)
    batch = br.d_batch(np.float64, n_members=160, perturb=False)
    plain = br.solve(batch, rodas5p_backend, precision)
    by_shift = br.solve(batch, rodas5p_backend, precision, sort_key=batch.shift)
    assert np.all(plain.status == Status.SUCCESS)
    _assert_same_members(plain, by_shift, "sort_key=shift")
    attempts = (plain.n_accepted + plain.n_rejected).astype(np.int64)
    per_shift = tuple(int(attempts[i]) for i in range(len(D_ATTEMPTS_PER_SHIFT_SPEC)))
    print(
        f"T16(d) lane_utilisation {plain.lane_utilisation:.4f} without a key (spec 0.447), "
        f"{by_shift.lane_utilisation:.4f} with sort_key=shift (spec 1); "
        f"attempts per shift {per_shift} (spec {D_ATTEMPTS_PER_SHIFT_SPEC})"
    )
    assert plain.lane_utilisation <= 0.55, (
        f"lane_utilisation {plain.lane_utilisation:.4f} > 0.55 without a key; "
        f"attempts per shift {per_shift}"
    )
    assert by_shift.lane_utilisation >= 0.99, (
        f"lane_utilisation {by_shift.lane_utilisation:.4f} < 0.99 with sort_key=shift; "
        f"attempts per shift {per_shift}"
    )


CHUNK_SIZES = (None, 32, 64, 128)
EXPECTED_CHUNKS = {None: 1, 32: 2, 64: 1, 128: 1}
LAUNCH_STEPS = (None, 1000, 64, 7)
"""Spec T16(f): ``max_launch_steps``, each with ``chunk_size`` ``None`` and 32."""
BOUNDED_RUNS = tuple((k, chunk) for k in LAUNCH_STEPS for chunk in (None, 32))


def _t22_outputs(batch: br.RodasBatch, dtype: type[np.floating]) -> dict[str, np.ndarray]:
    """``sort_key = shift`` with the observables, groups and weights of T22 (spec T16(e), (f))."""
    return {
        "sort_key": batch.shift,
        "observables": br.observables(batch.problem.n_state, dtype),
        "groups": br.groups(),
        "weights": br.weights(dtype),
    }


@pytest.mark.slow
def test_t16e_chunking_is_bitwise_invisible(group_sum_backend: str, precision: str) -> None:
    dtype = br.DTYPES[precision]
    batch = br.d_batch(dtype)
    kw = _t22_outputs(batch, dtype)
    runs = {
        chunk: br.solve(batch, group_sum_backend, precision, chunk_size=chunk, **kw)
        for chunk in CHUNK_SIZES
    }
    base = runs[None]
    assert np.all(base.status == Status.SUCCESS)
    assert base.obs_grouped is not None
    assert base.obs_grouped.shape == (br.N_GROUPS, batch.t_save.shape[0], 2)
    for chunk, res in runs.items():
        what = f"chunk_size={chunk}"
        _assert_same_members(base, res, what)
        _assert_same_group_sums(base, res, what)
        assert res.lane_utilisation == base.lane_utilisation, what
        assert len(res.chunk_seconds) == EXPECTED_CHUNKS[chunk], what
        assert np.all(np.isfinite(res.chunk_seconds)), what
        assert np.all(res.chunk_seconds > 0), what


def _largest_attempts_per_chunk(res: BatchResult, sort_key: np.ndarray, chunk: int | None):
    """``a_j`` of spec §4.3: the largest attempt count in each chunk of the launch order."""
    attempts = res.n_accepted.astype(np.int64) + res.n_rejected.astype(np.int64)
    order = scheduling.launch_order(sort_key, attempts.shape[0])
    return [int(attempts[idx].max()) for idx in scheduling.split_chunks(order, chunk)]


@pytest.mark.slow
def test_t16f_bounded_launches_are_bitwise_invisible(
    group_sum_backend: str, precision: str
) -> None:
    """Spec T16(f): eight runs, ``max_launch_steps`` by ``chunk_size``, one result.

    The run without a bound is the longest launch any test makes on a device:
    its slowest member makes 404 attempts at FP64 (measured on ``cpu``).
    """
    dtype = br.DTYPES[precision]
    batch = br.d_batch(dtype)
    kw = _t22_outputs(batch, dtype)
    runs = {
        (k, chunk): br.solve(
            batch, group_sum_backend, precision, max_launch_steps=k, chunk_size=chunk, **kw
        )
        for k, chunk in BOUNDED_RUNS
    }
    assert len(runs) == 8
    base = runs[(None, None)]
    assert np.all(base.status == Status.SUCCESS)
    assert base.obs_grouped is not None
    report = []
    for (k, chunk), res in runs.items():
        what = f"max_launch_steps={k}, chunk_size={chunk}"
        _assert_same_members(base, res, what)
        _assert_same_group_sums(base, res, what)
        assert res.lane_utilisation == base.lane_utilisation, what

        assert res.chunk_launches.dtype == np.int32, what
        assert res.launch_seconds.dtype == np.float64, what
        assert len(res.chunk_launches) == len(res.chunk_seconds) == EXPECTED_CHUNKS[chunk], what
        assert len(res.launch_seconds) == int(res.chunk_launches.sum()), what
        assert np.all(np.isfinite(res.launch_seconds)), what
        assert np.all(res.launch_seconds > 0), what

        largest = _largest_attempts_per_chunk(res, batch.shift, chunk)
        assert len(largest) == len(res.chunk_launches), what
        for j, a in enumerate(largest):
            launches = int(res.chunk_launches[j])
            if k is None or group_sum_backend == "cpu":
                assert launches == 1, f"{what}: chunk {j} made {launches} launches"
                continue
            needed = -(-a // k)  # ceil(a / K)
            assert max(1, needed) <= launches <= needed + 1, (
                f"{what}: chunk {j} with at most {a} attempts made {launches} launches, "
                f"outside [{max(1, needed)}, {needed + 1}]"
            )
        report.append(
            f"K={k}, chunk={chunk}: launches {res.chunk_launches.tolist()} for at most "
            f"{largest} attempts, longest launch {1e3 * float(res.launch_seconds.max()):.2f} ms"
        )
    print(f"\nT16(f) {precision} on {group_sum_backend}:\n  " + "\n  ".join(report))

    # Without groups the observables have a device array per chunk (spec §4.4), not
    # the batch's: the per-member outputs are the same, here in the run with the
    # most chunks and launches. No other device test chunks that path.
    plain = br.solve(
        batch, group_sum_backend, precision, max_launch_steps=7, chunk_size=32,
        sort_key=kw["sort_key"], observables=kw["observables"],
    )  # fmt: skip
    assert plain.obs_grouped is None
    _assert_same_members(base, plain, "without groups")
    assert plain.lane_utilisation == base.lane_utilisation
    assert plain.chunk_launches.tolist() == runs[(7, 32)].chunk_launches.tolist()
