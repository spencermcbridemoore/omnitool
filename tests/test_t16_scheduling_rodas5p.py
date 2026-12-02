"""T16 (a), (b), (d), (e) — batch-order and scheduling invariance for Rodas5P.

``docs/PHASE1_SPEC.md`` §4.3, §8, ADRs 0010 and 0014. Part (c) (the pure
``lane_utilisation`` function) is in ``tests/test_scheduling.py``; the DOPRI5
sentence of (e) is in ``tests/test_t16_scheduling_dopri5.py``; ``chunk_size``
48 and 0 raising is in ``tests/test_api_phase1.py``.

The batches, ``W``, groups and weights come from ``tests/batches_rodas5p.py``.
Assertions that share solves live in one test function.
"""

from __future__ import annotations

import numpy as np
import pytest

import batches_rodas5p as br
from omnitool import BatchResult, Status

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


@pytest.mark.slow
def test_t16e_chunking_is_bitwise_invisible(rodas5p_backend: str, precision: str) -> None:
    dtype = br.DTYPES[precision]
    batch = br.d_batch(dtype)
    kw = {
        "sort_key": batch.shift,
        "observables": br.observables(batch.problem.n_state, dtype),
        "groups": br.groups(),
        "weights": br.weights(dtype),
    }
    runs = {
        chunk: br.solve(batch, rodas5p_backend, precision, chunk_size=chunk, **kw)
        for chunk in (None, 32, 64, 128)
    }
    expected_chunks = {None: 1, 32: 2, 64: 1, 128: 1}
    base = runs[None]
    assert np.all(base.status == Status.SUCCESS)
    assert base.obs_grouped is not None
    for chunk, res in runs.items():
        what = f"chunk_size={chunk}"
        _assert_same_members(base, res, what)
        assert res.obs_grouped is not None, what
        assert np.array_equal(res.obs_grouped, base.obs_grouped, equal_nan=True), what
        assert res.lane_utilisation == base.lane_utilisation, what
        assert len(res.chunk_seconds) == expected_chunks[chunk], what
        assert np.all(np.isfinite(res.chunk_seconds)), what
        assert np.all(res.chunk_seconds > 0), what
