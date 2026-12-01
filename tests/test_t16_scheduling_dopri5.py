"""T16(e), last sentence, and sort-key invariance for DOPRI5 (Phase 1 spec §4.3, §8).

Phase 0's L batch of T6 (four detunings cycled, ``y0`` perturbed per member)
solved with ``chunk_size=32`` or with a ``sort_key`` must be bitwise equal,
member by member in the caller's order, to the plain run.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import omnitool
from omnitool import BatchResult, Status
from problems import L_CASES, save_grid
from test_t6_batch_order import N_MEMBERS
from test_t6_batch_order import _l_batch as t6_l_batch

TOLERANCES = {"fp64": (1e-7, 1e-9), "fp32": (1e-4, 1e-6)}
DTYPES = {"fp64": np.float64, "fp32": np.float32}
PER_MEMBER = ("y", "status", "n_accepted", "n_rejected", "n_fev", "h_last", "n_lu", "n_solve")


def _l_batch(dtype: type[np.floating]) -> tuple[np.ndarray, np.ndarray]:
    """Phase 0's L batch of T6 itself, so the two tests cannot drift apart."""
    _problem, y0, params = t6_l_batch(dtype)
    assert y0.shape[0] == N_MEMBERS
    return y0, params


def _run(backend: str, precision: str, **kw: Any) -> BatchResult:
    y0, params = _l_batch(DTYPES[precision])
    rtol, atol = TOLERANCES[precision]
    return omnitool.solve_batch(
        L_CASES[0].problem,
        y0,
        params,
        t_span=(0.0, 10.0),
        t_save=save_grid(),
        rtol=rtol,
        atol=atol,
        precision=precision,
        backend=backend,
        method="dopri5",
        **kw,
    )


def _assert_same_members(a: BatchResult, b: BatchResult) -> None:
    for name in PER_MEMBER:
        assert np.array_equal(getattr(a, name), getattr(b, name)), name


def _assert_phase1_fields(res: BatchResult, n_chunks: int) -> None:
    assert res.y is not None
    assert res.obs is None
    assert res.obs_grouped is None
    for name in ("n_lu", "n_solve"):
        arr = getattr(res, name)
        assert arr.dtype == np.int32, name
        assert arr.shape == (N_MEMBERS,), name
        assert not np.any(arr), name
    assert res.chunk_seconds.dtype == np.float64
    assert res.chunk_seconds.shape == (n_chunks,)
    assert np.all(np.isfinite(res.chunk_seconds))
    assert np.all(res.chunk_seconds > 0)
    assert 0 < res.lane_utilisation <= 1


@pytest.mark.slow
def test_t16e_chunked_dopri5_is_bitwise_equal(backend: str, precision: str) -> None:
    plain = _run(backend, precision)
    chunked = _run(backend, precision, chunk_size=32)
    assert np.all(plain.status == Status.SUCCESS)
    _assert_phase1_fields(plain, n_chunks=1)
    _assert_phase1_fields(chunked, n_chunks=2)
    _assert_same_members(plain, chunked)
    assert chunked.lane_utilisation == plain.lane_utilisation
    # Per-member stepping: the batch is not trivially uniform.
    assert len(np.unique(plain.n_accepted)) > 1


@pytest.mark.slow
def test_sort_key_does_not_change_dopri5_results(backend: str, precision: str) -> None:
    plain = _run(backend, precision)
    delta = _l_batch(np.float64)[1][:, 2]
    random_key = np.random.default_rng(0).random(N_MEMBERS)
    by_delta = _run(backend, precision, sort_key=delta)
    by_delta_chunked = _run(backend, precision, sort_key=delta, chunk_size=32)
    by_random = _run(backend, precision, sort_key=random_key)
    for res, n_chunks in ((by_delta, 1), (by_delta_chunked, 2), (by_random, 1)):
        _assert_phase1_fields(res, n_chunks=n_chunks)
        _assert_same_members(plain, res)
    # Same launch order, same utilisation.
    assert by_delta_chunked.lane_utilisation == by_delta.lane_utilisation


@pytest.mark.parametrize("chunk_size", [32, None])
def test_empty_batch(backend: str, chunk_size: int | None) -> None:
    res = omnitool.solve_batch(
        L_CASES[0].problem,
        np.zeros((0, 3)),
        np.zeros((0, 3)),
        t_span=(0.0, 10.0),
        t_save=save_grid(),
        backend=backend,
        chunk_size=chunk_size,
    )
    assert res.y is not None
    assert res.y.shape == (0, save_grid().shape[0], 3)
    assert res.lane_utilisation == 1.0
    assert res.chunk_seconds.shape == ((1,) if chunk_size is None else (0,))
    assert np.all(res.chunk_seconds >= 0)
