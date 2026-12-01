"""T16(c) and the pure scheduling functions (Phase 1 spec §4.3, §8 T16)."""

from __future__ import annotations

import numpy as np
import pytest

from omnitool.scheduling import lane_utilisation, launch_order, split_chunks


def test_t16c_sorted_warps_give_exactly_one() -> None:
    assert lane_utilisation(np.array([1] * 32 + [3] * 32)) == 1


def test_t16c_interleaved_warps_give_exactly_two_thirds() -> None:
    attempts = np.array([1, 3] * 32)
    assert lane_utilisation(attempts) == 2 / 3


def test_t16c_thirty_three_members_of_one_step() -> None:
    assert lane_utilisation(np.ones(33, dtype=np.int32)) == 33 / 64


def test_lane_utilisation_zero_denominator_is_one() -> None:
    assert lane_utilisation(np.array([], dtype=np.int32)) == 1.0
    assert lane_utilisation(np.zeros(40, dtype=np.int32)) == 1.0


def test_lane_utilisation_uses_integer_sums() -> None:
    # Large counts would lose integer exactness in a float32 sum; int64 keeps it.
    big = 2**31 - 1
    attempts = np.array([big] * 31 + [big - 1], dtype=np.int32)
    expected = (32 * big - 1) / (32 * big)
    assert lane_utilisation(attempts) == expected


def test_launch_order_without_key_is_caller_order() -> None:
    order = launch_order(None, 5)
    assert order.dtype == np.intp
    assert np.array_equal(order, np.arange(5))
    assert launch_order(None, 0).shape == (0,)


def test_launch_order_is_stable_on_ties() -> None:
    key = np.array([2.0, 1.0, 2.0, 1.0, 0.0, 2.0])
    order = launch_order(key, key.shape[0])
    assert order.dtype == np.intp
    assert np.array_equal(order, [4, 1, 3, 0, 2, 5])


def test_launch_order_places_infinities_at_the_ends() -> None:
    key = np.array([np.inf, 0.0, -np.inf, 1.0])
    assert np.array_equal(launch_order(key, 4), [2, 1, 3, 0])


def test_split_chunks_none_is_one_chunk() -> None:
    order = np.array([3, 1, 2])
    chunks = split_chunks(order, None)
    assert len(chunks) == 1
    assert np.array_equal(chunks[0], order)


def test_split_chunks_none_on_empty_order_is_one_empty_chunk() -> None:
    chunks = split_chunks(np.arange(0), None)
    assert len(chunks) == 1
    assert chunks[0].shape == (0,)


@pytest.mark.parametrize(
    ("n", "size", "lengths"),
    [
        (64, 32, [32, 32]),
        (64, 64, [64]),
        (64, 128, [64]),
        (65, 32, [32, 32, 1]),
        (31, 32, [31]),
        (0, 32, []),
    ],
)
def test_split_chunks_lengths(n: int, size: int, lengths: list[int]) -> None:
    order = np.random.default_rng(0).permutation(n)
    chunks = split_chunks(order, size)
    assert [c.shape[0] for c in chunks] == lengths
    joined = np.concatenate(chunks) if chunks else np.arange(0)
    assert np.array_equal(joined, order)


def test_launch_order_sorts_integer_keys_without_rounding() -> None:
    """Keys are sorted in their own dtype: these four are equal as float64."""
    big = 2**62
    key = np.array([big + 1, big, big + 3, big + 2], dtype=np.int64)
    assert launch_order(key, 4).tolist() == [1, 0, 3, 2]
