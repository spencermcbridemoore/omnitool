"""The group-sum kernel template and its device launch (``docs/PHASE1_SPEC.md`` §4.4, ADR 0012).

The first half is pure Python and so runs in CPU CI. It tests
:func:`omnitool.kernels.render_group_sums`, the precision rule (ADR 0002)
that ``group_sums.cu`` has no scalar type and no floating literal of its own,
the two host functions that tell the kernel where to read (each group's
member list, and the place of each member's observables in the batch's device
array), and that the wrapper refuses, on the host, everything the kernel
would read out of bounds.

The second half needs a device. The acceptance tests (T16(e), T16(f), T22)
reach the kernel through ``solve_batch`` with four groups of 16 members and
eight output elements per save time; they cannot see a wrong layout beyond
one block of threads, and no tolerance can see the order of a sum. Here the
kernel is launched on its own, on more members and more output elements than
one block of 128 threads, with data whose sums are known without running
another backend: integers, whose exact sums both precisions hold, and values
on which the order of a sum decides its value. The device is compared with
host arithmetic by a tolerance, never bitwise (``AGENTS.md``); the bitwise
comparisons here are between launches of the device. These tests take the
``group_sum_backend`` fixture so that ``--backend cpu`` keeps them off the
GPU; on ``cpu`` they skip, because what they exercise is the device's.
"""

from __future__ import annotations

import itertools
import re

import numpy as np
import pytest

from omnitool import kernels
from omnitool.backends import cuda_group_sums as dev
from omnitool.backends.cuda import THREADS_PER_BLOCK

DTYPES = {"fp32": np.float32, "fp64": np.float64}

N_MEMBERS = 300
"""More members than one block of threads, and than two chunks of 128."""
N_SAVE = 7
N_OBS = 3
N_GROUPS = 9
"""With ``N_SAVE * N_OBS``: 189 output elements, two blocks of threads."""
EMPTY_GROUP = 4
BIG_GROUP = 0
"""A group with more members than one block has threads."""


def _kernel_body(src: str) -> str:
    return src[src.index('#line 1 "group_sums.cu"') :]


def _bitwise(a: np.ndarray, b: np.ndarray) -> bool:
    """The two arrays hold the same bits: the sign of a zero and a NaN's payload count."""
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def _sums(
    obs: np.ndarray | dev.DeviceObservables, groups: np.ndarray, weights: np.ndarray, n_groups: int
) -> np.ndarray:
    """The sums of :func:`group_sums_cuda`, without their wall time."""
    return dev.group_sums_cuda(obs, groups, weights, n_groups).obs_grouped


def _groups(rng: np.random.Generator) -> np.ndarray:
    """``N_MEMBERS`` group numbers: one group empty, one larger than a block, none in order."""
    groups = rng.integers(1, N_GROUPS, N_MEMBERS)
    groups[groups == EMPTY_GROUP] = EMPTY_GROUP + 1
    groups[rng.permutation(N_MEMBERS)[:150]] = BIG_GROUP
    assert np.count_nonzero(groups == EMPTY_GROUP) == 0
    assert np.count_nonzero(groups == BIG_GROUP) > THREADS_PER_BLOCK
    assert len(np.unique(groups)) == N_GROUPS - 1
    return groups


def _launch_orders(rng: np.random.Generator) -> dict[str, list[np.ndarray]]:
    """Chunks of the launch order as ``solve_batch`` makes them, and two it does not."""
    shuffled = rng.permutation(N_MEMBERS)
    return {
        "caller order, one chunk": [np.arange(N_MEMBERS)],
        "reversed, one chunk": [np.arange(N_MEMBERS)[::-1]],
        "shuffled, chunks of 128": [shuffled[i : i + 128] for i in range(0, N_MEMBERS, 128)],
        "shuffled, chunks of 32": [shuffled[i : i + 32] for i in range(0, N_MEMBERS, 32)],
        "shuffled, unequal chunks": [shuffled[:1], shuffled[1:200], shuffled[200:]],
    }


# --------------------------------------------------------------------------
# The templater and the host functions (no device)
# --------------------------------------------------------------------------


@pytest.mark.parametrize(("dtype", "ctype"), [(np.float32, "float"), (np.float64, "double")])
def test_render_supplies_the_scalar_type(dtype: type[np.floating], ctype: str) -> None:
    src = kernels.render_group_sums(dtype)
    prelude = src[: src.index('#line 1 "group_sums.cu"')]
    assert f"typedef {ctype} real_t;\n" in prelude
    assert "#define REAL(x) ((real_t)(x))\n" in prelude
    # real_t is the only compile-time parameter: one module per precision.
    assert prelude.count("#define") == 1
    assert prelude.count("typedef") == 1
    assert src.count('extern "C" __global__') == 1
    assert "void group_sums(" in _kernel_body(src)


def test_render_rejects_bad_dtype() -> None:
    with pytest.raises(ValueError, match="dtype must be one of"):
        kernels.render_group_sums(np.float16)


def test_kernel_file_has_no_scalar_type_of_its_own() -> None:
    """``real_t`` is the only scalar type in ``group_sums.cu`` (spec §3.9, ADR 0002)."""
    code = re.sub(
        r"/\*.*?\*/", "", _kernel_body(kernels.render_group_sums(np.float64)), flags=re.DOTALL
    )
    assert "real_t" in code
    assert not re.search(r"\b(float|double)\b", code)
    # every floating literal sits inside REAL(...)
    bare = re.sub(r"REAL\([^()]*\)", "", code)
    assert not re.search(r"\d\.\d|\d[eE][-+]?\d", bare)
    # one thread and one accumulator per output element: no atomics (ADR 0012)
    assert "atomic" not in code.lower()


def test_member_lists_are_in_increasing_caller_index() -> None:
    """Spec §4.4: a thread walks the members of its group in increasing caller index."""
    groups = _groups(np.random.default_rng(3))
    start, listed = dev.member_lists(groups, N_MEMBERS, N_GROUPS)
    assert start.dtype == np.int64
    assert start.shape == (N_GROUPS + 1,)
    assert start[0] == 0
    assert start[-1] == N_MEMBERS
    for g in range(N_GROUPS):
        members = listed[start[g] : start[g + 1]]
        np.testing.assert_array_equal(members, np.flatnonzero(groups == g))
    assert start[EMPTY_GROUP] == start[EMPTY_GROUP + 1]
    # a trailing group without members, and no member at all
    start, listed = dev.member_lists(np.array([1, 0, 1]), 3, 4)
    assert start.tolist() == [0, 1, 3, 3, 3]
    assert listed.tolist() == [1, 0, 2]
    start, listed = dev.member_lists(np.zeros(0, dtype=np.int64), 0, 2)
    assert start.tolist() == [0, 0, 0]
    assert listed.shape == (0,)


def test_chunk_layout_places_every_member_once() -> None:
    """The batch's device array is the chunks' blocks, each addressed by its own member count."""
    n_rows = N_SAVE * N_OBS
    for what, chunks in _launch_orders(np.random.default_rng(4)).items():
        base, stride, spans = dev.chunk_layout(chunks, n_rows)
        assert base.dtype == np.int64, what
        assert stride.dtype == np.int32, what
        assert spans[0][0] == 0, what
        assert spans[-1][1] == n_rows * N_MEMBERS, what
        for (_, end), (first, _) in itertools.pairwise(spans):
            assert end == first, what
        # Every element of the array belongs to exactly one (member, row).
        owner = base[:, None] + np.arange(n_rows)[None, :] * stride[:, None]
        assert np.array_equal(np.sort(owner.ravel()), np.arange(n_rows * N_MEMBERS)), what
        # Within its block a chunk is [n_rows, n_chunk], member-fastest, in launch order:
        # the address rodas5p_solve computes from the chunk's own member count.
        for idx, (first, _) in zip(chunks, spans, strict=True):
            local = np.arange(idx.shape[0])
            for r in (0, 1, n_rows - 1):
                expected = first + r * idx.shape[0] + local
                assert np.array_equal(base[idx] + r * stride[idx], expected), what
    base, stride, spans = dev.chunk_layout([np.zeros(0, dtype=np.intp)], n_rows)
    assert base.shape == stride.shape == (0,)
    assert spans == [(0, 0)]
    assert dev.chunk_layout([], n_rows)[2] == []


def test_wrapper_refuses_what_the_kernel_would_misread() -> None:
    """Raised on the host, before CuPy is imported, so it needs no device.

    The kernel indexes its lists by the group numbers and the device array by
    the members' places; a group outside ``[0, n_groups)`` or a member without
    exactly one place would send a thread out of bounds.
    """
    obs = np.zeros((4, 3, 2))
    groups = np.array([0, 1, 0, 1])
    weights = np.ones(4)
    with pytest.raises(ValueError, match=r"groups must lie in \[0, 2\)"):
        dev.group_sums_cuda(obs, np.array([0, 1, 2, 1]), weights, 2)
    with pytest.raises(ValueError, match=r"groups must lie in \[0, 2\)"):
        dev.group_sums_cuda(obs, np.array([0, -1, 0, 1]), weights, 2)
    with pytest.raises(ValueError, match=r"groups must have shape \(4,\)"):
        dev.group_sums_cuda(obs, groups[:3], weights, 2)
    with pytest.raises(ValueError, match="groups must have an integer dtype"):
        dev.group_sums_cuda(obs, groups.astype(np.float64), weights, 2)
    with pytest.raises(ValueError, match="n_groups must be non-negative"):
        dev.group_sums_cuda(obs, groups, weights, -1)
    with pytest.raises(ValueError, match=r"weights must have shape \(4,\)"):
        dev.group_sums_cuda(obs, groups, weights[:3], 2)
    with pytest.raises(ValueError, match="weights has dtype float32, the observables are float64"):
        dev.group_sums_cuda(obs, groups, weights.astype(np.float32), 2)  # no silent cast
    with pytest.raises(ValueError, match="weights has dtype float64, the observables are float32"):
        dev.group_sums_cuda(obs.astype(np.float32), groups, weights, 2)
    with pytest.raises(ValueError, match=r"obs must have shape \(n_members, n_save, n_obs\)"):
        dev.group_sums_cuda(obs[0], groups, weights, 2)
    with pytest.raises(ValueError, match="obs must be float32 or float64"):
        dev.group_sums_cuda(obs.astype(np.int64), groups, weights, 2)

    with pytest.raises(ValueError, match="every member of the batch exactly once"):
        dev.DeviceObservables([np.array([0, 1]), np.array([1, 2])], 3, 2, 2, np.float64)
    with pytest.raises(ValueError, match=r"member index outside \[0, 3\)"):
        dev.DeviceObservables([np.array([0, 1, 3])], 3, 2, 2, np.float64)
    with pytest.raises(ValueError, match="one-dimensional array of member indices"):
        dev.DeviceObservables([np.zeros((2, 2), dtype=np.intp)], 3, 2, 2, np.float64)
    with pytest.raises(ValueError, match="one-dimensional array of member indices"):
        dev.DeviceObservables([np.array([0.0, 1.0])], 3, 2, 2, np.float64)
    with pytest.raises(ValueError, match="n_save and n_obs must be at least 1"):
        dev.DeviceObservables([np.arange(3)], 3, 0, 2, np.float64)
    with pytest.raises(ValueError, match="dtype must be one of"):
        dev.DeviceObservables([np.arange(3)], 3, 2, 2, np.float16)

    # More groups, or more output elements, than the kernel can be launched on (its
    # number of groups is an int, a grid has at most 2^31 - 1 blocks): refused when the
    # store is made, which is before the first chunk of a solve, and by the wrapper
    # before it makes anything of n_groups entries.
    with pytest.raises(ValueError, match="n_groups=2147483648 exceeds 2147483647"):
        dev.DeviceObservables([np.arange(3)], 3, 2, 2**31, np.float64)
    with pytest.raises(ValueError, match="more than 2147483647 blocks of 128 threads"):
        dev.DeviceObservables([np.arange(3)], 43, 3, 2**31 - 1, np.float64)
    with pytest.raises(ValueError, match="n_groups must be non-negative"):
        dev.DeviceObservables([np.arange(3)], 3, 2, -1, np.float64)
    with pytest.raises(ValueError, match="n_groups=2147483648 exceeds 2147483647"):
        dev.group_sums_cuda(obs, groups, weights, 2**31)
    with pytest.raises(ValueError, match="more than 2147483647 blocks of 128 threads"):
        dev.group_sums_cuda(np.zeros((4, 43, 3)), groups, weights, 2**31 - 1)
    # The same count as a NumPy int32, in which the number of outputs would wrap.
    wrapping: int = np.int32(2**31 - 1)  # type: ignore[assignment]
    with pytest.raises(ValueError, match="more than 2147483647 blocks of 128 threads"):
        dev.group_sums_cuda(np.zeros((4, 43, 3)), groups, weights, wrapping)
    with pytest.raises(ValueError, match="more than 2147483647 blocks of 128 threads"):
        dev.DeviceObservables([np.arange(3)], 43, 3, wrapping, np.float64)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_no_member_or_no_group_launches_nothing(dtype: type[np.floating]) -> None:
    """A group without members is zero; without members or groups there is no launch.

    Neither call imports CuPy, so both run without a device.
    """
    none = dev.group_sums_cuda(
        np.zeros((0, 3, 2), dtype=dtype), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=dtype), 5
    )
    assert _bitwise(none.obs_grouped, np.zeros((5, 3, 2), dtype=dtype))
    assert isinstance(none.seconds, float)
    assert none.seconds == 0.0  # nothing was launched: exactly 0 (spec §4.4)
    no_group = dev.group_sums_cuda(
        np.zeros((0, 3, 2), dtype=dtype), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=dtype), 0
    )
    assert no_group.obs_grouped.shape == (0, 3, 2)
    assert no_group.obs_grouped.dtype == np.dtype(dtype)
    assert no_group.seconds == 0.0


# --------------------------------------------------------------------------
# The device launch
# --------------------------------------------------------------------------


@pytest.fixture
def device(group_sum_backend: str) -> str:
    if group_sum_backend == "cpu":
        pytest.skip("exercises the group-sum kernel on the device; cpu has none")
    return group_sum_backend


def _kept(obs: np.ndarray, chunks: list[np.ndarray]) -> dev.DeviceObservables:
    """``obs`` on the device as a solve with these chunks of the launch order leaves it.

    Each chunk's block is ``[n_save, n_obs, n_chunk]``, member-fastest, in the
    chunk's launch order: what ``rodas5p_solve`` writes through
    :meth:`DeviceObservables.chunk`.
    """
    import cupy as cp  # type: ignore[import-not-found]

    kept = dev.DeviceObservables(chunks, obs.shape[1], obs.shape[2], N_GROUPS, obs.dtype.type)
    assert kept.data.shape == (obs.size,)
    assert bool(cp.all(cp.isnan(kept.data))), "the array does not start as NaN"
    for j, idx in enumerate(chunks):
        block = np.ascontiguousarray(obs[idx].transpose(1, 2, 0)).reshape(-1)
        view = kept.chunk(j)
        assert view.shape == block.shape
        view[...] = cp.asarray(block)
    # The views are parts of the one array: together they have overwritten all of it.
    assert int(cp.count_nonzero(cp.isnan(kept.data))) == int(np.count_nonzero(np.isnan(obs)))
    return kept


def _bound(groups: np.ndarray, absolute: np.ndarray, dtype: type[np.floating]) -> np.ndarray:
    """T22's bound for every output element: ``n_g * eps * sum|w obs|``."""
    sizes = np.bincount(groups, minlength=N_GROUPS)
    return sizes[:, None, None] * float(np.finfo(dtype).eps) * absolute


def test_fp32_build_has_no_double_precision_instruction(device: str) -> None:
    """Nothing in ``group_sums.cu`` promotes silently (ADR 0002, spec §3.9). Compile only."""
    from cupy_backends.cuda.libs import nvrtc as nv  # type: ignore[import-not-found]

    from omnitool.backends import nvrtc

    src = kernels.render_group_sums(np.float32)
    prog = nv.createProgram(src, "group_sums_fp32.cu", (), ())
    nv.compileProgram(prog, [*nvrtc.NVRTC_OPTIONS, f"-arch=sm_{nvrtc.device_arch()}"])
    ptx = nv.getPTX(prog)
    ptx = ptx.decode() if isinstance(ptx, bytes) else ptx
    assert ".f32" in ptx
    doubles = [line.strip() for line in ptx.splitlines() if ".f64" in line]
    assert not doubles, doubles[:5]


def _integer_sums(
    obs: np.ndarray, groups: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The exact group sums of integer observables and weights, and ``sum|w obs|``, in int64."""
    products = weights.astype(np.int64)[:, None, None] * obs.astype(np.int64)
    total = np.zeros((N_GROUPS, *obs.shape[1:]), dtype=np.int64)
    absolute = np.zeros_like(total)
    np.add.at(total, groups, products)
    np.add.at(absolute, groups, np.abs(products))
    return total, absolute


def test_every_thread_reads_its_own_members_weights_and_rows(device: str, precision: str) -> None:
    """The kernel against sums that are known exactly, on more than one block of threads.

    300 members that all differ, nine groups of unequal size (one empty, one
    larger than a block of threads) and 189 output elements, two blocks of
    threads. Observables and weights are integers below 1000 and 5, so every
    sum is an integer below 2^24, which both precisions hold: it is computed
    here in integer arithmetic, and the device is compared with it by T22's
    bound ``n_g * eps * sum|w obs|``, which is below 1 for every group except
    the largest at FP32. A member that is given another member's values or
    weight is off by hundreds. Every layout of the batch's device array must
    then return the bits of the first launch.
    """
    dtype = DTYPES[precision]
    rng = np.random.default_rng(7)
    groups = _groups(rng)
    obs = rng.integers(-999, 1000, (N_MEMBERS, N_SAVE, N_OBS)).astype(dtype)
    weights = rng.integers(1, 5, N_MEMBERS).astype(dtype)
    assert len({obs[m].tobytes() for m in range(N_MEMBERS)}) == N_MEMBERS  # all members differ
    exact, absolute = _integer_sums(obs, groups, weights)
    assert exact.shape == (N_GROUPS, N_SAVE, N_OBS)
    assert N_GROUPS * N_SAVE * N_OBS > THREADS_PER_BLOCK
    assert np.max(absolute) < 2**24
    assert len(np.unique(exact)) > 150  # the sums tell the elements apart
    bound = _bound(groups, absolute.astype(np.float64), dtype)
    small = np.arange(N_GROUPS) != BIG_GROUP
    assert np.max(bound[small]) < 1.0

    timed = dev.group_sums_cuda(obs, groups, weights, N_GROUPS)
    assert isinstance(timed.seconds, float)
    assert np.isfinite(timed.seconds)
    assert timed.seconds > 0.0  # the wall time of the launch (spec §4.4)
    first = timed.obs_grouped
    assert first.shape == exact.shape
    assert first.dtype == np.dtype(dtype)
    assert np.all(np.abs(first.astype(np.float64) - exact) <= bound)
    assert np.all(first[EMPTY_GROUP] == 0)  # a group without members gives zero
    for what, chunks in _launch_orders(rng).items():
        got = _sums(_kept(obs, chunks), groups, weights, N_GROUPS)
        assert _bitwise(got, first), what

    # The store was made for N_GROUPS groups: another number is refused, not launched.
    with pytest.raises(ValueError, match="kept for 9 groups"):
        dev.group_sums_cuda(_kept(obs, [np.arange(N_MEMBERS)]), groups, weights, N_GROUPS + 1)

    # The bound can tell: with the members' values, or their weights, in another
    # order nearly every sum is outside it.
    for wrong in (
        _integer_sums(obs[::-1], groups, weights)[0],
        _integer_sums(obs, groups, weights[::-1])[0],
        _integer_sums(obs[:, ::-1], groups, weights)[0],
        _integer_sums(obs[:, :, ::-1], groups, weights)[0],
        _integer_sums(obs, groups[::-1], weights)[0],
    ):
        assert np.count_nonzero(np.abs(wrong - exact) > bound) > 100


def test_sum_runs_in_increasing_caller_index(device: str, precision: str) -> None:
    """The order of a sum is the caller's increasing member index (spec §4.4, ADR 0012).

    The data make the order decide the value. The members come in threes of
    one group: a unit ``u`` between 1 and 9, then ``+B``, then ``-B``, with
    ``B = 2^(p + 6)`` for a precision of ``p`` digits, so that the numbers are
    64 apart just below ``B`` and 128 apart above it. With unit weights, in
    increasing caller index every three add up to zero: ``u + B`` rounds to
    ``B``, and ``B - B`` is 0. In decreasing caller index the unit of a
    group's first three survives: ``-B + B`` is 0 and ``0 + u`` is ``u``,
    while every later ``u`` rounds away in the next ``u - B``. Both values
    follow from IEEE rounding of single additions (a unit weight makes a fused
    multiply-add the same addition) and need no other backend.

    So the batch must sum to zero from every layout, the reversed launch order
    included, where a kernel that added in launch order would return the
    units; and the same batch with the caller's members reversed must sum to
    those units, which shows on the device that the data see the order.
    """
    dtype = DTYPES[precision]
    big = dtype(2.0 ** (np.finfo(dtype).nmant + 7))
    assert float(big - np.nextafter(big, dtype(0))) == 64.0
    assert float(np.nextafter(big, dtype(np.inf)) - big) == 128.0
    rng = np.random.default_rng(9)
    n_triples = N_MEMBERS // 3
    triple_group = rng.integers(1, N_GROUPS, n_triples)
    triple_group[triple_group == EMPTY_GROUP] = EMPTY_GROUP + 1
    triple_group[rng.permutation(n_triples)[:50]] = BIG_GROUP
    assert len(np.unique(triple_group)) == N_GROUPS - 1
    groups = np.repeat(triple_group, 3)
    assert np.count_nonzero(groups == BIG_GROUP) > THREADS_PER_BLOCK
    units = rng.integers(1, 10, (n_triples, N_SAVE, N_OBS)).astype(dtype)
    obs = np.empty((N_MEMBERS, N_SAVE, N_OBS), dtype=dtype)
    obs[0::3] = units
    obs[1::3] = big
    obs[2::3] = -big
    ones = np.ones(N_MEMBERS, dtype=dtype)
    zero = np.zeros((N_GROUPS, N_SAVE, N_OBS), dtype=dtype)
    first_units = zero.copy()
    for g in np.unique(triple_group):
        first_units[g] = units[np.flatnonzero(triple_group == g)[0]]
    assert np.count_nonzero(first_units) == (N_GROUPS - 1) * N_SAVE * N_OBS

    assert np.array_equal(_sums(obs, groups, ones, N_GROUPS), zero), "host array"
    for what, chunks in _launch_orders(rng).items():
        got = _sums(_kept(obs, chunks), groups, ones, N_GROUPS)
        assert np.array_equal(got, zero), what

    backwards = _sums(obs[::-1].copy(), groups[::-1].copy(), ones, N_GROUPS)
    assert np.array_equal(backwards, first_units)


def test_weighted_sums_agree_with_the_host_and_do_not_see_the_layout(
    device: str, precision: str
) -> None:
    """Weights that are not exact: T22's bound against the host, one result from every layout.

    The device may fuse the multiplication into the addition, so it is
    compared with a sequential float64 host sum by ``n_g * eps * sum|w obs|``
    and never bitwise. The values span many orders of magnitude, so the order
    of a sum shows in its last bits: every layout of the batch's device array
    must return the bits of the first launch (spec §4.3, §4.4: bitwise
    independent of ``sort_key``, ``chunk_size`` and ``max_launch_steps``).
    """
    dtype = DTYPES[precision]
    rng = np.random.default_rng(9)
    span = 6.0 if precision == "fp64" else 3.0
    obs = (
        rng.standard_normal((N_MEMBERS, N_SAVE, N_OBS))
        * 10.0 ** rng.uniform(-span, span, (N_MEMBERS, N_SAVE, N_OBS))
    ).astype(dtype)
    groups = _groups(rng)
    weights = rng.random(N_MEMBERS).astype(dtype)
    w64, obs64 = weights.astype(np.float64), obs.astype(np.float64)
    host = np.zeros((N_GROUPS, N_SAVE, N_OBS))
    absolute = np.zeros_like(host)
    for m in range(N_MEMBERS):
        host[groups[m]] += w64[m] * obs64[m]
        absolute[groups[m]] += np.abs(w64[m] * obs64[m])
    bound = _bound(groups, absolute, dtype)

    first = _sums(obs, groups, weights, N_GROUPS)
    assert np.all(first[EMPTY_GROUP] == 0)
    error = np.abs(first.astype(np.float64) - host)
    assert np.all(error <= bound)
    filled = np.arange(N_GROUPS) != EMPTY_GROUP
    ratio = float(np.max(error[filled] / bound[filled]))
    print(f"\ngroup sums {precision}: {ratio:.3g} of n_g * eps * sum|w obs| from the host sum")
    for what, chunks in _launch_orders(rng).items():
        got = _sums(_kept(obs, chunks), groups, weights, N_GROUPS)
        assert _bitwise(got, first), what


def test_nan_stays_in_its_group_and_rows(device: str, precision: str) -> None:
    """A member's NaN reaches its own group at its own save times and nothing else (spec §4.4)."""
    dtype = DTYPES[precision]
    rng = np.random.default_rng(11)
    groups = _groups(rng)
    obs = rng.standard_normal((N_MEMBERS, N_SAVE, N_OBS)).astype(dtype)
    weights = rng.random(N_MEMBERS).astype(dtype)
    failed = int(np.flatnonzero(groups == 2)[0])
    obs[failed, 3:] = np.nan  # the save times the member did not reach
    chunks = _launch_orders(rng)["shuffled, chunks of 128"]
    got = _sums(_kept(obs, chunks), groups, weights, N_GROUPS)
    assert np.all(np.isnan(got[2, 3:]))
    assert np.all(np.isfinite(got[2, :3]))
    others = np.arange(N_GROUPS) != 2
    assert np.all(np.isfinite(got[others]))
