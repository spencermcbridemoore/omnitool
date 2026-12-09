"""T23 — assembly of ``A(t, p)`` and ``c(t, p)`` (``docs/PHASE1_SPEC.md`` §4.2, §8).

On ``cpu`` the test entry point is :func:`omnitool.assembly.assemble`, which
accumulates ``V[0] + sum_k g_k V[k+1]`` sequentially in ``k`` in the run's
precision. The result must equal the float64 ``a0 + sum g_k b[k]`` (with
float64 ``g``) elementwise to ``(n_coeff + 2) eps (|a0| + sum |g_k| |b[k]|)``,
and likewise the forcing.

:func:`test_backend_assembly_matches_float64` applies the same bound to the
assembly each Rodas5P backend actually performs: on ``cpu`` that is
:func:`omnitool.reference.rodas5p_numpy.system`, which may not import
:mod:`omnitool.assembly` (T19), so the host tables and the reference are
covered separately. On ``cuda`` it is the kernel's assembly entry point,
which evaluates the coefficient function and assembles on the device from
the rendered tables.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import problems_affine as pa
from omnitool import assembly
from omnitool.reference import rodas5p_numpy

DTYPES = {"fp32": np.float32, "fp64": np.float64}
D = pa.D_PROBLEM


@pytest.mark.parametrize("t", [0.0, 1.3, 4.0])
@pytest.mark.parametrize("case", pa.D_CASES, ids=[c.name for c in pa.D_CASES])
def test_assembly_matches_float64(precision: str, case: pa.AffineCase, t: float) -> None:
    dtype = DTYPES[precision]
    eps = float(np.finfo(dtype).eps)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # spec §2: the blocks are cast without a warning
        tables = assembly.build_tables(D.a0, D.b, D.c0, D.d, dtype)
    assert tables.rows.shape == (65,)
    assert tables.values.dtype == np.dtype(dtype)
    assert tables.forcing.dtype == np.dtype(dtype)

    g, _ = D.coeff_numpy(dtype(t), case.params.astype(dtype))
    assert g.dtype == np.dtype(dtype)
    a, c = assembly.assemble(tables, g)
    assert a.dtype == np.dtype(dtype)
    assert c.dtype == np.dtype(dtype)

    g64, _ = D.coeff_numpy(np.float64(t), case.params)
    a_ref = D.a0 + np.tensordot(g64, D.b, axes=1)
    c_ref = D.c0 + g64 @ D.d
    a_scale = np.abs(D.a0) + np.tensordot(np.abs(g64), np.abs(D.b), axes=1)
    c_scale = np.abs(D.c0) + np.abs(g64) @ np.abs(D.d)
    factor = (D.n_coeff + 2) * eps

    a_err = np.abs(a.astype(np.float64) - a_ref)
    c_err = np.abs(c.astype(np.float64) - c_ref)
    assert np.all(a_err <= factor * a_scale), f"worst {np.max(a_err):.3e}"
    assert np.all(c_err <= factor * c_scale), f"worst {np.max(c_err):.3e}"


def _backend_assembly(
    backend: str, params: np.ndarray, t: float, dtype: type[np.floating]
) -> tuple[np.ndarray, np.ndarray]:
    """``A(t, p)`` and ``c(t, p)`` of problem D as ``backend`` assembles them, in ``dtype``."""
    if backend == "cpu":
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # spec §2: the blocks are cast without a warning
            system = rodas5p_numpy.make_system(
                D.a0, D.c0, D.b, D.d, D.coeff_numpy, D.time_dependent, dtype
            )
        g, _ = D.coeff_numpy(dtype(t), params.astype(dtype))
        assert g.dtype == np.dtype(dtype)
        return rodas5p_numpy.system(system, g)
    if backend == "cuda":
        from omnitool.backends import cuda_rodas5p

        with warnings.catch_warnings():
            warnings.simplefilter("error")  # spec §2: the blocks are cast without a warning
            a, c = cuda_rodas5p.assemble_cuda(D, params[None, :], t, dtype)
        return a[0], c[0]
    raise NotImplementedError(f"no assembly entry point on backend {backend!r}")


@pytest.mark.parametrize("t", [0.0, 1.3, 4.0])
@pytest.mark.parametrize("case", pa.D_CASES, ids=[c.name for c in pa.D_CASES])
def test_backend_assembly_matches_float64(
    rodas5p_backend: str, precision: str, case: pa.AffineCase, t: float
) -> None:
    dtype = DTYPES[precision]
    eps = float(np.finfo(dtype).eps)
    a, c = _backend_assembly(rodas5p_backend, case.params, t, dtype)
    assert a.dtype == np.dtype(dtype)
    assert c.dtype == np.dtype(dtype)

    g64, _ = D.coeff_numpy(np.float64(t), case.params)
    a_ref = D.a0 + np.tensordot(g64, D.b, axes=1)
    c_ref = D.c0 + g64 @ D.d
    a_scale = np.abs(D.a0) + np.tensordot(np.abs(g64), np.abs(D.b), axes=1)
    c_scale = np.abs(D.c0) + np.abs(g64) @ np.abs(D.d)
    factor = (D.n_coeff + 2) * eps

    a_err = np.abs(a.astype(np.float64) - a_ref)
    c_err = np.abs(c.astype(np.float64) - c_ref)
    assert np.all(a_err <= factor * a_scale), f"worst {np.max(a_err):.3e}"
    assert np.all(c_err <= factor * c_scale), f"worst {np.max(c_err):.3e}"


def test_pattern_of_problem_d() -> None:
    tables = assembly.build_tables(D.a0, D.b, D.c0, D.d, np.float64)
    assert tables.rows.dtype == np.int32
    assert tables.cols.dtype == np.int32
    assert tables.values.shape == (7, 65)
    assert tables.forcing.shape == (7, 15)
    assert tables.n_state == 15
    # Row 0 is a0 on the pattern, row k + 1 is b[k].
    np.testing.assert_array_equal(tables.values[0], D.a0[tables.rows, tables.cols])
    for k in range(6):
        np.testing.assert_array_equal(tables.values[k + 1], D.b[k][tables.rows, tables.cols])
    np.testing.assert_array_equal(tables.forcing, np.vstack([D.c0, D.d]))
    # Every nonzero of every block is on the pattern.
    on = np.zeros((15, 15), dtype=bool)
    on[tables.rows, tables.cols] = True
    assert not np.any((D.a0 != 0) & ~on)
    assert not np.any(np.any(D.b != 0, axis=0) & ~on)


def test_pattern_is_row_major_and_includes_entries_of_one_b() -> None:
    a0 = np.array([[0.0, 0.0, 2.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    b = np.zeros((2, 3, 3))
    b[0, 2, 1] = 3.0  # present only in b[0]
    b[1, 0, 0] = -1.0  # present only in b[1]
    b[1, 1, 0] = 4.0  # shared with a0
    c0 = np.array([1.0, 0.0, 0.0])
    d = np.array([[0.0, 2.0, 0.0], [0.0, 0.0, 5.0]])
    tables = assembly.build_tables(a0, b, c0, d, np.float64)
    pairs = list(zip(tables.rows.tolist(), tables.cols.tolist(), strict=True))
    assert pairs == [(0, 0), (0, 2), (1, 0), (2, 1)]
    np.testing.assert_array_equal(
        tables.values,
        [[0.0, 2.0, 1.0, 0.0], [0.0, 0.0, 0.0, 3.0], [-1.0, 0.0, 4.0, 0.0]],
    )
    g = np.array([0.5, -2.0])
    a, c = assembly.assemble(tables, g)
    np.testing.assert_array_equal(a, a0 + 0.5 * b[0] - 2.0 * b[1])
    np.testing.assert_array_equal(c, c0 + 0.5 * d[0] - 2.0 * d[1])


def test_no_coefficients() -> None:
    a0 = np.array([[0.0, -1.0], [1.0, 0.0]])
    c0 = np.array([0.0, 3.0])
    tables = assembly.build_tables(a0, np.zeros((0, 2, 2)), c0, np.zeros((0, 2)), np.float32)
    assert tables.values.shape == (1, 2)
    assert tables.forcing.shape == (1, 2)
    a, c = assembly.assemble(tables, np.zeros(0, dtype=np.float32))
    assert a.dtype == np.float32
    np.testing.assert_array_equal(a, a0)
    np.testing.assert_array_equal(c, c0)


def test_empty_pattern() -> None:
    tables = assembly.build_tables(
        np.zeros((1, 1)), np.zeros((1, 1, 1)), np.zeros(1), np.ones((1, 1)), np.float64
    )
    assert tables.rows.shape == (0,)
    assert tables.values.shape == (2, 0)
    a, c = assembly.assemble(tables, np.array([0.25]))
    np.testing.assert_array_equal(a, [[0.0]])
    np.testing.assert_array_equal(c, [0.25])


def test_float64_g_into_float32_tables_is_not_silently_downcast() -> None:
    tables = assembly.build_tables(D.a0, D.b, D.c0, D.d, np.float32)
    with pytest.raises(TypeError, match="cast"):
        assembly.assemble(tables, np.ones(6, dtype=np.float64))


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"a0": 1j * np.eye(2)}, "a0 must be real"),
        ({"a0": np.zeros((2, 3))}, "a0 must be square"),
        ({"b": np.arange(8.0).reshape(2, 4)}, "b must have shape"),
        ({"d": np.zeros(2)}, "d must have shape"),
        ({"d": np.zeros((2, 2))}, "d must have shape"),
        ({"c0": np.zeros(3)}, "c0 must have shape"),
    ],
)
def test_build_tables_rejects_bad_blocks(change: dict[str, np.ndarray], match: str) -> None:
    blocks = {"a0": np.eye(2), "b": np.zeros((1, 2, 2)), "c0": np.zeros(2), "d": np.zeros((1, 2))}
    blocks.update(change)
    with pytest.raises(ValueError, match=match):
        assembly.build_tables(blocks["a0"], blocks["b"], blocks["c0"], blocks["d"], np.float64)
