"""The Rodas5P kernel template and its device entry points (``docs/PHASE1_SPEC.md`` §4.1, §4.2).

The first half is pure Python and so runs in CPU CI. It tests
:func:`omnitool.kernels.render_rodas5p`: the compile-time parameters of spec
§4.1, the assembly tables of §4.2 as constants that reproduce the host
tables exactly, and the precision rule (ADR 0002) that ``rodas5p.cu`` has no
scalar type and no floating literal of its own. It also tests that the
device wrappers refuse, on the host, every shape the kernel would index out
of bounds.

The second half needs a device. The acceptance tests reach the kernel's test
entry points one member at a time (``tests/entry_points_rodas5p.py``), which
cannot see a wrong device-array layout, and none of them reads the error
norm of spec §3.3 or a failed factorisation inside ``step()``. Those are
checked here. These tests take the ``rodas5p_backend`` fixture so that
``--backend cpu`` keeps them off the GPU; on ``cpu`` they skip, because the
entry points they exercise are the device's.
"""

from __future__ import annotations

import re
from dataclasses import replace

import numpy as np
import pytest

import problems_affine as pa
from omnitool import AffineProblem, Status, assembly, kernels
from omnitool.tableaus import rodas5p as tab

DTYPES = {"fp32": np.float32, "fp64": np.float64}
D = pa.D_PROBLEM
L = pa.L_PROBLEM

N_BATCH = 130
"""Two blocks of 128 threads, the second nearly empty."""
PROBED = (0, 127, 128, 129)
"""Members compared with a launch of their own: both sides of the block boundary."""


def _render(
    problem: AffineProblem, dtype: type[np.floating], observables: np.ndarray | None = None
) -> str:
    tables = assembly.build_tables(problem.a0, problem.b, problem.c0, problem.d, dtype)
    return kernels.render_rodas5p(
        problem.coeff_cuda, problem.n_params, tables, problem.time_dependent, dtype, observables
    )


def _kernel_body(src: str) -> str:
    return src[src.index('#line 1 "rodas5p.cu"') :]


def _reals(text: str) -> list[float]:
    return [float(tok) for tok in re.findall(r"\(real_t\)([^,}\s]+)", text)]


def _table(src: str, name: str) -> str:
    """The initialiser of the ``static const`` array ``name`` in the prelude."""
    found = re.search(rf"static const \w+ {name}(?:\[[^\]]*\])+ = \{{(.*?)\}};", src, re.DOTALL)
    assert found is not None, name
    return found.group(1)


# --------------------------------------------------------------------------
# The templater (no device)
# --------------------------------------------------------------------------


@pytest.mark.parametrize(("dtype", "ctype"), [(np.float32, "float"), (np.float64, "double")])
def test_render_supplies_the_compile_time_parameters(dtype: type[np.floating], ctype: str) -> None:
    src = _render(D, dtype)
    assert f"typedef {ctype} real_t;" in src
    for line in (
        "#define N_STATE 15\n",
        "#define N_PARAMS 7\n",
        "#define N_COEFF 6\n",
        "#define N_OBS 0\n",
        "#define TIME_DEPENDENT 1\n",
        "#define ASM_NNZ 65\n",  # spec T23: the rendered pattern has 65 entries
        f"#define RODAS5P_ORDER {tab.ORDER}\n",
        f"#define RODAS5P_ORDER_EMBEDDED {tab.ORDER_EMBEDDED}\n",
    ):
        assert line in src, line
    assert D.coeff_cuda.strip("\n") in src
    assert tab.render_c() in src  # the tableau is rendered, not retyped
    eps = re.search(r"#define REAL_EPS \(\(real_t\)(\S+)\)", src)
    assert eps is not None
    assert float(eps.group(1)) == float(np.finfo(dtype).eps)
    for status in Status:
        assert re.search(rf"#define OMNITOOL_STATUS_{status.name}\s+\(?{int(status)}\)?\n", src)
    # prelude first, then the kernel file; coeff is defined before it is used
    assert src.index("static __device__ void coeff(") < src.index('#line 1 "rodas5p.cu"')
    # the driver and the five test entry points of spec §4.1
    assert src.count('extern "C" __global__') == 6
    assert "void rodas5p_solve(" in src
    for entry in ("assemble", "factor_solve", "step", "dense", "controller"):
        assert f"void rodas5p_{entry}_once(" in src
    assert "OBS_W" not in src[: src.index('#line 1 "rodas5p.cu"')]  # no observables given
    assert "#define TIME_DEPENDENT 0\n" in _render(L, dtype)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_rendered_tables_reproduce_the_host_tables_exactly(dtype: type[np.floating]) -> None:
    """Spec §4.2: the pattern, ``[a0; b[0..]]`` on it and ``[c0; d[0..]]``, in ``real_t``."""
    tables = assembly.build_tables(D.a0, D.b, D.c0, D.d, dtype)
    src = _render(D, dtype)
    rows = [int(tok) for tok in _table(src, "ASM_ROW").split(",")]
    cols = [int(tok) for tok in _table(src, "ASM_COL").split(",")]
    np.testing.assert_array_equal(rows, tables.rows)
    np.testing.assert_array_equal(cols, tables.cols)
    # A C compiler reads each literal as a double and casts it to real_t.
    values = np.array(_reals(_table(src, "ASM_VAL")), dtype=np.float64).astype(dtype)
    forcing = np.array(_reals(_table(src, "ASM_FORCE")), dtype=np.float64).astype(dtype)
    np.testing.assert_array_equal(values.reshape(tables.values.shape), tables.values)
    np.testing.assert_array_equal(forcing.reshape(tables.forcing.shape), tables.forcing)
    assert f"static const real_t ASM_VAL[N_COEFF + 1][{tables.rows.shape[0]}] = " in src
    assert "static const real_t ASM_FORCE[N_COEFF + 1][N_STATE] = " in src


def test_real_literals_keep_their_bits() -> None:
    """17 digits for a binary64 value, a float32 value exactly, the sign of zero."""
    values = np.array([[0.1, -0.0, 1e-20, -2.0, 1.0 / 3.0, 5e-324]])
    tables = assembly.AssemblyTables(
        rows=np.zeros(6, dtype=np.int32),
        cols=np.arange(6, dtype=np.int32),
        values=values,
        forcing=np.zeros((1, 6)),
        n_state=6,
    )
    src = kernels.render_rodas5p("", 0, tables, False, np.float64)
    parsed = np.array(_reals(_table(src, "ASM_VAL")))
    np.testing.assert_array_equal(parsed, values[0])
    np.testing.assert_array_equal(np.signbit(parsed), np.signbit(values[0]))
    # every literal is a floating one: no integer token, which would lose "-0"
    for tok in re.findall(r"\(real_t\)([^,}\s]+)", _table(src, "ASM_VAL")):
        assert "." in tok or "e" in tok, tok

    tables32 = tables._replace(
        values=values.astype(np.float32), forcing=np.zeros((1, 6), dtype=np.float32)
    )
    src32 = kernels.render_rodas5p("", 0, tables32, False, np.float32)
    parsed32 = np.array(_reals(_table(src32, "ASM_VAL")))
    np.testing.assert_array_equal(parsed32.astype(np.float32), tables32.values[0])
    np.testing.assert_array_equal(parsed32, tables32.values[0].astype(np.float64))


def test_no_coefficients_and_empty_pattern() -> None:
    """``n_coeff == 0``: ``coeff`` is never called, so its body is not rendered (spec §2)."""
    tables = assembly.build_tables(
        np.zeros((2, 2)), np.zeros((0, 2, 2)), np.array([1.0, 2.0]), np.zeros((0, 2)), np.float64
    )
    src = kernels.render_rodas5p("this is not C;", 3, tables, True, np.float64)
    prelude = src[: src.index('#line 1 "rodas5p.cu"')]
    assert "this is not C;" not in src
    assert "void coeff(" not in prelude
    assert "#define N_COEFF 0\n" in src
    assert "#define N_PARAMS 3\n" in src
    # a zero-length array is not C: the empty pattern has one unused entry
    assert "#define ASM_NNZ 0\n" in src
    assert "static const int ASM_ROW[1] = {0};" in src
    assert "static const int ASM_COL[1] = {0};" in src
    assert _reals(_table(src, "ASM_VAL")) == [0.0]
    assert _reals(_table(src, "ASM_FORCE")) == [1.0, 2.0]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_observables_are_rendered(dtype: type[np.floating]) -> None:
    """Spec §4.4: ``W`` is rendered into the kernel source, exactly."""
    w = np.random.default_rng(0).standard_normal((2, 15)).astype(dtype)
    src = _render(D, dtype, w)
    assert "#define N_OBS 2\n" in src
    assert "static const real_t OBS_W[N_OBS][N_STATE] = {" in src
    parsed = np.array(_reals(_table(src, "OBS_W")), dtype=np.float64).astype(dtype)
    np.testing.assert_array_equal(parsed.reshape(2, 15), w)
    # the table is defined before the kernel file, which reads it
    assert src.index("OBS_W[N_OBS][N_STATE]") < src.index('#line 1 "rodas5p.cu"')


def test_mode_codes_are_read_from_the_kernel_source() -> None:
    modes = kernels.rodas5p_modes()
    assert set(modes) == {"STEP_AUTO", "STEP_H0", "STEP_FIXED", "SAVE_CLIP", "SAVE_DENSE"}
    assert len({modes[k] for k in ("STEP_AUTO", "STEP_H0", "STEP_FIXED")}) == 3
    assert modes["SAVE_CLIP"] != modes["SAVE_DENSE"]


def test_kernel_file_has_no_scalar_type_of_its_own() -> None:
    """``real_t`` is the only scalar type in ``rodas5p.cu`` (spec §3.9, ADR 0002)."""
    code = re.sub(r"/\*.*?\*/", "", _kernel_body(_render(D, np.float64)), flags=re.DOTALL)
    assert not re.search(r"\b(float|double)\b", code)
    # every floating literal sits inside REAL(...)
    bare = re.sub(r"REAL\([^()]*\)", "", code)
    assert not re.search(r"\d\.\d|\d[eE][-+]?\d", bare)


def test_render_rejects_bad_arguments() -> None:
    good = assembly.build_tables(D.a0, D.b, D.c0, D.d, np.float64)
    body = D.coeff_cuda
    with pytest.raises(ValueError, match="dtype must be one of"):
        kernels.render_rodas5p(body, 7, good, True, np.float16)
    with pytest.raises(ValueError, match="n_params"):
        kernels.render_rodas5p(body, -1, good, True, np.float64)
    with pytest.raises(ValueError, match=r"tables\.values has dtype float64"):
        kernels.render_rodas5p(body, 7, good, True, np.float32)  # no silent downcast
    nan = good.values.copy()
    nan[0, 0] = np.nan
    with pytest.raises(ValueError, match=r"tables\.values must be finite"):
        kernels.render_rodas5p(body, 7, good._replace(values=nan), True, np.float64)
    inf = good.forcing.copy()
    inf[1, 2] = np.inf
    with pytest.raises(ValueError, match=r"tables\.forcing must be finite"):
        kernels.render_rodas5p(body, 7, good._replace(forcing=inf), True, np.float64)
    # Only the tables of spec §4.2 are rendered: nnz index pairs, in row-major
    # order, each once, with the a0 row present.
    with pytest.raises(ValueError, match=r"tables\.cols must hold 65 integers"):
        kernels.render_rodas5p(body, 7, good._replace(cols=good.cols[:-1]), True, np.float64)
    with pytest.raises(ValueError, match=r"tables\.rows must hold 65 integers"):
        kernels.render_rodas5p(
            body, 7, good._replace(rows=good.rows.astype(np.float64)), True, np.float64
        )
    with pytest.raises(ValueError, match=r"tables\.values must have shape"):
        kernels.render_rodas5p(
            body, 7, good._replace(values=good.values[:0], forcing=good.forcing[:0]), True,
            np.float64,
        )  # fmt: skip
    repeated = good._replace(
        rows=np.concatenate([good.rows[:1], good.rows[:-1]]),
        cols=np.concatenate([good.cols[:1], good.cols[:-1]]),
    )
    with pytest.raises(ValueError, match="row-major order without repeated entries"):
        kernels.render_rodas5p(body, 7, repeated, True, np.float64)
    reversed_ = good._replace(rows=good.rows[::-1].copy(), cols=good.cols[::-1].copy())
    with pytest.raises(ValueError, match="row-major order without repeated entries"):
        kernels.render_rodas5p(body, 7, reversed_, True, np.float64)
    with pytest.raises(ValueError, match=r"tables\.forcing must have shape"):
        kernels.render_rodas5p(
            body, 7, good._replace(forcing=good.forcing[:, :-1]), True, np.float64
        )
    with pytest.raises(ValueError, match="index outside"):
        kernels.render_rodas5p(body, 7, good._replace(rows=good.rows + 1), True, np.float64)
    with pytest.raises(ValueError, match="observables must have shape"):
        kernels.render_rodas5p(body, 7, good, True, np.float64, np.zeros((1, 14)))
    with pytest.raises(ValueError, match="observables must have shape"):
        kernels.render_rodas5p(body, 7, good, True, np.float64, np.zeros((0, 15)))
    with pytest.raises(ValueError, match="observables has dtype float32"):
        kernels.render_rodas5p(body, 7, good, True, np.float64, np.zeros((1, 15), np.float32))
    with pytest.raises(ValueError, match="observables must be finite"):
        kernels.render_rodas5p(body, 7, good, True, np.float64, np.full((1, 15), np.nan))


def test_wrappers_refuse_shapes_the_kernel_would_misread() -> None:
    """Raised on the host, before CuPy is imported, so it needs no device.

    The kernel reads ``N_STATE`` rows of the state array and ``N_PARAMS``
    rows of the parameter array of every member and writes ``N_STATE`` rows
    of every output; an array of another shape would be read or written out
    of bounds on the device.
    """
    from omnitool.backends import cuda_rodas5p as dev

    y0, params = pa.batch(list(pa.D_CASES))
    theta = np.array([0.5])
    with pytest.raises(ValueError, match=r"params must have shape \(n_members, 7\)"):
        dev.step_cuda(D, y0, params[:, :6], 0.0, 0.05)
    with pytest.raises(ValueError, match=r"params must have shape \(n_members, 7\)"):
        dev.assemble_cuda(D, params[0], 0.0)
    with pytest.raises(ValueError, match=r"y must have shape \(5, 15\)"):
        dev.step_cuda(D, y0[:, :14], params, 0.0, 0.05)
    with pytest.raises(ValueError, match=r"y must have shape \(5, 15\)"):
        dev.dense_cuda(D, y0[:4], params, 0.0, 0.05, theta)
    with pytest.raises(ValueError, match="theta must be one-dimensional"):
        dev.dense_cuda(D, y0, params, 0.0, 0.05, np.zeros((2, 2)))
    with pytest.raises(ValueError, match=r"a0 must have shape \(14, 14\)"):
        dev.step_cuda(replace(D, n_state=14), y0[:, :14], params, 0.0, 0.05)
    with pytest.raises(ValueError, match="ADR 0008"):
        dev.factor_solve_cuda(np.zeros((1, 36, 36)), np.zeros((1, 36)))
    with pytest.raises(ValueError, match=r"m must have shape \(n_members, n, n\)"):
        dev.factor_solve_cuda(np.zeros((1, 3, 4)), np.zeros((1, 3)))
    with pytest.raises(ValueError, match=r"r must have shape \(2, 3\)"):
        dev.factor_solve_cuda(np.zeros((2, 3, 3)), np.zeros((1, 3)))
    ones = np.ones(3)
    flags = np.zeros(3, dtype=bool)
    with pytest.raises(ValueError, match="every argument must have the same shape"):
        dev.controller_cuda(ones, ones, flags, flags, ones, flags[:2], ones, ones)
    with pytest.raises(ValueError, match="every argument must have the same shape"):
        dev.controller_cuda(1.0, 0.1, False, False, 0.1, False, 0.1, 0.5)  # type: ignore[arg-type]


# --------------------------------------------------------------------------
# The device entry points
# --------------------------------------------------------------------------


@pytest.fixture
def device(rodas5p_backend: str) -> str:
    if rodas5p_backend == "cpu":
        pytest.skip("exercises the kernel's device entry points; cpu has none")
    return rodas5p_backend


def _d_batch(n: int) -> tuple[np.ndarray, np.ndarray]:
    """``n`` members of problem D, the five shifts cycled, no two members alike."""
    y0, params = pa.batch([pa.D_CASES[i % len(pa.D_CASES)] for i in range(n)])
    params = params.copy()
    params[:, 6] *= 1.0 + 1e-3 * np.arange(n)
    return y0, params


def _bitwise(a: np.ndarray, b: np.ndarray) -> bool:
    """The two arrays hold the same bits: the sign of a zero and a NaN's payload count."""
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


@pytest.mark.parametrize("which", ["L", "L_time_dependent", "no_coefficients"])
def test_fp32_build_has_no_double_precision_instruction(device: str, which: str) -> None:
    """Nothing in ``rodas5p.cu`` promotes silently (ADR 0002, spec §3.9). Compile only.

    The three problems cover both settings of the kernel's ``COEFF_VARY``:
    L assembles once; L declared time dependent compiles ``time_derivative()``
    and the per-stage assembly and ``h d_i f_t`` code of ``step()``.

    None of them calls ``sin`` or ``cos``: the device library's FP32
    versions of those carry three double-precision instructions of their own
    (the reduction of a large argument), which is the library's arithmetic
    and not a promotion in this source. Phase 0's chirp kernel has the same
    three.
    """
    from cupy_backends.cuda.libs import nvrtc as nv  # type: ignore[import-not-found]

    from omnitool.backends import nvrtc

    w = np.random.default_rng(0).standard_normal((2, 3)).astype(np.float32)
    if which == "L":
        src = _render(L, np.float32, w)  # with observables: the driver's W y is in the build
        assert "#define N_OBS 2\n" in src
    elif which == "L_time_dependent":
        src = _render(replace(L, time_dependent=True), np.float32)
        assert "#define TIME_DEPENDENT 1\n" in src
    else:
        tables = assembly.build_tables(
            np.eye(3), np.zeros((0, 3, 3)), np.ones(3), np.zeros((0, 3)), np.float32
        )
        src = kernels.render_rodas5p("", 0, tables, False, np.float32)
    prog = nv.createProgram(src, "rodas5p_fp32.cu", (), ())
    nv.compileProgram(prog, [*nvrtc.NVRTC_OPTIONS, f"-arch=sm_{nvrtc.device_arch()}"])
    ptx = nv.getPTX(prog)
    ptx = ptx.decode() if isinstance(ptx, bytes) else ptx
    assert ".f32" in ptx
    doubles = [line.strip() for line in ptx.splitlines() if ".f64" in line]
    assert not doubles, doubles[:5]


def test_error_norm_of_the_step_entry_point(device: str, precision: str) -> None:
    """Spec §3.3: ``err = sqrt(mean((U_8 / sc)^2))``, ``sc = atol + rtol max(|y_n|, |y_n+1|)``."""
    from omnitool.backends import cuda_rodas5p

    dtype = DTYPES[precision]
    eps = float(np.finfo(dtype).eps)
    rtol, atol = 1e-4, 1e-6
    y0, params = _d_batch(5)
    y_new, u, err, status = cuda_rodas5p.step_cuda(D, y0, params, 0.0, 0.05, dtype, rtol, atol)
    assert np.all(status == Status.SUCCESS), status
    assert err.dtype == np.dtype(dtype)
    assert err.shape == (5,)

    y64 = y0.astype(dtype).astype(np.float64)
    sc = float(dtype(atol)) + float(dtype(rtol)) * np.maximum(
        np.abs(y64), np.abs(y_new.astype(np.float64))
    )
    expected = np.sqrt(np.mean((u[:, 7].astype(np.float64) / sc) ** 2, axis=1))
    rel = np.abs(err.astype(np.float64) - expected) / expected
    print(f"\nerror norm {precision}: {expected}, largest deviation {np.max(rel) / eps:.2f} eps")
    assert np.all(expected > 0.0)
    assert np.all(rel <= (D.n_state + 8) * eps), rel / eps


def test_step_entry_point_reports_a_failed_factorisation(device: str, precision: str) -> None:
    """A zero pivot and a pivot that is not finite end the step (spec §3.8); nothing is written."""
    from omnitool.backends import cuda_rodas5p

    dtype = DTYPES[precision]
    h = 0.5
    # M = 1 / (h gamma) - v is exactly zero when v is that shift in the run's precision (T18).
    v = dtype(1.0) / (dtype(h) * dtype(float(tab.GAMMA)))
    singular = AffineProblem(
        name="one_state",
        n_state=1,
        n_params=0,
        a0=np.array([[float(v)]]),
        c0=np.zeros(1),
        b=np.zeros((0, 1, 1)),
        d=np.zeros((0, 1)),
        coeff_numpy=lambda t, p: (np.zeros(0, dtype=p.dtype), np.zeros(0, dtype=p.dtype)),
        coeff_cuda="",
        time_dependent=True,
    )
    y_new, u, err, status = cuda_rodas5p.step_cuda(
        singular, np.ones((2, 1)), np.zeros((2, 0)), 0.0, h, dtype
    )
    assert np.all(status == Status.SINGULAR_MATRIX), status
    assert np.all(np.isnan(y_new))
    assert np.all(np.isnan(u))
    assert np.all(np.isnan(err))
    # the same problem with any other step is regular
    _, _, _, status = cuda_rodas5p.step_cuda(
        singular, np.ones((2, 1)), np.zeros((2, 0)), 0.0, 0.25, dtype
    )
    assert np.all(status == Status.SUCCESS), status

    # A NaN parameter makes the step matrix NaN: member 1 fails, member 0 does not.
    case = pa.L_BY_DELTA[2.0]
    y0 = np.stack([case.y0, case.y0])
    params = np.stack([case.params, case.params])
    params[1, 2] = np.nan
    y_new, u, err, status = cuda_rodas5p.step_cuda(L, y0, params, 0.0, 0.1, dtype)
    assert status.tolist() == [Status.SUCCESS, Status.NON_FINITE]
    assert np.all(np.isfinite(y_new[0]))
    assert np.all(np.isfinite(u[0]))
    assert np.isfinite(err[0])
    assert np.all(np.isnan(y_new[1]))
    assert np.all(np.isnan(u[1]))
    assert np.isnan(err[1])
    _, dense, status = cuda_rodas5p.dense_cuda(L, y0, params, 0.0, 0.1, np.array([0.5]), dtype)
    assert status.tolist() == [Status.SUCCESS, Status.NON_FINITE]
    assert np.all(np.isfinite(dense[0]))
    assert np.all(np.isnan(dense[1]))


def test_factor_solve_reports_a_pivot_that_is_not_finite(device: str, precision: str) -> None:
    """Spec §3.8: a pivot that is not finite, and a pivot equal to zero, each have a status."""
    from omnitool.backends import cuda_rodas5p

    dtype = DTYPES[precision]
    rng = np.random.default_rng(11)
    m = rng.standard_normal((5, 4, 4))
    m[1, 0, 0] = np.nan  # the first pivot candidate
    m[2, 3, 0] = np.inf  # the largest entry of the first column
    m[3, 2, 3] = np.nan  # reaches the pivot position only through the elimination
    m[4, :, 1] = 0.0  # a zero column: every pivot candidate of column 1 is exactly zero
    r = rng.standard_normal((5, 4))
    x, status = cuda_rodas5p.factor_solve_cuda(m, r, dtype)
    assert status.tolist() == [
        Status.SUCCESS,
        Status.NON_FINITE,
        Status.NON_FINITE,
        Status.NON_FINITE,
        Status.SINGULAR_MATRIX,
    ]
    assert np.all(np.isfinite(x[0]))
    assert np.all(np.isnan(x[1:]))


def test_entry_points_address_each_member(device: str, precision: str) -> None:
    """A batch across two blocks gives every member what a launch of its own gives it.

    Device arrays are member-fastest (spec §4.1). The acceptance tests launch
    one member at a time, where every layout is the same layout; this one
    launches 130 members that all differ and compares four of them, on both
    sides of the block boundary, bitwise with single-member launches.
    """
    from omnitool.backends import cuda_rodas5p as dev

    dtype = DTYPES[precision]
    rng = np.random.default_rng(5)
    y0, params = _d_batch(N_BATCH)
    one = [slice(i, i + 1) for i in PROBED]
    h, t = 0.05, 0.3
    theta = np.array([0.0, 0.25, 0.6, 1.0])

    a, c = dev.assemble_cuda(D, params, t, dtype)
    assert a.shape == (N_BATCH, 15, 15)
    assert c.shape == (N_BATCH, 15)
    y_new, u, err, status = dev.step_cuda(D, y0, params, t, h, dtype)
    assert y_new.shape == (N_BATCH, 15)
    assert u.shape == (N_BATCH, 8, 15)
    assert np.all(status == Status.SUCCESS)
    y_dense, dense, status = dev.dense_cuda(D, y0, params, t, h, theta, dtype)
    assert dense.shape == (N_BATCH, 4, 15)
    assert np.all(status == Status.SUCCESS)
    assert _bitwise(y_dense, y_new)
    assert len({y_new[i].tobytes() for i in range(N_BATCH)}) == N_BATCH  # all members differ

    m = rng.standard_normal((N_BATCH, 15, 15))
    r = rng.standard_normal((N_BATCH, 15))
    x, x_status = dev.factor_solve_cuda(m, r, dtype)
    assert x.shape == (N_BATCH, 15)
    assert np.all(x_status == Status.SUCCESS)

    ctrl_in = (
        rng.uniform(0.0, 3.0, N_BATCH),  # err: accepted and rejected rows
        rng.uniform(0.01, 0.2, N_BATCH),  # h
        rng.integers(0, 2, N_BATCH).astype(bool),  # after_reject
        rng.integers(0, 2, N_BATCH).astype(bool),  # adjusted
        rng.uniform(0.01, 1.0, N_BATCH),  # h_before
        rng.integers(0, 2, N_BATCH).astype(bool),  # has_acc
        rng.uniform(0.01, 0.2, N_BATCH),  # h_acc
        rng.uniform(0.01, 1.0, N_BATCH),  # err_acc
    )
    ctrl = dev.controller_cuda(*ctrl_in, dtype)
    assert 0 < np.count_nonzero(ctrl[0]) < N_BATCH  # both outcomes occur

    for i, sl in zip(PROBED, one, strict=True):
        a1, c1 = dev.assemble_cuda(D, params[sl], t, dtype)
        assert _bitwise(a1[0], a[i]), f"assemble, member {i}"
        assert _bitwise(c1[0], c[i]), f"assemble, member {i}"
        y1, u1, err1, _ = dev.step_cuda(D, y0[sl], params[sl], t, h, dtype)
        assert _bitwise(y1[0], y_new[i]), f"step, member {i}"
        assert _bitwise(u1[0], u[i]), f"step, member {i}"
        assert _bitwise(err1, err[sl]), f"step, member {i}"
        _, dense1, _ = dev.dense_cuda(D, y0[sl], params[sl], t, h, theta, dtype)
        assert _bitwise(dense1[0], dense[i]), f"dense, member {i}"
        x1, _ = dev.factor_solve_cuda(m[sl], r[sl], dtype)
        assert _bitwise(x1[0], x[i]), f"factor-and-solve, member {i}"
        e1, h1, rej1, adj1, hb1, has1, ha1, ea1 = (arg[sl] for arg in ctrl_in)
        ctrl1 = dev.controller_cuda(e1, h1, rej1, adj1, hb1, has1, ha1, ea1, dtype)
        for out1, out in zip(ctrl1, ctrl, strict=True):
            assert _bitwise(out1, out[sl]), f"controller, member {i}"

    # Within a member: the matrices are row-major, and the stage index of u
    # comes before the state index.
    eps = float(np.finfo(dtype).eps)
    mid = PROBED[1]
    g64, _ = D.coeff_numpy(np.float64(t), params[mid])
    a_ref = D.a0 + np.tensordot(g64, D.b, axes=1)
    scale = 1e-5 * np.max(np.abs(a_ref))
    assert np.allclose(a[mid], a_ref, rtol=1e-5, atol=scale)
    assert not np.allclose(a[mid], a_ref.T, rtol=1e-5, atol=scale)

    m64 = m[mid].astype(dtype).astype(np.float64)
    r64 = r[mid].astype(dtype).astype(np.float64)
    x64 = x[mid].astype(np.float64)
    unit = (
        15
        * eps
        * (np.max(np.sum(np.abs(m64), axis=1)) * np.max(np.abs(x64)) + np.max(np.abs(r64)))
    )
    assert np.max(np.abs(m64 @ x64 - r64)) <= 2.0 * unit  # the bound of T20
    assert np.max(np.abs(m64.T @ x64 - r64)) > 2.0 * unit

    # y_new = Y_8 + U_8 with Y_8 = y + sum_j a[8][j] U_j (spec §3.2)
    a8 = tab.as_arrays(np.float64)["a"][7, :7]
    u64 = u.astype(np.float64)
    y64 = y0.astype(dtype).astype(np.float64)
    rebuilt = y64 + np.einsum("j,mjs->ms", a8, u64[:, :7]) + u64[:, 7]
    size = np.abs(y64) + np.einsum("j,mjs->ms", np.abs(a8), np.abs(u64[:, :7])) + np.abs(u64[:, 7])
    assert np.all(np.abs(rebuilt - y_new.astype(np.float64)) <= 16 * eps * size)

    assert _bitwise(dense[:, 0], y0.astype(dtype))
    assert _bitwise(dense[:, 3], y_new)


def test_time_independent_problem_matches_its_time_dependent_twin(
    device: str, precision: str
) -> None:
    """With ``dg = 0`` the two code paths of ``step()`` take the same step.

    ``time_dependent=False`` assembles once before the step; the same problem
    declared time dependent assembles at each stage time and adds
    ``h d_i f_t`` with ``f_t = 0``. Problem L's coefficients are constant, so
    every value is the same. The comparison is by value, not by bits: adding
    a zero can turn a negative zero into a positive one.
    """
    from omnitool.backends import cuda_rodas5p

    dtype = DTYPES[precision]
    y0, params = pa.batch(list(pa.L_CASES))
    twin = replace(L, name="affine_bloch_td", time_dependent=True)
    fixed = cuda_rodas5p.step_cuda(L, y0, params, 0.0, 0.1, dtype)
    varying = cuda_rodas5p.step_cuda(twin, y0, params, 0.0, 0.1, dtype)
    assert np.all(fixed[3] == Status.SUCCESS)
    for out_fixed, out_varying in zip(fixed, varying, strict=True):
        assert out_fixed.dtype == out_varying.dtype
        assert np.array_equal(out_fixed, out_varying)
