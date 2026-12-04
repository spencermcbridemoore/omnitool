"""T24 — the Rodas5P step-size controller as a function (``docs/PHASE1_SPEC.md`` §3.4, §8).

Through the controller entry point of ``tests/entry_points_rodas5p.py``, at
both precisions, with ``h = 0.1``: the twelve rows a-l of the spec's table,
copied as printed ("none" is ``None``). Asserted per row: ``accept``;
``h_new / h`` to a relative ``1e-10`` at FP64 and ``1e-5`` at FP32; the state
after the call (``h_acc = h`` and ``err_acc = max(err, 1e-2)`` after an
accepted row, the state as passed in after rows d and e); and that every
returned value has the run's dtype.

With ``pytest -s`` each row prints its relative deviation of ``h_new / h``,
in units of ``eps32 = 2**-23`` at FP32 (the spec quotes 0.5 ``eps32`` for the
largest) and of ``1e-10`` at FP64.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pytest

from entry_points_rodas5p import DTYPES, controller_once

H = 0.1
REL_TOL = {"fp64": 1e-10, "fp32": 1e-5}
EPS32 = 2.0**-23
DEVIATION_UNIT = {"fp64": (1e-10, "1e-10"), "fp32": (EPS32, "eps32")}
"""Unit in which a row's deviation is printed (not asserted)."""


class Row(NamedTuple):
    case: str
    err: float
    h_acc: float | None
    err_acc: float | None
    after_reject: bool
    h_before: float | None
    accept: bool
    ratio: float
    """``h_new / h`` as printed in the spec."""
    err_acc_after: float
    """``err_acc`` after the call, as the spec's sentence under the table gives it."""


# Spec T24 table, rows a-l, exactly as printed.
ROWS: tuple[Row, ...] = (
    Row("a", 0.5, None, None, False, None, True, 1.0338285195, 0.5),
    Row("b", 0.0, None, None, False, None, True, 6.0, 0.01),
    Row("c", 1e-10, None, None, False, None, True, 6.0, 0.01),
    Row("d", 4.0, 0.1, 0.5, False, None, False, 0.68207245493, 0.5),
    Row("e", 1e6, 0.1, 0.5, False, None, False, 0.2, 0.5),
    Row("f", 0.5, 0.2, 0.5, False, None, True, 0.516914259749, 0.5),
    Row("g", 0.5, 0.1, 1.0, False, None, True, 1.0338285195, 0.5),
    Row("h", 1e-3, 0.1, 0.5, True, None, True, 1.0, 0.01),
    Row("i", 1e-10, None, None, False, 1.0, True, 10.0, 0.01),
    Row("j", 1e-10, None, None, False, 0.3, True, 6.0, 0.01),
    Row("k", 1e-10, None, None, True, 1.0, True, 1.0, 0.01),
    Row("l", 1.0, None, None, False, None, True, 0.9, 1.0),
)


def _call(backend: str, precision: str, row: Row):
    return controller_once(
        backend, precision, row.err, H, row.h_acc, row.err_acc, row.after_reject, row.h_before
    )


def _ratio(h_new: np.floating) -> float:
    """``h_new / h`` in float64, with ``h`` the spec's ``0.1``.

    Dividing by the nominal ``0.1`` reproduces the spec's measured FP32
    deviation, 0.5 ``eps32``; dividing by ``float32(0.1)``, the value the
    controller was handed, gives 0.625 ``eps32``. Both are far inside the
    FP32 tolerance of ``1e-5`` (84 ``eps32``), and at FP64 they are the same.
    """
    return float(np.float64(h_new) / H)


@pytest.mark.parametrize("row", [pytest.param(r, id=r.case) for r in ROWS])
def test_t24_controller(rodas5p_backend: str, precision: str, row: Row) -> None:
    dtype = DTYPES[precision]
    accept, h_new, h_acc, err_acc = _call(rodas5p_backend, precision, row)
    label = f"T24 row {row.case} {precision}"

    assert accept is row.accept, f"{label}: accept {accept}, spec {row.accept}"

    assert type(h_new) is dtype, f"{label}: h_new has type {type(h_new).__name__}"
    ratio = _ratio(h_new)
    dev = abs(ratio - row.ratio)
    tol = REL_TOL[precision]
    unit, unit_name = DEVIATION_UNIT[precision]
    print(f"\n{label}: h_new / h deviates by {dev / row.ratio / unit:.3f} {unit_name}")
    assert dev <= tol * row.ratio, (
        f"{label}: h_new / h = {ratio!r}, spec {row.ratio}, relative deviation "
        f"{dev / row.ratio:.3e} > {tol:g}"
    )

    if row.accept:
        assert h_acc is not None, f"{label}: h_acc is None after an accepted step"
        assert err_acc is not None, f"{label}: err_acc is None after an accepted step"
        assert type(h_acc) is dtype, f"{label}: h_acc has type {type(h_acc).__name__}"
        assert type(err_acc) is dtype, f"{label}: err_acc has type {type(err_acc).__name__}"
        assert h_acc == dtype(H), f"{label}: h_acc {h_acc!r} != h {dtype(H)!r}"
        assert err_acc == dtype(row.err_acc_after), (
            f"{label}: err_acc {err_acc!r} != {dtype(row.err_acc_after)!r}"
        )
        # The sentence under the table is max(err, 1e-2); the two agree.
        assert err_acc == dtype(max(row.err, 1e-2)), f"{label}: err_acc {err_acc!r}"
    else:
        # A rejection changes no state: rows d and e pass 0.1 and 0.5.
        assert row.h_acc is not None
        assert row.err_acc is not None
        assert type(h_acc) is dtype, f"{label}: h_acc has type {type(h_acc).__name__}"
        assert type(err_acc) is dtype, f"{label}: err_acc has type {type(err_acc).__name__}"
        assert h_acc == dtype(row.h_acc), f"{label}: h_acc {h_acc!r} changed"
        assert err_acc == dtype(row.err_acc), f"{label}: err_acc {err_acc!r} changed"
        assert err_acc == dtype(row.err_acc_after), f"{label}: err_acc {err_acc!r}"
