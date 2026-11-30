"""Rodas5P tableau, transcribed once, verbatim, as decimal strings.

Method: G. Steinebach, "Construction of Rosenbrock–Wanner method Rodas5P and
numerical benchmarks within the Julia Differential Equations package",
BIT Numer. Math. 63:27 (2023), doi:10.1007/s10543-023-00967-x. Eight stages,
order 5 with an embedded order 4, stiffly accurate, A- and L-stable, with a
fourth-order continuous extension.

Coefficients: the paper prints the order conditions but not the numbers; it
designates the Julia implementation as their source. They are copied here
from the arrays ``RODAS5PA``, ``RODAS5PC``, ``RODAS5Pc``, ``RODAS5Pd``,
``RODAS5PH`` and the value ``gamma`` of ``Rodas5PTableau`` in

    lib/OrdinaryDiffEqRosenbrock/src/rosenbrock_tableaus.jl

of SciML/OrdinaryDiffEq.jl at commit
``24e2fee87faf6580bf813f4ba305c9b4814c3905`` (sha256 of the file
``60cd2aa9035717bb94252fea6da05380af3efa8b87fe29f151d66b92c3f5d443``).
OrdinaryDiffEq.jl is licensed under the MIT "Expat" License, Copyright (c)
2016-2020: ChrisRackauckas, Yingbo Ma, Julia Computing Inc, and other
contributors (its ``LICENSE.md`` at that commit); this attribution stays
with the numbers (ADR 0007, ``docs/PHASE1_SPEC.md`` §3.1).

The numbers come from a numerical optimisation and cannot be re-derived, so
they are checked against the paper instead: as exact ``Fraction`` values
they satisfy the 17 order conditions of its Table 2 and the stiff-accuracy
relations (3.1)–(3.3) to a stated tolerance (spec T10).

The text blocks below are the rows of the Julia arrays, digit for digit;
each token becomes a ``Fraction`` of that decimal string.

The arrays are in the transformed form of Hairer & Wanner, *Solving Ordinary
Differential Equations II*, eq. (IV.7.25), in which a step from
``(t_n, y_n)`` of size ``h`` reads (spec §3.2)

    M = I / (h γ) - J
    Y_i = y_n + Σ_{j<i} a_ij U_j
    M U_i = f(t_n + c_i h, Y_i) + Σ_{j<i} (C_ij / h) U_j + h d_i f_t
    y_{n+1} = Y_8 + U_8,        error estimate U_8

and the continuous extension (spec §3.6)

    K_m = Σ_i H_mi U_i,   m = 1, 2, 3
    y(θ) = (1 - θ) y_n + θ (y_{n+1} + (1 - θ) (K_1 + θ (K_2 + θ K_3)))

Names: ``A`` is ``a`` (8 × 8, strictly lower triangular), ``C`` is the
coupling matrix ``C`` (``RODAS5PC`` is 8 × 7 in the source; the zero eighth
column is added here so that it is the 8 × 8 strictly lower-triangular
matrix of the spec), ``C_NODES`` is the vector ``c``, ``D`` the vector
``d``, ``H`` the 3 × 8 dense-output array and ``GAMMA`` is ``γ``. The keys
of :func:`as_arrays` are the spec's own symbols.

Every other file (the NumPy reference, the device header renderer) takes its
coefficients from here; they are never typed a second time.
"""

from __future__ import annotations

from fractions import Fraction as F

import numpy as np

__all__ = [
    "C_NODES",
    "GAMMA",
    "N_DENSE",
    "N_STAGES",
    "ORDER",
    "ORDER_EMBEDDED",
    "A",
    "C",
    "D",
    "H",
    "as_arrays",
    "render_c",
]

N_STAGES = 8
N_DENSE = 3
ORDER = 5
ORDER_EMBEDDED = 4

# gamma, from the body of Rodas5PTableau.
_GAMMA_SRC = "0.21193756319429014"

# RODAS5PA, 8 x 8.
_A_SRC = """
0 0 0 0 0 0 0 0
3.0 0 0 0 0 0 0 0
2.849394379747939 0.45842242204463923 0 0 0 0 0 0
-6.954028509809101 2.489845061869568 -10.358996098473584 0 0 0 0 0
2.8029986275628964 0.5072464736228206 -0.3988312541770524 -0.04721187230404641 0 0 0 0
-7.502846399306121 2.561846144803919 -11.627539656261098 -0.18268767659942256 0.030198172008377946 0 0 0
-7.502846399306121 2.561846144803919 -11.627539656261098 -0.18268767659942256 0.030198172008377946 1 0 0
-7.502846399306121 2.561846144803919 -11.627539656261098 -0.18268767659942256 0.030198172008377946 1 1 0
"""  # noqa: E501

# RODAS5PC, 8 x 7.
_C_SRC = """
0 0 0 0 0 0 0
-14.155112264123755 0 0 0 0 0 0
-17.97296035885952 -2.859693295451294 0 0 0 0 0
147.12150275711716 -1.41221402718213 71.68940251302358 0 0 0 0
165.43517024871676 -0.4592823456491126 42.90938336958603 -5.961986721573306 0 0 0
24.854864614690072 -3.0009227002832186 47.4931110020768 5.5814197821558125 -0.6610691825249471 0 0
30.91273214028599 -3.1208243349937974 77.79954646070892 34.28646028294783 -19.097331116725623 -28.087943162872662 0
37.80277123390563 -3.2571969029072276 112.26918849496327 66.9347231244047 -40.06618937091002 -54.66780262877968 -9.48861652309627
"""  # noqa: E501

# RODAS5Pc, 8 entries.
_C_NODES_SRC = """
0, 0.6358126895828704, 0.4095798393397535,
0.9769306725060716, 0.4288403609558664, 1, 1, 1,
"""

# RODAS5Pd, 8 entries.
_D_SRC = """
0.21193756319429014, -0.42387512638858027, -0.3384627126235924,
1.8046452872882734, 2.325825639765069, 0, 0, 0,
"""

# RODAS5PH, 3 x 8.
_H_SRC = """
25.948786856663858 -2.5579724845846235 10.433815404888879 -2.3679251022685204 0.524948541321073 1.1241088310450404 0.4272876194431874 -0.17202221070155493
-9.91568850695171 -0.9689944594115154 3.0438037242978453 -24.495224566215796 20.176138334709044 15.98066361424651 -6.789040303419874 -6.710236069923372
11.419903575922262 2.8879645146136994 72.92137995996029 80.12511834622643 -52.072871366152654 -59.78993625266729 -0.15582684282751913 4.883087185713722
"""  # noqa: E501


def _matrix(text: str, rows: int, cols: int) -> tuple[tuple[F, ...], ...]:
    """Parse a block of whitespace-separated decimals, one matrix row per line."""
    lines = text.strip().splitlines()
    out = tuple(tuple(F(tok) for tok in line.split()) for line in lines)
    if len(out) != rows or any(len(row) != cols for row in out):
        raise ValueError(f"expected a {rows} x {cols} block")
    return out


def _vector(text: str, n: int) -> tuple[F, ...]:
    """Parse a block of comma-separated decimals."""
    out = tuple(F(tok) for tok in text.replace(",", " ").split())
    if len(out) != n:
        raise ValueError(f"expected {n} entries")
    return out


# γ, the diagonal of the Rosenbrock matrix Γ.
GAMMA: F = F(_GAMMA_SRC)

# a_ij: Y_i = y_n + Σ_{j<i} a_ij U_j.
A: tuple[tuple[F, ...], ...] = _matrix(_A_SRC, N_STAGES, N_STAGES)

# C_ij: the couplings (C_ij / h) U_j of the stage right-hand sides. The
# source has seven columns; the eighth is zero.
C: tuple[tuple[F, ...], ...] = tuple(
    (*row, F(0)) for row in _matrix(_C_SRC, N_STAGES, N_STAGES - 1)
)

# c_i: the stage times t_n + c_i h.
C_NODES: tuple[F, ...] = _vector(_C_NODES_SRC, N_STAGES)

# d_i: the weights h d_i f_t of the time derivative.
D: tuple[F, ...] = _vector(_D_SRC, N_STAGES)

# H_mi: the dense-output combinations K_m = Σ_i H_mi U_i.
H: tuple[tuple[F, ...], ...] = _matrix(_H_SRC, N_DENSE, N_STAGES)


def as_arrays(dtype: type[np.floating] = np.float64) -> dict[str, np.ndarray]:
    """Return the tableau as NumPy arrays of ``dtype``, keyed by the spec's symbols.

    ``"a"`` and ``"C"`` are ``(8, 8)``, ``"c"`` and ``"d"`` are ``(8,)``,
    ``"H"`` is ``(3, 8)`` and ``"gamma"`` is a zero-dimensional array.

    Each decimal is converted through a Python ``float`` (correctly rounded
    to binary64) and then to ``dtype``; for ``float32`` that is a second
    rounding, which is also what a C compiler does with a 17-digit literal
    assigned to a ``float``.
    """
    return {
        "gamma": np.array(float(GAMMA), dtype=dtype),
        "a": np.array([[float(x) for x in row] for row in A], dtype=dtype),
        "C": np.array([[float(x) for x in row] for row in C], dtype=dtype),
        "c": np.array([float(x) for x in C_NODES], dtype=dtype),
        "d": np.array([float(x) for x in D], dtype=dtype),
        "H": np.array([[float(x) for x in row] for row in H], dtype=dtype),
    }


def _c_literal(x: F) -> str:
    """Render a coefficient to 17 significant digits as a ``real_t`` cast."""
    return f"(real_t){float(x):.17g}"


def render_c() -> str:
    """Render the tableau as C initialisers in terms of ``real_t``.

    The device header is generated from this text (spec §3.1); nothing in
    the kernel sources carries a coefficient of its own.
    """
    lines = [
        "/* Generated from omnitool/tableaus/rodas5p.py; do not edit.",
        " * Rodas5P: G. Steinebach, BIT Numer. Math. 63:27 (2023). Coefficients from",
        " * OrdinaryDiffEq.jl (MIT licence), see the generating module. */",
        f"#define RODAS5P_N_STAGES {N_STAGES}",
        f"#define RODAS5P_N_DENSE {N_DENSE}",
        f"static const real_t RODAS5P_GAMMA = {_c_literal(GAMMA)};",
    ]
    for name, mat in (("A", A), ("C", C)):
        lines.append(
            f"static const real_t RODAS5P_{name}[RODAS5P_N_STAGES][RODAS5P_N_STAGES] = {{"
        )
        lines.extend("    {" + ", ".join(_c_literal(x) for x in row) + "}," for row in mat)
        lines.append("};")
    for name, vec in (("C_NODES", C_NODES), ("D", D)):
        lines.append(f"static const real_t RODAS5P_{name}[RODAS5P_N_STAGES] = {{")
        lines.append("    " + ", ".join(_c_literal(x) for x in vec) + "};")
    lines.append("static const real_t RODAS5P_H[RODAS5P_N_DENSE][RODAS5P_N_STAGES] = {")
    lines.extend("    {" + ", ".join(_c_literal(x) for x in row) + "}," for row in H)
    lines.append("};")
    return "\n".join(lines) + "\n"
