"""ADR 0008 spike: dense pivoted LU per member, thread-local against shared memory.

Throwaway script, not the Phase 1 kernel. It measures the one thing ADR 0008
left open before ``rodas5p.cu`` is written: whether one thread per member can
keep its dense step matrix, pivot indices and eight right-hand sides in
thread-local memory at 15, 35 and 63 states, and what the same storage costs
in shared memory.

One CUDA C source, compiled only through ``omnitool.backends.nvrtc`` (ADR
0004 option set), is rendered per state count, precision and storage variant:

- ``local``: ``real_t mat[N*N]``, ``real_t vec[8*N]`` and ``int piv[N]`` are
  automatic arrays of the kernel, so they live in the thread's local memory.
  128 threads per block, as spec section 4.1.
- ``shared``: the same three arrays are static ``__shared__`` arrays of the
  block, element-major and lane-fastest (element ``e`` of thread ``t`` is at
  ``e * T + t``, the repository's member-fastest convention, so the lanes of
  a warp that touch the same element touch neighbouring words). ``T``, the
  number of threads per block, is the largest count whose storage fits the
  48 kB of static shared memory a block has by default: ``floor(49152 /
  bytes per member)``, capped at 128 and rounded down to a multiple of 32
  from 32 up. The opt-in limit of this architecture is about 99 kB per block
  and about 100 kB per multiprocessor; it is not used, because it changes
  the block size and not the number of members a multiprocessor can hold.

Both variants run the same ``lu_factor`` and ``lu_solve``: partial pivoting
by rows as spec section 3.8 defines it (largest magnitude in rows ``k..n-1``,
the first such row on a tie; a non-finite pivot is ``NON_FINITE``, a zero
pivot ``SINGULAR_MATRIX``), then for each right-hand side a row permutation,
a unit-lower forward substitution and an upper back substitution.

Two entry points:

- ``lu_given`` takes one matrix and eight right-hand sides per member from
  device arrays and returns the eight solutions. It is the correctness check
  and runs before anything is timed: the residual bound of spec T20 on random
  standard-normal matrices and on matrices that need pivoting (``TP``,
  ``P3`` and ``W8`` of spec section 7 as the leading block of an identity, a
  cyclic permutation, and a random matrix with ``1e-20`` in the first pivot
  position), plus the zero-pivot and non-finite statuses.
- ``lu_bench`` is what is timed. Each member assembles ``M = a0 + p_m * a1``
  on-chip from two shared dense tables (no per-member matrix exists outside
  the thread, as in the real kernel), factorises it, solves eight shared
  right-hand sides and writes the sum of the eight solutions. A seeded
  sample of members is checked against the host before the launch is timed.

Every (variant, state count, precision) runs in two fresh processes, the
check and then the timed climb, so that the device memory the first launch
of each kernel reserves is read against a context that has launched nothing
else. Memory is read from the CUDA runtime (``cudaMemGetInfo``, device-wide
free memory) and from ``nvidia-smi`` immediately before and after the
launch; other processes on the display GPU move both by a few MiB. Member
counts climb 128, 1024, 4096, 16384, 65536, 262144; a rung is not launched
when its time, predicted linearly from the rung below, exceeds
``PREDICT_LIMIT_S`` (the display-attached GPU has a 2 s watchdog), and a
failed launch ends the climb. Both outcomes are results and are recorded.

Times are per launch, stream synchronised before the timer stops, the first
launch of every size excluded as warm-up, compile time reported separately.
These are design measurements on the development GPU, not benchmark results.

Run:  uv run --no-sync python benchmarks/spike/lu_spike.py --out benchmarks/spike/out.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]

NRHS = 8
N_STATES = (15, 35, 63)
PRECISIONS: dict[str, tuple[str, type[np.floating]]] = {
    "fp32": ("float", np.float32),
    "fp64": ("double", np.float64),
}
VARIANTS = ("local", "shared")
LADDER = (128, 1024, 4096, 16384, 65536, 262144)
REPORTED = (1024, 16384, 262144)
THREADS_PER_BLOCK = 128  # spec section 4.1
STATIC_SHARED_LIMIT = 48 * 1024  # bytes of static shared memory per block
PREDICT_LIMIT_S = 0.75  # no launch whose predicted time exceeds this
N_CHECK = 256  # members of the correctness batch
N_SAMPLE = 64  # members of every timed launch that are checked on the host
SEED_ENTROPY = 20261130
STATUS_SUCCESS = 0
STATUS_NON_FINITE = 3
STATUS_SINGULAR_MATRIX = 4  # spec section 6; joins status.h with the kernel

# Plain C apart from the CUDA qualifiers. The Python layer substitutes the
# @...@ placeholders; no floating literal appears below the prelude.
SOURCE = r"""
typedef @REAL_T@ real_t;
#define N @N@
#define NRHS @NRHS@
#define SHARED @SHARED@
#define STRIDE @STRIDE@ /* 1 thread-local; threads per block when shared */
#define R_ZERO ((real_t)0)

@STATUS_H@
#define SPIKE_STATUS_SINGULAR_MATRIX 4 /* spec section 6 */

/* Element e of this thread's array is at e * STRIDE + lane: contiguous for a
 * thread-local array (STRIDE 1, lane 0), element-major and lane-fastest for
 * a shared one. */
#define MAT(i, j) mat[((i) * N + (j)) * STRIDE + lane]
#define VEC(k, i) vec[((k) * N + (i)) * STRIDE + lane]
#define PIV(i) piv[(i) * STRIDE + lane]

#if SHARED
#define STORAGE                                \
    __shared__ real_t mat[N * N * STRIDE];     \
    __shared__ real_t vec[NRHS * N * STRIDE];  \
    __shared__ int piv[N * STRIDE];            \
    const int lane = threadIdx.x;
#else
#define STORAGE              \
    real_t mat[N * N];       \
    real_t vec[NRHS * N];    \
    int piv[N];              \
    const int lane = 0;
#endif

/* Spec section 3.8: partial pivoting by rows, first row on a tie. */
static __device__ __forceinline__
int lu_factor(real_t* mat, int* piv, const int lane)
{
    for (int k = 0; k < N; ++k) {
        int p = k;
        real_t big = fabs(MAT(k, k));
        for (int i = k + 1; i < N; ++i) {
            const real_t v = fabs(MAT(i, k));
            if (v > big) {
                big = v;
                p = i;
            }
        }
        PIV(k) = p;
        const real_t pivot = MAT(p, k);
        if (!isfinite(pivot)) {
            return OMNITOOL_STATUS_NON_FINITE;
        }
        if (pivot == R_ZERO) {
            return SPIKE_STATUS_SINGULAR_MATRIX;
        }
        if (p != k) {
            for (int j = 0; j < N; ++j) {
                const real_t tmp = MAT(k, j);
                MAT(k, j) = MAT(p, j);
                MAT(p, j) = tmp;
            }
        }
        for (int i = k + 1; i < N; ++i) {
            const real_t l = MAT(i, k) / pivot;
            MAT(i, k) = l;
            for (int j = k + 1; j < N; ++j) {
                MAT(i, j) -= l * MAT(k, j);
            }
        }
    }
    return OMNITOOL_STATUS_SUCCESS;
}

/* Row permutation, unit-lower forward substitution, upper back substitution. */
static __device__ __forceinline__
void lu_solve(const real_t* mat, const int* piv, real_t* vec, const int k, const int lane)
{
    for (int i = 0; i < N; ++i) {
        const int p = PIV(i);
        if (p != i) {
            const real_t tmp = VEC(k, i);
            VEC(k, i) = VEC(k, p);
            VEC(k, p) = tmp;
        }
    }
    for (int i = 1; i < N; ++i) {
        real_t s = VEC(k, i);
        for (int j = 0; j < i; ++j) {
            s -= MAT(i, j) * VEC(k, j);
        }
        VEC(k, i) = s;
    }
    for (int i = N - 1; i >= 0; --i) {
        real_t s = VEC(k, i);
        for (int j = i + 1; j < N; ++j) {
            s -= MAT(i, j) * VEC(k, j);
        }
        VEC(k, i) = s / MAT(i, i);
    }
}

/* Correctness entry point: a given matrix and NRHS right-hand sides per
 * member. Device arrays are member-fastest: element (e, m) is at
 * e * n_members + m. x is written only for a member that factorised. */
extern "C" __global__
void lu_given(const real_t* mats, const real_t* rhs, real_t* x, int* status,
              const int n_members)
{
    STORAGE
    const int m = blockDim.x * blockIdx.x + threadIdx.x;
    if (m >= n_members) {
        return;
    }
    for (int e = 0; e < N * N; ++e) {
        mat[e * STRIDE + lane] = mats[e * n_members + m];
    }
    for (int e = 0; e < NRHS * N; ++e) {
        vec[e * STRIDE + lane] = rhs[e * n_members + m];
    }
    const int st = lu_factor(mat, piv, lane);
    if (st == OMNITOOL_STATUS_SUCCESS) {
        for (int k = 0; k < NRHS; ++k) {
            lu_solve(mat, piv, vec, k, lane);
        }
        for (int e = 0; e < NRHS * N; ++e) {
            x[e * n_members + m] = vec[e * STRIDE + lane];
        }
    }
    status[m] = st;
}

/* Timed entry point: M = a0 + p[m] * a1 assembled on-chip from two shared
 * row-major tables, one factorisation, NRHS solves of shared right-hand
 * sides, and the sum of the NRHS solutions written member-fastest. */
extern "C" __global__
void lu_bench(const real_t* a0, const real_t* a1, const real_t* rhs, const real_t* p,
              real_t* acc, int* status, const int n_members)
{
    STORAGE
    const int m = blockDim.x * blockIdx.x + threadIdx.x;
    if (m >= n_members) {
        return;
    }
    const real_t pm = p[m];
    for (int e = 0; e < N * N; ++e) {
        mat[e * STRIDE + lane] = a0[e] + pm * a1[e];
    }
    for (int e = 0; e < NRHS * N; ++e) {
        vec[e * STRIDE + lane] = rhs[e];
    }
    const int st = lu_factor(mat, piv, lane);
    if (st == OMNITOOL_STATUS_SUCCESS) {
        for (int k = 0; k < NRHS; ++k) {
            lu_solve(mat, piv, vec, k, lane);
        }
    }
    for (int i = 0; i < N; ++i) {
        real_t s = VEC(0, i);
        for (int k = 1; k < NRHS; ++k) {
            s += VEC(k, i);
        }
        acc[i * n_members + m] = s;
    }
    status[m] = st;
}
"""


# --------------------------------------------------------------------------
# Rendering and layout
# --------------------------------------------------------------------------


def storage_bytes(n: int, dtype: type[np.floating]) -> int:
    """Bytes one member keeps: the matrix, NRHS vectors and the pivot indices."""
    return (n * n + NRHS * n) * np.dtype(dtype).itemsize + 4 * n


def threads_per_block(variant: str, n: int, dtype: type[np.floating]) -> int:
    if variant == "local":
        return THREADS_PER_BLOCK
    t = min(STATIC_SHARED_LIMIT // storage_bytes(n, dtype), THREADS_PER_BLOCK)
    return t - t % 32 if t >= 32 else t


def render(real_t: str, n: int, variant: str, block: int) -> str:
    status_h = (REPO / "src" / "omnitool" / "status.h").read_text(encoding="utf-8")
    subs = {
        "@REAL_T@": real_t,
        "@N@": str(n),
        "@NRHS@": str(NRHS),
        "@SHARED@": "1" if variant == "shared" else "0",
        "@STRIDE@": str(block if variant == "shared" else 1),
        "@STATUS_H@": status_h,
    }
    src = SOURCE
    for key, value in subs.items():
        src = src.replace(key, value)
    return src


# --------------------------------------------------------------------------
# Host-side problems and checks (float64, independent of the device code)
# --------------------------------------------------------------------------


def embed(block: np.ndarray, n: int) -> np.ndarray:
    m = np.eye(n)
    k = block.shape[0]
    m[:k, :k] = block
    return m


def check_batch(
    n: int, dtype: type[np.floating], rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    """Matrices ``[N_CHECK, n, n]`` (values exact in ``dtype``), true solutions
    ``[N_CHECK, NRHS, n]``, a name per special member, expected statuses."""
    w8 = np.eye(8) - np.tril(np.ones((8, 8)), -1)
    w8[:, 7] = 1.0
    tiny = rng.standard_normal((n, n))
    tiny[0, 0] = 1e-20
    nan = rng.standard_normal((n, n))
    nan[0, 0] = np.nan
    specials: list[tuple[str, np.ndarray, int]] = [
        ("TP", embed(np.array([[1e-20, 1.0], [1.0, 1.0]]), n), STATUS_SUCCESS),
        ("P3", embed(np.array([[0.0, 1, 0], [0, 0, 1], [1, 0, 0]]), n), STATUS_SUCCESS),
        ("W8", embed(w8, n), STATUS_SUCCESS),
        ("cyclic", np.roll(np.eye(n), 1, axis=1), STATUS_SUCCESS),
        ("tiny first pivot", tiny, STATUS_SUCCESS),
        ("rank one", embed(np.array([[1.0, 2.0], [2.0, 4.0]]), n), STATUS_SINGULAR_MATRIX),
        ("zero", np.zeros((n, n)), STATUS_SINGULAR_MATRIX),
        ("NaN pivot", nan, STATUS_NON_FINITE),
    ]
    mats = rng.standard_normal((N_CHECK, n, n))
    expected = np.full(N_CHECK, STATUS_SUCCESS, dtype=np.int32)
    names = []
    for i, (name, mat, status) in enumerate(specials):
        mats[i] = mat
        expected[i] = status
        names.append(name)
    mats = mats.astype(dtype).astype(np.float64)
    x_true = rng.standard_normal((N_CHECK, NRHS, n))
    return mats, x_true, names, expected


def t20_ratio(mat: np.ndarray, x: np.ndarray, r: np.ndarray, eps: float) -> float:
    """``max|M x - r| / (n eps (norm_inf(M) max|x| + max|r|))`` in float64.

    Spec T20 asserts this is at most 2.
    """
    n = mat.shape[0]
    resid = float(np.max(np.abs(mat @ x - r)))
    norm_inf = float(np.max(np.sum(np.abs(mat), axis=1)))
    unit = n * eps * (norm_inf * float(np.max(np.abs(x))) + float(np.max(np.abs(r))))
    return resid / unit


# --------------------------------------------------------------------------
# Device memory
# --------------------------------------------------------------------------


def smi_used_mib() -> int | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        return int(out.strip().splitlines()[0])
    except Exception:  # a missing nvidia-smi must not end the run
        return None


def memory_snapshot(cp: Any, label: str) -> dict[str, Any]:
    """Device memory as the CUDA runtime and as ``nvidia-smi`` report it."""
    free, total = cp.cuda.runtime.memGetInfo()
    return {
        "label": label,
        "cuda_free_mib": free / 2**20,
        "cuda_total_mib": total / 2**20,
        "smi_used_mib": smi_used_mib(),
        "pool_mib": cp.get_default_memory_pool().total_bytes() / 2**20,
    }


def reserved_mib(before: dict[str, Any], after: dict[str, Any]) -> dict[str, float | None]:
    smi = None
    if before["smi_used_mib"] is not None and after["smi_used_mib"] is not None:
        smi = float(after["smi_used_mib"] - before["smi_used_mib"])
    return {"cuda": before["cuda_free_mib"] - after["cuda_free_mib"], "smi": smi}


# --------------------------------------------------------------------------
# One (variant, n, precision) in its own process
# --------------------------------------------------------------------------


def run_check(cp: Any, mod: Any, n: int, dtype: type[np.floating], block: int, rng: Any) -> dict:
    """The T20 residual bound through ``lu_given``; nothing is timed here."""
    eps = float(np.finfo(dtype).eps)
    mats, x_true, names, expected = check_batch(n, dtype, rng)
    rhs = np.einsum("mij,mkj->mki", np.nan_to_num(mats), x_true).astype(dtype)
    mats_d = cp.asarray(np.ascontiguousarray(mats.reshape(N_CHECK, n * n).T).astype(dtype))
    rhs_d = cp.asarray(np.ascontiguousarray(rhs.reshape(N_CHECK, NRHS * n).T))
    x_d = cp.full((NRHS * n, N_CHECK), np.nan, dtype=dtype)
    status_d = cp.full(N_CHECK, -1, dtype=np.int32)
    grid = (N_CHECK + block - 1) // block
    mod.get_function("lu_given")(
        (grid,), (block,), (mats_d, rhs_d, x_d, status_d, np.int32(N_CHECK))
    )
    cp.cuda.get_current_stream().synchronize()
    status = cp.asnumpy(status_d)
    x = cp.asnumpy(x_d).T.reshape(N_CHECK, NRHS, n).astype(np.float64)
    r64 = rhs.astype(np.float64)

    ratios = np.full(N_CHECK, np.nan)
    for m in np.flatnonzero(expected == STATUS_SUCCESS):
        if status[m] == STATUS_SUCCESS:
            ratios[m] = max(t20_ratio(mats[m], x[m, k], r64[m, k], eps) for k in range(NRHS))
    n_special = len(names)
    solved = expected == STATUS_SUCCESS
    sol_err = {
        name: float(np.max(np.abs(x[i] - x_true[i])) / (eps * np.max(np.abs(x_true[i]))))
        for i, name in enumerate(names[:2])
    }
    conds = [float(np.linalg.cond(mats[m])) for m in range(n_special, N_CHECK)]
    status_ok = bool(np.array_equal(status, expected))
    ratio_ok = bool(np.all(ratios[solved] <= 2.0))  # NaN (not solved) fails
    return {
        "passed": status_ok and ratio_ok,
        "bound": "max|Mx-r| <= 2 n eps (norm_inf(M) max|x| + max|r|), in float64 (spec T20)",
        "n_matrices": N_CHECK,
        "n_random": N_CHECK - n_special,
        "random_max_ratio_to_n_eps_unit": float(np.max(ratios[n_special:])),
        "random_max_cond": max(conds),
        "special_ratio_to_n_eps_unit": {
            name: (None if np.isnan(ratios[i]) else float(ratios[i]))
            for i, name in enumerate(names)
        },
        "special_status": {name: int(status[i]) for i, name in enumerate(names)},
        "statuses_as_expected": status_ok,
        "solution_error_in_eps_max_abs_x": sol_err,
    }


def gate_sample(
    cp: Any,
    acc_d: Any,
    status_d: Any,
    a0: np.ndarray,
    a1: np.ndarray,
    rhs: np.ndarray,
    p: np.ndarray,
    sample: np.ndarray,
    eps: float,
) -> dict[str, Any]:
    """Every member SUCCESS, and the sampled sums of solutions within the
    T20 bound summed over the right-hand sides."""
    n = a0.shape[0]
    all_success = int(cp.count_nonzero(status_d)) == 0
    acc = cp.asnumpy(acc_d[:, cp.asarray(sample)]).astype(np.float64)
    r64 = rhs.astype(np.float64)
    worst = 0.0
    worst_cond = 0.0
    for col, m in enumerate(sample):
        mat = a0.astype(np.float64) + float(p[m]) * a1.astype(np.float64)
        x_ref = np.linalg.solve(mat, r64.T)  # [n, NRHS]
        resid = float(np.max(np.abs(mat @ acc[:, col] - r64.sum(axis=0))))
        norm_inf = float(np.max(np.sum(np.abs(mat), axis=1)))
        x_sum = float(np.sum(np.max(np.abs(x_ref), axis=0)))
        r_sum = float(np.sum(np.max(np.abs(r64), axis=1)))
        worst = max(worst, resid / (n * eps * (norm_inf * x_sum + r_sum)))
        worst_cond = max(worst_cond, float(np.linalg.cond(mat)))
    return {
        "passed": bool(all_success and worst <= 2.0),
        "all_success": bool(all_success),
        "sample": len(sample),
        "max_ratio_to_n_eps_unit": worst,
        "max_cond": worst_cond,
    }


def run_child(variant: str, n: int, precision: str, mode: str) -> dict[str, Any]:
    """``mode`` is ``"check"`` (``lu_given`` only) or ``"bench"`` (``lu_bench`` only).

    The two run in separate processes because the device reserves local
    memory per kernel on that kernel's first launch; a process that launched
    both would read the second reservation on top of the first.
    """
    import cupy as cp  # type: ignore[import-not-found]

    from omnitool.backends import nvrtc

    real_t, dtype = PRECISIONS[precision]
    eps = float(np.finfo(dtype).eps)
    block = threads_per_block(variant, n, dtype)
    rec: dict[str, Any] = {
        "variant": variant,
        "n": n,
        "precision": precision,
        "threads_per_block": block,
        "storage_bytes_per_member": storage_bytes(n, dtype),
        "shared_bytes_per_block": storage_bytes(n, dtype) * block if variant == "shared" else 0,
    }
    if block < 1:
        rec["error"] = "one member does not fit the static shared memory of a block"
        return rec
    # One stream per (n, precision) and mode, the same for both storage variants.
    key = (n, list(PRECISIONS).index(precision), ("check", "bench").index(mode))
    rng = np.random.default_rng(np.random.SeedSequence(SEED_ENTROPY, spawn_key=key))

    cp.cuda.Device().use()
    cp.zeros(1).sum()  # creates the context
    memory = [memory_snapshot(cp, "context created")]
    rec["memory"] = memory
    try:
        t0 = time.perf_counter()
        mod = nvrtc.compile_module(render(real_t, n, variant, block), f"lu_spike_{variant}")
        rec["compile_s"] = time.perf_counter() - t0  # NVRTC, cubin written, module object
        t0 = time.perf_counter()
        kern = mod.get_function("lu_bench" if mode == "bench" else "lu_given")
        rec["module_load_s"] = time.perf_counter() - t0
    except Exception as exc:
        rec["error"] = f"compile or load failed: {type(exc).__name__}: {exc}"
        return rec
    memory.append(memory_snapshot(cp, "module loaded"))

    if mode == "check":
        try:
            rec["check"] = run_check(cp, mod, n, dtype, block, rng)
        except Exception as exc:
            rec["error"] = f"correctness launch failed: {type(exc).__name__}: {exc}"
            return rec
        memory.append(memory_snapshot(cp, "after the lu_given launch"))
        rec["check"]["launch_reserved_mib"] = reserved_mib(memory[1], memory[2])
        if not rec["check"]["passed"]:
            rec["error"] = "correctness check failed; nothing timed"
        return rec

    rec["launches"] = []
    a0 = rng.standard_normal((n, n)).astype(dtype)
    a1 = rng.standard_normal((n, n)).astype(dtype)
    rhs = rng.standard_normal((NRHS, n)).astype(dtype)
    p_all = rng.random(LADDER[-1]).astype(dtype)
    a0_d, a1_d, rhs_d = cp.asarray(a0.ravel()), cp.asarray(a1.ravel()), cp.asarray(rhs.ravel())
    stream = cp.cuda.Stream(non_blocking=True)

    prev: tuple[int, float] | None = None  # (members, slowest timed launch in s)
    for members in LADDER:
        entry: dict[str, Any] = {"members": members, "grid_blocks": -(-members // block)}
        rec["launches"].append(entry)
        if prev is not None:
            entry["predicted_s"] = prev[1] * members / prev[0]
            if entry["predicted_s"] > PREDICT_LIMIT_S:
                entry["outcome"] = "not run: predicted time over the watchdog margin"
                break
        p = p_all[:members]
        sample = np.sort(rng.choice(members, size=min(N_SAMPLE, members), replace=False))
        try:
            with stream:
                p_d = cp.asarray(p)
                acc_d = cp.full((n, members), np.nan, dtype=dtype)
                status_d = cp.full(members, -1, dtype=np.int32)
                args = (a0_d, a1_d, rhs_d, p_d, acc_d, status_d, np.int32(members))
                grid = (entry["grid_blocks"],)
                stream.synchronize()
                before = memory_snapshot(cp, f"before first launch, {members} members")
                t0 = time.perf_counter()
                kern(grid, (block,), args, stream=stream)
                stream.synchronize()
                entry["first_launch_s"] = time.perf_counter() - t0
                after = memory_snapshot(cp, f"after first launch, {members} members")
                entry["memory_before"] = before
                entry["memory_after"] = after
                entry["launch_reserved_mib"] = reserved_mib(before, after)
                # Everything the device holds for this process beyond CuPy's
                # arrays, since the module was loaded.
                entry["reserved_since_load_mib"] = (
                    memory[1]["cuda_free_mib"] - after["cuda_free_mib"]
                ) - (after["pool_mib"] - memory[1]["pool_mib"])
                entry["gate"] = gate_sample(cp, acc_d, status_d, a0, a1, rhs, p, sample, eps)
                if not entry["gate"]["passed"]:
                    entry["outcome"] = "launched, but the sample gate failed; not timed"
                    break
                first = entry["first_launch_s"]
                reps = 20 if first < 0.01 else 5 if first < 0.3 else 3
                times = []
                for _ in range(reps):
                    t0 = time.perf_counter()
                    kern(grid, (block,), args, stream=stream)
                    stream.synchronize()  # before the timer stops
                    times.append(time.perf_counter() - t0)
        except Exception as exc:
            entry["outcome"] = f"launch failed: {type(exc).__name__}: {exc}"
            break
        entry["outcome"] = "ok"
        entry["reps"] = reps
        entry["launch_s"] = {
            "min": min(times),
            "median": float(np.median(times)),
            "max": max(times),
        }
        entry["ns_per_member"] = entry["launch_s"]["median"] / members * 1e9
        prev = (members, max(times))
        del p_d, acc_d, status_d
    return rec


# --------------------------------------------------------------------------
# Provenance
# --------------------------------------------------------------------------


def _run(cmd: list[str]) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, check=True, cwd=REPO).stdout.strip()


def cpu_model() -> str:
    try:
        if sys.platform == "win32":
            return _run(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"]
            )
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:  # provenance only
        pass
    return platform.processor() or "unknown"


def environment() -> dict[str, Any]:
    import cupy as cp  # type: ignore[import-not-found]
    from cupy_backends.cuda.libs import nvrtc as nvrtc_lib  # type: ignore[import-not-found]

    from omnitool.backends import nvrtc

    props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    fields = ("name", "driver_version", "memory.total", "memory.used")
    smi = _run(["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader"])
    return {
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "cupy": cp.__version__,
        "cuda_runtime": int(cp.cuda.runtime.runtimeGetVersion()),
        "cuda_driver": int(cp.cuda.runtime.driverGetVersion()),
        "nvrtc": ".".join(str(v) for v in nvrtc_lib.getVersion()),
        "nvrtc_options": [*nvrtc.NVRTC_OPTIONS, f"-arch=sm_{nvrtc.device_arch()}"],
        "nvidia_smi": dict(zip(fields, (v.strip() for v in smi.split(",")), strict=True)),
        "gpu_arch": f"sm_{nvrtc.device_arch()}",
        "gpu_multiprocessors": int(props["multiProcessorCount"]),
        "gpu_shared_mem_per_block_bytes": int(props["sharedMemPerBlock"]),
        "gpu_shared_mem_per_multiprocessor_bytes": int(props["sharedMemPerMultiprocessor"]),
        "gpu_shared_mem_per_block_optin_bytes": int(props["sharedMemPerBlockOptin"]),
        "gpu_max_threads_per_multiprocessor": int(props["maxThreadsPerMultiProcessor"]),
        "cpu_model": cpu_model(),
        "cpu_threads": os.cpu_count(),
    }


def git_state() -> dict[str, Any]:
    dirty = subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=REPO).returncode != 0
    return {
        "commit": _run(["git", "rev-parse", "HEAD"]),
        "dirty": dirty,
        "dirty_rule": "tracked files differ from HEAD; untracked files are listed instead",
        "untracked_files": _run(["git", "ls-files", "--others", "--exclude-standard"]).split(),
    }


# --------------------------------------------------------------------------
# Parent: one child per configuration, then the table
# --------------------------------------------------------------------------


def spawn(args: list[str]) -> dict[str, Any]:
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), *args],
        capture_output=True,
        text=True,
        timeout=900,
    )
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[len("RESULT ") :])
    return {"error": f"child exited {proc.returncode} without a result: {proc.stderr[-2000:]}"}


def mib(value: float) -> str:
    return str(round(value) + 0)  # "+ 0" turns a rounded -0 into 0


def table(records: list[dict[str, Any]], members_shown: tuple[int, ...]) -> str:
    head = (
        "| storage | n | precision | threads/block | bytes/member | members | launch "
        "| reserved (MiB) | launch (ms) | per member (ns) |"
    )
    rows = [head, "|---|---:|---|---:|---:|---:|---|---:|---:|---:|"]
    for rec in records:
        lead = (
            f"| {rec['variant']} | {rec['n']} | {rec['precision']} "
            f"| {rec.get('threads_per_block', 'n/a')} | {rec.get('storage_bytes_per_member')} "
        )
        if "error" in rec:
            rows.append(f"{lead}| all | {rec['error']} | n/a | n/a | n/a |")
            continue
        by_members = {e["members"]: e for e in rec["launches"]}
        for members in members_shown:
            e = by_members.get(members)
            if e is None:
                rows.append(f"{lead}| {members} | not reached | n/a | n/a | n/a |")
            elif e["outcome"] != "ok":
                note = e["outcome"]
                if "predicted_s" in e:
                    note += f" (predicted {e['predicted_s']:.2f} s)"
                rows.append(f"{lead}| {members} | {note} | n/a | n/a | n/a |")
            else:
                rows.append(
                    f"{lead}| {members} | ok "
                    f"| {mib(e['reserved_since_load_mib'])} "
                    f"| {e['launch_s']['median'] * 1e3:.3f} | {e['ns_per_member']:.1f} |"
                )
    return "\n".join(rows)


def sig3(value: float) -> str:
    digits = 0 if value >= 100 else 1 if value >= 10 else 2 if value >= 1 else 3
    return f"{value:.{digits}f}"


def summary(records: list[dict[str, Any]]) -> str:
    """One row per configuration: the memory the first ``lu_bench`` launch
    reserved, and per requested member count the median launch time in ms
    with, in brackets, that time per member in ns."""
    counts = " | ".join(f"{m} members: ms (ns/member)" for m in REPORTED)
    rows = [
        f"| storage | n | precision | threads/block | bytes/member | reserved (MiB) | {counts} |",
        "|---|---:|---|---:|---:|---:|" + "---:|" * len(REPORTED),
    ]
    for rec in records:
        lead = (
            f"| {rec['variant']} | {rec['n']} | {rec['precision'].upper()} "
            f"| {rec.get('threads_per_block', 'n/a')} | {rec.get('storage_bytes_per_member')} "
        )
        launches = rec.get("launches", [])
        if "error" in rec or not launches or "launch_reserved_mib" not in launches[0]:
            rows.append(f"{lead}| {rec.get('error', 'first launch failed')} |" + " |" * 3)
            continue
        by_members = {e["members"]: e for e in launches}
        cells = []
        for members in REPORTED:
            e = by_members.get(members)
            if e is None:
                cells.append("not reached")
            elif e["outcome"] != "ok":
                note = e["outcome"].split(":")[0]
                if "predicted_s" in e:
                    note += f" (predicted {e['predicted_s']:.2f} s)"
                cells.append(note)
            else:
                ms = e["launch_s"]["median"] * 1e3
                cells.append(f"{sig3(ms)} ({sig3(e['ns_per_member'])})")
        reserved = mib(launches[0]["launch_reserved_mib"]["cuda"])
        rows.append(f"{lead}| {reserved} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def gpu_utilisation(samples: int = 5) -> list[int]:
    """``nvidia-smi`` utilisation in percent, sampled half a second apart
    before anything of ours runs: the device should be idle."""
    out = []
    for _ in range(samples):
        text = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        out.append(int(text.strip().splitlines()[0]))
        time.sleep(0.5)
    return out


def run_parent(args: argparse.Namespace) -> int:
    script = Path(__file__).resolve()
    busy = gpu_utilisation()
    print(f"GPU utilisation before the run (percent, five samples): {busy}")
    result: dict[str, Any] = {
        "what": "ADR 0008 LU spike: design measurements on the development GPU, "
        "not benchmark results",
        "date": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "script": script.relative_to(REPO).as_posix(),
        "script_sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
        "git": git_state(),
        "gpu_utilisation_before_percent": busy,
        "environment": spawn(["--env"]),
        "parameters": {
            "nrhs": NRHS,
            "ladder": LADDER,
            "predict_limit_s": PREDICT_LIMIT_S,
            "static_shared_limit_bytes": STATIC_SHARED_LIMIT,
            "n_check": N_CHECK,
            "n_sample": N_SAMPLE,
            "seed_entropy": SEED_ENTROPY,
            "fma": "contraction allowed (-fmad=true)",
        },
        "records": [],
    }
    print(json.dumps(result["environment"], indent=2))
    ok = True
    for variant in args.variants:
        for precision in args.precisions:
            stopped: str | None = None  # a smaller n that already failed outright
            for n in args.n:
                if stopped is not None:
                    rec: dict[str, Any] = {
                        "variant": variant,
                        "n": n,
                        "precision": precision,
                        "storage_bytes_per_member": storage_bytes(n, PRECISIONS[precision][1]),
                        "error": f"not run: {stopped}",
                    }
                else:
                    child = ["--variant", variant, "--n", str(n), "--precision", precision]
                    # Correctness first, in its own process; timed only if it passes.
                    rec = spawn(["--child", "check", *child])
                    if "error" not in rec:
                        bench = spawn(["--child", "bench", *child])
                        bench["check"] = rec["check"]
                        bench["check_memory"] = rec["memory"]
                        rec = bench
                    rec.setdefault("variant", variant)
                    rec.setdefault("n", n)
                    rec.setdefault("precision", precision)
                    launches = rec.get("launches", [])
                    if "error" in rec or not launches or launches[0]["outcome"] != "ok":
                        stopped = f"the smallest launch failed at n = {n}"
                result["records"].append(rec)
                check = rec.get("check")
                if check is not None:
                    ok = ok and check["passed"]
                    print(
                        f"[{variant} n={n} {precision}] T20 check "
                        f"{'PASS' if check['passed'] else 'FAIL'}: random max "
                        f"{check['random_max_ratio_to_n_eps_unit']:.3f} of n eps unit "
                        f"(bound 2), lu_given launch reserved "
                        f"{check['launch_reserved_mib']['cuda']:.0f} MiB; compile "
                        f"{rec.get('compile_s', float('nan')):.3f} s, module load "
                        f"{rec.get('module_load_s', float('nan')):.3f} s"
                    )
                print(table([rec], LADDER), flush=True)
    print("\nRequested member counts:\n")
    print(summary(result["records"]))
    if args.out is not None:
        text = json.dumps(result, indent=2) + "\n"
        args.out.write_text(text, encoding="utf-8", newline="\n")  # the repository is LF
        print(f"\nwrote {args.out}")
    print("SPIKE", "correctness PASS on every configuration that ran" if ok else "FAIL")
    return 0 if ok else 1


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--out", type=Path, default=None, help="write the measurements as JSON")
    ap.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    ap.add_argument("--precisions", nargs="+", choices=list(PRECISIONS), default=list(PRECISIONS))
    ap.add_argument("--n", nargs="+", type=int, default=list(N_STATES))
    ap.add_argument("--child", choices=("check", "bench"), help=argparse.SUPPRESS)
    ap.add_argument("--env", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--variant", choices=VARIANTS, help=argparse.SUPPRESS)
    ap.add_argument("--precision", choices=list(PRECISIONS), help=argparse.SUPPRESS)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.env:
        print("RESULT " + json.dumps(environment()))
        return 0
    if args.child:
        rec = run_child(args.variant, args.n[0], args.precision, args.child)
        print("RESULT " + json.dumps(rec))
        return 0
    return run_parent(args)


if __name__ == "__main__":
    raise SystemExit(main())
