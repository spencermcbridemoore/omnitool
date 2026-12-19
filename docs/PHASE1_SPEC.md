# Phase 1 specification: the linear front door, first cut

- Status: accepted 2026-11-24 (rulings of 2026-11-19 and 2026-11-24);
  amended 2026-11-30 to add member chunking (ADR 0014); corrected and
  clarified 2026-12-02 after the first implementation (§13); amended
  2026-12-09 for bounded launches (ADR 0016) and the other points of §14
  (ruling of 2026-12-09); amended 2026-12-10 after the driver (§15),
  2026-12-13 after the group sums (§16), 2026-12-17 after the benchmark
  (§17; rulings of 2026-12-14 and 2026-12-17), 2026-12-18 for the
  baselines (§18, ADR 0017) and 2026-12-19 for the cubie sweep (§19,
  ADR 0017)
- Governing ADRs: 0001–0003 (scope, precision, verification), 0004–0005
  (backend), 0006 (Phase 1 scope), 0007 (Rodas5P), 0008 (LU), 0009
  (`AffineProblem`), 0010 (scheduling), 0011 (baselines), 0012 (outputs),
  0013 (save-time policy), 0014 (member chunking), 0015 (RydIQule
  extraction entry point), 0016 (bounded launches), 0017 (the baselines'
  pins, ladder and machines).
- Owner of numerics and tableau transcription: the main session (see
  `AGENTS.md`); the coder agent implements modules from this document and
  never changes it.
- Every numeric threshold below was measured on a throwaway NumPy
  implementation before it was written here, as in Phase 0. "Measured"
  values are from that scratch implementation in IEEE arithmetic on the
  host; they are what a correct implementation produces, give or take the
  last bits. The scratch code is not in the repository and is not a source
  for the implementation.

## 1. Purpose

Phase 1 adds the first implicit path: affine-linear systems
`y' = A(t, p) y + c(t, p)` whose matrix and forcing are sums of shared
blocks weighted by per-member scalar coefficients, integrated with the
L-stable Rosenbrock–Wanner method **Rodas5P** using the exact Jacobian, a
**dense LU with partial pivoting per member**, **static cost-sorted
scheduling**, **member chunking**, **bounded launches**, **on-chip linear
observables**, and the
Phase 0 machinery
(per-member controller, save times, FP32 and FP64, status codes). It adds
the **RydIQule adapter** as an optional extra and opens with the **cubie and
modax baselines**. Nothing physics-specific appears in the core.

Out of scope for the first cut (ADR 0006): Radau, sparse or structured LU,
block-per-member layout, more than 35 states on `cuda`, tabulated
coefficient functions, an on-chip steady-state solve for `y0`, compaction or
re-sorting of members between launches (ADR 0016 leaves that decision for
later), mixed precision,
per-member tolerances, events, RNG, sensitivities, and running DOPRI5 on an
`AffineProblem`.

## 2. Public API additions

```python
@dataclass(frozen=True)
class AffineProblem:
    name: str
    n_state: int
    n_params: int
    a0: np.ndarray         # (n_state, n_state) float64
    c0: np.ndarray         # (n_state,) float64
    b: np.ndarray          # (n_coeff, n_state, n_state) float64
    d: np.ndarray          # (n_coeff, n_state) float64
    coeff_numpy: Callable  # coeff_numpy(t, p) -> (g, dg), each (n_coeff,)
    coeff_cuda: str        # C body of  void coeff(real_t t, const real_t* p,
                           #                      real_t* g, real_t* dg)
    time_dependent: bool = True
```

`n_coeff = b.shape[0]` and may be zero, in which case `coeff` is never
called. The member's system at time `t` is

```
A(t, p) = a0 + sum_k g_k(t, p) * b[k]
c(t, p) = c0 + sum_k g_k(t, p) * d[k]
f(t, y) = A y + c,     df/dy = A,     df/dt = sum_k dg_k(t, p) * (b[k] y + d[k])
```

`dg_k` is the exact time derivative of `g_k`. With `time_dependent=False`
the coefficients are evaluated once per member at `t0`, `dg` is ignored and
`df/dt = 0`. Floating constants in `coeff_cuda` are written `REAL(0.5)`, as
in `Problem.rhs_cuda`.

```python
result = omnitool.solve_batch(
    problem, y0, params, t_span, t_save,   # as in Phase 0
    rtol=1e-7, atol=1e-9, precision="fp64", backend="cuda",
    max_steps=100_000, h0=None, fixed_step=None,
    method=None,        # None -> "dopri5" for Problem, "rodas5p" for AffineProblem
    save_mode=None,     # None -> "dense" for dopri5, "clip" for rodas5p (§3.6)
    sort_key=None,      # (n_members,) real, or None (§4.3)
    chunk_size=None,    # members per launch, a multiple of 32, or None (§4.3)
    max_launch_steps=None,  # attempts per member per launch, or None (§4.3)
    observables=None,   # (n_obs, n_state) real, or None (§4.4)
    save_state=True,    # False needs observables; then result.y is None
    groups=None,        # (n_members,) int in [0, n_groups), needs observables
    weights=None,       # (n_members,) real, needs groups
)
```

`omnitool.check_coefficients(problem, params, t, rel=1e-6)` evaluates
`coeff_numpy` and compares `dg` with the central difference
`(g(t + s) - g(t - s)) / (2 s)`, `s = 1e-5 * max(1, |t|)`, in float64 at
every given `t` and member; it raises `ValueError` naming the coefficient
`k` when `|dg_k - fd_k| > rel * max(1, |g_k|, |dg_k|)`.

`BatchResult` gains:

| field              | shape                           | meaning                               |
|--------------------|---------------------------------|---------------------------------------|
| `n_lu`             | `(n_members,)` int32            | LU factorisations (0 for DOPRI5)      |
| `n_solve`          | `(n_members,)` int32            | triangular solve pairs (0 for DOPRI5) |
| `obs`              | `(n_members, n_save, n_obs)`    | `observables @ y`, or `None`          |
| `obs_grouped`      | `(n_groups, n_save, n_obs)`     | weighted group sums, or `None`        |
| `lane_utilisation` | float                           | §4.3                                  |
| `chunk_seconds`    | `(n_chunks,)` float64           | wall time of each chunk's launches, §4.3 |
| `chunk_launches`   | `(n_chunks,)` int32             | launches of each chunk, §4.3          |
| `launch_seconds`   | `(n_launches,)` float64         | wall time of every launch, in order, §4.3 |
| `group_sum_seconds` | float                          | wall time of the group sums, 0 without `groups`, §4.4 |

For Rodas5P `n_fev` counts evaluations of `A(t) Y + c(t)`.

Rules, in addition to Phase 0's: `method="rodas5p"` with a `Problem`, or
`"dopri5"` with an `AffineProblem`, raises `ValueError`; `save_mode="clip"`
with `"dopri5"` raises `ValueError`; shapes of `a0, c0, b, d` that disagree
with `n_state` raise; `n_state > 35` with `backend="cuda"` raises
`ValueError` naming ADR 0008; `sort_key` containing NaN raises;
`chunk_size` that is not a positive multiple of 32 raises;
`max_launch_steps` that is not a positive integer raises, and with
`"dopri5"` it raises `NotImplementedError`; a non-finite entry of `a0`,
`c0`, `b` or `d` raises on every backend, because the blocks become
constants of the kernel source, and so does a non-finite entry of
`observables`, for the same reason, both tested as cast to the run's
precision; on `cuda` more than `2^31 − 1` groups, or more than `2^31 − 1`
blocks of 128 group-sum output elements, raise;
`save_state=False` without `observables` raises; `weights` without
`groups`, or `groups` without `observables`, raises; with
`time_dependent=False`, `coeff_numpy` is evaluated at `t0` and `t_end` for
the first 16 members and a difference in `g` raises. The shared blocks are
cast to the requested precision without a warning.

Details settled by the first implementation: argument validation comes
before the lookup of the backend and method, so a `ValueError` is raised
even where the method is not built on that backend; `observables`,
`save_state=False`, `groups` and `weights` with `method="dopri5"` raise
`NotImplementedError` in Phase 1; `n_groups = max(groups) + 1`, a group
without members gives a row of zeros, and `groups` without `weights` means
unit weights; `observables` and `weights` are cast like `y0` and `params`,
with the same warning on a lossy cast; the `time_dependent=False`
comparison is made in float64, with NaN equal to itself so that a NaN
parameter reaches the solver; `check_coefficients` also raises when the
comparison is not finite; `lane_utilisation` is 1 when no step attempt was
made; `BatchResult.y` is `None` only with `save_state=False`.

## 3. Numerics

### 3.1 Tableau

Rodas5P: G. Steinebach, "Construction of Rosenbrock–Wanner method Rodas5P
and numerical benchmarks within the Julia Differential Equations package",
BIT Numer. Math. 63:27 (2023), doi:10.1007/s10543-023-00967-x. Eight stages,
order 5, embedded order 4, stiffly accurate, with a quartic continuous
extension. The paper prints the order conditions but not the coefficients;
per ADR 0007 they are transcribed verbatim, as decimal strings, from the
arrays `RODAS5PA`, `RODAS5PC`, `RODAS5Pc`, `RODAS5Pd`, `RODAS5PH` and the
value `gamma` in `lib/OrdinaryDiffEqRosenbrock/src/rosenbrock_tableaus.jl`
of SciML/OrdinaryDiffEq.jl at commit
`24e2fee87faf6580bf813f4ba305c9b4814c3905` (sha256 of the file
`60cd2aa9035717bb94252fea6da05380af3efa8b87fe29f151d66b92c3f5d443`, MIT
licence). The transcription lives once in `src/omnitool/tableaus/rodas5p.py`
with that attribution and is rendered into the device header from that file;
it is never typed twice. Coefficients are stored as `Fraction` built from
the decimal strings and rendered to 17 significant digits.

The arrays are in the transformed form of Hairer & Wanner, *Solving ODEs
II*, eq. (IV.7.25). Below, `a` is the 8 × 8 strictly lower-triangular
`RODAS5PA`, `C` the strictly lower-triangular `RODAS5PC` (its eighth column
is zero), `c` and `d` the vectors, `H` the 3 × 8 array, and `γ = gamma`.

### 3.2 One step

From `(t_n, y_n)` with step `h`:

1. `J = A(t_n, p)` and `f_t = sum_k dg_k(t_n, p) (b[k] y_n + d[k])`.
2. `M = I * (1 / (h * γ)) - J`, with the shift computed as written: one
   multiplication, one division, in `real_t`. Factorise `M` (§3.8).
3. For `i = 1..8`: `Y_i = y_n + sum_{j<i} a[i,j] U_j`;
   `r_i = A(t_n + c_i h, p) Y_i + c(t_n + c_i h, p) + sum_{j<i} (C[i,j] / h) U_j + h d_i f_t`;
   solve `M U_i = r_i`.
4. `y_{n+1} = Y_8 + U_8`. The embedded fourth-order solution is `Y_8`, so
   the error vector is `U_8`.

One step attempt costs one factorisation, eight solves and eight
evaluations of `A Y + c`. Rows 6–8 of `a` share their first five entries
and `c_6 = c_7 = c_8 = 1`, so the coefficient function is needed at six
distinct times per attempt; an implementation may reuse them.

### 3.3 Error norm

As Phase 0: `sc_i = atol + rtol * max(|y_n,i|, |y_n+1,i|)`,
`err = sqrt(mean_i((U_8,i / sc_i)^2))`. Accept when `err <= 1`.

### 3.4 Step-size controller

The predictive controller of Gustafsson (Hairer & Wanner II, §IV.8), with
`q = 5` (embedded order plus one), `safe = 0.9`, and step-ratio limits 1/6
and 5:

- `accept = (err <= 1)` and `fac = clamp(err^(1/q) / safe, 1/6, 5)`.
- On an accepted step, if an earlier step of this member was accepted
  (`h_acc` and `err_acc` are those of the most recent one):
  `fac_gus = clamp((h_acc / h) * (err^2 / err_acc)^(1/q) / safe, 1/6, 5)`
  and `fac = max(fac, fac_gus)`.
- `h_new = h / fac`. A rejection uses the first bullet alone and changes no
  state.
- After an accepted step: if the previous attempt was a rejection, the step
  may not grow, `h_new = min(h_new, h)`; otherwise, if the step was adjusted
  to a save time (§3.6), `h_new = max(h_new, h_before)`. Then `h_acc = h`,
  the step actually taken, and `err_acc = max(err, 1e-2)`.
- With `fixed_step` the controller is bypassed and every step is accepted;
  the norm is still computed, and a non-finite norm still ends the member
  with `NON_FINITE`.

The controller is one function, `controller(err, h, h_acc, err_acc,
after_reject, h_before) -> (accept, h_new)` with the state update above,
on the device and in the reference alike, and it has a test entry point
(T24). An implementation may return the updated `h_acc` and `err_acc`
instead of changing them in place, and may take the precision as an
argument. On the device "none" is carried by a flag beside the value, one
flag for the pair `h_acc`, `err_acc` and one for `h_before`, never by a
sentinel step size.

`max_steps` counts accepted plus rejected attempts. A member stops with
`STEP_TOO_SMALL` when `|h| < 16 * eps * max(|t|, 1)`; the floor is tested on
the controller's step, before any adjustment to a save time or to `t_end`.
Before each attempt a member is tested in this order: `SUCCESS` when
`t >= t_end`, then `MAX_STEPS`, then the step floor, and on a device the
bound of the launch last (§4.3).
The attempt in which a member fails is counted in `n_rejected`; `n_lu`,
`n_solve` and `n_fev` of a member that does not finish `SUCCESS` are not
specified.

### 3.5 Initial step

Phase 0's `hinit` (spec §3 there) applied to `f(t, y) = A y + c`, with the
same exponent 1/5; it costs two evaluations, which are counted in `n_fev`.
Then `h = max(h, 100 * 16 * eps * max(|t0|, 1))`. The last rule exists
because a member that starts exactly at rest gets `h = 1e-6` from `hinit`,
which is below the FP32 step floor. (Measured: problem L with `Omega = 0`
finishes `SUCCESS` at both precisions with first step 1e-6 at FP64 and
1.9e-4 at FP32.) A given `h0` is used as it is, with no floor.

### 3.6 Save times (ADR 0013)

Two modes.

**`"clip"` (default for Rodas5P).** Let `t_s` be the next unreached save
time. If `t + 1.01 h >= t_s`, the step is adjusted to land exactly on
`t_s` and `y_{n+1}` is written there, and also at every further save time
that is not beyond `t_s` in the run's precision: save times that are
distinct in float64 can coincide after the cast, and each of them gets the
value. If an adjusted step is accepted and
did not follow a rejection, the next step is `max(h_new, h_before)` where
`h_before` is the step the controller had proposed. A step counts as
adjusted whenever the condition holds, also when it already ends on `t_s`.
With `fixed_step`, steps are adjusted in the same way and the step after an
adjusted one is `fixed_step` again. Every saved value is a step endpoint. A
member takes at least `n_save - 1` steps.

**`"dense"`.** Steps are clipped only to `t_end`, by Phase 0's rule
(`t + 1.01 h >= t_end`). After each accepted step, for every save time in
`(t_n, t_n+1]` with `θ = (t_s - t_n) / h`:

```
K_m = sum_i H[m,i] U_i,   m = 1, 2, 3
y(θ) = (1 - θ) y_n + θ (y_{n+1} + (1 - θ) (K_1 + θ (K_2 + θ K_3)))
```

A save time equal to `t_n+1` is written as `y_{n+1}` itself. The formula
gives `y_n` at `θ = 0` and `y_{n+1}` at `θ = 1` exactly; an implementation
may branch on those two values.

In `"dense"` mode the interpolant is not error-controlled. Its error is
about `2e-4 h^5 |y^(5)|` in every regime, while on a stiff member that sits
on its slow manifold the step-end error and the estimate are orders of
magnitude smaller, so the controller chooses steps the interpolant cannot
follow. Measured on problem PR with `lambda = 1e5` at
`(rtol, atol) = (1e-7, 1e-9)`: 9 steps, error 3.2e-9 at `t_end` and 4.0e-5
at the interpolated save times, 400 times the T14 unit `rtol * ymax + atol`.
`"clip"` gives 8e-5 units on the same problem in 44 steps. `"dense"` is
therefore opt-in, for callers whose stiff members move little between save
times.

### 3.7 What the error estimate does not see

On the imaginary axis the stability functions `R` (order 5) and `R_hat`
(embedded) satisfy, measured from the transcription:

| `y` in `z = i y` | `abs(R - e^z)` | `abs(R - R_hat)` | `abs(R)` |
|-----:|--------:|--------:|-------:|
| 0.5  | 8.0e-8  | 5.1e-6  | 1.0000 |
| 2    | 1.2e-3  | 8.8e-3  | 0.9989 |
| 4.6  | 1.6e-1  | 2.2e-1  | 0.9596 |
| 10   | 1.8     | 6.1e-1  | 0.8348 |
| 50   | 1.1     | 2.4e-1  | 0.2455 |

For `ωh` above about 5 the estimate is smaller than the true error, and
the method damps an oscillation that the exact solution keeps. A weakly
damped oscillation whose amplitude is only a few orders above `atol` is
therefore damped by the method itself, after which nothing flags it. This
is a property of every L-stable one-step method, and
SciPy's Radau shows it on the same problem (3.9e-8 error on member
`s = 0.4` of problem D at `(1e-7, 1e-9)`, 33 units). It is why problem D
has its own bound constant in T14, and it is stated in the user
documentation of `method="rodas5p"`.

### 3.8 Linear algebra

Dense LU with partial pivoting by rows (ADR 0008): at column `k` the pivot
is the entry of largest magnitude in rows `k..n-1`, the first such row on a
tie. A pivot that is not finite ends the member with `NON_FINITE`; a pivot
equal to zero ends it with `SINGULAR_MATRIX`. Magnitudes are compared with
a strict "greater than", so a NaN is the pivot only when it is the first
candidate; anywhere else the elimination carries it to a later pivot. A
matrix that has a non-finite entry and also a zero pivot may therefore end
`SINGULAR_MATRIX` on the device where `cpu` ends `NON_FINITE`; either is
accepted for such a matrix. No scaling, no iterative refinement. Each solve
is a row permutation, a unit-lower forward
substitution and an upper back substitution. On `cpu`, where LAPACK does
the factorisation, a non-finite entry of `M` ends the member with
`NON_FINITE` before the solve and a `LinAlgError` maps to
`SINGULAR_MATRIX`.

### 3.9 Precision

As Phase 0: `real_t` is a template parameter, all constants are rendered in
`real_t`, no fast-math, FMA contraction allowed (ADR 0002).

## 4. Device design

### 4.1 Layout

- One thread per member, 128 threads per block, as Phase 0. Thread *i* owns
  `y`, `Y`, the eight `U_i`, the right-hand side, `f_t`, the assembled
  matrix values, the dense `M` with its pivot indices, the coefficient
  vectors, the controller state and the counters, all in registers or
  thread-local memory. No shared memory and no warp intrinsics.
- The LU spike of ADR 0008 runs before the kernel is written. Its result is
  recorded in that ADR; this section is amended only if the spike fails.
- Device arrays are member-fastest, as Phase 0: `y0_d[n_state, n_members]`,
  `params_d[n_params, n_members]`, `out_d[n_save, n_state, n_members]`,
  `obs_d[n_save, n_obs, n_members]`.
- The kernel template `rodas5p.cu` is plain C in the Phase 0 sense: a
  `coeff` function supplied by templating, `assemble()`, `lu_factor()`,
  `lu_solve()`, `step()`, `controller()`, `dense()` and the driver loop.
  Compile-time parameters: `real_t`, `N_STATE`, `N_PARAMS`, `N_COEFF`,
  `N_OBS`, `TIME_DEPENDENT`, the tables of §4.2 and the `coeff` body.
- Test entry points, as Phase 0 had for `step()` and `dense()`: one step,
  one dense evaluation, one controller evaluation, one factor-and-solve of
  a given matrix and right-hand side per member, and one assembly of
  `A(t, p)` and `c(t, p)`.
- With `max_launch_steps` (§4.3, ADR 0016) a member's state crosses launches
  in device arrays: time, state, next step size, the controller state of
  §3.4 with its flags, the index of the next save time, the counters and the
  status. There is one driver loop: a run without a bound uses a bound that
  cannot be reached, so both do the same arithmetic.

### 4.2 Assembly

The union sparsity pattern of `a0` and all `b[k]` is computed on the host,
in row-major order: `nnz` index pairs and a value table `V[(n_coeff + 1),
nnz]` whose row 0 holds `a0` and row `k + 1` holds `b[k]` on the pattern.
The forcing has the dense table `[c0; d[0..]]`. Both are rendered into the
kernel source as `static const` arrays in `real_t`, like the tableau. A
member assembles `val[e] = V[0][e] + sum_k g_k V[k+1][e]` and uses the
values twice: scattered into the dense `M`, and in the matrix-vector
products of the stages. No per-member matrix exists outside the thread.

### 4.3 Scheduling

With `sort_key`, the host computes `order = argsort(sort_key, stable)`,
launches the members in that order and writes every per-member output back
to the caller's index (ADR 0010). Without it the launch order is the
caller's order.

`lane_utilisation` is computed on the host from the launch order and the
per-member attempt counts `s_m = n_accepted + n_rejected`: pad the launch
order to a multiple of 32 with zeros, split it into consecutive groups of
32 (the warps), and return `sum(s) / sum_over_warps(32 * max(s in warp))`.
It is defined on every backend, so it is tested in CPU CI.

With `chunk_size` (ADR 0014) the launch order is split into consecutive
chunks of `chunk_size` members, the last possibly shorter. For each chunk
in turn the inputs are uploaded, the kernel is launched, the stream is
synchronised and the per-member outputs are downloaded, before the next
chunk starts. `chunk_seconds[j]` is the wall time of chunk `j` from just
before its launch to just after the synchronisation (on `cpu`, the time of
the chunk's loop). Without `chunk_size` there is one chunk. Because
`chunk_size` is a multiple of 32, the warps are the same consecutive groups
of 32 as in a single launch, so every per-member result and
`lane_utilisation` are independent of it. Chunking applies to both methods.
It cannot make a launch shorter than the serial time of the chunk's slowest
member; bounded launches do that.

With `max_launch_steps = K` (ADR 0016) a launch performs at most `K` step
attempts per member, accepted or rejected; the two evaluations of `hinit`
are not attempts. A member that has not finished keeps its state on the
device (§4.1), and the chunk is launched again until every member of it has
finished; only then are the chunk's outputs downloaded. `max_steps` counts
a member's attempts over all launches. A finished member's thread returns
at once in later launches; members are neither compacted nor re-sorted.
`BatchResult.status` never shows an unfinished member.

`chunk_launches[j]` is the number of launches of chunk `j`. With `a` the
largest attempt count in the chunk it satisfies
`max(1, ceil(a / K)) <= chunk_launches[j] <= ceil(a / K) + 1`: a failure
that is detected before an attempt may be found one launch after the
member's last attempt. Without `max_launch_steps`, and on `cpu`, it is 1,
and 0 for a chunk without members. `launch_seconds` holds the wall time of
every launch of the batch in order, each from just before the launch to
just after the synchronisation, so its length is the sum of
`chunk_launches`; `chunk_seconds[j]` runs from just before the chunk's
first launch to just after its last synchronisation. On `cpu`
`launch_seconds` equals `chunk_seconds` for the chunks that have members.

Every per-member result, `obs_grouped` and `lane_utilisation` are bitwise
independent of `max_launch_steps`. It is built for `method="rodas5p"` on
`cuda`; on `cpu`, which has no launches, the argument is validated and has
no other effect; `"dopri5"` does not take it. The caller chooses the value;
nothing is automatic.

### 4.4 Outputs

With `observables = W`, the kernel writes `W y` at each save time into
`obs_d`; `W` is rendered into the kernel source. With `save_state=False`
`out_d` is not allocated. Group sums (ADR 0012) are a second kernel with one
thread per output element `(group, save, obs)`; it walks the members of its
group in increasing caller index and accumulates `weights[m] * obs[m]`
sequentially. The kernel reads no status: a member whose status is not
`SUCCESS` contributes what it wrote, its values at the save times it reached
and NaN afterwards.
With chunking, `out_d` holds one chunk at a time. When `groups` is given,
`obs_d` holds the whole batch and stays on the device until the group-sum
kernel has run once, after the last chunk; otherwise it too holds one
chunk. The batch-wide `obs_d` is the chunks' blocks one after another, each
`[n_save, n_obs, n_chunk]` and member-fastest, so that the driver addresses
a chunk as it always does; the group-sum kernel is given each member's
position and stride. The per-member `obs` is still returned.

The group-sum launch is one launch, not bounded by `max_launch_steps`: it
lasts as long as its largest group. Measured on the workstation's RTX 4090:
0.05 to 0.2 µs per member of a group, rising with the group's size and with
the number of output elements, so that groups of up to about 2 million
members stay under 0.75 s. `group_sum_seconds` is its wall time, from just
before the launch to just after the synchronisation; on `cpu` it is the
time of the host loop; without `groups` it is 0.

## 5. Backends

| backend | what runs |
|---------|-----------|
| `cpu`   | `reference/rodas5p_numpy.py`: plain NumPy, one member at a time, written from the paper and Hairer & Wanner II, sharing only the tableau file; linear solves through `numpy.linalg.solve`; group sums by a Python loop in the same order as the device |
| `cuda`  | `rodas5p.cu` compiled by NVRTC through `omnitool.backends.nvrtc` (ADR 0004 option set) and loaded with `RawModule(path=...)` |

`cpu` is the oracle and runs on every CI push; on `cpu` `n_lu` is the number
of step attempts and `n_solve` eight times that, by definition. `cuda` runs
on the workstation's 4090 before every kernel push.

## 6. Status codes

Phase 0's codes are unchanged. One is added to `status.h` and the `IntEnum`:

| code | name              | meaning                                   |
|-----:|-------------------|-------------------------------------------|
|    4 | `SINGULAR_MATRIX` | a pivot of the step matrix was exactly 0  |

## 7. Test problems

Defined once in `tests/problems_affine.py`, each with a NumPy and a C
coefficient function. Save grids: `linspace(0, T, 51)` for L, S1 and Q,
`linspace(0, T, 41)` for PR and D.

**L — constant-coefficient 3-state.** Phase 0's problem L in affine form:
`a0 = 0`, `c0 = 0`, `g = (Gamma, Omega, Delta)`, `time_dependent=False`,

```
b[Gamma] = diag(-1/2, -1/2, -1)        d[Gamma] = (0, 0, -1)
b[Omega] = [[0,0,0],[0,0,-1],[0,1,0]]  d[Omega] = 0
b[Delta] = [[0,1,0],[-1,0,0],[0,0,0]]  d[Delta] = 0
```

`y0 = (0, 0, -1)`, `Gamma = Omega = 1`, `Delta in {0, 2, 20, 200}`, `T = 10`.
Reference: Phase 0's closed form.

**S1 — chirped 3-state.** As L with `params = (Gamma, Omega)`,
`g = (Gamma, Omega, 2 + 3 sin(1.5 t))`, `dg = (0, 0, 4.5 cos(1.5 t))`.
Reference: SciPy DOP853 at `rtol = 1e-13, atol = 1e-15`.

**Q — pure quadrature.** `n_state = 1`, `a0 = 0`, `b[0] = 0`, `d[0] = 1`,
`g = cos t`, `dg = -sin t`, `y0 = 0`, `T = 10`. Reference: `y = sin t`.

**PR — Prothero–Robinson.** `y' = -lambda (y - sin t) + cos t`,
`params = (lambda,)`, `n_coeff = 3`: `g = (lambda, lambda sin t, cos t)`,
`dg = (0, lambda cos t, -sin t)`, `b[0] = [[-1]]`, `b[1] = b[2] = 0`,
`d[0] = 0`, `d[1] = d[2] = 1`. `T = 2`, `lambda in {1, 1e2, 1e5}`. Reference:
`y(t) = sin t + e^{-lambda t} y0`. "On the manifold" means `y0 = 0`, "off"
means `y0 = 1`.

**D — 15-state stiff ladder.** A four-level ladder master equation in a
real basis, built by a generator in the test module with no physics package.
With `rho` a 4 × 4 Hermitian matrix of unit trace,

```
drho/dt = -i [Hm, rho] + sum_(i->j) G_ij (L rho L^T - (L^T L rho + rho L^T L)/2)
          + G_t (|0><0| tr(rho) - rho),          L = |j><i|
Hm = -diag(0, g0, g0 + g1, g0 + g1 + g2)
     + (g3/2)(|0><1| + h.c.) + (g4/2)(|1><2| + h.c.) + (g5/2)(|2><3| + h.c.)
G_10 = 38, G_21 = 0.3, G_32 = 0.1, G_t = 0.6
```

and state `y = (rho_11, rho_22, rho_33, Re rho_01, Re rho_02, Re rho_03,
Re rho_12, Re rho_13, Re rho_23, Im rho_01, ..., Im rho_23)` with
`rho_00 = 1 - rho_11 - rho_22 - rho_33` eliminated. `params` has seven
entries; `g_k = p_k` for `k = 0..4`, `g_5 = p_5 (1 + p_6 sin(pi t))`,
`dg_5 = p_5 p_6 pi cos(pi t)`. The blocks are obtained by unit
perturbations of the six coefficients. The generator is checked by: `a0`
has 17 nonzeros and `sum|a0| = 163`; the `b[k]` have 6, 8, 6, 12, 12, 12
nonzeros; only `d[3]` is nonzero (one entry, 0.5, at index 9); `c0 = 0`;
the union pattern has 65 entries including the whole diagonal; and
`a0 + sum p_k b[k]` reproduces a direct evaluation at 100 random parameter
points to `<= 1e-14` relative (measured 2.1e-16).

Members: shifts `s in {0, 0.1, 0.4, 1, 2}` with
`params = (-2000 s, 3250 s, 0, 3, 15, 5, 0.3)`, `T = 4`. `y0` is the steady
state with the last coupling off: `y0 = -A^{-1} c` at `p_5 = 0`, solved in
float64 on the host. Reference: SciPy Radau with the analytic Jacobian at
`rtol = 1e-13, atol = 1e-16`, restarted at every save time so that each
reference value is a step endpoint and not SciPy's interpolant; it agrees
with DOP853 at
`rtol = 1e-13, atol = 1e-17` to 7.6e-15 on every member (a test asserts
`<= 1e-13`). The members' largest state magnitudes are 1.6e-1, 7.4e-3,
1.9e-3, 7.5e-4, 3.7e-4 and their largest swings 1.6e-1, 1.4e-5, 1.8e-7,
1.4e-8, 2.1e-9; the spectral radius of `A` runs from 30 to 6500. An
explicit method needs 113 to 16,368 steps on them (SciPy RK45 at
`(1e-7, 1e-9)`).

**LU matrices.** `P3 = [[0,1,0],[0,0,1],[1,0,0]]`;
`TP = [[1e-20, 1],[1, 1]]`; `W8`, the 8 × 8 matrix with ones on the
diagonal and in the last column and `-1` below the diagonal; `R15` and
`R35`, standard normal matrices from `default_rng(7)` drawn in that order;
and `M = I / (h γ) - A` of problem D for `s in {0.4, 2}`, `h in {0.05, 4}`.
Right-hand sides are `M x` for a standard normal `x` from a fresh
`default_rng(3)` for each matrix. The D matrices use `A` at `t = 0`.

## 8. Acceptance tests (concrete assertions)

Numbering continues from Phase 0. Each test is parameterised over the
implemented backends and, where stated, over precision. `save_mode` is
`"clip"` unless stated. `unit = rtol * ymax + atol`, with `ymax = max|y_ref|`
over the member's save grid. All tests must pass on `cpu` in CI and on
`cuda` on the 4090 before any Phase 1 benchmark number is recorded. The
thresholds were calibrated on the host; one that fails on `cuda` is reported
to the spec owner with the measured number and is not loosened by the
implementer.

On a device backend every test that calls `solve_batch` with
`method="rodas5p"` passes `max_launch_steps = 256` unless it states another
value; T16(f) shows that the value cannot change a result. The reason is
the workstation's display GPU, where every launch must stay under 0.75 s:
at FP64 the T14 runs of problem D at `(1e-10, 1e-14)` need 504, 3168, 5928,
8913 and 12173 step attempts for the five shifts, and L with `Delta = 200`
at `(1e-10, 1e-12)` needs 17517 (measured on `cpu`). One attempt of the
15-state driver takes 0.31 ms there in FP64 with a full block and 0.028 ms
at 3 states, and a launch of 256 attempts 79 ms and 7 ms (measured in step
6). Tests that pass
`groups` are parameterised over the backends that implement group sums.

**T10 — Tableau identities** (precision-independent, exact `Fraction`
arithmetic on the transcribed decimals). Convert to the standard form:
`Γ = (I/γ − C)^{-1}`, `α = a Γ`, `β = α + Γ`, `m = (a[8,1..7], 1)`,
`b = m Γ`, `m_hat = (a[7,1..6], 1, 0)`, `b_hat = m_hat Γ`. Assert:
`Γ` is lower triangular with every diagonal entry equal to `γ` exactly;
`α` is strictly lower triangular exactly; `|sum_j α[i,j] − c_i| <= 1e-13`
and `|sum_j Γ[i,j] − d_i| <= 1e-13` for every row (measured 4.0e-15,
2.4e-15); rows 6, 7, 8 of `a` agree in entries 1–5 and
`a[7,6] = a[8,6] = a[8,7] = 1` exactly; `b_i = β[8,i]` and
`b_hat_i = β[7,i]` exactly (stiff accuracy); the 17 order conditions of the
paper's Table 2 hold for `b` with residual `<= 1e-13` (measured 5.5e-15);
conditions 1–8 hold for `b_hat` with residual `<= 1e-13` (measured 4.0e-15)
and condition 9 fails for `b_hat` by `>= 1e-3` (measured 7.3e-3), so the
embedded order is exactly 4. In float64 from the same data:
`|R(−1e8)| <= 1e-6` and `|R_hat(−1e8)| <= 1e-7` (measured 1.25e-7, 2.2e-9);
`max |R(iy)| <= 1 + 1e-12` and the same for `R_hat` over
`y = logspace(−3, 6, 4001)`; `|R(−1) − R_hat(−1)| >= 1e-5` (measured
9.4e-5); and the continuous weights
`w(θ) = θ m + θ (1 − θ)(H_1 + θ H_2 + θ² H_3)`, converted by `Γ`, satisfy
conditions 1–8 with right-hand sides scaled by `θ^n` to `<= 1e-12` at
`θ in {0.25, 0.5, 0.75, 1}` (measured 1.8e-14). The rendered device header
reproduces every coefficient to within 1 ulp of `real_t`.

**T11 — Convergence slope (fixed step, FP64)** on S1 with
`fixed_step = T/N`, `N in {80, 160, 320, 640, 1280}`, and
`t_save = (0, T)` here and in T13(a) so that no step is adjusted to a save
time (with §7's grids the adjusted steps lower the slopes to 4.75 on S1 and
2.10 on PR): least-squares slope of
`log(err)` against `log(h)`, `err = max|y(T) − y_ref(T)|`. Assert
`4.5 <= slope <= 5.5` (measured 4.84) and `err(N = 1280) < 1e-10` (measured
1.4e-11). A step that omits the `h d_i f_t` term measures 2.20 and fails.
On PR, on the manifold, `lambda = 1`, `N in {8, 16, 32, 64, 128}`: assert
`4.5 <= slope <= 5.5` (measured 5.04).
*FP32 variant (precision consistency):* on S1 and on PR with `lambda = 1`,
`N in {40, 80, 160, 320}`: assert
`max|y_fp32(T) − y_fp64(T)| <= 300 * eps32 * max(1, ymax)`, `eps32 = 2^-23`
(measured at most 46 `eps32`). No FP32 slope is asserted.

**T12 — Error-estimator scaling and non-vanishing (one step, FP64)**: for
`h in {0.5, 0.25, 0.125, 0.0625, 0.03125}` take one step from `y0` and
record `est = max|U_8|` and `true = max|y_1 − y_exact(h)|`, on L with
`Delta = 2`, L with `Delta = 0`, and Q. Assert for every consecutive pair
`4.5 <= log2(est(h)/est(h/2)) <= 5.5` (measured 5.02–5.43 on L, 4.97–5.00
on Q); `est(h) >= true(h)` for every `h`; and `est(h) > 1e-12` for every
`h` (smallest measured 6.2e-12). The estimate must not vanish on a linear
constant-coefficient problem or on a pure quadrature. *FP32 variant:* on L
with `Delta = 2`, `h in {1, 0.5, 0.25}`: `est_fp32` is within 10 % of
`est_fp64` (measured 0.1 %, 0.1 %, 2.2 %). The same assertions run on
`cuda` through the one-step entry point.

**T13 — Stiff accuracy and L-stability** on PR.
(a) Stiff order, FP64, on the manifold, `lambda = 1e5`, `fixed_step = 2/N`,
`t_save = (0, 2)`,
`N in {8, 16, 32, 64, 128}`, `err = |y(2) − sin 2|`: every consecutive
ratio satisfies `log2 >= 2.5` (measured 3.02–3.04), `err(N = 8) < 1e-8` and
`err(N = 128) < 1e-12` (measured 9.8e-10, 2.2e-13).
(b) L-stability, both precisions, one step from `y0 = 1`:
`|y_1 − sin h| <= 1e-4` for `(lambda, h) = (1e6, 1)` and `<= 1e-2` for
`(1e5, 0.1)` (measured 1.25e-5 and 1.25e-3 at both precisions).
(c) On the manifold, both precisions, one step with
`(lambda, h) = (1e6, 1)`: `|y_1 − sin h| <= 1e-6` (measured 2.9e-9 at FP64,
3.2e-8 at FP32).

**T14 — Agreement with reference under tolerance-scaled bounds**
(adaptive, every save time). Assert `status == SUCCESS` and
`max|y − y_ref| <= K * unit` for every member, with

| problems       | precision | `(rtol, atol)` pairs                | `K` | measured, in units |
|----------------|-----------|-------------------------------------|----:|--------------------|
| L, S1, Q, PR   | FP64      | `(1e-7, 1e-9)`, `(1e-10, 1e-12)`    |  10 | at most 0.61       |
| L, S1, Q, PR   | FP32      | `(1e-4, 1e-6)`, `(2e-5, 1e-7)`      |  10 | at most 0.61       |
| D              | FP64      | `(1e-7, 1e-9)`, `(1e-10, 1e-14)`    | 200 | at most 57.6, 61.2 |
| D              | FP32      | `(1e-4, 1e-6)`, `(2e-5, 1e-7)`      | 200 | at most 9.1        |

PR runs on the manifold for all three `lambda` and off it for
`lambda = 1e5`. D's constant is larger for the reason given in §3.7; at
`(1e-10, 1e-14)` the bound on member `s = 2` is 0.5 % of that member's
swing, so the assertion is not vacuous. D at `(1e-10, 1e-12)` is not
asserted (measured 288 units on `s = 2`).
*`"dense"` mode:* the same table holds for L, S1, Q, D and for PR with
`lambda in {1, 1e2}` (measured at most 0.73; on D at most 61.2 at FP64 and
9.6 at FP32). For PR with
`lambda = 1e5` only the value at `t_end` is asserted, `<= 10 * unit`
(measured at most 0.08); the interpolated save times are not (measured up
to 417 units, §3.6).

**T15 — Dense-output accuracy** (`"dense"` mode; the ratios at FP64, the two
endpoint identities at both precisions): on L with `Delta = 2` and
on S1, one fixed step from `y0` of size `h in {0.4, 0.2, 0.1, 0.05}`;
`e(h)` is the largest error of the interpolant over
`θ in {0.25, 0.5, 0.75}`. Assert `e(h)/e(h/2) >= 2^4.5` for every
consecutive pair (measured 31–32 on L, 46–78 on S1), and that
`dense(θ = 0) == y_n` and `dense(θ = 1) == y_n+1` bitwise.

**T16 — Batch-order and scheduling invariance.**
(a) Two batches of 64 members: L with the four `Delta` values cycled, and D
with the five shifts cycled; member `i` of the L batch has `Omega`
multiplied by `1 + 1e-3 i`, and member `i` of the D batch has the
modulation depth `p_6` multiplied by it, so no two members are alike. Solve;
solve again with the members permuted by a fixed random permutation (seed
0); un-permute. Assert `y`, `obs`, `status` and all counters are bitwise
equal on every backend and precision, and that `n_accepted` is not constant
across the members of each batch.
(b) The same D batch solved with `sort_key = None`, with
`sort_key = shift`, and with a random key: all per-member outputs bitwise
equal.
(c) `lane_utilisation`, pure function: step counts `[1]*32 + [3]*32` in
that launch order give exactly 1; the same counts interleaved give exactly
`2/3`; 33 members of one step give `33/64`.
(d) FP64 `(1e-7, 1e-9)`, 160 members of D, the five shifts cycled, no
perturbation: `lane_utilisation <= 0.55` without a key and `>= 0.99` with
`sort_key = shift` (expected 0.447 and 1 from the measured attempts 113,
404, 271, 72, 43).
(e) Chunking. The D batch of (a) with `sort_key = shift` and the
observables, groups and weights of T22, solved with `chunk_size` `None`,
32, 64 and 128, at both precisions: every per-member output, `obs_grouped` and
`lane_utilisation` are bitwise equal across the four runs;
`len(chunk_seconds)` is 1, 2, 1 and 1, and every entry is finite and
positive. `chunk_size = 48` and `chunk_size = 0` raise `ValueError`. Phase
0's L batch of T6 with `method="dopri5"` and `chunk_size = 32` is bitwise
equal to the same batch without chunking.
(f) Bounded launches. The D batch of (a) with `sort_key = shift` and the
observables of T22, at both precisions, solved with `max_launch_steps`
`None`, 1000, 64 and 7, each with `chunk_size` `None` and 32: every
per-member output and `lane_utilisation` are bitwise equal across the eight
runs, and so is `obs_grouped` with the groups and weights of T22 on a
backend that has group sums. In each run
`len(launch_seconds) == sum(chunk_launches)`, every entry of
`launch_seconds` is finite and positive, and `chunk_launches[j]` lies in
`[max(1, ceil(a_j / K)), ceil(a_j / K) + 1]` with `a_j` the largest attempt
count in chunk `j`; it is exactly 1 with `None`, and on `cpu` with any
value. (The unbounded run of this batch is the longest launch any test
makes on a device: 404 attempts at FP64, measured at 79 ms on the
workstation.) `max_launch_steps` of 0, −1, 2.5 or `True` raises
`ValueError`; with `method="dopri5"` it raises `NotImplementedError`.

**T17 — Step, evaluation and factorisation counts** (FP64 `(1e-7, 1e-9)`;
FP32 `(1e-4, 1e-6)`). Attempts are `n_accepted + n_rejected`:

| problem              | FP64 attempts in | measured | FP32 attempts in | measured |
|----------------------|------------------|---------:|------------------|---------:|
| L Delta=0            | `[50, 100]`      |       56 | `[50, 100]`      |       53 |
| L Delta=2            | `[60, 180]`      |      100 | `[50, 100]`      |       53 |
| L Delta=20           | `[420, 1260]`    |      701 | `[150, 460]`     |      256 |
| L Delta=200          | `[2800, 8300]`   |     4627 | `[760, 2300]`    | 1271–1273 |
| S1                   | `[190, 560]`     |      310 | `[70, 210]`      |  116–117 |
| Q                    | `[56, 170]`      |       93 | `[50, 100]`      |       56 |
| PR on, each `lambda` | `[40, 80]`       |       44 | `[40, 80]`       |    44–45 |
| PR 1e5 off           | `[55, 170]`      |       92 | `[40, 110]`      |       60 |
| D s=0                | `[68, 200]`      |      113 | `[40, 100]`      |       41 |
| D s=0.1              | `[240, 730]`     |      404 | `[40, 100]`      |       55 |
| D s=0.4              | `[160, 490]`     |      271 | `[40, 100]`      |       41 |
| D s=1                | `[43, 130]`      |       72 | `[40, 100]`      |       41 |
| D s=2                | `[40, 80]`       |       43 | `[40, 100]`      |       41 |

Assert for every member `n_lu == attempts`, `n_solve == 8 * attempts`,
`n_fev == 8 * attempts` plus 2 if `h0` was automatic,
`n_rejected <= 0.4 * n_accepted` (largest measured 0.24, FP32 L with
`Delta = 20`), and `status == SUCCESS`. In `"dense"` mode at FP64, where
the save grid sets no floor: L `Delta = 0` in `[21, 63]`, S1 in
`[170, 520]`, D `s = 2` in `[4, 15]` (measured 35, 288, 6). The last row is
the point of the phase: SciPy RK45 needs 16,368 steps on that member.
The FP32 counts depend on the order of floating-point operations: two host
implementations of this spec differ by up to 4 attempts. The FP64 counts
do not: independently written host implementations agree on every one. So on
`cpu` at FP64 the attempts of every row, the `"dense"` rows included, are
also asserted to lie within `max(2, 1 %)` of the measured value. (Of seven
wrong controllers tried, five move at least one row beyond that; T24
catches all seven. The margin was calibrated on one platform.)

**T18 — Status codes.** L `Delta = 200` with `max_steps = 100` returns
`MAX_STEPS` with `n_accepted + n_rejected == 100` and NaN from the first
unreached save time; the same holds with `max_launch_steps = 30`, because
attempts are counted over launches. A member with `y0 = NaN` returns
`NON_FINITE` after at
most one attempt. A member with a NaN parameter returns `NON_FINITE`. The
one-state problem `a0 = [[v]]`, `n_coeff = 0`, with `fixed_step = 0.5` and
`v = 1 / (0.5 * γ)` computed in the run's precision, returns
`SINGULAR_MATRIX` with no accepted step. L with `Omega = 0` (a member
exactly at rest) returns `SUCCESS` at both precisions with `y == y0` at
every save time. L with `Delta = 2` on `t_span = (0, 1)` at FP32
`(1e-4, 1e-6)`, with the save times `(0, 0.5, 0.5 + 1e-9, 1)` and with
`(0, 0.5, 1 − 1e-9, 1)`, two of which coincide after the cast, returns
`SUCCESS` in both save modes with every row finite and the two coinciding
rows bitwise equal (§3.6; measured on `cpu`: 7 attempts in `"clip"`, 6 in
`"dense"`). The `IntEnum` equals the header.

**T19 — CPU reference independence and GPU-vs-CPU agreement.** The NumPy
reference imports only `numpy` and the tableau module; a test asserts that
`reference/rodas5p_numpy.py` contains no import of `omnitool.backends`,
`scipy` or `omnitool.reference.dopri5_numpy`. For every run of T14, each
device backend agrees with `cpu` to `max|Δy| <= 2 * K * unit` and
`|attempts − attempts_cpu| <= max(3, 0.05 * attempts_cpu)`. For PR with
`lambda = 1e5` in `"dense"` mode only the value at `t_end` is compared, as
in T14: at the interpolated save times two host implementations of this
spec differ by up to 9.1 units at FP32. Bitwise
equality across backends is not asserted. (These two bounds carry over
Phase 0's form with a wider count allowance for the different LU. They
could not be calibrated without a device; the first `cuda` run confirmed
them. Measured on the workstation's RTX 4090: at FP64 the attempts are
equal in all 60 runs and the gap is at most 2.3e-4 of its bound; at FP32
the gap is at most 0.036 of its bound and the attempt difference at most
0.52 of its allowance.)

**T20 — Factor-and-solve** (both precisions, through the test entry point;
on `cpu` this exercises `numpy.linalg.solve`). For every matrix `M` and
right-hand side `r` of §7: `max|M x − r| <= 2 n eps (norm_inf(M) max|x| +
max|r|)`, evaluated in float64 (measured at most 0.12 of
`n eps (...)`). The residual is that of the system the solver received:
`M` and `r` as cast to the run's precision. `TP` and `P3` in particular
return the exact solution to `4 eps`, that is
`max|x − x_exact| <= 4 eps max|x_exact|` with `x_exact` the exact rational
solution of that system; an implementation without pivoting returns
`x_1 = 0` on `TP`. The
matrices `[[1, 2], [2, 4]]` and the 3 × 3 zero matrix report a zero pivot.

**T21 — Coefficient check.** `check_coefficients` passes on S1, Q, PR and D
at 64 times drawn uniformly on `[0, T]` (seed 0; the largest measured
difference is 0.3 % of the threshold). With S1's `dg` replaced by
`(0, 0, 4.5 sin(1.5 t))` it raises `ValueError` naming coefficient 2.
With `time_dependent=False` set on S1, `solve_batch` raises `ValueError`
on every backend, because `g` differs between `t0` and `t_end`.

**T22 — Observables and group sums.** With
`W = default_rng(0).standard_normal((2, n_state))` on the D batch of T16(a):
`|obs − y W^T| <= n_state * eps * (|y| |W|^T)` elementwise; `obs` with
`save_state=False` is bitwise equal to `obs` with `save_state=True`, and
`result.y is None`. With `groups = i mod 4` and
`weights = default_rng(1).random(64)`: `obs_grouped` is bitwise independent
of `sort_key`; it
equals a sequential host sum in caller order to
`<= n_g * eps * sum|w obs|` per element, `n_g` the group size; and after a
permutation of the caller's members (groups and weights permuted with them)
it changes by at most the same bound (measured 0.006 of it for 561-member
sums, and 0.10–0.14 for the 16-member groups of this batch; on `cuda` 0.11
against the host sum and 0.15 after the permutation). With `groups`,
`group_sum_seconds` is finite and positive; without, it is exactly 0.

**T23 — Assembly** (both precisions, through the test entry point). For
problem D at the five shifts and `t in {0, 1.3, 4}`: the assembled matrix
equals the float64 `a0 + sum g_k b[k]` elementwise to
`(n_coeff + 2) * eps * (|a0| + sum |g_k| |b[k]|)`, and likewise the
forcing (measured: exact at FP64, 0.33 `eps32` of the largest entry at
FP32). The rendered pattern has 65 entries. On `cpu` the entry point
covers both the host tables and the reference's own assembly.

**T24 — The controller as a function** (both precisions, through the
controller entry point; added 2026-12-02 because several wrong controllers
pass T11–T18). With `h = 0.1`, evaluate the controller of §3.4 on each row
and assert `accept` and `h_new / h`, the latter to a relative `1e-10` at
FP64 and `1e-5` at FP32 (measured FP32 deviation: 0.5 `eps32`). "none"
means no earlier accepted step.

| case | `err` | `h_acc` | `err_acc` | after a rejection | `h_before` | accept | `h_new / h`    |
|------|------:|--------:|----------:|-------------------|-----------:|--------|----------------|
| a    | 0.5   | none    | none      | no                | none       | yes    | 1.0338285195   |
| b    | 0     | none    | none      | no                | none       | yes    | 6              |
| c    | 1e-10 | none    | none      | no                | none       | yes    | 6              |
| d    | 4     | 0.1     | 0.5       | no                | none       | no     | 0.68207245493  |
| e    | 1e6   | 0.1     | 0.5       | no                | none       | no     | 0.2            |
| f    | 0.5   | 0.2     | 0.5       | no                | none       | yes    | 0.516914259749 |
| g    | 0.5   | 0.1     | 1.0       | no                | none       | yes    | 1.0338285195   |
| h    | 1e-3  | 0.1     | 0.5       | yes               | none       | yes    | 1              |
| i    | 1e-10 | none    | none      | no                | 1.0        | yes    | 10             |
| j    | 1e-10 | none    | none      | no                | 0.3        | yes    | 6              |
| k    | 1e-10 | none    | none      | yes               | 1.0        | yes    | 1              |
| l    | 1     | none    | none      | no                | none       | yes    | 0.9            |

After an accepted row the state reads `h_acc = 0.1` and
`err_acc = max(err, 1e-2)`: 0.5 in rows a, f and g, 1 in row l, 0.01 in the
others. After rows d and e the state is unchanged. Row l is the acceptance
boundary: a controller that accepts only on `err < 1` passes rows a–k and
fails it.

## 9. RydIQule adapter (optional extra)

`omnitool.adapters.rydiqule`, installed by `omnitool[rydiqule]` with
`rydiqule==2.1.3` pinned. It is the only module that imports `rydiqule`,
and nothing in the core imports it.

Contract:

1. **Extraction.** From a RydIQule `Sensor`, build the shared blocks by
   unit perturbations of every scanned parameter, the Doppler shift per
   class, and every time-dependent coupling. The physics comes from
   RydIQule; none is reimplemented. The extraction calls the functions
   RydIQule's own solvers call (`generate_eom` and its companions);
   `solve_time`'s `solver=` hook is the oracle of AD1 (ADR 0015).
2. **Members.** One member per scan point and Doppler class. The default
   `sort_key` is the magnitude of the member's Doppler shift.
3. **Time dependence.** For each coupling with a `time_dependence`
   callable, the caller supplies a C expression and its derivative; the
   adapter checks the expression's NumPy twin against the callable at 64
   random times and runs `check_coefficients` (ADR 0009).
4. **Outputs.** Observables are selected by `dm_basis` label, never by
   position; axes are mapped by `axis_labels()`; the Doppler average is a
   group sum with RydIQule's own weights.

Adapter tests run in their own CI job with the extra installed:

- **AD1.** On the four-level ladder of `stiffness_check.py`, the blocks
  reproduce RydIQule's equations of motion at 50 random parameter points to
  `<= 1e-13` relative (the research phase measured about 1e-16, the
  adapter session 2.0e-16).
- **AD2.** `−A^{-1} c` from the blocks equals RydIQule's steady state to
  `<= 1e-10` at FP64 (ADR 0002's rule; the research phase measured 1e-15,
  the adapter session at most 5.0e-17).
- **AD3.** Time domain without Doppler against RydIQule's own solve at its
  tightest usable tolerance, bounded as T14.
- **AD4.** The 561-class Doppler-summed signal against the Radau reference
  of `stiffness_check.py`, as a fraction of the signal's swing.

The constants of AD3 and AD4 cannot be calibrated without the pinned
package, which is not installed in the core's environment. They are
measured in the adapter session and added here by amendment, ruled by the
spec owner, before the adapter is merged.

## 10. Baselines and benchmarks

**Baselines** (ADR 0011, ADR 0017) come first: `benchmarks/baselines/cubie/`
and `benchmarks/baselines/modax/`, each with its own lock file, a script
that runs the 561-class problem through the adapter's extraction, and a
manifest that records the pin. The problem is step 1's four-level ladder
with its rates, defined once in a module that the adapter tests and the
baseline scripts import. cubie is pinned at 0.19.2
(`cubie[cuda13]==0.19.2`) and runs three algorithms at float64 with its
fast-math flags off: `rodas3p`, `ros34pw2` and its own `rodas5p`. Its
tolerance sweep is `rtol` = 1e-5, 1e-7, 3e-8, 1e-8 and 1e-9 for the two
third-order methods and 1e-5 and 1e-9 for `rodas5p`, with
`atol = rtol / 100`; its replication runs at `rtol = 1e-5`. On the
workstation a baseline follows the launch limit and the temperature rule
below, like `bench_rodas5p.py`: its batches
are sized up by doubling, each launch is predicted from the last, nothing
is launched when the prediction exceeds 0.75 s, and what cannot be run is
recorded as not run with its kind. The replication to at least 262144
members at float64 is not run on the workstation's GPU; it is left to the
H100 runs. modax is tried under WSL2 on the workstation first, from the
competitor's repository at a pinned tag (the name `modax` on PyPI is
another project), time-boxed to half a day; under WSL2 it is the same GPU
and the same rules. If it does not run there in that time, the attempt and
the reason are recorded and it is tried on Newton.

*The length of a cubie launch.* `max_launch_steps` does not reach a
competitor and cubie has no step cap, so a launch lasts as long as its
slowest member, and its length is settled before it is made. cubie lands a
step on every save time, so a member takes at least 401 steps. The steps of
the slowest member are known from cubie's CPU simulator, which ran all 561
classes at every tolerance of the sweep: 401 at 1e-5 for each algorithm;
801, 1137, 1549 and 3163 for `rodas3p` and 816, 1152, 1589 and 3233 for
`ros34pw2` at 1e-7, 3e-8, 1e-8 and 1e-9; 595 for `rodas5p` at 1e-9. In the
sweep the batch is fixed and the steps grow, so the span takes the place of
the batch in the doubling rule. An algorithm's tolerances are run from
loose to tight. Within a run the 561 classes are launched over 0.5, 1 and
2 µs and then over the whole 4 µs; the span is an argument of the kernel,
so this needs no further compile. The launch over the whole span is
predicted twice and is made only when both predictions are under 0.75 s: as
the simulator's steps times the time per step of the whole-span launch
before it (for an algorithm's first run, the one in its ladder manifest),
and as twice the launch over 2 µs made directly before it. Each shorter
launch is predicted as its share of the simulator's steps, in proportion to
its span, times that time per step, and from the second on also as twice
the one before. The time of a cubie launch is cubie's own CUDA event of the
kernel, read after cubie has synchronised its stream; the wall time of the
call, which also holds host work and the transfers, is recorded beside it
and is not limited.

Measured on the workstation's RTX 4090 on 2026-12-18 at `rtol = 1e-5`, in
cubie's first 60 launches of this project: a launch over the whole 4 µs
takes 34 to 64 ms at every batch size from 1 to 561 members, which at 561
members is 0.10 ms per step for the third-order methods and 0.12 ms for
`rodas5p`; the 1e-5 runs took the simulator's steps in every member; a cold
compile takes 3.4 to 4.1 s, once for each algorithm and tolerance, because
cubie compiles the tolerances in. With the simulator's steps the longest
launch of the sweep is predicted at 0.33 s (`rodas3p` at 1e-9). The GPU
idles through a compile, and a first launch after an idle wait has measured
0.15 to 0.32 s longer on omnitool's own launches (below); the launches over
the shorter spans are there so that the long one is predicted from a launch
just made.

*The gate on a cubie launch.* Every launch of the sweep and of the
replication must end with every member successful and with every class
within one unit of `rtol * max|y_ref| + atol`, at the run's tolerance and
over the launch's span, of the output of cubie's CPU simulator for the same
algorithm and tolerance. A launch that misses ends the run, and no manifest
is written. The error against the reference, for every class and for the
Doppler-summed signal, is the run's result and is recorded for every
launch. It is not the gate, because on this problem the save grid, not the
tolerance, sets cubie's error: on the simulator the worst class misses the
reference by 104 units of the run's own tolerance for `ros34pw2` at 1e-8,
and by 165 and 212 for `rodas3p` and `ros34pw2` at 1e-9, in runs in which
nothing is wrong. Measured: simulator runs that differ by a few steps
differ by at most 0.06 units, and at 1e-5 the device differed from the
simulator by 3.3e-16.

**`benchmarks/bench_rodas5p.py`** solves problem D with the five shifts
cycled over the members for `n_members in {1024, 16384, 262144}`, at both
precisions, one precision per run, at the first T14 pair of problem D
(`(1e-7, 1e-9)` at FP64, `(1e-4, 1e-6)` at FP32), in both save modes, with
and without `sort_key = shift`, with one observable (the first row of T22's
`W`) and `save_state=False`. A *configuration* is one size, save mode and
order. Where this section does not say otherwise the script follows Phase 0
§9: the stream synchronised before every timer stops, compile time
separate, and a manifest. The manifest also records the method, save mode,
whether a sort key was used, `lane_utilisation`, the totals of `n_lu` and
`n_solve`, the limits and waits the run was made under, every temperature
reading and the command line.

*Order of a run.* (1) The first launch of the process is one launch of the
first 1024 members bounded to 16 attempts. It is a safety check and not a
benchmark figure: above 0.75 s every configuration is recorded as not run
and nothing further is launched. (2) The first gate: the first 1024 members
are solved in each save mode with the state saved, every launch bounded to
16 attempts, and must pass T14 (every member `SUCCESS` and
`max|y − y_ref| <= 200 * unit`). (3) For each configuration in turn: the
calibration launch, the chunk-size probes, a gate on a seeded sample of its
members (all of them up to 4096) solved with the configuration's own
`sort_key`, `chunk_size` and `max_launch_steps`, one untimed solve
identical to the timed ones and made directly before them, and at most five
timed solves, each of which must end with every member `SUCCESS`. No solve
whose time enters a benchmark figure is made before the gates that cover it
have passed; the launch of (1), the calibration launches and the probes are
timed for the procedure only. If a gate fails, no manifest is written.

*Launch limit on the workstation.* Every launch on the workstation stays
under 0.75 s (the margin the LU spike used; the display watchdog is 2 s).
0.75 s is the limit of the doubling rule (ruling of 2026-12-14: "Use the
spec's 0.75 s"), and a launch above it stops the run, as described below.
The script sets `max_launch_steps` first. The *calibration launch* of a
configuration is one launch of the first 1024 members of its launch order,
stopped after 16 attempts (`max_launch_steps = max_steps = 16`); its
outputs are discarded, and a member that needs fewer attempts finishes
early. `max_launch_steps` is the largest power of two `K` whose predicted
launch, `K / 16` times the calibration launch, stays under 0.25 s. The
script then chooses `chunk_size` by doubling from 1024 while twice the
longest launch of the last chunk size is below 0.75 s and that size does
not yet hold the whole batch. *The longest launch of a chunk size* is
measured on one chunk solved on its own: the chunk of the launch order
whose first launch is deepest and, when that is another, the one whose
first launch has the most warp-padded attempts. The first launch of every
new size is therefore a single chunk.

The factor of two is a prediction, not a guarantee. Measured on the
workstation's RTX 4090 at FP64: a launch grew 2.5 times from 16384 to 32768
members made back to back (136 ms to 345 ms), and the first launch after
the GPU has idled through a wait takes 0.15 to 0.32 s longer than the same
launch made back to back (0.642 s against 0.326 s at 32768 members). A
launch above 0.75 s other than a calibration launch therefore stops the
run: nothing further is launched and no manifest is written. The stop is
read when a `solve_batch` call returns, so the launches left in that call
still run; that is why the first launch of the process and of every chunk
size are single launches.

*Temperature on the workstation.* The GPU's temperature is read before and
after every device solve, never only between groups of them. A reading
above 80 °C stops all GPU work: nothing further is launched, no manifest is
written, and nothing resumes until the spec owner has been told. (Rule of
2026-12-04: "Check the temperature before and after a long run and stop if
it passes 80 °C." Ruling of 2026-12-14, "Cool before each solve": "Read the
temperature before and after every solve, wait for 55 °C before each large
one, and stop on any reading above 80 °C." And 2026-12-16: "The temperature
is read around every device solve, and anything above 80 C stops all GPU
work until I have been told.") Before a solve the script waits for the GPU
to cool; the thresholds are run parameters, recorded in the manifest with
every reading and every wait. Waits are outside every timer. A timed solve
that follows a wait starts from an idle GPU, and its first launch is
slower, as measured above.

The launch limit does not bound the load. Measured on the RTX 4090 on
2026-12-14: six 262144-member FP64 solves back to back kept every launch
under 0.35 s and read 87 °C, the temperature then being read only between
configurations. In a trial (FP64, clip, cycled, chunks of 32768 members)
one chunk heated the GPU by 7 to 8 °C in about 0.6 s, and half a solve,
1.62 s of kernel time, from 50 to 72 °C: about 14 °C per second at full
load, the fans standing still at idle. A whole solve, about 2.9 s, is
predicted at about 90 °C.

*Configurations that are not run.* A configuration is recorded in the
manifest as not run on this GPU, with the kind and the reason, and nothing
of it is launched, in three cases. `launch time`: its calibration launch,
or the first launch of the process, exceeds 0.75 s; the run then launches
nothing further. `device memory`: its size would leave less than 4 GiB of
device memory free. `thermal`: the spec owner has ruled that the size is
not run on that GPU. On the workstation's RTX 4090 the four 262144-member
FP64 configurations are not run for a thermal reason (ruling of 2026-12-14,
"Yes, record them", on the trial above); that figure is left to the H100
runs.

*Timing.* The manifest records `max_launch_steps`, `chunk_size`, the
numbers of chunks and launches, and the longest and the total launch time;
kernel time is the sum of `launch_seconds`. The timed call is
`omnitool.solve_batch` itself, so the transfers to and from the device are
not timed apart: the manifest gives kernel time, the time between the
launches of a chunk, and everything else as one figure. The manifests of
2026-12-15 are development measurements and stand without Phase 0 §9's
H2D and D2H split. Before any number is published, the backend's launch
loop times the two transfers and the manifest carries the split; the result
fields for it are added to §2 and §4.3 when it is built.

*CPU baselines.* The `cpu` backend at the same precision and tolerances
and, at FP64, SciPy Radau with the analytic Jacobian. They run only for
sizes up to 1024 members, over the whole batch, which is what "capped, as
in Phase 0" means here; a larger size has no baseline and no ratio, and
nothing is extrapolated to it. Both are single-threaded. On a CPU with
performance and efficiency cores the process is pinned to performance
cores, and the manifest records the affinity and a fixed solve timed before
and after the baselines (on the workstation's i9-13900K the efficiency
cores are 2.6 times slower). *Matched achieved accuracy* is taken on the
worst shift: Radau's tolerance is the loosest of a sweep, with omnitool's
ratio of `atol` to `rtol`, whose largest error over the five shifts, in
units of omnitool's `rtol * ymax + atol`, is no larger than omnitool's on
`cuda` in that save mode. Radau's values on the save grid are SciPy's dense
output. The tolerance that matches shift by shift is recorded with its
time, as information, without a ratio. At FP32 the `cpu` backend is the
only baseline: a float64 Radau run is not at matched precision.

**`benchmarks/bench_rydiqule_doppler.py`** runs the 561-class problem and
its replication over a scan axis through the adapter, and reports omnitool
against the baselines at matched achieved accuracy from the tolerance
sweeps. The Radau gate of ADR 0006 is re-evaluated on this run.

No number from either script is quoted until T10–T24 pass on `cuda`, and
none leaves the repository before the Newton H100 runs exist.

## 11. Order of work

1. RydIQule extraction with AD1 and AD2.
2. cubie baseline, then the modax time-box under WSL2; manifests on the
   4090.
3. Tableau transcription and T10 (main session).
4. `AffineProblem`, the API (with `sort_key` and `chunk_size`),
   `check_coefficients`, the NumPy reference and
   the test problems; T11–T18 and T21–T24 on `cpu`.
5. The LU spike of ADR 0008 on the 4090.
6. `rodas5p.cu` and the `cuda` path, with bounded launches; T10–T24 on
   `cuda`, except the group-sum assertions of T16(e), T16(f) and T22.
7. Group sums on the device, and those assertions on `cuda`.
8. `bench_rodas5p.py` and its manifests.
9. The rest of the adapter (AD3, AD4), `bench_rydiqule_doppler.py`, the
   Radau gate, and the two upstream issue drafts under `docs/upstream/`.

Steps 1–2 and 3–5 are independent of each other.

## 12. Definition of done

The first cut of Phase 1 is complete when: T10–T24 pass on `cpu` in GitHub
Actions
and on `cuda` on the 4090, with the Phase 0 tests T1–T9 still passing; the
LU spike result is recorded in ADR 0008; AD1–AD4 pass in the adapter job
with their constants ruled; the cubie baseline has manifests on the 4090
and the modax attempt is recorded either way; `bench_rodas5p.py` and
`bench_rydiqule_doppler.py` have each produced manifests at both precisions
on the 4090; the Radau gate of ADR 0006 has been evaluated on the RydIQule
run and its outcome recorded; the two upstream issues exist as drafts; and
`CHANGELOG.md` lists the phase under `Unreleased`. A manifest in which a
configuration is recorded as not run on that GPU under §10 counts as that
precision's manifest. Publishing any number additionally needs the Newton
H100 manifests.

## 13. Corrections of 2026-12-02

The first implementation (steps 1, 3, 4 and 5) reproduced this document's
measured values with these exceptions, now corrected in place: the
`"clip"` figure for PR in §3.6 (8e-5 units, not 0.01); three measured
values of T14 in the second digit; and two FP32 attempt counts of T17. No
threshold changed.

Clarified, because the implementation had to assume them and the kernel
must make the same choices: the details at the end of §2; the controller
as a function with its state, the order of the step-floor test and the
counters of a failed member (§3.4); `h0` (§3.5); when a step counts as
adjusted, and the end points of the interpolant (§3.6); the D reference
and the LU right-hand sides (§7); the save grid of T11 and T13(a); the
precisions of T15 and T16(e); the random draws of T22.

Changed tests, which the code has yet to follow: T16(a) now perturbs
`Omega` in the L batch (its `Delta = 0` members were identical); T17 gains
the FP64 `cpu` margin; T19 compares PR with `lambda = 1e5` in `"dense"`
mode at `t_end` only; T24 is new (its row l, the acceptance boundary, was
added on 2026-12-04) and needs the reference to expose its
controller.

## 14. Amendment of 2026-12-09

Proposed by the main session after the first part of step 6 (the kernel's
building blocks, commit `3e70bdd`) and accepted by the spec owner on
2026-12-09. No threshold changed.

**Bounded launches (ADR 0016; ruling of 2026-12-04).** New: the argument
`max_launch_steps` and the result fields `chunk_launches` and
`launch_seconds` (§2); the member state that crosses launches (§4.1); the
launch semantics (§4.3); the fixed budget of the device tests, with the
attempt counts and the time per attempt behind it (§8); T16(f); one
sentence in T18; the benchmark's choice of the budget (§10). Out of scope
now reads "compaction or re-sorting" where it read "suspend and resume"
(§1).

**Clarified from the first part of step 6**, because the kernel had to
choose: on the device "none" in the controller is a flag, not a sentinel
(§3.4); how a NaN meets the pivot search, and the one case where the
backends may report different codes (§3.8); T20's residual and its "exact
solution" are those of the system as cast to the run's precision (T20).

**Changed, which the code has yet to follow:** a non-finite entry of a
block raises `ValueError` on every backend (§2; `cpu` accepts it today);
tests that pass `groups` are parameterised over the backends that have
group sums, so that step 6 can finish before step 7 (§8, §11).

## 15. Amendment of 2026-12-10

After the second part of step 6 (the driver with bounded launches, commit
`58e2eb8`). No threshold changed.

**Ruled by the spec owner on 2026-12-10:** save times that coincide in the
run's precision are all written with the step end (§3.6), with a case in
T18. The `cpu` reference already does this; the kernel has yet to follow.

**Clarified:** the order of the tests before an attempt (§3.4), which both
backends follow.

**Measured in step 6 and put in place of predictions:** the time of an
attempt and of a 256-attempt launch (§8), the unbounded launch of T16(f),
and the two bounds of T19, which the first `cuda` run confirmed.

## 16. Amendment of 2026-12-13

After step 7 (group sums on the device, commit `09efec7`). No threshold
changed. Proposed by the main session on 2026-12-13; the spec owner
approved their commit on 2026-12-14.

**New, which the code has yet to follow:** the result field
`group_sum_seconds` (§2, §4.4, one sentence in T22), which the benchmark
manifests need; a non-finite entry of `observables` raises on every
backend, as for the blocks (§2; `cuda` raises today, `cpu` does not).

**Clarified from step 7**, because the device path had to choose (§4.4):
the layout of the batch-wide `obs_d` under chunking; what a member that did
not finish contributes; that the group-sum launch is not bounded, with its
measured cost; and the limits of `cuda` on the number of groups and output
elements (§2). T22 gains the values measured on `cuda`.

## 17. Amendment of 2026-12-17

After step 8 (`bench_rodas5p.py` and the RTX 4090 manifests of 2026-12-15,
commit `d3c742f`). No threshold changed. Proposed by the main session on
2026-12-16; the spec owner accepted its nine points on 2026-12-17. All of
it is in §10, with one sentence in §12.

**Ruled by the spec owner in step 8 (2026-12-14), now in §10 with his
words:** 0.75 s is the limit of the doubling rule ("Use the spec's
0.75 s"); the temperature is read around every device solve and a reading
above 80 °C stops all GPU work ("Cool before each solve"); the four
262144-member FP64 configurations are recorded as not run on the
workstation's GPU for a thermal reason ("Yes, record them").

**Ruled on 2026-12-17:** the waits before a solve are run parameters, not
numbers of this document; the first launch of the process is a safety check
and may be timed before the first gate; the gates come before every solve
whose time enters a figure, which replaces "before any timer starts"; the
doubling rule stays as it is, as a prediction, with the stop above 0.75 s;
the 2026-12-15 manifests stand without the split of the transfers, which is
required before any number is published; the untimed solve is identical to
the timed ones and directly before them, from the next manifests on; the
baselines' cap, cores and matching rule, and Radau at FP64 only; a manifest
with configurations recorded as not run counts for §12; and the script's
options `--pause`, `--skip-cpu-baselines` and `--reference-cache` need no
text here.

**New:** the temperature rule; the three reasons a configuration is not
run; the sentence in §12.

**New, which the code has yet to follow:** the command line in the manifest
(the follow-up to step 8); the untimed solve identical to the timed ones
(in every configuration of the 2026-12-15 manifests the last chunk-size
probe, which held the whole batch, served as the untimed solve, with the
gate between it and the timed solves); and the transfer timers of the
backend's launch loop, with their result fields.

**Clarified from step 8**, because the script had to choose: the order of
the first launch, the gates and the calibration; what the calibration
launch and the longest launch of a chunk size are; that a launch above
0.75 s stops the run, and when that stop is read; the tolerances and the
observable.

**Measured in step 8:** the growth of a launch from 16384 to 32768 members
and after an idle wait; the heating of the GPU under a 262144-member FP64
solve; the speed of the efficiency cores. The runs of 2026-12-15 waited for
65 °C before every solve and for 55 °C before a solve predicted to keep the
device busy for more than 1 s.

## 18. Amendment of 2026-12-18 for the baselines

Before step 2 began (ADR 0017). No threshold changed. The spec owner ruled
on the open points of step 2 on 2026-12-17 and 2026-12-18; the wording is
the main session's.

**Ruled by the spec owner, with his words:** cubie at 0.19.2 ("Pin
0.19.2"); the ladder ("Use step 1's rates"); the replication to at least
262144 members at float64 recorded as not run on the workstation's GPU
("Yes, leave it to Newton"); and modax under WSL2 on the workstation
first. To the question whether to try it there first he answered "Newton
only" on 2026-12-17 and changed that on 2026-12-18: "actually can we do
WSL2 first for 4?", 4 being the modax ruling.

**Follows from those rulings** (§10, §11): a baseline on the workstation
follows §10's launch limit and temperature rule, modax under WSL2
included; modax is installed from the competitor's repository at a pinned
tag; if it does not run under WSL2 within the time-box it is tried on
Newton.

**New, which the code has yet to follow:** the ladder defined once in a
module that the adapter tests and the baseline scripts import; today it is
inside `tests/adapters/test_rydiqule_extraction.py`.

**Found on 2026-12-17:** cubie 0.19.2 is the latest release on PyPI
(2026-12-02) and installs on Windows through
`cubie-numba-cuda-mlir==0.6.0.1`; cubie has not yet run on a GPU in this
project; the research script's `rq_setup` module was not found, so the
rates the research phase used are not known.

## 19. Amendment of 2026-12-19 for the cubie sweep

After the cubie baseline's first GPU contact (commit `08c4b21`; the ladder
manifests under `benchmarks/results/2026-12-19-cubie-ladder-*`). No
threshold changed. Proposed by the main session on 2026-12-19; the spec
owner accepted its four points the same day. All of it is in §10 and in
ADR 0017.

**Ruled by the spec owner on 2026-12-18:** cubie's own `rodas5p` is run as
a third algorithm ("Go ahead", to the recommendations of the cubie
session's first report, of which this was one).

**Ruled on 2026-12-19** ("Accept all four", to the four points the main
session put to him with this amendment): the tolerances of the sweep; that
a run reaches its launch of the whole span by doubling the span, predicted
twice; that the replication runs at `rtol = 1e-5`; that the time of a cubie
launch, which the launch limit is applied to, is cubie's own event of the
kernel. And, to the main session's report that the gate of the first
launches (100 units against the reference at the launch's own tolerance)
would stop three of the twelve runs: a launch is gated on cubie's CPU
simulator ("Gate on the simulator").

**Measured, and put in §10:** the steps of the slowest member at every
tolerance of the sweep (cubie's CPU simulator, all 561 classes); the time
of a launch and of a step, and the cold compile time (the RTX 4090,
2026-12-18). The main session recomputed the step counts, and the device's
agreement with the simulator, from the raw outputs; the times are those of
the manifests.
