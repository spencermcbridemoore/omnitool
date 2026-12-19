# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- The cubie baseline, in progress (ADR 0011, ADR 0017, spec §10):
  `benchmarks/baselines/cubie/` holds its own environment
  (`cubie[cuda13]==0.19.2`), the 561-class Doppler problem built through the
  adapter's extraction, a Radau reference with a DOP853 cross-check, and
  `bench_cubie.py` with its host, simulator and ladder commands and their
  manifests under `benchmarks/results/2026-12-19-cubie-*`. The ladder made
  the first, small launches of cubie on the RTX 4090 under the workstation's
  launch limit and temperature rule. The tolerance sweep is still to come;
  these are development measurements. The four-level ladder is now defined
  once, in `tests/adapters/rydiqule_ladder.py`.
- The Phase 1 design record, with no solver code yet:
  `docs/PHASE1_SPEC.md` specifies the first cut of the linear front door
  (Rodas5P on affine-linear systems through a new `AffineProblem`, dense LU
  with partial pivoting per member, static cost-sorted scheduling, on-chip
  observables and group sums, `save_mode="clip"` by default) with acceptance
  tests T10–T23 calibrated on the host, the RydIQule adapter contract and
  the baseline and benchmark plan. ADRs 0006–0013 record the rulings behind
  it.
- `omnitool.tableaus.rodas5p`: the Rodas5P tableau (Steinebach 2023),
  transcribed verbatim as decimal strings from OrdinaryDiffEq.jl (MIT) at a
  pinned commit, with `as_arrays` and the `render_c` device-header text, and
  its acceptance test T10 (`tests/test_tableau_rodas5p.py`): the 17 order
  conditions of the paper's Table 2, stiff accuracy, the embedded order,
  the stability functions and the continuous extension. No solver uses it
  yet.
- ADR 0008 spike (`benchmarks/spike/lu_spike.py`, measurements in
  `benchmarks/spike/lu_spike_rtx4090.json`) passed on the RTX 4090; result
  recorded in the ADR. Dense pivoted LU with eight solves in thread-local
  memory launches at 15, 35 and 63 states at both precisions up to 262144
  members, so the decision stands. Finding: thread-local storage reserves
  device memory once, independent of the member count (2.4 GB at 35 states
  in FP64 on this GPU). Design measurements on the development GPU, not
  benchmark results.
- The host side of the Phase 1 API (spec §2, §4.2, §4.3), with no Rodas5P
  integrator yet: `omnitool.AffineProblem`; `solve_batch` validates and
  dispatches `method`, `save_mode`, `sort_key`, `chunk_size`, `observables`,
  `save_state`, `groups` and `weights`; `BatchResult` gains `n_lu`,
  `n_solve`, `obs`, `obs_grouped`, `lane_utilisation` and `chunk_seconds`.
  Sorting by `sort_key` and chunking by `chunk_size` are host logic above
  the backends (`omnitool.scheduling`) and already apply to DOPRI5 on `cpu`
  and `cuda`, with per-member results bitwise independent of both.
  `omnitool.check_coefficients` compares a coefficient function's `dg` with
  a central difference (T21). `omnitool.assembly` builds the union sparsity
  pattern and the value tables the Rodas5P kernel will render (T23 on
  `cpu`). `tests/problems_affine.py` defines problems L, S1, Q, PR and D
  and the LU matrices of spec §7.
- Rodas5P on the `cpu` backend (spec §3, §5): the plain-NumPy reference
  `omnitool.reference.rodas5p_numpy`, written from the spec, Steinebach
  (2023) and Hairer & Wanner II and importing only `numpy` and the tableau
  module, with both save modes (`"clip"`, the default, and `"dense"`), the
  predictive controller, the initial step with its floor, linear solves
  through `numpy.linalg.solve`, and the counters `n_lu`, `n_solve` and
  `n_fev`. `solve_batch(affine_problem, ..., backend="cpu")` now integrates,
  with observables (`obs`, `save_state=False`) and weighted group sums
  (`obs_grouped`) computed in the device's summation order. New status code
  `SINGULAR_MATRIX` (4) in `status.h` and `omnitool.Status`. Acceptance
  tests T11–T18 and T22 pass on `cpu` at both precisions with the spec's
  thresholds. `method="rodas5p"` on `cuda` raises `NotImplementedError`
  until the kernel exists (spec §11 step 6); the Rodas5P tests are
  parameterised over the backends that implement the method.
- Acceptance test T20, factor-and-solve (`tests/test_t20_factor_solve.py`),
  on `cpu` at both precisions through a new test entry point
  `factor_solve_once`, which follows the `cpu` sentence of spec §3.8 with
  `numpy.linalg.solve` and does not use the NumPy reference; `TP` and `P3`
  are checked against their exact rational solutions. The `cuda` branch
  comes with the kernel (spec §11 step 6).
- The Rodas5P kernel, first part (spec §11 step 6): `kernels/rodas5p.cu`
  with `assemble()`, `lu_factor()`, `lu_solve()`, `step()`, the error norm,
  `controller()` and `dense()`, its templater
  `omnitool.kernels.render_rodas5p`, and five test entry points wrapped in
  `omnitool.backends.cuda_rodas5p`. T12, T13(b), T13(c), T15, T20, T23 and
  T24 run on `cuda` through them, and `tests/test_kernel_rodas5p.py` covers
  the templater and the device-array layout. The driver loop is the next
  entry.
- Rodas5P on `cuda` (spec §11 step 6, second part): the driver loop in
  `kernels/rodas5p.cu` (initial step, both save modes, `fixed_step`, `h0`,
  the status codes and counters, on-chip observables, `save_state=False`)
  and `solve_batch(..., backend="cuda")` for an `AffineProblem`, with
  bounded launches (ADR 0016): `max_launch_steps` caps the step attempts a
  member makes in one launch, the members' state stays in device arrays, and
  the chunk is launched again until every member has finished, with results
  bitwise independent of the value. `BatchResult` gains `chunk_launches` and
  `launch_seconds`. T11 to T18, T21 and the observables of T22 run on
  `cuda`, the device tests with `max_launch_steps = 256`; new are T16(f) and
  the device half of T19 (`tests/test_t19_cross_backend_rodas5p.py`). Tests
  that pass `groups` run on the backends that have group sums, which on
  `cuda` are step 7.
- Group sums on `cuda` (spec §11 step 7, §4.4, ADR 0012):
  `solve_batch(..., groups=, weights=, backend="cuda")` returns
  `obs_grouped`, where it raised `NotImplementedError`. With `groups` the
  per-member observables of the whole batch stay in one device array, which
  the launches of every chunk write into, until a second kernel has run
  once after the last chunk: `kernels/group_sums.cu` (templater
  `omnitool.kernels.render_group_sums`, wrapper
  `omnitool.backends.cuda_group_sums`), with one thread per output element
  that adds its group's members in increasing caller index from a member
  list made on the host, without atomics. `obs_grouped` is bitwise
  independent of `sort_key`, `chunk_size` and `max_launch_steps`; `obs` is
  returned as before. The group-sum assertions of T16(e), T16(f) and T22
  run on both backends, T16(e) and T16(f) each as one test again, and
  `tests/test_kernel_group_sums.py` covers the templater and the layout of
  the device arrays.
- `BatchResult.group_sum_seconds` (spec §2, §4.4, §16): the wall time of the
  group sums, on `cuda` from just before the group-sum launch to just after
  the synchronisation, on `cpu` the host loop; exactly 0 without `groups`
  and for a batch without members.
- `benchmarks/bench_rodas5p.py` (spec §10): the Rodas5P benchmark on problem
  D, with the T14 gate before any timing, `max_launch_steps` and
  `chunk_size` chosen by §10's procedure, the `cpu` backend and SciPy Radau
  as CPU baselines at matched achieved accuracy, and run manifests for the
  RTX 4090 at both precisions under
  `benchmarks/results/2026-12-15-rodas5p-*`. They are development
  measurements (see `benchmarks/README.md`); the 262144-member FP64
  configurations are recorded as not run on that GPU for a thermal reason.
  `tests/test_bench_rodas5p.py` tests the script's pure functions without a
  device.

- The optional extra `omnitool[rydiqule]` (pins `rydiqule==2.1.3`) and the
  extraction half of the RydIQule adapter, `omnitool.adapters.rydiqule`:
  `extract_blocks(sensor, doppler=...)` builds the shared blocks
  `a0, c0, b[k], d[k]` of a RydIQule `Sensor` by unit perturbations of its
  scanned parameters, with one block per Doppler dimension and two per
  time-dependent coupling, as NumPy arrays with a labelled description of
  every coefficient and parameter; `doppler_mesh` returns RydIQule's
  velocity classes and weights. A scanned `phase` is refused. Adapter tests
  AD1 and AD2 (`tests/adapters/`) pass against rydiqule 2.1.3 and run in
  their own CI job; they are skipped without the extra. ADR 0015
  (proposed) records the choice of RydIQule entry point. It builds no
  `AffineProblem` and runs no solver yet.

### Changed

- Phase 1 spec amended for the cubie sweep (ADR 0017, spec §10, §19): cubie
  runs `rodas3p`, `ros34pw2` and its own `rodas5p`; the tolerance sweep is
  `rtol` 1e-5, 1e-7, 3e-8, 1e-8 and 1e-9 for the third-order methods and
  1e-5 and 1e-9 for `rodas5p`; the replication runs at 1e-5; a run reaches
  its launch of the whole span by doubling the span, and each launch is
  predicted from the slowest member's steps on cubie's CPU simulator and
  gated on the simulator's output at the same tolerance.
- Phase 1 spec amended before the baselines (ADR 0017, spec §10, §11, §18):
  cubie is pinned at 0.19.2; the baselines use step 1's ladder and rates,
  to be defined once in a shared module; on the workstation a baseline
  follows the launch limit and the temperature rule, and the float64
  replication to 262144 members is left to the H100 runs; modax is tried
  under WSL2 on the workstation first, then on Newton.
- Phase 1 spec amended after the Rodas5P benchmark (spec §10, §12, §17).
  §10 now states the order of a run, the launch limit and its stop, the
  temperature rule of the workstation (read around every device solve, stop
  above 80 °C), the three reasons a configuration is recorded as not run,
  what the timing splits, and the rules of the CPU baselines. Two points
  the code has yet to follow: an untimed solve identical to the timed ones
  from the next manifests on, and transfer timers in the backend before any
  number is published.
- `benchmarks/bench_rodas5p.py` writes manifests of `schema` 2 (spec §10):
  a required `command_line` record (the arguments as given and every option
  after parsing); strict JSON, so that a Radau sweep entry with a failed
  member holds `members_failed` and null for each figure that is not finite,
  and a manifest with any other non-finite number is refused; and
  `gpu_temperature_c.waited_s_total` as the sum of the waits before a solve
  and before a configuration, each recorded as well.
  `gpu_work.other_python_processes_found`, a constant, is gone, and the
  docstring no longer shows the bare run lines. What the script launches and
  times is unchanged; the manifests of 2026-12-15 are `schema` 1 and stand.
  `tests/test_bench_rodas5p.py` now also runs `main` over stand-ins for the
  device and for `nvidia-smi`.
- Rodas5P on `cuda`, `"clip"` mode: save times that are distinct in float64
  and coincide in the run's precision are all written with the step end, as
  on `cpu` (spec §3.6, §15, a new case in T18); before, such a grid ended a
  member `NON_FINITE` or left the coinciding row NaN.
- A non-finite entry of `observables` now raises `ValueError` in the
  validation of `solve_batch`, on every backend and as cast to the run's
  precision (spec §2, §16): `W` becomes constants of the kernel source.
  `cuda` raised it from the templater inside the first chunk; `cpu` ran.
- A non-finite entry of `a0`, `c0`, `b` or `d` of an `AffineProblem` now
  raises `ValueError` on every backend (spec §2): the blocks become
  constants of the kernel source. `cpu` used to run such a problem.
- Phase 1 spec amended for bounded launches (ADR 0016, spec §14): a new
  `solve_batch` argument `max_launch_steps` caps the step attempts of one
  launch, with member state kept on the device between launches, because
  the spec's own FP64 test runs need up to 12173 attempts in one launch and
  the workstation's display GPU allows 0.75 s. New result fields
  `chunk_launches` and `launch_seconds`, test T16(f), and three
  clarifications from the first part of the kernel. Implemented on `cuda`
  by the driver (see Added).
- Phase 1 spec corrected and clarified after the first implementation
  (spec §13): a few quoted measurements fixed with no threshold changed;
  the details the implementation had to assume are written down for the
  kernel; T16(a), T17 and T19 are adjusted; and a new test T24 pins the
  step controller as a function.
- The `cpu` code and tests follow those corrections. The Rodas5P reference
  exposes its step-size controller as one function,
  `omnitool.reference.rodas5p_numpy.controller`, used by `integrate` for
  accepted and rejected attempts alike (results unchanged bitwise), with
  its acceptance test T24 on `cpu`; T17 asserts the FP64 `cpu` attempts to
  `max(2, 1 %)` of the spec's measured values; the T16(a) L batch perturbs
  `Omega` so that no two members are alike. T19's changed device comparison
  came with the `cuda` driver (see Added).
- `BatchResult.y` is typed `np.ndarray | None` (it is `None` with
  `save_state=False`), and the backend registry is keyed by method:
  `omnitool.backends.available(method)` and `get(name, method)`. The `cuda`
  DOPRI5 entry point now times its launch (Python only; the kernel is
  unchanged).

- Phase 1 spec amended (ADR 0014): `solve_batch` gains `chunk_size`, which
  splits the launch order into chunks of members launched one after another
  for both methods, with results bitwise independent of it and each chunk's
  launch time reported. Whether to build suspend/resume is left for a later
  decision.
- `AGENTS.md`: a tableau published only as decimals is transcribed verbatim
  from the source its paper designates and tested to a tolerance (ADR 0007);
  modax joins cubie as a competitor baseline; baselines live under
  `benchmarks/baselines/` (ADR 0011).
- The source distribution includes `docs/PHASE1_SPEC.md`.

## [0.2.0] - 2026-11-11

Phase 0 complete: the DOPRI5 device kernel and `cuda` backend, T1-T9
passing on `cpu` and `cuda` on the RTX 4090, and the first benchmark
manifests at both precisions.

### Added

- The `cuda` backend (`omnitool.backends.cuda`, registered in
  `omnitool.backends`): the DOPRI5 kernel template
  `src/omnitool/kernels/dopri5.cu` (plain C, one thread per member, PI
  controller, `hinit`, dense output at shared save times, status codes from
  `status.h`), rendered for a problem by `omnitool.kernels.render_dopri5`
  with the tableau taken from `omnitool.tableaus.dopri5`, and compiled only
  through `omnitool.backends.nvrtc`. `solve_batch(..., backend="cuda")` now
  runs at FP32 and FP64.
- Device entry points for one `step()` and one `dense()` evaluation
  (`step_cuda`, `dense_cuda`), so T3 and T5 run on the device.
- C right-hand sides for test problems L, S1 and S2. Floating constants in a
  `Problem.rhs_cuda` body are written `REAL(0.5)`.
- T1–T9 pass on `cuda` on the RTX 4090 at both precisions; T9 (device vs
  `cpu`) now runs, carries the `gpu` marker and skips without a device or
  when `--backend` excludes the device backend.
- `tests/test_kernel_template.py`: the templater is tested in CPU CI, and on
  a device an FP32 build of the kernel is checked to contain no
  double-precision instruction. T6 gains a 300-member batch that spans
  several 128-thread blocks.
- The `cuda` backend rejects `max_steps` above 357 913 940 (the `n_fev`
  counter is an int32) and names the CuPy extras when CuPy is missing.
- `benchmarks/bench_dopri5.py` (spec §9): problem L with `Delta` cycled over
  `{0, 2, 20, 200}` at `n_members in {1024, 16384, 262144}`, one precision
  per run, with the T4 correctness gate before any timer, compile time
  reported separately, the stream synchronised before every timer stops,
  the compile / H2D / kernel / D2H split, a same-machine `cpu` baseline, and
  a `manifest.json` under `benchmarks/results/<date>-<precision>/` with the
  provenance `AGENTS.md` requires. Raw outputs under `raw/` are git-ignored.
- The first two manifests, `benchmarks/results/2026-11-10-fp64/` and
  `benchmarks/results/2026-11-10-fp32/`, from the RTX 4090 (driver 610.88,
  CuPy 14.2.0, NVRTC 13.1), with the results table and its caveats in
  `benchmarks/README.md`. This completes the Phase 0 definition of done
  (spec §10) on the workstation; published numbers still come from Newton.

## [0.1.0] - 2026-10-21

The Phase 0 design record, the DOPRI5 NumPy reference and the full CPU
side of the verification layer; no device kernel yet.

### Added

- `omnitool.backends.nvrtc`: the single definition of the NVRTC option set
  (`-ftz=false -prec-div=true -prec-sqrt=true -fmad=true`, no fast-math),
  compiling through the NVRTC binding and loading cubins with
  `RawModule(path=...)`. `tests/test_nvrtc_flags.py` makes the spike's FP32
  subnormal probe a permanent device test; ADR 0004 records the option set.
- `src/omnitool/status.h`, the device-side status codes, with a test that it
  matches the `Status` enum.
- Tests T4 (tolerance-scaled agreement), T6 (batch-order invariance, now two
  single-`Problem` batches), T8 (status codes and validation) and T9
  (cross-backend agreement; skipped until a device backend is registered).
- ADR 0004 spike (`benchmarks/spike/nvrtc_spike.py`) passed on the RTX 4090;
  result recorded in the ADR. Finding: `cupy.RawModule(code=...)` forces
  `-ftz=true`, so the `cuda` backend will compile through NVRTC directly and
  load the cubin with `RawModule(path=...)`.
- Dormand–Prince 5(4) tableau and Hairer's dense-output coefficients as exact
  rationals (`omnitool.tableaus.dopri5`) with the T1 identity tests, including
  rooted-tree order conditions through order 5 and the continuous order
  conditions of the dense output.
- Plain-NumPy DOPRI5 reference (`omnitool.reference.dopri5_numpy`): PI
  controller, `hinit`, step clipping, dense output and status codes; the
  `cpu` backend of `omnitool.solve_batch`, with `Problem`, `BatchResult` and
  `Status`.
- Test problems L, S1, S2 (`tests/problems.py`) and the `cpu` rows of
  T2, T3, T5 and T7.
- ADR 0005: no host-compiled `cudasim` backend in Phase 0. The backend
  registry `omnitool.backends.available()` lists implemented backends only,
  and the pytest `backend` fixture parameterises over it, so an unbuilt
  backend produces no xfails. `omnitool.backends.KNOWN` is `("cpu", "cuda")`.

### Changed

- Controller: on the first accepted step after a rejection the step may not
  grow (`h_new = min(h_new, h)`, the `REJECT` rule of `dopri5.f`); spec §3
  and the reference follow it, and every T7 cap still holds at both
  precisions.
- Spec T4: the tighter FP32 tolerance pair is `(2e-5, 1e-7)`; the previous
  `rtol = 1e-5` sat below the spec's own `100 * eps32` floor.
- Spec T2, FP32 variant, is now a precision-consistency test: FP32 and FP64
  endpoints agree to `100 * eps32 * max(1, ymax)` at every `N`, and a slope
  is fitted only when three or more points sit above the `100 * eps32`
  floor. FP64 keeps the order-5 assertion. This supersedes the interim
  `N in {20, 40, 80}` form.
- CI runs the `cpu` backend only; `cudasim` is gone from the workflow, the
  spec's backend table, `AGENTS.md` and the README (ADR 0005).

## [0.0.0] - 2026-10-19

The first tagged state: design record and scaffold, no solver yet.

### Added

- Research-phase handoff bundle under `docs/handoff/`.
- Architecture decision records 0001–0004 (scope and front doors, precision
  policy, verification layer, Phase 0 backend choice).
- `docs/PHASE0_SPEC.md`: the Dormand–Prince 5(4) vertical slice with its
  acceptance tests as concrete assertions.
- `AGENTS.md` (with `CLAUDE.md` symlinked to it) and the `coder` and
  `reviewer` agent definitions.
- Repository scaffold: `src/` layout, `pyproject.toml` with `uv` lock,
  pre-commit (ruff, pyright), pytest `backend` fixture over `cpu` /
  `cudasim` / `cuda`, CPU CI on push, `workflow_dispatch`-gated GPU job for
  the self-hosted RTX 4090 runner, `CITATION.cff`.

[Unreleased]: https://github.com/spencermcbridemoore/omnitool/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/spencermcbridemoore/omnitool/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/spencermcbridemoore/omnitool/compare/v0.0.0...v0.1.0
[0.0.0]: https://github.com/spencermcbridemoore/omnitool/releases/tag/v0.0.0
