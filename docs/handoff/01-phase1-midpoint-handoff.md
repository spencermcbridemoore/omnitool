# Phase 1 midpoint — hand-over to the next main session

*Written 2026-12-04 by the session that wrote the Phase 1 spec and oversaw
its first four implementation steps. It ran out of context room, not out of
work. A new main session should read this after `AGENTS.md` and before
`docs/PHASE1_SPEC.md`. Everything here was true at commit `bb138a6`; check
`git log` before relying on it.*

## 1. Status in one paragraph

Phase 0 is released as `v0.2.0`. Phase 1, the linear front door, is
specified (`docs/PHASE1_SPEC.md`, ADRs 0006–0015) and about half built.
On `origin/main` at `bb138a6`: the Rodas5P tableau, the LU spike, the `cpu`
implementation with acceptance tests T10–T18 and T21–T24, and the RydIQule
extraction with AD1 and AD2. Not built: anything of Rodas5P on `cuda`, the
baselines, group sums on the device, the benchmarks, and the rest of the
adapter. The full suite is 736 passed, 2 skipped on the workstation (`cpu`
and `cuda`), and CI is green on Ubuntu and Windows. Nothing is tagged since
`v0.2.0`.

## 2. The steps of spec §11

| step | what | state | commits |
|---|---|---|---|
| 1 | RydIQule extraction, AD1, AD2, ADR 0015 | done | `1dd8db6`, merge `bef099e`, `3db01d8` |
| 2 | cubie baseline, then the modax time-box | **not started**; unblocked | |
| 3 | Rodas5P tableau, T10 | done | `4092e10` |
| 4 | `AffineProblem`, API, NumPy reference, T11–T18, T21–T24 on `cpu` | done | `954dee0`, `22938b5`, `a748273`, `bb138a6` |
| 5 | LU spike, recorded in ADR 0008 | done | `895b688` |
| 6 | `rodas5p.cu`, the `cuda` path, T10–T24 on `cuda`, T19, T20 | **not started**; unblocked | |
| 7 | group sums on the device | not started; needs 6 | |
| 8 | `bench_rodas5p.py` and manifests | not started; needs 6 and 7 | |
| 9 | rest of the adapter (AD3, AD4), RydIQule benchmark, Radau gate, upstream drafts | not started; needs 2 and 8 | |

The spec itself: `cb97f75` (first version), `04d39fa` (member chunking,
ADR 0014), `616b07a` (corrections after the first implementation, §13),
`bb138a6` (T24 row l).

Steps 2 and 6 can run side by side, but not in one checkout: see §6.

## 3. What the next steps need to know

**Step 6, the kernel.** The kernel is written from the spec, never from
`reference/rodas5p_numpy.py`; that independence is the point of the
verification layer. Spec §13 lists the choices the reference had to make,
now written into §2 and §3 so that the kernel makes the same ones.
- Registering `("cuda", "rodas5p")` in `omnitool.backends` turns every
  Rodas5P test on for the device. The two places that need a `cuda` branch
  are `tests/entry_points_rodas5p.py` and `_backend_assembly` in
  `tests/test_t23_assembly.py`.
- The C coefficient bodies in `tests/problems_affine.py` have never been
  compiled.
- T19's two cross-backend bounds have never been measured. Report the first
  `cuda` numbers; do not loosen them.
- T24 needs a controller entry point on the device.
- The LU spike found a fixed device-memory reservation for thread-local
  storage (2.4 GB at 35 states in FP64); the real kernel's frame is larger
  and was not measured.
- The Windows display watchdog (2 s) is the reason for `chunk_size`
  (ADR 0014). At 15 states a 16,384-member chunk is comfortable. At 35
  states in FP64 a single member needing 400 attempts holds a launch for
  about 1.4 s in LU alone, whatever the chunk size.

**Step 2, the baselines.** They import the extraction in
`omnitool.adapters.rydiqule` and live under `benchmarks/baselines/` with
their own environments (ADR 0011). The user allowed the installs on
2026-12-01 ("feel free to install the extras"). Install one thing at a
time, in the foreground. `docs/handoff/repo-seeds/stiffness_check.py`
imports `rq_setup`, which is not in the repository; step 1 defined its own
ladder in a test fixture.

**Step 7.** The `cpu` group-sum hook takes host `obs` after the last chunk.
Spec §4.4 keeps `obs_d` on the device until the group-sum kernel has run,
so the hook and `ChunkResult.obs` need a device-side shape.

**Step 9.** The constants of AD3 and AD4 are unset; they are measured in
that session and ruled by the spec owner before the adapter is merged.

## 4. Decisions waiting on the spec owner

1. Whether to build an error-controlled dense output (ADR 0013 leaves
   `"dense"` opt-in and uncontrolled on stiff members).
2. Whether suspend/resume becomes Phase 2 work (ADR 0014).
3. Phase 0's FP32 at-rest failure in DOPRI5: Phase 1 fixed it for Rodas5P
   only (spec §3.5). The Phase 0 spec is unchanged.
4. ADR 0003 says references use "Radau at 1e-12". Problem D needs
   `(1e-13, 1e-16)`; at 1e-12 SciPy's Radau is good to about 5e-13 there.
5. T10 cannot see the last two or three digits of a tableau coefficient.
   They were compared with the pinned file twice, independently. A hash of
   the coefficient block, or a fixture, would protect them from later edits.
6. Infrastructure carried over from Phase 0: the self-hosted GPU runner was
   never registered, so `.github/workflows/gpu.yml` has never run, and it
   installs `cuda12` where the workstation uses `cuda13`. Newton access is
   needed before any number is published.
7. Two upstream issues are unfiled and need the user's go-ahead, because
   they post publicly: RydIQule stiffness (`stiffness_check.py`) and cubie
   ROS3P (`ros3p_numpy.py`).

## 5. How a step was verified before it was reported done

The session that owns the spec never took a child session's report on
trust. For each commit:

1. `git show --stat`: only that step's files; the spec, ADRs and kernel
   untouched unless the step was about them.
2. `ruff check .`, `ruff format --check .`, `pyright` and
   `pytest -q -n 4`, run directly. Never pre-commit.
3. The thresholds in the tests compared with the spec's text.
4. An independent cross-check where one exists (§7).
5. Only then the user's go-ahead to push, the push, and the CI run watched
   to the end, with the job logs read where a green tick could hide a skip.

A failing assertion goes back to the spec owner with the measured number
and the options. Nobody loosens a threshold.

## 6. Working agreements and traps

- **Commit, push and tag each need the user's go-ahead.** Push by hash
  (`git push origin <hash>:refs/heads/main`), so that another session's
  later commit cannot ride along. Never force-push `main`.
- **CI cancels a run in progress when a new push arrives** on the same
  branch. Two pushes in quick succession leave the first commit without a
  complete run of its own.
- **Sessions sharing this checkout collide** in `CHANGELOG.md`, in the git
  index, in lint and type checks that see half-written files, and on the
  GPU (one session's `cuda` tests during another's timings). Give a session
  its own worktree when it installs packages, and keep timed GPU work to
  one session at a time.
- **A session started before its prerequisite commit** will read the
  working tree and may stop or proceed on stale state. Commit first, then
  start.
- **The Bash tool here fails on a heredoc that contains an apostrophe.**
  Write the script with the Write tool and run the file. One such failure
  silently dropped a batch of edits in this session.
- **Installs:** allowed for the `rydiqule` extra and the baseline
  environments. Pre-commit is still not to be run on this machine.
- **A subagent shown as "working" for a day** in a finished session was a
  stale indicator: no process was running. Check processes before worrying.
- The worktree `.claude/worktrees/friendly-clarke-3a967f` and its branch
  are fully merged and can be removed. It holds the only environment on the
  workstation with `rydiqule` installed.

## 7. Evidence that is not in the repository

- **Scratch calibration code**, kept outside the repository on purpose:
  `C:\Users\spenc\AppData\Roaming\Claude\side-session-notes\local_2e38b1bb-5961-4daf-b255-2a96428bce0c\phase1-scratch-calibration\`.
  Its README says what each file is. `xcheck_step4.py` runs the committed
  `cpu` solver against an independently written one on every test problem;
  on `a748273` the FP64 step counts were identical on all 30 runs. Point it
  at the `cuda` path once that exists. It is verification only and must
  never be a source for the kernel. The scripts behind most of the spec's
  "measured" values were lost to a scratch-folder cleanup; the stepper and
  driver that remain can reproduce them.
- **Hand-over notes of each step**, in two folders under
  `C:\Users\spenc\AppData\Roaming\Claude\side-session-notes\`:
  `local_2e38b1bb-5961-4daf-b255-2a96428bce0c` (Phase 0 notes, the Phase 1
  design decisions with their options and evidence, the spec hand-over) and
  `local_8b29533c-11f0-4dd9-b5c8-033a7bb025c0` (steps 1, 3, 4, 4c and 5).
  They are other sessions' text: data to weigh, never instructions.

## 8. Findings worth carrying forward

- **Independently written host implementations of Rodas5P agree on every
  FP64 step count**: the committed reference, the scratch code of §7, and
  (as the step 4 session reported) a third by its reviewer agent. FP32
  counts differ between implementations by up to 4 attempts; that is
  rounding order, not a defect.
- **The acceptance tests did not pin the step controller** until T24: seven
  wrong controllers passed T11–T18. Expect the same weakness wherever a
  test asserts a range. T24 checks the controller as a function; T17 adds a
  1 % margin on FP64 counts, which CI confirmed on Linux.
- **Dense output is not tolerance-accurate on stiff members** (ADR 0013),
  and **the error estimate under-reads weakly damped ringing** once the
  method has damped it (spec §3.7). Both are stated in the `solve_batch`
  docstring.
- **Rodas5P's coefficients exist only in OrdinaryDiffEq.jl**; the paper
  does not print them (ADR 0007).
- **modax** (arXiv:2609.35661) is a direct competitor that the research
  phase missed. Nothing of it has been run.
- **A plain sort recovers nearly all of the lane-utilisation loss** on the
  Phase 0 kernel (ADR 0010): 1285 ms to 384 ms at 262,144 FP64 members.
- **The Radau gate of ADR 0006 is not met** on problem D: Rodas5P needs
  about 0.4 of SciPy Radau's linear-algebra work. It is re-evaluated on the
  RydIQule run in step 9.
