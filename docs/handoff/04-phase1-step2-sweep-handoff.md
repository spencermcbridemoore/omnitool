# Phase 1 during step 2, after the sweep rulings — hand-over to the next main session

*Written 2026-12-19 by the main session that took over at
`03-phase1-step2-handoff.md`. It did not run out of context (43 % used) but
of the account's weekly Fable allowance, which stood at 97 % and resets on
2026-12-24 04:00 UTC. Read this after `AGENTS.md`, `01`, `02` and `03`;
where they differ, this one is newer. Everything here was true at commit
`4aa1608`; check `git log` before relying on it. Amended once after
`18f6809`, when the spec owner accepted the brief (sections 1 to 3).*

## 1. Status in one paragraph

Of the work `03` section 4 lists, items 1 to 3 are done. The cubie
session's `STOP2.md` is verified (section 5). `08c4b21` and `09b4ab7` were
already on `origin/main` when this session began, and their CI run is green.
The amendment for the sweep is `4aa1608`, pushed, CI green (run
50469671323): ADR 0017 decisions 5 to 9, two new paragraphs in spec section
10, and section 19. Item 4 is half done: the brief for the cubie baseline's
last stage is written and accepted by the spec owner; **no session has been
started**. modax has not been started. Nothing is tagged since
`v0.2.0`.

## 2. The spec owner's rulings of 2026-12-19, in his words

- "Accept all four", to four points put to him with the draft amendment:
  the sweep (`rodas3p` and `ros34pw2` at 1e-5, 1e-7, 3e-8, 1e-8, 1e-9;
  `rodas5p` at 1e-5 and 1e-9); a run reaches its whole-span launch by
  doubling the span and predicts it twice; the replication at 1e-5 for each
  algorithm; the 0.75 s applied to cubie's own event of the kernel.
- "Gate on the simulator", to the report that the ladder's gate (100 units
  against the reference at the launch's own tolerance) would stop three of
  the twelve runs: 104, 165 and 212 units on the simulator.
- "Commit the working tree changes with a sensible message." and "Push it",
  for `4aa1608`.
- "Accept all seven", to the seven points at the end of the brief for the
  last cubie stage (section 3, item 1).
- Told and not ruled: the accepted 1e-11 us bound on saved times stays (the
  main session recommended leaving it: it allows 1.3e-12 in a state, 0.3 %
  of the smallest error in the sweep).

## 3. Owed, in this order

1. **His word to start the session.** The brief is
   `cubie-last-stage-brief-draft.md` in the folder of section 6. The text
   between its two rules is what is sent. Seven points at its end were the
   main session's readings, and he accepted them: one session with four
   stops; one process and one manifest per run; at most nine launches per
   sweep run; the replication saves the full state; waits of 65 C before
   every launch and 55 C before one predicted above 0.25 s; in this
   checkout with no installs; on Opus. Start it yourself: a child reports
   to the main session that started it.
2. **At its first stop (host only)**: read the new launch logic guard by
   guard and remove each guard on a copy, as `03` section 6 describes,
   before relaying any go-ahead for a launch. That stop also has to show
   that a solve over a shorter span returns the whole run's output up to
   its end bit for bit: the gate on the shorter launches assumes it.
3. **The modax time-box under WSL2** (`03` section 4, item 5).
4. `03` section 4, items 6 to 8, unchanged.

For the design of step 9, from the sweep's figures:

- cubie's `rodas5p` has one error from 1e-5 to 1e-8 (worst class 8.86e-10,
  signal 1.46e-8 of the swing, 401 steps) and another at 1e-9 (4.88e-10,
  595 steps). omnitool's Rodas5P in `"clip"` mode will land near the first.
  A strict "no larger than omnitool's" match can then flip between the
  401-step and the 595-step run on the last digits.
- The third-order methods do not reach `rodas5p`'s accuracy at any
  tolerance of the sweep (2.5e-9 at best): against a Rodas5P run they may
  have no matched row.

Raised with the spec owner and not answered:

- Eight committed manifests list, under `untracked_files`, the names of four
  files in his `scratch/call-map/`. The 2026-12-15 manifests do too.
- The baseline's 51 tests never run in CI; they need its environment. CI's
  pyright reads the baseline's files with rydiqule and cubie unresolved.

## 4. Traps added in this stretch

- **The weekly Fable allowance.** This session took it from 84 % to 97 % in
  about a dozen turns. Read `get_usage` at the start and at every report,
  tell the spec owner, and run children on Opus. Which model the next main
  session runs on before 2026-12-24 is his decision.
- **A bound accepted at one tolerance does not carry to another.** The
  100-unit gate held on four classes at 1e-8 and at 1e-5, and fails on all
  classes at 1e-8 and 1e-9. Recompute a gate on the simulator's outputs for
  every run it is to cover, before a launch relies on it.
- **`gh run view --log` prints nothing while a run is in progress.** A
  finished job's log comes from
  `gh api --allow-escape-sequences repos/<owner>/<repo>/actions/jobs/<id>/logs`.
- **CI's ruff counts 81 files, a local run 82**: the extra one is in
  `scratch/`.
- **No git hook is installed here**, so `git commit` runs no pre-commit.
  The app's commit button arrived as "Commit the working tree changes with
  a sensible message."; the commit was staged by name.
- **Small slips in a child's prose**: `STOP2.md` writes 19,886 MiB as
  "19.9 GiB" and leaves a three-step rung out of a spread. The manifests
  were right. Check the figures, not the sentences.

## 5. How the pieces were verified

- **`STOP2.md`**: a script of the main session's own read the three ladder
  manifests, compared the logs with them line by line (launches, the 40
  temperature readings, memory, compile, summary), and recomputed from the
  raw outputs the errors against the reference, the device's agreement with
  the simulator (at most 3.3e-16, the same steps in every member) and the
  simulator's step table. No difference of substance. The times exist only
  as that process recorded them.
- **The amendment's figures**: the step counts, the error ranges, which
  tolerances repeat a run, and the gate's units were recomputed from the
  simulator's raw outputs.
- **CI**: every job's result lines read from the log, for `09b4ab7` and
  `4aa1608`: ruff 81 files, pyright 0 errors, the adapter job 15 passed on
  three Pythons, the `cpu` jobs 842 passed and 139 skipped, all skips by
  design. The GPU-free suite here: 842 passed, 24 skipped.
- **GPU work of this session: none.** One `nvidia-smi` query.

## 6. Evidence that is not in the repository

`C:\Users\spenc\AppData\Roaming\Claude\side-session-notes\main-session-2026-12-19\main-session-checks\`:
`verify_stop2.py` and `dump_weights.py` (the check of `STOP2.md`),
`sweep_table.py` and `gate_units.py` (the amendment's figures), and
`cubie-last-stage-brief-draft.md`. The brief names
`...\main-session-2026-12-19\step2-cubie-last-stage` as the folder for the
next session's reports; it does not exist yet.
