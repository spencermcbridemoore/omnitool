# ADR 0017: Baselines: the cubie pin, the ladder, and what runs where

- Status: accepted (rulings of 2026-12-17 and 2026-12-18); amended
  2026-12-19 with cubie's algorithms, its tolerance sweep and the gate on
  its launches (decisions 5 to 9; rulings of 2026-12-18 and 2026-12-19)
- Date: 2026-12-18
- Amends: ADR 0011 (the large replication on the workstation; how modax is
  tried; the algorithms cubie runs and its tolerance sweep)

## Context

ADR 0011 left open the ladder's rates (the research script's `rq_setup`
module is not in the repository), the cubie release, and where modax can
run. Step 8 added a limit: the workstation's GPU cannot run a 262144-member
FP64 batch within its temperature rule (spec §10), and a competitor's
launches cannot be bounded by `max_launch_steps`. cubie has not yet run on
a GPU here; the research phase used its CPU simulator at 0.16.0. The name
`modax` on PyPI belongs to an unrelated project.

*Added 2026-12-19.* cubie 0.19.2 ships its own `rodas5p` beside the two
algorithms ADR 0011 names, so a row with omnitool's method is possible. The
baseline's first stage (commit `08c4b21`) ran all 561 classes on cubie's
CPU simulator at six tolerances and then made cubie's first launches on the
RTX 4090: 60 launches at `rtol = 1e-5`, none above 65 ms. It found that
cubie has no dense output and lands a step on every one of the 401 save
times, so no member takes fewer than 401 steps; that several tolerances
repeat a run; and that a launch of the 561 classes costs about 0.1 ms per
step of its slowest member.

## Decision

1. **cubie is pinned at 0.19.2**, installed as `cubie[cuda13]==0.19.2`.
2. **The ladder is step 1's**: the four-level ladder and rates of the
   adapter tests, defined once in a module that those tests and the
   baseline scripts import.
3. **On the workstation the replication to at least 262144 members at
   float64 is not run**; it is recorded as not run on that GPU and left to
   the H100 runs.
4. **modax is tried under WSL2 on the workstation first**, from the
   competitor's repository (`github.com/lawrenceberry/modax`) at a pinned
   tag, never from PyPI by name. The half-day time-box stands; if modax
   does not run there in that time, the attempt and the reason are recorded
   and it is tried on Newton.
5. **cubie runs three algorithms**: `rodas3p` and `ros34pw2`, as ADR 0011
   says, and its own `rodas5p` (ruling of 2026-12-18: "Go ahead", to the
   recommendations of the cubie session's first report, of which the third
   algorithm was one).
6. **The tolerance sweep** is `rtol` = 1e-5, 1e-7, 3e-8, 1e-8 and 1e-9 for
   `rodas3p` and `ros34pw2`, and 1e-5 and 1e-9 for `rodas5p`, each with
   `atol = rtol / 100`: twelve runs of the 561 classes.
7. **A run's launch of the whole 4 µs is reached by doubling the span and
   is predicted twice** (spec §10): from the steps of its slowest member on
   cubie's CPU simulator, and from a launch of the same kernel over half
   the span made directly before it.
8. **The replication runs at `rtol = 1e-5`**, for each of the three
   algorithms.
9. **A launch of the sweep or of the replication is gated on cubie's CPU
   simulator**: every member must succeed, and every class must lie within
   one unit of `rtol * max|y_ref| + atol`, at the run's own tolerance, of
   the simulator's output for the same algorithm and tolerance. The error
   against the reference is the run's result, recorded for every launch.

Decisions 6 to 8 were proposed by the main session after cubie's first
launches and accepted by the spec owner on 2026-12-19 ("Accept all four",
to the four points put to him with the amendment; the fourth is that the
launch limit is applied to cubie's own event of the kernel, spec §10).
Decision 9 is his ruling of the same day ("Gate on the simulator"), to the
main session's report that the gate of the first launches would stop three
of the twelve runs.

## Consequences

- Baseline runs on the workstation follow spec §10's launch limit and
  temperature rule, like the project's own benchmark: batches sized up by
  doubling, each launch predicted from the last, and what cannot be run
  recorded as not run with its kind. Under WSL2 it is the same GPU, so this
  and decision 3 hold for modax as for cubie.
- The rates are typical room-temperature Rb values, not the research
  phase's. Research figures made with `rq_setup` are not reproduced and not
  quoted.
- A baseline manifest records the pin: the version, and for modax the
  commit.
- The tolerances left out of the sweep repeat a run (cubie's CPU simulator,
  all 561 classes). For the two third-order methods 1e-6 is the 1e-5 run
  with four more steps in two members. For `rodas5p` the runs from 1e-5 to
  3e-8 are bit for bit one run, and 1e-8 differs from it by one step in 70
  members.
- What the sweep spans, on the simulator: the worst class error runs from
  1.2e-7 (`rodas3p`) and 1.7e-7 (`ros34pw2`) at 1e-5 down to 2.5e-9 and
  3.3e-9 at 1e-9, and for `rodas5p` from 8.9e-10 to 4.9e-10. The save grid,
  not the tolerance, sets most of it. The reference (Radau through RydIQule
  at `rtol = 3e-14, atol = 1e-16`, cross-checked by DOP853 at the same
  tolerances) is known to 4.2e-14 per class, so every run sits more than
  three orders above it.
- A cubie launch cannot be bounded: cubie has no step cap. Its length is
  settled before it is made (spec §10).
- At `rtol = 1e-5` every member takes exactly one step per save interval:
  the least work cubie can do on this problem, and a launch whose length
  depends on the batch size alone, which is what sizing up by doubling
  predicts from. A ratio formed with the replication shows cubie at its
  fastest.
- The gate of the first launches, 100 units of `rtol * max|y_ref| + atol`
  against the reference at the launch's own tolerance, cannot gate the
  sweep. On the simulator `ros34pw2` at 1e-8 misses the reference by 104
  such units, `rodas3p` at 1e-9 by 165 and `ros34pw2` at 1e-9 by 212, with
  nothing wrong in them: the error no longer falls with the tolerance while
  the unit does. That bound stays where it was accepted, for the simulator
  check and for the ladder of the first launches. Against the simulator the
  margin is wide: simulator runs that differ by a few steps differ by at
  most 0.06 units, and the device at 1e-5 differed from the simulator by
  3.3e-16.
- Not taken: dropping the three runs that the earlier gate stops; raising
  its 100 units.
- Not taken: leaving 1e-9 of the third-order methods to the H100 runs,
  which would put the longest launch of the sweep at a predicted 0.16 s
  instead of 0.33 s; predicting a run's launch from the run before alone,
  when the GPU has idled through a compile in between; replicating
  `rodas5p` only.
