# ADR 0016: Bounded launches for Rodas5P on `cuda`

- Status: accepted (ruling of 2026-12-04 for bounded launches; the details,
  proposed by the main session, accepted 2026-12-09)
- Date: 2026-12-04
- Amends: ADR 0014 (decides half of its open question), ADR 0010 (its
  trigger), ADR 0006 (deferred list)

## Context

A launch lasts as long as its slowest member, and chunking (ADR 0014)
cannot shorten that. The workstation's GPU drives the display: the driver
watchdog is 2 s, and the spec owner's rule of 2026-12-04 keeps every launch
there under 0.75 s.

The spec's own T14 runs need, at FP64, up to 12173 step attempts for a
15-state member (problem D at `(1e-10, 1e-14)`) and 17517 for a 3-state one
(measured on `cpu`). One attempt of the 15-state kernel takes 0.335 ms in
FP64 on the 4090 (step 6, first part; ADR 0008 measured 0.29 ms for the LU
alone). Run to the end in one launch, four of the five D members would hold
the device for 1.1 to 4.1 s. Spec §8 has the table.

## Decision

`solve_batch` takes `max_launch_steps`. With it, a launch performs at most
that many step attempts per member. A member that has not finished keeps
its state in device arrays, and the host launches the chunk again until
every member has finished. Without it a chunk is one launch, as before. The
caller chooses the value; nothing is automatic.

It is built for `method="rodas5p"` on `cuda`. On `cpu`, which has no
launches, the argument is validated and has no other effect. `"dopri5"`
does not take it: that kernel's step is cheap enough for chunking alone.

There is no compaction and no re-sorting between launches. Whether to build
them stays undecided; ADR 0010's lane-utilisation trigger does not start it.

## Consequences

- Per-member results, group sums and `lane_utilisation` are bitwise
  independent of `max_launch_steps` (spec T16).
- The result carries the wall time of every launch; benchmarks state the
  longest.
- The device tests pass a fixed budget, so every acceptance test runs on
  the workstation.
- Lanes of finished members idle in later launches: the lane loss is that
  of a single launch, and only compaction would recover it.
- Each further launch costs a launch, a synchronisation and a status read;
  the total is not measured.
