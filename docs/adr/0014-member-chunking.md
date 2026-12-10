# ADR 0014: Member chunking; suspend/resume is decided later

- Status: accepted (ruling of 2026-11-30)
- Date: 2026-11-30
- Amends: ADR 0010 (its suspend/resume trigger), ADR 0006 (deferred list)
- Amended by: ADR 0016 (bounded launches are built; compaction stays open)

## Context

The LU spike (ADR 0008) put numbers on the workstation's 2 s display
watchdog. At 15 states in FP64 one factor-and-eight-solves launch takes
0.29 ms up to 4096 members, 0.35 ms at 16,384 and 4.2 ms at 262,144.
Problem D needs up to 404 step attempts, so the largest benchmark batch
spends about 1.7 s in LU alone in one launch, against 0.14 s for 16,384
members.

## Decision

`solve_batch` takes `chunk_size`. The launch order, after any `sort_key`,
is split into consecutive chunks of that many members; each chunk is
uploaded, launched, synchronised and downloaded before the next. It must be
a multiple of 32, so the warps are those of a single launch. The result
carries each chunk's launch time. Chunking applies to both methods and both
backends. The caller chooses the size; nothing is automatic.

Whether to build suspend/resume (bounded launches, ADR 0010) is **not
decided**. The spec owner decides later whether it becomes Phase 2 work;
ADR 0010's trigger no longer starts it.

## Consequences

- Per-member results, group sums and `lane_utilisation` are bitwise
  independent of `chunk_size` (spec T16).
- Device memory for full-state output scales with the chunk, not the batch.
- Chunking cannot make a launch shorter than the serial time of its slowest
  member. At 35 states in FP64 one attempt takes 3.5 ms even for 128
  members, so a member needing 400 attempts holds a launch for 1.4 s in LU
  alone. Benchmarks record the longest chunk time: the evidence the later
  decision needs.
- Each chunk pays its own launch and transfers; that cost is not measured.
