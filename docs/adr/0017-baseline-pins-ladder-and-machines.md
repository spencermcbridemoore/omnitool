# ADR 0017: Baselines: the cubie pin, the ladder, and what runs where

- Status: accepted (rulings of 2026-12-17 and 2026-12-18)
- Date: 2026-12-18
- Amends: ADR 0011 (the large replication on the workstation; how modax is
  tried)

## Context

ADR 0011 left open the ladder's rates (the research script's `rq_setup`
module is not in the repository), the cubie release, and where modax can
run. Step 8 added a limit: the workstation's GPU cannot run a 262144-member
FP64 batch within its temperature rule (spec §10), and a competitor's
launches cannot be bounded by `max_launch_steps`. cubie has not yet run on
a GPU here; the research phase used its CPU simulator at 0.16.0. The name
`modax` on PyPI belongs to an unrelated project.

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
