# ADR 0008: Dense LU with partial pivoting per member

- Status: accepted (ruling R3 of 2026-11-19); spike passed 2026-11-30, the
  decision stands (see "Spike result" below)
- Date: 2026-11-19

## Context

Every Rodas5P step attempt factorises `M = I/(h·γ) − A(t_n)` and solves
eight right-hand sides. cubie and modax use sparse LU on a static pattern
without pivoting. Measured on the 15-state problem D (spec §7):

- Without pivoting, element growth reaches 512 on the stiffest member at
  `h = 4`. The relative solve error is then 5.2e-5 in FP32 against 1.8e-7
  with partial pivoting (1.2e-13 against 7.0e-15 in FP64).
- The pattern has 65 of 225 entries and L+U has 91–92. Dense costs about
  1125 flops per factorisation plus 1800 for the solves: sparsity is worth a
  factor of a few at this size.

## Decision

The first cut uses **dense LU with partial pivoting, in thread-local
memory, one thread per member**, for `n_state ≤ 35` on the `cuda` backend.
The matrix `A(t)` is still assembled on-chip from shared sparse tables; only
the factorisation is dense. A zero pivot ends the member with status
`SINGULAR_MATRIX`.

Before the kernel is written, a **one-day LU spike** measures thread-local
against shared memory at 15, 35 and 63 states at both precisions and records
the result here, as ADR 0004 did. If thread-local fails at 35 states, this
ADR is revised, not worked around.

## Consequences

- Pivoting costs branches inside a warp; it buys about 2.5 digits in FP32.
- Per-thread memory is about 3 kB at 15 states and 13 kB at 35 in FP64
  (estimates).
- Sparse or structured factorisation and a block-per-member layout for 63+
  states are second-cut decisions, taken from the measured share of kernel
  time spent in LU.
- The `cpu` oracle solves with LAPACK, so the backends agree to tolerance,
  never bitwise.

## Spike result (2026-11-30)

Run on the workstation RTX 4090 (cc 8.9, 128 multiprocessors), driver 610.88
(CUDA 13.3), CuPy 14.2.0, NVRTC 13.1, with `benchmarks/spike/lu_spike.py`,
compiled through `omnitool.backends.nvrtc` with the ADR 0004 option set (no
fast-math, FMA contraction allowed). The device was idle and other processes
held 3.4 GB of its 24 GB. Every number below is in
`benchmarks/spike/lu_spike_rtx4090.json`, which records the tree it ran on
(`4092e10`, clean, the script not yet committed) and the sha256 of the
script. These are **design measurements on the development GPU, not
benchmark results**; nothing here is a speedup and nothing is to be quoted.

**What ran.** One thread per member factorises a dense `n × n` matrix with
partial pivoting as spec §3.8 defines it and solves eight right-hand sides.
The matrix, the eight vectors and the pivot indices are held either in
thread-local arrays with 128 threads per block ("local"), or in static
shared memory, element-major and lane-fastest, with as many threads per
block as fit the 48 kB a block has by default ("shared"). In the timed
kernel each member assembles `M = a0 + p_m a1` on-chip from two shared
tables of standard-normal entries, so no per-member matrix exists outside
the thread.

**Correctness first.** For every configuration, 256 given matrices passed
the T20 bound before anything was timed: 248 standard-normal matrices
(condition numbers up to 4.0e5) at most 0.080 of `n eps (norm_inf(M) max|x|
+ max|r|)`, and the matrices that need pivoting (`TP`, `P3` and `W8` of spec
§7 as the leading block of an identity, a cyclic permutation, a random
matrix with `1e-20` in the first pivot position) at most 0.39 of it, against
the bound of 2. `TP` and `P3` came back within 0.45 `eps` of the exact
solution. The rank-one and zero matrices reported `SINGULAR_MATRIX` and a
NaN pivot `NON_FINITE`. A seeded sample of 64 members of every timed launch
was checked the same way (at most 0.021 of the unit, summed over the eight
right-hand sides).

**Measurements.** "Reserved" is the device memory taken by the first launch
of the timed kernel, read from the CUDA runtime immediately before and after
it (`nvidia-smi` agrees to 1 MiB). Times are medians of 3 to 20 launches
after one untimed launch, stream synchronised before the timer stops; in
brackets, the launch time divided by the member count, in ns per
factor-and-eight-solves.

| storage | n | precision | threads/block | bytes/member | reserved (MiB) | 1024 members: ms (ns/member) | 16384 members: ms (ns/member) | 262144 members: ms (ns/member) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| local | 15 | FP32 | 128 | 1440 | 84 | 0.094 (91.7) | 0.143 (8.70) | 2.23 (8.51) |
| local | 35 | FP32 | 128 | 6160 | 1020 | 2.93 (2860) | 4.18 (255) | 63.8 (243) |
| local | 63 | FP32 | 128 | 18144 | 3216 | 13.5 (13200) | 34.9 (2129) | 401 (1529) |
| local | 15 | FP64 | 128 | 2820 | 360 | 0.295 (288) | 0.354 (21.6) | 4.23 (16.1) |
| local | 35 | FP64 | 128 | 12180 | 2428 | 3.58 (3494) | 8.53 (520) | 114 (434) |
| local | 63 | FP64 | 128 | 36036 | 6568 | 16.1 (15771) | 45.0 (2745) | 702 (2678) |
| shared | 15 | FP32 | 32 | 1440 | 0 | 0.075 (72.9) | 0.142 (8.66) | 2.16 (8.23) |
| shared | 35 | FP32 | 7 | 6160 | 0 | 0.410 (401) | 3.96 (242) | 55.6 (212) |
| shared | 63 | FP32 | 2 | 18144 | 0 | 3.64 (3557) | 56.1 (3422) | not run (predicted 0.90 s) |
| shared | 15 | FP64 | 17 | 2820 | 0 | 0.174 (170) | 0.650 (39.7) | 9.50 (36.2) |
| shared | 35 | FP64 | 4 | 12180 | 0 | 1.04 (1012) | 15.8 (963) | 247 (941) |
| shared | 63 | FP64 | 1 | 36036 | 0 | 16.6 (16171) | 264 (16139) | not reached |

Compile time, separate from every launch: 17 to 20 ms per module, plus 5 to
6 ms to load it. The script does not launch when the time predicted
linearly from the next smaller batch exceeds 0.75 s, because the GPU drives
the display and has a 2 s watchdog; that stopped shared storage at 63 states
before 262144 members at FP32 and before 65536 at FP64 (predicted 1.06 s).
No launch failed.

**Findings.**

1. **Thread-local storage works at 15, 35 and 63 states at both precisions,
   up to 262144 members.** The 35-state ceiling of the decision holds on
   this GPU with room to spare.
2. **Its cost is a fixed device-memory reservation that does not depend on
   the member count.** The first launch of a kernel takes it (8 to 149 ms,
   once) and later launches of any size take nothing further: 2.4 GB at 35
   states and 6.6 GB at 63 in FP64, about half that in FP32. At 35 and 63 states
   it is within 12 % of bytes/member × 128 multiprocessors × 1536 threads,
   that is, a stack for every thread the device can hold at once. The
   estimates above (3 kB and 13 kB per thread in FP64) are confirmed for the
   spike's arrays, 2.8 kB and 12.2 kB; the Rodas5P kernel also holds `y`,
   `Y`, the right-hand side, `f_t` and the assembled values, so it will
   reserve somewhat more.
3. **At the batch sizes the benchmarks use, thread-local is as fast as
   shared memory or faster, with one exception.** At 262144 members FP64 it
   is 2.2 times faster at 15 and 35 states; at 63 states and 16384 members
   it is 1.6 times faster at FP32 and 5.9 times at FP64. At FP32 the two are
   within 4 % at 15 states, and shared is 13 % faster at 35 states.
4. **Shared memory cannot hold a warp of members beyond 15 states.** A block
   fits 7 members at 35 states FP32, 4 at FP64 and 1 at 63 states FP64, and a
   multiprocessor has 100 kB of it in all, so the opt-in block limit (99 kB)
   would not change how many members a multiprocessor holds.
5. **Shared memory answers small batches sooner**: 1.04 ms against 3.58 ms
   for 1024 members at 35 states FP64. Storage and block size are confounded
   in that comparison (4 threads per block against 128) and were not
   separated.

**Decision stands, unchanged**: dense LU with partial pivoting in
thread-local memory, one thread per member, 128 threads per block,
`n_state ≤ 35`. Spec §4.1 needs no amendment.

**Left open, for the kernel session and the spec owner.**

- The reservation was not measured on the H100, with a different block
  size, or for the real kernel's larger frame. With 11 GB of this card held
  by other processes, 13 GB remain; 35 states FP64 needs 2.4 GB of it.
- One factor-and-eight-solves over 262144 members takes 4.2 ms at 15 states
  and 114 ms at 35 in FP64. A Rodas5P launch makes one per step attempt, so
  on this display-attached GPU a 262144-member FP64 launch passes the 2 s
  watchdog after about 470 attempts at 15 states and 17 at 35, counting the
  LU alone. That is a property of the workstation, as in the Phase 0
  benchmark notes, but `bench_rodas5p.py` asks for that batch here.
- 63 states is feasible in thread-local memory on this card (6.6 GB
  reserved, 0.70 s per launch at 262144 members FP64), which bears on the
  second-cut choice between a structured factorisation and a
  block-per-member layout.
