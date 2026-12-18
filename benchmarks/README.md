# Benchmarks

`bench_dopri5.py` is the first Phase 0 benchmark (spec §9). Each run solves
problem L (two-level Bloch, `Delta` cycled over `{0, 2, 20, 200}` across
members, save grid `linspace(0, 10, 51)`) at one precision for
`n_members in {1024, 16384, 262144}` on the `cuda` backend and, up to a cap,
on the same machine's `cpu` backend, and writes a run manifest.
`bench_rodas5p.py` is the Phase 1 benchmark (Rodas5P on problem D); its
description, results and caveats follow those of Phase 0 below.

```bash
uv run --no-sync python benchmarks/bench_dopri5.py --precision fp64
```

```bash
uv run --no-sync python benchmarks/bench_dopri5.py --precision fp32
```

Every run passes the T4 correctness gate before any timer starts: every
member must finish `SUCCESS`, and a seeded sample of members (all of them
up to 4096) must satisfy `max |y - y_ref| <= 10 * (rtol * ymax + atol)`
against the closed-form reference. No manifest is written if the gate fails.
Manifests live under `results/<date>-<precision>/manifest.json`; raw
outputs under `raw/` next to them are git-ignored and are identified by the
sha256 in the manifest.

## Results: RTX 4090, 2026-11-10

Workstation: Windows 11, i9-13900K (32 threads), RTX 4090 24 GB, driver
610.88 (CUDA 13.3), CuPy 14.2.0, NVRTC 13.1, `sm_89`. NVRTC options
`-ftz=false -prec-div=true -prec-sqrt=true -fmad=true` (no fast-math, FMA
contraction allowed). Commit `aebaea3`, clean tree. Manifests:
[`results/2026-11-10-fp64/manifest.json`](results/2026-11-10-fp64/manifest.json)
and
[`results/2026-11-10-fp32/manifest.json`](results/2026-11-10-fp32/manifest.json).

Tolerances are the first T4 pair of each precision: `(rtol, atol) =
(1e-7, 1e-9)` at FP64 and `(1e-4, 1e-6)` at FP32. Times are medians of five
timed launches after one untimed warm-up; the stream is synchronised before
every timer stops. Compile time is excluded from every launch and reported
separately. The CPU baseline is the `cpu` backend (the NumPy reference, one
member at a time) over the same batch at the same precision and tolerances,
a single timed run.

| members | precision | kernel (ms) | CPU baseline (s) | CPU / kernel | achieved accuracy (max err, bound) |
|--------:|:---------:|------------:|-----------------:|-------------:|:-----------------------------------|
|    1024 | FP64      |       78.3  |           108.3  |     1380     | 1.33e-7 (13 % of 1.01e-6)          |
|   16384 | FP64      |       79.6  |      not run     |      n/a     | 1.33e-7 (13 % of 1.01e-6)          |
|  262144 | FP64      |     1249    |      not run     |      n/a     | 1.33e-7 (13 % of 1.01e-6)          |
|    1024 | FP32      |        1.06 |            31.5  |    29600     | 1.73e-4 (17 % of 1.01e-3)          |
|   16384 | FP32      |        3.92 |      not run     |      n/a     | 1.73e-4 (17 % of 1.01e-3)          |
|  262144 | FP32      |       27.0  |      not run     |      n/a     | 1.73e-4 (17 % of 1.01e-3)          |

Compile time (first NVRTC compile of the process, one kernel per precision):
0.115 s at FP64, 0.097 s at FP32.

The full split per launch (medians, ms):

| members | precision | H2D | kernel | D2H | host transpose | total |
|--------:|:---------:|----:|-------:|----:|---------------:|------:|
|    1024 | FP64      | 0.37 |   78.3 |  0.55 |   0.42 |   79.7 |
|   16384 | FP64      | 0.68 |   79.6 |  3.45 |  14.6  |   98.1 |
|  262144 | FP64      | 5.19 | 1249   | 52.0  | 249    | 1560   |
|    1024 | FP32      | 0.19 |   1.06 |  0.16 |   0.09 |    1.50 |
|   16384 | FP32      | 0.74 |   3.92 |  3.45 |  10.9  |   19.0 |
|  262144 | FP32      | 6.08 |  27.0  | 30.8  | 169    |  230   |

H2D is device allocation, fills and uploads; D2H is the device-to-host copies;
"host transpose" is the NumPy transpose from the member-fastest device layout
to the `(n_members, n_save, n_state)` API layout that `solve_batch_cuda`
performs on the host. The CPU / total ratios (CPU wall over the whole launch
including H2D, D2H and the transpose) are 1360 at FP64 and 21000 at FP32 for
1024 members.

## Caveats

- **These are not production numbers.** The 4090 is the development GPU; its
  FP64 rate is 1/64 of FP32, and FP32 results from it are development
  checks, not results to publish. Published benchmarks come from the H100
  on Newton (AGENTS.md).
- **The CPU baseline is a serial Python loop, not a compiled solver.** The
  `cpu` backend calls the NumPy reference once per member, so its time is
  dominated by Python overhead per step. The CPU / kernel ratio is therefore
  an upper bound on the speedup against real CPU code; a comparison against
  a compiled DOPRI5 (SciPy's Fortran `dopri5`, or cubie) at matched accuracy
  is still to be done and will be far smaller. The baseline was capped at
  1024 members (about 108 s at FP64) because 16384 would take about half an
  hour and 262144 about eight hours.
- **FP32 and FP64 rows are not comparable to each other.** The FP32
  tolerances are looser, so the `Delta = 200` member takes 1754 accepted
  steps at FP32 against 6712 at FP64; the FP32 kernel does roughly 3.8 times
  less work per member before any rate difference.
- **Kernel time is set by the longest member below about 16384 members.**
  At FP64 the kernel takes 78 ms for 1024 members and 80 ms for 16384: one
  thread per member, and every warp waits for its `Delta = 200` members'
  6712 serial steps (0.75 rejections per member on average). Above that the
  device is throughput-bound and time grows linearly (1249 ms at 262144).
- **Host work dominates the end-to-end FP32 time at the largest size.** At
  262144 members the host transpose (169 ms) and D2H (31 ms) outweigh the
  FP32 kernel (27 ms). The kernel column is the right number for the
  device; the total column is what a caller of `solve_batch` sees today.
- **Watchdog.** The 1.25 s FP64 launch at 262144 members ran under the
  Windows display-driver timeout (2 s) on this display-attached GPU. A
  larger FP64 batch, or a tighter tolerance, would exceed it here; that is a
  property of this workstation, not of the kernel.
- **Accuracy.** The max error column is over the sampled members, all
  states and all 51 save times, against the closed-form reference. The
  `cpu` baseline achieves the same error to five digits (its own gate is in
  the manifest). GPU and CPU outputs differ in the last bits (FMA), never
  bitwise.
- **Variance.** The FP32 kernel at 262144 members ranged from 22.9 ms to
  36.6 ms over the five launches (median 27.0 ms); all other kernel medians
  sit within a few percent of their minimum. Single-run CPU times carry the
  usual desktop noise.

## `bench_rodas5p.py`: Rodas5P on problem D

`bench_rodas5p.py` is the Phase 1 benchmark (Phase 1 spec §10). Each run
solves problem D (the 15-state stiff ladder of `tests/problems_affine.py`,
the five shifts cycled over the members, save grid `linspace(0, 4, 41)`) at
one precision for `n_members in {1024, 16384, 262144}`, in both save modes,
with and without `sort_key = shift`, with one observable (the first row of
T22's `W`) and `save_state=False`, on the `cuda` backend, and writes a run
manifest under `results/<date>-rodas5p-<precision>/manifest.json`.

- **Gate.** The first launch of the process is one launch of 1024 members
  stopped after 16 attempts, read only as a safety check. Then, before
  anything is timed, the first 1024 members are solved in each save mode with
  the state saved and must meet T14: every member `SUCCESS` and
  `max |y - y_ref| <= 200 * (rtol * ymax + atol)` against D's reference.
  Each configuration is gated again on a seeded sample of its members (all
  of them up to 4096) with its own launch settings, and every timed solve
  must end with every member `SUCCESS`. No manifest is written if a gate
  fails.
- **Launches.** For each configuration the script times one launch of a
  1024-member chunk bounded to 16 attempts, takes the largest power of two
  `max_launch_steps` whose predicted launch stays under 0.25 s, and chooses
  `chunk_size` by doubling from 1024 while twice the longest launch of the
  last chunk size is below 0.75 s (the longest launch of a size is measured
  on the one chunk with the most work, solved on its own). A launch above
  0.75 s stops the run.
- **Timing.** One untimed and five timed solves per configuration; the
  timed call is `omnitool.solve_batch` itself. Kernel time is the sum of
  `BatchResult.launch_seconds`; the stream is synchronised before every
  timer stops; compile time is separate. The host-to-device and
  device-to-host transfers happen inside the call and are not separated:
  the manifest gives them together with the rest of the host work as
  "outside the chunks" (total minus kernel when every chunk is one launch).
- **Temperature.** The script reads the GPU temperature before and after
  every device solve, prints every reading, and stops on one above 80 C.
  `--solve-cool-to` and `--long-solve-cool-to` make it wait for the GPU to
  cool before a solve; `--thermal-not-run` records the configurations of a
  size as not run on this GPU for a thermal reason.
- **CPU baselines**, after the GPU work, for sizes up to 1024 members and
  over the whole batch: the `cpu` backend at the same precision and
  tolerances and, at FP64, SciPy Radau with the analytic Jacobian at the
  loosest tolerance of a sweep whose error is no larger than omnitool's.

The two runs below were made with these commands and `--force` added, from
the repository root: the results directories of an earlier run of that day
existed and were replaced. A manifest now records the command line of its
run (`command_line`: the arguments as given and every option after
parsing). The two manifests of 2026-12-15 predate that record: the commands
shown are from the notes kept with the logs of those runs (neither is in
the repository), and apart from `--force` every option shown can be read
back from the manifests: the three cooling parameters under `limits`, the
affinity under `environment.cpu_affinity.requested`, and the thermal note
as the `reason` of the configurations not run. As
written, a command starts a full GPU run of several minutes and writes to
`results/<UTC date>-rodas5p-<precision>/`; it stops at once with
`... exists; pass --force to overwrite or --out for another directory` when
that directory is already there. The commands are the same in any shell; on
the workstation the terminal is Windows PowerShell. A run prints every
temperature reading and one line per configuration, and ends with
`wrote ...manifest.json`. Do not start one while anything else uses the
GPU, and on this workstation do not run FP64 without the options below: the
bare command launches the 262144-member FP64 configurations.

```powershell
uv run --no-sync python benchmarks/bench_rodas5p.py --precision fp32 --solve-cool-to 65 --long-solve-cool-to 55 --long-solve-s 1.0 --cpu-affinity 0xffff
```

```powershell
uv run --no-sync python benchmarks/bench_rodas5p.py --precision fp64 --solve-cool-to 65 --long-solve-cool-to 55 --long-solve-s 1.0 --cpu-affinity 0xffff --thermal-not-run 262144 --thermal-note "Not run by ruling of the spec owner on 2026-12-14, for a thermal reason: the limit of this workstation is 80 C. In a trial on this GPU (FP64, clip, cycled, chunks of 32768 members, every solve started after the GPU had cooled) one chunk heated it by 7 to 8 C in 0.58 to 0.64 s, and a solve of half the batch, 4 chunks and 1.62 s of kernel time, from 50 C to 72 C; a whole solve, about 2.9 s, is predicted at about 90 C from 50 C. An earlier run of this configuration with its solves back to back read 87 C. The figure for this size is left to the H100 runs."
```

## Results: Rodas5P on problem D, RTX 4090, 2026-12-15

**These are development measurements on the display GPU of the workstation.
No number of this section leaves the repository before the H100 runs on
Newton exist** (spec §10).

Verification before these runs (spec §8, §10): the whole `cuda` suite,
T10–T24 with Phase 0's tests, passed on this GPU at commit `09efec7` (484
passed in one process, `docs/handoff/02-phase1-step6-handoff.md`). The
commit benchmarked, `ee43a4d`, changes no kernel and not the Rodas5P device
path; its message records T22, the group-sum kernel tests and T16 on
`cuda`. The whole `cuda` suite passed again at `ee43a4d` on 2026-12-15 (484
passed in one process), after these runs and before they were committed.
Each run gates itself by T14 on `cuda`, as described above.

Workstation: Windows 11, i9-13900K, RTX 4090 24 GB, driver 610.88 (CUDA
13.3), CuPy 14.2.0, NVRTC 13.1, `sm_89`. NVRTC options
`-ftz=false -prec-div=true -prec-sqrt=true -fmad=true` (no fast-math, FMA
contraction allowed). Commit `ee43a4d` with no tracked file changed; the
script was not yet committed when it ran and is identified by
`script_sha256` in the manifests. Manifests:
[`results/2026-12-15-rodas5p-fp64/manifest.json`](results/2026-12-15-rodas5p-fp64/manifest.json)
and
[`results/2026-12-15-rodas5p-fp32/manifest.json`](results/2026-12-15-rodas5p-fp32/manifest.json).

Both manifests were made by the script as it was committed in `d3c742f`:
its sha256 (`6cda2c2e5c38f40f…`) is their `script_sha256`. The script has
since changed in what it records and documents, not in what it launches or
times, so the file in the tree no longer has that hash. The two manifests
are `schema` 1; the script now writes `schema` 2, which adds `command_line`,
gives `gpu_temperature_c.waited_s_total` as the sum of the waits before a
solve and the waits before a configuration, writes no number that is not
finite, and drops `gpu_work.other_python_processes_found`. Read the two
manifests accordingly: their `waited_s_total` counts only the waits before
a solve, and it is complete, because neither run waited before a
configuration (the FP64 run waited once, 5 s before a solve; the FP32 run
never); neither holds a number that is not finite; and their
`other_python_processes_found` is a constant, not a measurement (the script
exits at the first check that finds another Python process on the device,
so a run that finished found none).

Tolerances are the first T14 pair of problem D at each precision:
`(rtol, atol) = (1e-7, 1e-9)` at FP64 and `(1e-4, 1e-6)` at FP32. Kernel
times are medians of five timed solves, with the smallest and largest in
brackets. The launch limit was 0.75 s, for the doubling rule and as the stop
line. The script waited for 65 C before every solve and for 55 C before a
solve predicted to keep the GPU busy for more than a second.

Achieved accuracy of the gate, the same in every configuration of a
precision and save mode (results do not depend on the member count, the
order, `chunk_size` or `max_launch_steps`): at FP64 57.6 units of the 200
allowed in `"clip"` mode (largest error 6.8e-8) and 58.4 in `"dense"` mode
(6.9e-8); at FP32 5.19 units (9.0e-6) and 5.02 units (8.7e-6). One unit is
`rtol * ymax + atol`.

### FP64

`max_launch_steps` was 512 in every configuration, above the 404 attempts
of the slowest member, and `chunk_size` reached the whole batch: every
solve is one launch.

| members | save mode | order | `chunk_size` | kernel (ms) | total (ms) | longest launch (ms) | lanes |
|--------:|:---------:|:-----:|-------------:|:------------|-----------:|--------------------:|------:|
|    1024 | clip  | cycled |   1024 | 121.3 [120.6, 121.8] | 122.9 | 122.2 | 0.447 |
|    1024 | clip  | sorted |   1024 | 114.4 [113.4, 115.6] | 116.3 | 115.6 | 0.949 |
|    1024 | dense | cycled |   1024 | 115.5 [115.3, 115.8] | 117.2 | 116.2 | 0.397 |
|    1024 | dense | sorted |   1024 | 110.7 [109.4, 113.1] | 112.6 | 113.1 | 0.939 |
|   16384 | clip  | cycled |  16384 | 139.6 [138.1, 145.3] | 146.9 | 145.3 | 0.447 |
|   16384 | clip  | sorted |  16384 | 118.9 [117.5, 119.3] | 126.2 | 119.3 | 0.997 |
|   16384 | dense | cycled |  16384 | 132.6 [131.7, 334.7] | 139.7 | 334.7 | 0.396 |
|   16384 | dense | sorted |  16384 | 113.0 [112.3, 113.2] | 120.1 | 113.2 | 0.996 |
|  262144 | both  | both   | not run | not run on this GPU: thermal | | | |

"Longest launch" is over every device solve of the configuration, its
calibration, probes, gate and warm-up included. "Lanes" is
`lane_utilisation`. The totals of `n_lu` are 185,072 (`"clip"`) and 155,179
(`"dense"`) for 1024 members and 2,959,088 and 2,480,683 for 16384;
`n_solve` is eight times that.

**The 262144-member FP64 configurations were not run on this GPU**, by the
spec owner's ruling, because a whole solve of that size cannot stay under
the workstation's 80 C limit. The readings behind the ruling: a first run
that made the six solves of one such configuration back to back (about
17.5 s of kernel time with the probes) read 87 C. In a trial with
32768-member chunks, each solve started from a cooled GPU, one chunk heated
it by 7 to 8 C in 0.58 to 0.64 s, and a solve of half the batch (four
chunks, 1.62 s of kernel time) from 50 C to 72 C; the whole solve, about
2.9 s, is predicted at about 90 C from 50 C. The figure for this size is
left to the H100 runs.

### FP32

`max_launch_steps` was between 256 and 2048 (the 16-attempt calibration
launch took 1.3 to 7.9 ms), always above the 55 attempts of the slowest
member, and `chunk_size` reached the whole batch: every solve is one launch.

| members | save mode | order | `chunk_size` | kernel (ms) | total (ms) | longest launch (ms) | lanes |
|--------:|:---------:|:-----:|-------------:|:------------|-----------:|--------------------:|------:|
|    1024 | clip  | cycled |   1024 | 4.36 [4.35, 4.41] |   6.04 |   4.9 | 0.796 |
|    1024 | clip  | sorted |   1024 | 4.04 [4.01, 4.77] |   5.71 |   4.8 | 0.994 |
|    1024 | dense | cycled |   1024 | 2.42 [2.41, 2.42] |   4.03 |   2.5 | 0.465 |
|    1024 | dense | sorted |   1024 | 8.05 [7.09, 8.70] |   9.60 |   8.7 | 0.984 |
|   16384 | clip  | cycled |  16384 | 17.2 [16.7, 18.9] |  22.4  |  18.9 | 0.796 |
|   16384 | clip  | sorted |  16384 | 17.0 [15.8, 17.3] |  23.1  |  17.3 | 1.000 |
|   16384 | dense | cycled |  16384 | 10.4 [8.3, 13.3]  |  15.6  |  13.3 | 0.464 |
|   16384 | dense | sorted |  16384 |  9.3 [7.6, 11.0]  |  14.8  |  11.0 | 0.999 |
|  262144 | clip  | cycled | 262144 | 78.9 [78.7, 80.2] | 139.4  | 199.7 | 0.796 |
|  262144 | clip  | sorted | 262144 | 75.3 [74.8, 79.3] | 147.2  | 130.0 | 1.000 |
|  262144 | dense | cycled | 262144 | 47.2 [46.1, 49.4] | 107.2  | 204.1 | 0.464 |
|  262144 | dense | sorted | 262144 | 46.8 [18.2, 48.6] | 121.7  |  48.6 | 1.000 |

The longest launches of three of the 262144-member configurations are
chunk-size probes of the whole batch; that of `"dense"` sorted is a timed
solve.

### CPU baselines and ratios (1024 members only)

Both baselines ran over the whole 1024-member batch, single-threaded, with
the process pinned to the performance cores (`--cpu-affinity 0xffff`), one
timed run each. Larger sizes have no baseline, and nothing is extrapolated
to them.

| baseline | precision | save mode | wall (s) | achieved accuracy (units of 200) |
|:---------|:---------:|:---------:|---------:|:---------------------------------|
| `cpu` backend, same tolerances | FP64 | clip  | 37.28 | 57.6, as `cuda` |
| `cpu` backend, same tolerances | FP64 | dense | 33.01 | 58.4, as `cuda` |
| SciPy Radau, `(1e-7, 1e-9)`    | FP64 | its dense output | 46.80 | 33.1 |
| `cpu` backend, same tolerances | FP32 | clip  |  9.80 | 5.19, as `cuda` |
| `cpu` backend, same tolerances | FP32 | dense |  4.92 | 5.02, as `cuda` |

Matched accuracy. The `cpu` backend runs the same method at the same
tolerances and reaches the same error as `cuda` to the digits shown. For
SciPy Radau `(1e-7, 1e-9)` is the loosest tolerance of a half-decade sweep
(with `atol = rtol / 100`) whose worst error over the five shifts, 33.1
units, is no larger than omnitool's 57.6 (`"clip"`) and 58.4 (`"dense"`);
the next looser one, `(3e-7, 3e-9)`, gives 75.2.

| precision | save mode | order | `cuda` kernel (ms) | `cpu` backend / kernel | `cpu` backend / total | SciPy Radau / kernel | SciPy Radau / total |
|:---------:|:---------:|:-----:|-------------------:|-----------------------:|----------------------:|---------------------:|--------------------:|
| FP64 | clip  | cycled | 121.3 |  307 |  303 | 386 | 381 |
| FP64 | clip  | sorted | 114.4 |  326 |  321 | 409 | 402 |
| FP64 | dense | cycled | 115.5 |  286 |  282 | 405 | 399 |
| FP64 | dense | sorted | 110.7 |  298 |  293 | 423 | 416 |
| FP32 | clip  | cycled |  4.36 | 2249 | 1623 | n/a | n/a |
| FP32 | clip  | sorted |  4.04 | 2426 | 1716 | n/a | n/a |
| FP32 | dense | cycled |  2.42 | 2032 | 1221 | n/a | n/a |
| FP32 | dense | sorted |  8.05 |  611 |  512 | n/a | n/a |

Each ratio is a CPU wall time over a `cuda` time for the same 1024 members,
with the accuracies of the table above. Recorded as information, with no
ratio: matched shift by shift instead of on the worst shift, SciPy Radau
needs `(3e-8, 3e-10)` and 84.5 s against `"clip"` mode, and
`(3e-9, 3e-11)` and 211.9 s against `"dense"` mode.

Compile time: the manifests' `compile_s`, the first build of the kernel
module in the process, is 0.04 s at both precisions. That is not a cold
compile: this source had been built in earlier runs, and NVRTC answers a
source it has compiled before in tens of milliseconds. No cold compile has
a manifest. The first build of this source, in a development run of the
script, took 4.6 s at FP32 and 4.8 s at FP64; the step 6 hand-over
(`docs/handoff/02-phase1-step6-handoff.md`) gives about 8 s for the
15-state module. Device memory: `nvidia-smi`'s reading for the whole device,
other applications included, rose by at most 1203 MiB over the level before
the run at FP64 and by 527 MiB at FP32; the process's part of that is its
CUDA context, the driver's thread-local reservation and a few megabytes of
arrays. Highest GPU temperature reading: 68 C in the FP64 run, 55 C in the
FP32 run.

## Caveats for the Rodas5P results

- **These are not production numbers.** The 4090 is the development GPU,
  drives the display and is FP64-weak; published benchmarks come from the
  H100 on Newton (AGENTS.md), and until those runs exist nothing here is
  quoted outside the repository.
- **The CPU baselines are serial Python, not compiled solvers.** The `cpu`
  backend is the NumPy reference, one member at a time; the Radau baseline
  is SciPy's Python implementation with Python callbacks for the right-hand
  side and the Jacobian, one `solve_ivp` call per member, its outputs on the
  save grid taken from its dense output. Each uses one of the 32 hardware
  threads of the CPU. The ratios are therefore upper bounds on any speedup
  against compiled, multi-threaded CPU code, and say nothing yet about the
  competitors of AGENTS.md (cubie, modax), which are a separate step.
- **The baselines need the performance cores, and the pinning decides the
  ratios.** Single-threaded Python runs 2.6 times slower on the efficiency
  cores of the i9-13900K (the same 50-member solve, pinned to either kind
  of core: 4.7 s against 1.8 s). In a run of that night without the pinning
  Windows moved the process there and the baselines took 101.9 s and
  130.4 s where the manifest has 37.3 s and 46.8 s; that run was replaced
  and has no manifest. The manifests record the affinity and a speed check
  before and after the baselines (steady in both).
- **Kernel time is set by the slowest member at these sizes.** One thread
  per member, and a launch lasts as long as its slowest lane: 404 attempts
  of about 0.30 ms at FP64, so 121 ms for 1024 members and 140 ms for 16384.
  Sorting by shift raises `lane_utilisation` from 0.40 to 0.45 to 0.94 or
  more and shortens the FP64 launch by 4 to 15 %, no more, because the
  slowest members still decide it. **These manifests do not show a gain
  from sorting where one would expect it either:** at FP32 with 262144
  members the medians are 78.9 against 75.3 ms (`"clip"`) and 47.2 against
  46.8 ms (`"dense"`), although `lane_utilisation` goes from 0.80 and 0.46
  to 1.00. Two of the five `"dense"` sorted solves took 18.2 and 18.3 ms and
  three took 46.8 to 48.6 ms, so the state of the GPU, not the order, set
  that median (see the caveat on idle launches below).
- **`max_launch_steps` and `chunk_size` never bound anything here.** The
  budget is above the largest attempt count and every batch that ran fits
  one chunk under 0.75 s, so each solve is one launch. These manifests say
  nothing about the cost of bounded launches or of chunking; the only
  configurations that would have needed chunks are the ones not run.
- **FP32 and FP64 rows are not comparable to each other.** The FP32
  tolerances are looser: the members take 41 to 55 attempts in `"clip"`
  mode at FP32 against 43 to 404 at FP64.
- **A launch after an idle GPU is slower, and the FP32 times show it.** The
  idle GPU drops to its lowest power state and takes a few tenths of a
  second of load to clock up. In the thermal trial the first launch after a
  15 s wait took 0.642 s and the three behind it 0.326 s each; in the FP64
  manifest the one timed solve that waited 5 s for the GPU to cool took
  335 ms where the other four took 131.7 to 133.4 ms (the median is not
  affected). FP32 launches last milliseconds and are timed in whichever
  state the GPU is in: the 16384-member `"clip"` cycled configuration
  measured 5.0 and 5.2 ms in two earlier runs of the script that night and
  20.3 and 17.2 ms in the last two, of which the last is the manifest's;
  the 1024-member `"dense"` sorted configuration, 8.05 ms here, measured
  2.3 ms in two of them (those runs were replaced and have no manifest).
  The largest size shows it inside the manifest: the five timed
  `"dense"` sorted solves of 262144 members took 46.8, 47.3, 48.6, 18.2 and
  18.3 ms, and the whole-batch probes of the two cycled configurations took
  199.7 and 204.1 ms where their timed solves took 78.9 and 47.2 ms. Read
  every FP32 kernel time and ratio as good to a factor of three or four, no
  better.
- **Host work is about half of the FP32 total at the largest size.** At
  262144 members the kernel is 78.9 of 139.4 ms (`"clip"` cycled), 75.3 of
  147.2 ms (`"clip"` sorted), 47.2 of 107.2 ms and 46.8 of 121.7 ms (the two
  `"dense"` rows): host work is 43 to 62 % of the `solve_batch` call. It is
  uploads, downloads and host transposes, which the script does not
  separate.
- **Accuracy.** Problem D's bound is 200 units, not 10, for the reason of
  spec §3.7: an L-stable method damps a weakly damped oscillation that the
  exact solution keeps, and nothing flags it. The 57.6 units at FP64 are
  that effect on the shift 0.4 member; SciPy Radau shows it too (33.1 units
  at the same tolerance). The reference is SciPy Radau at
  `rtol = 1e-13, atol = 1e-16` restarted at every save time.
- **Temperature and the missing size.** In the thermal trial this GPU, whose
  fans `nvidia-smi` showed at 0 % at idle, heated by about 14 C per second
  under full load (7 C after 0.58 s, 22 C after 1.62 s). That is why the
  script reads the temperature around every solve, why the 262144-member
  FP64 configurations are recorded as not run, and why the largest FP64
  figure of this table is 16384 members. The trial and the run that read
  87 C have no manifest; their readings are in the FP64 manifest only as
  the text of its thermal note.

The `spike/` directory holds the throwaway spikes of ADR 0004
(`nvrtc_spike.py`) and ADR 0008 (`lu_spike.py`, with its measurements in
`lu_spike_rtx4090.json`). They are design measurements, not benchmarks.
