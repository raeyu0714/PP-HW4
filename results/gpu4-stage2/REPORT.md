# HW4-a Stage 2 GPU4 evaluation

## Scope and evidence
Source base: main `781b048081cd8d79a8002419d1f5cea5f9fea348`. Built unchanged with course driver/header and Makefile, CUDA 13.3, `-O3 -std=c++17 -arch=sm_120`; RTX 5090. No kernel changes, dispatch-threshold changes, case-specific tuning, FlashAttention or HIP. Original course files and testcases remain on GPU4 and are not redistributed. `build.log`, `build-environment.txt`, `environment-gpu.txt`, and the retained stage1 baseline identify the environment and source; each allocation was limited to five minutes. `measurements/` contains raw timing/trace logs, sidecars, and per-mode CSV. Trace is separate from timed execution; trial 2–4 records do not each have a separate trace and are associated with trial 1's trace, not independently verified. An interrupted original a03 native64 timing produced a complete RESULT but no exit sidecar; it was preserved, not repeated. The original smoke trace is separate and not used for timing.

## auto2: complete public suite

All 32 cases yielded official results and actual dispatch traces: **12 AC, 20 TLE, 0 WA/RE**; all 32 satisfy the public driver's numerical checks, but only 12 satisfy the time limits. Stage1 auto at `3f1d534` had 8 AC, 24 TLE. These are first invocations, with the same GPU model/build flags but taken in different allocations; clocks and GPU conditions can vary. See `measurements/summary.csv` for each case's shape, dtype, tol, max error, runtime, limit, official verdict and trace. No result here establishes correctness on hidden inputs.

## Bounded ablations and repeat results

Each entry below is a median of three additional independent driver invocations; each driver itself reports median of three timed calls. These repeats were selected because the first invocation was numerically correct, faster than the same-case stage2 auto (or the Stage1 baseline if not run in stage2), and actually dispatched the intended non-fallback path. Individual repeat results, including time-limit regressions, are in the CSV; do not treat fallback as the named backend.

- `a03 native32`: 19.055 ms (three TLEs); initial same-stage auto 38.732 ms TLE. Native64 repeat median 27.985 ms. Both paths confirmed. `a01 native32` median 5.995 ms vs same-stage auto 10.631 ms, both TLE.
- `a05 scaled32`: median 37.335 ms, all three AC (initial 26.885 ms); same-stage auto 79.901 ms TLE. Large repeat variation matters. `a07 scaled32`: median 4.053 ms, all AC, vs auto 10.945 ms TLE. Some scaled64 repeats on a05/a07 regress across the limit; inspect individual results.
- `a09/a12/a11`: fp32, mixed3_full, mixed3, mixed4 actually ran; scaled32 fell back to FP64 on all three and is not a valid scaled32 result. All these recorded modes are numerically correct but TLE. Full-K mixed3 has larger max errors than segmented mixed3. `a08` scaled modes also fell back; fp32 and auto2 mixed3 remain TLE.
- Strict FP64 `a16`: int6 fell back to FP64, int7 first result AC at 7.541 ms, int8 first result TLE at 17.288 ms. `int7` repeats 7.607, 8.226, 8.333 ms: one AC and two TLE, so an isolated AC is not stable. `a13 int7` ran and was TLE; `a17 int7` and larger int6/int8 targeted tests were skipped under the documented small-first AC gate. Auto2 still executed all a13–a17 as required.
- `a24` long-K: split32 median 2.606 ms, all three AC, actual split=256. Stage1 skinny was 81.495 ms; same-stage split 98.443 ms, TLE. split64 and splitmixed were correct but TLE; splitmixed trace shows split=43. auto2 median 2.622 ms and AC in all three.

The 45 selected case/mode pairs have 135 additional runs. Some originally promising variants changed AC/TLE between invocations; correctness and latency should be interpreted per trial, not only from the first measurement. Paths for trial 1 with fallback are explicit in the CSV. The previously failed flock/argument attempt is in `pp-hw4-stage2-repeat-batch.log`; no repeat ran in that failed allocation.

## NCU / Nsight Systems

Five NCU base captures and five supplemental metric captures (native32/64 a03, scaled32 a05, int7 a16, split32 a24) are stored as `.ncu-repz`, CSV and logs under `profiling/`. NCU replay captures a selected kernel, not overall wall time, and can affect timing and workspace. Achieved occupancy was native32 82.14%, native64 24.67%, scaled32 74.25%, int7 39.87%, split32 93.89%. Local and shared memory spilling requests were reported as zero for these captures.

Tensor active (`sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`) was 11.30% / 7.31% for native32/64, 27.67% scaled32, 17.40% int7, 0% split32. Long-scoreboard stall sampled percentages were 70.31% / 73.25% for native32/64, 37.88% scaled32, 60.14% int7, 49.12% split32. NCU sampled stall percentages do not alone prove root cause. Raw shared-bank conflict counters are preserved in `*-metrics.csv`; e.g. native32 had 9,753,259 load and 718,494,579 store conflicts, native64 982,699 load and 350,175,960 store conflicts. Counts are not normalized by work, so not directly comparable as rates. Register counts and remaining details are in base CSVs.

Nsight Systems reports `a05 scaled32` 8 `pack_vectors` launches averaging 1.522 ms and 4 `float_tiles` launches averaging 23.762 ms across warmup plus timed calls; `a24 split32` 4 `simt_split_tiles` averaging 2.760 ms and 4 `split_reduce_kernel` averaging 0.0451 ms. These are profiled GPU-kernel averages over the whole captured driver (including warmup); they are not end-to-end times and should not be added to unprofiled medians. Refer to `*-nsys-kernels.csv` and `.nsys-rep`.

## Remaining bottlenecks

1. Native tensor kernels still have low Tensor Pipe active and high sampled long-scoreboard stalls, with native64 much lower occupancy than native32. Investigate memory staging, shared accesses and warp scheduling with normalized bank-conflict rates before changing tile sizes.
2. High-precision and irregular fallback/dispatch remains costly or inconsistent: scaled paths fall back on stricter examples; int7 has fragile latency margin; auto2 `a31` regresses from Stage1 1.268 ms to 7.219 ms. `a24` is substantially improved, but precision, batch, transpose and range robustness require independent tests before changing default `auto`.

No new LMS submission was made. This is the bounded second-stage experiment, not evidence that the full homework is finished.
