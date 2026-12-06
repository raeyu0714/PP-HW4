# GPU4 HW4-a Stage 3 — bounded validation

## Scope and reproducibility

Tested source: main `f7459720b8f9f0153df44ca7dbf4a6aba8b4e939`, compiled unchanged with the course driver/header and Makefile, CUDA 13.3, `-O3 -std=c++17 -arch=sm_120`, RTX 5090. No GPU algorithm or dispatch threshold was changed. The `-DKERNEL_PROFILE` executable was built separately, and its timings are **not** release performance data. Compiler output, source/binary hashes, NCU/Nsys versions, GPU environment and clock telemetry are retained. The official course files and testcases were not redistributed. Slurm allocations each had a five-minute limit; batches held the shared NVIDIA lock. No unbounded search was performed.

## Integrated public suite

First invocation of `auto3`: **31 AC, 1 TLE, 0 WA/RE; all 32 pass the driver's correctness checks.** `a08` was TLE at 56.986 ms against a 55 ms limit. Auto2 Stage 2 had 12 AC, 20 TLE; Stage 1 auto had 8 AC, 24 TLE. These first-run counts are not repeat-stable guarantees: a08 auto3 additional runs were 64.481/64.548/64.297 ms, all TLE; some other modes changed AC/TLE between trials. `measurements/summary.csv` contains all shape, dtype, tol, max error, runtime, limit, verdict and actual trace paths. Stage1/2 outputs remain in their committed result directories; timings from separate allocations can vary with GPU clock and contention. Trace was collected separately, with trial 2–4 paths associated with the trial-1 trace, not independently re-traced. `a22 auto3` used FP64 fallback, and this is not evidence that a V3 target kernel executed.

## Ablations

The 71 initially correct and faster case/mode pairs received three independent additional invocations (213 repeat logs). Every repeat produced AC or TLE; no repeat had WA. The median below is the median of those three driver medians, not a single call. Repeats stop on a bad/unknown result. The first run selects candidates, so these numbers should not be read as unbiased benchmark comparisons.

- `a03`: v2_native32 first 20.972 ms TLE; v3 scalar 18.888, ldmatrix 18.873 TLE, vector 7.268, swizzle 5.701, async 5.791 ms AC. Repeated swizzle median **5.679 ms**, async **5.789 ms**, all AC. Paths were traced explicitly. Comparing V2 with V3 also changes packing and epilogue, not only MMA.
- `a01`: v2_native32 6.593 ms TLE; swizzle repeat median **1.549 ms** AC. `a26`: v2_native32 6.573 ms TLE; async repeat median **2.696 ms** AC. Odd-K result uses this implementation's guarded edges; correctness is established only for the public inputs observed.
- `a05`: v2_scaled32 first 26.837 ms; v3_scaled_async repeat median **16.244 ms** (individual 16.109, 16.244, 21.369), numerical pass. `a07` v3_scaled and async were both AC first run. For `a08`, forced scaled and TF32 both selected `v3_fallback_fp64`; they are not valid measurements of either target backend. The phase block file records these as expected rejected conversions/fallbacks, not a reason to discard other stages.
- `a09/a11`: v3 FP32 4x4 and v3 mixed3 were first-run AC, v2_fp32 and v2_mixed3_full TLE. Repeated v3_mixed3 `a09` was 51.907/52.814/89.353 ms (AC/AC/TLE); `a11` 81.534/35.427/66.915 ms (TLE/AC/AC). Full-K accumulation and numerical accuracy differ from segmented V2 mixed3, so compare to mixed3_full. These variations prevent a claim that all runs beat the deadline.
- Integer first run, `a16`: reg 9.249 ms TLE; v2_int7 14.694 ms TLE; v3_int7 4.266, v3_int8 3.861, v3_adaptive_int 5.363 ms AC. Adaptive selected 8 digits. `a13` selected 7; `a17` selected 8. `a13 v2_int7` 49.506 ms TLE vs v3_int7 first 29.929 ms AC; `a17 v2_int7` 363.338 ms TLE vs v3_int7 first 200.170 ms AC. Three v3_int7 repeats: a13 24.669/29.065/41.297 ms (AC/AC/TLE), a17 182.000/183.907/204.900 ms (all AC). `a16 v3_int8` repeats included one TLE (8.777 ms). All numerical error values and actual digits are in logs/CSV.

## Profiling and phase diagnostics

NCU release builds: scalar, ldmatrix, vector, swizzle, async a03; int7 a16; scaled async a05. Raw `.ncu-repz`, detailed CSV, additional metrics, Nsys `.nsys-rep`/kernel summaries and error logs are in `profiling/`. Initial int7 NCU filter `integer` matched no kernel; retained as failed evidence; a second capture using `ptx_tiles` succeeded. NCU replay changes timing/workspace and is not judge time.

For a03 selected kernel: scalar tensor active 12.20%, ldmatrix 12.23%, swizzle 46.07%, async 45.72%. Long-scoreboard sampled stall 14.16%, 15.56%, 57.52%, 47.59% respectively; short-scoreboard 1.92%, 3.92%, 11.74%, 2.46%. These are NCU sampled metrics, not additive fractions of end-to-end time. Achieved occupancy was ldmatrix 82.13%, swizzle 82.34%, async 82.49%; int7 24.72%. NCU reported zero local/shared spill requests in the base captures; inspect CSV for registers and detailed metrics.

Shared bank-conflict counters normalized by same-capture shared LSU wavefronts (conflicts / shared wavefronts, not the percentage of instructions nor an end-to-end time share): a03 scalar LD 75.00%, ST 76.16%; ldmatrix LD 75.00%, ST 76.15%; swizzle LD 0.121%, ST 15.03%; async LD 0.118%, ST N/A because the shared-store LSU-wavefront denominator was zero. NCU counter scopes and async paths differ; do not compare a zero-denominator store ratio or infer that conflicts alone caused the speedup.

Nsight Systems, across warmup plus timed driver calls: a16 adaptive int `pack_vectors` average **0.467 ms** per launch (8 launches), `digit_norms` **0.138 ms** (8), and `ptx_tiles` **2.242 ms** (4). These are kernel averages, not an end-to-end decomposition and exclude host allocation/synchronization. a05 scaled async `pack_vectors` averaged 1.301 ms (8), `ptx_tiles` 11.587 ms (4). Driver reference/check kernels are also in the trace and must not be attributed to GEMM.

The separate profile binary's swizzle `PP_PHASE` output for 192 iterations includes stage 396798–425623, sync 3960–4109, frag 34538–53865, mma 58016–62252, output 2237–3309 sampled clock64 cycles across warmup/timed calls. These sampled-thread values include scheduling/compiler effects and are not additive wall time or hardware instruction latencies. Full raw log is `phase-a03-swizzle-diagnostic.log`.

## Remaining work / limitations

1. `a08` is the only first-pass auto3 TLE and remains TLE in all repeats; conversion guards reject scaled/TF32 on this input. Investigate precision-safe compute and guard/packing cost without weakening tolerance.
2. Timing variance and close deadlines produce AC/TLE instability for several mixed and integer paths. Improve measured stability and test independent irregular/transposed/batched/range inputs before changing default `auto`; these public results are not hidden-case proof.

`auto` and `auto2` baselines are Stage 1/2 recorded comparisons (and relevant V2 modes measured again in this phase), not fresh full 32-case reruns. No LMS submission or FlashAttention/HIP implementation was made. Follow course authorship/AI-use rules.
