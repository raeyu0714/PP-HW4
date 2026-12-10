# R8 archived quantitative analysis

## Scope and finding

This report analyzes the archived R8 candidate identified by source revision `edbcfcff60480aeb0dec41e4ce6e9de17b1ca3d9` in `edbcfcf/`. No production kernel was changed. The evidence supports a promising **R8 TMA linear CRT path** on tested cases, but does not support an across-the-board R8 promotion: five of seven independent variant screens failed correctness; linear CRT and native linear passed. R8 regression has 32/32 AC.

## Quantitative overview

* Regression: 32/32 AC, exit 0, matched case IDs. Summed displayed R8 case times are 347.829 ms. This arithmetic sum is descriptive only, not a judge aggregate.
* Control comparison: R8 `r8_tma_linear` vs R6 `r6_x4`, same binary pair harness, matching inputs, three valid AC paired trials each on a14/a17/a20 (9 pairs total). Median R8/control speedups are in `engine_summary.csv`. Medians: case a14 44.758 vs 61.256 ms (1.368x); a17 44.868 vs 60.615 ms (1.351x); a20 22.683 vs 31.670 ms (1.396x). The pooled median of per-pair ratios is approximately 1.36x. These are targeted large fp64 cases, not the full suite.
* Unpaired historical R7 regression sum: 385.868 ms vs R8 347.829 ms (38.039 ms lower, about 9.86%). R7 and R8 regression recordings are separate runs and not paired; this must not be interpreted as a causal or official score improvement. Per-category arithmetic sums and case data are in `regression_categories.csv` and `regression_cases.csv`.
* On a17 (8192³ fp64, alpha=1, beta=0), R8 has q=46 and 14 moduli, slab_rows=512, 2 stages, unswizzled. Using **logical GEMM work** `2*M*N*K` / median end-to-end harness time 44.868 ms gives about 24.5 TOPS (decimal). This is an algorithmic-equivalent rate, not native FP64 or INT8 hardware throughput. It includes framework/path work represented by the end-to-end duration.

## Coverage and regression categories

The full archived regression spans a01–a32: low precision (bf16/fp16) and fp32/fp64, NN/NT/TN/TT orientations, square and rectangular dimensions, long/thin shapes, odd/non-aligned dimensions and leading dimensions, large-K, scalar, batched workloads and beta=1 cases. All 32 are AC. Exact shape/type/timing/error/limit/workspace are retained per case in `regression_cases.csv`; the original CSV remains the source of truth. Category sums are `bf16_fp16_mixed`, `fp32`, `fp64`; assignment follows input dtype and includes mixed output precision.

The R8 sum vs archived R7 sum by these categories is, respectively: mixed bf16/fp16 13.049 vs 12.933 ms; fp32 94.757 vs 132.289 ms; fp64 240.023 vs 240.646 ms. These are unpaired across runs, and case a16 also changed its observed workspace/path behavior (R7 reference path vs R8 CRT, see logs), so no like-for-like attribution is warranted.

## Independent variant screens and failed modes

Seven one-case experimental screens are present. Only `r8_tma_linear` on `crt-linear-nt` and `r8_native_linear` on `native-linear-nt` passed. The former measured 0.113 ms vs baseline 1.147 ms in this single tiny test (candidate trace exposes q=46, 14 moduli, slab 640); the latter 0.023 vs 0.022 ms (no advantage). These are screening signals, not repeatable broad benchmarks. The other five show explicit WA, not merely absent measurements: `r8_tma_sync` 0.2815 error (tol 1e-12); `r8_tma_sw64` 0.2593 (tol 1e-12); `r8_native_sw64` 0.2870 (tol 1e-2); `r8_scaled_seg256` 0.2778 (tol 1e-3); `r8_crt_medium` 0.2833 (tol 1e-5). Logs show candidate selected each named R8 path, so these are correctness failures, not just guard fallbacks. See `independent_screen.csv`.

`r8_scaled_full` is **untested**. Do not infer it from the failed `r8_scaled_seg256` screen. The independent stage is limited to one representative input per mode, not a matrix. The priority TMA linear large-case validation covers a13, a14, a16, a17, a20 (with paired engine repeats only a14/a17/a20); a13/a16 have screen/repeat evidence but no three-pair engine campaign. No archived evidence here establishes full R8 operation across every regression category/mode, sanitizer coverage, or complete suite per variant.

## Profiles and telemetry (a17 only)

NSYS and NCU reports exist for R6 x4 and R8 TMA linear on a17; captured kernel names match requested kernels. Each captured case has 4 NVTX calls (likely timed repeats plus setup/warmup; identity is not assumed), with 16 GEMM launches per call. Call-level timing, launch sums and interval unions are in `profile_call_telemetry.csv`. In the profiled four calls, R8 TMA kernel sums are ~36.9–39.5 ms/call vs R6 ~53.2 ms/call; packing/reduction remain broadly similar. Call 1 includes materially more host/API setup and a large host range than later calls, so compare steady calls with care. GPU-compute/transfer overlap is 0 in the correlated GPU memcpy spans; in-kernel TMA overlaps are not established by that measure.

One NCU replay row per kernel: R8 reports 493.14 Gbyte/s aggregate DRAM, 27.94% DRAM active, 46.72% SM/tensor throughput, 49.24% active warps, 56 registers/thread, 24.592 KiB static shared; R6 reports 385.46 Gbyte/s aggregate DRAM, 21.84%, 31.83%, 65.51%, 64 registers/thread, 24.576 KiB. NCU rates/utilization are instrumented, replayed single-kernel diagnostic values, not whole-program throughput; replay may perturb timing.

NSYS whole-trace stats include one 608–610 ms reference GEMM kernel dominating GPU duration and generator/validation work, unlike the library timing. Therefore these profiler totals are not the 44.9/60.6 ms benchmark timings and must not be used to calculate end-to-end speedup. Call NVTX summaries isolate PP calls but remain instrumented diagnostics. API synchronize durations and GPU spans are not identical scopes. Profile does not establish hardware peak utilization, causality, CPU output-write overlap, or full-program energy.

## q/moduli and TOPS convention

Trace selection evidence: a13 q44/14 moduli; a14/a17 q46/14; a20 q45/14; a16 q46/14. For a17 q46/14, 512 rows, swizzle 0, stages 2. The independent linear screen uses q46/14 with slab 640. Other rejected screens observed q46/14 sync, q48/14 sw64, q25 then q24/8 moduli medium, and native/scaled paths do not report CRT q/moduli. See path trace logs and stage-specific evidence.

TOPS above uses unpadded logical FP64 GEMM operations as numerator; CRT’s executed residue/integer operations, padding, moduli and launch overhead differ. No exact padded/executed TOPS was reconstructed because recorded telemetry does not fully bind actual tile/K padding work across all launches. Do not compare this logical TOPS to NCU tensor utilization/DRAM rates or hardware INT8 TOPS.

## Control, identity, caveats

The archived R8 build provenance binds candidate source ID `edbcfcff60480aeb0dec41e4ce6e9de17b1ca3d9` and candidate binary SHA-256 `caf9702ddb8b3741e0d11ea4e6e57625e737c95db8127bd054e6d9b83f69285c`; control R6 x4 is specified in the engine pair metadata. The 3-trial engine comparisons have same case checksum and `expected_path=true`, `guard_fallback=false`. Regression table has one accepted timing per case from its own run and is not the paired engine control.

Instrumentation caveats: NSYS captures NVTX calls and a whole test process, including reference/generation/validation; NCU uses replay on one launch and only yields one kernel row; those instruments are distinct from ordinary end-to-end timings. The NCU profile has no useful SASS integer instruction metrics in the exported selected fields, so no INT8 instruction TOPS is asserted. Telemetry counts selected intervals, not a complete causal decomposition.

## Files

* `regression_cases.csv` — 32 R8 rows with unpaired historical R7 comparator.
* `regression_categories.csv` — categorized arithmetic sums.
* `independent_screen.csv` — seven mode outcomes.
* `engine_pairs.csv`, `engine_summary.csv` — 9 paired trials and case summaries.
* `profile_ncu.csv` — captured metric row per variant.
* `profile_call_telemetry.csv` — 8 call rows from NSYS summaries.

## A1–A8 category totals and a17 replay comparison

`category_a1_a8.csv` gives all eight four-case totals for R7 and R8, measured in separate runs. R7 → R8 (ms): A1 **10.239→10.370**, A2 **80.976→44.381**, A3 **79.020→77.584**, A4 **91.969→91.029**, A5 **109.452→110.213**, A6 **10.632→10.671**, A7 **3.150→3.141**, A8 **0.430→0.440**. These changes are unpaired, not official score or proof of policy-specific cause. R8 keep does not enable TMA. R8 observed 347.829 ms is 175.329 ms above the 172.5 ms goal.

For a17, both modes use q=46 and 14 moduli. Summed engine-kernel mean from four Nsys-linked calls: X4 **53.242 ms**, TMA linear **38.209 ms**. Using `2*M*N*K*14 / engine-duration`, logical-equivalent residue rates are **289.1 vs 402.9 TOPS**; these are not whole-program rates or direct hardware counters. The instrumentation does not turn overlapping scopes into an additive critical path.

NCU captured a single launch on each mode. X4 → linear: 64→56 registers/thread; active warps 65.51→49.24%; eligible warps per scheduler per active cycle 0.1066→0.1624; long-scoreboard issue ratio 40.079→0.636; tensor-active cycles 31.885→47.333% (active-cycle metric). Both profiled executions report workspace WA 8404 > 4096 MiB, unlike ordinary AC. Long-scoreboard is a ratio, not a wall-time percentage. The exports lack a bank-conflict counter; no claim about conflict change is supported. Single-stage sync and double-stage SW64 cannot be compared: both failed independent correctness.

Exact compiled kernel SASS static sites (linear vs X4): UTMALDG.2D **4 vs 0**, LDGSTS **0 vs 30**, LDSM **8 vs 72**, IMMA **16 vs 144**, BAR.SYNC **3 vs 10**; zero reported local/stack bytes. These are compiler-dependent static sites with differing loops/unrolling, not dynamic instruction counts or proof of causal reduction. Selected disassembly, full compressed SASS and resource reports are in `sass-analysis/` and `edbcfcf/sass/`.

Five independent variants WA and were excluded. `r8_scaled_full` lacks its own independent case and was not run; therefore A2/A3 TMA packing/GEMM/reconstruction decomposition and full candidate-category coverage are unavailable. The remaining runner filters emitted 22 screen summaries; stability targeted a04/a13/a16, but profile `r6_native` a04 was not an R8 PROFILE entry so did not run. Runner outputs and sparse telemetry are archived. No Judge, main merge, kernel modification, or assumption that fallback passed.
