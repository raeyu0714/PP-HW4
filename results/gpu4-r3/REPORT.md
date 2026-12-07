# HW4 R3 archived evidence analysis

## Executive summary

- Archived candidate: source `261a1dfd275377d380b52439489afa864f08dbfd`; baseline source `8a8da77959d36420bafc36c6eb4bc2f61d580eb9`. Both build logs show the same CUDA 13.3 `nvcc -O3 -std=c++17 -arch=sm_120` command. The archived binary hashes are recorded in stage provenance; this is an analysis of those records, not a new build or GPU run.
- The strongest supported results are isolated, case-specific: `r3_crt_safe` a17 is repeat-confirmed at ~0.715x baseline; `r3_crt` a13 is only a small ~4.7% gain; and the `r3_keep` screens are favorable on nine cases, but their independent cases are only ordinary AC, not repeats. They do not establish an overall submission speedup.
- Regression: 32/32 AC, but summed candidate time is 595.165 ms vs baseline 581.992 ms (+2.263%; ratio 1.0226). This is one archived paired suite, not an official score or robust repeated aggregate.
- CRT paths are guarded as intended for most unsupported/unsafe inputs: the independent stage saw two real fallback runs and two malformed/invalid capture pairs. No evidence supports treating those malformed records as correctness passes or errors. `r3_crt_sync` a14 also falls back to R1; No race was established by this fallback; an independent initial static concern was reviewed and the loop does have an end-of-iteration `__syncthreads()`, so that specific allegation is unsupported.
- All six requested stages are present. Profiling coverage is narrower: CRT-profile has only a09; failed-profile contains NCU/NSYS pairs for a08, a14, a17, a20. Those are profiled diagnostics, not representative end-to-end timings. NCU replay greatly inflates run time and can exceed workspace caps.

## Evidence and method

Examined the archived stage manifests, provenance, pair logs, summaries, stage profile status, NSYS CSV exports, NCU metric exports, build evidence and `crt_cpu.json`. Stage roots are `micro`, `screen`, `independent`, `failed-profile`, `crt-profile`, and `regression`. The paired benchmark summaries provide the most direct timing and correctness evidence; traces establish the selected path and CRT parameters. NSYS event sums describe profiled GPU kernels/calls; do not compare them directly to normal-run total medians. NCU numbers are replayed single-kernel diagnostics.

The job used RTX 5090 (SM 120, 170 SMs) for micro. The build settings were the same per captured build commands. Provenance ties the candidate source identity and binary SHA-256 to stage launches, but current source/binary historical integrity beyond those archived hashes was not independently reconstructed. No source or GPU jobs were changed/launched for this analysis.

## Stage-by-stage findings

### 1. Micro

Five micro variants (`kind=0..4`) each have successful archived build and run statuses. Each reports AC for all chain counts 1, 4 and 8, with 1,360 blocks and 2,048 iterations, on an RTX 5090. Median milliseconds and reported tera-ops:

| kind | chains=1 | chains=4 | chains=8 |
|---|---:|---:|---:|
| 0 | 0.365760 ms / 249.5299 | 1.444128 / 252.7977 | 2.884384 / 253.1371 |
| 1 | 0.369792 / 246.8092 | 1.453120 / 251.2334 | 2.915904 / 250.4007 |
| 2 | 0.192416 / 948.6535 | 0.729984 / 1000.2198 | 1.450560 / 1006.7070 |
| 3 | 0.367456 / 496.7564 | 1.445792 / 505.0135 | 2.884832 / 506.1955 |
| 4 | 0.370496 / 123.1701 | 1.458624 / 125.1427 | 2.912672 / 125.3393 |

Throughput unit is the log's `tera_ops`. Kind 2 is the clear microbenchmark winner (about 4x kind 0, depending on chains); kind 3 reports about 2x kind 0; kind 4 about half. These are isolated microkernel characteristics, not evidence that the full GEMM path uses/benefits from those variants. One archived run per kind; no independent repeat set is in the micro stage.

### 2. Screen

The summary contains 22 mode/case rows (some cases repeated across modes); selected path validation is crucial because several mode/case logs are `failed_or_guard_fallback`.

- **CRT**: a09 and a11 execute successfully but are substantially slower (2.161x and 1.970x candidate/base); do not promote. a13 is 15.543 vs 16.242 ms (0.957x) and repeat 15.505 vs 16.271 ms (0.953x): small consistent ~4.7% gain, 320→736 MiB workspace. a14, a17, a20 requested `r3_crt` paths do not pass through the CRT path; they are marked failed/fallback. a13 evidence logs q=44, 14 moduli, 109-bit product, 1,152 row slabs, 264,241,152-byte scratch.
- **Safe CRT**: a13 is 16.362 vs 16.349 ms (no gain; 1.001x). a17 improves 148.228→105.898 ms (0.714x), with repeat 148.268→106.309 ms (0.717x). Both AC and within time/workspace limits; workspace rises from 1,088 to 2,368 MiB. This is the strongest robust positive CRT result, but only one case was repeated.
- **INT8**: a05–a08 are all failed/guard/fallback rows. They do not establish INT8-path speed/correctness in the screen stage.
- **Keep/packing**: nine cases all AC and tagged confirmed by screen+repeat. Ratios new/base and timing pairs (ms): a13 14.980/25.878, repeat 15.098/16.402 (first pair is a clock/outlier-sized discrepancy; repeat is the better estimate); a15 22.281/23.655, repeat 22.241/23.633; a16 2.941/3.053, repeat 2.958/3.070; a18 14.861/16.248, repeat 14.879/16.217; a19 14.728/16.162, repeat 14.738/16.199; a28 0.057/0.625, repeat 0.057/0.617 (large fractional speedup at tiny absolute runtime); a29 0.085/0.097, repeat 0.084/0.098; a30 0.071/0.078, repeat 0.070/0.078; a32 0.153/0.163, repeat 0.153/0.162. Most improvements are modest (roughly 6–10%) except a28; a13 first screen is an outlier compared to its repeat. Screens are selected cases, not a complete benchmark distribution.

### 3. Independent cases

Six adversarial/independent cases:

- `keep-split`: expected `r2_direct_split`, correct path observed, AC, 0.306→0.028 ms (reported ratio 0.0915). Single sample; dramatic gain but no repeat.
- `keep-batch`: expected `r2_batch_vector`, AC, 0.015→0.017 ms (1.133x, slightly slower). Single sample.
- `crt-odd-nt`: candidate returns AC via `r1_int_stream_p7` and is explicitly flagged `guard_fallback`; expected accelerated path absent. Not a CRT correctness test.
- `crt-fp32`: candidate returns AC via `r1_simt128`, `guard_fallback=true`; the pair was not valid for the required candidate path. Not CRT execution.
- `crt-wide-tn`: both driver invocations returned IE: beta=0 requires distC=none but the generated case uses a non-none distC; cannot infer numerical correctness or performance.
- `int8-nt`: both driver invocations returned IE: beta=0 requires distC=none but the generated case uses a non-none distC; cannot infer numerical correctness or performance.

Thus independent evidence demonstrates the fallback guards for two CRT-shaped inputs and supports two packing/keep path results. It does not validate accelerated CRT for odd-N/TN or the independent FP32 input. “Invalid/missing result” is a harness-coverage failure, not a fabricated failure verdict.

### 4. Failed-profile / R1 vs R2 NCU and NSYS comparisons

The profile status lists complete NSYS and NCU captures for a08 integration vs `r2_a2`, a14 integration vs `r2_a4`, a17 integration vs `r2_a5`, and a20 integration vs `r2_a5`. Each NCU capture selected a kernel; profile logs show replay passes (23–24) and enormous first-run instrumentation times. NCU replay runs exceed workspace for a14/a17 (about 6,292 MiB) and a20 (4,244 MiB) and are not correctness or normal timing results. The intended integration-mode capture is often on R1 fallback, and the R2 profile selects the actual R2 kernel; label from observed kernel, not nominal target.

NSYS per-call medians across the four calls, with values in milliseconds (kernel-span, packing kernel sum, GEMM kernel sum):

| case / archived path | calls | GPU span | pack sum | GEMM sum | take-away |
|---|---:|---:|---:|---:|---|
| a08 R1 `rectangular_tiles` integration | 4 | 16.10 | 5.233 | 10.724 | 4 pack kernels + GEMM; CPU alloc/free sum ~8.34 ms/call, 4 copies, 2 syncs |
| a08 R2 `rectangular_tiles` (`r2_a2`) | 4 | 13.58 | 2.633 | 10.903 | 2 pack kernels + GEMM; pack drops ~49.7%, call GPU span drops ~15.7%; CPU alloc/free still ~8.06 ms, 2 copies, 1 sync |
| a14 `compact_warp8` integration (R1 fallback) | 4 | 144.52 | 15.084 | 127.34 | 2 packing kernels + GEMM |
| a14 R2 `compact_async8` (`r2_a4`) | 4 | 239.77 | 15.063 | 222.85 | packing essentially unchanged, GEMM +~75%, span +~66%; profiled path is much slower |
| a17 `compact_warp8` integration (R1 fallback) | 4 | 144.50 | 15.015 | 127.56 | same shape as a14 R1 |
| a17 R2 `compact_async8` (`r2_a5`) | 4 | 239.80 | 15.084 | 222.25 | same profile slowdown pattern |
| a20 `compact_warp8` integration (R1 fallback) | 4 | 55.69 | 11.400 | 42.77 | 2 pack kernels + GEMM |
| a20 R2 `compact_async8` (`r2_a5`) | 4 | 63.56 | 11.413 | 48.49 | pack similar; GEMM/span higher by ~13%/~14% |

Note: profile call GPU span, packing and GEMM sums are distinct; kernel sums may overlap or omit non-kernel and CPU work. This profiling table does not override normal timings: a14/a17/a20 standard screens invoke CRT or fallback/guard decisions; R2-mode profile captures use the kernel implemented by R2. The R1 integration files confirm the candidate dispatches R1 on these shapes in those runs. NCU gives the selected kernel's replayed `gpu__time_duration.sum` of a08 10.999 vs 10.847 ms, a14 128.379 vs 207.385 ms, a17 128.637 vs 210.863 ms, a20 44.733 vs 52.271 ms. This agrees directionally with NSYS's per-kernel GEMM result; it is not end-to-end latency.

Selected NCU diagnostic metrics for the captured kernel: `sm__throughput.avg.pct_of_peak_sustained_elapsed` is a08 72.67% vs 72.72%, a14 37.82% vs 22.78%, a17 37.74% vs 22.40%, a20 42.16% vs 35.47%. `sm__warps_active.avg.pct_of_peak_sustained_active` remains about 82.52% for a08 and 49.6–50.0% for a14/a17/a20. Interpret only as single-kernel, replay-scoped SM pipeline throughput and active-warp metrics. They are not whole-program utilization. NCU `launch__occupancy_cluster_gpu_pct` was zero in these exports; don't substitute it for occupancy. The exports lack usable DRAM throughput fields in the extracted rows. NCU capture can perturb the first timed iteration (a14 R1 first iteration 9.8 s; R2 14.6 s), so its end-to-end values are invalid for benchmarking.

### 5. CRT profile and q/moduli

Normal trace logs record four CRT dispatch markers (three timed iterations plus an extra trace marker) and actual per-call plan parameters:

| case | operation / tolerance | actual CRT plan | scratch/workspace | normal screen result |
|---|---|---|---:|---|
| a09 | 8192³ FP32, 1e-5 | q=21, 8 moduli, 1,024 slab rows | 256 MiB scratch / 1,344 MiB workspace | AC but 55.348 vs 25.607 ms, ~2.16x slower |
| a13 | 4096³ FP64, 1e-12 | q=44, 14 moduli, 1,152 slab rows | 264,241,152 bytes scratch / 736 MiB workspace | AC; ~0.953–0.957x baseline over screen/repeat |
| a17 safe | 8192³ FP64, 1e-12 | q=51, 16 moduli, 512 slab rows | 256 MiB scratch / 2,368 MiB workspace | AC; ~0.715x baseline on screen/repeat |
| a14 sync proposal | 8192³ FP64, 1e-12 | no CRT dispatch: R1 p8 fallback | 2,080 MiB reported workspace | AC fallback timing; not a CRT run |

CRT-profile stage status proves only a09 has completed NSYS+NCU. a14/a17 trace records are ordinary candidate traces that show fallback, not instrumented CRT profiles. a09 NSYS `call_summary.csv` gives 18 kernels/call: 8 residue GEMMs, 2 pack kernels, 8 reconstruction kernels. Four profiled candidate calls show pack sums 4.34 ms, GEMM sums 41.8–42.3 ms and reconstruction 2.60 ms each; GPU span ~48.8–49.4 ms. Profile timeline includes reference/checker work, so it is not the 55.3 ms benchmark median. `kernel_summary.csv` sums the four calls to 32 residue GEMMs (168.0 ms), 8 pack kernels (17.38 ms), 32 reconstructions (10.42 ms). NCU captured only `residue_gemm64`; replay duration ~5.67 ms for that one launch. Neither Nsight result alone describes a full program.

The separate CPU exact-arithmetic file reports 1,680 exact centered-CRT tests and constant-table pass, with a stated limitation: CPU arithmetic only; GPU floating-point/error tolerance, arbitrary exponents and performance unproven. At K=8192, examples: tolerance 1e-5 → q=21/8 moduli/63 product bits; 1e-12 → q=44/14 moduli/109 bits. At K=16384/65536 those q/moduli counts remain, while max int32 dot grows 256M/1.024B; q=11,14,21,41,44 use 5,6,8,13,14 moduli respectively. Guard acceptance depends on the operand-relative error sample and is not uniformly true. CPU tests are supporting parameter arithmetic only, not GPU correctness validation.

### 6. Regression

All 32 paired rows are AC. Recorded total baseline 581.992 ms; candidate 595.165 ms; candidate/base=1.022634, a +13.173 ms / +2.263% slowdown. Largest regressions include a03 2.108x (3.208→6.761 ms) and a14 1.108x (148.790→164.844 ms). Largest gains: a28 0.0955x (0.597→0.057 ms), a25 0.875x but only 8→7 microseconds (noise-sensitive), and a13/a18/a19 around 0.919–0.924x. The aggregate includes selected accelerated successes and misses/regressions. A single paired suite and rounded millisecond values are not enough to claim a stable performance delta, but the result is clear that the archived R3 suite is not faster in aggregate.

## Guard, correctness, and unresolved evidence

- Screen stage's failed rows are consistently categorized `failed_or_guard_fallback`; pair logs and traces show fallback paths for a14, a17, a20, and all four INT8 cases; a09 does execute CRT. A fallback can be correct while failing to exercise the requested optimization.
- `r3_crt_sync` a14 screen is AC on R1 `r1_int_stream_p8`, not CRT. The R3 trace subset shows a14 and a17 as fallback. This supports that the synchronous variant was guarded out; it does not test the sync CRT kernel. Source inspection confirms an end-of-iteration barrier; no specific missing-barrier defect is established.
- Independent pair data explicitly flags two guard fallbacks (crt-odd-nt and crt-fp32). Two other inputs have malformed pair records; exact logs should be repaired/rerun before drawing correctness conclusions. `valid=false` is not equivalent to a numerical mismatch.
- The regression suite's all-AC status is stronger broad correctness coverage than the selected case screens, but it doesn't specifically validate intended CRT/INT8 dispatch. It is not official judging.
- Workspace is a material constraint: a09 CRT 1,344 MiB; a13 736 MiB; a17 2,368 MiB, all under the 4,096 MiB limit in normal runs. Instrumented profiling can reach 6,292 MiB and fail the limit. The high-precision CRT and profile variants trade memory for speed.

## Coverage ledger / limits

| area | archived coverage | limit |
|---|---|---|
| Micro | 5 kinds × 3 chain counts; each AC | Single run per kind; isolated kernel only |
| Screen | 22 mode/case rows, with repeats for selected positive cases | Targeted, non-exhaustive cases; many rows are fallback/failed |
| Independent | 6 cases: 2 expected-path ordinary AC; 2 fallback AC; 2 malformed captures | No repeats; no accelerated CRT on the fallback inputs |
| Failed-profile | NCU+NSYS for a08, a14, a17, a20; integration vs R2 variants | Replay-inflated single-kernel profiling; R1 integration modes often fallback; a14 workspace exceeded during profile |
| CRT-profile | NSYS+NCU+trace for a09; traces for a14/a17 and int8 a05 | Only a09 is an actual CRT NCU/NSYS capture; no full CRT profile for a13/a17 |
| Regression | 32 paired cases, all AC | One paired suite, nonofficial; aggregate +2.26% slower |
| CPU CRT | 1,680 exact arithmetic tests plus constants | Not GPU, not end-to-end accuracy/performance evidence |

No archived evidence supports claims of official judge acceptance, stable overall speedup, successful accelerated INT8, safe accelerated odd-layout CRT, full R3 end-to-end profile coverage, or race-free behavior on all GPU inputs. Most useful next validation would be repeated ordinary timing on the same GPU for broad regression; repaired independent captures for malformed cases; and actual CRT profiles on a13/a17 plus guarded-fallback diagnostics. No new GPU runs were started here.

## Supplementary metric interpretation

- Micro kinds 0/1/2/3/4 are FP16/BF16/INT8/FP8 E4M3/TF32. These are modeled arithmetic operations divided by event time for register-only kernels, not validated full GEMM throughput or SASS instruction analysis.
- a08 packing 4→2 and 5.233→2.633 ms is a diagnostic trace observation. The original R2 ordinary screen showed no gain; timing dispersion, end-to-end effects, and independently profiled GPU kernels do not establish which cause erased this saving. CPU allocation spans overlap activity and must not be added to GPU times.
- a14 R1→R2: allocated shared 17.408→33.792 Kbyte/block, registers 80→80, eligible warps 0.310→0.211, long-scoreboard ratio 17.22→16.29, active warps 49.80→49.96%. a17: shared 17.408→33.792, regs 80→80, eligible 0.311→0.226, long-scoreboard 17.25→14.90, active 49.80→49.98%. a20: shared 15.360→29.696, regs 72→80, eligible 0.399→0.353, long-scoreboard 10.15→12.11, active 49.59→49.88%. Ratios are replay metrics, not fractions of wall time; these data do not establish causality.
- a09 CRT NCU records INT8 tensor-pipe elapsed activity 23.36% for one replayed `residue_gemm64` kernel. An actual INT8 operations/s rate cannot be reconstructed reliably from the exported metrics alone; micro INT8 teraops must not be substituted. NCU replay verdict for a09 was workspace WA (5268.1 MiB); normal benchmark was AC at 1344 MiB.
- Formal R1 593.36 ms versus 172.5 ms goal: difference 420.86 ms, requiring 70.93% reduction or 3.44× speedup. This goal comparison is not an extrapolation from selected R3 cases.
