# R81 archived evidence analysis

## Scope and provenance

Evidence root: `evidence/`. Candidate source commit: `366098bed5410104a0b977f766eda7f6b92f473b`; baseline commit: `edbcfcff60480aeb0dec41e4ce6e9de17b1ca3d9`. Recorded binary SHA-256 values are candidate `d6b03f1a0054d8c8340951cb9ff5e430664ed0a45504bd8ce0fcb2c997d8c3f0`, baseline `caf9702ddb8b3741e0d11ea4e6e57625e737c95db8127bd054e6d9b83f69285c`. Evidence is archived GPU output on an RTX 5090 (CC 12.0), CUDA 13.3. No production kernel was changed.

## Headline findings

- Candidate regression: **32/32 AC**, sum of reported case medians **315.004 ms** (sum is not an official aggregate score). Reconciled CSV entries and JSON summary.
- Five independent layout probes passed. For unswizzled controls, corrected errors 0/65,536 and old mapping errors 0; for each of four swizzled offsets (0, 128, 256, 384), corrected errors 0/65,536 while the old mapping yielded **49,152/65,536** errors.
- Screening CSV contains 65 rows: confirmed=33, failed_or_guard_fallback=3, no_gain=26, repeat_failed_or_no_gain=3. The screening decision labels are not equivalent to a full all-case correctness suite. Two `failed_or_guard_fallback` cases include a08 in `r81_scaled_full_linear` (not a pure performance failure).
- The archived engine-stage benchmark contains 27 paired rows (3 modes × 3 repeats × 3 cases) for `r81_sync_linear`, `r8_tma_sync`, and `r8_tma_sw64`. The fourth config, `r8_tma_linear`, has three confirmed repeated screen-stage paired timings on these same cases, recorded separately in `engine_comparison.csv` with protocol provenance. Do not treat these as a single strictly controlled four-way experiment. On this limited sample R81 sync-linear is slower, while the R8 TMA options are faster. This is not a 32-case score.
- R8 SW64 49,152 error figure is measured from the five R81 layout probes and pertains to the old SW64 mapping specifically; this does not imply candidate outputs are wrong. Probe corrected outputs all pass.

## A1–A8 category classification

`case_categories.csv` records the workload shape, operation, input/output datatype and benchmark status directly parsed from archived case logs. This evidence supports datatype/operation categories (BF16/FP32, FP16/FP32, FP16/FP16, BF16/BF16, FP32/FP32, FP64/FP64). Names like “A1–A8 categories” are grouped as consecutive public case quartets in `category_a1_a8.csv`; these are user-requested groupings, not proof of an official taxonomy. A05/A06/A08 all appear FP32→FP32 NN 8192³ but have distinct acceptance tolerances in their logs; therefore the table preserves per-case identity and does not infer a deeper semantic subtype.

## Engine and profile comparison

The four configurations are `r81_sync_linear`, `r8_tma_linear`, `r8_tma_sync`, and `r8_tma_sw64`; the engine-stage configs have three repeats per case (9 rows/config); `r8_tma_linear` has one repeated screen-stage paired summary per case (3 rows total). All recorded pairs report AC. Ratio is candidate time / baseline time (lower is better). R81, TMA sync, and SW64 are from the engine-stage CSV (27 pairs combined); linear TMA is from repeated screen-stage rows and is separately labeled. Their mean paired ratios are respectively 1.054 (5.4% slower), 0.730 (27.0% faster, screen repeat-stage), 0.916 (8.4% faster), and 0.917 (8.3% faster). The linear TMA result is not directly protocol-matched to the other three. Exact means and medians are in CSV; descriptive only.

`profile_a17_calls.csv` gives four Nsight Systems measured calls per configuration. GPU-span decomposition summarizes packing, GEMM, CRT reduction, and other kernels; component sums need not equal GPU span due to concurrency/timing semantics. For R81 linear, mean GPU span was 49.926 ms vs 46.390 ms for R8 TMA linear, 42.477 ms for TMA sync, and 43.337 ms for TMA SW64. Mean GEMM-kernel sums were 40.684, 37.127, 33.047, and 33.923 ms respectively; this suggests the main difference in this profile is GEMM kernel time, not packing or CRT reduction. Host elapsed time excludes neither fixed application overhead nor all work outside the traced call and is not interchangeable with benchmark wall time. See profile CSVs for individual calls.

The archive has no profiler counter measuring TOPS. For a17 (8192³), the nominal dense GEMM work is 2MNK = 1.0995×10^12 FLOP. Dividing by the per-mode median candidate end-to-end engine timing gives an *inferred effective* 23.1 TFLOP/s for R81 sync-linear, 24.7 TFLOP/s for R8 TMA sync, and 24.5 TFLOP/s for R8 TMA SW64; this arithmetic is not an observed TOPS metric and includes non-GEMM work, so it must not be interpreted as GEMM-kernel throughput. TMA-linear uses a different measurement stage; its nominal effective rate is deliberately not mixed into this comparison. R81 trace establishes `q=46`, `moduli=14`, `slab_rows=512`, `swizzle=0`, `stages=1` on a17; baseline trace on the same case logs q=46, 14 moduli, slab 512, swizzle 0, stages 2. These are observed dispatch parameters for that case only, not universal constants.

## Nsys/Ncu interpretation and uncertainty

Nsys timing breakdown is available for the four a17 configurations; summary metrics are exported in CSV. NCU CSVs are archived, but their counters are profiler-collected and some captures can perturb runtime. No NCU counter value is used here as a causal performance explanation. The evidence supports a descriptive association: configurations that reduce measured GEMM kernel sum also reduce measured engine-run time on these three cases. It does **not** isolate TMA, synchronization, swizzle, scheduling, compiler, or clock effects independently. In particular, observed device clock samples are sparse snapshots, not controlled frequency telemetry.

No actual shared-memory bank conflict finding is claimed. The archived probe demonstrates a corrected-vs-old SW64 address mapping error; it is not a bank-conflict counter/measurement. Do not equate correctness/address mapping with bank conflicts.

The screen is selective, some rows are one-shot and only confirmed labels have repeat data; engine repeat counts are three; profiler runs are limited to selected cases. Reported speedups are within this archive and not generalizable to untested workload distributions or future hardware/software. `ordinary_ac` entries in independent tests validate those specific crafted cases, not the full suite. The 315.004 ms regression sum is from individual medians and is not directly comparable to the prior R8 **347.829 ms unpaired** regression sum: the comparison is unpaired, and case timings/conditions may vary. Thus a relative aggregate gain cannot be asserted causally.

## CSV inventory and count checks

- `case_categories.csv`: 32 rows, expected A01–A32 once each; A01–A08 categories are explicitly available.
- `engine_comparison.csv`: 4 modes; 36 measurements total, of which 27 are engine-stage rows and 9 are separately sourced screen repeat-stage rows.
- `profile_a17_calls.csv`: 16 call rows (4 per configuration); `profile_a17_summary.csv`: 4 rows.
- `screen_decisions.csv`: 65 rows, copied from archived screening output.
- All counts and source summaries were programmatically cross-checked before writing.

## User-requested A1–A8 and exact four-mode profiling

`category_a1_a8.csv` compares the complete 32-case R81 keep regression with the earlier R8 keep regression. R8 → R81 (ms): A1 **10.370→10.194**, A2 **44.381→51.497**, A3 **77.584→78.616**, A4 **91.029→74.111**, A5 **110.213→86.263**, A6 **10.671→10.656**, A7 **3.141→3.243**, A8 **0.440→0.424**. These are separate unpaired runs; 347.829→315.004 ms is descriptive, not official Judge score or proof of causation. R81 local 315.004 is 142.504 ms above 172.5 ms.

For a17 q=46, 14 moduli, slab 512, ordinary paired R81 sync-linear / SW64 single / SW64 double are respectively about 1.061 / 0.912 / 0.910 of same-binary linear-double control median pair ratio. Each has three independent pairs. Four-call Nsys mean GEMM-kernel sums for linear-single / linear-double / SW64-single / SW64-double are **40.684 / 37.127 / 33.047 / 33.923 ms**. Logical-equivalent residue throughput `2*M*N*K*14 / mean_engine_kernel_time` is **378.4 / 414.6 / 465.8 / 453.8 TOPS** respectively, not whole-GEMM or hardware-counter throughput. Packing and reconstruction are recorded separately in `profile_a17_calls.csv`; kernel sums/host ranges may overlap.

For the same order, NCU eligible warps per scheduler per active cycle are **0.196 / 0.162 / 0.371 / 0.477**; tensor-active cycles **44.97 / 47.33 / 67.84 / 68.58%**, registers **54 / 56 / 56 / 64**, observed spill instructions all zero. NCU replay ended WA in all four cases because instrumented workspace exceeded 4096 MiB; ordinary and Nsys runs were AC. No explicit bank-conflict counters are present, so the swizzle effect on bank conflicts is **unknown**.

12/12 independent selected the intended mode and were AC. Screen yielded 65 decisions and 172 pair attempts; two candidate a08 guard fallbacks were correctly not accepted as new-path results. The unmodified runner did not enforce a persistent global stop after fallback; both fallbacks occurred at their respective mode's final scheduled screen case, but `profile-remaining` later attempted their modes, so the instruction to stop each candidate after fallback was not fully enforced. Preserve those subsequent diagnostics and do not count fallback as a performance win. This is a workflow deviation.

Exact compiled binary SHA `d6b03f1a0054d8c8340951cb9ff5e430664ed0a45504bd8ce0fcb2c997d8c3f0`; resource/SASS for four actual specializations are under `sass-analysis/` and `evidence/sass/`. Static zero stack/local and absent local load/store do not establish all runtime spills. Layout probe demonstrates byte mapping for its fixed shapes, not GEMM correctness outside the independent cases. No kernel changes, Judge, or main merge.
