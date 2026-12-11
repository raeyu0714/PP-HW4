# R82 archived evidence analysis

## Scope and headline

Archived evidence is in `evidence/`; candidate source revision `b9c6542f780ff1ed17a43a080b8096266948b258`. These are standalone RTX 5090 candidate-vs-baseline experiments, not official Judge results. No production kernel was changed.

| Dataset | Distinct cases | Paired records | Paired AC |
|---|---:|---:|---:|
| Regression (`a01`–`a32`) | 32 | 96 (3/case) | 96 |
| Independent probes | 8 | 8 (1/case) | 8 |
| Engine comparison | 3 (`a14`, `a17`, `a20`) | 9 (3/case) | 9 |

Regression archive-defined sum of per-case ordinary timing medians: **272.885 ms candidate vs 309.503 ms baseline** (candidate/baseline 0.8817; 11.83% lower). Same cases are paired. All A1–A8 categories have 4/4 candidate and paired AC cases:

| Category | Candidate AC | Candidate median sum (ms) | Baseline median sum (ms) |
|---|---:|---:|---:|
| A1 | 4/4 | 10.160 | 10.389 |
| A2 | 4/4 | 34.993 | 44.618 |
| A3 | 4/4 | 76.333 | 80.258 |
| A4 | 4/4 | 62.466 | 74.699 |
| A5 | 4/4 | 74.651 | 85.212 |
| A6 | 4/4 | 10.694 | 10.762 |
| A7 | 4/4 | 3.160 | 3.137 |
| A8 | 4/4 | 0.428 | 0.428 |

## Paths, fallback probes, and workspace

The CSVs separate baseline and candidate paths as observed in the TRACE phase and maximum workspace observed in those trace phases. Timing runs do not report paths. `expected_path_gate` is derived from the archive summary: a concrete value is an asserted expected path; `not asserted` means no exact expected-path assertion was configured. This distinction matters for fallback probes: absence of an expected path is not a path failure. Consult the actual trace path fields. The independent set is a collection of 8 single-trial probes, not a second full suite.

Engine rows are a same-binary mode experiment: both sides have binary SHA-256 `647f7e28ab4f9bca4f7f95141201315c176817dceb803ffdafa6604d50a7be79`; baseline mode `r82_keep`, candidate `r82_sync`. Actual traces show baseline `r8_tma_sw64` and candidate `r8_tma_sync` on all three cases. This isolates an engine/configuration difference, not a source-revision comparison.

## Time scope and correctness

Ordinary `TIMING` and instrumented `TRACE` are distinct phases. Pair CSV medians and ratios use only ordinary timing values; no trace timing is included in headline totals. Each ordinary run reports three kernel samples and its median; per-case values then summarize those paired trials. These are case benchmark timings, not compilation time, Slurm queue/allocation or end-to-end job wall-time. Trace timing can be affected by instrumentation and is for observability, not the headline comparison.

All timing pairs and candidate trace outcomes are AC in the three archived datasets; recorded candidate numerical error is included per case in the CSV. This is limited to archived inputs and is not an official Judge result.

Build note: `build.exit` is `0`; the archived `build.log` shows the nvcc command and two unused-variable warnings.

## Artifacts

- `regression_cases.csv` — 32 per-case rows, category A1–A8, paired ordinary medians, trace paths/workspace, expected-path gate, max candidate error and time limit.
- `independent_cases.csv` — 8 corresponding one-trial probes.
- `engine_cases.csv` — 3 same-binary engine-mode comparisons.
- `REPORT.md` — this analysis.

## Count verification

Programmatic reconciliation of `pairs.json`, distinct case IDs, and archive `summary.csv`: regression 96 pair records / 32 cases / 32 summary rows; independent 8 / 8 / 8; engine 9 / 3 / 3. Every baseline/candidate timing pair is AC. Per-case CSV row counts match the archive summary row counts.

## Category and dispatch interpretation

`category.csv` records paired per-case-median sums and changes: A1 **−2.20%**, A2 **−21.57%**, A3 **−4.89%**, A4 **−16.38%**, A5 **−12.39%**, A6 **−0.63%**, A7 **+0.73%**, A8 **0.00%**. Each category has four cases and all three ordinary paired trials AC. These are ratios of sums of per-case medians, not an official score or median of entire-suite repeats.

TRACE shows A2 a05–a07 `r81_scaled_full_linear` and a08 `r8_scaled_seg256`. A3 a09 selects `r8_crt_medium`, workspace **32→1344 MiB** and error 2.781e−7→1.205e−8; a11 selects `r81_medium_linear`, workspace **576→1344 MiB** and error 2.257e−8→2.176e−8. A3 a10/a12 retain `r1_simt128`. All eight A4/A5 cases select `r8_tma_sw64`; a14/a17/a20 compare directly with baseline `r8_tma_linear`, while other cases compare to other R81 paths, so the category gains cannot all be attributed to swizzle alone. Workspace limits and all case traces are in `regression_cases.csv`.

Engine controls `r82_keep` vs `r82_sync` use the identical binary. Actual paths on all nine comparisons are `r8_tma_sw64` (double) vs `r8_tma_sync` (single); median paired candidate/base ratios a14/a17/a20 **0.9996 / 1.0002 / 0.9960**. At this sample size no meaningful winner is established. Independent fallback paths `r1_int_stream_p8` and `r2_batch_vector` were observed and AC but have no explicit expected-path assertion in the runner; do not treat them as new kernel results.

Individual subruns vary: a07 candidate one sample 15.865 ms against 7.4 ms limit although its reported trial median was AC; a27 also has above-limit individual samples. This does not change the measured median-based verdict, but exposes timing stability risk. Three observations per case are not a guarantee of official acceptance. Regression/engine path information is from separate TRACE runs, not proof the timing process took the same path under every condition.

Exact candidate binary SHA-256 `647f7e28ab4f9bca4f7f95141201315c176817dceb803ffdafa6604d50a7be79`; source and baseline hashes and raw logs are in evidence/. User goal <280 ms is met by the **local sum of case medians**, not a formal Judge entry. No official Judge, main merge, kernel modifications or promotion.
