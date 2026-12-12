# HW4B R2/R13 paired evidence analysis

## Executive summary

- **Correctness/status:** 232 captured result records: **229 AC, 3 TLE**. Every AC record is within its logged error tolerance and time limit, and every record is within the case-class workspace limit.
- **A1-A32:** all 32 cases have two baseline/two candidate trials (128 records, all AC). Sum of reported per-case medians: **228.3860 ms (R12) -> 198.7935 ms (R13)**, a **-12.96%** change (R13 faster overall; ratio 1.1489x). This is not a single end-to-end wall-clock measurement.
- **B paired timing:** 25 cases have complete two-per-build AC samples and summary comparisons. Their per-case medians sum to **47.7675 ms (R1) -> 49.2775 ms (R2)**, a **+3.16%** change. This excludes b17, b22 and b24, which have incomplete TLE coverage.
- Among 57 comparisons, candidate is faster on 32, slower on 24, tied on 1. `ratio` is candidate/base; <1 is faster.

## Evidence scope and provenance

Evidence: `evidence/`; run folders `all`, `remaining`, `remaining-b23`, `remaining-b25`. B comparisons are **R1 vs R2**, A comparisons **R12_keep vs R13_keep**. Provenance names source commit `29973186ca5a51614f0f5e9191ef31aad8d41b88` (branch tip before evidence commit) and CUDA 13.3 `nvcc -O3 -std=c++17 -arch=sm_120`; build exit was 0. The source/binary SHA256 manifests in all four folders match. No trace or official Judge output was present/used; these are log-based measurements, not official judge results.

## Count reconciliation

| Scope | Cases | Result records | AC | TLE | Paired timing rows |
|---|---:|---:|---:|---:|---:|
| B cases b01-b28 | 28 | 104 | 101 | 3 | 25 |
| A cases a01-a32 | 32 | 128 | 128 | 0 | 32 |
| **Total** | **60** | **232** | **229** | **3** | **57** |

B record breakdown: b01-b16 = 64; b17 baseline TLE = 1; b18-b21 = 16; b22 baseline TLE = 1; b23 = 4; b24 baseline AC + candidate TLE = 2; b25-b28 = 16. Total B=104. Folder totals: 65 + 17 + 6 + 144 = 232. Raw per-record inventory is in `result_log_validation.csv`; sample rows are in `run_samples.csv`.

### Incomplete attention coverage

- **b17:** only `b17.r1.1.log` exists. Baseline R1 TLE: median 2.487 ms vs 1.000 ms limit. No R2 sample.
- **b22:** only `b22.r1.1.log` exists. Baseline R1 TLE: 1.965 ms vs 1.000 ms. No R2 sample.
- **b24:** baseline R1 AC at 1.444 ms; candidate R2 TLE at 2.864 ms vs 2.600 ms. One trial per build; no paired comparison.
- These are performance-limit failures, not accuracy or workspace failures: errors are below tolerances and workspace is 32 MiB (1,024 MiB allowed). Fail-closed scripts stop on these results (exit 70); the later sets b23 and b25-b28 were captured separately.

## A1-A32 group sums

| Group | Cases | R12 sum (ms) | R13 sum (ms) | Change | R12/R13 |
|---|---:|---:|---:|---:|---:|
| A01-A08 | 8 | 36.4730 | 36.8495 | +1.03% | 0.989783x |
| A09-A16 | 8 | 116.8305 | 101.7590 | -12.90% | 1.148110x |
| A17-A24 | 8 | 71.4115 | 56.3955 | -21.03% | 1.266262x |
| A25-A32 | 8 | 3.6710 | 3.7895 | +3.23% | 0.968729x |
| **All A** | **32** | **228.3860** | **198.7935** | **-12.96%** | **1.148861x** |

Most gain is in A09-A24, particularly A13-A20; A01-A08 and A25-A32 are near-flat/slightly slower in aggregate. Group and case values: `a_group_sums.csv`, `case_comparisons.csv`.

## Validation and caveats

- Parsed every RESULT line and reconciled against sample tables: 232 rows, unique log references, matching case/status and times within 0.00051 ms rounding tolerance. Complete summaries agree with the mean of their two run medians.
- **Sample error check:** the largest AC error is b26 at 0.003424 against tolerance 0.02 (all four trials); next is b08 at 0.002309 against 0.02. No AC error exceeds tolerance. All three TLE samples also have error below tolerance: b17 7.056e-08/1e-4, b22 1.248e-05/0.02, and b24 7.636e-09/1e-4. The TLEs are time-limit-only. No AC RESULT median exceeds its limit; individual samples can exceed limits. Workspace maxima: 2,368 MiB in GEMM (4,096 MiB limit); 32 MiB in attention (1,024 MiB limit).
- Sparse repeats/outliers merit caution: b04 R2 runs 0.982 vs 0.271 ms; b21 R2 0.861 vs 2.623 ms; b23 R2 0.576 vs 3.594 ms. Per-case summary uses the mean of two run medians.
- CSVs: `case_comparisons.csv` (57 summaries plus deltas/ratios), `run_samples.csv` (232 invocation rows), `individual_samples.csv` (all printed internal timings), `result_log_validation.csv` (232 parsed logs), `a_group_sums.csv` (four eight-case groups), and `count_validation.csv` (reconciled totals).
