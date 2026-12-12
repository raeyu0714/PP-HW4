# R16 GEMM / R5 attention paired-run analysis

## Scope and method

Evidence: `evidence/all` and `evidence/provenance`. The provenance runner records one Slurm allocation (job 379574) and the paired `--next --suite both --trials 2` run. Comparison: GEMM baseline `r15_keep` vs candidate `r16_keep` on `a01–a32`; attention baseline `r4` vs candidate `r5` on `b01–b28`.

Each trial consists of three internal measured runs; its logged median is used as the trial value. Per-case comparison uses the median of the two trial medians. Category totals sum those per-case values. Trace-only logs are excluded from all timing totals.

## Timing results and reconciliation

| Category | Cases | Baseline sum (ms) | Candidate sum (ms) | Change |
|---|---:|---:|---:|---:|
| GEMM (a) | 32 | 189.1135 | 168.6685 | -10.81% |
| Attention (b) | 28 | 39.5225 | 38.5340 | -2.50% |
| Both, arithmetic sum | 60 | 228.6360 | 207.2025 | -9.38% |

Independently recomputed per-case medians match all 60 rows of evidence `summary.csv`. There are 240 timing logs (60 cases × two variants × two trials) and exactly three run samples per log: 720 individual measured samples. All 240 timing results are AC; each reported median is within its stated limit. Case counts reconcile to 32 GEMM and 28 attention.

## Numeric error and workspace

All 240 timing logs and 20 trace logs contain structured AC RESULT records with error, tolerance basis in the case header, timing limit and workspace limit. All reported errors are within their case-specific tolerance. Workspace is within the stated per-case cap; some logs report 0 MiB for paths requiring no temporary workspace, which is valid. Detailed values are in `per_case_trial.csv`, `raw_individual_samples.csv`, and `trace_checks.csv`.

## Trace checks — separate corpus

All 20 trace logs contain an AC RESULT and four consistent observed path records. The 16 GEMM trace cases are `a02`, `a05`, `a06`, `a08–a15`, `a17–a20`, and `a22`. Each path matches the runner's intended-path allowlist: respectively native, half, scaled, half-segmented, medium (`a09–a12`), strict (`a13–a15`,`a17–a20`), and skinny16 (`a22`). Four attention traces (`b13–b16`) all report `r5_bulk`, the intended candidate route. Trace runs are diagnostic only and were not treated as extra timing trials. Dispatch is established for those sampled cases only.

## Provenance and constraints

The build log records CUDA 13.3 `nvcc`, `-O3 -std=c++17 -arch=sm_120`; warnings are unused-variable warnings, and recorded build and run exit codes are both 0. The evidence records source and input-case SHA-256 lists. `hw4a` and `hw4b` are distinct executable files with distinct recorded hashes (as expected for separate GEMM and attention drivers); do not describe them as the same binary. Paired mode and trial order are fixed per case by the runner, so each policy pair for a category uses the same category executable. Source commit supplied for this analysis: `8aa05d0f6f35d22d19df0dc8031f256f670b5456`; repository source commit verified before publication. No judge, new GPU allocation/run, or source modification was performed for this analysis.

## Acceptance reconciliation

- A1 — Scope: 32 GEMM + 28 attention cases, each with two policies and two trials: verified.
- A2 — Timing corpus: 240 logs / 240 AC results: verified.
- A3 — Individual timing samples: 720 (three per log): verified.
- A4 — Trace corpus: 20 / 20 AC, four consistent intended-path records per trace: verified.
- A5 — Numeric error and workspace: fields present and within case-specific tolerance/workspace limits: verified.
- A6 — Binary handling: category executable identity is held across paired policies; GEMM and attention executables are distinct and have hashes recorded: verified from run provenance.
- A7 — Case and category totals reconcile independently with the 60-row summary: verified.
- A8 — No judge or extra GPU run during analysis: verified.

## Files

- `raw_individual_samples.csv` — all 720 internal measured run samples with case, category, policy, trial, error and source log.
- `per_case_trial.csv` — 240 per-trial logged medians with errors, timing/workspace limits and status.
- `per_case_comparison.csv` — baseline/candidate case medians and deltas.
- `category_totals.csv` — independently recomputed category totals.
- `trace_checks.csv` — separate 20-row trace corpus and observed dispatch records.