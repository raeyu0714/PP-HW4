# GEMM R19 / attention R8 local benchmark analysis

## Scope and evidence

- Source revision: `7faad20e72d63c5ee73b266f04cf7340aef04fa7` (as recorded for this allocation).
- One allocation, `--r19 --suite both --trials 2`; evidence is under `evidence/all` with provenance alongside it.
- These are local paired benchmarks, not official judge results. The separate R8 official judge result was a rule violation on 28/28 cases; it is intentionally not combined with or inferred from these local timing results.

## Reconciliation and results

Each category's timing rows were parsed from `samples.csv`, matched to its per-trial log's unique `RESULT` line (case, status, time, limit), and recomputed per-case medians. The independent median sums below match `summary.csv` exactly to 0.001 ms precision (underlying values agree to floating-point tolerance). All 240 measurements have exit 0 and `AC`; each reported candidate median is within its case's logged time limit.

| Category | Cases | Timing rows | Control sum of case medians | Candidate sum | Change | Aggregate bound |
|---|---:|---:|---:|---:|---:|---|
| GEMM (`a01`–`a32`) | 32 | 128 | 151.2960 ms | 141.0235 ms | -6.79% | <150 ms: yes |
| Attention (`b01`–`b28`) | 28 | 112 | 39.0670 ms | 29.2870 ms | -25.03% | <30 ms: yes |
| **Total** | **60** | **240** | **190.3630 ms** | **170.3105 ms** | **-10.53%** | separate category bounds |

## Trace, fallback, and variability audit

- 31 trace logs: 27 candidate and 4 explicit control traces. All trace logs have exactly one matching `AC` result within its logged limit.
- Candidate routes match the expected routes for all 27 candidate trace cases. The four control traces (`b13`–`b16`) all report `r5_bulk`. No fallback or route mismatch was observed in the available traces. This is a traced-subset finding, not proof about untraced cases.
- 14 case/mode pairs are flagged in `unstable_trials.csv` using a descriptive screen of trial range at least 5% of the two-trial median. Most notable: `a01/r19_keep` (71.4%), `a03/r18_keep` (90.2%), and `b07/r5` (50.5%). With only two trials, this is a variability warning, not a statistical stability test; the category totals use medians as supplied by the paired-run method.
- Build and full local evidence run exited 0 (`provenance/build.exit`, `provenance/all.exit`). Build logs include unused-variable warnings; no build error is recorded.

## Generated files

- `per_case.csv` — all 60 cases, header descriptor, paired trials, medians, candidate/control ratio, status, limit check.
- `timing_samples.csv` — all 240 raw per-trial records with source log names and limits.
- `category_totals.csv` — independently recomputed category counts, sums, and deltas.
- `trace_inventory.csv` — all traced paths with expected route and mismatch/fallback flag.
- `candidate_traces.csv`, `control_traces.csv` — trace inventory split by role.
- `unstable_trials.csv` — 14 flagged paired measurements and range/MAD.

Clean archive repackaging from the stated commit reproduced all three source hashes in the build manifest. The separate `attention-judge/` directory retains the official R8 judge log, which records 28 rule violations and an unchanged scoreboard; local AC timings are not official acceptance.
