# GEMM R18 / attention R7 paired-run analysis

## Executive result

- Allocation/configuration: one `--r18 --suite both --trials 2` run, source commit `fd1bda742d03785c3691dd835b3cedeb72de56e9`. Build completed successfully (`build.exit=0`); the paired runner completed its workload but exited **1** (`all.exit=1`).
- Independently reconciled **240 timing samples** across **60 cases**: 32 GEMM (`a01`–`a32`, 128 rows) and 28 attention (`b01`–`b28`, 112 rows). All per-sample records have process exit 0 and `RESULT status=AC`; every one matches its corresponding individual log on case/status/time. There are **25 trace logs**.
- GEMM: sum of per-case trial medians moves **157.8675 → 149.5175 ms** (−5.29%). Attention: **38.7440 → 41.5195 ms** (+7.16%). These are sums of the case medians, matching the runner's aggregation; they are not a single end-to-end wall-clock measurement.
- **Not full path acceptance:** candidate traces for `b14` and `b16` both report `PP_ATTN path=r5_bulk`, i.e. fallback, not the expected R7 fixed route. Both cases individually pass AC/timing/error/workspace checks, but the intended R7 path was not exercised. This route mismatch is the reason reported by the fail-closed runner for exit 1. Do not interpret aggregate attention results as full R7-path acceptance.

## Independent reconciliation and method

Rebuilt the per-case analysis directly from `samples.csv` plus each referenced individual trial log, rather than relying on `summary.csv`. Parsed each `RESULT` row for status, maximum error, measured time, time limit and workspace; parsed the in-log run timings and recomputed per-trial/case medians and category totals. Counts by category/mode:

| Category | Cases | Raw rows | Baseline rows | Candidate rows | AC / process exit |
|---|---:|---:|---:|---:|---|
| GEMM (`a`) | 32 | 128 | 64 `r17_keep` | 64 `r18_keep` | 128/128 AC; exit 0 |
| Attention (`b`) | 28 | 112 | 56 `r5` | 56 `r7` | 112/112 AC; exit 0 |
| **Total** | **60** | **240** | **120** | **120** | **240/240 AC; exit 0** |

The 25 candidate/control trace files are listed separately in `trace_summary.csv`; trace data are not included in the 240 timing rows. Candidate route checks reveal the two `r5_bulk` attention fallbacks (`b14`,`b16`). Their ACs establish correctness on the fallback implementation only, not the requested candidate path.

## Numeric checks

Every sample log has numeric finite `max err`, `time_ms`, `limit_ms` and `workspace_mib` fields, and all sample `time_ms` values exactly agree with the corresponding CSV measurement. All measured case medians are below their logged time limits. Maximum observed error/workspace by case and mode are in `per_case.csv`; raw values and the three internal timing repeats from each trial are in `raw_samples.csv`. Among candidate traces, observed examples include:

- `a17` (`r18_wide`): error `3.038e-14`, 20.332 ms, workspace 2368 MiB.
- `a27` (`r18_padded`): error `1.928e-14`, 0.345 ms, workspace 128 MiB.
- `b14` (fallback `r5_bulk`): error `2.072e-05`, 5.615 ms, workspace 40 MiB.
- `b16` (fallback `r5_bulk`): error `2.874e-04`, 3.505 ms, workspace 40 MiB.

## Trial instability

Two measured trials per mode are a small sample. Large between-trial spread was observed and is retained, not averaged away: `a01/r17_keep` 1.025 vs 2.847 ms (MAD 0.911 ms); `a03/r18_keep` 2.947 vs 7.043 ms (MAD 2.048 ms); `b19/r7` 0.687 vs 1.766 ms (MAD 0.5395 ms); and `b27/r7` 0.839 vs 2.269 ms (MAD 0.715 ms). `a25/r18_keep` is also relatively variable at this short duration (0.008 vs 0.007 ms, 13.3% range relative to its median). Refer to raw rows; do not infer stable speedups from these pairs.

## Artifacts

- `per_case.csv` — one row per case, per-mode medians, sums, errors/workspace limits, relative candidate/base delta and observed candidate trace route.
- `per_category.csv` — independently recomputed category totals, both summed medians and raw sample-time sums.
- `raw_samples.csv` — all 240 individual timing rows, with full case descriptor, status/exit, error, limit/workspace, internal repeat timings and source log filename.
- `trace_summary.csv` — all 25 trace records, route names and numeric result fields, clearly separate from timed samples.
- `analyze.py` — reproducible reconciliation script; asserts expected counts, categories/modes, AC and zero sample exits.

Source evidence is in `evidence/`. A clean Git archive of the stated commit was repackaged and checked; all three resulting source SHA-256 values match the build manifest. The manifest also records executable and testcase hashes. No official Judge was submitted.
