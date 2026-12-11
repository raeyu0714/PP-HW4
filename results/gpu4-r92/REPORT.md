# R92 archived benchmark analysis

## Scope and evidence
Source commit `a09bceda680e02c2fc193247e11666acc56c9507`; archived evidence: `evidence/`. Analysis is based on preserved paired JSON records, summary/category/provenance metadata and logs; no GPU jobs were run and no production code was changed. Timings are local paired benchmark measurements, not official Judge results. `all_raw_samples.csv` includes each recorded per-run sample by stage, case, trial, timing/trace phase, baseline/candidate side, along with status, median, limit, error, reported workspace, exits, paths, retained bytes, and source log.

## Stage inventory and count validation
## regression: 96 paired records (32 cases × 3 trials); 1152 sample rows
- Modes: r82_keep → r92_keep; commits b9c6542f → a09bceda
- Category metadata: candidate timing AC samples 96/96; cases candidate AC 32/32, paired AC 32/32, trace gate 32/32; full-suite=True
- status counts: timing_base:AC=96, timing_new:AC=96, trace_base:AC=96, trace_new:AC=96

## arena: 15 paired records; 180 sample rows
- Modes: r91_keep → r92_keep; commits a09bceda → a09bceda
- Category metadata: candidate timing AC samples 15/15; cases candidate AC 3/3, paired AC 3/3, trace gate 3/3; full-suite=False
- status counts: timing_base:AC=15, timing_new:AC=15, trace_base:AC=15, trace_new:AC=15

## engine: 15 paired records; 180 sample rows
- Modes: r92_keep → r92_pairk; commits a09bceda → a09bceda
- Category metadata: candidate timing AC samples 15/15; cases candidate AC 3/3, paired AC 3/3, trace gate 3/3; full-suite=False
- status counts: timing_base:AC=15, timing_new:AC=15, trace_base:AC=15, trace_new:AC=15

## stability: 40 paired records; 480 sample rows
- Modes: r82_keep → r92_keep; commits b9c6542f → a09bceda
- Category metadata: candidate timing AC samples 39/40; cases candidate AC 3/4, paired AC 3/4, trace gate 4/4; full-suite=False
- status counts: timing_base:AC=39, timing_base:TLE=1, timing_new:AC=39, timing_new:TLE=1, trace_base:AC=38, trace_base:TLE=2, trace_new:AC=40

## independent: 14 paired records; 168 sample rows
- Modes: r82_keep → r92_keep; commits b9c6542f → a09bceda
- Category metadata: candidate timing AC samples 14/14; cases candidate AC 14/14, paired AC 14/14, trace gate 14/14; full-suite=False
- status counts: timing_base:AC=14, timing_new:AC=14, trace_base:AC=14, trace_new:AC=14

- CSV sample rows: 2160 total across all stages (regression 1152, arena 180, engine 180, stability 480, independent 168). These are raw samples represented in pairs.json; records with no samples contribute no rows.
- Stability failures recorded across all fields: a01 trial 3 timing_base=TLE, a01 trial 7 timing_new=TLE, a01 trial 10 trace_base=TLE, a07 trial 10 trace_base=TLE.
- Regression metadata reports 96 candidate timing AC trials = 32 cases × 3; 32/32 case AC, paired AC and candidate trace gates. 32 case logs × 3 paired trial records each. Candidate sum of per-case median timings is 255.466 ms vs 276.910 ms baseline (ratio 0.923; 7.7% lower). This is an aggregate of per-case medians, not one end-to-end wall time.

## Regression by A-category
- **A1** (a01–a04): 4/4 cases candidate AC, paired AC, and trace gates pass; baseline/candidate median-time sums 10.103/10.050 ms (0.995×); paired case ratios 0.976–1.009.
- **A2** (a05–a08): 4/4 pass; 35.817/26.279 ms (0.734×); ratios 0.445–0.927.
- **A3** (a09–a12): 4/4 pass; 75.706/68.131 ms (0.900×); ratios 0.862–0.939.
- **A4** (a13–a16): 4/4 pass; 62.584/61.697 ms (0.986×); ratios 0.939–1.005.
- **A5** (a17–a20): 4/4 pass; 74.805/75.022 ms (1.003×); ratios 1.000–1.006.
- **A6** (a21–a24): 4/4 pass; 10.656/10.678 ms (1.002×); ratios 0.998–1.001.
- **A7** (a25–a28): 4/4 pass; 6.811/3.180 ms (0.467×); ratios 0.672–1.000.
- **A8** (a29–a32): 4/4 pass; 0.428/0.429 ms (1.002×); ratios 0.992–1.014.
- Machine-readable detail: `regression_per_case.csv` (32 case rows) and `regression_per_category.csv` (8 category rows), derived from archived `regression/summary.csv`; category AC totals cross-check `regression/category.json`.

## Interpreting repeated/partial stages
- **Stability**: 40 paired records = 4 cases × 10 trials. Recorded TLEs: `a01` baseline timing trial 3, candidate timing trial 7, baseline trace trial 10; `a07` baseline trace trial 10. Summary’s maximum candidate sample is 36.719 ms and records 4 above-limit samples. Thus `a01` is not a clean 10/10 stability pass; other cases have AC records, although summary confirms only three cases have aggregate candidate/paired AC.
- **Arena**: 15 records = a14/a17/a20 × 5. All baseline/candidate timing and trace records are AC; candidate trace path stays `r8_tma_sw64`. Across the 15 paired records, sum of per-trial timing medians was 940.905 ms baseline vs 520.601 ms candidate; this is a selected subset, not a full suite. Per-case means across trial medians: a14 54.725→42.009 ms, a17 53.032→41.276 ms, a20 30.097→21.072 ms.
- **Engine / pairk**: 15 records = three large cases × five. All timing/trace AC with candidate path `r9_pairk`; per-case paired ratio is near 0.98 (small improvement); across 15 pairs, sum of timing medians was 519.842→509.231 ms. This is targeted engine evidence only. A subsequent independent pairk regression completed; see below.
- **Independent**: 14 one-trial targeted cases, all AC. Broadly validates route/fallback selections but one sample each is exploratory, not stable performance evidence. Mixed NN/ TN K-tail examples have slower candidate than baseline; other specialized direct/mixed paths often faster.
- **Profile**: `profile_status.csv` records 13 successful Nsight captures; capture, stats, and analysis exits are all 0. The archived trace and NVTX-build `.exit` files are also 0. This is selected-case profiling evidence only; the exit files indicate successful commands, not whether an underlying RESULT status was AC/TLE.
- **Build**: archived top-level `build.exit` is 0; `build.log` contains compiler warnings about unused variables, not a build failure. The separate NVTX build log also has exit 0. No GPU jobs were run as part of this analysis.

## Caveats
Values are archived values, not rerun or independently hardware-validated. Per-trial logs/JSON record the measured values and limits; CSV preserves raw samples as given. Workspace field is the runner’s reported MiB and should not be confused with retained bytes, which are separately preserved. The keep and pairk full regressions are separate benchmark sessions; arena/engine/stability/independent each cover selected cases. Do not infer official acceptance from these measurements.

## Additional pairk full regression

After all 15 engine comparisons favored pairk, a separate `r92_pairk` vs R82 run completed: **96/96 timing pairs AC**, all 96 trace pairs AC; a14/a17/a20 candidate trace paths all `r9_pairk`. Sum of 32 per-case medians: **255.815 ms** vs the contemporaneous R82 baseline **278.921 ms**; it does not meet the <255 ms target. The keep aggregate **255.466 ms** came from another session, so their 0.349 ms difference is not a matched comparison and is not proof pairk regresses. The 15 direct same-binary engine pairs favor pairk; full-suite stability and a01 jitter remain caveats. Full raw log, 1,152 additional sample rows and per-case summary are in `evidence/pairk-regression/`, `pairk_raw_samples.csv`, and `pairk_regression_per_case.csv`.

## Profiling summary

See `PROFILE.md` and the per-call CSVs for all 13 captures and cold/warm decomposition. For a17 warm calls, r91_keep→r92_keep CPU allocation/free API aggregate was **22.174→0.022 ms**, 6→4 events per call; sync events 2→1; GPU activity-span gap **12.139→0.067 ms**. Instrumented scoped observations are not an additive end-to-end breakdown or proof of causation. Raw Nsys reports, SQLite, capture/trace/stats/timeline logs and NVTX binary hash are preserved. Profiling binary excluded from repository, not its hash or modified profiling source. No Judge, main merge, kernel edits, or repeated retries.
