# a6-skinny

**Scope:** raw screen candidate runs and three paired repeat logs for each of the repeated candidate/case comparisons. Paired ratio is candidate ms / baseline ms; lower is faster. Category sums are sums of independent medians over only listed, valid paired cases; partial coverage is not a full-category benchmark.

## Initial screening
- a21 `v4_gemv_vec`: screen valid=0 (same dispatch as baseline); AC 0.975 ms → AC 0.976 ms; ratio=NA; err=1.387e-09.
- a22 `reg`: screen valid=1 (valid); AC 14.952 ms → AC 14.963 ms; ratio=1.0007356875334403; err=3.494e-16.
- a22 `skinny`: screen valid=1 (valid); AC 14.950 ms → AC 36.355 ms; ratio=2.431772575250836; err=7.495e-17.
- a23 `auto3`: screen valid=1 (valid); AC 1.465 ms → AC 2.265 ms; ratio=1.546075085324232; err=1.047e-07.
- a23 `v4_shortk`: screen valid=0 (same dispatch as baseline); AC 1.393 ms → AC 1.399 ms; ratio=NA; err=1.047e-07.
- a24 `v4_longk128`: screen valid=1 (valid); AC 2.810 ms → AC 3.242 ms; ratio=1.1537366548042705; err=7.141e-09.
- a24 `v4_longk256`: screen valid=1 (valid); AC 2.823 ms → AC 2.816 ms; ratio=0.9975203684024088; err=4.663e-09.

## Paired repeat summary
- a23: n=2/3; baseline median 1.380500 ms, candidate median 2.248500 ms; median paired ratio 1.628896 (-62.89% speedup); dispatch v2_native64; mixed; inspect row counts.
- SUM_TESTED_CASE_MEDIANS_PARTIAL_SCREENED_CASE_COVERAGE: n=2/3; baseline median 1.380500 ms, candidate median 2.248500 ms; median paired ratio 1.628758 (-62.88% speedup); dispatch case-level; see rows; PARTIAL: not full category total; cases=a23.
- a22: n=3/3; baseline median 14.952000 ms, candidate median 14.953000 ms; median paired ratio 1.000067 (-0.01% speedup); dispatch reg_fp64; AC.
- SUM_TESTED_CASE_MEDIANS_PARTIAL_SCREENED_CASE_COVERAGE: n=3/3; baseline median 14.952000 ms, candidate median 14.953000 ms; median paired ratio 1.000067 (-0.01% speedup); dispatch case-level; see rows; PARTIAL: not full category total; cases=a22.
- a22: n=3/3; baseline median 14.947000 ms, candidate median 36.281000 ms; median paired ratio 2.427778 (-142.78% speedup); dispatch skinny_cols_fp64; AC.
- SUM_TESTED_CASE_MEDIANS_PARTIAL_SCREENED_CASE_COVERAGE: n=3/3; baseline median 14.947000 ms, candidate median 36.281000 ms; median paired ratio 2.427310 (-142.73% speedup); dispatch case-level; see rows; PARTIAL: not full category total; cases=a22.
- a24: n=3/3; baseline median 2.817000 ms, candidate median 3.247000 ms; median paired ratio 1.152645 (-15.26% speedup); dispatch v4_longk_split; AC.
- SUM_TESTED_CASE_MEDIANS_PARTIAL_SCREENED_CASE_COVERAGE: n=3/3; baseline median 2.817000 ms, candidate median 3.247000 ms; median paired ratio 1.152645 (-15.26% speedup); dispatch case-level; see rows; PARTIAL: not full category total; cases=a24.
- a24: n=3/3; baseline median 2.811000 ms, candidate median 2.810000 ms; median paired ratio 0.999289 (0.07% speedup); dispatch v4_longk_split; AC.
- SUM_TESTED_CASE_MEDIANS_PARTIAL_SCREENED_CASE_COVERAGE: n=3/3; baseline median 2.811000 ms, candidate median 2.810000 ms; median paired ratio 0.999644 (0.04% speedup); dispatch case-level; see rows; PARTIAL: not full category total; cases=a24.

## Provisional measurement interpretation
- Candidate screening is descriptive, not selection proof: initial pairs include different timings/build paths, and repeats only address the explicitly repeated pairs. Do not rank non-repeated candidate options from initial trials alone.
- No kernel-level bottleneck is established by wall-clock pairs. Use these numbers to prioritize profiling; verify actual dispatch and separate host/preprocess/compute/postprocess costs with Nsight Systems, then profile the executed kernel.
- NVML initialization reported a driver/library mismatch in raw logs; GPU clock/power stability is not verified. Each recorded repeat is a successful benchmark result only when its `RESULT` is AC and paired trace confirms intended dispatch.
