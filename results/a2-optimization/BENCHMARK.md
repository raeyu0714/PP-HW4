# a2-reduced-precision

**Scope:** raw screen candidate runs and three paired repeat logs for each of the repeated candidate/case comparisons. Paired ratio is candidate ms / baseline ms; lower is faster. Category sums are sums of independent medians over only listed, valid paired cases; partial coverage is not a full-category benchmark.

## Initial screening
- a05 `v4_scaled`: screen valid=0 (same dispatch as baseline); AC 14.170 ms → AC 14.183 ms; ratio=NA; err=1.841e-05.
- a05 `v4_scaled_seg`: screen valid=1 (valid); AC 13.864 ms → AC 16.757 ms; ratio=1.208669936526255; err=1.827e-05.
- a06 `v4_scaled`: screen valid=0 (same dispatch as baseline); AC 14.511 ms → AC 14.435 ms; ratio=NA; err=1.650e-05.
- a07 `v4_scaled`: screen valid=0 (same dispatch as baseline); AC 2.649 ms → AC 2.646 ms; ratio=NA; err=2.333e-05.
- a08 `v4_scaled_budget`: screen valid=0 (same dispatch as baseline); AC 21.320 ms → AC 18.236 ms; ratio=NA; err=1.766e-05.
- a08 `v4_mixed3_seg`: screen valid=1 (valid); AC 21.436 ms → AC 30.489 ms; ratio=1.4223269266654226; err=2.260e-08.

## Paired repeat summary
- a08: n=3/3; baseline median 19.583000 ms, candidate median 29.652000 ms; median paired ratio 1.515345 (-51.53% speedup); dispatch v4_mixed3_seg; AC.
- SUM_TESTED_CASE_MEDIANS_PARTIAL_SCREENED_CASE_COVERAGE: n=3/3; baseline median 19.583000 ms, candidate median 29.652000 ms; median paired ratio 1.514170 (-51.42% speedup); dispatch case-level; see rows; PARTIAL: not full category total; cases=a08.
- a05: n=3/3; baseline median 13.818000 ms, candidate median 16.681000 ms; median paired ratio 1.215349 (-21.53% speedup); dispatch v4_scaled_seg; AC.
- SUM_TESTED_CASE_MEDIANS_PARTIAL_SCREENED_CASE_COVERAGE: n=3/3; baseline median 13.818000 ms, candidate median 16.681000 ms; median paired ratio 1.207194 (-20.72% speedup); dispatch case-level; see rows; PARTIAL: not full category total; cases=a05.

## Provisional measurement interpretation
- Candidate screening is descriptive, not selection proof: initial pairs include different timings/build paths, and repeats only address the explicitly repeated pairs. Do not rank non-repeated candidate options from initial trials alone.
- No kernel-level bottleneck is established by wall-clock pairs. Use these numbers to prioritize profiling; verify actual dispatch and separate host/preprocess/compute/postprocess costs with Nsight Systems, then profile the executed kernel.
- NVML initialization reported a driver/library mismatch in raw logs; GPU clock/power stability is not verified. Each recorded repeat is a successful benchmark result only when its `RESULT` is AC and paired trace confirms intended dispatch.
