# a3-fp32-accuracy

**Scope:** raw screen candidate runs and three paired repeat logs for each of the repeated candidate/case comparisons. Paired ratio is candidate ms / baseline ms; lower is faster. Category sums are sums of independent medians over only listed, valid paired cases; partial coverage is not a full-category benchmark.

## Initial screening
- a09 `v4_fp32_8x4`: screen valid=0 (same dispatch as baseline); AC 27.628 ms → AC 27.628 ms; ratio=NA; err=2.781e-07.
- a09 `v4_mixed3`: screen valid=1 (valid); AC 28.196 ms → AC 28.826 ms; ratio=1.022343594836147; err=7.175e-07.
- a10 `v4_fp32_8x4`: screen valid=0 (same dispatch as baseline); AC 14.165 ms → AC 14.195 ms; ratio=NA; err=2.470e-07.
- a10 `v4_mixed3`: screen valid=1 (valid); AC 14.197 ms → AC 18.237 ms; ratio=1.284567162076495; err=9.410e-07.
- a11 `v4_fp32_8x4`: screen valid=0 (same dispatch as baseline); AC 42.528 ms → AC 43.037 ms; ratio=NA; err=2.744e-07.
- a11 `v4_mixed3`: screen valid=1 (valid); AC 41.607 ms → AC 28.394 ms; ratio=0.6824332444059894; err=8.576e-07.
- a11 `v4_mixed3_seg`: screen valid=1 (valid); AC 42.650 ms → AC 30.488 ms; ratio=0.714841735052755; err=2.257e-08.
- a12 `v4_fp32_8x4`: screen valid=0 (same dispatch as baseline); AC 11.599 ms → AC 11.601 ms; ratio=NA; err=2.672e-07.
- a12 `v4_mixed3`: screen valid=1 (valid); AC 11.598 ms → AC 13.348 ms; ratio=1.15088808415244; err=5.944e-07.

## Paired repeat summary
- a09: n=3/3; baseline median 28.855000 ms, candidate median 28.672000 ms; median paired ratio 0.993658 (0.63% speedup); dispatch v4_mixed3; AC.
- a10: n=3/3; baseline median 13.986000 ms, candidate median 17.985000 ms; median paired ratio 1.285929 (-28.59% speedup); dispatch v4_mixed3; AC.
- a11: n=3/3; baseline median 41.140000 ms, candidate median 30.678000 ms; median paired ratio 0.745698 (25.43% speedup); dispatch v4_mixed3; AC.
- a12: n=3/3; baseline median 11.362000 ms, candidate median 13.170000 ms; median paired ratio 1.158863 (-15.89% speedup); dispatch v4_mixed3; AC.
- SUM_TESTED_CASE_MEDIANS_FULL_SCREENED_CASE_COVERAGE: n=12/12; baseline median 95.343000 ms, candidate median 90.505000 ms; ratio of independently summed case medians 0.949257 (5.07% less time); dispatch case-level; see rows; full category case coverage; cases=a09,a10,a11,a12.
- a11: n=3/3; baseline median 41.392000 ms, candidate median 30.286000 ms; median paired ratio 0.733744 (26.63% speedup); dispatch v4_mixed3_seg; AC.
- SUM_TESTED_CASE_MEDIANS_PARTIAL_SCREENED_CASE_COVERAGE: n=3/3; baseline median 41.392000 ms, candidate median 30.286000 ms; median paired ratio 0.731687 (26.83% speedup); dispatch case-level; see rows; PARTIAL: not full category total; cases=a11.

## Provisional measurement interpretation
- Candidate screening is descriptive, not selection proof: initial pairs include different timings/build paths, and repeats only address the explicitly repeated pairs. Do not rank non-repeated candidate options from initial trials alone.
- No kernel-level bottleneck is established by wall-clock pairs. Use these numbers to prioritize profiling; verify actual dispatch and separate host/preprocess/compute/postprocess costs with Nsight Systems, then profile the executed kernel.
- NVML initialization reported a driver/library mismatch in raw logs; GPU clock/power stability is not verified. Each recorded repeat is a successful benchmark result only when its `RESULT` is AC and paired trace confirms intended dispatch.
