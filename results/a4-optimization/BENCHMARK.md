# a4-strict-fp64

**Scope:** raw screen candidate runs and three paired repeat logs for each of the repeated candidate/case comparisons. Paired ratio is candidate ms / baseline ms; lower is faster. Category sums are sums of independent medians over only listed, valid paired cases; partial coverage is not a full-category benchmark.

## Initial screening
- a16 `v3_adaptive_int`: screen valid=1 (valid); AC 3.944 ms → AC 4.536 ms; ratio=1.150101419878296; err=9.487e-17.
- a16 `v4_adaptive_int`: screen valid=1 (valid); AC 3.963 ms → AC 4.155 ms; ratio=1.048448145344436; err=9.487e-17.
- a16 `v4_fused_int_stream`: screen valid=0 (same dispatch as baseline); AC 3.940 ms → AC 4.296 ms; ratio=NA; err=9.487e-17.
- a13 `v3_adaptive_int`: screen valid=1 (valid); AC 26.614 ms → AC 25.592 ms; ratio=0.9615991583377169; err=4.809e-16.
- a14 `v3_adaptive_int`: screen valid=1 (valid); AC 188.300 ms → AC 199.728 ms; ratio=1.0606903876792353; err=6.235e-17.
- a14 `v4_adaptive_int`: screen valid=1 (valid); AC 188.052 ms → AC 190.722 ms; ratio=1.0141982004977348; err=6.235e-17.
- a15 `v3_adaptive_int`: screen valid=1 (valid); AC 25.656 ms → AC 24.099 ms; ratio=0.9393124415341441; err=7.892e-14.

## Paired repeat summary
- a13: n=3/3; baseline median 26.860000 ms, candidate median 25.823000 ms; median paired ratio 0.961392 (3.86% speedup); dispatch v3_adaptive_int7; AC.
- a14: n=3/3; baseline median 187.707000 ms, candidate median 198.778000 ms; median paired ratio 1.059545 (-5.95% speedup); dispatch v3_adaptive_int8; AC.
- a15: n=3/3; baseline median 26.166000 ms, candidate median 26.806000 ms; median paired ratio 1.024459 (-2.45% speedup); dispatch v3_adaptive_int6; AC.
- a16: n=3/3; baseline median 3.974000 ms, candidate median 4.539000 ms; median paired ratio 1.140739 (-14.07% speedup); dispatch v3_adaptive_int8; AC.
- SUM_TESTED_CASE_MEDIANS_FULL_SCREENED_CASE_COVERAGE: n=12/12; baseline median 244.707000 ms, candidate median 255.946000 ms; ratio of independently summed case medians 1.045928 (4.59% more time); dispatch case-level; see rows; full category case coverage; cases=a13,a14,a15,a16.
- a14: n=3/3; baseline median 188.140000 ms, candidate median 190.662000 ms; median paired ratio 1.007975 (-0.80% speedup); dispatch v4_adaptive_int8; AC.
- a16: n=3/3; baseline median 3.965000 ms, candidate median 4.157000 ms; median paired ratio 1.047919 (-4.79% speedup); dispatch v4_adaptive_int8; AC.
- SUM_TESTED_CASE_MEDIANS_PARTIAL_SCREENED_CASE_COVERAGE: n=6/6; baseline median 192.105000 ms, candidate median 194.819000 ms; median paired ratio 1.014128 (-1.41% speedup); dispatch case-level; see rows; PARTIAL: not full category total; cases=a14,a16.

## Provisional measurement interpretation
- Candidate screening is descriptive, not selection proof: initial pairs include different timings/build paths, and repeats only address the explicitly repeated pairs. Do not rank non-repeated candidate options from initial trials alone.
- No kernel-level bottleneck is established by wall-clock pairs. Use these numbers to prioritize profiling; verify actual dispatch and separate host/preprocess/compute/postprocess costs with Nsight Systems, then profile the executed kernel.
- NVML initialization reported a driver/library mismatch in raw logs; GPU clock/power stability is not verified. Each recorded repeat is a successful benchmark result only when its `RESULT` is AC and paired trace confirms intended dispatch.
