# a5-wide-range-fp64

**Scope:** raw screen candidate runs and three paired repeat logs for each of the repeated candidate/case comparisons. Paired ratio is candidate ms / baseline ms; lower is faster. Category sums are sums of independent medians over only listed, valid paired cases; partial coverage is not a full-category benchmark.

## Initial screening
- a18 `v3_adaptive_int`: screen valid=1 (valid); AC 26.663 ms → AC 25.490 ms; ratio=0.9560064508869969; err=3.102e-15.
- a19 `v4_int7_stream`: screen valid=1 (valid); AC 26.791 ms → AC 24.997 ms; ratio=0.9330372139897727; err=6.332e-15.
- a17 `v3_adaptive_int`: screen valid=1 (valid); AC 188.098 ms → AC 199.808 ms; ratio=1.0622547820816808; err=5.938e-17.
- a17 `v4_adaptive_int`: screen valid=1 (valid); AC 184.402 ms → AC 186.493 ms; ratio=1.0113393564061128; err=5.938e-17.
- a20 `v3_adaptive_int`: screen valid=1 (valid); AC 90.236 ms → AC 83.101 ms; ratio=0.9209295624806063; err=6.856e-16.
- a20 `v4_adaptive_int`: screen valid=1 (valid); AC 89.007 ms → AC 90.203 ms; ratio=1.0134371453930588; err=6.856e-16.

## Paired repeat summary
- a17: n=3/3; baseline median 188.202000 ms, candidate median 198.808000 ms; median paired ratio 1.055648 (-5.56% speedup); dispatch v3_adaptive_int8; AC.
- a18: n=3/3; baseline median 25.672000 ms, candidate median 23.064000 ms; median paired ratio 0.951250 (4.88% speedup); dispatch v3_adaptive_int7; AC.
- a20: n=3/3; baseline median 98.526000 ms, candidate median 92.516000 ms; median paired ratio 0.940300 (5.97% speedup); dispatch v3_adaptive_int7; AC.
- SUM_TESTED_CASE_MEDIANS_PARTIAL_SCREENED_CASE_COVERAGE: n=9/9; baseline median 312.400000 ms, candidate median 314.388000 ms; median paired ratio 1.006364 (-0.64% speedup); dispatch case-level; see rows; PARTIAL: not full category total; cases=a17,a18,a20.
- a17: n=3/3; baseline median 187.882000 ms, candidate median 190.635000 ms; median paired ratio 1.014653 (-1.47% speedup); dispatch v4_adaptive_int8; AC.
- a20: n=3/3; baseline median 97.567000 ms, candidate median 100.003000 ms; median paired ratio 1.024967 (-2.50% speedup); dispatch v4_adaptive_int7; AC.
- SUM_TESTED_CASE_MEDIANS_PARTIAL_SCREENED_CASE_COVERAGE: n=6/6; baseline median 285.449000 ms, candidate median 290.638000 ms; median paired ratio 1.018178 (-1.82% speedup); dispatch case-level; see rows; PARTIAL: not full category total; cases=a17,a20.
- a19: n=3/3; baseline median 26.925000 ms, candidate median 24.942000 ms; median paired ratio 0.926054 (7.39% speedup); dispatch v4_int7_stream; AC.
- SUM_TESTED_CASE_MEDIANS_PARTIAL_SCREENED_CASE_COVERAGE: n=3/3; baseline median 26.925000 ms, candidate median 24.942000 ms; median paired ratio 0.926351 (7.36% speedup); dispatch case-level; see rows; PARTIAL: not full category total; cases=a19.

## Provisional measurement interpretation
- Candidate screening is descriptive, not selection proof: initial pairs include different timings/build paths, and repeats only address the explicitly repeated pairs. Do not rank non-repeated candidate options from initial trials alone.
- No kernel-level bottleneck is established by wall-clock pairs. Use these numbers to prioritize profiling; verify actual dispatch and separate host/preprocess/compute/postprocess costs with Nsight Systems, then profile the executed kernel.
- NVML initialization reported a driver/library mismatch in raw logs; GPU clock/power stability is not verified. Each recorded repeat is a successful benchmark result only when its `RESULT` is AC and paired trace confirms intended dispatch.
