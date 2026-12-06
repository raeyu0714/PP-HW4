# a7-irregular

**Scope:** raw screen candidate runs and three paired repeat logs for each of the repeated candidate/case comparisons. Paired ratio is candidate ms / baseline ms; lower is faster. Category sums are sums of independent medians over only listed, valid paired cases; partial coverage is not a full-category benchmark.

## Initial screening
- a25 `auto3`: screen valid=1 (valid); AC 0.007 ms → AC 0.008 ms; ratio=1.1428571428571428; err=9.901e-09.
- a26 `v4_native64x64`: screen valid=1 (valid); AC 1.490 ms → AC 1.482 ms; ratio=0.9946308724832215; err=5.789e-07.
- a26 `v4_native_async`: screen valid=1 (valid); AC 1.383 ms → AC 1.430 ms; ratio=1.0339840925524222; err=5.789e-07.
- a27 `auto3`: screen valid=1 (valid); AC 2.068 ms → AC 2.148 ms; ratio=1.0386847195357833; err=1.654e-16.
- a27 `reg`: screen valid=1 (valid); AC 2.059 ms → AC 3.079 ms; ratio=1.4953861097620205; err=4.628e-16.
- a28 `v3_ptx_swizzle`: screen valid=1 (valid); AC 0.601 ms → AC 0.643 ms; ratio=1.069883527454243; err=9.190e-05.
- a28 `v3_ptx_async`: screen valid=0 (same dispatch as baseline); AC 0.647 ms → AC 0.644 ms; ratio=NA; err=9.190e-05.

## Paired repeat summary
- a25: n=3/3; baseline median 0.008000 ms, candidate median 0.008000 ms; median paired ratio 1.000000 (0.00% speedup); dispatch skinny_dot_fp64; AC.
- a27: n=3/3; baseline median 2.054000 ms, candidate median 2.121000 ms; median paired ratio 1.032619 (-3.26% speedup); dispatch v3_adaptive_int8; AC.
- SUM_TESTED_CASE_MEDIANS_PARTIAL_SCREENED_CASE_COVERAGE: n=6/6; baseline median 2.062000 ms, candidate median 2.129000 ms; median paired ratio 1.032493 (-3.25% speedup); dispatch case-level; see rows; PARTIAL: not full category total; cases=a25,a27.
- a27: n=3/3; baseline median 2.055000 ms, candidate median 3.078000 ms; median paired ratio 1.498297 (-49.83% speedup); dispatch reg_fp64; AC.
- SUM_TESTED_CASE_MEDIANS_PARTIAL_SCREENED_CASE_COVERAGE: n=3/3; baseline median 2.055000 ms, candidate median 3.078000 ms; median paired ratio 1.497810 (-49.78% speedup); dispatch case-level; see rows; PARTIAL: not full category total; cases=a27.
- a28: n=3/3; baseline median 0.654000 ms, candidate median 0.706000 ms; median paired ratio 1.079511 (-7.95% speedup); dispatch v3_ptx_swizzle; AC.
- SUM_TESTED_CASE_MEDIANS_PARTIAL_SCREENED_CASE_COVERAGE: n=3/3; baseline median 0.654000 ms, candidate median 0.706000 ms; median paired ratio 1.079511 (-7.95% speedup); dispatch case-level; see rows; PARTIAL: not full category total; cases=a28.
- a26: n=3/3; baseline median 1.496000 ms, candidate median 1.489000 ms; median paired ratio 0.996651 (0.33% speedup); dispatch v4_native64x64; AC.
- SUM_TESTED_CASE_MEDIANS_PARTIAL_SCREENED_CASE_COVERAGE: n=3/3; baseline median 1.496000 ms, candidate median 1.489000 ms; median paired ratio 0.995321 (0.47% speedup); dispatch case-level; see rows; PARTIAL: not full category total; cases=a26.
- a26: n=3/3; baseline median 1.489000 ms, candidate median 1.459000 ms; median paired ratio 0.979181 (2.08% speedup); dispatch v4_native_async; AC.
- SUM_TESTED_CASE_MEDIANS_PARTIAL_SCREENED_CASE_COVERAGE: n=3/3; baseline median 1.489000 ms, candidate median 1.459000 ms; median paired ratio 0.979852 (2.01% speedup); dispatch case-level; see rows; PARTIAL: not full category total; cases=a26.

## Provisional measurement interpretation
- Candidate screening is descriptive, not selection proof: initial pairs include different timings/build paths, and repeats only address the explicitly repeated pairs. Do not rank non-repeated candidate options from initial trials alone.
- No kernel-level bottleneck is established by wall-clock pairs. Use these numbers to prioritize profiling; verify actual dispatch and separate host/preprocess/compute/postprocess costs with Nsight Systems, then profile the executed kernel.
- NVML initialization reported a driver/library mismatch in raw logs; GPU clock/power stability is not verified. Each recorded repeat is a successful benchmark result only when its `RESULT` is AC and paired trace confirms intended dispatch.
