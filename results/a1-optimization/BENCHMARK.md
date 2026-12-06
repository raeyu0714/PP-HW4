# a1-native-tensor

**Scope:** raw screen candidate runs and three paired repeat logs for each of the repeated candidate/case comparisons. Paired ratio is candidate ms / baseline ms; lower is faster. Category sums are sums of independent medians over only listed, valid paired cases; partial coverage is not a full-category benchmark.

## Initial screening
- a01 `v4_native_async`: screen valid=1 (valid); AC 1.255 ms → AC 1.200 ms; ratio=0.9561752988047809; err=4.287e-07.
- a02 `v4_native_async`: screen valid=1 (valid); AC 7.790 ms → AC 7.145 ms; ratio=0.917201540436457; err=6.806e-07.
- a03 `v4_native_group`: screen valid=0 (same dispatch as baseline); AC 3.773 ms → AC 6.717 ms; ratio=NA; err=2.940e-05.
- a03 `v4_native_async`: screen valid=1 (valid); AC 3.911 ms → AC 3.693 ms; ratio=0.9442597801073894; err=2.940e-05.
- a04 `v3_ptx_swizzle`: screen valid=1 (valid); AC 0.407 ms → AC 0.409 ms; ratio=1.0049140049140048; err=2.531e-04.
- a04 `v3_ptx_async`: screen valid=0 (same dispatch as baseline); AC 0.412 ms → AC 0.407 ms; ratio=NA; err=2.531e-04.
- a04 `v4_native64x32`: screen valid=1 (valid); AC 0.412 ms → AC 0.397 ms; ratio=0.9635922330097089; err=2.531e-04.

## Paired repeat summary
- a04: n=2/3; baseline median 0.426500 ms, candidate median 0.427000 ms; median paired ratio 1.001521 (-0.15% speedup); dispatch v3_ptx_swizzle; mixed; inspect row counts.
- SUM_TESTED_CASE_MEDIANS_PARTIAL_SCREENED_CASE_COVERAGE: n=2/3; baseline median 0.426500 ms, candidate median 0.427000 ms; median paired ratio 1.001172 (-0.12% speedup); dispatch case-level; see rows; PARTIAL: not full category total; cases=a04.
- a04: n=3/3; baseline median 0.448000 ms, candidate median 0.467000 ms; median paired ratio 0.970183 (2.98% speedup); dispatch v4_native64x32; AC.
- SUM_TESTED_CASE_MEDIANS_PARTIAL_SCREENED_CASE_COVERAGE: n=3/3; baseline median 0.448000 ms, candidate median 0.467000 ms; median paired ratio 1.042411 (-4.24% speedup); dispatch case-level; see rows; PARTIAL: not full category total; cases=a04.
- a01: n=3/3; baseline median 1.178000 ms, candidate median 1.119000 ms; median paired ratio 0.958869 (4.11% speedup); dispatch v4_native_async; AC.
- a02: n=3/3; baseline median 7.928000 ms, candidate median 7.234000 ms; median paired ratio 0.915001 (8.50% speedup); dispatch v4_native_async; AC.
- a03: n=3/3; baseline median 3.852000 ms, candidate median 3.663000 ms; median paired ratio 0.946243 (5.38% speedup); dispatch v4_native_async; AC.
- SUM_TESTED_CASE_MEDIANS_PARTIAL_SCREENED_CASE_COVERAGE: n=9/9; baseline median 12.958000 ms, candidate median 12.016000 ms; median paired ratio 0.927304 (7.27% speedup); dispatch case-level; see rows; PARTIAL: not full category total; cases=a01,a02,a03.

## Provisional measurement interpretation
- Candidate screening is descriptive, not selection proof: initial pairs include different timings/build paths, and repeats only address the explicitly repeated pairs. Do not rank non-repeated candidate options from initial trials alone.
- No kernel-level bottleneck is established by wall-clock pairs. Use these numbers to prioritize profiling; verify actual dispatch and separate host/preprocess/compute/postprocess costs with Nsight Systems, then profile the executed kernel.
- NVML initialization reported a driver/library mismatch in raw logs; GPU clock/power stability is not verified. Each recorded repeat is a successful benchmark result only when its `RESULT` is AC and paired trace confirms intended dispatch.
