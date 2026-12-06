# a8-batched

**Scope:** raw screen candidate runs and three paired repeat logs for each of the repeated candidate/case comparisons. Paired ratio is candidate ms / baseline ms; lower is faster. Category sums are sums of independent medians over only listed, valid paired cases; partial coverage is not a full-category benchmark.

## Initial screening
- a29 `auto3`: screen valid=1 (valid); AC 0.196 ms → AC 0.191 ms; ratio=0.9744897959183674; err=1.550e-07.
- a29 `v4_batch_warp`: screen valid=0 (same dispatch as baseline); AC 0.198 ms → AC 0.197 ms; ratio=NA; err=1.550e-07.
- a30 `auto3`: screen valid=1 (valid); AC 0.197 ms → AC 0.173 ms; ratio=0.8781725888324872; err=1.051e-07.
- a30 `v4_batch_warp`: screen valid=0 (same dispatch as baseline); AC 0.196 ms → AC 0.199 ms; ratio=NA; err=1.051e-07.
- a31 `v4_batch_fp32`: screen valid=0 (same dispatch as baseline); AC 0.136 ms → AC 0.137 ms; ratio=NA; err=2.446e-07.
- a31 `auto3`: screen valid=1 (valid); AC 0.136 ms → AC 0.206 ms; ratio=1.514705882352941; err=2.446e-07.
- a32 `auto3`: screen valid=1 (valid); AC 0.363 ms → AC 0.358 ms; ratio=0.9862258953168044; err=1.920e-04.
- a32 `v4_batch_warp`: screen valid=0 (same dispatch as baseline); AC 0.363 ms → AC 0.362 ms; ratio=NA; err=1.920e-04.

## Paired repeat summary
- a29: n=3/3; baseline median 0.194000 ms, candidate median 0.191000 ms; median paired ratio 0.984536 (1.55% speedup); dispatch v2_native64; AC.
- a30: n=3/3; baseline median 0.193000 ms, candidate median 0.175000 ms; median paired ratio 0.897959 (10.20% speedup); dispatch v2_native64; AC.
- a31: n=3/3; baseline median 0.135000 ms, candidate median 0.205000 ms; median paired ratio 1.518519 (-51.85% speedup); dispatch v3_small_fp32; AC.
- a32: n=3/3; baseline median 0.363000 ms, candidate median 0.359000 ms; median paired ratio 0.988981 (1.10% speedup); dispatch v2_native64; AC.
- SUM_TESTED_CASE_MEDIANS_FULL_SCREENED_CASE_COVERAGE: n=12/12; baseline median 0.885000 ms, candidate median 0.930000 ms; ratio of independently summed case medians 1.050847 (5.08% more time); dispatch case-level; see rows; full category case coverage; cases=a29,a30,a31,a32.

## Provisional measurement interpretation
- Candidate screening is descriptive, not selection proof: initial pairs include different timings/build paths, and repeats only address the explicitly repeated pairs. Do not rank non-repeated candidate options from initial trials alone.
- No kernel-level bottleneck is established by wall-clock pairs. Use these numbers to prioritize profiling; verify actual dispatch and separate host/preprocess/compute/postprocess costs with Nsight Systems, then profile the executed kernel.
- NVML initialization reported a driver/library mismatch in raw logs; GPU clock/power stability is not verified. Each recorded repeat is a successful benchmark result only when its `RESULT` is AC and paired trace confirms intended dispatch.
