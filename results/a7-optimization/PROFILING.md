# a7 — Irregular

## Evidence and bottleneck assessment
- Captures: a26–a28; missing a25. a26 Nsys reference 103.177 ms (92%), candidate rectangular tiles 6.005 ms (5.4%); NCU candidate 1.53 ms, occupancy 63.66%, SM busy 49.09%, DRAM 3.76%, 66.32 GB/s. Low DRAM suggests not bandwidth-bound; reference dominates trace.
- a27 Nsys candidate integer compact kernel 5.318 ms (40.1%), reference 3.171 ms (23.9%), generator 2.229 ms (16.8%), `pack_norm` 1.988 ms (15%). NCU actual compact kernel 1.40 ms, occupancy 24.25%, SM busy 16.31%, DRAM 1.99%, 35.09 GB/s: markedly underutilized and likely grid/latency/compute issue rather than bandwidth ceiling. This aligns with irregular route sensitivity but is not causal proof.
- a28 PTX GEMM Nsys 0.975 ms (34.7%); reference 0.875 ms. NCU PTX tile 297.47 us, occupancy 8.33%, SM busy 2.75%, DRAM 6.50%, 114.77 GB/s. Very low occupancy/SM activity points to poor work supply/launch-granularity or stalls. This tiny irregular case also has separate packing (0.139 ms).
- Repeat numbers: a26 native64x64 0.47% faster and native_async 2.01%; a27 adaptive-int 3.25% slower, reg_fp64 49.78% slower; a28 PTX swizzle 7.95% slower. Strong per-path variation.

## Limits / missing
a25 capture missing. Tiny-case sub-ms Nsys totals and instrumented NCU may be sensitive to profiling overhead; use performance repeats for wall-clock outcomes, not NCU durations.
