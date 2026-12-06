# a1 — Native tensor / bfloat16

## Evidence and bottleneck assessment
- Captures: Nsight Systems + NCU exist for a02 and a04; no captures found for a01/a03. a02's Nsight Systems kernel summary includes **820.059 ms `k_ref_gemm<__half>` (90.2%)**, **48.933 ms generator (5.4%)**, and intended rectangular tensor kernel **32.220 ms (3.5%, four launches)**. The reference—not candidate—is overwhelmingly consuming captured kernel time, so don't mistake the 820 ms for candidate GEMM.
- a02 NCU targeted actual rectangular tensor GEMM: 8.14 ms, SM busy 74.15%, occupancy 65.80%, DRAM throughput 17.63%, memory throughput 311.19 GB/s. This supports neither a DRAM-bound diagnosis nor full saturation; candidate computation/issue throughput is more plausible, but NCU utilization metrics alone do not prove a specific limiter.
- a04 timeline has `k_ref_gemm<bf16>` 12.848 ms (73.8%), generator 3.124 ms (18.0%), candidate `ptx_tiles` 0.818 ms (4.7%). NCU profiles PTX tile 213.73 us (SM busy 49.60%, occupancy 75.53%, DRAM 4.47%) and `pack_native16` separately (12.26 us). Tiny case visible overhead is much more likely launch/validation-side than GEMM bandwidth.

## Limits / missing
Only 2 of 4 cases captured, and profiles use judge executions with substantial reference validation kernels. Missing captures: a01, a03. NCU CSV is the actual kernel capture; use Nsys summary attribution only as total instrumented kernel duration, not candidate-only runtime. Existing benchmark data shows async repeat gains on a01-a03 (4.11/8.50/5.38%) but a04 swizzle is neutral and native64x32 repeat regresses; do not generalize from profile subset.
