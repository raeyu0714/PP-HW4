# a8 — Batched

## Evidence and bottleneck assessment
- Captures: a29, a31, a32; missing a30. a29 timeline generator 6.141 ms (53.4%, 8 launches), reference 1.638 ms, error check 1.334 ms, batched GEMM 0.919 ms (8%). a32: reference 3.248 ms (41.3%), batched GEMM 1.666 ms (21.2%), error check 1.441 ms (18.3%), generation 0.749 ms. In judge trace, generation/validation exceed candidate batched GEMM, so harness overhead dominates the full-process trace; this does not establish that launch overhead dominates the timed GEMM call.
- NCU batched kernels: a29 276.06 us, occupancy 72.12%, SM busy 34.82%, DRAM 13.87%, 244.82 GB/s; a32 472.29 us, occupancy 72.30%, SM busy 37.96%, DRAM 6.27%, 110.73 GB/s. Not DRAM saturated; batch-level work supply / compute utilization more plausible than memory ceiling.
- a31 timeline: norms 1.796 ms (25.8%), reference 1.641 (23.6%), error check 1.309 (18.8%), generator 1.136 (16.3%), candidate SIMT GEMM 0.532 (7.6%). NCU candidate 145.31 us, occupancy 94.59%, SM busy 60.67%, compute throughput 87.98%, DRAM throughput 66.77%. High compute and DRAM activity together; no single bottleneck conclusion. Benchmark shows auto3 on a31 51.85% slower, driving full category repeat medians 5.08% slower despite a30 speedup 10.20%.

## Limits / missing
a30 absent. Nsys traces contain judge generator/reference/validation, so attribute candidate kernel separately. All conclusions apply to sampled cases and one captured binary per case, not every batch size.
