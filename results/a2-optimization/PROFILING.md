# a2 — Reduced precision

## Evidence and bottleneck assessment
- Captures: a05 and a08 only. For a05, Nsight Systems attributes 823.669 ms (92.9%) to `k_ref_gemm<float>`; intended reduced-precision rectangular GEMM totals 38.134 ms (4.3%), with `pack_vectors` 12.190 ms (1.4%). For a08, reference 823.843 ms (90.1%), candidate GEMM 53.929 ms (5.9%), pack 24.351 ms (2.7%). These are reference-judging traces, not candidate wall-clock timings.
- NCU on actual rectangular kernels: a05 9.56 ms, SM busy 78.25%, occupancy 82.50%, DRAM throughput 15.09%, memory throughput 266.27 GB/s; a08 13.51 ms, SM busy 82.03%, occupancy 82.63%, DRAM 10.67%, 188.29 GB/s. Low DRAM pressure with high SM utilization argues against bandwidth-bound GEMM; focus on compute/issue and conversion/packing overhead. Packing is separately material (12.2/24.4 ms in Nsys aggregate).
- Benchmarks agree on adverse outcomes for tested segmented/budgeted candidates: a05 segmented repeat 16.681 vs baseline 13.818 ms (+20.7%); a08 mixed3-segmented 29.652 vs 19.583 ms (+51.4%). Profiling suggests these routes add work, but does not prove which stage causes wall-time regression.

## Limits / missing
Only a05, a08 captured; a06/a07 missing. NCU reports kernel duration in profiled (instrumented) replay, distinct from Nsys aggregate and benchmark wall time; do not sum across tools.
