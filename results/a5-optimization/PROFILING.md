# a5 — Wide-range FP64

## Evidence and bottleneck assessment
- Captures: a17 and a20; missing a18/a19. a17 Nsys: reference GEMM 727.541 ms (47.8%), `compact_tiles` 652.723 ms (42.8%), `pack_norm` 71.975 ms (4.7%), generation 59.174 ms (3.9%). a20 reference 363.581 ms (48.4%), compact 316.084 ms (42.1%), pack_norm 54.209 ms (7.2%). Reference and candidate are both major timeline portions.
- NCU compact kernel a17: 163.01 ms, SM busy 29.59%, occupancy 24.90%, DRAM 24.55%, 433.29 GB/s. a20: 79.42 ms, SM busy 23.99%, occupancy 24.83%, DRAM 11.52%, 203.24 GB/s. Consistent low occupancy/SM utilization and low DRAM saturation support an underutilization/latency or compute-issue ceiling, not a memory-bandwidth ceiling.
- Repeats demonstrate dispatch sensitivity: adaptive-int candidate a17 5.56% slower, a20 5.97% faster; a18 4.88% faster; a19 int7-stream 7.39% faster; category mix of tested repeats is not a full total. Profiling only a17/a20 cannot settle those differences.

## Limits / missing
No a18/a19 profiles, and no separate phase captures for digit selection/conversion. The Nsight Systems trace reports aggregate kernels but not CPU preprocessing wall time.
