# a4 — Strict FP64

## Evidence and bottleneck assessment
- Captures: a14, a16; missing a13, a15. a14 Nsys reference GEMM 725.639 ms (47.8%), integer `compact_tiles` 654.215 ms (43.1%, 4 instances), `pack_norm` 72.018 ms (4.7%). a16: reference 11.423 ms (39.8%), compact kernel 8.312 ms (29.0%), pack_norm 4.981 ms (17.3%), generation 3.294 ms (11.5%). Small case preprocessing/packing is proportionally significant.
- NCU actual compact integer kernel a14: 164.16 ms, SM busy 29.57%, occupancy 24.90%, DRAM throughput 24.38%, 430.25 GB/s. a16: 2.15 ms, SM busy 35.14%, occupancy 24.70%, DRAM 1.97%, 34.70 GB/s. Low occupancy and low SM busy indicate underfilled/latency/issue-limited behavior rather than DRAM saturation; profile details do not identify which specific source instruction causes it.
- Candidate strict-int repeats are mixed/negative: a13 3.86% faster, a14 5.95% slower, a15 2.45% slower, a16 14.07% slower; full covered median-sum result is 4.59% slower. Pack/norm work is substantial, especially a16.

## Limits / missing
No captures a13/a15; these two profiled cases cannot explain all category behavior. Captures include validation/reference path; NCU metric duration is not benchmark wall time.
