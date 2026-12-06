# a3 — FP32 accuracy / mixed precision

## Evidence and bottleneck assessment
- Captures cover a09, a11 baseline and a11 mixed3. Missing: a10, a12 and a11 mixed3-segmented. Nsys a09: reference GEMM 823.138 ms (86.4%); SIMT FP32 candidate 117.124 ms (12.3%). a11 baseline: reference 726.573 ms (79.0%), SIMT candidate 167.115 ms (18.2%), range kernel 8.785 ms. a11 mixed3: reference 725.826 ms (85.9%), candidate rectangular tile 86.925 ms (10.3%), pack 15.605 ms (1.8%).
- a09 NCU actual SIMT GEMM: 28.10 ms, SM busy 64.43%, compute-throughput 84.05%, occupancy 49.06%, DRAM throughput 55.45%, 978.56 GB/s. This has meaningful memory traffic and compute pressure; not a simple bandwidth-only kernel. a11 baseline NCU: 40.09 ms; DRAM 79.12%, occupancy 49.14%. a11 mixed3 NCU: 22.25 ms, SM busy 88.59%, occupancy 66.21%, DRAM 12.98%, 229 GB/s—much less DRAM pressure than baseline, consistent with reduced representation traffic.
- Repeat summary: mixed3 a09 nearly neutral (0.63% faster), a10 28.59% slower, a11 25.43% faster, a12 15.89% slower; partial-case summed medians show 5.07% aggregate improvement, not robust uniform benefit. Nsys evidence at a11 indicates candidate kernel/pack contribution falls vs baseline, but full end-to-end effects vary by case.

## Limits / missing
Three captures cover only 2 cases and one candidate route. Actual-kernel comparisons are only within case; shape differences make cross-case metric ranking invalid. Judge reference kernel dominates all timelines.
