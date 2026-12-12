# HW4-b R1 GPU4 local benchmark

- Source commit `e57ef7e11c8d9b666a7b91f0a1385c09bf7e18b8`; CUDA 13.3, RTX 5090, official starter copy and original Makefile. Source/binary SHA and Makefile SHA are under `evidence/provenance/`.
- One single-GPU Slurm allocation, b01–b28 once each: **28/28 AC**, every invocation exit 0. Sum of 28 reported case medians **50.308 ms**. This is a local sum of rounded results, not an official Judge score; no HW4-b Judge was sent and no baseline comparison was run.
- 450 host online/split attention comparisons and warp arithmetic checks passed; these do not substitute for GPU correctness on unseen cases. Original case hashes, per-case logs, runner and build log are preserved.
- `case_samples.csv` includes printed individual timing/error samples; `evidence/attention/summary.csv` contains the exact reported verdicts and medians.
