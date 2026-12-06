# A8: Batched attention-like shapes — isolated optimization track

Base: 8d0333d071a7dd0436aace40a19d5d1f18fb444c (official 32/32 AC, 749.067 ms aggregate). Category baseline: **0.812 ms** for a29 a30 a31 a32. HW4-a performance is category-ranked, then averaged; no official percentile or points inferred. Main is untouched.

## Hypothesis
Improve small GEMM throughput and reusable device primitives for HW4-b.

## Phase 0: reproduce and profile
a29 and a32 native batched paths, a31 FP32; Nsys overhead and NCU per-kernel.

Metrics: Per-matrix throughput, launch overhead, shared and register pressure, tensor pipe, global output bandwidth.

Use original official driver and the frozen judge mode as baseline. Follow cuda-code-skill's write/validate/profile/analyze loop, NCU for bottleneck and Nsys for whole-call work. NVML mismatch was observed; record failure instead of claiming stable clocks. Compare pair ratios within one GPU4 allocation, alternate order and keep raw logs.

## Phase 1: existing-candidate screen
Run from a user-owned built course directory:
```bash
bash /path/to/PP-HW4/scripts/category_bench.sh
TRIALS=3 bash /path/to/PP-HW4/scripts/category_bench.sh
```
First run defaults to one trial per row, then rerun promising pairs only by filtering CASE_FILTER/MODE_FILTER. Set GPU4 placement/locking according to the local course environment; the script requests one GPU and a five-minute Slurm allocation per pair, but does not hard-code a node. Log actual node/GPU. Driver exit alone does not certify correctness: inspect numerical result and actual dispatch, including fallback. Existing modes are not newly implemented optimizations.

| Case (benchmark only) | Candidate | Baseline |
|---|---|---|
| a29 | `auto3` | judge |
| a29 | `v4_batch_warp` | judge |
| a30 | `auto3` | judge |
| a30 | `v4_batch_warp` | judge |
| a31 | `v4_batch_fp32` | judge |
| a31 | `auto3` | judge |
| a32 | `auto3` | judge |
| a32 | `v4_batch_warp` | judge |

## Phase 2: new optimization experiments
Compare existing V2 native path versus independent warp tiles; investigate multi-matrix CTA, register-resident fragments and direct epilogue. Refactor shared main tensor primitives into self-contained gemm_device.cuh for attention; no private GEMM code in attn.cu.

The student must implement and understand new assessed CUDA code in accordance with Section 9. Keep each experiment independently reviewable; do not change main or substitute third-party GEMM code. No new assessed kernels are implemented in this setup commit.

## Validation
Batch count/strides, non-contiguous batch, odd tiles, beta=1, alpha scaling, low dtype/FP32, 1 GiB combined workspace for HW4-b.

Record raw output, actual path, median/variation and normalized error. Run independent cases from README format before promotion. For category score, compare sums over all public cases, not only the fastest case; failed cases count as 2x their limit in grading. Confirm no regression in other categories before integrating. Require two consecutive rounds below 2% improvement or no supported high-priority hypothesis to stop; a first regression is not proof of convergence. Respect bounded GPU budget and no concurrent conflicting profiling.

## Artifacts
Use results/a8-optimization/ for category results (include source SHA, GPU, timing, trace, NCU/Nsys and comparison). This is a research branch, not a judge-ready new implementation. No GPU execution has been performed here.
