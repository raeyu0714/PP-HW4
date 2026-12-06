# A3: FP32-level accuracy — isolated optimization track

Base: 8d0333d071a7dd0436aace40a19d5d1f18fb444c (official 32/32 AC, 749.067 ms aggregate). Category baseline: **91.187 ms** for a09 a10 a11 a12. HW4-a performance is category-ranked, then averaged; no official percentile or points inferred. Main is untouched.

## Hypothesis
Select FP32 SIMT vs mixed tensor according to storage type and range.

## Phase 0: reproduce and profile
a09 simt_fp32 and a11 both FP64-storage FP32 path and mixed3 with packing.

Metrics: FP32 pipe, L1/TEX pressure, register/spills, DRAM bytes, tensor utilization, conversion cost.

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
| a09 | `v4_fp32_8x4` | judge |
| a09 | `v4_mixed3` | judge |
| a10 | `v4_fp32_8x4` | judge |
| a10 | `v4_mixed3` | judge |
| a11 | `v4_fp32_8x4` | judge |
| a11 | `v4_mixed3` | judge |
| a11 | `v4_mixed3_seg` | judge |
| a12 | `v4_fp32_8x4` | judge |
| a12 | `v4_mixed3` | judge |

## Phase 2: new optimization experiments
Explore FP32 preconversion of FP64 input and vector SIMT 128x64 / 8x8 with prefetch, versus mixed3. Prioritize a11-like storage class because measured mixed3 was 28.779 ms vs 42.702 ms paired FP32. Require full error validation before switching.

The student must implement and understand new assessed CUDA code in accordance with Section 9. Keep each experiment independently reviewable; do not change main or substitute third-party GEMM code. No new assessed kernels are implemented in this setup commit.

## Validation
Separate FP32 and FP64 storage, exact normalized error at tight tol, diverse K and cancellation; preserve fallback for values outside FP32/FP16 conversion bounds.

Record raw output, actual path, median/variation and normalized error. Run independent cases from README format before promotion. For category score, compare sums over all public cases, not only the fastest case; failed cases count as 2x their limit in grading. Confirm no regression in other categories before integrating. Require two consecutive rounds below 2% improvement or no supported high-priority hypothesis to stop; a first regression is not proof of convergence. Respect bounded GPU budget and no concurrent conflicting profiling.

## Artifacts
Use results/a3-optimization/ for category results (include source SHA, GPU, timing, trace, NCU/Nsys and comparison). This is a research branch, not a judge-ready new implementation. No GPU execution has been performed here.
