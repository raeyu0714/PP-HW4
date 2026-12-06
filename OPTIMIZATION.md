# A7: Irregular shapes and edge layouts — isolated optimization track

Base: 8d0333d071a7dd0436aace40a19d5d1f18fb444c (official 32/32 AC, 749.067 ms aggregate). Category baseline: **4.339 ms** for a25 a26 a27 a28. HW4-a performance is category-ranked, then averaged; no official percentile or points inferred. Main is untouched.

## Hypothesis
Reduce tail and packing overhead without assuming alignment.

## Phase 0: reproduce and profile
a27 irregular strict FP64, a26 odd native GEMM and a28 skinny BF16.

Metrics: Aligned/vector path fraction, scalar tail work, pack bytes, branch/warp efficiency, latency, correct beta epilogue.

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
| a25 | `auto3` | judge |
| a26 | `v4_native64x64` | judge |
| a26 | `v4_native_async` | judge |
| a27 | `auto3` | judge |
| a27 | `reg` | judge |
| a28 | `v3_ptx_swizzle` | judge |
| a28 | `v3_ptx_async` | judge |

## Phase 2: new optimization experiments
Explore interior/edge split or padded vector staging with bounded workspace; layout-specialized small/irregular epilogues. Measure total kernel launch overhead against gains.

The student must implement and understand new assessed CUDA code in accordance with Section 9. Keep each experiment independently reviewable; do not change main or substitute third-party GEMM code. No new assessed kernels are implemented in this setup commit.

## Validation
Odd dimensions across tile boundaries, arbitrary lda/ldb/ldc and strides, N/T combinations, alpha/beta incl beta=0 NaN C; no invalid read or padding write.

Record raw output, actual path, median/variation and normalized error. Run independent cases from README format before promotion. For category score, compare sums over all public cases, not only the fastest case; failed cases count as 2x their limit in grading. Confirm no regression in other categories before integrating. Require two consecutive rounds below 2% improvement or no supported high-priority hypothesis to stop; a first regression is not proof of convergence. Respect bounded GPU budget and no concurrent conflicting profiling.

## Artifacts
Use results/a7-optimization/ for category results (include source SHA, GPU, timing, trace, NCU/Nsys and comparison). This is a research branch, not a judge-ready new implementation. No GPU execution has been performed here.
