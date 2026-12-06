# A1: Native FP16/BF16 — isolated optimization track

Base: 8d0333d071a7dd0436aace40a19d5d1f18fb444c (official 32/32 AC, 749.067 ms aggregate). Category baseline: **13.771 ms** for a01 a02 a03 a04. HW4-a performance is category-ranked, then averaged; no official percentile or points inferred. Main is untouched.

## Hypothesis
Reduce input traffic and staging latency; keep a04 safe.

## Phase 0: reproduce and profile
a02 native large path; a04 v3_ptx_async including both pack_native16 launches.

Metrics: Tensor pipe, L2 sectors per useful FLOP, eligible warps, register count, packing vs compute, duration variability.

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
| a01 | `v4_native_async` | judge |
| a02 | `v4_native_async` | judge |
| a03 | `v4_native_group` | judge |
| a03 | `v4_native_async` | judge |
| a04 | `v3_ptx_swizzle` | judge |
| a04 | `v3_ptx_async` | judge |
| a04 | `v4_native64x32` | judge |

## Phase 2: new optimization experiments
After paired selection, investigate 128x64 / 64x128 tiles, fragment prefetch and direct transposed staging. Isolate tile from warp count and pipeline depth. Do not assume large tiles help a04.

The student must implement and understand new assessed CUDA code in accordance with Section 9. Keep each experiment independently reviewable; do not change main or substitute third-party GEMM code. No new assessed kernels are implemented in this setup commit.

## Validation
Native data type, NN/NT/TN/TT, padded and unaligned leading dimensions, odd K, beta=0/1, nontrivial alpha. Test multiple sizes around dispatch crossover; no exact case matching.

Record raw output, actual path, median/variation and normalized error. Run independent cases from README format before promotion. For category score, compare sums over all public cases, not only the fastest case; failed cases count as 2x their limit in grading. Confirm no regression in other categories before integrating. Require two consecutive rounds below 2% improvement or no supported high-priority hypothesis to stop; a first regression is not proof of convergence. Respect bounded GPU budget and no concurrent conflicting profiling.

## Artifacts
Use results/a1-optimization/ for category results (include source SHA, GPU, timing, trace, NCU/Nsys and comparison). This is a research branch, not a judge-ready new implementation. No GPU execution has been performed here.
