# A6: Skinny, short-K and extreme long-K — isolated optimization track

Base: 8d0333d071a7dd0436aace40a19d5d1f18fb444c (official 32/32 AC, 749.067 ms aggregate). Category baseline: **20.515 ms** for a21 a22 a23 a24. HW4-a performance is category-ranked, then averaged; no official percentile or points inferred. Main is untouched.

## Hypothesis
Optimize necessary bytes and parallel work by shape rather than one common kernel.

## Phase 0: reproduce and profile
a22 strict skinny FP64 first; a21 GEMV and a23 output store; a24 split kernel and reduction.

Metrics: Logical vs measured DRAM GB/s, memory sectors, FP64 pipe, K parallelism, reduction time, workspace.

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
| a21 | `v4_gemv_vec` | judge |
| a22 | `reg` | judge |
| a22 | `skinny` | judge |
| a23 | `auto3` | judge |
| a23 | `v4_shortk` | judge |
| a24 | `v4_longk128` | judge |
| a24 | `v4_longk256` | judge |

## Phase 2: new optimization experiments
a22 dominates category time: test dedicated output-column tile reusing A vectors and layout-aware reduction. For GEMV use segmented FP32 only if justified by tol; short-K vector output; long-K tensor partials with guarded accuracy. Do not sweep more split counts without evidence.

The student must implement and understand new assessed CUDA code in accordance with Section 9. Keep each experiment independently reviewable; do not change main or substitute third-party GEMM code. No new assessed kernels are implemented in this setup commit.

## Validation
N=1 and M=1, asymmetric shapes, transpose, variable K, tight FP64, huge K; limit workspace and partial-reduction error.

Record raw output, actual path, median/variation and normalized error. Run independent cases from README format before promotion. For category score, compare sums over all public cases, not only the fastest case; failed cases count as 2x their limit in grading. Confirm no regression in other categories before integrating. Require two consecutive rounds below 2% improvement or no supported high-priority hypothesis to stop; a first regression is not proof of convergence. Respect bounded GPU budget and no concurrent conflicting profiling.

## Artifacts
Use results/a6-optimization/ for category results (include source SHA, GPU, timing, trace, NCU/Nsys and comparison). This is a research branch, not a judge-ready new implementation. No GPU execution has been performed here.
