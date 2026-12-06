# A4: Strict FP64 — isolated optimization track

Base: 8d0333d071a7dd0436aace40a19d5d1f18fb444c (official 32/32 AC, 749.067 ms aggregate). Category baseline: **236.555 ms** for a13 a14 a15 a16. HW4-a performance is category-ranked, then averaged; no official percentile or points inferred. Main is untouched.

## Hypothesis
Resolve low INT8 issue rate and reduce partial-product cost.

## Phase 0: reproduce and profile
a14 fused INT8 and a16 compact INT7; Nsys pack/compute/epilogue; NCU actual degree and kernel.

Metrics: Registers/thread, resident warps, shared allocation, eligible/issued warps, stall reasons, INT tensor pipe, spills, useful FLOPS vs expanded MMA operations.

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
| a16 | `v3_adaptive_int` | judge |
| a16 | `v4_adaptive_int` | judge |
| a16 | `v4_fused_int_stream` | judge |
| a13 | `v3_adaptive_int` | judge |
| a14 | `v3_adaptive_int` | judge |
| a14 | `v4_adaptive_int` | judge |
| a15 | `v3_adaptive_int` | judge |

## Phase 2: new optimization experiments
Evaluate 8 warps/CTA with 16x8 warp tile, partial unroll and launch bounds independently. A16 compact changed shared block limit 3 to 6 but register limit fell to 3; verify on a14 before extrapolation. Explore Ozaki-II as a separate mathematical prototype after validating CRT and overflow bounds.

The student must implement and understand new assessed CUDA code in accordance with Section 9. Keep each experiment independently reviewable; do not change main or substitute third-party GEMM code. No new assessed kernels are implemented in this setup commit.

## Validation
Strict normalized tolerance, integer accumulation bound, dynamic range, odd K, alpha/beta, no fixed seeds or slice count based on case ID.

Record raw output, actual path, median/variation and normalized error. Run independent cases from README format before promotion. For category score, compare sums over all public cases, not only the fastest case; failed cases count as 2x their limit in grading. Confirm no regression in other categories before integrating. Require two consecutive rounds below 2% improvement or no supported high-priority hypothesis to stop; a first regression is not proof of convergence. Respect bounded GPU budget and no concurrent conflicting profiling.

## Artifacts
Use results/a4-optimization/ for category results (include source SHA, GPU, timing, trace, NCU/Nsys and comparison). This is a research branch, not a judge-ready new implementation. No GPU execution has been performed here.
