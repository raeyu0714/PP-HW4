# A2: Loose tolerance, high-precision storage — isolated optimization track

Base: 8d0333d071a7dd0436aace40a19d5d1f18fb444c (official 32/32 AC, 749.067 ms aggregate). Category baseline: **51.355 ms** for a05 a06 a07 a08. HW4-a performance is category-ranked, then averaged; no official percentile or points inferred. Main is untouched.

## Hypothesis
Reduce conversion and segmented merge costs without weakening accuracy.

## Phase 0: reproduce and profile
a05 and a08 Nsys packing and synchronization; NCU rectangular_tiles.

Metrics: End-to-end median, pack time/bytes, actual accepted conversion guard, segment merge instructions, Tensor pipe and error margin.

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
| a05 | `v4_scaled` | judge |
| a05 | `v4_scaled_seg` | judge |
| a06 | `v4_scaled` | judge |
| a07 | `v4_scaled` | judge |
| a08 | `v4_scaled_budget` | judge |
| a08 | `v4_mixed3_seg` | judge |

## Phase 2: new optimization experiments
Explore measured per-vector error budget with independently validated accumulation bound; compare 128/256/512/1024 segments, tiled/coalesced conversion, persistent bounded workspace. Count pack and checks in timed calls; no cached input results.

The student must implement and understand new assessed CUDA code in accordance with Section 9. Keep each experiment independently reviewable; do not change main or substitute third-party GEMM code. No new assessed kernels are implemented in this setup commit.

## Validation
FP32/FP64, wide dynamic range, cancellation, nonfinite conversion rejection, alpha/beta and output rounding; report max normalized error and numerical fallback.

Record raw output, actual path, median/variation and normalized error. Run independent cases from README format before promotion. For category score, compare sums over all public cases, not only the fastest case; failed cases count as 2x their limit in grading. Confirm no regression in other categories before integrating. Require two consecutive rounds below 2% improvement or no supported high-priority hypothesis to stop; a first regression is not proof of convergence. Respect bounded GPU budget and no concurrent conflicting profiling.

## Artifacts
Use results/a2-optimization/ for category results (include source SHA, GPU, timing, trace, NCU/Nsys and comparison). This is a research branch, not a judge-ready new implementation. No GPU execution has been performed here.
