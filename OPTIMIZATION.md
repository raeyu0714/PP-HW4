# A5: Wide dynamic range FP64 — isolated optimization track

Base: 8d0333d071a7dd0436aace40a19d5d1f18fb444c (official 32/32 AC, 749.067 ms aggregate). Category baseline: **330.533 ms** for a17 a18 a19 a20. HW4-a performance is category-ranked, then averaged; no official percentile or points inferred. Main is untouched.

## Hypothesis
Improve high-precision scaling and adaptive decomposition under broad exponents.

## Phase 0: reproduce and profile
a17 and a20 actual adaptive digit count, packing, MMA and reconstruction.

Metrics: Per-vector exponent/range summary (aggregate only), degree selected, omitted-product bound, packing and reconstruction time, INT pipe, occupancy and register stalls.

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
| a18 | `v3_adaptive_int` | judge |
| a19 | `v4_int7_stream` | judge |
| a17 | `v3_adaptive_int` | judge |
| a17 | `v4_adaptive_int` | judge |
| a20 | `v3_adaptive_int` | judge |
| a20 | `v4_adaptive_int` | judge |

## Phase 2: new optimization experiments
Compare existing adaptive schemes against dynamic per-block scaling or asymmetric precision; research modular/CRT approach separately. Never drop contributions only because public errors are small. Reuse A4 hardware improvements only after wide-range independent tests.

The student must implement and understand new assessed CUDA code in accordance with Section 9. Keep each experiment independently reviewable; do not change main or substitute third-party GEMM code. No new assessed kernels are implemented in this setup commit.

## Validation
Independent log-uniform exponent ranges, near-zero and mixed signs, cancellation, rescaling extremes, non-unit alpha and beta, overflow/underflow; verify mathematical bound and fallback.

Record raw output, actual path, median/variation and normalized error. Run independent cases from README format before promotion. For category score, compare sums over all public cases, not only the fastest case; failed cases count as 2x their limit in grading. Confirm no regression in other categories before integrating. Require two consecutive rounds below 2% improvement or no supported high-priority hypothesis to stop; a first regression is not proof of convergence. Respect bounded GPU budget and no concurrent conflicting profiling.

## Artifacts
Use results/a5-optimization/ for category results (include source SHA, GPU, timing, trace, NCU/Nsys and comparison). This is a research branch, not a judge-ready new implementation. No GPU execution has been performed here.
