# R12 experiment analysis

Evidence root: `evidence/`. Source commit `eed48a62824c36f32e6e8a6c6f600eefc3f6a011`.

## Executive result

- Focus: 10 case/configuration comparisons across 7 case IDs (a09–a12, a14, a17, a20), each with 2 paired ordinary timing executions per side plus one base/candidate trace execution. All 20 baseline and 20 candidate timing executions and all 20 traces are AC; all required logs exist.
- Full: 32 cases, each with 2 paired ordinary timing executions (r10_keep baseline vs r12_keep) and one trace for each side. All 128 timing executions and 64 traces are AC; all 192 indexed logs exist.
- Every execution log contains exactly three timed runs; raw timing samples are exported individually (756 rows) with per-run maximum-error value and location. Index-to-log and raw summary reconciliation passed.
- These are ordinary AC benchmark experiments, **not official judge results**. GPU/host evidence identifies gpu4 with RTX 5090. No GPU was used during this analysis.

## Method and reconciliation

Independent extraction parsed `index.tsv` plus every referenced raw `.log`, rather than treating `parsed.csv` or `summary.csv` as authoritative. Each log was checked for matching RESULT case, exit 0, AC, three `run` samples, plus actual `PP_GEMM path` markers. Per execution, the reported `time_ms` / summary values were reconciled to medians of the three run samples, and per-case summaries were independently reconstructed. Differences <=0.00051 ms are rounding only. Results CSV paths refer to the original analysis evidence root.

### Count audit

| dataset | cases | indexed records | timing base/candidate records | trace base/candidate records | log files | missing/extra |
|---|---:|---:|---:|---:|---:|---|
| focus | 7 case IDs; 10 configs | 60 | 20 / 20 | 10 / 10 | 60 | 0 / 0 |
| full | 32 | 192 | 64 / 64 | 32 / 32 | 192 | 0 / 0 |

Focus caveat: “10 focus” means 10 case/configuration pairs, not 10 distinct case IDs. The focus log output contains 7 IDs because a14/a17/a20 each compare both `r12_compact` and `r12_radius`, while a09/a10/a11/a12 compare `r12_join`.

### Timing aggregation

For each timing log, the three `run` samples are reduced to that log’s median (consistent with its RESULT `time_ms`); the two execution medians on each side are then reduced to a two-trial median. `candidate_over_base` is candidate median divided by baseline median; <1 is faster. Full-suite aggregate below is the sum of the 32 per-case medians, a descriptive aggregate only—not one measured continuous run or a course score.

- Full per-case-median sum: baseline 249.7750 ms; candidate 228.6940 ms; ratio 0.91560 (-8.44%).
- Full cases faster by >0.5%: 8/32; slower by >0.5%: 6/32; remaining within ±0.5%: 18/32.

### Focus results

| case | category | candidate | baseline ms | candidate ms | ratio | change | observed candidate trace |
|---|---|---|---:|---:|---:|---:|---|
| a09 | fp32→fp32 | r12_join | 21.2990 | 21.4315 | 1.0062 | +0.62% | `r12_join` |
| a10 | fp32→fp32 | r12_join | 12.1680 | 12.1085 | 0.9951 | -0.49% | `r12_join` |
| a11 | fp64→fp64 | r12_join | 21.7415 | 21.8625 | 1.0056 | +0.56% | `r12_join` |
| a12 | fp32→fp32 | r12_join | 9.6830 | 9.4940 | 0.9805 | -1.95% | `r12_join` |
| a14 | fp64→fp64 | r12_compact | 40.4000 | 31.7520 | 0.7859 | -21.41% | `r12_compact` |
| a14 | fp64→fp64 | r12_radius | 40.3000 | 34.6225 | 0.8591 | -14.09% | `r12_radius` |
| a17 | fp64→fp64 | r12_compact | 40.5290 | 31.8035 | 0.7847 | -21.53% | `r12_compact` |
| a17 | fp64→fp64 | r12_radius | 40.4675 | 34.7895 | 0.8597 | -14.03% | `r12_radius` |
| a20 | fp64→fp64 | r12_compact | 20.4285 | 16.0945 | 0.7878 | -21.22% | `r12_compact` |
| a20 | fp64→fp64 | r12_radius | 20.4690 | 17.4245 | 0.8513 | -14.87% | `r12_radius` |

Readout: `r12_compact` is consistently substantially faster on a14/a17/a20 (about 21–22% lower median). `r12_radius` improves those same cases by about 14–15%, but is slower than compact. `r12_join` has small mixed deltas: a12 improves about 2%, a10 about 0.5%, while a09/a11 are roughly 0.5–0.6% slower; that is not a robust broad win on four cases. Trace markers confirm the intended candidate route was active (`r12_compact`, `r12_radius`, `r12_join`) and baseline observed existing routes.

## Full-suite case results

| case | category | baseline ms | r12_keep ms | ratio | change | candidate trace path |
|---|---|---:|---:|---:|---:|---|
| a01 | bf16→fp32 | 1.0345 | 1.3690 | 1.3233 | +32.33% | `r1_native128` |
| a02 | fp16→fp32 | 5.7825 | 5.7760 | 0.9989 | -0.11% | `r1_native128` |
| a03 | fp16→fp16 | 2.8795 | 2.8795 | 1.0000 | +0.00% | `r8_native_sw64` |
| a04 | bf16→bf16 | 0.2970 | 0.2985 | 1.0051 | +0.51% | `r6_native64` |
| a05 | fp32→fp32 | 7.1465 | 7.1690 | 1.0031 | +0.31% | `r9_direct_full` |
| a06 | fp32→fp32 | 9.8795 | 9.8865 | 1.0007 | +0.07% | `r9_reuse_full` |
| a07 | fp64→fp64 | 1.0155 | 1.0105 | 0.9951 | -0.49% | `r9_direct_full` |
| a08 | fp32→fp32 | 8.0795 | 8.0980 | 1.0023 | +0.23% | `r9_direct_seg` |
| a09 | fp32→fp32 | 21.4535 | 21.1900 | 0.9877 | -1.23% | `r12_join` |
| a10 | fp32→fp32 | 12.1230 | 12.0785 | 0.9963 | -0.37% | `r12_join` |
| a11 | fp64→fp64 | 21.6935 | 21.4970 | 0.9909 | -0.91% | `r12_join` |
| a12 | fp32→fp32 | 9.6735 | 9.4440 | 0.9763 | -2.37% | `r12_join` |
| a13 | fp64→fp64 | 6.0800 | 6.0790 | 0.9998 | -0.02% | `r9_crt_bound` |
| a14 | fp64→fp64 | 40.5855 | 31.9005 | 0.7860 | -21.40% | `r12_compact` |
| a15 | fp64→fp64 | 12.8625 | 13.0210 | 1.0123 | +1.23% | `r9_crt_bound` |
| a16 | fp64→fp64 | 1.1785 | 1.1775 | 0.9992 | -0.08% | `r9_crt_bound` |
| a17 | fp64→fp64 | 40.6665 | 31.9205 | 0.7849 | -21.51% | `r12_compact` |
| a18 | fp64→fp64 | 6.4490 | 6.4550 | 1.0009 | +0.09% | `r9_crt_bound` |
| a19 | fp64→fp64 | 6.0855 | 6.0815 | 0.9993 | -0.07% | `r9_crt_bound` |
| a20 | fp64→fp64 | 20.4975 | 16.1295 | 0.7869 | -21.31% | `r12_compact` |
| a21 | fp32→fp32 | 0.9725 | 0.9725 | 1.0000 | +0.00% | `v4_gemv_vec` |
| a22 | fp64→fp64 | 6.1595 | 6.1885 | 1.0047 | +0.47% | `r1_fp64_32x16` |
| a23 | bf16→fp32 | 0.9670 | 0.9675 | 1.0005 | +0.05% | `r6_native64` |
| a24 | fp32→fp32 | 2.6055 | 2.6025 | 0.9988 | -0.12% | `v2_tiled_split_fp32` |
| a25 | fp32→fp32 | 0.0080 | 0.0080 | 1.0000 | +0.00% | `v4_gemv_vec` |
| a26 | fp16→fp32 | 1.3750 | 1.3755 | 1.0004 | +0.04% | `v4_native_group` |
| a27 | fp64→fp64 | 1.7440 | 2.6350 | 1.5109 | +51.09% | `r1_int_stream_p8` |
| a28 | bf16→bf16 | 0.0500 | 0.0510 | 1.0200 | +2.00% | `r6_split32` |
| a29 | fp16→fp32 | 0.0850 | 0.0845 | 0.9941 | -0.59% | `r2_batch_vector` |
| a30 | bf16→fp32 | 0.0710 | 0.0710 | 1.0000 | +0.00% | `r2_batch_vector` |
| a31 | fp32→fp32 | 0.1190 | 0.1225 | 1.0294 | +2.94% | `v4_batch_fp32` |
| a32 | fp16→fp16 | 0.1555 | 0.1545 | 0.9936 | -0.64% | `r2_batch_vector` |

### Full-suite category totals (sum of per-case medians)

| I/O dtype | cases | baseline ms | r12_keep ms | ratio | change |
|---|---:|---:|---:|---:|---:|
| bf16→bf16 | 2 | 0.3470 | 0.3495 | 1.0072 | +0.72% |
| bf16→fp32 | 3 | 2.0725 | 2.4075 | 1.1616 | +16.16% |
| fp16→fp16 | 2 | 3.0350 | 3.0340 | 0.9997 | -0.03% |
| fp16→fp32 | 3 | 7.2425 | 7.2360 | 0.9991 | -0.09% |
| fp32→fp32 | 10 | 72.0605 | 71.5715 | 0.9932 | -0.68% |
| fp64→fp64 | 12 | 165.0175 | 144.0955 | 0.8732 | -12.68% |

Interpretation: the selected full-suite baseline policy is already close to r10_keep and generally maintained by r12_keep. Large outliers dominate small aggregate shifts; notably a27 is a material slowdown (~51%) and a01 has a ~32% slowdown on the two-execution median, while the large FP64 focus cases a14/a17/a20 have marked gains (roughly 21%). Do not infer universal R12 benefit from the focus subset: the broad full-suite sum is only a small net improvement and has regressions. All traces show the expected policy/candidate path, including `r12_join` on a09–a12 and `r12_compact` on a14/a17/a20; full is the deployed policy and may route to legacy kernels for other types/shapes.

## Correctness, errors, traces

- All 252 indexed executions (focus 60 + full 192) have exit code 0, exactly one matching `RESULT case=... status=AC`, and exactly 3 run records. No missing logs, extra `.log` files, WA/RE, timeout, malformed result, or error verdict appeared.
- Error values/locations are preserved in `r12_samples.csv` for each of the 756 individual timed samples. Per-execution `RESULT` max error, location, tolerance, time limit and workspace are in `r12_executions.csv`. Errors were finite and within case tolerances in the observed AC logs; the verdict is a benchmark-harness verdict, not official judge acceptance. All execution-level RESULT medians were at or under case time limits, but one trace raw sample exceeded the threshold: full `a03.r12_keep.1.trace.base.log`, run 2 was 13.848 ms vs 12.000 ms; its reported median was 7.984 ms and the execution verdict remained AC. Treat this as a trace-run tail outlier, not a timing-run verdict failure.
- Trace records are separate and do not replace ordinary timing results. Candidate trace path markers are literal paths in the CSV; e.g., full a27 observed `r1_int_stream_p8`, not a named R12-specific kernel.
- Workspace: recorded maximum working memory is 1824 MiB (focus a14/a17 compact traces), below the recorded 4096 MiB bound. The sole raw over-limit sample is the trace outlier above.

## Provenance and limitations

- Both focus and full run host files say `gpu4`; captured `nvidia-smi` is NVIDIA GeForce RTX 5090, driver 595.112.07, CUDA 13.2. The build log shows nvcc from CUDA 13.3 with `-O3 -std=c++17 -arch=sm_120`; build exit is 0.
- Focus and full `source.sha256` contents match each other and `provenance/build.sha256`: `gemm.cu` ce8499cfb26c21ca30be6c751027f18eb1b4b7d87079723d6ca9d264bd3da0cf; `gemm_device.cuh` 1fbd219f0e7e0ca8019a17fb89b390b00bdc7b25d983e212d91c040217a8475; `hw4a` 0ca916657dc9186d9a4865d37c334c54e57764cca62d491f3d01d33299d64cc3.
- The local benchmark evidence is separate from the official Judge run. Timing comprises two paired ordinary executions per base/candidate, and all executions in logs themselves report three internal runs. This modest sample and the logged timing resolution do not establish statistical significance.
- Evidence files reference remote execution provenance in `/home/pp26s108/hw4-r12-eed48a6/{focus,full}`. Analysis stays local and did not edit repository or use GPU.

## Files

- `r12_samples.csv` — individual timed runs with error, location, verdict, route, and source log (756 rows).
- `r12_executions.csv` — one row per indexed ordinary/trace execution (252 rows), complete errors, reported median/time/workspace, and raw sample triplet.
- `r12_case_summary.csv` — independently recomputed per-case/config timing and trace comparison.
- Original evidence is preserved in `evidence/`.

## A1–A8 local timing sums

From 32 full-case medians, baseline → R12 (ms): A1 9.9935 → 10.3230; A2 26.1210 → 26.1640; A3 64.9435 → 64.2095; A4 60.7065 → 52.1780; A5 73.6985 → 60.5865; A6 10.7045 → 10.7310; A7 3.1770 → 4.0695; A8 0.4305 → 0.4325. Two paired trials per case; do not treat as official score. The official judge run was launched separately and is not included in this local benchmark archive.
