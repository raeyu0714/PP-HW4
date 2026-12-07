# a3-fp32-accuracy R1 measurement report

Source commit `07987e2f0861b293b9d27f9aecb8bb3520ab331a`. Frozen baseline `8d0333d071a7dd0436aace40a19d5d1f18fb444c` (32/32 official AC, 749.07). Builds use CUDA 13.3 sm_120. All eight branch packaging checks and self-tests passed. Separate baseline/candidate binaries and GPU4; no kernel modification, no official judge.

Evidence paths are relative to this folder: `raw/` contains screen, repeat and profiling; `build/` and `baseline-build/` contain build/source hashes and logs; benchmark tables are alongside this report. First Nsys attempts failed TMPDIR permissions; retry A2 a05 and A7 a28 timed out. Preserve these logs; no substitute. NCU reports are instrumented; performance numbers use nonprofiled paired driver. Full-process Nsys includes validation/reference, which are not GEMM call overhead. Separate case medians are not a single category run. No complete category total is claimed for incomplete coverage.

# a3-fp32-accuracy — R1 benchmark screen and repeats

Independent GPU4 paired measurements against the captured baseline. Times are milliseconds; ratio < 1 is faster. Numerical error is the driver-reported error (not a cross-case aggregate).

## Coverage

- No complete category-wide R1 result is supported by this targeted case selection. Repeated case-level results below cover only the explicitly screened subset.

## Case results

| mode | case | screen new (status/ms) | repeat valid | median base → new ms | ratio | error | actual candidate path |
|---|---|---:|---:|---:|---:|---:|---|
| r1 | a11 | AC / 29.536 | 3/3 | 45.316 → 29.593 | 0.653 | 2.257e-08 | r1_mixed3_seg |
| r1_preconvert | a11 | AC / 34.396 | 3/3 | 45.094 → 34.146 | 0.759 | 2.744e-07 | r1_preconvert32 |
| r1_simt128 | a09 | AC / 26.292 | 3/3 | 28.388 → 26.356 | 0.927 | 2.781e-07 | r1_simt128 |
| r1_simt128 | a10 | AC / 13.633 | 3/3 | 13.857 → 13.649 | 0.985 | 2.47e-07 | r1_simt128 |
| r1_simt128 | a12 | AC / 11.207 | 3/3 | 11.516 → 11.109 | 0.964 | 2.672e-07 | r1_simt128 |

## Interpretation

- Repeat median is reported only when all three repeat pairs are valid; screen is a one-pair filter, not an extra repeat.
- TLE is preserved as an outcome, not misreported as numerical failure; incomplete or missing pairs are not imputed.
- Actual traced backend/path is shown separately from the requested mode label. A fallback path means the candidate did not exercise the intended new kernel on that case.
- This is a preliminary isolated benchmark, not an official judge result or category-wide claim unless all category cases have complete evidence.

Files: `benchmark.csv` has each captured screen/repeat trial; `case-summary.csv` has condensed per-case results.

## TLE / execution caveats

- No TLE status was captured in the available screen/repeat pairs.
- `r1_simt128` labels do not establish that the R1 implementation ran: the actual traces route through the pre-existing backend. Results are reported by traced path, and must not be presented as evidence of a newly implemented SIMT128 kernel.
- Screen selection follows the host `pp-hw4-r1-screen.py` case/mode map; omitted category cases were not measured and must not be inferred from these targeted screens. “Complete repeats” below means three valid pairs for that selected case only, never full-category coverage.


# A3 — FP32 accuracy / SIMT128

## Evidence and bottleneck
Case a09 (8192³): R1 NCU captured `simt_fp32<128,64,8,4,0,0,2>`; duration 26.34 ms, memory and SM throughput 77.52%, DRAM 28.66%, achieved occupancy 49.08%, 80 registers/thread. R1 NCU-run median 25.432 ms AC; distinct Nsight Systems run median 26.587 ms AC. This launch is simultaneously SM-active and moderately memory-active; these percentages alone do not prove a specific limiter.

R0 NCU captured `simt_fp32<64,64,8,4,0,0,2>`: duration 28.02–28.19 ms, SM 84.03%, memory 84.03%, DRAM 54.69%, occupancy 49.04–49.06%. R1 NCU launch is 1.68 ms lower, but utilization signatures differ. R0 NCU-run median 3123.386 ms TLE; separate R0 run median 28.360 ms AC, making the former timing anomalous/instrumentation-distorted. Both Nsys traces contain dominant reference `k_ref_gemm<float>` (R0 823.138 ms; R1 690.397 ms total trace time), not candidate-only duration.

## Limitations
Comparison is between differing tile configurations and non-matched runs; NCU-run and separate Nsys run medians are not interchangeable. The R0 NCU-run TLE is not a representative candidate runtime. Nsys trace totals include reference/validation. NCU metrics are for one captured kernel, not overall execution.

