# a8-batched R1 measurement report

Source commit `5561a859ed04bbb00a831ef0ab13c290cacb5f4a`. Frozen baseline `8d0333d071a7dd0436aace40a19d5d1f18fb444c` (32/32 official AC, 749.07). Builds use CUDA 13.3 sm_120. All eight branch packaging checks and self-tests passed. Separate baseline/candidate binaries and GPU4; no kernel modification, no official judge.

Evidence paths are relative to this folder: `raw/` contains screen, repeat and profiling; `build/` and `baseline-build/` contain build/source hashes and logs; benchmark tables are alongside this report. First Nsys attempts failed TMPDIR permissions; retry A2 a05 and A7 a28 timed out. Preserve these logs; no substitute. NCU reports are instrumented; performance numbers use nonprofiled paired driver. Full-process Nsys includes validation/reference, which are not GEMM call overhead. Separate case medians are not a single category run. No complete category total is claimed for incomplete coverage.

# a8-batched — R1 benchmark screen and repeats

Independent GPU4 paired measurements against the captured baseline. Times are milliseconds; ratio < 1 is faster. Numerical error is the driver-reported error (not a cross-case aggregate).

## Coverage

- No complete category-wide R1 result is supported by this targeted case selection. Repeated case-level results below cover only the explicitly screened subset.

## Case results

| mode | case | screen new (status/ms) | repeat valid | median base → new ms | ratio | error | actual candidate path |
|---|---|---:|---:|---:|---:|---:|---|
| r1 | a29 | AC / 0.097 | 3/3 | 0.166 → 0.099 | 0.596 | 1.55e-07 | r1_batch_direct |
| r1 | a30 | AC / 0.077 | 3/3 | 0.165 → 0.078 | 0.473 | 1.051e-07 | r1_batch_direct |
| r1 | a32 | AC / 0.162 | 3/3 | 0.305 → 0.162 | 0.531 | 0.000192 | r1_batch_direct |
| r1_old_batch | a29 | AC / 0.162 | 0/3 | incomplete |  |  |  |
| r1_old_batch | a30 | AC / 0.145 | 0/3 | incomplete |  |  |  |
| r1_old_batch | a32 | AC / 0.304 | 0/3 | incomplete |  |  |  |

## Interpretation

- Repeat median is reported only when all three repeat pairs are valid; screen is a one-pair filter, not an extra repeat.
- TLE is preserved as an outcome, not misreported as numerical failure; incomplete or missing pairs are not imputed.
- Actual traced backend/path is shown separately from the requested mode label. A fallback path means the candidate did not exercise the intended new kernel on that case.
- This is a preliminary isolated benchmark, not an official judge result or category-wide claim unless all category cases have complete evidence.

Files: `benchmark.csv` has each captured screen/repeat trial; `case-summary.csv` has condensed per-case results.

## TLE / execution caveats

- No TLE status was captured in the available screen/repeat pairs.
- `r1_old_batch` is an older batched control, not a new R1 kernel. Its screen timings are controls only; no three-trial repeat set was captured.
- Screen selection follows the host `pp-hw4-r1-screen.py` case/mode map; omitted category cases were not measured and must not be inferred from these targeted screens. “Complete repeats” below means three valid pairs for that selected case only, never full-category coverage.


# A8 — batched

## Evidence and bottleneck
R0 ordinary runs passed: a29 0.195 ms (error 1.550e-07), a31 0.138 ms (2.446e-07), a32 0.362 ms (1.920e-04). R0 NCU single-kernel readings: a29 `batched_warp<__half>` 275.87 µs, memory 21.38%, SM 35.15%, occupancy 71.99%; a31 `simt_fp32<32,32,4,2,...>` 145.06 µs, memory/SM 88.43%, occupancy 94.66%; a32 `batched_warp<__half>` 470.59 µs, memory 51.82%, SM 37.94%, occupancy 72.27%.

R1 paired three-trial medians (baseline→candidate, ms): a29 0.166→0.099 (ratio .596), a30 0.165→0.078 (.473), a32 0.305→0.162 (.531), error unchanged, all AC. Actual R1 dispatch `r1_batch_direct`; baseline `v4_batch_warp`. R1 NCU captured `batched_direct` for a29/a30/a32. a29: 122.72 µs, SM 58.99%, memory 86.45%, DRAM 31.22%, occupancy 71.15% (75% theoretical), 56 registers/thread. a30: 99.10 µs, SM 36.62%, memory 78.35%, DRAM 30.18%, occupancy 69.84%, 56 registers/thread. a32: 227.78 µs, SM 48.98%, memory 68.78%, DRAM 13.19%, occupancy 71.95%, 56 registers/thread. These show differing kernel activity per case and don't alone establish which resource limits end-to-end time. R1 a31 NCU and paired-repeat coverage are absent.

## Limitations
R0 NCU `ncu-real` runs have profiler-induced TLE-scale timings; above case timing uses ordinary logs, not NCU runs. The R1 comparisons are selected-case paired repeats, not full-category score. R1 initial NSYS attempts had `/tmp/nvidia/nsight_systems` permission errors; retry artifacts exist for a8, but these trace metrics are not interchangeable with normal run time. NVML initialization warnings appear in R0 environment logs. NCU kernel rates are per-capture launch, not entire program. No claim is made for absent a31 R1 profiling.

