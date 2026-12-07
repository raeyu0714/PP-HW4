# a5-wide-range-fp64 R1 measurement report

Source commit `81c96ff27f979dec850b21bf2c45fe6bbedddd5c`. Frozen baseline `8d0333d071a7dd0436aace40a19d5d1f18fb444c` (32/32 official AC, 749.07). Builds use CUDA 13.3 sm_120. All eight branch packaging checks and self-tests passed. Separate baseline/candidate binaries and GPU4; no kernel modification, no official judge.

Evidence paths are relative to this folder: `raw/` contains screen, repeat and profiling; `build/` and `baseline-build/` contain build/source hashes and logs; benchmark tables are alongside this report. First Nsys attempts failed TMPDIR permissions; retry A2 a05 and A7 a28 timed out. Preserve these logs; no substitute. NCU reports are instrumented; performance numbers use nonprofiled paired driver. Full-process Nsys includes validation/reference, which are not GEMM call overhead. Separate case medians are not a single category run. No complete category total is claimed for incomplete coverage.

# a5-wide-range-fp64 — R1 benchmark screen and repeats

Independent GPU4 paired measurements against the captured baseline. Times are milliseconds; ratio < 1 is faster. Numerical error is the driver-reported error (not a cross-case aggregate).

## Coverage

- No complete category-wide R1 result is supported by this targeted case selection. Repeated case-level results below cover only the explicitly screened subset.

## Case results

| mode | case | screen new (status/ms) | repeat valid | median base → new ms | ratio | error | actual candidate path |
|---|---|---:|---:|---:|---:|---:|---|
| r1 | a17 | AC / 195.915 | 0/3 | incomplete |  |  |  |
| r1 | a18 | AC / 28.639 | 3/3 | 24.257 → 22.635 | 0.940 | 3.102e-15 | r1_mask_p7 |
| r1 | a19 | AC / 22.544 | 3/3 | 24.262 → 28.484 | 1.019 | 6.332e-15 | r1_mask_p7 |
| r1 | a20 | AC / 89.934 | 0/3 | incomplete |  |  |  |

## Interpretation

- Repeat median is reported only when all three repeat pairs are valid; screen is a one-pair filter, not an extra repeat.
- TLE is preserved as an outcome, not misreported as numerical failure; incomplete or missing pairs are not imputed.
- Actual traced backend/path is shown separately from the requested mode label. A fallback path means the candidate did not exercise the intended new kernel on that case.
- This is a preliminary isolated benchmark, not an official judge result or category-wide claim unless all category cases have complete evidence.

Files: `benchmark.csv` has each captured screen/repeat trial; `case-summary.csv` has condensed per-case results.

## TLE / execution caveats

- No TLE status was captured in the available screen/repeat pairs.
- Screen selection follows the host `pp-hw4-r1-screen.py` case/mode map; omitted category cases were not measured and must not be inferred from these targeted screens. “Complete repeats” below means three valid pairs for that selected case only, never full-category coverage.


# A5 — wide-range FP64 / mask path

## Evidence and bottleneck
R1 profile is available for a18 only. NCU captured the actual `compact_mask<7>` kernel (block 128, grid 128×128), duration 18.77 ms, SM throughput 25.50%, memory throughput 47.96%, DRAM throughput 12.26%, achieved occupancy 24.84% (theoretical 25%), 138 registers/thread. This suggests low achieved SM activity/occupancy and limited DRAM fraction for this one mask launch; it does not prove a compute or memory bottleneck for the full program. Nsys candidate `r1::compact_mask<7>`: 4 launches / 67,286,544 ns total (16.822 ms avg); `k_ref_gemm<double>` 1 / 75,770,399 ns; pack/normalize 8 / 15,569,088 ns. Profile log has AC, median 23.470 ms, workspace 1684 MiB. R1 paired benchmark a18 median 24.257→22.635 ms (ratio .940), error 3.102e-15; a19 median 24.262→28.484 ms (ratio 1.019), error 6.332e-15. Both traces label actual path `r1_mask_p7`.

R0 a17 profile captured `compact_tiles<8,0>` at 162.86–163.10 ms, SM 29.58–29.63%, memory 49.25–49.31%, DRAM 24.54–24.57%, occupancy 24.90%. R0 a20 captured `compact_tiles<7,0>` at 79.38–79.48 ms, SM 23.98–24.01%, memory 45.66–45.75%, DRAM 11.51–11.52%, occupancy 24.83%. These are different cases and kernels; not direct R1 comparisons.

## Limitations
Only R1 a18 has this profiling artifact; do not generalize to all A5 shapes. The paired a18/a19 results are preliminary selected cases (a17/a20 repeats incomplete), not category-wide conclusions or official judging. R1 NCU captures mask kernel, and R0 captures compact tile kernels, so profiler durations are not matched workload timing. Nsight trace includes reference and packing.

