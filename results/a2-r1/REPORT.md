# a2-reduced-precision R1 measurement report

Source commit `caeea7170bd28e7db2c97da4d4df675dbb0d8066`. Frozen baseline `8d0333d071a7dd0436aace40a19d5d1f18fb444c` (32/32 official AC, 749.07). Builds use CUDA 13.3 sm_120. All eight branch packaging checks and self-tests passed. Separate baseline/candidate binaries and GPU4; no kernel modification, no official judge.

Evidence paths are relative to this folder: `raw/` contains screen, repeat and profiling; `build/` and `baseline-build/` contain build/source hashes and logs; benchmark tables are alongside this report. First Nsys attempts failed TMPDIR permissions; retry A2 a05 and A7 a28 timed out. Preserve these logs; no substitute. NCU reports are instrumented; performance numbers use nonprofiled paired driver. Full-process Nsys includes validation/reference, which are not GEMM call overhead. Separate case medians are not a single category run. No complete category total is claimed for incomplete coverage.

# a2-reduced-precision — R1 benchmark screen and repeats

Independent GPU4 paired measurements against the captured baseline. Times are milliseconds; ratio < 1 is faster. Numerical error is the driver-reported error (not a cross-case aggregate).

## Coverage

- No complete category-wide R1 result is supported by this targeted case selection. Repeated case-level results below cover only the explicitly screened subset.

## Case results

| mode | case | screen new (status/ms) | repeat valid | median base → new ms | ratio | error | actual candidate path |
|---|---|---:|---:|---:|---:|---:|---|
| r1 | a05 | AC / 13.675 | 3/3 | 13.684 → 13.701 | 1.003 | 1.841e-05 | r1_pack_full |
| r1 | a06 | AC / 13.754 | 0/3 | incomplete |  |  |  |
| r1 | a07 | AC / 2.539 | 0/3 | incomplete |  |  |  |
| r1 | a08 | AC / 19.183 | 0/3 | incomplete |  |  |  |
| r1_seg256 | a05 | AC / 13.707 | 0/3 | incomplete |  |  |  |
| r1_seg256 | a06 | AC / 13.627 | 0/3 | incomplete |  |  |  |
| r1_seg256 | a07 | AC / 2.526 | 0/3 | incomplete |  |  |  |
| r1_seg256 | a08 | AC / 17.547 | 3/3 | 19.185 → 17.619 | 0.917 | 1.767e-05 | r1_pack_seg256 |

## Interpretation

- Repeat median is reported only when all three repeat pairs are valid; screen is a one-pair filter, not an extra repeat.
- TLE is preserved as an outcome, not misreported as numerical failure; incomplete or missing pairs are not imputed.
- Actual traced backend/path is shown separately from the requested mode label. A fallback path means the candidate did not exercise the intended new kernel on that case.
- This is a preliminary isolated benchmark, not an official judge result or category-wide claim unless all category cases have complete evidence.

Files: `benchmark.csv` has each captured screen/repeat trial; `case-summary.csv` has condensed per-case results.

## TLE / execution caveats

- No TLE status was captured in the available screen/repeat pairs.
- Screen selection follows the host `pp-hw4-r1-screen.py` case/mode map; omitted category cases were not measured and must not be inferred from these targeted screens. “Complete repeats” below means three valid pairs for that selected case only, never full-category coverage.


# A2 — reduced precision profiling

## Evidence and bottleneck
R1 a05: NCU captured `pack_fast<1>`, duration 1.42 ms, SM 84.28%, memory 38.42%, DRAM 15.81%, achieved occupancy 79.86% (theoretical 83.33%). This is packing, not GEMM. Nsys retry was cancelled at Slurm time limit; no R1 a05 Nsys stats/report. Unprofiled NCU run median 15.012 ms, AC.

R1 a08 (`seg256`): Nsys candidate `rectangular_tiles<64,32,1,0,1,1,256>`: 4 launches / 43,201,815 ns total (10.800 ms avg); `k_ref_gemm<float>` 1 launch / 689,916,243 ns. NCU again captured only `pack_fast<1>`: 1.42 ms, SM 84.20%, memory 38.50%, DRAM 15.84%, occupancy 79.84% (83.33% theoretical). Ordinary retry median 18.094 ms AC.

R0 a05 Nsys candidate rectangular 4 launches / 38,134,329 ns (9.534 ms avg); NCU captured rectangular GEMM 9.52–9.55 ms, SM 78.26–78.29%, memory 85.10–85.33%, DRAM 15.10–15.14%, occupancy 82.50–82.51%. R0 a08 candidate 4 launches / 53,929,344 ns (13.482 ms avg); NCU captured rectangular GEMM 13.49–13.50 ms, SM 82.02–82.04%, memory 58.47–58.52%, DRAM 10.68–10.69%, occupancy 82.63–82.64%.

## Limitations
R1 NCU data does not profile the GEMM in a05/a08; do not infer GEMM bottleneck from pack metrics. R1 a05 Nsys timed out. Nsight Systems totals include reference/validation work and are not candidate-only end-to-end times. R0 and R1 kernel shapes differ.

