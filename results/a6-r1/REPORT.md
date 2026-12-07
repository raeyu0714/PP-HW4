# a6-skinny R1 measurement report

Source commit `c65621688c67ab507e46eded096ef05cfe37e8dc`. Frozen baseline `8d0333d071a7dd0436aace40a19d5d1f18fb444c` (32/32 official AC, 749.07). Builds use CUDA 13.3 sm_120. All eight branch packaging checks and self-tests passed. Separate baseline/candidate binaries and GPU4; no kernel modification, no official judge.

Evidence paths are relative to this folder: `raw/` contains screen, repeat and profiling; `build/` and `baseline-build/` contain build/source hashes and logs; benchmark tables are alongside this report. First Nsys attempts failed TMPDIR permissions; retry A2 a05 and A7 a28 timed out. Preserve these logs; no substitute. NCU reports are instrumented; performance numbers use nonprofiled paired driver. Full-process Nsys includes validation/reference, which are not GEMM call overhead. Separate case medians are not a single category run. No complete category total is claimed for incomplete coverage.

# a6-skinny — R1 benchmark screen and repeats

Independent GPU4 paired measurements against the captured baseline. Times are milliseconds; ratio < 1 is faster. Numerical error is the driver-reported error (not a cross-case aggregate).

## Coverage

- No complete category-wide R1 result is supported by this targeted case selection. Repeated case-level results below cover only the explicitly screened subset.

## Case results

| mode | case | screen new (status/ms) | repeat valid | median base → new ms | ratio | error | actual candidate path |
|---|---|---:|---:|---:|---:|---:|---|
| r1 | a22 | AC / 9.683 | 3/3 | 12.585 → 9.679 | 0.769 | 3.494e-16 | r1_fp64_64x16 |
| r1_skinny32 | a22 | AC / 6.316 | 3/3 | 12.543 → 6.228 | 0.496 | 3.494e-16 | r1_fp64_32x16 |

## Interpretation

- Repeat median is reported only when all three repeat pairs are valid; screen is a one-pair filter, not an extra repeat.
- TLE is preserved as an outcome, not misreported as numerical failure; incomplete or missing pairs are not imputed.
- Actual traced backend/path is shown separately from the requested mode label. A fallback path means the candidate did not exercise the intended new kernel on that case.
- This is a preliminary isolated benchmark, not an official judge result or category-wide claim unless all category cases have complete evidence.

Files: `benchmark.csv` has each captured screen/repeat trial; `case-summary.csv` has condensed per-case results.

## TLE / execution caveats

- No TLE status was captured in the available screen/repeat pairs.
- Screen selection follows the host `pp-hw4-r1-screen.py` case/mode map; omitted category cases were not measured and must not be inferred from these targeted screens. “Complete repeats” below means three valid pairs for that selected case only, never full-category coverage.


# A6 — skinny shapes

## Evidence and bottleneck
R1 artifacts cover a22 and two configs. For M=16384,N=16,K=16384, candidate `simt_kernel<double,64,16,16,4,2>` NCU duration 11.02 ms, SM throughput 47.46%, memory/DRAM 11.09%, achieved occupancy 13.18% (theoretical 75%), 44 registers/thread. Nsys records 4 candidate launches / 38,211,244 ns (9.553 ms avg); `k_generate<double>` 12 / 79,720,881 ns, `k_ref_gemm<double>` 1 / 5,265,621 ns. NCU-profiled run reports 9.726 ms median but WA: workspace 4194 MiB > 4096 MiB.

Skinny32 `simt_kernel<double,32,16,16,2,2>`: NCU 7.61 ms, SM 68.63%, memory/DRAM 16.05%, achieved occupancy 25.06% (theoretical 100%), 34 registers/thread. Nsys candidate 4 / 24,706,999 ns (6.177 ms avg); generator 12 / 79,923,018 ns; reference 1 / 5,255,045 ns. Instrumented run median 6.498 ms, WA workspace 4322 MiB. R1 paired three-repeat medians for a22: 12.585→9.679 ms (ratio .769) and skinny32 12.543→6.228 ms (.496), same error 3.494e-16; selected paired results only.

R0 control evidence: a21 captured `gemv32` 1.15–1.16 ms, SM 85.22–85.71%, DRAM 52.86–52.98%, occupancy ~82.98%. R0 a22 targeted NCU captured a different `simt_kernel<double,32,32,16,2,2>` at 14.91 ms, SM 70.08%, DRAM 8.22%, occupancy 39.58%. R0 a24 `simt_split_tiles<float>` 2.77 ms, SM 55.84%, DRAM 22.76%, occupancy 93.89%. These are distinct workloads/shapes, not direct A22 control measurements.

## Limitations
Both R1 NCU runs exceed workspace (WA) despite numerical error being small; candidate timings cannot be called valid case success. R1 profile coverage only a22, not all skinny shapes. Generator dominates Nsys activity time in these traces (12 launches, ~79.7 ms) but that is trace accounting and not necessarily part of measured candidate runtime; do not conclude generator is the end-to-end bottleneck. NCU describes one candidate kernel only. No R1 A1/A8 control re-profiling is implied.

