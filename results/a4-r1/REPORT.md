# a4-strict-fp64 R1 measurement report

Source commit `85335b2c35bc42560e8f290dfba680d1b8ea56a0`. Frozen baseline `8d0333d071a7dd0436aace40a19d5d1f18fb444c` (32/32 official AC, 749.07). Builds use CUDA 13.3 sm_120. All eight branch packaging checks and self-tests passed. Separate baseline/candidate binaries and GPU4; no kernel modification, no official judge.

Evidence paths are relative to this folder: `raw/` contains screen, repeat and profiling; `build/` and `baseline-build/` contain build/source hashes and logs; benchmark tables are alongside this report. First Nsys attempts failed TMPDIR permissions; retry A2 a05 and A7 a28 timed out. Preserve these logs; no substitute. NCU reports are instrumented; performance numbers use nonprofiled paired driver. Full-process Nsys includes validation/reference, which are not GEMM call overhead. Separate case medians are not a single category run. No complete category total is claimed for incomplete coverage.

# a4-strict-fp64 — R1 benchmark screen and repeats

Independent GPU4 paired measurements against the captured baseline. Times are milliseconds; ratio < 1 is faster. Numerical error is the driver-reported error (not a cross-case aggregate).

## Coverage

- No complete category-wide R1 result is supported by this targeted case selection. Repeated case-level results below cover only the explicitly screened subset.

## Case results

| mode | case | screen new (status/ms) | repeat valid | median base → new ms | ratio | error | actual candidate path |
|---|---|---:|---:|---:|---:|---:|---|
| r1 | a13 | AC / 16.413 | 3/3 | 24.108 → 16.418 | 0.681 | 4.809e-16 | r1_int_warp8_p7 |
| r1 | a14 | AC / 208.938 | 0/3 | incomplete |  |  |  |
| r1 | a15 | AC / 28.02 | 3/3 | 23.793 → 24.713 | 1.039 | 7.892e-14 | r1_int_warp8_p6 |
| r1 | a16 | AC / 3.238 | 3/3 | 3.583 → 3.242 | 0.905 | 9.487e-17 | r1_int_warp8_p8 |
| r1_stream | a13 | AC / 22.348 | 3/3 | 24.045 → 16.559 | 0.690 | 4.809e-16 | r1_int_warp8_p7 |
| r1_stream | a14 | AC / 148.51 | 0/3 | incomplete |  |  |  |
| r1_stream | a15 | AC / 24.253 | 3/3 | 23.582 → 24.263 | 1.030 | 7.892e-14 | r1_int_warp8_p6 |
| r1_stream | a16 | AC / 3.072 | 3/3 | 3.578 → 3.057 | 0.855 | 9.487e-17 | r1_int_warp8_p8 |

## Interpretation

- Repeat median is reported only when all three repeat pairs are valid; screen is a one-pair filter, not an extra repeat.
- TLE is preserved as an outcome, not misreported as numerical failure; incomplete or missing pairs are not imputed.
- Actual traced backend/path is shown separately from the requested mode label. A fallback path means the candidate did not exercise the intended new kernel on that case.
- This is a preliminary isolated benchmark, not an official judge result or category-wide claim unless all category cases have complete evidence.

Files: `benchmark.csv` has each captured screen/repeat trial; `case-summary.csv` has condensed per-case results.

## TLE / execution caveats

- No TLE status was captured in the available screen/repeat pairs.
- `a14-r1_stream` repeat collection is incomplete (only the first paired log survived; quota interruption prevented a three-pair repeat). Its screen result is not a repeat benchmark; no three-trial median is reported.
- Screen selection follows the host `pp-hw4-r1-screen.py` case/mode map; omitted category cases were not measured and must not be inferred from these targeted screens. “Complete repeats” below means three valid pairs for that selected case only, never full-category coverage.


# A4 — strict FP64 / stream variant

## Evidence and bottleneck
Case a14 (8192³): R1 captured `compact_warp8<8,1>`; NCU duration 127.98 ms, memory throughput 64.78%, DRAM 31.27%, SM throughput 37.96%, achieved occupancy 49.80%, 80 registers/thread. The difference between memory and SM throughput suggests neither alone establishes the limiter; occupancy is near 50%.

R1 NCU-instrumented median 175.772 ms, WA (workspace 6292 MiB); separate Nsight Systems run median 163.561 ms AC (workspace 1088 MiB). Nsys candidate: 4 launches / 510.771 ms total; reference `k_ref_gemm<double>` 607.689 ms. R0 NCU captured `compact_tiles<8,0>`: 164.16–164.29 ms, memory 48.83–48.87%, DRAM 24.36–24.38%, SM 29.54–29.57%, occupancy 24.90%. R0 separate NCU run median 190.947 ms AC, workspace 1088 MiB; Nsys candidate 4 launches / 654.215 ms; reference 725.639 ms.

## Limitations
R1 captured a different kernel than R0. NCU duration (single-kernel replay), Nsys launch sum, and full-case run median are distinct scopes. R1 NCU run exceeded workspace, but separate traced run passed; do not conflate status/timing. Trace sums include reference work and are not case latency. This profile does not establish a whole-program bottleneck.

