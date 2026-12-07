# a7-irregular R1 measurement report

Source commit `c2c0b97016cc585cc4a37ec1dfbec0114f2226ad`. Frozen baseline `8d0333d071a7dd0436aace40a19d5d1f18fb444c` (32/32 official AC, 749.07). Builds use CUDA 13.3 sm_120. All eight branch packaging checks and self-tests passed. Separate baseline/candidate binaries and GPU4; no kernel modification, no official judge.

Evidence paths are relative to this folder: `raw/` contains screen, repeat and profiling; `build/` and `baseline-build/` contain build/source hashes and logs; benchmark tables are alongside this report. First Nsys attempts failed TMPDIR permissions; retry A2 a05 and A7 a28 timed out. Preserve these logs; no substitute. NCU reports are instrumented; performance numbers use nonprofiled paired driver. Full-process Nsys includes validation/reference, which are not GEMM call overhead. Separate case medians are not a single category run. No complete category total is claimed for incomplete coverage.

# a7-irregular — R1 benchmark screen and repeats

Independent GPU4 paired measurements against the captured baseline. Times are milliseconds; ratio < 1 is faster. Numerical error is the driver-reported error (not a cross-case aggregate).

## Coverage

- No complete category-wide R1 result is supported by this targeted case selection. Repeated case-level results below cover only the explicitly screened subset.

## Case results

| mode | case | screen new (status/ms) | repeat valid | median base → new ms | ratio | error | actual candidate path |
|---|---|---:|---:|---:|---:|---:|---|
| r1 | a28 | AC / 1.595 | 0/3 | incomplete |  |  |  |
| r1_split8 | a28 | AC / 0.44 | 3/3 | 0.679 → 0.497 | 0.670 | 9.19e-05 | r1_native_split |

## Interpretation

- Repeat median is reported only when all three repeat pairs are valid; screen is a one-pair filter, not an extra repeat.
- TLE is preserved as an outcome, not misreported as numerical failure; incomplete or missing pairs are not imputed.
- Actual traced backend/path is shown separately from the requested mode label. A fallback path means the candidate did not exercise the intended new kernel on that case.
- This is a preliminary isolated benchmark, not an official judge result or category-wide claim unless all category cases have complete evidence.

Files: `benchmark.csv` has each captured screen/repeat trial; `case-summary.csv` has condensed per-case results.

## TLE / execution caveats

- `r1_split8` a28 repeat trial 1: baseline `TLE` (2.907 ms), candidate `AC` (0.497 ms); traced paths `v3_ptx_async` / `r1_native_split`. A TLE is a time-limit outcome, not a numeric error.
- `r1_split8` a28 repeat trial 3: baseline `AC` (0.592 ms), candidate `TLE` (2.073 ms); traced paths `v3_ptx_async` / `r1_native_split`. A TLE is a time-limit outcome, not a numeric error.
- Screen selection follows the host `pp-hw4-r1-screen.py` case/mode map; omitted category cases were not measured and must not be inferred from these targeted screens. “Complete repeats” below means three valid pairs for that selected case only, never full-category coverage.


# A7 — irregular / split CTA-reduce

## Evidence and bottleneck
R0 ordinary runs passed: a26 1.495 ms (error 5.789e-07, 32 MiB), a27 2.079 ms (1.654e-16, 64 MiB), a28 0.676 ms (9.190e-05, 96 MiB). R0 NCU a26 `rectangular_tiles<64,64,1,...>` 1.53 ms, memory 80.03%, SM 49.04%, occupancy 63.68%; a27 `compact_tiles<8,0>` 1.41 ms, memory 82.27%, SM 31.87%, occupancy 24.25%. R0 a28 Nsys identified `v3::ptx_tiles<1,...>` (4 launches / 0.975 ms total); NCU diagnostic captured `pack_native16<1>` (43.94 µs) and `ptx_tiles` (296.42 µs).

R1 profile exists for a28 split8. NCU captured `split_native<1>` at 50.75 µs, memory throughput 52.35%, SM 29.17%, occupancy 33.92%. R1 unprofiled log 1.084 ms AC; Nsys retry 0.445 ms AC. Paired repeated split8 medians varied: 2.907 ms TLE, 0.455 ms AC, 2.073 ms TLE. Thus no stable speedup conclusion. The split kernel's low SM fraction suggests low activity in this specific launch, but short microsecond launch and capture scope prevent whole-case bottleneck attribution.

## Limitations
R1 a28 initial NSYS retry timed out at Slurm limit; preserved artifacts show no usable R1 Nsys stats. Do not equate NCU microsecond duration to case latency. Paired repetitions are inconsistent and include TLE. No R1 A7 data for a26/a27. Existing R0 candidate kernel is `ptx_tiles`, while R1 captured `split_native`; no direct same-kernel profiler comparison. Available evidence does not establish a speedup or a split/reduce bottleneck.

