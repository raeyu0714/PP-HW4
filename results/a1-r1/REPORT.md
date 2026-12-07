# a1-native-tensor R1 measurement report

Source commit `9d34cc0b948cb619d1242d5dc96399f8c0907ec3`. Frozen baseline `8d0333d071a7dd0436aace40a19d5d1f18fb444c` (32/32 official AC, 749.07). Builds use CUDA 13.3 sm_120. All eight branch packaging checks and self-tests passed. Separate baseline/candidate binaries and GPU4; no kernel modification, no official judge.

Evidence paths are relative to this folder: `raw/` contains screen, repeat and profiling; `build/` and `baseline-build/` contain build/source hashes and logs; benchmark tables are alongside this report. First Nsys attempts failed TMPDIR permissions; retry A2 a05 and A7 a28 timed out. Preserve these logs; no substitute. NCU reports are instrumented; performance numbers use nonprofiled paired driver. Full-process Nsys includes validation/reference, which are not GEMM call overhead. Separate case medians are not a single category run. No complete category total is claimed for incomplete coverage.

# a1-native-tensor — R1 benchmark screen and repeats

Independent GPU4 paired measurements against the captured baseline. Times are milliseconds; ratio < 1 is faster. Numerical error is the driver-reported error (not a cross-case aggregate).

## Coverage

- No complete category-wide R1 result is supported by this targeted case selection. Repeated case-level results below cover only the explicitly screened subset.

## Case results

| mode | case | screen new (status/ms) | repeat valid | median base → new ms | ratio | error | actual candidate path |
|---|---|---:|---:|---:|---:|---:|---|
| r1 | a01 | AC / 0.99 | 3/3 | 1.179 → 0.992 | 0.841 | 4.287e-07 | r1_native128 |
| r1 | a02 | AC / 5.628 | 3/3 | 7.616 → 5.662 | 0.744 | 6.806e-07 | r1_native128 |
| r1 | a03 | AC / 3.172 | 3/3 | 3.775 → 3.423 | 0.917 | 2.94e-05 | r1_native128 |
| r1_async64 | a01 | AC / 1.102 | 3/3 | 1.195 → 1.131 | 0.945 | 4.287e-07 | r1_async64 |
| r1_async64 | a02 | AC / 7.184 | 3/3 | 7.85 → 7.191 | 0.917 | 6.806e-07 | r1_async64 |
| r1_async64 | a03 | AC / 3.597 | 3/3 | 3.781 → 3.596 | 0.951 | 2.94e-05 | r1_async64 |

## Interpretation

- Repeat median is reported only when all three repeat pairs are valid; screen is a one-pair filter, not an extra repeat.
- TLE is preserved as an outcome, not misreported as numerical failure; incomplete or missing pairs are not imputed.
- Actual traced backend/path is shown separately from the requested mode label. A fallback path means the candidate did not exercise the intended new kernel on that case.
- This is a preliminary isolated benchmark, not an official judge result or category-wide claim unless all category cases have complete evidence.

Files: `benchmark.csv` has each captured screen/repeat trial; `case-summary.csv` has condensed per-case results.

## TLE / execution caveats

- `r1` a03 repeat trial 2: baseline `AC` (3.788 ms), candidate `TLE` (21.011 ms); traced paths `v4_native_group` / `r1_native128`. A TLE is a time-limit outcome, not a numeric error.
- `r1_async64` is an older async64 control path, not a new R1 kernel; treat it as a control, not a new-kernel win. The `r1` a03 repeat set contains a candidate TLE, so do not treat its median of AC-only trials or its category as fully passing.
- Screen selection follows the host `pp-hw4-r1-screen.py` case/mode map; omitted category cases were not measured and must not be inferred from these targeted screens. “Complete repeats” below means three valid pairs for that selected case only, never full-category coverage.


# A1 — native tensor profiling

## Evidence and bottleneck
R1 case a02 (`profile/a02-r1`): Nsight Systems candidate `r1::native128<false>`: 4 launches, 24,406,078 ns total (6.102 ms average); reference `ppd::k_ref_gemm<__half>`: 1 launch, 687,265,037 ns. NCU captured `native128<0>` (block 256, grid 128×64), duration 6.30 ms; SM throughput 93.19%, memory throughput 64.09%, DRAM throughput 13.14%, achieved occupancy 49.19% (theoretical 50%). Candidate compute is active near SM ceiling; NCU DRAM fraction is notably lower than SM throughput, but this single-kernel profile cannot prove whole-run bottleneck.

R0 a02 NCU captured a different kernel, `rectangular_tiles<64,64,...>`: duration 8.13–8.14 ms, SM 74.09–74.27%, memory 66.16%, DRAM 17.65%, occupancy 65.78–65.80%. R0 Nsight candidate total 32,219,671 ns / 4 launches (8.055 ms avg); reference 820,059,375 ns. The explicit R1 async64 control (`a02-r1_async64`) captures `rectangular_tiles<64,64,1,0,1,1,0>`: 7.49 ms, SM 86.16%, memory 72.65%, DRAM 19.22%, occupancy 65.77% (theoretical 66.67%), 62 registers/thread. Its different kernel means it is a useful control, not a native128 comparison.

## Limitations
R1 vs R0 is a kernel/path change, not identical-kernel comparison. Nsys launch sums, NCU replay duration, and ordinary run median are different scopes; reference/checker dominates trace duration, so do not claim candidate timings from full trace totals. Captured metrics are for the named launch only.

