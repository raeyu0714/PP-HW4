# a6 — Skinny / K extremes

## Evidence and bottleneck assessment
- Captures: all four cases have Nsys; a21/a23 NCU-real and a22/a24 NCU-targeted actual-kernel CSVs. The latter were necessary because the real captures had no matching kernel. a22 `simt_kernel<double>`: 14.91 ms, occupancy 39.58%, SM busy 70.08%, DRAM 8.22%, 145 GB/s. a24 `simt_split_tiles`: 2.77 ms, occupancy 93.89%, SM busy 55.84%, DRAM 22.76%, 401.61 GB/s. Do not treat no-match NCU-real as evidence of no work.
- a21 timeline: generator 7.349 ms (32.6%), reference 7.061 ms (31.3%), GEMV candidate 4.620 ms (20.5%). NCU GEMV 1.16 ms, occupancy 82.99%, SM busy 85.22%, DRAM 52.87%, 933.12 GB/s. Actual kernel is well occupied, unlike generic “skinny means underfilled” assumption; launch/setup and validation loom in overall trace.
- a22: generator 96.519 ms (57.4%), `simt_kernel<double>` 59.721 ms (35.5%), reference only 6.266 ms. NCU actual SIMT 14.91 ms, occupancy 39.58%, SM busy 70.08%, DRAM 8.22%, 145 GB/s. Low DRAM plus moderate busy/occupancy indicates non-bandwidth-limited path; candidate repeat for skinny_cols regresses 142.8% (36.281 vs 14.947 ms).
- a23 timeline candidate rectangular tiles 4.595 ms (7.8%) while error checker 34.056 ms (57.9%); NCU candidate tile 1.15 ms, occupancy 64.83%, SM busy 87.55%, DRAM 51.23%. a24 Nsys split-tile aggregate 11.055 ms (21.4%) vs reference 28.343 ms (54.9%); candidate NCU metrics above. Repeat `longk_split` a24-128 regresses 15.3%; a24-256 neutral.

## Limits / missing
All 4 have Nsys and valid actual-kernel NCU captures; a22 and a24 use `ncu-targeted.csv` because `ncu-real` did not match. Nsys case-level percentages include reference/checks and cannot directly infer candidate implementation wall time.
