# R7 archived performance analysis

## Scope and evidence

Analysis uses the archived R7 evidence in this directory and the prior R4 preflight archive in `results/gpu4-r4-submit/screen`. The captured R7 provenance identifies baseline `9e38a3f9c10d7cec86ed51270f4df2f379af5607` (R4) and candidate `64cf95dd079787e47143561cfb0f173c6ea6a6bd`. No production kernel was changed. All derived tables are under this directory; CSV details are listed below.

## Headline

- Regression: all 32/32 cases AC, candidate sum **385.868 ms** (`regression/regression.json`); the row-level sum recomputes to the same value. R4 archived category candidate sum was **440.876 ms**. The raw delta is −55.008 ms (−12.48%), but the comparison is **unpaired**: R7 regression per-case timings versus R4's archived independent category medians. Do not interpret as a controlled speedup or a judge score.
- Category movement (R7 sum vs R4 archived candidate sum): A1 10.239 vs 11.250 ms (−8.99%); A2 80.976 vs 45.349 (+78.56%); A3 79.020 vs 80.740 (−2.13%); A4 91.969 vs 118.773 (−22.57%); A5 109.452 vs 167.952 (−34.83%); A6 10.632 vs 12.713 (−16.37%); A7 3.150 vs 3.669 (−14.15%); A8 0.430 vs 0.430 (0.00%). R7 A2 is the pronounced regression; A4/A5 account for major improvements. The comparison remains unpaired and includes different measurement procedures.
- Stability: 15/15 five-repeat observations AC across a04/r6_native, a13/r6_addr and a16/r7_prefetch. Candidate timing ranges were respectively 0.297–0.298 ms (range .001), 9.004–9.163 ms (range .159), and 1.488–1.492 ms (range .004). These are measured timing repeatability checks, not broad suite stability.
- TMA probe: PASS, 65,536 bytes, zero errors, RTX 5090 cc 12.0 (`tma-run.log`).

## FP8 guard and mixed precision

The screen includes seven FP8 mode/case rows: three intended-path AC but slower, one candidate TLE, and three fallback paths. Eight mixed64/mixed128 rows are slower or repeat-inconsistent. The FP8 measured ACs are **not wins**: r7_fp8_3 a05/a06 took 18.971/18.980 ms against 13.523/13.579 ms baselines (ratios 1.403/1.398); r7_fp8_4 a05 took 23.652 vs 13.945 ms (1.696). Error remained accepted, but performance was worse.

Guard/fallback classification matters: on r7_fp8_3 a08 and r7_fp8_4 a08/a09, output status AC came from the baseline path (`r2_pack_once_seg256` or `r1_simt128`), `expected_path=false`, `guard_fallback=true`; these are fallback ACs, **not** optimized-path AC evidence. r7_fp8_3 a07 selected its intended path but timed out (9.193 ms vs 7.4 ms limit); that is an actual candidate failure, not a guard fallback. Mixed64 cases a09–a12 are valid AC but slower (ratios 1.79–2.25); mixed128 a09/a10/a12 similarly slower (1.24–1.88), while a11's repeat candidate TLE at 98.142 ms versus 67 ms. See `fp8_guard_and_mixed.csv` for decisions/timings and pair metadata in source archive.

## Same-binary engine comparison

`engine/pairs.json` records **27 valid paired trials** (3 cases × 3 modes × 3 repeats), all AC, same input SHA per case, expected dispatch path, and no guard fallback; controls are `r6_x4`. Per-case median new/base time ratios:

| Mode | a14 | a17 | a20 | Interpretation |
|---|---:|---:|---:|---|
| r7_prefetch | 1.0043 | 0.9987 | 0.9989 | Essentially parity; tiny differences within noise |
| r7_producer | 1.0647 | 1.0620 | 1.0534 | 5.3–6.5% slower |
| r7_producer_prefetch | 1.0596 | 1.0458 | 1.0331 | 3.3–6.0% slower |

This isolates engine variants relative to r6_x4 on identical inputs; it is not the R4 comparison. Exact records and medians are in `engine_pairs.csv` and `engine_summary.csv`.

## Failure / partial-run status

The final screen manifest has 138 pair attempts; 13 mode/control groups yielded 50 summary rows in `screen/summary.csv`. There are **seven invalid/incomplete screen pair attempts** in the archived manifest (a23 repeat 2 plus a26, a28–a32); their logs say `srun: error: Unable to allocate resources: Required partition not available (inactive or drain)`. The uncompleted attempts are infrastructure failures, not WA and not fallback measurements. The run did not obtain valid candidate evidence on these entries; do not infer correctness or performance from missing values. The user-provided evidence note also records all 12 launch failures in the NVIDIA partition, seven independent failures, and the final seven screen failures as infra; preserve this as an infrastructure limitation, not an algorithm verdict. The independent set has 7/7 incomplete pairs, summarized separately in `independent_failures.csv`. The R7 regression suite itself is complete 32/32 AC.

## CSV inventory and verification

- `regression_cases.csv` — the 32 original case rows, copied from archived regression CSV.
- `regression_categories.csv` — category sums and explicitly unpaired R4 comparison.
- `screen_pairs_summary.csv` — 50 source screen summary rows, preserving decisions and pair timing fields.
- `stability_summary.csv` — computed five-observation min/median/max/range summaries.
- `engine_pairs.csv`, `engine_summary.csv` — 27 raw paired rows and nine case/mode median comparisons.
- `fp8_guard_and_mixed.csv` — 15 FP8/mixed mode-case decisions and classifications.
- `failures.csv` — 17 incomplete/invalid pair records from final screen manifest (7) and independent manifest (7), plus 3 screen guard fallbacks; explicit classification prevents fallback AC from being conflated with infra.
- `independent_failures.csv` — all 7 independent summary rows.

Counts, per-category sums, total 385.868 ms, 15 stability trials, 27 engine pair records, 50 screen summary entries, and all 7 independent failure rows were recomputed/read against archived CSV/JSON sources. CSVs preserve provenance context and do not claim new GPU execution or official judge acceptance.

## SASS, profiling and remaining gap

`cuobjdump` from the exact tested binary produced `sass/hw4a.sass.txt.gz` and `sass/resources.txt`; SHA and full version are preserved. `sass-analysis/` contains selected function blocks and per-function static instruction-site counts. Prefetch-only has 72 LDSM, 30 LDGSTS, 144 IMMA and 10 BAR.SYNC sites, 62 registers; producer and producer+prefetch each have 8 LDSM, 8 LDGSTS, 16 IMMA and 2 BAR.SYNC sites, 64 registers. Counts are static sites affected by loop unrolling and predicates, **not dynamic instruction counts**. LDGSTS is not relabeled as a literal CPASYNC mnemonic. Resource records indicate zero local bytes/stack for these specializations; this is not dynamic replay proof of no spills. FP8 symbols show different tensor mnemonics; raw instruction evidence remains available.

All 12 planned profile trace launches and all seven independent inputs were rejected because the NVIDIA partition was drain; **no Nsys or NCU reports were produced**. Consequently INT8 engine-only TOPS, eligible warps, scoreboard, tensor activity, FP8 packing/GEMM/reconstruction decomposition, and actual producer/consumer overlap are unavailable for R7. Do not infer copy hiding from static SASS or the ordinary matched timing. The 27 engine pairs establish that producer and combined variants were slower for these samples, not why. NCU replay was not run and is not an ordinary verdict.

The runner permits the next case under a mode after a failure. Thus `r7_fp8_3` a08 was tested after its a07 TLE; the a08 fallback is preserved, and other candidates continued. It also permitted diagnostic trace TLE to proceed to profile by design, but all profile launches here failed at scheduler admission.

Historic R4 local 440.876 ms versus 172.5 ms goal is 268.376 ms away; R7 local 385.868 is 213.368 ms away, requiring ~55.30% reduction. These are unpaired local observations, not official Judge scores. Partition state was `nvidia drain` at final check. No full Judge, promotion or main merge was performed.
