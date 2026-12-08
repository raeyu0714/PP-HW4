# R6 archived-results quantitative analysis

## Executive findings

- Archive provenance binds the candidate to commit `27eead2440a2a3e3005d70912c8023b7440de91b` and recorded baseline `9e38a3f9c10d7cec86ed51270f4df2f379af5607`; SHA-256 values are in the archive provenance JSONs. This is a local archived evaluation, not an official scoreboard entry.
- Regression exercised all 32 cases: 30 AC and two TLE (`a13`, `a16`). Both TLEs have sub-tolerance numerical errors in their logs; they are time-limit misses, not WA. There is no paired baseline regression in this stage. A prior separately timed R4 baseline is available and summarized below, but neither a paired R6-vs-R4 full-suite gain nor an R5 full-suite result is established.
- The broad screen contains 44 candidate/mode-case rows, not a full candidate-by-32 matrix. An additional eight deliberately chosen independent edge cases bring the combined summary total to 52 records; several rows are failed guard/fallbacks, non-gains, or one-shot exploratory checks, not a full candidate correctness/performance suite.
- Within the direct matched R5-workspace/R6 screen on common cases a14/a17/a20, R6/R5 candidate-time ratios vary by case and mode. For R6 address mapping: 1.091×, 1.003×, 0.997× (slower is >1); x4: 0.980×, 0.993×, 0.995×; pipe3: 1.069×, 0.983×, 0.984×; slab512: 1.072×, 0.895×, 0.987×. These are ratios of recorded candidate-screen medians, same case, not official aggregate ratios and not a general R6-vs-R5 claim. a20 R5-workspace screen has an anomalous 63.610 ms first screen versus 44.523 ms repeat, explaining why its screen ratio (0.551) differs from repeat (0.771); do not rely on that first R5 value alone.
- Independent guard probes confirm R6 CRT on a nonstandard aligned NT case (0.450→0.118 ms, ratio 0.262) and aligned X4 (0.468→0.119 ms, 0.254), but they do not substitute for the regular candidate suite. The digits2 aligned probe failed the expected-path/guard check. Native odd-TN worked (0.212→0.047 ms); skinny odd, split odd, and batch odd were slower or near parity. These are individual exploratory probes only.
- Repeated stability captures show real variability. For a17/R5-workspace, five ratios span 0.533–0.857 (median 0.839); a14/R5-workspace spans 0.578–0.853 (median 0.840). a04/R6-native has median ratio 0.745 across five repeats. These confirm directional stability in some comparisons, but not every individual trial is representative.

## Measurement scopes and ratios

`performance_screen.csv` preserves every screen row, with the recorded base/new medians and candidate/base ratio from that run. Values below one favor the candidate. A repeat ratio is a second set of paired measurements; neither is an official suite speedup.

The matched R5-workspace versus R6 values above compare each candidate's recorded screen time on the same case. They are candidate-time ratios (R6 candidate ms / R5 candidate ms), deliberately distinct from `screen_ratio` (candidate / baseline R4 measured in that paired trial). Since mode-specific baseline times and repetitions differ, do not confuse these scopes or average the ratios into a headline score.

The local R4 reference result of 440.876 ms versus the 172.5 ms target is a locally measured comparison, not an official score or proof of final benchmark standing. The archive has no official judge/scoreboard record establishing a score.

## Regression and coverage

- Regression: 32 unique case identifiers a01–a32; 30 AC, two TLE. a13 measured 35.355 ms against 35.0 ms; a16 measured 10.492 ms against 7.7 ms. Their statuses are TLE despite low errors. Detailed times, errors, limits and workspace are in `regression.csv`.
- Screen: 44 rows across 14 mode names. Not every mode covers the same cases; repeated validation is selective. `coverage.csv` counts statuses/records by source and mode.
- Independent screen: 8 extra cases, only one per configuration. Four modes are faster on their deliberately selected case, while skinny and batch are slower and split is near parity. No cross-case aggregate is justified.
- Candidate designs with A2/A3-style digit expansion are materially slower on the recorded checks: digits2 a05–a08 candidate/base ratios 1.24, 1.74, 2.10, 1.59; digits3 a09 ratio 1.58. FP32 fallback/checks a09/a10/a12 have ratios about 1.265/1.265/1.277. The digits3 a10 and digits2-aligned rows failed expected-path/guard validation and have no valid timing ratio. These failures are not regular-run correctness verdicts for the other modes.
- `stopped_modes.json` records digits2/digits3 stopping due to fallback/path-guard and NCU capture stops due to capture-WA or capture-TLE. Those must not be conflated.

## Stability telemetry

`stability.csv` contains 20 repeated paired trials (5 each for a04 R5-native, a04 R6-native, a14 R5-workspace, a17 R5-workspace). `stability_summary.csv` gives n, median/min/max ratio and median times. Pairwise GPU telemetry is available beside those logs for a04 and a17/a14, but is not a continuous device-telemetry series for the whole archive. The logs show RTX 5090 current clock/temp/power samples at points in runs; treat them as sparse contemporaneous snapshots, not sustained clocks, energy measurements, or causal explanations for timing. No extrapolation from sparse telemetry is made.

## Profile evidence and cautious bottleneck interpretation

NSYS produced usable reports/statistics for 11 case/mode rows (one NSYS row per NCU row in `profile_status.csv`); all recorded NSYS capture/analysis/stats exits are zero. The profile runs are instrumented diagnostic captures, not the ordinary uninstrumented timing set.

For a17 (8192³, q=46, 14 actual moduli), four linked NVTX call ordinals are summarized in `a17_profile_telemetry.csv`. Each call shows eight GEMM launches, two packing launches and eight reconstruction launches: launch counts denote slabs/chunks, not 14 moduli. Across calls, the second-through-fourth-call GPU GEMM summed times were approximately 53.26–55.17 ms for R5-workspace and 53.26–59.03 ms for R6 variants; reconstruction ~3.83–4.19 ms; pack ~2.44–2.59 ms. The R6 x4 profile's second call had the lowest GEMM sum among these shown (53.26 ms), while address mapping was near 59.0 ms. This profile ordering is only diagnostic; it must not override ordinary end-to-end comparisons.

`logical_tops_14moduli` uses **2×M×N×K×14 / sum(engine GEMM kernel durations)** for the correlated eight GEMM slab launches, not launch count × work per modulus. It is an engine-only logical rate and excludes setup/packing, reconstruction, validation, host overhead, and any unlaunched work. It is not whole-program TOPS. The CSV includes all four calls and the actual moduli count. Sampled `clock64` phase cycles (where present in raw timing logs) are phase-specific observations, not additive cycles for unsampled phases; they cannot be converted into end-to-end time savings or complete a phase budget.

The available Nsys kernel summaries put pack and reconstruction below the primary GEMM sum in these large a17 profiles. They do not prove a global bottleneck or causality. One potential competing contribution is host-side allocation: the first linked calls report ~11.6–14.0 ms in traced CPU alloc/free calls (especially async allocations), whereas subsequent calls are ~0.02 ms; host call durations are separately recorded, and the NVTX host range does not imply GPU completion. The first call is not safely comparable to later calls as a steady-state sample. For R6 pipe3, first-call host range and GPU gap are unusually large; this is not evidence that the kernel's pipeline itself is slower, nor is the GPU gap full-device idle. Per-call phase sums and activity unions can overlap and have different scopes.

## NCU outcomes and instrumentation limits

`profile_status.csv` records NCU case-level outcomes separately from ordinary candidate runs: 6 capture-WA, 1 capture-TLE, and 4 capture-AC among 11 profile rows. The a17 R5-workspace and R6 CRT NCU captures end in WA because the profiler replay run exceeded the workspace limit (e.g. slab512 logged 8788 MiB versus the 4096 MiB limit), even though reported numerical error was small and normal uninstrumented a17 runs were AC. This instrumentation-induced WA is not an ordinary run WA. a04 native NCU ended TLE. These are profiler-capture failures/statuses, not evidence that unprofiled R6 cases failed correctness.

Raw `.ncu-repz` reports are archived for the captures. Some AC cases have exported `metrics.csv` files; the WA/TLE-gated captures generally do not have exported metric CSVs, despite raw report presence. Subsequent offline import of the five existing reports successfully exported selected-kernel replay metrics; see `a17_ncu_offline.csv` and the clarification below. The associated instrumented runs still failed their workspace verdicts, so these metrics do not establish ordinary correctness or end-to-end bottlenecks. The presence of a raw report alone is not proof of usable metrics. Do not equate any single kernel's NCU values with end-to-end efficiency.

## Deliverables

Machine-readable files in this directory:

- `performance_screen.csv` — all 44 screen summary rows, including decisions and first/repeat paired times.
- `independent_cases.csv` — eight independent guard/edge probes.
- `matched_screen_raw.csv` — matched-case screen records for R5-workspace and R6 variants; `candidate_ms` and paired baseline ratio kept distinct.
- `regression.csv` — full 32-case R6 regression results.
- `stability.csv`, `stability_summary.csv` — repeated paired data and group summaries.
- `coverage.csv` — counts by mode/source, plus regression totals.
- `profile_status.csv` — per-case/mode profiler statuses and export gates.
- `a17_profile_telemetry.csv` — four-call phase/launch/host/GPU-union data and engine-only logical TOPS.
- `a17_profile_kernel_categories.csv` — kernel activity category sums across call ordinals.

Raw evidence and offline exports are under `stages/`; no production kernel was changed. No full Judge or merge was performed.
## Offline NCU exports and category reference

Five retained a17 NCU reports were imported **offline** without rerunning GPU jobs. Each includes one matching kernel; all five full replay runs reported workspace WA, so values are diagnostic replay counters only. R5 workspace / addr / x4 / pipe3 / slab512 respectively: registers **127 / 72 / 64 / 64 / 64**, measured spill instructions **0 / 0 / 0 / 0 / 0**, active warps **33.15 / 49.53 / 65.51 / 33.03 / 66.11%**, eligible warps per scheduler per active cycle **0.271 / 0.085 / 0.106 / 0.122 / 0.107**, tensor active cycles **31.97 / 31.89 / 31.90 / 32.38 / 31.90%**, shared allocation **25.6 / 25.6 / 25.6 / 37.888 / 25.6 KB**. Long-scoreboard issue ratios are **7.395 / 46.118 / 39.630 / 3.824 / 40.775**; these ratios are not percentages of wall time. Higher occupancy did not guarantee more eligible warps; metric differences do not by themselves prove cycle-level causation. Raw exports, units, and errors are retained alongside reports.

`category_reference.csv` gives all eight four-case totals for the **prior separately run R4 candidate preflight** and the R6 keep regression. They are not paired and R6 A4 includes two TLEs; totals containing TLE cannot be treated as accepted category performance. R4/R6 observed ms: A1 **11.250/11.028**, A2 **45.349/55.712**, A3 **80.740/81.982**, A4 **118.773/139.566 (two TLE)**, A5 **167.952/134.034**, A6 **12.713/13.689**, A7 **3.669/3.460**, A8 **0.430/0.447**. This is diagnostic only, not a significance test or score. The historic local R4 440.876 ms is **268.376 ms** above 172.5 ms (requires 60.87% reduction); it was not an official score.

R6 digit3 fallback in screen and digit2 fallback in independent meant digit profiles were not run after stop; thus no R6 digit packing/compute/reconstruction decomposition exists. R6 FP32 a09 Nsys recorded one SIMT kernel ~30.432 ms on its first linked call and no separate pack/reconstruction category, but this is not a full A2/A3 result. Strict stage controller tracks failed modes globally; completed stage markers mean the stage loop terminated, not that every planned case was executed or AC.
