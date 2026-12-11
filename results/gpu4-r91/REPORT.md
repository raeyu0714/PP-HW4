# R91 archived evidence analysis

## Executive findings

- Archive: `evidence/`; analysis artifacts are in this directory.
- Build completed: `build.exit` is `0`. Recorded binary SHA-256: `223b89da1883c9e884dffcf3e22e72eae0fb67d3aca6967ed5ccc9c6c14b4c70` (`hw4a`). Regression/stability compare R82 commit `b9c6542f780ff1ed17a43a080b8096266948b258` to R91 `9df338c4515a5e18dd014af387cb7a3fc897b564`. The engine comparison holds the source SHA constant and changes mode from `r91_keep` to `r91_pairk`.
- Counts verified from parsed logs and pair manifests: 139 paired records; 556 timing/trace sections; 1,668 individual `run N` timing observations in the CSV. All expected timing and trace sections were present; no parse mismatches.
- Independent probes: 14/14 candidate timing AC; 14/14 candidate trace AC. This is a targeted, non-official set, not 14 of the official 32.
- R82-to-R91 regression: 31/32 unique candidate timing cases AC; paired AC also 31/32. The sole candidate timing failure is `a01`, one TLE in three trials. Across 96 candidate trace-new runs, 94 are AC and two are TLE (both a20, trials 1 and 3). No WA or RE appears in parsed timing/trace result sections.
- Stability: `a05`, `a06`, `a07` are candidate AC in all five pairs; `a27` has the same single TLE in both R82 and R91 (trial 4), so is not a regression uniquely attributable to R91. `a06` candidate trace is explicitly `r9_reuse_full`.
- Engine probe ordinary timing: three large FP64 cases (`a14`, `a17`, `a20`) pass in all three pairs. The candidate trace selects `r9_pairk` on each, but traced candidate execution is AC in all nine engine pairs; the ordinary timing pass must not be conflated with traced-mode performance. Candidate ordinary medians improve relative to the paired baseline medians, but this narrow mode experiment is not a complete benchmark suite.

## Archive scope and provenance

The evidence tree has four capture groups: `independent/`, `regression/`, `stability/`, and `engine/`. Pair manifests identify each trial and log; the analysis reparsed the actual log bodies for statuses, errors, workspace, trace path, and the three printed raw timings per result. It did not treat a manifest summary or a scheduler exit code as the result. All 139 pair records have four sections (TIMING base/new and TRACE base/new), each with three raw samples: 139 × 4 × 3 = 1,668 CSV rows. The CSV retains the exact case, trial, scope, source log path, and reported median alongside each raw sample.

- **Regression source identity:** `r82_keep` vs `r91_keep`; source commits and binary hashes are recorded in `regression/provenance.json`. Each a01–a32 case has a SHA-256 recorded there.
- **Stability source identity:** the same R82/R91 pair; five repeats for each of a05, a06, a07, a27; input hashes in `stability/provenance.json`.
- **Independent probes:** 14 named, one-pair probes, each with a recorded case hash in `independent/provenance.json`.
- **Engine mode experiment:** source SHA and binary SHA are identical in both configurations; R91 keep vs R91 pair-K mode; three pairs each for a14/a17/a20, with input hashes in `engine/provenance.json`.
- `build.sha256` records hashes of `gemm.cu`, `gemm_device.cuh`, and `hw4a`. Build log and exact archived inputs/logs remain under the evidence root.

The capture logs identify the machine as `gpu4`, NVIDIA GeForce RTX 5090. This report does not claim that the archive is an official Judge submission or score.

## Count and verdict audit

| Capture group | Pair records | Unique cases | Candidate timing verdicts | Candidate trace verdicts | All role sections | Raw sample rows |
|---|---:|---:|---|---|---:|---:|
| Independent probes | 14 | 14 | 14 AC | 14 AC | 56 | 168 |
| R82 vs R91 regression | 96 (32 × 3) | 32 | 95 AC, 1 TLE | 94 AC, 2 TLE | 384 | 1,152 |
| Stability repeats | 20 (4 × 5) | 4 | 19 AC, 1 TLE | 20 AC | 80 | 240 |
| Engine mode pairs | 9 (3 × 3) | 3 | 9 AC | 9 AC | 36 | 108 |
| **Total records** | **139** | — | — | — | **556** | **1,668** |

“Candidate timing” means the `TIMING new` result. “Candidate trace” means the `TRACE new` execution, which has its own independent status. In the 96 regression records the candidate trace status is AC for 94 attempts and TLE for two a20 attempts; the runner accepts trace TLE for its trace-path gate. This is separate from the ordinary timing verdict. The stability TLE is likewise a `TIMING new` result for a27 trial 4; both base and new timed executions TLE there, while both traced executions AC.

## Regression details: R82 to R91

R91 is AC in 31 of 32 cases in all three timing attempts except `a01`, whose candidate timing status sequence is `AC|AC|TLE`; baseline is `AC|AC|AC`. The a01 failed attempt has raw candidate timing samples of 13.335 ms max and a 4 ms limit; the R91 timing record has no median because the attempt is TLE. The other a01 candidate timing attempts recorded medians 1.048 and 1.045 ms. Its trace-new path is `r1_native128` and trace executions pass, so the trace log must not be substituted for the failed ordinary timing attempt.

Among the 31 passing regression cases, most per-case paired median comparisons favor R91, but there are visible slowdowns and near ties. Material median slowdowns include a14 (41.099 → 52.714 ms), a17 (41.310 → 52.826 ms), and a20 (20.982 → 31.033 ms). Several sub-millisecond cases are essentially tied at displayed precision; do not overinterpret tiny differences. Conversely a05, a07, and a08 have clear median reductions. These are individual case comparisons; this report does **not** add rounded case medians into an asserted total or infer an overall speedup/score.

R91 trace path observations are per-case and actual, e.g. a05=`r9_direct_full`, a06=`r9_reuse_full`, a08=`r9_direct_seg`, a09–a12=`r9_mixed_kahan`, a13/a15/a16/a18/a19=`r9_crt_bound`; the medium/large FP64 a14/a17/a20 regression traces still show `r8_tma_sw64`. Smaller or special cases use other routes, including `r1_native128`, `r8_native_sw64`, `r6_native64`, `v4_gemv_vec`, `r1_fp64_32x16`, `v2_tiled_split_fp32`, `v4_native_group`, `r1_int_stream_p8`, `r6_split32`, `r2_batch_vector`, and `v4_batch_fp32`. See the raw CSV/logs for every case and trial; the path list is not a global expected-path contract.

## Stability repeats

Five pair records per case provide a better look at repeatability for a05/a06/a07/a27 than the three-run regression sample. All five a05, a06, and a07 candidate ordinary timings pass. In particular a06 candidate ordinary timing medians are around 9.8–9.9 ms, while its candidate traced route consistently identifies `r9_reuse_full`; the R82 baseline trace is sometimes slow and one traced baseline trial exceeds the limit, though the ordinary timing baseline rows pass. This reinforces the need to keep ordinary timing and instrumented trace measurements distinct.

For a27, trial 4 is TLE in both base and new ordinary timing (reported median exceeds the 7.2 ms limit); the other four ordinary timing trials pass for both. Candidate trace is AC in all five paired attempts and identifies `r1_int_stream_p8`, but a trace pass does not turn the ordinary timing TLE into AC. This is a shared/flaky case in this sample, not evidence that R91 alone caused the TLE.

## Independent probe families and routing

All 14 named independent probes are AC in baseline and candidate ordinary timing and trace. Their purpose is targeted behavior, not official suite coverage:

- **Direct/full and segmented paths:** `direct-full-nt`, `direct-full-fp64-tn`, `direct-seg-tn` use `r9_direct_full` / `r9_direct_seg` and pass. These one-pair checks show large relative improvements in this small-probe timing range, but are not a basis for a suite-level speedup claim.
- **Wide scaled retry:** `wide-scaled-retry` routes to `r9_reuse_full` in trace and ordinary timing passes; untraced timing does not itself print the path.
- **Mixed precision K-tail/transposes:** `mixed-nn-k-tail`, `mixed-nt-k-tail`, `mixed-tn-k-tail`, `mixed-tt-wide` route to `r9_mixed_kahan` and pass. Relative timing is mixed: `mixed-nn-k-tail` and `mixed-tn-k-tail` are slower in the candidate timing capture than baseline; the other two are faster. This is why the report preserves per-probe measurements rather than smoothing them into a collective claim.
- **Fallback coverage:** `mixed-odd-k-fallback` and `mixed-odd-output-fallback` have `expected_path` **None** in the provided CSV summary (blank field), and actual candidate trace path `r1_simt128`. The strict odd-output probe `strict-odd-output` also has expected path None and routes to `r1_int_stream_p8`. Do not fill the missing expected-path contract with a guessed route; actual trace is independently reported.
- **Strict arithmetic and small batch:** `strict-tn` and `strict-wide-odd-k` route to `r9_crt_bound`; `native-small-batch` routes to `r2_batch_vector`. All pass. The CSV contains each actual log-derived error, workspace, limit, and sample.

## R91 engine mode experiment

Three paired cases compare `r91_keep` against `r91_pairk` with source and binary hashes held fixed. Candidate candidate-trace path is `r9_pairk` for all three cases. Reported candidate timing medians vs baseline medians are: a14 40.345 vs 63.807 ms; a17 40.249 vs 53.643 ms; a20 20.620 vs 30.411 ms. Candidate timing sample values and limits are in the raw CSV; trace a20 results are AC in this engine stage. Errors are 2.76e-15, 2.667e-15, and 2.246e-15 respectively, and workspace is approximately 2,080 MiB for a14/a17 and 1,632 MiB for a20. These are three paired experimental cases only; do not extrapolate to all 32 cases or present a combined score.

## Errors, paths, workspace, and limits

- All parsed candidate result sections are AC or TLE. **No WA or RE result was found** in timing or trace sections. Build exit is zero. This statement concerns archived observations only; it is not a claim about unseen test inputs.
- The log's `RESULT` error value is recorded exactly in the CSV; status `AC` reflects the runner's verdict under that case's configured tolerance, not zero numerical error.
- Raw per-run sample time, reported median, case limit, max error, and workspace are separate facts. The CSV includes all three samples for each result section and the paired log reference. Path is read from `PP_GEMM path=` trace lines; ordinary timing sections often intentionally have no path (empty path field).
- Independent probes have a generous 10,000 ms case limit; this does not make them representative of official performance limits. Workspace is recorded per result, not summed across concurrent or distinct runs. Limits/workspace must be interpreted per case.
- The source `summary.csv` files are retained unchanged under the evidence tree and are useful indexes, but raw logs are the basis for this audit. R91 category metadata's `candidate_ac_count` is not identical to all run statuses in the regression because the category file describes per-case unique candidate outcomes, not all attempts; this audit therefore states both unique-case outcomes and repeat/trial counts explicitly.

## Caveats and interpretation limits

1. These are archived controlled/manual runs, not an official judge result. No leaderboard, score, or official acceptance is claimed.
2. The local regression has three paired trials per case, but only one of three candidate ordinary timing attempts for a01 TLEs. The a27 five-repeat sample demonstrates shared timing instability/TLE in both versions.
3. GPU clocks and warm-up/host/GPU load vary across logs; some first samples are outliers (e.g. cold starts). The raw CSV is the proper basis for later statistical work; a displayed median alone hides spread.
4. Traced runs instrument path selection and may perturb timing. Do not compare traced timings as if they were the ordinary `TIMING` benchmark, or substitute a trace AC for a timing TLE.
5. The independent probes are deliberately selected and one-pair only, so they validate targeted routes/edge shapes but cannot establish full correctness or broad performance.
6. Engine mode coverage comprises three cases and cannot establish impact on other workloads. Regression slowdowns at a14/a17/a20 further caution against assuming mode gains generalize.
7. Rounded case medians are per-case descriptive figures. **No overall sum, speedup, or target score is calculated or asserted here.**

## Deliverables

- `REPORT.md` — this evidence-based analysis.
- `RAW_TIMING_SAMPLES.csv` — 1,668 raw timing observations (all four sections per pair, three samples each), with statuses, error, reported median, limit, workspace, trace path and source log path.
- `counts.json` — machine-readable count/status audit generated from the same parsed logs and pair manifests.

## Category results and requested diagnostics

`category.csv` follows the four-case A1–A8 grouping. A1 has **3/4** candidate cases AC across all three trials, so no complete category total is reported. Fully passing paired categories, R82→R91 sums of case medians (ms): A2 **41.185→26.028**, A3 **75.418→67.750**, A4 **62.334→72.797**, A5 **74.735→96.314**, A6 **10.709→10.690**, A7 **3.655→3.157**, A8 **0.425→0.431**. Individual high baseline variation affects these measurements. Because a01 fails, no complete 32-case R91 total or <255 ms target attainment can be asserted.

Regression `a01` third candidate trial **4.351 ms > 4 ms**, despite AC trace. Stability a27 trial 4 both baseline and candidate TLE (one TLE per side); two candidate raw samples exceeded 7.2 ms across five trials. The other three stability cases each passed all five trial medians; the complete original per-sample values and above-limit counts remain in the CSV and logs.

a06 trace selected `r9_reuse_full` after the integrated guard path; candidate trial medians were approximately 9.8–9.9 ms. R82 stability medians were noisy, so the incremental cost of rejection/retry is not isolated. A historical forced-direct fallback was slow, but is a different path and cannot establish integrated overhead. Nsys was not run: these ordinary measurements did not establish the conditional 'fallback cost too high'; packing/allocation/GPU-gap decomposition remains unavailable. No WA/RE was recorded, so `r91_safe` was not run.

Engine candidate trace is `r9_pairk` and baseline `r8_tma_sw64` in all nine same-binary pairs; baselines show substantial spikes, so the apparently large candidate gains cannot be reliably attributed to BK128. Ordinary dispatch is inferred from separate trace invocation. Exact case/phase/status/error/workspace and all 1,668 raw samples are preserved; no Judge, main merge or kernel edits.
