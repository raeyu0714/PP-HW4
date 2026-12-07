# R2 screen/repeat and profiling analysis

## Scope and method

- Source evidence: `raw/screen_repeat.csv`, pair-level `pairs.json`/logs, `raw/profile_status.csv`, `crt-8192.json`, `crt-16384.json`; R1 detailed profile is in integration/r1.
- 28 experiment rows comprise 24 distinct case IDs across 11 candidate modes (case IDs repeat across modes). Per-case paired timing uses independent baseline and candidate medians from the integration runner; it is not an official class ranking or full-category judge result.
- All 28 screens were AC, with trace and expected-dispatch-path validation in the pair records. The runner only sends a screen to three-repeat confirmation when paired ratio is <=0.98 (at least 2% gain) and AC. Ratios <1 favor candidate. Repeat rows are not available for cases rejected by the screen gate.

## Results

- 10/28 variants confirmed as candidate improvements; 16/28 screened out for no gain; 2/28 advanced to repeat but did not confirm. The latter were a01 (screen 0.9577, repeat 0.9902) and a06 (0.6990, repeat 1.0038): promising single screens, no repeat-confirmed win.
- Confirmed repeat ratios (baseline/candidate medians, milliseconds): a13 16.434/15.154, ratio .9228 (-7.72%); a15 23.918/22.440, .9413 (-5.87%); a16 3.066/2.967, .9655 (-3.45%); a18 16.348/15.209, .9303 (-6.97%); a19 16.444/15.067, .9113 (-8.87%); a28 default 0.605/0.084, .1417 (-85.83%); a28 wide 0.597/0.057, .0961 (-90.39%); a29 0.098/0.084, .8571 (-14.29%); a30 0.078/0.073, .9481 (-5.19%); a32 0.162/0.152, .9325 (-6.75%).
- Candidate wins by category (confirmed/experiment rows): A1 0/3; A2 0/4; A3 0/6; A4 3/4; A5 2/4; A6 0/2; A7 2/2; A8 3/3. These are counts of the tested variants only, emphatically not category coverage totals or full-category outcomes.
- A3 controls: a09 `r2_mixed32` was slower (29.261 vs 25.940 ms; ratio 1.1280); a11 was effectively flat (29.480 vs 29.502 ms; ratio .9993). Main `r2_mixed64` a09/a10/a11/a12 did not screen as gains; a10/a11/a12 were slower and a09 control confirms the tested mixed32 path does not rescue that case.
- A6 a22 baseline path had ratio 1.2274; tensor variant ratio 7.5366 (46.365 ms candidate vs 6.152 ms baseline). Avoid that tested tensor path. A7 a28 is a large improvement on these paired timings, but observed execution had occasional TLE outliers (details below), so robustness matters.

## Correctness, fallback and timeouts

- Pair manifest contains 64 records: 28 screen pairs plus 12 repeat sets × 3 pairs. Every recorded pair is valid; baseline and candidate status are AC; `numeric_ok`, `trace_ok`, `expected_path_ok` all pass. Candidate dispatch matched the requested trace for every recorded pair. There are no WA statuses in the recorded paired evidence.
- Raw logs do include occasional TLE timing observations: a10 and a11 in A3 main mode; a28 default and wide mode. These occur in trace runs, not timed runs: a10/a11 candidate TRACE and a28 baseline TRACE. The runner permits trace TLE while preserving it, so they do not appear as failed paired records. They indicate instrumentation/run variability; they are not candidate timed-run TLEs. No evidence of a candidate silently falling back to baseline: exact expected trace/path checks passed. The runner explicitly marks a pair invalid/stops further work on failed/fallback/TLE/WA pair. This validates only recorded calls, not every input or all judge cases.
- No runtime/error status was found in the captured pair/result logs. TLE observations are driver time-limit statuses, not process timeouts, not evidence of numerical WA. A separate TLE/WA fallback behavior guarantee across the entire submission was not established by this matrix.

## Profiling evidence and constraints

- Four NCU captures completed and exported successfully: a13 (`compact_async8`), a19 (`compact_async8`), a28 wide (`split_direct`), a29 (`batched_vector`). Profile status has capture/export exit 0. Captured runs are AC; NCU profile timing includes multi-second first-invocation/replay overhead and is not comparable to ordinary paired timings. Workspace recorded: 1684 MiB (a13/a19), 280 MiB (a28 wide), 662 MiB (a29), under 4096 MiB limit.
- NCU is targeted single-kernel replay, not whole-program timing. The R1 detailed profile report cautions against adding profile stages, host API spans, or activity gaps as savings. Its profiling used different R1 source and cannot directly explain R2 winner causes. NCU profile selection is biased: built-in `--profile` takes only confirmed winners (at most one winner per category). It consequently skips no-improve cases including a08, a14, a17 and a20, as well as all other non-winners; no inference about their kernel behavior from the absence of R2 NCU capture.
- R1 evidence supplies useful context, not proof of R2 opportunity: e.g. a14/a17/a20 are int8-stream fp64 with observed packing plus long-scoreboard/dependency signals; a08 has four packing passes. R1 report explicitly says observed pack cost is not proven removable. R2 screen shows a14/a17/a20/a08 did not meet gain gate, so no winner-only profile was collected for them.

## CRT experiment results

- For each K (8192 and 16384), qbits 40/44/48/52 each report `supported:true`, three tests, exact CPU reconstruction, 36 p8 triangular products. Reported moduli/product bits/int8 dot-product counts are in `crt_summary.csv` and the original JSONs.
- Maximum sampled normalized quantization error falls with qbits: K=8192: 9.627e-15, 7.571e-16, 3.792e-17, 8.672e-19; K=16384: 1.046e-14, 3.239e-16, 2.333e-17, 2.308e-18 (qbits 40,44,48,52 respectively).
- Limitation is explicit in the evidence: CPU-only exact reconstruction checks on three tests per setting. These samples are not a full FP64 error guarantee, not a GPU execution/cost result, and do not establish numerical acceptance for arbitrary inputs or a deployed R2 candidate.

## Boundaries

No official class scoreboard/rank was available in these artifacts. Do not claim ranking, complete category coverage, whole-suite speedup, or promotion. The aggregate of 10 repeat-confirmed candidate variants is not an official score. Preserve the existing profiles and raw evidence; no GPU work or source/runner changes were made for this report.

## Additional evidence and limitations

- A7 `a28/r2_a7_wide`: trace indicates split=11; NCU captured grid `(1,65,11)` = **715 CTAs**. Reduction time was not captured: the winner-only script does not collect Nsys for a28, and one-kernel NCU does not measure reduction. The baseline trace TLE is preserved. Test additional independent shapes/layouts and repeat stability before promotion.
- A4 a13 `compact_async8`: NCU issue 36.27%, eligible 0.547 warps/cycle, 80 regs, long-scoreboard ratio 5.56; A5 a19 issue 35.84%, eligible 0.539, 80 regs, long-scoreboard ratio 5.65. These are one replayed kernel per selected case, not a14/a17/a20, and are not paired measurements against identical R1 workload. Full metrics are in the raw exports.
- A8 a29 `batched_vector`: NCU long-scoreboard ratio 8.21, issue 40.05%, eligible 0.697; no same-case same-protocol R1 capture here, so lowered stall is not established.
- A1 no winner => no R2 tensor activity capture; A2 a08 four-to-two packing and exact saved time remain unmeasured; A3 mixed versus SIMT runtime is available in screens, but no matching R2 NCU capture; A6 tensor path was much slower, so no R2 packing-cost capture. Stop-on-no-improvement respected.
- CRT maximum centered residue magnitude for the chosen largest modulus 127 is 63. INT32 worst-case bound `K*63^2` is **32,514,048** (K=8192) and **65,028,096** (K=16384), both below 2,147,483,647; no GPU or arbitrary FP64 guarantee.
- The matrix runner copy adds early stop on timed/trace-invalid, WA/TLE or quota; R2 policy itself intentionally permits a numerical-OK TLE in the separate TRACE section, so trace TLEs above are explicitly disclosed. The modified runner sources and patch are in `runner/` and `runner-safety-patch.py`; original scripts and kernels are unchanged. The overall runner exit 0 does not imply every candidate won.
- `integration/r2` tested source f414999fd3ce0e37bb5091dc7b79580e9b21b8cd; baseline source 8a8da77959d36420bafc36c6eb4bc2f61d580eb9, baseline mode `integration`. Official class category ranking thresholds were not obtainable; testcase limit sums are not rank cutoffs.
