# R92 Nsys profile analysis

## Scope and method

Analyzed the existing copied evidence under `/var/lib/hermes-native/pp-hw4-r92-evidence/profile` only; no GPU jobs were run. Focus: a14/a17/a20, r91_keep/r92_keep/r92_pairk. `per_call.csv` retains the source `call_summary.csv` nanosecond columns and appends millisecond conversions. `call_group_summary.csv` separates the first recorded PP_R1 call (cold/first) from calls 2–4 (warm mean). “Cold” is strictly ordinal 1, not a claim about hardware cache state. GPU gap is the supplied `gpu_span_ns - gpu_active_union_ns` metric; it is no-recorded-activity within the per-call kernel/copy activity span, not whole-program idle. Allocation/free measures are the recorded CPU API aggregate/count; sync measures are recorded sync APIs.

## Results

|Case|Mode|Warm alloc/free count; ms mean|Warm sync count; ms mean|Warm GPU span / active / gap ms|Warm pack / GEMM / CRT ms|
|---|---|---:|---:|---:|---:|
|a14|r91_keep|6.0; 37.951|2.0; 0.040|55.415 / 41.027 / 14.388|2.454 / 32.835 / 3.860|
|a14|r92_keep|4.0; 0.013|1.0; 0.004|42.561 / 42.505 / 0.056|2.497 / 34.155 / 3.921|
|a14|r92_pairk|4.0; 0.010|1.0; 0.003|41.111 / 41.069 / 0.041|2.518 / 32.672 / 3.908|
|a17|r91_keep|6.0; 22.174|2.0; 0.011|53.531 / 41.392 / 12.139|2.459 / 33.146 / 3.881|
|a17|r92_keep|4.0; 0.022|1.0; 0.006|42.139 / 42.072 / 0.067|2.476 / 33.796 / 3.912|
|a17|r92_pairk|4.0; 0.014|1.0; 0.003|41.642 / 41.588 / 0.054|2.497 / 33.269 / 3.909|
|a20|r91_keep|6.0; 19.399|2.0; 0.025|27.549 / 21.299 / 6.251|1.628 / 16.501 / 1.917|
|a20|r92_keep|4.0; 0.015|1.0; 0.005|21.422 / 21.361 / 0.060|1.643 / 16.490 / 1.938|
|a20|r92_pairk|4.0; 0.009|1.0; 0.003|21.193 / 21.154 / 0.039|1.662 / 16.230 / 1.954|

## Per-capture status and independently measured trace runs

All 9 requested focus Nsys captures (a14/a17/a20 × three modes) have recorded capture, stats, and analysis exit files all equal to `0`; each has a `.nsys-rep` and exported SQLite database. In the complete 13-row profile ledger, all 13 captures similarly have actual capture/stats/analysis exit files equal to `0`, reports and SQLite, and matching `AC` trace logs. Each focus trace includes the listed three run timings and median. Full status includes four non-focus captures for context; details (actual exit files plus ledger exit, generated-report marker, report/SQLite booleans, error and per-run timings) are in `capture_status.csv`.

|Case|Mode|Three trace run times (ms)|Median (ms)|Verdict|
|---|---|---:|---:|---|
|a14|r91_keep|63.859;67.593;73.664|67.593|AC|
|a14|r92_keep|42.007;41.810;48.795|42.007|AC|
|a14|r92_pairk|40.712;40.566;40.482|40.566|AC|
|a17|r91_keep|79.127;52.991;52.969|52.991|AC|
|a17|r92_keep|41.448;41.167;40.674|41.167|AC|
|a17|r92_pairk|40.391;40.749;40.345|40.391|AC|
|a20|r91_keep|180.074;32.728;30.508|32.728|AC|
|a20|r92_keep|21.081;20.930;20.833|20.930|AC|
|a20|r92_pairk|20.888;20.673;20.502|20.673|AC|

## Interpretation and caveats

- In every warm group (calls 2–4), r92_keep and r92_pairk show 4 allocation/free API events and one sync per call vs r91_keep’s 6 and 2. Their aggregated CPU allocation/free time is greatly lower in the recorded calls. This is a quantitative difference in these profiled call records, not proof of why it changed or a causal performance claim.
- Warm GPU activity spans are close to the active union for both R92 modes (roughly 0.03–0.08 ms reported gap). r91_keep is more variable: a14 and a17 have large warm means due to individual calls with larger gaps; a20 is also larger. The first call can show substantial setup/allocation time and should not be conflated with warm calls.
- Packing, GEMM and CRT numbers are sums of the corresponding recorded per-call GPU kernel intervals; they are not wall time and are not additive with GPU span in the presence of gaps/other activity. Per-call attribution is by recorded `PP_R1_CALL_n` scope and GPU correlation. Focus `gpu_timeline.csv` records contain only implementation categories (packing/GEMM/CRT/reduction/other and memcpy/memset); reference GEMM is excluded from these attribution CSVs. Broad Nsys stats do include the reference GEMM and other generator/check/validation work and are deliberately not used to describe implementation-only GEMM performance.
- Captures pass the actual trace gate used here: each status row says success, report and SQLite exist, capture logs say a report was generated, and paired trace log has an `AC` verdict plus timings. This validates capture presence and an accepted trace run, not full benchmark/scoreboard acceptance.
- No causal claim: profiler data are instrumented diagnostic observations. Comparisons can be affected by runtime/system state and capture overhead; trace overlap or reduced gap does not establish a speedup mechanism. r92_pairk is a distinct kernel mode; do not infer mode causality from cross-run differences.
- `profile_status.csv` labels the captured implementation kernel (`tma_tiles` for keep modes, `pairk` for pairk); `provenance.json` binds baseline/candidate SHA values and stage metadata. Status/path metadata are copied as observed. The reports are existing captures; no reruns occurred.

## Files

- `per_call.csv` — 36 measured PP_R1 call rows, raw ns plus derived ms; first-call/warm labels.
- `call_group_summary.csv` — 18 case/mode cold-first and warm-call aggregates.
- `capture_status.csv` — 9 requested captures, report/SQLite/log gates and exact trace outcomes.
- `PROFILE.md` — this analysis.
