# R9 archive analysis

## Scope and provenance

Evidence is archived in `evidence/`. Candidate source commit recorded by the archive: `f213ef2ad2fa5d4bdc55011a4e3454015bcd1419` (short `f213ef2`); baseline label `b9c6542f780ff1ed17a43a080b8096266948b258` (R82). The run manifests bind to candidate binary SHA-256 `e70e48a30c5a14c3589a088113a7d3cdfc5028a57c31d0d423ead65b7e7f9186` and baseline binary SHA-256 `647f7e28ab4f9bca4f7f95141201315c176817dceb803ffdafa6604d50a7be79`. The build log shows nvcc CUDA 13.3, `-O3 -std=c++17 -arch=sm_120`; build exit is recorded separately in `build.exit`.

No production kernel was changed. Screen data are paired R82-vs-candidate runs, usually only one primary observation per workload/case; `repeat` rows are additional same-case pairing records, not independent workload cases. Ratios throughout are candidate time / R82 time; <1 favors candidate. Data are reported as observed, not generalized into official judge/score claims.

## Count reconciliation

- Controlled screen archive: **43 distinct mode/case primary runs**, 94 paired trial records total (51 repeats). All 43 planned mode/case primary combinations are present.
- **42/43** primary runs recorded AC on the intended candidate path; one direct-full `a06` case recorded `guard_fallback=true` and `expected_path=false`. It returned AC via fallback, not proof of the candidate algorithm on that case.
- Summary decision labels across archived screen summaries: **17 confirmed, 25 no_gain, 1 failed_or_guard_fallback**, counted once per mode/case.
- Independent set: 10 mode-specific cases, all `ordinary_ac` in the summary records.
- Regression: 32 rows, `r82_keep` control only, all AC; not R9 candidate validation and not included in the R9 mode aggregates.
- Stability: 15 candidate repeats: 5 direct-full `a07`, 5 reuse-full `a05`, 5 reuse-full `a07`; all reported AC.
- Profile: 17 archived cases (6 R82 controls + 11 R9 profiles); all ordinary trace result lines report AC. Nsys capture/analysis and NCU capture/export exit fields are recorded in `profile.csv`.

## Controlled screen by mode

Ratios are paired candidate/R82 ratios. The median and geometric mean are over each mode's **distinct primary screen case** rows, excluding paired repeats. Geomean can conceal heterogeneous per-case behavior; the full primary case ratios are included in `mode_summary.csv`.

| Mode | Screen cases | Intended-path AC | Guard fallback | Geomean ratio | Median ratio | Independent ratio | Profile records | Stability runs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| r9_crt64 | 4 | 4 | 0 | 0.965 | 0.954 | 0.8585858585858586 | 1 | 0 |
| r9_crt_bound | 8 | 8 | 0 | 0.982 | 0.996 | 0.010033444816053512 | 1 | 0 |
| r9_crt_exact | 8 | 8 | 0 | 1.249 | 1.248 | 0.022757343212490077 | 1 | 0 |
| r9_crt_exact64 | 4 | 4 | 0 | 1.273 | 1.277 | 0.07995558023320377 | 1 | 0 |
| r9_direct_full | 3 | 2 | 1 | 1.045 | 0.679 | 0.2053231939163498 | 1 | 5 |
| r9_direct_seg | 1 | 1 | 0 | 0.698 | 0.698 | 0.01656495204882302 | 1 | 0 |
| r9_mixed64 | 4 | 4 | 0 | 1.934 | 1.961 | 0.37735849056603776 | 1 | 0 |
| r9_mixed_kahan | 4 | 4 | 0 | 0.901 | 0.906 | 1.377049180327869 | 1 | 0 |
| r9_pairk | 3 | 3 | 0 | 0.984 | 0.984 | 0.20484171322160147 | 1 | 0 |
| r9_reuse_full | 3 | 3 | 0 | 0.754 | 0.751 | 0.18749999999999997 | 2 | 10 |
| r9_reuse_seg | 1 | 1 | 0 | 0.804 | 0.804 | — | 0 | 0 |

Direct-full’s primary screen `a06` recorded 39.038 ms vs 10.532 ms R82, but the fallback path makes that ratio unsuitable as direct-full performance. The AC line therefore must not be presented as a successful direct-full execution for that case. The controlled direct-full `a05` and `a07` and direct-segment `a08` rows do show intended-path AC. CRT exact / exact64 and mixed64 are slower on their controlled screen sets (ratios >1); CRT-bound is close to parity overall, with wins on a13/a15 and near-flat outcomes on several others. Mixed-Kahan's controlled primary cases all favor the candidate. CRT64 and pairk results are mostly modest changes. These are screening results, not full-suite estimates.

## Independent cases

Each value is a single paired case in the independent stage, separate from controlled screen and regression. Cases, unlike their numeric ratios, define the deliberately targeted inputs; do not compare these as if they were a common benchmark distribution.

| Mode | Case | R82 ms | Candidate ms | Ratio | Decision |
|---|---|---:|---:|---:|---|
| r9_direct_full | direct-full-nt | 0.263 | 0.054 | 0.205 | ordinary_ac |
| r9_direct_seg | direct-seg-tn | 3.441 | 0.057 | 0.017 | ordinary_ac |
| r9_reuse_full | reuse-full-wide | 0.4 | 0.075 | 0.187 | ordinary_ac |
| r9_crt64 | crt64-odd-k | 0.099 | 0.085 | 0.859 | ordinary_ac |
| r9_crt_exact64 | exact64-wide | 1.801 | 0.144 | 0.080 | ordinary_ac |
| r9_crt_exact | exact-strict-wide | 7.558 | 0.172 | 0.023 | ordinary_ac |
| r9_crt_bound | bound-strict-tn | 11.063 | 0.111 | 0.010 | ordinary_ac |
| r9_pairk | pairk-odd-k | 0.537 | 0.11 | 0.205 | ordinary_ac |
| r9_mixed64 | mixed-fp64 | 0.265 | 0.1 | 0.377 | ordinary_ac |
| r9_mixed_kahan | mixed-kahan-fp32 | 0.061 | 0.084 | 1.377 | ordinary_ac |

Independent `mixed-kahan-fp32` is slower (ratio 1.377), despite controlled mixed-Kahan screen wins. CRT-bound's independent ratio 0.010 is unusually large vs its controlled cases; retain it as an observed case-specific result, not a general speedup claim. The independent all-AC labels confirm correctness only for these individual cases.

## R82 regression control

`regression.csv` contains exactly a01–a32, all run under `r82_keep`. All 32 rows report AC; total measured times summed across these different test workloads are not a meaningful aggregate performance number. This verifies the control path's observed behavior in those archived runs. It is not a regression suite for the R9 candidate, and there is no basis to fold these rows into candidate R9 per-mode summaries.

## Stability repeats

| Mode / case | Runs | Median candidate/R82 ratio | Range |
|---|---:|---:|---:|
| r9_direct_full | 5 | 0.452 | 0.430–0.457 |
| r9_reuse_full | 10 | 0.790 | 0.748–0.844 |

These are repeated paired measurements on the named cases and support repeatability only on those cases; they do not establish full-suite variance or broad performance stability.

## Profiles, allocations, and execution evidence

The ordinary unprofiled trace result gives time/workspace and the printed R9 planner parameters where present. Workspace limits shown in traces are 4096 MiB. The instrumented NCU capture on `r9_crt_bound/a17` reports workspace **8404 MiB** and a `WA` due to workspace exceeding the limit; this is a profiler-instrumentation/measurement-path failure, not a candidate timing or numerical failure. The separate ordinary trace for that same profile target reports AC, 40.506 ms, 2080 MiB. Do not mix the NCU WA into the normal profile result. Nsight Systems reports include reference/checking kernels and profiler overhead; use the benchmark trace for end-to-end times, not Nsight kernel totals as candidate-only latency.

| Mode / case | Trace result | ms | Workspace MiB | q | Moduli | Slab rows | Policy | pairk | fast64 | Nsys capture/analysis exit | NCU capture/export exit |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| r82_keep / a05 | AC | 10.523 | 320.0 | — | — | — | — | — | — | 0/0 | 0/0 |
| r82_keep / a07 | AC | 2.227 | 128.0 | — | — | — | — | — | — | 0/0 | 0/0 |
| r82_keep / a08 | AC | 12.539 | 320.0 | — | — | — | — | — | — | 0/0 | 0/0 |
| r82_keep / a09 | AC | 24.470 | 1344.0 | — | — | — | — | — | — | 0/0 | 0/0 |
| r82_keep / a11 | AC | 26.688 | 1344.0 | — | — | — | — | — | — | 0/0 | 0/0 |
| r82_keep / a17 | AC | 41.583 | 2080.0 | — | — | — | — | — | — | 0/0 | 0/0 |
| r9_crt64 / a09 | AC | 23.350 | 1344.0 | 22 | 8 | 1024 | 0 | 0 | 1 | 0/0 | 0/0 |
| r9_crt_bound / a17 | AC | 40.506 | 2080.0 | 45 | 14 | 512 | 1 | 0 | 0 | 0/0 | 0/0 |
| r9_crt_exact / a17 | AC | 48.940 | 2080.0 | 45 | 14 | 512 | 2 | 0 | 0 | 0/0 | 0/0 |
| r9_crt_exact64 / a09 | AC | 29.150 | 1184.0 | 20 | 7 | 1152 | 2 | 0 | 1 | 0/0 | 0/0 |
| r9_direct_full / a05 | AC | 7.229 | 320.0 | — | — | — | — | — | — | 0/0 | 0/0 |
| r9_direct_seg / a08 | AC | 8.100 | 320.0 | — | — | — | — | — | — | 0/0 | 0/0 |
| r9_mixed64 / a11 | AC | 48.882 | 576.0 | — | — | — | — | — | — | 0/0 | 0/0 |
| r9_mixed_kahan / a09 | AC | 22.769 | 576.0 | — | — | — | — | — | — | 0/0 | 0/0 |
| r9_pairk / a17 | AC | 40.247 | 2080.0 | 46 | 14 | 512 | 0 | 1 | 0 | 0/0 | 0/0 |
| r9_reuse_full / a05 | AC | 8.860 | 320.0 | — | — | — | — | — | — | 0/0 | 0/0 |
| r9_reuse_full / a07 | AC | 1.667 | 128.0 | — | — | — | — | — | — | 0/0 | 0/0 |

q/moduli/workspace are only stated for the five profiles whose trace printed planner parameters; absence in other profile rows means the trace did not expose those fields, not that they are zero. Profile selections are targeted cases, not a systematic parameter sweep. `profile.csv` holds all 17 rows and exact exit fields; raw logs/metrics remain in the evidence archive.

## Guarding, errors, and code-level limits

The controlled screen's one direct-full guard-fallback case must remain classified as fallback, even though its final status is AC. Guard fallback protects correctness but means that run does not demonstrate candidate-path coverage. Static review raised a possible mixed-TMA K-coordinate / descriptor-width issue; independent and selected screens passed but do not establish correctness for arbitrary shapes. This suspicion has not been validated by a targeted counterexample. The build warnings are compiler warnings, not observed runtime failures. No production source was edited.

## Files

- `REPORT.md` — narrative findings and caveats.
- `screen_trials.csv` — all 94 controlled screen trial rows with primary/repeat and path/fallback flags.
- `mode_summary.csv` — primary case counts, ratios, and independent/profile/stability coverage per mode.
- `independent.csv` — all 10 independent case summaries.
- `regression.csv` — all 32 separate R82 control rows.
- `stability.csv` — all 15 repeated paired stability measurements.
- `profile.csv` — all 17 profile entries, trace timing/workspace/q/moduli/slab/policy and profiler exit fields.
- `profile_kernel_summary.csv` — 344 Nsight Systems kernel-summary rows, with per-call instances/timing. These include harness/reference kernels and are not candidate-only timings.
- `profile_ncu_metrics.csv` — 34 NCU kernel records with selected occupancy, throughput, memory, launch and pipe metrics; blank cells indicate metrics not emitted by that capture. These are instrumented kernel measurements, not end-to-end timing.

## Targeted Nsys/NCU comparisons and evidence limits

- a05 R82 → direct-full, mean per correlated Nsys call: classified packing **2.611→0.957 ms**, GEMM **6.334→6.214 ms**; direct has extra guard/check kernels, so these labels are not a full additive wall-time explanation. Reuse-full packing **2.627 ms**, GEMM **6.350 ms**; capacity reuse targets allocation, not eliminating packing.
- a09 R82 → CRT64: classified reconstruction **2.632→1.586 ms**, packing **1.688→1.694 ms**, GEMM **18.245→18.402 ms**; CRT64 trace q=22, 8 moduli, workspace 1344 MiB. Exact64 trace q=20, 7 moduli, workspace 1184 MiB but screen slower; lowering moduli does not guarantee net win. Mixed-Kahan a09 packing **3.246 ms**, GEMM **19.828 ms**; classification and kernel scopes must not be added as nonoverlapping wall time without verifying.
- a17 BK64 R82 vs BK128 pairk: q=46/14 moduli both; Nsys per-call GEMM sum **33.754→32.243 ms**, packing **2.503→2.476 ms**, CRT reconstruction **3.907→3.877 ms**. Logical residue work `2*M*N*K*14 / engine kernel sum` gives **456.0→477.4 TOPS**, not hardware or end-to-end throughput. NCU single-kernel eligible warps per scheduler active cycle **0.475→0.277**, tensor-active cycles **68.11→70.59%**, barrier issue ratio **0.824→1.458**, registers **64→54**, measured spill instructions zero. Barrier ratio is not a wall-time percentage; profile results do not prove causation.
- Of 17 NCU capture logs, **9 report workspace WA and 8 AC**; ordinary trace gate runs were AC. Replay WA is separated from normal correctness. Kernel reports exist, but check actual captured kernel before interpreting metrics.
- Stability raw samples are transcribed in `stability_raw_samples.csv` (180 sample rows including timing and trace, both sides). Candidate median values for five ordinary a07 trials are reuse-full **1.660–1.667 ms** and direct-full **1.005–1.018 ms**; a05 reuse-full **8.838–8.888 ms**. Five trials do not establish long-term TLE risk.
- The 32 R82 control case medians can be summed only when all 32 AC; these are one-pass local control measurements, not integrated R9 or a formal Judge score. Profile source uses separately generated NVTX binary and NCU replay. No new Judge, auto-promotion, kernel edit or main merge.
