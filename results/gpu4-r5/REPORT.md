# R5 archived experiment analysis

## Scope and provenance

Analysis covers the archived run at this result directory, built from candidate commit `2bce517b357e975a0dff6c6ecbbfde67ef895d7c` (short `2bce517`) against baseline commit `9e38a3f9c10d7cec86ed51270f4df2f379af5607`. Evidence includes screen pair records, independent-case records, profile status and traces, Nsight Systems exports, a subset of Nsight Compute exports, phase counters, and the recorded regression summary. No production kernel was changed; the ordinary and profiler runs were executed on GPU4.

## Decision summary

- **Not a completed R5 validation.** Regression evidence says `complete_32_ac=false`, `rows=0`. There are no 32-case AC results. The screen and independent checks cover selected samples only.
- R5 workspace samples are promising on the three measured FP64 large cases, but cannot establish full-suite speedup: in 12 recorded candidate comparisons across a14/a17/a20, every pair was AC and per-pair speed ratios were generally favorable. These are selected cases with very small repeat counts, not a representative aggregate.
- Several paths are demonstrably unacceptable on sampled cases: `r5_digits2` was slower on all four listed FP32 cases; `r5_native` was slower on four of five listed cases; `r5_smallwarp` and `r5_group` were slower on their reported large FP64 cases. `r5_alloc_once` failed the a20 trace gate; `r5_exact` failed the a18 timing gate; `r5_digits3` failed the a08 timing gate.
- The archived stop ledger also records `r4_submit` stopped after a04 TLE in profile-trace. That is a baseline/control gate failure and explains why regression produced zero pairs; it must not be reinterpreted as a successful R5 suite run. The separate R5 native a04 trace passes, but does not erase the recorded baseline failure or complete regression.

## Screen measurements

`screen_summary.csv` groups the raw `screen_pairs.csv` by mode and case. A ratio below 1 means candidate faster than baseline for that paired sample; above 1 means slower. Measurements use the runner-reported per-run median, and the modes use different case sets, so ratios and medians **must not be compared as a unified aggregate score**. Repeat counts are uneven and generally only one paired runner record per sample; repeated timing subruns inside the runner are not independent paired trials.

| Mode | Cases with candidate result | AC pairs / candidate results | Observed sample interpretation |
|---|---:|---:|---|
| `r5_workspace` | a14, a17, a20 | 12 / 12 | Selected large FP64 timings favorable; candidate/baseline medians within each case: a14 61.869/106.226 ms (ratio 0.583), a17 67.690/123.383 ms (0.548), a20 35.006/45.172 ms (0.775). Three repeat pairs per case. |
| `r5_alloc_once` | a14, a17, a20 | 2 / 3 | a14 and a17 slower (94.084/80.182 ms; 116.765/101.143 ms). a20 ordinary candidate was AC at 78.950 ms; separate trace TLE was 132.528 ms vs 130 ms limit, so the pair was invalid and the mode stopped. |
| `r5_smallwarp` | a14, a17, a20 | 6 / 6 | a14/a17 slower (226.247/177.939 ms; 98.288/79.911 ms); a20 samples mixed/noisy, including candidate timings 73.582–90.987 ms. |
| `r5_group` | a14, a17, a20 | 3 / 3 | Slower on all three paired samples: a14 92.736/74.141 ms, a17 89.385/72.994 ms, a20 53.044/44.554 ms. |
| `r5_exact` | a13, a14, a15, a17, a18 | 7 valid / 8 candidate-result rows | a13 repeated candidate medians 15.983, 16.165, 16.659, 14.421 ms vs baseline 17.951, 17.937, 18.076, 16.404 ms. a14/a15/a17 are slower. a18 candidate TLE 60.643 ms vs 43 ms limit; candidate result exists in log but pair aborts and mode stops. |
| `r5_digits2` | a05, a06, a07, a08 | 4 / 4 | Candidate slower on all: 30.707/14.135, 42.468/14.268, 4.760/2.601, 28.694/15.608 ms. a08 separate profile trace gives 28.824 ms and passes its 55 ms limit. |
| `r5_digits3` | a08 | 0 / 1 | Candidate timing TLE at 55.009 ms against 55 ms limit; mode stopped. |
| `r5_native` | a01, a02, a03, a04, a26 | 5 / 5 | Slower in screen timing on a01/a02/a03/a26; near parity at a04 (0.447/0.438 ms). Independent odd TN test is favorable, but is one small synthetic shape only. |

The normalized stop ledger sometimes labels candidate TLE as `invalid-pair` or `missing-candidate-result` because the runner aborts before all four result sections are present. The original timing/trace logs establish each verdict. Missing records are not passes.

## Correctness, accuracy and workspace

- The captured successful large FP64 R5 paths report 14 moduli, q=46 for a14/a17 and q=45 for a20, eps=1.25e-13, with candidate max errors around 2.246e-15 to 2.760e-15 on a14/a17/a20 (limits 290/290/130 ms respectively). Selected traces report workspace of 2080 MiB on a14/a17 and 1632 MiB on a20, below the recorded 4096 MiB limit. `r5_group` reports q=46, 14 moduli, 576 slab rows, tile 64x64x64 and 2080 MiB; `r5_workspace` a14 reports 512 slab rows, tile 128x64x64 and 2080 MiB.
- a08 `r5_digits2`: q is not applicable to this distinct approximate path; logs report digits=2, bound about 4.94e-4 after initial run, omitted term about 2.44e-4, measured max error 8.154e-6 (tolerance 1e-3), workspace 320 MiB (profile trace; screen candidate record 320 MiB), below 4096 MiB. It passes sampled accuracy/time despite a slower screen timing.
- Native a04 bf16 trace: max error 2.531e-4 with tolerance 0.03; 0.458 ms profile median vs 1 ms limit, workspace 32 MiB. This differs from r4 baseline's profile trace a04 TLE (1.353 ms against 1 ms), but baseline failure still prevents valid full regression completion.
- Independent synthetic odd-shape checks: `r5_workspace` crt-odd-workspace AC, error 6.477e-15, 0.103 ms, 64 MiB; `r5_digits2` digits2-odd AC, error 2.244e-5, 0.297 ms, 32 MiB; `r5_native` native-odd-tn AC, error 1.537e-7, 0.038 ms, 32 MiB. Each has one recorded pair, with a permissive 10,000 ms case limit; not a broad accuracy or robustness suite.
- Screen log snapshots show RTX 5090 on gpu4 for sampled jobs. Workspace is the runner's reported value/limit, not total process or device memory telemetry.

## Profiles, timelines and phase counters

Profile exports are partial and must not be generalized beyond the archived cases. Per-call Nsight Systems data are in `profile_calls.csv`; raw exported kernel/API timelines and kernel summaries are in `profile_timelines.csv`. Retained rows preserve call ordinals and event source because metadata explicitly warns that NVTX call-end is enqueue/return rather than device synchronization, GPU-gap is only within the linked activity span, kernel sums may overlap, and no warmup/timed-call identity was inferred.

For `r5_group` a17, four linked calls each have 15 GEMM-engine kernels, 15 CRT reconstruction kernels, 2 pack and 2 analyze kernels (34 total). Mean across calls: GEMM kernel-time sum 70.635 ms, packing 2.466 ms, reduction 3.791 ms, GPU active union 78.777 ms, GPU span 82.869 ms, GPU gap 4.092 ms. Host call time is highly variable (median 6.247 ms; first call 14.662 ms). These timing categories overlap or have distinct scopes and **must not be added** as a wall-clock decomposition. The NCU capture says “No kernels were profiled”; a metrics file's existence is not a successful kernel metric capture. Other profile status rows likewise include missing/failed exports. See `profile_status.csv`.

For the a17 `r5_phase` trace, four measured executions are captured; each counter row aggregates 16 samples. Raw GPU-cycle counters are preserved in `phase_counters.csv`. Arithmetic means across four rows: stage 1,427,113 cycles; fragment 1,272,425; MMA 1,232,787; wait 864,573; store 78,527. They are overlapping/instrumented counters, not additive phase percentages or elapsed-time estimates. Four executions on one shape are a small sample. No independent per-stage GPU utilization, SM occupancy, or full-grid phase profile is established.

### TOPS calculation and limitation

For the a17 `r5_group` Nsight Systems trace, use the mean GEMM-engine sum of 70,635,484 ns per invocation and the trace's 14 modular engine launches. Nominal operation count is `2 × 8192³ = 1,099,511,627,776` operations per modulus. One engine's nominal rate is about **15.566 TOPS**; multiplying by 14 moduli gives about **217.924 TOPS aggregate engine-only rate**. The multiplier is essential: the kernel sum is for one engine pass per modulus across the 14 launches. This metric is only approximate nominal work divided by summed GPU kernel durations; it excludes packing, reconstruction, host/launch overhead and gaps, and is not end-to-end throughput or a claimed hardware utilization figure. No TOPS are inferred for unrelated modes or cases.

## Stopped candidates and completion gate

The archived stop ledger (`stopped_candidates.csv`) records: (1) `r5_alloc_once`, a20, `invalid-pair` after candidate TLE; (2) `r5_exact`, a18, `missing-candidate-result` in the normalized pair (the raw log contains a candidate timing TLE and pair abort); (3) `r5_digits3`, a08, `missing-candidate-result` in normalized pair (raw log has candidate TLE at 55.009 ms); and (4) `r4_submit`, a04, profile-trace `candidate-TLE`. The latter is the baseline submission/control, not an R5 candidate. Two “missing” labels mean a result was unusable/missing in pair extraction, not proof no underlying execution happened. Regression status is explicitly incomplete: zero rows and not all 32 cases AC.

## Important gaps and limitations

- **Allocation/GPU telemetry gap:** Slurm traces show jobs queued and allocated, and some logs capture a single `nvidia-smi` snapshot. The archive has no retained allocation/sacct snapshots, exclusive-device proof, continuous clocks/power/utilization time series, or contention attribution. Comparisons may be affected by scheduling/clock/load variation; single snapshots cannot establish stable GPU state.
- **Sampling:** selected cases are not a full test distribution; some modes have one observation, some repeated pairs, and screen mode records are not equal-count randomized repetitions. Timing variability is visible (e.g. first-workspace a14 baseline 194.976 ms vs subsequent 93.470–110.477 ms). Do not conclude statistical significance or overall rank.
- **Accuracy coverage:** observed errors satisfy the tolerances in the cited successful records; no 32-case candidate-wide accuracy claim is possible. Independent checks are three synthetic cases, one each for selected paths.
- **Missing/incomplete profile outputs:** NCU no-kernel warning and blank/failed profile status entries prevent full counter coverage. Nsys is sampled on a small set of shapes and call ordinals.
- **No confirmed full score or promotion:** no complete 32-case regression, no authoritative aggregate timing, and no basis here to replace the previously validated submission.

## CSV index

- `screen_pairs.csv`: all 42 normalized screen rows, including missing candidate fields and provenance log paths.
- `screen_summary.csv`: 25 mode/case aggregates with raw sample times, counts and ratios.
- `independent_pairs.csv`: both baseline and candidate side for the three independent cases.
- `stopped_candidates.csv`: stop ledger records.
- `profile_calls.csv`: 24 correlated Nsight Systems per-call rows.
- `profile_timelines.csv`: 2,105 exported kernel/API/kernel-summary rows with source labels.
- `profile_status.csv`: archived profile capture/status inventory.
- `phase_counters.csv`: four exact a17 phase rows, including 16-sample count and cycle units.
- `allocation_evidence.csv`: explicit allocation telemetry availability and caveat.

All report figures above are derived from the archive and these CSVs; missing data are left missing rather than imputed.
## Additional measured comparisons and limitations

- **a04 stability:** five native candidate pairs: 0.459, 0.394, 0.446, 0.447, 0.448 ms, all AC below 1 ms; paired R4 times 0.420, 0.406, 0.426, 2.077 (TLE), 0.416 ms. Five local observations do not establish official stability; R4 official a04 had TLE.
- **a14 retained workspace:** Nsight Systems calls 2–4 (not asserting their precise warmup identity) show median CPU allocation/free API sums 3.849 → 0.016 ms and GPU gaps within linked activity spans 3.709 → 0.045 ms, R4 vs workspace. First-call alloc/free sums are 13.058 vs 11.353 ms. The spans overlap other work, are not additive and do not prove causation; matching NCU engine counters are similar. Ordinary stability 5/5 AC is consistent with a gain, but other load/clock variation is visible.
- **INT8 NCU selected a14 engine:** R4 vs workspace registers/thread 127/127, zero measured register-spill instructions, active-warps 33.162%/33.157%, eligible warps per scheduler per active cycle 0.2713/0.2722, tensor active cycles 31.933%/31.910%, allocated shared 25.6/25.6 KB. NCU replay on both returned WA from reported 8404 MiB workspace >4096 MiB; these are instrumentation counters, **not ordinary-driver correctness or peak-memory results**.
- **Digits2 a08 NCU:** 40 registers/thread, zero measured spill instructions, active warps 98.929%, eligible 0.6525 and tensor-active 17.024%; NCU run TLE 72.167 ms under instrumentation, whereas ordinary run was AC. These counters are not wall-time performance.
- **Smallwarp vs grouped a17:** per-call engine summed kernel-time mean 77.003 vs 70.635 ms, equivalent logical engine-only ~199.9 vs ~217.9 TOPS with 14 moduli. This is diagnostic, not matched ordinary timing and does not prove improved data reuse: NCU captured no kernels for either, leaving L2/DRAM, occupancy, register, spill and tensor-pipe comparisons unavailable.
- **Profile stop nuance:** the control layer verified the pre-profile trace, but did not propagate non-AC profiler-run results into the stop ledger. R4/workspace NCU produced instrumented workspace WA and digits2 NCU produced instrumented TLE; no subsequent ordinary tests were run for those candidate modes after their captures. Do not treat profiler exit 0 or existing reports as ordinary AC.
- **Goal:** archived local R4 440.876 ms is 268.376 ms above 172.5 ms; that total was a 32-case candidate preflight, not a formal Judge score, and the paired baseline had a01 TLE. No R5 aggregate exists. No full Judge, promotion or main merge.
