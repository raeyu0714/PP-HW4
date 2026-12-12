# Section 6 — Historical optimization rounds (evidence-backed)

**Scope and evidence policy.** This is a retrospective of recorded GPU4 experiments in this repository, not a new benchmark. Historical timings below are local paired-run measurements unless explicitly labeled official judge. “Sum” means the sum of per-case medians, not end-to-end wall time or a course score. Diagnostic traces and profiler replays are kept distinct from ordinary timing. Provenance is the source commit recorded by each result report; code-history references are abbreviated repository commits. No missing counter or causal attribution is inferred.

## Round 1 — GEMM R15 / attention R4 (baseline historical step)

- **Implemented:** GEMM R15 redesigned mixed-precision accumulation around byte residues/grouped tiles, exact CRT reduction and mixed-sum grouping; attention R4 introduced double-buffered TMA attention. See commits `de6bb26` (implementation) and `dec2a10` (evidence/report).
- **Profiling bottleneck / basis:** The archived round report is principally a paired workload timing and trace audit, not a kernel-counter study. Its recorded motivating changes identify CRT reduction/transfer work and attention data movement as targets; the report does **not** establish a counter-measured bottleneck for each change. Do not present this as NCU-proven.
- **Changed:** These candidate implementations were compared with GEMM `r13_keep` and attention `r3` across the full public suites; actual routes for the traced subset were checked.
- **Measured effect:** 32 GEMM cases: summed per-case medians 201.0360 → 192.0225 ms (−4.48%). 28 attention cases: 41.3205 → 39.4975 ms (−4.41%). All 240 timed rows (60 cases × two modes × two trials) were AC and independently reconciled; 12 trace cases were separately audited. The resulting category aggregates still exceeded the stated targets (<150 ms GEMM, <30 ms attention).
- **Provenance / caveats:** Report identifies source/binary manifest hashes and successful local evidence runs; no official judge was submitted for this round. Values and scope: [`results/gpu4-r15-attn-r4/REPORT.md`](../../results/gpu4-r15-attn-r4/REPORT.md), commit `de6bb26` / evidence commit `dec2a10`.

## Round 2 — GEMM R16 / attention R5

- **Implemented:** R16 widened CRT tiles and introduced a shared SW128 TMA transfer schedule (two requests per K step rather than four), plus guarded/segmented half-input approaches. R5 retained the two-buffer attention loader and added a lazy online-softmax reference refresh using a warp vote to avoid common-case row-max shuffles/rescaling. See implementation commit `8aa05d0` and evidence report commit `9586284`.
- **Profiling bottleneck / basis:** The round's report gives algorithmic reasons (transfer request count, repeated softmax rescaling), but its quantitative evidence is paired timing and path traces, not NCU/NSys attribution. It does not show that those operations dominated wall time. This causal gap is explicit.
- **Changed:** Paired against R15/R4 on all 32 GEMM and 28 attention public cases, two trials per policy; separate trace checks cover sampled dispatch and correctness/workspace.
- **Measured effect:** GEMM summed medians 189.1135 → 168.6685 ms (−10.81%); attention 39.5225 → 38.5340 ms (−2.50%). All 240 timing logs and 20 traces were AC; two-trial timing medians are noisy and are not statistical guarantees.
- **Provenance / caveats:** Source commit `8aa05d0f6f35d22d19df0dc8031f256f670b5456`, as verified in [`results/gpu4-r16-attn-r5/REPORT.md`](../../results/gpu4-r16-attn-r5/REPORT.md). No official judge was submitted; experimental guards/rounding and untested input conditions remain caveats.

## Round 3 — GEMM R17 / attention R6

- **Implemented:** R17 added guarded fixed-point CRT, three-stage prefetch and split rescaling; R6 staggered attention QK/PV work. Implementation commit `d913e8a`; paired evidence recorded at `9ff88f4`.
- **Profiling bottleneck / basis:** No per-kernel NCU/NSys bottleneck attribution is documented in this round report. It reports paired suite data and sampled trace routes; therefore the optimizations are described as design changes, not profiler-confirmed bottleneck fixes.
- **Changed:** Compared GEMM R16 keep and attention R5 against the candidates, on a01–a32 and b01–b28 respectively; traces are a separate diagnostic corpus.
- **Measured effect:** GEMM sum of case medians 169.2325 → 159.6010 ms (−5.69%). Attention 38.7855 → 40.3250 ms (+3.97%, regression). Combined arithmetic sum changed −3.89%, but is not a single-run time. Candidate route checks matched the expected sampled paths; 240 timed samples were AC.
- **Provenance / caveats:** [`results/gpu4-r17-attn-r6/REPORT.md`](../../results/gpu4-r17-attn-r6/REPORT.md) records source `d913e8a78db1b2e8302b5ef59d9777cd9b2b6223`, packaged-source hash checks, and no official judge. Attention R6 was slower in aggregate; do not imply every round improved both suites.

## Round 4 — GEMM R18 / attention R7

- **Implemented:** R18 widened guarded CRT, guarded INT8 and fixed softmax; R7 reused split FP16 inputs and changed attention path policy. Commits `fd1bda7` (implementation) and `6b9adac` (recorded evidence).
- **Profiling bottleneck / basis:** No targeted counter profile quantifying the alleged bottleneck appears in the round report. Paired timings/traces establish outcome and route, not causal hardware utilization.
- **Changed:** Candidate R18/R7 paired against R17/R5 on all 60 public cases, two trials per mode; candidate routes were checked against expected routes.
- **Measured effect:** GEMM sum 157.8675 → 149.5175 ms (−5.29%). Attention 38.7440 → 41.5195 ms (+7.16%, regression). 240 timing records report AC, but paired runner `all.exit=1`: attention candidate traces b14 and b16 fell back to `r5_bulk`, so this is not full intended-R7-path acceptance.
- **Provenance / caveats:** [`results/gpu4-r18-attn-r7/REPORT.md`](../../results/gpu4-r18-attn-r7/REPORT.md) identifies source `fd1bda742d03785c3691dd835b3cedeb72de56e9`; preserved logs/manifests support the recorded result. Small two-trial counts and attention fallback mismatch preclude a clean candidate acceptance claim.

## Round 5 — GEMM R19 / attention R8, followed by rule fix

- **Implemented:** R19 added guarded INT8 residue products and separate FP64 undo-scale/restoration; R8 reused packed buffers, accumulated short half panels and split INT8 restoration. Commits `7faad20` (R19/R8) and `a73f549` (removes prohibited inline assembly / packages fix).
- **Profiling bottleneck / basis:** `R19_R8.md` provides algorithmic rationale and paired measurements, not NCU/NSys proof for each optimization. A later report-oriented profiler runner was added (`24500c5`, then instrumentation/analysis commits `63f7630`, `6b7fb0c`); its commit-time spec explicitly says no CUDA/ROCm hardware verification of those **new scripts**. Do not treat script capability as collected profile evidence.
- **Changed:** The original pre-fix R19/R8 candidates were measured against R18/R5. Separately, the official HW4-b judge rejected that source for rule violations; `a73f549` removes inline assembly and adds tests. The old timing must not be attributed to the corrected source.
- **Measured effect (pre-fix only):** GEMM sum 151.2960 → 141.0235 ms (−6.79%); attention 39.0670 → 29.2870 ms (−25.03%). All 240 local timed samples passed, but the official attention judge logged violations on 28/28 cases and scoreboard remained unchanged (prior 40.93). These local results are not official acceptance or corrected-binary measurements.
- **Provenance / caveats:** [`results/gpu4-r19-attn-r8/REPORT.md`](../../results/gpu4-r19-attn-r8/REPORT.md) reports source `7faad20e72d63c5ee73b266f04cf7340aef04fa7`; [`R19_R8.md`](../../R19_R8.md) details the rule violation and fix at `a73f549`. The commit `619f349` adds [`SPEC_BENCH.md`](../../SPEC_BENCH.md), which explicitly labels R19/R8 local historical evidence as predating the rule fix and says the report scripts were not hardware-verified. The corrected binary was subsequently measured in this spec-final evidence; see README.

## Additional profiler-backed observation (separate GEMM Stage 4 experiment)

This is useful measured profile context, but it is **not** the R15–R19 history above and should not be misattributed to those revisions. In [`results/gpu4-stage4/REPORT.md`](../../results/gpu4-stage4/REPORT.md), source base `4037b92`, NCU/NSys records are preserved for workload-specific V4 experiments. For FP32 case a09, NCU reports V3 4×4 at 47.91% SM / 17.39% L2 / 6.82% DRAM throughput and 65.95% occupancy; V4 8×4 at 84.01% SM / 37.91% L2 / 55.24% DRAM and 49.07% occupancy. Same-report paired tests show V4/V3 median ratio 0.466 on a09. This supports a workload-specific performance change, not a universal bottleneck conclusion. The report notes NVML clock/power/temperature were unavailable (driver/library mismatch), and profiler replay is not end-to-end timing. The broader integrated `auto4` first run had 31 AC and one TLE (a04); no judge/LMS submission was made.

## Gaps and interpretation limits

1. The repository has several rounds of local paired timing and sampled route traces, but the reports do not establish profiler-measured bottlenecks for each historical R15–R19 design change. Section 6 should state these profile-evidence gaps, not backfill them from architecture intuition.
2. The in-repo later Section 6 runner/spec is a measurement procedure, not historical measurements. `SPEC_BENCH.md` calls for corrected-binary policy comparisons on eight shapes and b13 controls; corrected-binary policy runs are in spec-final/nvidia/history_samples.csv; per-mode path checks remain missing.
3. The R19/R8 speedups are pre-rule-fix; a73f549 fixes a judge rule violation, and the corrected-source measurements are reported separately in spec-final/nvidia.
4. R17/R18/R19 attention results regress or have sampled fallback paths; reports' local aggregates are not official scores. Trial counts are small and some reports document instability.
5. NVIDIA stage-4 profiler evidence exists but concerns a separate source/experiment. The current commit's AMD section is prediction/procedure only; `SPEC_BENCH.md` says there is no verified HIP port and calls for future measurements. No AMD profiler evidence is claimed.
