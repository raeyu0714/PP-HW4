# R1 detailed profile analysis — frozen source `aba0f1a`

## Scope and reading rules

This analysis uses the archived `raw/` artifacts and repository `R1_DETAILED_PROFILE.md`. The frozen R1 source package is `8a8da77`; no source, dispatcher, or GPU state was changed. Normal timing is the uninstrumented release run summary; Nsys is a separate NVTX diagnostic build; NCU is one targeted release-kernel replay; phase is a separate clock64 diagnostic. Reported numeric durations are observations, not additive speedup estimates.

NVTX host ranges label `pp_gemm` through host return, not GPU completion. I checked the per-case `timeline_metadata.json`, `analysis.log`, per-call summaries and raw timelines: each reports 4 NVTX calls correlated through CUDA runtime correlation IDs; linked event counts are a02 4, a03 8, a05 20, a08 36, a09 4, a11 20, a14 28, a17 28, a20 28, a22 4, a28 8, a32 4. Events from generator/reference/checker are not included in the candidate call summaries. Individual event durations overlap only where recorded; `gpu_active_union_ns` is used for active union, not the sum of kernel rows. CPU API intervals overlap GPU execution in places; CPU and GPU durations are not added. The gap column is only the unoccupied time inside linked GPU activity span—not whole-device idle. Ordinal 1–4 are retained, not labeled warmup/timed calls.

Phase values below are sampled `clock64` cycle counts from first/middle/last CTAs (a28 uses V3 profile sampling); they count instruction issue/dependency/wait/control and instrumentation, and are not wall time or mutually additive. NCU is a single kernel replay with its own scope and perturbation, not a whole-program profile. For every case the recovered metric CSV contains one row for the target kernel, with raw counter names and units in its header. The profiler itself completed (exit 0, target captured) in all 12 cases. The runner/status files say NCU `ok:false` because their recorded expected report suffix is `.ncu-rep`, while the actual report is `capture.ncu-repz`; the metric extraction was recovered and present. Do not treat this bookkeeping mismatch as missing NCU data. NCU first profiled invocation has multi-second replay delay and inflated workspace; use the captured counters, not the first instrumented run timing or verdict. a08/a11/a14/a17/a20/a22 NCU launches report WA due to replay workspace >4 GiB; these are instrumentation verdicts, not normal-run correctness failures. All ordinary timings were AC.

## Cross-case interpretation

- The largest reusable opportunity is not a single universal kernel switch: shape/precision selects native tensor cores, packed rectangular tensor cores, fp32 SIMT, int8-encoded fp64, narrow fp64 SIMT, small PTX, or direct batched GEMM.
- Repeated packing is directly visible work for a03/a05/a08/a11/a14/a17/a20. It is an R2 investigation target (fusion, reuse, eliminate redundant conversion only where correctness allows), not a proven removable duration. No candidate optimization was run here, so **removable work is unproven for every case**. The report separately quantifies observed candidate-only pack work, and makes no speedup claim.
- NCU reports zero local spill requests in all 12 captures. In several cases issue eligibility/stall evidence points more strongly to data dependencies or narrow-shape utilization than register spill. Ratios named `*_per_issue_active.ratio` are per-instruction issue stall ratios, not shares of total wall time.
- a03 ordinary release min/median/max is 3.141/3.144/3.163 ms (five requested timing groups, 15 trials in raw log); Judge 7.414 ms is not explained by those local runs or the profiler traces. Treat as an unexplained environment/run discrepancy, not an R2 saving.
- a17's timing max is 189.543 ms while min and median are 148.390/148.543 ms; raw individual trial values show a 233.618 ms outlier. Do not extrapolate improvements from that outlier.

## Per-case findings and grounded R2 opportunities

### a02 — `r1_native128`, fp16 native GEMM
- Normal release: 5.667 / 5.678 / 5.682 ms (min/median/max); Judge 5.649 ms. Four linked calls, one `native128` GEMM each; median call GPU active union 5.847 ms, no linked internal gap or packing. Phase samples: stage 306k, MMA 281k, fragment 51k, sync 14k, output 14k cycles on average. NCU: issue 42.6%, eligible 0.745 warps/cycle, active warps 49.2%, 80 registers/thread, no spills; math-pipe throttle 5.31 and barrier 2.84 stall-ratio observations; tensor-pipe cycles 93.2% (pipe metric is activity, not throughput).
- R2: retain native path; investigate staging/MMA dependency scheduling only with controlled runs. Trace identifies no separable packing, reduction, or host API cost to claim removable. **Removable time is unproven.**

### a03 — `r1_native128`, fp16 native GEMM with input pack
- Normal release: 3.141 / 3.144 / 3.163 ms; Judge 7.414 ms (unresolved discrepancy). Four calls each have exactly one 0.108–0.125 ms `pack_native16` kernel and one 2.533–2.553 ms GEMM; median per-call observed pack 0.121 ms, GEMM 2.547 ms, active union 2.669 ms. Phase averages: stage 230k, MMA 212k, fragment 38k, sync 11k cycles. NCU: issue 42.1%, eligible 0.734, active 48.6%, 80 regs, no spills; tensor pipe 90.5%, math-pipe stall ratio 5.22.
- R2: test avoiding/fusing the input conversion while preserving fp16 semantics. **0.108–0.125 ms/call (median 0.121 ms) is observed pack work, not a guaranteed or proven saving.** Judge discrepancy must be investigated independently; do not treat 4.27 ms difference as removable.

### a05 — `v4_scaled`, scaled fp32-to-fp16 packing + rectangular tensor kernel
- Normal: 13.503 / 13.508 / 13.533 ms; Judge 13.449 ms. Each call has 2 `pack_vectors` launches (2.579–2.590 ms summed) and one `rectangular_tiles` GEMM (~9.526–9.544 ms); tiny memcpy/memset. Median packing 2.581 ms, GEMM 9.533 ms, GPU active union 12.126 ms, internal gap 0.027 ms. CPU copy API summed ~2.59 ms/call and synchronizations ~2–6 µs; these host API spans overlap/track copy activity and are not extra time to add. Phase average stage 274k, sync 92k, MMA 76k cycles. NCU: issue 78.5%, eligible 2.745, active 82.5%, 46 regs, no spills; long-scoreboard ratio 0.814, tensor pipe 72.0%.
- R2: test pack fusion/reuse and lower launch/count overhead while checking scaling accuracy. 2.58 ms/call is observed conversion work only—not proven removable; do not add CPU copy time to it.

### a08 — `r1_pack_seg256`, fp32 rectangular tensor kernel with four pack passes
- Normal: 17.497 / 17.516 / 17.517 ms; Judge 17.147 ms. Each call has four `pack_fast` events (sum 5.244–5.258 ms) and one GEMM (10.825–10.849 ms); median packing 5.254 ms, GEMM 10.837 ms, GPU active union 16.095 ms, linked internal gap 0.054–0.129 ms. The raw timeline confirms pack event sequence and four pack launches/call; source-side guard rejection/redundancy rationale is not explicit in these local outputs, so no fraction is declared redundant. Phase mean merge 93k, stage 228k, sync 86k cycles. NCU: issue 72.9%, eligible 2.276, active 82.5%, 48 regs, no spills; short scoreboard ratio 2.918, tensor and fp64 pipe activity both ~57%.
- R2: inspect the four-pass `pack_fast` path and merge phase for safe pass elimination/fusion, using numerical tolerance and exact input checks. Observed pack budget is 5.24–5.26 ms/call, but **no supported removable subset is quantified**. NCU replay exceeded workspace limit and perturbed initial run; don't use its replay time.

### a09 — `r1_simt128`, fp32 SIMT
- Normal: 25.897 / 25.952 / 25.962 ms; Judge 27.329 ms. One SIMT GEMM per call; median call active 26.664 ms (range 26.211–28.173 ms), no pack or linked GPU gap. Phase sampled stage 1.808M, SIMT load+FMA 1.129M, sync 29k cycles. NCU: issue 61.0%, eligible 2.261, active warps 49.1%, 80 regs, no spills; long-scoreboard stall ratio 2.058, DRAM throughput 31.48 Gbyte/s, tensor pipe zero.
- R2: characterize long-scoreboard/load dependencies and tile reuse/occupancy for this fp32 SIMT path; do not replace precision/path without correctness evidence. No separately removable work measured. **Removable time is unproven.**

### a11 — `r1_mixed3_seg`, mixed precision packed rectangular tensor kernel
- Normal: 29.348 / 29.383 / 29.392 ms; Judge 28.494 ms. Two `pack_vectors` per call sum 3.341–3.406 ms; GEMM 23.396–23.754 ms. Median pack 3.370 ms, GEMM 23.565 ms, active union 26.874 ms, internal gap ~0.030 ms. Phase average merge 174k, MMA 211k, stage 282k, fragment 46k cycles. NCU: issue 59.2%, eligible 1.433, active 66.2%, 63 regs, no spills; math-pipe ratio 3.313, tensor pipe 80.3%, fp64 pipe 50.0%.
- R2: inspect mixed-format packing and the sampled merge stage for fusion/redundant conversion; verify error remains below the case tolerance. Observed packing 3.34–3.41 ms/call and phase merge counts are not proven removable or wall-time savings. NCU's instrumented WA is workspace-only.

### a14 — `r1_int_stream_p8`, fp64 via 8-digit int8 stream
- Normal: 148.437 / 148.459 / 148.488 ms; Judge 147.647 ms. Each call: 2 `pack_norm` kernels, 15.064–15.188 ms combined; `compact_warp8` GEMM 127.176–127.636 ms. Median pack 15.074 ms, GEMM 127.540 ms, active union 142.664 ms, linked gap 1.921–2.299 ms. Phase means stage 2.111M, fragment 361k, MMA 311k, reconstruction 36k, sync 6k. NCU: issue only 20.4%, eligible 0.310 warps/cycle, active 49.8%, 80 regs, no spills; long scoreboard ratio 17.272, math throttle 2.471; tensor-pipe activity 37.8%, fp64 pipe 3.5%.
- R2: prioritize producer-load/dependency latency and eligible-warp supply in the int8 streaming GEMM; inspect stage sample and scoreboard evidence. Keep digit/scale precision and error constraints. Pack is an observed 15.1 ms/call secondary target, not safely removable by evidence here. No attribution of the ~2.1 ms GPU internal gap to a cause. NCU replay workspace WA invalidates workspace verdict, not captured counters.

### a17 — `r1_int_stream_p8`, same dispatch and shape as a14
- Normal: 148.390 / 148.543 / 189.543 ms; Judge 147.582 ms. Nsys-linked pack and GEMM costs closely match a14 (median per-call pack 15.151 ms, GEMM 127.589 ms, active union 142.750 ms, internal gap 1.919–2.312 ms). Phase means stage 2.098M, fragment 368k, MMA 318k, reconstruction 39k cycles. NCU metrics essentially match a14: issue 20.4%, eligible 0.311, active 49.8%, 80 regs, no spills, long-scoreboard ratio 17.242.
- R2: same dependency/load-path experiment as a14; first resolve timing dispersion (raw trials include 233.618 ms) with interleaved reruns before evaluating small changes. No measured removable work; avoid interpreting the observed max as a performance opportunity. Instrumented NCU run also exceeded workspace.

### a20 — `r1_int_stream_p7`, fp64 via 7-digit int8 stream, transposed N
- Normal: 58.409 / 58.428 / 58.447 ms; Judge 57.766 ms. Each call has two `pack_norm` kernels, 11.345–11.871 ms total; GEMM 42.899–43.049 ms. Median pack 11.403 ms, GEMM 43.006 ms, active union 54.428 ms, internal gap 1.427–1.911 ms. Phase means stage 1.488M, MMA 255k, fragment 122k, reconstruction 30k cycles. NCU: issue 24.8%, eligible 0.399, active 49.6%, 72 regs, no spills; long scoreboard ratio 10.198, math throttle 2.444, tensor pipe 42.0%, fp64 4.5%.
- R2: investigate stage/load dependency and effective memory layout for NT before changing packing precision; quantify error guard and compare against a14. Pack budget 11.3–11.9 ms/call is observed only. No causal inference from 1.4–1.9 ms internal gap. NCU replay uses 4,372 MiB and caused workspace WA; not a normal-run failure.

### a22 — `r1_fp64_32x16`, very narrow N=16 fp64 SIMT
- Normal: 6.179 / 6.206 / 6.208 ms; Judge 6.333 ms. One kernel/call, median active 6.141 ms; no pack or linked GPU gap. Phase means stage 6.502M, SIMT load+FMA 10.539M, sync 21k cycles. NCU grid is 1x512 CTAs, issue 10.6%, eligible 0.113, active 25.1%, 34 regs, no spills; short scoreboard ratio 11.048, long scoreboard 6.266, fp64 pipe activity 69.0%, tensor 0.
- R2: specialize narrow-N lane mapping/output reuse and reduce poorly utilized/short-scoreboard behavior while preserving fp64. N=16 implies limited parallel width; NCU profile itself had workspace >4 GiB. No host/pack work is separable, and stall ratios cannot be translated to removable milliseconds.

### a28 — `v3_ptx_async`, small irregular bf16 TT
- Normal: 0.585 / 0.585 / 0.586 ms; Judge 0.588 ms. One pack plus one GEMM per call; median pack 0.028 ms, GEMM 0.209 ms, active union 0.215 ms; tiny within-span gap. NCU captures `ptx_tiles` on only 65 CTAs: issue 7.45%, eligible 0.074, active 8.33%, 46 regs, no spills; long-scoreboard ratio 8.399. Phase mean stage 466k, sync 103k, MMA 33k, fragment 21k cycles. Note phase kernel is `float_ptx` diagnostic; it is not the NCU-target name and these counts are not additive time.
- R2: test occupancy/launch efficiency and boundary-safe tile mapping for small irregular N/K, not large-case throughput optimizations. Observed pack ~0.028–0.037 ms/call is not proven removable; NCU replay's 410 MiB workspace is diagnostic only.

### a32 — `r1_batch_direct`, 64 small fp16 batches with beta=1
- Normal: 0.162 / 0.162 / 0.162 ms; Judge 0.173 ms. One direct batched kernel/call, median active 0.180 ms, no pack/gap. NCU records 16,384 CTAs, issue 31.9%, eligible 0.483, active warps 72.0%, 56 regs, no spills; long scoreboard 17.331 and short scoreboard 3.136 stall ratios. Phase sampled fragment 26k, MMA 358, output 11.6k cycles. Phase instrumentation run median 0.231 ms vs ordinary 0.162 ms (diagnostic perturbation).
- R2: retain direct batching and beta path; inspect per-batch loads/stores and launch overhead, but the timeline shows no separable conversion or copy kernel. The difference between Nsys-logged call kernel 0.154–0.212 ms and 0.162 ms release median is diagnostic variation, not quantifiable removable work.

## Quantified removable-work ledger

- Proven removable work: **not established for any case** (no R2 candidate was implemented or measured).
- Measured candidate-only work to investigate, not savings: a03 pack 0.108–0.125 ms/call; a05 packing 2.579–2.590 ms/call; a08 four packs 5.244–5.258 ms/call; a11 packing 3.341–3.406 ms/call; a14/a17 pack 15.064–15.188 / 15.123–15.159 ms/call; a20 pack 11.345–11.871 ms/call; a28 pack 0.028–0.037 ms/call.
- Do not claim any unmeasured optimization speedup, add CPU API durations to GPU time, infer idle from activity gaps, scale one profile's counters to a full run, or assign a removable fraction to a clock64 phase bucket.

## Artifact integrity notes

The 12 primary per-case directories contain timing, NSYS SQLite and correlated CSVs, phase summaries and recovered NCU metrics. Retries contain extra NCU attempts only; primary artifacts were used consistently. NCU metric rows include profiler-observed units and exact target kernel names; CSV `gpu__time_duration.sum` unit is `ms` for a02–a22 and `us` for a28/a32. The source/report specification notes diagnostic traces may alter performance/workspace. No Judge rerun or optimization was performed.

## a22 FP64 reference ceiling

Logical GEMM work is `2 × 16384 × 16 × 16384 = 8,589,934,592` FLOPs. At 6.206 ms ordinary median this is **1.384 TFLOP/s effective**, including call overhead; it is not NCU kernel-only throughput. An external published nominal RTX 5090 FP64 peak of **1.637 TFLOP/s** ([StorageReview](https://www.storagereview.com/review/nvidia-geforce-rtx-5090-review-pushing-boundaries-with-ai-acceleration), based on nominal clock) gives a nominal ratio of **84.6%**. The exact GPU4 clocks during the normal run were not validated, so this is not a measured percentage of that run’s actual peak. NCU separately reports 69.0% FP64 pipe activity, which is not the same metric.
