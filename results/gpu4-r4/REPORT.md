# R4 archived measurement analysis

**Scope.** This report analyzes the archived evidence in `stages/` for the tested source/build labelled `188b0d4`. No production source code was changed. Results describe the executed runs, not an official submission or a new candidate validation.

## Executive findings

- The screen archive covers **37 unique mode/case pairs** (107 paired timing observations including repeats); there are **7 independent cases**, **3 packing comparisons**, and **32 regression cases**. The regression count is 32 cases, not 32 all-AC cases: **31 AC, one TLE (a01)**.
- R4 CRT is compelling for the large FP64 GEMMs that route to its intended CRT backend: confirmed repeat ratios (candidate/baseline) are **0.525 for a14, 0.520 for a17, 0.709 for a20**. Candidate max errors are `2.760e-15`, `2.667e-15`, and `2.246e-15`; recorded workspace is 2080, 2080, and 1632 MiB, each below the 4096-MiB limit.
- That improvement is not general-purpose: R4 CRT is slower on a09/a11 and a13 times out. For a09, the ordinary screen executes `r4_crt_async` and is AC at 48.212 ms against its 59-ms case limit, but a separate profile trace did not pass its gate; on a13 it executes the requested path but is TLE (50.578-ms candidate vs 37.067-ms baseline, limit 35 ms). A correct intended dispatch is not equivalent to an AC case.
- FP8 candidate screens are **not evidence of an FP8 implementation win**. The expected R4 FP8 kernel was not selected: four screens and two independent cases fall back to `v4_scaled` (other guards can select the old route). Their outputs can be AC, but they test fallback behavior, not the candidate FP8 path. No R4 FP8 numerical-accuracy claim is supported.
- Independent CRT coverage is positive but mixed by dtype: odd NT FP64 0.288 vs 0.403 ms; wide TN FP64 0.305 vs 0.427 ms; CRT FP32 0.279 vs 0.074 ms. All three are AC on the intended R4 CRT path, but CRT is ~3.77x slower on that small FP32 case.
- The captured Nsys records show R4's async path improves the instrumented a17 GEMM engine versus R3 residue GEMM, but neither Nsys nor NCU should be mistaken for ordinary end-to-end timing. NCU captures replayed a single selected kernel; several report instrumentation-induced workspace failures; ordinary uninstrumented traces and paired runs passed the large a14/a17/a20 cases.

## Interpretation and measurement rules

- Timing ratios are candidate/baseline; `<1` is faster. Main screen decisions are those in the archived `summary.csv`, which reports the median of paired candidate/base times and applies the runner's all-AC/intended-path gates. Repeat summaries are separate paired trials; do not combine screen and repeat medians as a single official score.
- Accuracy is the archived driver maximum error against its reference, not a proof over all inputs. AC means the recorded correctness/tolerance and run checks passed. Candidate error is often somewhat higher than baseline for FP64 CRT, but remains far below the recorded `1e-12` tolerance for a14/a17/a20.
- Trace `PP_GEMM path=` lines are the dispatch evidence. For CRT, the trace also records q, modulus count, slab, tile, epsilon, and scratch; these parameters are not inferred from a requested mode.
- Nsys medians below use the four correlated PP_R1_CALL ranges in each archived report. `gpu_span` is the first-to-last recorded GPU activity interval; active union is separately de-duplicated; span minus union is an in-range GPU gap, **not whole-run GPU idle**. Kernel sums are separate sums of attributed event durations and may overlap. The `gpu_compute_transfer_overlap_ns` field is zero across these samples; do not claim asynchronous compute/copy overlap from the `_async` label. NVTX host ranges end at enqueue/return; they do not include full GPU completion or establish CPU writer overlap.
- Logical CRT throughput is derived as `2*n*M*N*K / summed duration of correlated GEMM engine launches`, for one GEMM call. It is not the register-only microbenchmark result and not whole-program throughput. Executed-work figures additionally use measured tile sizes and K padding; slab strategy does not multiply the logical matrix dimensions. No source-specific grid/source mapping was established for CRT, so no additional guessed slab-padding work is included.
- The comparable logical engine-only R3 a17 value is about 209.6 TOPS, and R4 async is about 284.3 TOPS; see corrected throughput section. The 1006.7 TOPS register-only microbenchmark is a distinct instruction-level ceiling, not full GEMM throughput.

## Per-case R4 CRT parameters and outcomes

| Case | GEMM dimensions | Observed R4 configuration | Screen / repeat result | Accuracy, memory, constraints |
|---|---:|---|---|---|
| a09 | 8192×8192×8192 FP32 | q=22, 8 moduli; slab 1024; tile 128×64×64; epsilon 1.25e-6; scratch 268435456 B | 48.212 ms vs 26.327 ms baseline; AC (59-ms limit), slower; no repeat | max error 1.205e-8; 1344 MiB; intended CRT path in profile trace, but misses limit |
| a11 | 8192×8192×8192 FP64 | q=21, 8 moduli; slab 1024; tile 128×64×64 | 48.389 vs 30.339 ms; no gain | candidate slower; no repeat |
| a13 | 4096×4096×4096 FP64 | q=44, 14 moduli; slab 1152; tile 128×64×64 | 50.578 vs 37.067 ms; TLE (35-ms limit) | intended path observed, but runner summary marks failed; no qualified win |
| a14 | 8192³ FP64 | q=46, 14 moduli; slab 512; tile 128×64×64; epsilon 1.25e-13; scratch 234881024 B | repeat medians 79.938 vs 152.356 ms; ratio 0.525 | max error 2.760e-15; 2080 MiB / 4096 MiB |
| a17 | 8192³ FP64 | q=46, 14 moduli; slab 512; tile 128×64×64; epsilon 1.25e-13; scratch 234881024 B | repeat medians 80.934 vs 155.543 ms; ratio 0.520 | max error 2.667e-15; 2080 MiB / 4096 MiB |
| a20 | 8192×4096×8192 FP64, NT | q=45, 14 moduli; slab 1152; tile 128×64×64; epsilon 1.25e-13; scratch 264241152 B | repeat medians 44.657 vs 62.976 ms; ratio 0.709 | max error 2.246e-15; 1632 MiB / 4096 MiB |

These six cases explain the useful q/moduli operating points; q and modulus counts are recorded values and should not be extrapolated to cases without R4 CRT dispatch. `r4_crt_safe` used q=48/15 moduli on a14/a17 and q=47/14 on a20; it was slower than ordinary R4 CRT in repeated cases (a17 85.602 vs 80.934 ms; a20 46.810 vs 44.657 ms) while remaining AC. Adaptive-old used lower-q configurations on its target cases but was weaker than R4 CRT on a14/a17/a20. `r4_crt_sync` is also slower than async (a17 repeat 97.839 vs 80.934 ms). BK=128 does not materially beat BK=64 in screen repeats: a17 79.338 vs 80.934 ms, and the profiled four-call median engine sum was actually higher at 58.098 vs 54.152 ms. Differences this small in isolated screens should not be overinterpreted.

## Independent cases and guards

| Case | Intended candidate dispatch? | Baseline → candidate | Candidate max error | Finding |
|---|---|---:|---:|---|
| crt-odd-nt (FP64) | Yes: `r4_crt_async`, q=46, 14 moduli | 0.403 → 0.288 ms | 5.164e-15 | AC; positive odd-size/transposed coverage |
| crt-wide-tn (FP64) | Yes: `r4_crt_async`, q=48, 14 moduli | 0.427 → 0.305 ms | 3.813e-15 | AC; positive wide/transposed coverage |
| crt-fp32 | Yes: `r4_crt_async`, q=23, 8 moduli | 0.074 → 0.279 ms | 4.724e-08 | AC but ~3.77x slower than baseline |
| fp8-nt | No; actual dispatch `v4_scaled` | 0.265 → 0.316 ms | 5.82e-05 | AC fallback only; not candidate FP8 correctness/performance |
| fp8-loose | No; actual dispatch `v4_scaled` | 0.246 → 0.295 ms | 5.696e-05 | AC fallback only; not candidate FP8 correctness/performance |
| keep-split | Yes, candidate route `r2_direct_split` | 0.296 → 0.029 ms | archived AC | Very strong small/split-case result; does not establish a general aggregate |
| keep-batch | Yes, candidate route `r2_batch_vector` | 0.015 → 0.017 ms | archived AC | Slightly slower |

R4 FP8 screens a05–a08 all failed the intended-path gate: a05/a06/a07 landed on `v4_scaled`; a08 selected `r1_pack_seg256`. The a05 profiling trace itself is AC on `v4_scaled` (24.880 ms, 320 MiB), and is not an FP8-engine capture. The archived screen summaries mark these cases `failed_or_guard_fallback`. A guard fallback can be a valid safe behavior, but it does not demonstrate candidate dispatch or accuracy.

## Nsys and NCU profiles

### Nsys four-call summaries

Median milliseconds by PP_R1_CALL, from the archived CSVs:

| Profile | GPU span | GPU active union | GPU gap | Packing kernel sum | GEMM kernel sum | CRT reconstruction sum | Analyze/other kernel sum | Host alloc/free sum |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| a17 R3 `r3_crt_safe` / `residue_gemm64` | 92.760 | 92.669 | 0.076 | 4.499 | 83.952 | 4.218 | 0.000 | 4.822 |
| a17 R4 async / `int8_engine` BK64 | 65.981 | 62.285 | 3.687 | 2.451 | 54.152 | 3.821 | 1.857 | 3.840 |
| a17 R4 sync / `int8_engine` BK64 | 89.915 | 85.695 | 4.266 | 2.577 | 76.684 | 4.239 | 2.197 | 4.364 |
| a17 R4 async / `int8_engine` BK128 | 78.139 | 67.040 | 11.075 | 2.569 | 58.098 | 4.177 | 2.198 | 16.647 |

R3 safe uses q=51 and 16 moduli whereas R4 uses q=46 and 14; therefore their durations and total work differ and the difference cannot be attributed solely to engine changes. The dominant observed difference is GEMM engine time: R4 async a17 is ~1.55× lower than R3 residue-GEMM sum (83.952/54.152), with packing ~1.84× lower. R4 adds two `analyze` kernels per call (~1.86 ms median) and similar reconstruction (~3.82 ms). The sync engine profile is slower. BK128 does not show a reliable whole-call advantage; its profile has larger observed gaps/host allocation sum, while the ordinary repeat screen is nearly tied. The async label does not produce overlap in the archived compute/transfer interval field (zero), and the profiles contain no CPU writer timeline, so no CPU/GPU output overlap claim is supported.

Profile-specific hazards: Nsys captures include reference GEMM, generation, error checks, and other driver work. Profile run timings are therefore not pure kernel results. NCU replay uses 21 metric passes and its process output records 8404 MiB workspace for a14/a17, 5972 MiB for a20, and 8276.1 MiB for BK128 a17, exceeding the 4096-MiB checker even though the profiled kernel itself completes and reports a result. Those are **profiler-instrumented guard failures**, not ordinary candidate WA. Do not mix NCU timings/workspace with uninstrumented acceptance timing or infer ordinary-run memory use from them.

### NCU selected-kernel comparison

These are one selected launch in each NCU report, not whole-program metrics. The reported `gpu__time_duration.avg` includes NCU instrumentation and replay context; use counts and scope carefully.

| Captured kernel | NCU duration | Tensor-pipe active (% peak elapsed) | SM throughput (% peak elapsed) | Active warps (% peak active) | Registers/thread | Grid |
|---|---:|---:|---:|---:|---:|---:|
| a17 R3 `residue_gemm64` | 5.711 ms | 23.17% | 33.24% | 66.09% | 56 | 16,384 |
| a17 R4 async BK64 `int8_engine` | 3.681 ms | 31.44% | 31.44% | 33.14% | 127 | 7,168 |
| a17 R4 sync BK64 `int8_engine` | 4.812 ms | 24.27% | 24.27% | 33.24% | 96 | 7,168 |
| a17 R4 BK128 `int8_engine` | 3.639 ms | 31.97% | 31.97% | 33.10% | 128 | 7,168 |
| a20 R4 async BK64 `int8_engine` | 4.182 ms | 31.16% | 31.16% | 33.16% | 127 | 8,064 |

The selected R4 INT8 kernel launch is shorter in NCU capture than the selected R3 residue kernel, but this is not a comparable end-to-end speedup: the R3 kernel's grid/algorithm and per-launch work differ, and a17's R4 dispatch has 16 engine launches/call versus the R3 profile's 16 residue launches/call plus a different packing/reconstruction path. NCU metrics are diagnostic only. The R4 async and BK128 launches use ~127–128 registers/thread and ~33% active warp occupancy in this launch; BK128 shows almost identical selected-kernel duration but not better uninstrumented full-call timing. R4 async vs sync has lower measured register use in sync but the selected NCU duration is higher. DRAM rates are low tens of Gbyte/s for these selected kernels; this alone does not establish a bandwidth bottleneck. `sm__throughput` is the tool's aggregate peak-sustained throughput metric, not a TOPS counter.

## Throughput from recorded engine durations

For each profile, summing the 16 correlated GEMM engine launches per a17/a14 call (8 for a20) gives the measured durations used below. Logical TOPS is `2*n*M*N*K / summed GEMM-engine ns`. For measured 128×64×64 tiles, all three production cases have dimensions exactly divisible by M/N/K tile widths; for BK128 a17 the K size is also divisible. Thus the tile-executed work equals logical work in these profiles.

| Case/profile | Calls' median summed GEMM-engine duration | Logical TOPS | Tile-executed TOPS | Meaning |
|---|---:|---:|---:|---|
| a14 R4 async BK64 | 53.776 ms | 286.2 | 286.2 | measured full correlated GEMM engine launches only |
| a17 R3 safe | 83.952 ms | 209.6 | 209.6 | same logical 8192³ operation; different residue kernel path |
| a17 R4 async BK64 | 54.152 ms | 284.3 | 284.3 | measured full correlated GEMM engine launches only |
| a17 R4 sync BK64 | 76.684 ms | 200.7 | 200.7 | measured full correlated GEMM engine launches only |
| a17 R4 BK128 | 58.098 ms | 265.0 | 265.0 | measured full correlated GEMM engine launches only |
| a20 R4 async BK64 | 29.707 ms | 259.1 | 259.1 | 8192×4096×8192, 8 launches/call |

These values are not achieved end-to-end application TOPS. They deliberately exclude packing, CRT reconstruction, analysis, allocation, reference validation, synchronization, and host overhead; Nsys event durations are not the same as ordinary wall-clock `time_ms`. In particular, do not report the single NCU launch's NCU-replayed duration as the summed engine time above.

## Numerical correctness and regression

- All confirmed main R4 CRT large screens/repeats are AC with errors `2.246e-15`–`2.760e-15`; their case tolerance is `1e-12`. a13 timed out, not a numerical failure; a09 screen was AC but slower.
- Independent odd/wide FP64 CRT are AC at errors below `5.2e-15`; independent FP32 CRT is AC at `4.724e-08` against `1e-5` tolerance. Its performance regression is clear despite correctness.
- Full candidate regression: 31/32 AC; a01 is TLE at 8.496 ms against a 4-ms limit (baseline 1.833 ms), with error `4.287e-07` unchanged and trace selecting `r1_native128` for both runs. This is a timing failure on a candidate fallback route, not a correctness discrepancy.
- Largest regression gains include a03 (ratio 0.397), a06 (0.416), a15 (0.752), a16 (0.530), and a28 (0.106). Most other rows are near baseline; some candidate cases are slightly slower. These are row-level measurements, not an official suite score, and the archived summary's status gate must not be reduced to timing alone.

## Artifacts and evidence coverage

- `paired_trials.csv`: archived paired timing trials for all screen, independent, and packing runs, with case dimensions, errors, workspace, trace dispatch, q/moduli, and log paths.
- `case_results.csv`: same trial rows plus all 32 regression rows and computed candidate/baseline ratio. It retains trial-level provenance rather than hiding repeated or failed rows.
- `regression.csv`: concise 32-row regression view.
- `profile_comparison.csv`: seven archived Nsys/NCU profile comparisons with four-call Nsys medians, selected NCU metrics, observed R4 q/moduli/tile configuration, trace correctness, and derived logical/executed TOPS.

Coverage is bounded by the archive: no successful intended R4 FP8 profile; no profiler capture for intended R4 a09/a13; only the cases/modes represented in existing logs; no output-writer timeline or causal proof of copy/compute overlap; no exact actual runtime CRT tile/source dispatch audit beyond the recorded trace/profile launch counts; and no official scoreboard aggregate. These remain unmeasured, not inferred passes.

## Additional checks and exact throughput convention

- a17 engine logical throughput uses `2 × n × M × N × K / Σ engine kernel time`: R3 safe `n=16`, 83.952 ms gives **209.6 TOPS**; R4 BK64 `n=14`, 54.152 ms gives **284.3 TOPS**; BK128 gives **265.0 TOPS** over 58.098 ms. These are profiled engine-only logical work rates, not uninstrumented end-to-end throughput. The R3 and R4 q/modulus counts differ. The register-only INT8 microbenchmark reached **1006.7 TOPS**; it is an issue-oriented ceiling, not comparable end-to-end.
- NCU a17 BK64 vs BK128: allocated shared **25.600 vs 50.176 Kbyte/block**, registers **127 vs 128**, active warps **33.14% vs 33.10%**, eligible warps **0.272 vs 0.320**, long-scoreboard issue ratios **7.285 vs 5.644**. They are selected-kernel replay counters, not wall-time shares.
- Main-screen expected dispatch / cases: adaptive-old 5/5, CRT 6/6 (one timed TLE), sync 3/3, BK128 3/3, safe 3/3, FP8 0/4 (four guard fallback). These counts measure case-level observed paths, not input-vector guard acceptance rates; the latter was not emitted.
- Profile trace gates for a09 `r4_adaptive_old` and `r4_crt` were rejected despite matching path; the initial screen is the independent source of its AC/no-gain decision. a05 FP8 was fallback. No profiler records exist for them. NCU reports must be interpreted with instrumentation-induced WA where applicable.
- Source `188b0d414fa079161ec6b8a0918b5008c3b0d630`; baseline `8a8da77959d36420bafc36c6eb4bc2f61d580eb9`, PP_GEMM_MODE=integration. Source/binary SHA and compile logs are in build/ and stage provenance; run logs and NCU/Nsys reports under stages/. Generated case contents, official driver, binaries and tmp files are not included.
- Actual user-visible R1 formal result 593.36 ms versus 172.5 ms goal: **420.86 ms** gap, requiring **70.93%** reduction or **3.44×** speedup. Isolated R4 case improvements are not extrapolated to a formal score. No judge or kernel change was made.
