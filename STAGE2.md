# Stage 2 — adaptive precision experiments

V1 baseline remains available as PP_GEMM_MODE=auto (stage 1 source 4dd389c, results 3f1d534). V2 is opt-in via auto2 or individual modes. No GPU compile or benchmark was performed by the author of this patch; fix build errors minimally and record them. Follow course independent-work/AI-use rules and keep coursework private. Do not redistribute official files.

## Build
Use the same GPU4 course build directory and original Makefile used in stage 1:
```bash
cd ~/PP-HW4
git pull --ff-only origin main
git rev-parse HEAD
cp gemm.cu gemm_device.cuh gemm_v2.cuh gemm_int8.cuh gemm_dispatch_v2.cuh ~/hw4-exp/
cd ~/hw4-exp
module load cuda/13.3
make -B hw4a
```
If the stage-1 build directory has another name, substitute it. Record nvcc version, flags, GPU and SHA. Keep course pp_gemm.h unchanged.

```bash
srun -p nvidia -N1 -n1 --gres=gpu:nvidia:1 -t 00:05:00 env PP_GEMM_MODE=v2_native64 PP_GEMM_TRACE=1 ./hw4a testcases/a03.case
TRIALS=3 bash ~/PP-HW4/scripts/bench.sh v2_native64 testcases/a03.case
```
Trace separately from timing (unset PP_GEMM_TRACE, do not set it to 0). Fallback must not be counted as target-path success. Record numerical pass vs AC vs TLE independently.

## Modes
| Mode | Function |
|---|---|
| auto | unchanged V1 dispatcher |
| v2_native32 | native half/bf16, 32x32 CTA, BK32, padded shared layout |
| v2_native64 | native half/bf16, 64x64 CTA, 32x32 warp tile, fragment reuse |
| v2_scaled32 | FP16 row/column power-of-two scaling and packing; 32x32 |
| v2_scaled | same, 64x64 |
| v2_fp32 | FP32 SIMT; no redundant FP32 input scan |
| v2_mixed3_full | three products, full-K FP32 accumulators |
| v2_mixed3 | three products, reset FP32 accumulator every 256 K, FP64 combine |
| v2_mixed4 | same plus residual-residual product |
| v2_int6 / v2_int7 / v2_int8 | 6/7/8 signed base-128 digits, triangular 21/28/36 products, exact INT32 diagonal accumulation, FP64 reconstruction |
| v2_split32 | FP32 tiled Split-K, FP64 reduction |
| v2_split64 | FP64 tiled Split-K, FP64 reduction |
| v2_splitmixed | scaled mixed3, tiled Split-K |
| auto2 | experimental integrated dispatcher; not a certified error bound |

Packed paths check each logical input row/column relative L2 representation error. This is NOT a complete bound on arithmetic, truncation, final scaling or output error. Integer paths reject unsafe INT32 accumulation using P*4096*K <= INT_MAX; digit magnitude <=64. No native FP64-equivalence claim. Temporary packed memory capped at 3 GiB plus original workspace; check actual judge accounting, allocator pool behavior and stream support. All forced approximate modes are experimental. Never report WA as speedup. V2 does not yet implement async double buffering, full vector loads, TF32, dedicated batched kernel, FlashAttention or HIP.

## Required ablations (bounded)
Use only representative cases initially. Preserve raw outputs, actual path, max error and runtime. Stage-1 reconstructed naive isn't the original teacher baseline.
| Priority | Cases | Modes | Question |
|---|---|---|---|
| P0 | a03, a01; a02 optional | auto, v2_native32, v2_native64 | improvement from combined BK/layout changes, then larger warp tile |
| P0 | a05 or a07, a08 | auto, v2_fp32, v2_scaled32, v2_scaled | does scaling avoid FP64 and amortize packing? |
| P0 | a09 or a12, a11 | v2_fp32, v2_scaled32, v2_mixed3_full, v2_mixed3, v2_mixed4 | representation and accumulator errors, same 32 tile |
| P0 | a16 then a13; a17 or a19 for differing ranges | reg, v2_int6, v2_int7, v2_int8 | can integer reconstruction meet strict tolerance and time? |
| P1 | a24 | skinny, split, v2_split32, v2_split64, v2_splitmixed | tiled reuse / precision / partitioning |
| P1 | a28, a31, a29/a30 | auto, auto2, relevant v2 modes | regressions in skinny/batched |
| P1 | all 32 | auto2 | integrated status after individual smoke tests |

If integer path fails to compile or gets WA/TLE, isolate first small case, save evidence, do not run all expensive cases repeatedly. If native32/64 fails, fix or disable before proceeding. Run one initial invocation per mode, three independent invocations only for promising correct paths. Keep 5 min limit. Include pack, checks, memory allocations and reduction in end-to-end time. For decomposition, record actual path; fallback is not a valid comparison. Add non-public-shape independent numerical edge cases following course format. No case-ID dispatch.

## NCU / time breakdown
Use one representative case per new backend, after correctness. Separate profiling from timing.
```bash
srun -p nvidia -N1 -n1 --gres=gpu:nvidia:1 -t 00:05:00 env PP_GEMM_MODE=v2_native64 ncu --kernel-name 'regex:float_tiles' --launch-skip 1 --launch-count 1 --section SpeedOfLight --section Occupancy --section SchedulerStats --section WarpStateStats --section MemoryWorkloadAnalysis --section ComputeWorkloadAnalysis --force-overwrite -o stage2_native64_a03 ./hw4a testcases/a03.case
```
Use available sections (ncu --list-sections). Profile v2_native32 vs v2_native64 on a03, integer_tiles on a16, and simt_split_tiles on a24. Focus on tensor pipe active, eligible warps, issue rate, barrier/short/long scoreboard stalls, shared bank conflicts, registers, spills, occupancy, DRAM/L2. For pack_vectors and split_reduce_kernel, measure elapsed time separately via CUDA events or Nsight Systems (if available); do not use NCU replay time as wall time. Capture exact failures if counters unavailable.

## Stop
Commit results under results/gpu4-stage2 with per-mode CSV, traces, raw logs, profile data and short analysis. Compare against stage1 same GPU, flags, inputs. Do not tune endlessly; no FlashAttention/HIP in this round. Do not switch default auto until independent correctness and performance tests support it.
