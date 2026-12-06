# HW4-a experiment plan

Experimental reference, not a validated submission. Follow course independent-work and AI-use rules; no course assets are redistributed. CUDA GEMM only; not compiled or GPU-tested here.

## Setup
On GPU4, use a fresh copy of the course starter. Preserve the original baseline.
```bash
git clone https://github.com/raeyu0714/PP-HW4.git
cd PP-HW4
mkdir -p ~/hw4-exp
cp -r /work/share/pp26/hw4/* ~/hw4-exp/
cp gemm.cu gemm_device.cuh ~/hw4-exp/
cd ~/hw4-exp
module load cuda/13.3 # adjust to installed module
make hw4a
```
Use the course Makefile and pp_gemm.h. Capture any compile errors, fix minimally, and commit. No external GEMM libraries.

## Modes (PP_GEMM_MODE)
| Mode | Experiment |
|---|---|
| naive | FP64, one output per thread; reconstructed baseline |
| tiled | FP64 shared tile 16x16x16 |
| reg | FP64 32x32x16 tile, 2x2 outputs/thread |
| fp32 | FP32 register blocking, range check and FP64 fallback |
| half | FP16 WMMA, FP32 accumulator |
| bf16 | BF16 WMMA, FP32 accumulator |
| mixed3 | FP16 residual decomposition, three matrix products |
| mixed4 | Four matrix products |
| skinny | FP64 specialized reduction, no inter-block split |
| split | Skinny with heuristic Split-K |
| auto | Provisional shape/tolerance/range dispatch |

PP_GEMM_TRACE=1 prints actual path and split count. Use separate diagnostic runs, not timing. PP_GEMM_NO_SPLIT=1 disables inter-block splitting. Forced experimental modes may fail tolerance or fall back if conversion is unsafe. Mixed3/4 are NOT FP64-accurate emulation; FP32 accumulation remains a limitation. Range checks include GPU scan and host synchronization cost.

## Correctness
Inspect actual case files and README first; map public cases to spec categories, not guessed case IDs. Run one small auto case then all public cases with separate allocations. Record exact shape, dtype, transpose, ld, stride, alpha/beta, tolerance, max error, time, limit, actual path. Create independent irregular, transpose, padding, batch, beta=0, long-K, wide-range and cancellation cases using the official format. Check against original baseline where feasible. Don't tune exact public sizes/seeds.
```bash
srun -p nvidia -N1 -n1 --gres=gpu:nvidia:1 -t 00:05:00 env PP_GEMM_TRACE=1 PP_GEMM_MODE=auto ./hw4a testcases/a01.case
hw4a-judge
```

## Ablations (compare only correct outputs)
| Group | Cases | Modes |
|---|---|---|
| A memory reuse | small/medium FP64 square | naive,tiled,reg |
| B precision | large square FP16/BF16/FP32 loose/FP64 loose | reg,fp32,half,bf16,auto |
| C decomposition | FP32-level square, loose FP64, strict FP64 as control | reg,half,mixed3,mixed4,auto |
| D skinny | small M or N, different transposes | reg,skinny,split,auto |
| E long K | tiny output and very long K | reg,skinny,split,auto |
| F batched/irregular | small batches, padded/transposed | reg,half/bf16 where valid,auto |

Use three independent invocations per representative case/mode if feasible; driver itself already times three calls and reports median. Save raw logs, report median of medians and error. Stop timeouts; do not repeatedly test huge naive cases. Compare identical GPUs, flags, inputs and driver. For original baseline use original gemm_naive.cu and gemm_device.cuh in a separate build.
```bash
bash ~/PP-HW4/scripts/bench.sh auto testcases/a*.case
TRIALS=3 bash ~/PP-HW4/scripts/bench.sh reg testcases/a01.case
```

## Report sweeps
- Fixed large square with fixed dtype, seed and shape, vary tol (1e-1 to 1e-12 where achievable with output type). Record actual dispatch, error, time.
- Fixed long K and other large dimension, sweep small dimension 1,2,4,8,16,32,64,128; compare transpose layouts, effective GB/s and path.
- Roofline: useful FLOPs=2*M*N*K*batch; ideal bytes include logical A/B reads, C write, plus C read if beta!=0. TFLOPS=FLOPs/(time_ms*1e9); GB/s=bytes/(time_ms*1e6). Separate logical effective bandwidth from measured DRAM bandwidth. Compare against relevant peak and 1792 GB/s. Distinguish useful FLOPs from actual mixed-product arithmetic.

## Nsight Compute (ncu)
Profile at least three categories: square Tensor Core, strict FP64 square, skinny/long K; optionally batched. First verify correctness and unprofiled time. Use cases small enough for five-minute Slurm limit. Substitute actual MODE and CASE.
```bash
srun -p nvidia -N1 -n1 --gres=gpu:nvidia:1 -t 00:05:00 ncu --list-sections
srun -p nvidia -N1 -n1 --gres=gpu:nvidia:1 -t 00:05:00 env PP_GEMM_MODE=MODE ncu --kernel-name 'regex:simt_kernel|tensor_kernel|skinny_cols_kernel|skinny_dot_kernel' --launch-skip 1 --launch-count 1 --section SpeedOfLight --section Occupancy --section ComputeWorkloadAnalysis --section MemoryWorkloadAnalysis --force-overwrite -o profile_MODE_CASE ./hw4a testcases/CASE.case
ncu --import profile_MODE_CASE.ncu-rep --page details --csv > profile_MODE_CASE.csv
```
Collect achieved occupancy, SM throughput, DRAM/L2/shared throughput, tensor pipe utilization, registers/thread, shared memory/block. Use ncu --query-metrics and installed sections; metric names vary. Profile split_reduce_kernel and range_kernel separately if important. Use CUDA events or Nsight Systems for multi-kernel time breakdown, not ncu replay times. Save .ncu-rep, CSV, environment and commit SHA. If counters unavailable, record exact error.

## Stop condition
After first full public run and representative ablations, commit raw results and bottleneck summary. Select at most two next improvements based on worst categories. No unbounded tuning or fabricated data.

## Pending
TF32, optimized coalesced/vectorized transpose loading, bank-conflict optimizations, double buffering/async pipeline, dedicated batched kernel, validated FP32/FP64 emulation, FlashAttention, HIP. Skinny currently uses FP64. WMMA device API supports warp MMA and store-to-shared; attention-specific softmax integration remains. Shared workspace 32 MiB assumes serialized calls.
