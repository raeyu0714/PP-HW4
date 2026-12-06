# HW4-a first GPU4 experiment, 2026-12-06

## Scope and reproducibility

This is the requested first measurement round, not an optimized submission. Tested source is unchanged main `4dd389cb5771d6bb2fb6db7db127444811f984b1`: `gemm.cu` SHA-256 `308a926ab420805cb2a33df54837a225880e85857148525fe41f1fb63bc89e15`, `gemm_device.cuh` SHA-256 `1fbd2198f0e7e0ca8019a17fb89b390b00bdc7b25d983e212d91c040217a8475`. Both match the build on GPU4. CUDA 13.3, `-O3 -std=c++17 -arch=sm_120`; RTX 5090. The official headers, driver, Makefile, and testcases were used from a separate local copy and are not redistributed. The unmodified original course naive baseline is preserved separately on GPU4, not benchmarked in this round; the `naive` mode below is the repository's reconstructed baseline, not a claim about the official baseline.

Each official driver invocation has one warmup and three timed calls; displayed runtime is the driver's median, not a median of multiple independent invocations. Each Slurm allocation was limited to five minutes. Trace and performance runs are separate. Logs and sidecars under `auto/` retain the official result and actual dispatch. `auto-trace-enabled-initial/` contains the first diagnostic runs, in which `PP_GEMM_TRACE=0` still enabled tracing; **never use those timing values for analysis**. The official source defines TLE as correct but over time limit. Do not equate correctness with AC.

## All public cases

`auto/summary.csv` has 32 rows, including shape, types, tol, runtime, limit, error, status, dispatch and useful TFLOPS. All 32 pass the driver's correctness checks: **8 AC, 24 TLE**. Categories: A1–A5 each 0/4 AC; A6 3/4; A7 2/4; A8 3/4. The complete raw output, per-case diagnostics and separate traces are in `auto/`. Source in `experiment/` was verified by hash; `environment-gpu.txt` and `environment-build.txt` record available device and build environment.

A8 `a29` auto is 0.221 ms while reconstructed naive/tiled/reg are 3.727/1.608/1.501 ms. These independent single invocations show a large difference but not a statistically characterized speedup. A6 long K `a24` auto is 98.397 ms vs 18 ms limit; `a21` is 1.152 ms vs 5.1 ms. A3 `a09` is 609.702 ms vs 59 ms with reg_fp64; `a16` strict FP64 is 11.072 ms vs 7.7 ms.

## Representative ablations

Raw logs and metadata are in `ablations/`, `ablations-fp16/`, and `ablations-lock-retry/`; CSV status preserves TLE and WA. `a29` naive/tiled/reg are 3.727/1.608/1.501 ms and all numerically correct but TLE. On strict `a16`, reg is 11.063 ms, forced half fell back to FP64 at 9.390 ms, forced fp32 is WA at 1.867 ms, bf16 WA at 1.581 ms. The latter two are invalid for speed comparisons. On `a12`, forced half/mixed3/mixed4 all fall back to FP64; their 260.779/258.822/259.835 ms are not a comparison of the target kernels. A supplemental true FP16 `a03` dispatches tensor_half/mixed3_half/mixed4_half at 38.752/100.557/106.772 ms, each correct but TLE. One invocation each; no claim of precision accuracy for other inputs follows.

For skinny `a28`, reg/skinny/split were 1.963/1.867/1.871 ms, all numerically correct but TLE; inspect trace for actual paths and split counts. For long-K `a24`, reg/skinny/split were 352.709/81.495/97.739 ms, all correct but TLE. Initial skinny attempt had an empty log and exit 1 because the 300-second flock wait expired before launching; the later separately logged retry actually ran. These are exploratory independent runs subject to clock/queue variation.

## Nsight Compute

The four `ncu/*.ncu-repz` base profiles and `*-pipes.ncu-repz` supplementary profiles, CSV exports, logs and metric catalog are retained. Profiles capture one replayed kernel, not complete end-to-end operation; profiling runtime/workspace is not the official benchmark. For `a22`, profiler replay exceeded the 4 GiB workspace accounting limit; the normal auto run was AC. NCU SM throughput is its own percent-of-peak metric and is **not** tensor utilization.

| Profile / path | Achieved occupancy | SM throughput | DRAM | L2 | shared requested throughput | Tensor pipe active |
|---|---:|---:|---:|---:|---:|---:|
| a16 / reg FP64 | 91.27% | 94.72% | 0.38% | 10.26% | 2.135 TB/s | 0% |
| a03 / half Tensor Core | 82.30% | 91.62% | 0.33% | 16.22% | 2.256 TB/s | 5.97% |
| a22 / skinny cols FP64 | 97.77% | 86.47% | 3.37% | 14.93% | 1.387 GB/s | 0% |
| a24 / skinny cols FP64 split | 80.26% | 56.48% | 0.84% | 8.01% | 37.732 MB/s | 0% |

Occupancy/SM/DRAM/L2 are percent-of-peak NCU metrics; shared value is `sm__sass_data_bytes_mem_shared.sum.per_second`, requested shared bytes/s, not necessarily physical bandwidth. Tensor active is `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`. Two separate NCU runs were needed; replay, cache state and clock affect comparability. Low DRAM % alone does not establish a definitive stall cause. The a22 profile is forced split mode and may differ from auto (which dispatched reg_fp64).

Useful FLOPs = 2MNK*batch / median time. For approximate reference, RTX 5090 nominal dense FP16 tensor peak ~419 TFLOP/s and FP64 SIMT ~1.64 TFLOP/s, third-party specifications ([Hashrate](https://www.hashrate.no/db/gpus/nvidia_rtx_5090)); peak is clock dependent, not a guaranteed measured ceiling. `a03` achieves 14.37 useful TFLOP/s (~3.43% FP16 peak), `a16` 1.552 (~94.6% FP64 peak), and `a24` 0.349 (~21.3% FP64 peak). FP16 and FP64 numbers must not share the wrong denominator. NVIDIA lists [1792 GB/s nominal memory bandwidth](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5090.html); logical effective bytes computed in CSV are not measured DRAM traffic. For mixed3/4, useful FLOPs exclude extra internal products; do not compare this as executed arithmetic throughput.

## Two measured priorities for a later stage

1. Improve Tensor Core pipeline/data feeding and instruction efficiency without weakening correctness: `a03` has only 5.97% tensor-pipe active, ~3.43% nominal dense tensor useful throughput, and 32.270 ms vs 12 ms target. Inspect data staging, conversion and warp scheduling first; verify with fresh NCU and strict official comparisons, rather than assuming high SM throughput implies tensor saturation.
2. Address costly high-precision fallback and long-K strategy: A2/A3 have multiple ~9–11x TLEs on reg_fp64, while `a24` skinny/split remains 81.495/97.739 ms against 18 ms. Investigate precision-safe compute paths and reduction/parallelism strategies as a measured follow-up; forced fp32/bf16 on strict FP64 were WA, so lower precision cannot simply replace FP64. Avoid shape- or seed-specific rules.

No FlashAttention, HIP, size-specific hardcoding or unbounded parameter search was undertaken. Actual course/LMS submission was not performed.
