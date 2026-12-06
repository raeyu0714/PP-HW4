# Stage 3 — profiling-guided CUDA backend

V3 source is experimental; V1 (`auto`) and V2 (`auto2`) are unchanged. No GPU compilation or execution was performed when preparing this patch. Use course driver/headers and existing judge; independently verify all modes. Follow course authorship rules. Do not redistribute course material or copy external GEMM implementations. Reference: ForceInjection/cuda-code-skill optimization-strategies, NVIDIA PTX ISA 9.2 (mma fragments, ldmatrix, cp.async), NVIDIA fixed-point emulation concepts. No external GEMM library is linked.

## Build and smoke test
```bash
cd ~/PP-HW4
git pull --ff-only origin main
git rev-parse HEAD
cp gemm.cu gemm*.cuh ~/hw4-exp/
cd ~/hw4-exp
module load cuda/13.3
make -B hw4a
srun -p nvidia -N1 -n1 --gres=gpu:nvidia:1 -t 00:05:00 env PP_GEMM_MODE=v3_ptx_scalar PP_GEMM_TRACE=1 ./hw4a testcases/a03.case
```
Use actual stage-2 working directory if different. Capture complete build log and exact flags. SM120, C++17. Compile errors may affect even V1/V2 because headers instantiate new kernels. Fix minimally, commit before testing. If inline PTX fails numerical smoke, diagnose mapping using independent small irregular and identity-like inputs, not tolerance relaxation.

## Modes / controlled ablations
| Mode | Description |
|---|---|
| v3_ptx_scalar | direct PTX MMA, scalar global/shared load, direct register epilogue |
| v3_ptx_ldmatrix | same plus ldmatrix |
| v3_ptx_vector | same plus aligned 16-byte loads |
| v3_ptx_swizzle | same plus shared 16-byte-group XOR layout |
| v3_ptx_async | same plus two buffers and cp.async; scalar edge fallback |
| v3_scaled / v3_scaled_async | V2 row/column scale pack, V3 backend single/double |
| v3_mixed3 | V2 2-plane pack, V3 three products, full-K FP32 accumulation |
| v3_int6/7/8 | same signed base-128 triangular products as V2, m16n8k32 |
| v3_adaptive_int | one eight-plane pack, digit L2 norms, choose 6/7/8 retained degrees under a truncation budget |
| v3_fp32_4x4 | 64x64 CTA, 4x4 SIMT register tile |
| v3_tf32 | guarded TF32 WMMA candidate (not default) |
| auto3 | opt-in cost/shape/precision policy |

Native PTX packs transposed logical A or row-major logical B into contiguous K vectors; transpose/packing is included in wall time. No packing for already contiguous K rows (A=N and B=T). Alignment/bounds checks precede vector or async reads. INT backend is single-buffered to limit shared memory; no claim of full FP64 equivalence. Adaptive bound uses maximum per-vector relative L2 digit norms, omits all degrees >= chosen count; full 8-plane representation checked with tol/32. This does NOT certify complete arithmetic/reconstruction/output accuracy, particularly extreme exponent/underflow and output overflow cases. Auto3 remains experimental; no default change. V3 mixed3 full-K deliberately omits segmented accumulation: compare to v2_mixed3_full, not assume same accuracy as segmented. TF32 is a baseline candidate, not a highly optimized path.

## Priority experiments
Start with one run per mode; repeat promising correct ones three times. Do not profile or repeat failed/timed-out cases endlessly. Record actual path, max error, runtime, AC/WA/TLE, memory, GPU model/clocks, source SHA. Fallback is not a valid named-backend measurement.

1. **PTX correctness and controlled staging**: a03 FP16, a01 BF16, a26 irregular. Check v3_ptx_scalar first, then ldmatrix, vector, swizzle, async. Compare each successive mode under same native packing policy; comparison with v2_native32 combines packing, epilogue and MMA changes. On a26 confirm odd K and unaligned input correctly use scalar edges. Add independent NN/NT/TN/TT, ld, batch, beta cases.
2. **Precision**: a05/a07 compare v2_scaled32, v3_scaled, v3_scaled_async. a09/a11 compare v2_fp32, v3_fp32_4x4, v2_mixed3_full, v3_mixed3. a08 test scaled and TF32; report rejected conversions rather than force unsafe arithmetic.
3. **INT8**: a16 first; compare reg, v2_int7, v3_int7, v3_int8, v3_adaptive_int. If exact path correct and promising, a13 and one wide-range case a17/a19. Report adaptive chosen degree, total pack/norm/compute time. Larger cases only after successful smoke.
4. **Regression**: a24 split32, a22 strict skinny, a29/a30/a31 batched. Verify auto3. Then all 32 public cases once. Keep previous working paths if any new path fails, and do not replace default auto before independent checks.

```bash
TRIALS=1 bash ~/PP-HW4/scripts/bench.sh v3_ptx_scalar testcases/a03.case
TRIALS=1 bash ~/PP-HW4/scripts/bench.sh v3_ptx_ldmatrix testcases/a03.case
TRIALS=1 bash ~/PP-HW4/scripts/bench.sh v3_ptx_vector testcases/a03.case
TRIALS=1 bash ~/PP-HW4/scripts/bench.sh v3_ptx_swizzle testcases/a03.case
TRIALS=1 bash ~/PP-HW4/scripts/bench.sh v3_ptx_async testcases/a03.case
bash ~/PP-HW4/scripts/bench.sh auto3 testcases/a*.case
```

## NCU, phase instrumentation, and environment
Profile uninstrumented release build first:
```bash
srun -p nvidia -N1 -n1 --gres=gpu:nvidia:1 -t 00:05:00 env PP_GEMM_MODE=v3_ptx_async ncu --kernel-name 'regex:ptx_tiles' --launch-skip 1 --launch-count 1 --section SpeedOfLight --section Occupancy --section SchedulerStats --section WarpStateStats --section MemoryWorkloadAnalysis --section ComputeWorkloadAnalysis --force-overwrite -o v3_async_a03 ./hw4a testcases/a03.case
```
Use available sections/metrics; compare v3_ptx_scalar vs ldmatrix vs swizzle vs async only after correctness. NCU tensor active, eligible warps, long/short scoreboard, shared bank conflicts normalized per request/work, registers, spills, SM/DRAM/L2. Inspect SASS where available to confirm vector loads, LDSM, MMA and LDGSTS instructions. Use Nsight Systems or CUDA events for pack/native transpose, digit_norms, and GEMM kernel time; include allocations/synchronization in unprofiled end-to-end results.

The optional `-DKERNEL_PROFILE` compile definition enables clock64 phase prints on ptx_tiles. Inspect `make -n -B hw4a` to find actual nvcc flag variable and append this definition while retaining all original flags, or replay the printed nvcc command with the added definition. Save the diagnostic executable separately (hw4a_profile), rebuild release after. Do not overwrite benchmark logs or use diagnostic times as judge performance.

```bash
srun -p nvidia -N1 -n1 --gres=gpu:nvidia:1 -t 00:05:00 env PP_GEMM_MODE=v3_ptx_swizzle PP_GEMM_TRACE=1 ./hw4a_profile testcases/a03.case
```
PP_PHASE prints sampled thread elapsed cycles across stage, sync, frag, mma, output. These are diagnostic observations, not hardware instruction latency; scheduler waits and compiler instruction movement affect them. Async phase timing is not additive wall time. Instrumentation changes register usage; compare NCU on release builds. Sample GPU clocks, power, temperature in the same allocation with nvidia-smi where permitted.

## Stop
Save results/gpu4-stage3, logs, CSV, NCU, phase output and short comparison. Prioritize PTX and INT7 first; do not wait for large test sweeps if small numerical smoke fails. No unbounded tuning. No FlashAttention/HIP in this stage. No case-ID/seed specialization. Report missing evidence and avoid claims of complete judge correctness.
