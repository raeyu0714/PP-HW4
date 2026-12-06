# Stage 4 — Workload-specific optimization

Baseline is Stage 3 commit f745972, evaluation 217df3a (31/32 first-pass AC). New modes are experimental. V1 auto, V2 auto2 and V3 auto3 are unchanged. No GPU compile or execution was performed when writing these changes. Build and test before adopting any candidate. Use the official driver, not an external GEMM library; follow course authorship/AI rules and keep coursework private.

## Build
```bash
cd ~/PP-HW4
git pull --ff-only origin main
git rev-parse HEAD
cp gemm.cu gemm*.cuh ~/hw4-exp/
cd ~/hw4-exp
module load cuda/13.3
make -B hw4a
```
Substitute the actual Stage 3 build directory if needed. Preserve all course headers and flags, including SM120 and C++17. Record compiler flags, source SHA, GPU, clocks, power and temperature. Use the same exclusive NVIDIA lock and GPU4 allocation policy as Stage 3. A five-minute bound per allocation remains in force.

## Workload-specific experiments (not case-specific dispatch)

Only use case IDs in tests. Each candidate must pass numerical correctness independently. A fallback is not a target-path result. Report AC/TLE separately from numerical pass; record actual dispatch, median, variability, max error, memory and useful throughput. Use paired baseline/candidate runs in the same allocation when feasible, and separate trace from timing. Never cache input pointers/values across calls.

| Workload | Representative cases | Baseline | New candidates |
|---|---|---|---|
| W4/W5 strict FP64 | a16, then a13 and a17/a19 | v3_int7, v3_adaptive_int | v4_int7, v4_int7_stream, v4_adaptive_int, v4_fused_int, v4_fused_int_stream |
| W1 native half/bf16 | a03, a02, a01, a26 | v3_ptx_swizzle, v3_ptx_async | v4_native64x32, v4_native64x64, v4_native_group, v4_native_async |
| W2 relaxed higher precision | a08, a05/a07 | v3_scaled_async, v3_fp32_4x4, v3_mixed3 | v4_scaled, v4_scaled_seg, v4_scaled_budget, v4_mixed3_seg |
| W3 FP32-level accuracy | a09/a11, a10/a12 | v3_fp32_4x4, v3_mixed3 | v4_fp32_4x4, v4_fp32_8x4, v4_fp32_4x8, v4_mixed3, v4_mixed3_seg |
| W6 GEMV/skinny | a21 | auto3 | v4_gemv_vec |
| W7 short K | a23 | auto3 | v4_shortk |
| W8 extreme long K | a24 | auto3 | v4_longk64, v4_longk128, v4_longk256 |
| W9 batched | a29/a30/a32, a31 | auto3 | v4_batch_warp (low input), v4_batch_fp32 (FP32 input) |

W6 a22 strict skinny and a28 irregular low-precision are intentionally retained in auto3 fallback; do not claim a new backend for them. W7 is a short-K single-buffer rectangular tile, not a new vector-output epilogue. W4 and W5 share integer compute and differ by adaptive precision requirements. No dedicated BF16 residual, Ozaki-II, persistent workspace or further async stages are added yet.

### Controlled comparisons
- W4/W5: compare fixed v3_int7 vs v4_int7 using identical pack and degree, then v4_int7_stream to change fragment lifetime. For adaptive comparison v4_adaptive_int vs v4_fused_int keeps compact compute, changes norm scan and host synchronization. Compare v4_fused_int_stream last. Also available v4_int6 / v4_int8 (forced) with original input guard. INT32 overflow check preserved. Compact layout halves static digit staging (INT7: 28 KiB to 14 KiB); actual occupancy is unmeasured.
- W1: v4_native64x32 vs 64x64 changes tile and warp reuse, v4_native64x64 vs group changes CTA order, group vs async changes buffering. V3 comparison also changes CTA warp count (4 to 8). Group ordering is a locality heuristic, not a guarantee of execution order.
- W2: scaled vs scaled_seg isolates segmented accumulation on the same rectangular backend. scaled_seg vs scaled_budget changes guard from tol/16 to up to 0.34*tol per input; reserve quantization/accumulation headroom. This is an experimental error budget, not a rigorous bound for all Tensor Core behavior, scaling extremes or output rounding. Fallback is required when guard rejects; independent range tests are mandatory.
- W3: v4_fp32_4x4 changes layout, type specialization and eligible vector reads compared to V3; 8x4 and 4x8 change register blocking. Profile FP32 independently before choosing. Mixed3 versus segmented changes accumulation.
- W8: same V2 tiled kernel; only requested split count changes, capped by workspace and grid.
- W9: independent warp output tiles, no packing for low input. FP32 uses 32x32 CTA and 4x2 register tile.

### Example commands
```bash
srun -p nvidia -N1 -n1 --gres=gpu:nvidia:1 -t 00:05:00 env PP_GEMM_MODE=v4_int7 PP_GEMM_TRACE=1 ./hw4a testcases/a16.case
TRIALS=1 bash ~/PP-HW4/scripts/bench.sh v4_int7 testcases/a16.case
TRIALS=1 bash ~/PP-HW4/scripts/bench.sh v4_scaled_budget testcases/a08.case
```

## Profiling — use the CUDA skill approach, not a blind global tuning loop
Profile each correct backend on its own workload. Use existing Stage 3 baseline capture only for identical kernel/source; reprofile changes. Run the official driver.
```bash
srun -p nvidia -N1 -n1 --gres=gpu:nvidia:1 -t 00:05:00 env PP_GEMM_MODE=v4_int7 ncu --kernel-name 'regex:compact_tiles' --launch-skip 1 --launch-count 1 --section SpeedOfLight --section Occupancy --section SchedulerStats --section WarpStateStats --section MemoryWorkloadAnalysis --section ComputeWorkloadAnalysis --force-overwrite -o v4_int7_a16 ./hw4a testcases/a16.case
```
Use kernel regex rectangular_tiles (W1/W2/mixed), simt_fp32 (W3/batch FP32), gemv32 (W6), simt_split_tiles (W8), batched_warp (W9). Collect NCU sections actually supported on installed version. Compare occupancy block limits, static shared bytes, registers, spills, eligible warps, issue utilization, tensor active, normalized shared bank conflicts, L2/DRAM and achieved bandwidth. Use Nsys for pack_norm vs pack_vectors/digit_norms, native transpose and allocation/sync; report end-to-end driver times separately. V3 clock64 diagnostics remain available for V3 reference; new V4 kernels do not yet include phase instrumentation. Do not infer root cause from a single metric.

## Stop and integration
Run one initial paired trial per candidate, three independent paired repeats for promising numerically correct candidates. Start W4/W5, W1, W2 (a08), W3, then smaller shape workloads. If compile fails fix minimally and commit; if small smoke WA/RE stop that family and retain baseline. Do not sweep larger inputs for rejected/incorrect paths. Report slow candidates too; select based on median and variability, not just initial AC. If improvement is below 2% for two controlled rounds, stop tuning that family; no unbounded search. No arbitrary case ID or exact known-case shape special casing.

Only after isolated smoke tests, run auto4 on all 32 and independent irregular/transpose/ld/batch/beta/range cases. auto4 is a candidate policy, not an empirically selected final dispatcher. Existing default auto is deliberately unchanged. Do not replace default or submit Judge without validating integrated policy and course rules.
```bash
bash ~/PP-HW4/scripts/bench.sh auto4 testcases/a*.case
```
Commit measurements into results/gpu4-stage4, separated by W1...W9, with summary CSV, raw logs, actual trace, NCU/Nsys, environment and short report. Include performance-score calculation if official scoring formula is available; otherwise report per-case timing ratios, not invented points. No FlashAttention or HIP in this round.
