# AMD HIP port — report item 7
The three student source files are under hip/. The NVIDIA R19/R8 sources are unchanged. This is a conservative HIP reimplementation of the shared tile library and fused attention design, not a mechanical translation of every NVIDIA kernel. GPU4 compilation, correctness, speed and rocprofv3 results remain to be collected.

## Porting and dispatch
- CUDA allocation/stream operations become HIP equivalents. NVIDIA TMA, inline PTX, SW64/SW128, ldmatrix, MMA, and native fragment layouts do not carry over. Replace them with workgroup LDS loads/barriers and rocWMMA 16x16x16 wave32 primitives where installed on gfx1200/gfx1201. The optional rocWMMA include can be disabled explicitly for a vector-only build.
- Shared device API: indexed storage reads/writes, alpha/beta epilogue, register-tiled SIMT multiplication, dot products, rocWMMA collective fragments, half conversion. Both GEMM and attention use these building blocks.
- GEMM: generic FP64 SIMT 32x32, optimized 32x64/64x32 tiles, compensated per-tile FP64 accumulation for very long strict K, wave32 skinny dot/reduction, optional guarded FP16 matrix core (FP32 accumulation). The matrix guard evaluates each operand row/column conversion L2 error and uses a conservative gamma_K budget, then falls back to FP64 when insufficient. It accepts loose high-storage precision only when the actual values pass. No CRT/INT8 residue port is claimed.
- Attention: one CTA owns 4/8 query rows in the conservative FP64 vector path; 16 query rows x 32 keys in the optional guarded WMMA path. Both implement causal rectangular masking and online m/l/O recurrence, only storing per-panel shared scores/weights. Low-precision matrix path checks Q/K RMS conversion error and V per-column max error, then tracks probability quantization error in the online recurrence. If this last guard fails, rerun with FP64 and overwrite the output. Bounds are conservative models, not proof of actual WMMA rounding behavior. No full global S/P or result cache; no persistent workspace. Attention matrix route is used only at loose tolerance; FP32 attention uses FP64 fallback.
- Same source policy switch: PP_GEMM_MODE=amd_base uses 32x32 vector / one-wave matrix tiles; default uses 32x64/64x32 vector / four-wave matrix tiles and wave32 skinny path. PP_ATTN_MODE=amd_base uses 4-query-row vector tiles; default uses 8. Optional amd_vector bypasses matrix paths. This is the AMD-specific experiment, not a measured improvement yet.
- HIP rule compatibility: attn.hip invokes the shared dot/product primitives; no handwritten matrix multiply in the attention translation unit. rocWMMA is specifically allowed in the course spec. See [rocWMMA API](https://rocm.docs.amd.com/projects/rocWMMA/en/latest/api-reference/api-reference-guide.html). No external GEMM library.
- All precision checks and computation are on device; CPU reads only flag values, dispatches and plans.

## One report run on GPU4
Load the course ROCm module/environment (inspect module avail; version not assumed) on login node, then:

```bash
git fetch origin
git switch fix/attn-r8-issue-1
git pull --ff-only
python3 scripts/test_hip_port.py
python3 scripts/spec_bench.py --stage amd --out "$HOME/hw4-spec-amd"
```

The runner copies the official starter to a new directory, installs the three HIP files into its hip directory, builds with the official Makefile, and runs 16 GEMM + 12 attention cases, two per category. It additionally compares generic vs optimized policy on a21/a22/b21/b24 and profiles a14/b13 with rocprofv3. The selected baseline runs are separate allocations, not same-allocation paired timings; repeat if variability matters. Set --trials 3 to repeat; --amd-all for all 60; --amd-base-all to compare all selected cases. The existing corrected NVIDIA public_summary.csv is picked up automatically. The script preserves timings, all three numerical errors, workspace, trace paths, source hashes, prediction and comparison CSVs. RTX time limits on AMD are not used to judge numerical correctness; timeout/crash/missing outputs remain failures.

If ROCm headers lack rocWMMA, the compile-time default is vector-only. If a present rocWMMA version fails compilation, retain the build failure and explicitly rerun with --amd-vector-only in a fresh output directory. That variant must not be reported as Matrix Core execution. If official interface filenames or compiler flags differ, inspect actual starter headers and adapt the student files only, preserving official headers and Makefile. No GPU test was possible in the authoring environment.

## Evidence required
Check amd_summary.csv (28 default cases), amd_optimization.csv (four baseline comparisons), cross_gpu.csv, profiler traces and issues.json. Compare useful TFLOPS to 191 TFLOPS for actual FP16/FP32-accum WMMA and approximate 1.5 TFLOPS for FP64 vector; logical bytes / time vs 640 GB/s is not hardware-measured DRAM bandwidth. Compare with the actual NVIDIA routes and the peak table, not storage dtype alone. Preserve failed runs, and explain the actual AMD code changes rather than inferring a speedup. No judge invocation.
