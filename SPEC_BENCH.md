# HW4 spec report measurement — final corrected GEMM R19 / Attention R8
Reference: [PP_2026_HW4](https://docs.google.com/document/d/1bNJMzZ9xNMKlUooLy_i7UDnpZ07JBXsKLABKUv7M4ao/edit), Sections 5–7.

Production source base: a73f5493ed2d1a72254ba51c18572c63be5c72c9 (issue #1 fix). The earlier R19 judge recorded 32/32, 138.37 ms; earlier R8 local 29.287 ms predates the rule fix and is NOT a result of the corrected binary. The scripts do not change production kernels, merge main or submit to judge.

## One NVIDIA command
Run on GPU4 login node (not inside an existing allocation). Load the course CUDA module first. The script creates a fresh private starter copy in a new output directory and schedules one GPU per bounded job (5 min Slurm limit). It retains failed cases; no silent retry.

```bash
git fetch origin
git switch fix/attn-r8-issue-1
git pull --ff-only
module load cuda/13.3
python3 -m py_compile scripts/spec_bench.py scripts/spec_attn_phases.py scripts/spec_plots.py
python3 scripts/spec_bench.py --stage nvidia --out "$HOME/hw4-spec-nvidia"
```

Use a different output path on subsequent runs. Default one official driver invocation per case, which already includes a separate warm-up and three timed calls. Set --trials 3 for additional independent invocations if time permits. Use --stage public / sweeps / profile / history separately if the queue is busy. Optional --skip-ncu, --skip-nsys, --skip-phases explicitly omit those measurements. The runner does not claim omitted items are complete.

## Measurement coverage

| Report item | Evidence |
|---|---|
| 2.2 and 3.1 | 32 GEMM public cases, actual default dispatch trace, per-run normalized errors, workspace, A1–A8 median sums and useful TFLOPS/logical GB/s |
| 3.1 | roofline.csv/png: square and skinny, logical compulsory bytes and course dense peak lines. Multi-product CRT useful throughput is not actual tensor instruction throughput. Unknown paths leave the peak blank. |
| 3.2 | a14-derived 8192 square FP64 shape, 10 tolerances (1e-2 to 1e-12); sweep_samples.csv, sweep_summary.csv, tol_sweep.png |
| 3.3 | a22-derived FP64 M=K=16384, N=1 to 256, ldb/ldc adjusted; skinny_sweep.png; dispatch and logical bandwidth |
| 3.4 | NCU a02/a09/a14/a22 (native/medium/strict/skinny); SpeedOfLight, Occupancy, MemoryWorkloadAnalysis, ComputeWorkloadAnalysis, LaunchStats; original report and raw CSV |
| 4–5.1 | 28 attention public cases, trace and precision route; separate instrumented b13 (large) and b21 (few queries) warp-cycle phase attribution plus Nsys kernel/API evidence |
| 5.2 | NCU b13/b15 large and b21 few-query |
| 6 | same corrected binary r3/r5/default policy comparison on 8 shapes and NCU/Nsys b13 controls; archived historical rounds in results/gpu4-r15-attn-r4 through results/gpu4-r19-attn-r8 supplement the experiment |
| 7 | AMD predictions, two public cases per category, optional generic-vs-optimized HIP source comparison, rocprofv3 traces for GEMM and attention; AMD timing limits ignored only for numerical-pass timing-only TLE |

Phase counters measure the sum of warp-leader elapsed cycles across instrumented fused kernels (including the warm-up); QK/PV calls include their associated shared GEMM API work. Residual includes softmax, masks, rescale, waits, memory operations and writeback within the kernel. It is not wall-clock time or additive GPU stage timing; preparation and separate merge kernels are not in the counters. Use the uninstrumented Nsys capture for those durations; don't include reference kernels. The instrumented binary is built in phase_course, never submitted. Profiler timing is separate from ordinary timing. A capture may fail due to profiler permission, timeout or kernel filter; preserve errors. Override NCU_KERNEL_REGEX_A02 etc. using ncu demangled-name regex filters if necessary; verify matched kernel names in the reports. Matplotlib is optional; CSVs are retained if unavailable.

Custom cases are generated only in output/custom_cases. The official case files and headers are not modified. Since the raw starter case file format is only available on GPU4, the generator checks key/value fields and verifies the actual driver descriptor. If the syntax differs, fix the generator using the starter README before claiming the sweep passed. The pipeline records missing or invalid results in issues.json.

## AMD report stage

The in-tree HIP port is now in hip/; see [AMD_PORT.md](AMD_PORT.md). The production NVIDIA files remain unchanged. Load the GPU4 ROCm environment and run on the login node:

```bash
python3 scripts/test_hip_port.py
python3 scripts/spec_bench.py --stage amd --out "$HOME/hw4-spec-amd"
```

Default: 28 optimized measurements (16 GEMM, 12 attention), four generic-policy control cases, separate path traces and rocprofv3 captures. Existing NVIDIA results are selected automatically. Use --amd-base-all for all baseline cases, --amd-all for all public cases, --hip-src/--hip-base for external source directories, or --amd-vector-only for an explicitly recorded vector-only build. The port is not yet GPU-validated. See the port document for dispatch, precision, limitations and evidence requirements.

## Evidence to commit

Keep raw logs, summary CSVs, plots, source/input hashes, environment and profiler reports. Do not commit the copied course starter, course-provided data, binaries or diagnostic-only generated source as submission files. Record the output of issues.json and each failed command. No CUDA/ROCm hardware verification of these new scripts was performed when authoring them.
