# AMD report — diagnostic, nonofficial driver

Source commit `ad6f65ed53a027ef896419560c4c719ad197c62f`; GPU4 AMD Radeon AI PRO R9700, ROCm 10.0, gfx1201. No Judge, NVIDIA kernel edits, or HIP production changes. HIP host conversion/tile/online-softmax tests passed (`initial/hosttest.log`).

## Critical provenance limitation
The course share supplied only `hip/Makefile`, without `driver_gemm.hip` or `driver_attn.hip`; initial official-starter run failed for nonexistent `hw4a-amd` / `hw4b-amd` targets (`initial/`). The corrected runner builds `hw4a` and `hw4b`, with the same-source `amd_base` policy set correctly.

The measurements in `derived/` use a HIPIFY-derived translation of the public CUDA driver, not an official AMD driver. `driver/PROVENANCE.md` and source files document transformations, including `__double2half` through float, which may change input rounding. Driver equivalence to an official HIP driver is unverified. These results are diagnostic, not official Judge acceptance or proof of official-driver correctness. No GPU results fabricated.

## Numerical results
Exactly 28 selected optimized cases (16 GEMM, 12 attention) have three finite per-run errors within tolerance and matching case identifiers; 7 report AC, 21 report timing-only TLE against RTX 5090 limits. AMD numerical pass ignores those unrelated RTX time limits; original verdicts remain in `derived/amd_samples.csv`. All 32 runs including four base comparisons have numerical checks passed. `derived/amd_trace.csv` is separate diagnostic replay. No WMMA path was observed: 14 optimized GEMM traces used `amd_fp64_tile32x64`, two `amd_wave32_skinny`; 12 attention used `amd_fp64_online8`.

## Comparisons and profiling
`derived/amd_optimization.csv`: same source, policy traces verified (a21/a22 `amd_fp64_tile32` to `amd_wave32_skinny`; b21/b24 `amd_fp64_online4` to `amd_fp64_online8`). Ratios are unpaired, separate allocations and one driver invocation per mode; no statistical stability claim. a21 24.012→3.416 ms; a22 28.703→39.948 ms (regression); b21 48.156→39.566 ms; b24 238.930→93.884 ms.

`derived/cross_gpu.csv` compares separately collected NVIDIA and AMD runs, not paired and with different drivers; logical bandwidth is not measured DRAM utilization. `derived/profiles/amd/` contains rocprofv3 kernel and HIP API traces for a14 and b13; profiler replay times are not ordinary timings. Capture warnings record fallback to system-memory intercept queues.

Raw logs, source and binary hashes, environment and original failure are retained. The official HIP drivers and validation against them remain missing. Course starter binaries/testcases are excluded; derived driver sources and source hashes are retained for transparency.
