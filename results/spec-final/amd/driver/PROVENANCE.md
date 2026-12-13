# Nonofficial diagnostic HIP driver translation

This directory contains a HIPIFY-derived diagnostic translation of the PP26 HW4 CUDA test drivers. It is not an official AMD driver and is not judge-authoritative. The read-only source inputs were copied from `/work/share/pp26/hw4`; their SHA-256 values are in `source.sha256`. CUDA originals remain intact beside derived copies.

Translator: `/opt/rocm/core-10.0/bin/hipify-perl` (ROCm 10.0, HIP 7.15.26333). Manual compatibility edits are limited to HIP runtime/header spelling, include redirection to `_hip` headers, and half conversion spelling (`__double2half` -> `__float2half((float)x)`).

Compile-only commands, no executable link or GPU launch/allocation:

```sh
hipcc --offload-arch=gfx1201 -O0 -std=c++17 -c driver_gemm.hip -o driver_gemm.gfx1201.o
hipcc --offload-arch=gfx1201 -O0 -std=c++17 -c driver_attn.hip -o driver_attn.gfx1201.o
hipcc --offload-arch=gfx1201 -O0 -std=c++17 -c gemm_naive.hip -o gemm_naive.gfx1201.o
```

All three commands completed successfully on pp26-lab using installed ROCm hipcc, targeting gfx1201. Both drivers and naive GEMM emitted device and host objects. Driver compilation emits 20 warnings each, primarily ignored `hipFree`/`hipGetDevice`/`hipSetDevice` results; no errors.

Known translation pitfalls resolved: initial build failed because CUDA header references were not redirected (`cuda_runtime.h` missing); later compile exposed official headers nested through `pp_attn.h`, and HIP lacks CUDA `__double2half`. Derived include redirects and an explicit float-rounding conversion resolved compile.

No GPU allocation, execution, or official Judge was performed. Compilation validates compiler acceptance only; numerical equivalence, runtime behavior, and Judge acceptance are unverified.
