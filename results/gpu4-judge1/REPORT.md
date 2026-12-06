# First Judge preflight — blocked, no formal submission

Source commit `929cc45b99c6f9aedafd46eecae66bfc229f690a`; built on GPU4 RTX 5090 using CUDA 13.3 and course Makefile (`build.log`, `build-environment.txt`). The implementation source was unmodified. Smoke used one five-minute srun allocation, explicitly `PP_GEMM_MODE=judge` for three independent invocations per public case and separately unset-default dispatch traces. This is equivalent mode-wise to the requested bench script but avoids six separate queue waits; each driver invocation includes its own three timed calls. Raw outputs and exit sidecars are under `smoke/`.

| case | three driver-median times (ms) | official driver statuses | numerical max error | default trace |
|---|---|---|---|---|
| a04 | 0.405, 3.677, 0.404 | AC, TLE, AC (limit 1 ms) | 2.531e-04 | v3_ptx_async |
| a08 | 19.397, 39.524, 19.074 | AC, AC, AC (limit 55 ms) | 1.766e-05 | v4_scaled_budget |

All six numerical checks passed, but a04 failed its time limit in one of three independent invocations. Therefore the requirement to confirm both smoke cases pass before submitting is not satisfied reliably. No repeated run was used to hide this result.

## Official packaging blocker

Read-only inspection of installed `/opt/xjudge/.runners/pp26/hw4/hw4a.py` shows `STUDENT_FILES['hw4a']` contains only `gemm.cu` and `gemm_device.cuh`; the build copies only these student files, plus official headers and drivers, to an isolated build directory. This source's `gemm.cu` includes additional headers such as `gemm_v2.cuh` through `gemm_dispatch_v4.cuh`. A user-owned reproduction using official headers and precisely the two listed student files failed compilation (see `packaging-check.log`): `fatal error: gemm_v2.cuh: No such file or directory`. This is a local reproduction of the installed runner's file selection, not an official judge result. No shared judge infrastructure or official files were modified.

Because the smoke gate was not uniformly AC and the installed judge build would omit required headers, **`hw4a-judge` was not executed**. No official verdict, Correctness Score or Performance Score was obtained. Do not treat this preflight as an official submission or claim a score. Resolving the two-file packaging and assessing the a04 latency variation require a user decision; no extra optimization or source change was made in this round.
