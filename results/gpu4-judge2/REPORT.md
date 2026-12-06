# First official HW4-a judge — packaged two-file candidate

## Provenance and preflight

Source main commit: `a45719b68371d6470ff02555f28efab3c1eecf84`. `scripts/package_hw4a.py --out submission/hw4a --check` passed; generated file SHA-256:

- `gemm.cu`: `087cd57cce3f5b215ee7f36dbae9136dabad24b32f9db72841cde38ffc2ac141`
- `gemm_device.cuh`: `1fbd2198f0e7e0ca8019a17fb89b390b00bdc7b25d983e212d91c040217a8475`

The hashes were read back from the final submitted directory immediately before judge execution (`submission-source.sha256`). A fresh user-owned course starter contained those two generated student implementation files, not modular project headers. Official-header isolation compilation passed (`packaging-check.exit=0`); course Makefile build passed with CUDA 13.3 and `-O3 -std=c++17 -arch=sm_120`. Official inputs, source headers and judge infrastructure were not modified.

One GPU allocation ran three independent invocations per public smoke case plus separate unset-default traces. This is equivalent mode-wise to `bench.sh judge` but avoids repeated queue waits. Each driver invocation itself times three calls. `a04` medians: 1.301/0.413/0.404 ms, statuses TLE/AC/AC (limit 1 ms), all numerical checks pass; default path `v3_ptx_async`. `a08` medians: 19.257/19.248/19.247 ms, all AC (limit 55 ms), default path `v4_scaled_budget`. The single a04 timing outlier was retained, not repeatedly rerun; as requested it did not block the first official attempt.

## Official outcome

`hw4a-judge` was invoked exactly once with both `PP_GEMM_MODE` and `PP_GEMM_TRACE` unset. Full unmodified terminal output including ANSI bytes is `judge.log`, its ANSI-stripped copy is `judge-clean.log`, and parsed per-case timings/error/verdicts are `judge-cases.csv`. Timestamps and process status are in `judge.started`, `judge.completed`, and `judge.exit`. The official tool rebuilt the packaged source using its own temporary directory. The tool exited 0 and printed **32 distinct public cases a01–a32, all accepted**. It printed exactly:

```text
Scoreboard: created {32 749.07}
```

The output does **not** label the two fields as “Correctness Score” and “Performance Score” nor print a separate official point score, so neither field is relabeled as such here. `32` agrees with the number of accepted cases; the displayed `749.07` agrees with the sum of the 32 printed unrounded-to-0.001-ms times (749.067 ms, rounding to 749.07), but the scoreboard's definitive field semantics/formula were not independently documented. These facts are not proof of hidden-case acceptance, grading score, ranking or an LMS submission. The scoreboard line confirms that the judge reported a created entry; no independent scoreboard read API was available in this environment.

The installed runner has an independent checker and five-minute Slurm bound per case. Complete raw judge log includes exact per-case verdict, runtime, limit, and max error. No further optimization or extra formal judge was run.
