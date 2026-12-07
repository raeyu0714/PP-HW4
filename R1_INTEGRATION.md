# R1 integration candidate

Base: 8d0333d071a7dd0436aace40a19d5d1f18fb444c, official 32/32 AC, 749.07 ms. Main and the eight experiment branches are unchanged. Source kernels come from the compiled R1 research branches, with distinct namespaces. Only the integration dispatcher and A4 degree-6 reuse rule are new. No official score is predicted. Course Section 9 requires student-authored code: use this experimental integration for study/validation and confirm permitted assistance before submitting any assessed implementation.

## Selection policy
| Work class | Integration | Evidence / limitation |
|---|---|---|
| Large aligned low-precision native | 128x64 R1 | a01/a02 gains, a03 TLE outlier; safe mode uses async64 |
| Tighter loose FP32/64 tolerance | R1 pack + 256-segment candidate with original guards | a08 gain; full pack a05 neutral; other loose cases stay baseline |
| FP32 accuracy, FP64 storage | Mixed3 segmented | a11 45.316→29.593 ms |
| FP32 accuracy, FP32 storage | 128x64 SIMT | a09/a10/a12 3/3 AC |
| Strict FP64 square/irregular | stream 16x8 warp for selected degree 7/8, compact V4 for degree 6 | a13/a16 gains; a14 screen only; A5 transfer not yet tested |
| Narrow strict FP64 | 32x16 | a22 12.543→6.228 ms |
| Native small batches | direct fragments | a29/a30/a32 gains; FP32 batch unchanged |
| Other cases | frozen judge | A5 mask and A7 split-K not promoted |

No case-ID routing. Alignment, shape, dtype, tolerance, work and measured digit norms drive selection. Thresholds are provisional; independent shapes/layouts and wide dynamic range validation required. Explicit `judge` reproduces original dispatch logic; different compiled binary may affect timing. `integration_safe` uses existing async64 and original INT8, as a bounded alternative if R1 timing fails. Other R1 routes remain identical between the two integration policies.

## Build and smoke test
Use a separate git worktree and a separate user-owned copy of official course starter files:
```bash
cd ~/PP-HW4
git fetch origin
git worktree add --detach ~/PP-HW4-r1-integration origin/integration/r1
cd ~/PP-HW4-r1-integration
python3 scripts/package_hw4a.py --out submission/hw4a --check
python3 scripts/integration_bench.py --self-test
python3 scripts/package_hw4a.py --out ~/hw4-r1-exp
cd ~/hw4-r1-exp
module load cuda/13.3
make -B hw4a
```
Prepare ~/hw4-r1-exp with official course starter files first; only replace the two student files. Do not copy extra internal headers. Retain separate baseline binary built from frozen main with identical flags.

## Paired full public suite
Run from the candidate build directory, replace BASE_SHA/CAND_SHA and paths with actual values. Use local GPU4 placement/locking, avoid simultaneous profiling. First do a single trial per case; save failures and then repeat only as needed (never discard a TLE). For a full category result, all four public cases must be covered.
```bash
python3 ~/PP-HW4-r1-integration/scripts/integration_bench.py \
  --baseline ~/hw4-baseline/hw4a --candidate ./hw4a \
  --baseline-sha 8d0333d071a7dd0436aace40a19d5d1f18fb444c \
  --candidate-sha "$(git -C ~/PP-HW4-r1-integration rev-parse HEAD)" \
  --case-dir testcases --trials 1 --out ~/r1-integration-screen
```
Repeat with --trials 3 and a fresh output path if the screen is numerically correct. Optional --candidate-mode integration_safe for bounded comparison if native/INT8 time failures occur. Optional --case a14 etc for targeted checks; incomplete coverage is not a full category. Inspect both timed status and actual traces (trace timing not used as performance). Keep raw logs, workspace, numerical error, category.json and summary.csv. NCU instrumentation previously inflated reported workspace: do not use those times or verdicts for the normal correctness gate.

## Official judge
Only after ordinary full suite AC, independent correctness/layout checks and course authorship compliance, run `unset PP_GEMM_MODE PP_GEMM_TRACE; hw4a-judge` from the packaged build. Default mode on this branch is integration (not main). If safe is preferred, first explicitly set the default in source, regenerate package and verify it in a new commit. Do not assume judge propagates env modes. Save full judge output under results/gpu4-integration-r1/ and push to integration/r1. No main merge, no extra kernel tuning in this validation round.

## Pending
No GPU compile/run for the integrated binary. No new numerical proof, full category results, hidden cases or official scores. A14 repeat was interrupted; A3 report had contradictory trace annotation but raw CSV and NCU confirm actual SIMT128. A03 and A28 had intermittent TLE; no assumption about clock stability. A5 mask and A7 split kernels remain in their own branches. HW4-b shared device API compliance remains separate.
