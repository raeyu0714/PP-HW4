# R8.2 integrated candidate

Parent R8.1 evidence 4491a5c; verified R8.1 source 366098bed5410104a0b977f766eda7f6b92f473b. R81 keep local 32/32 AC 315.004 ms. R82 is a new opt-in routing policy, not a measured score. No new kernel, no course header change. Default remains r4_submit to avoid accidental Judge submission; use PP_GEMM_MODE=r82_keep. Frozen control r81_keep. r82_sync differs only in large strict CRT single-stage SW64 choice.

## Routing decisions
- Strict FP64 aligned large/moderate work: r8_tma_sw64; all eight strict cases repeated AC in R81 evidence. Single-stage optional comparison for high work. Guards and R81 fallback unchanged.
- Loose FP32/FP64: r81_scaled_full_linear for tol >= .005; medium-loose FP32 .001 <= tol < .005: r8_scaled_seg256. No forced full-K at a08-like tolerances; original range/rounding guards must pass.
- Medium FP64 high-work: r81_medium_linear. Medium FP32 very high-work balanced shapes: r8_crt_medium. These work ranges are unvalidated integration heuristics; do not claim new timing or broad correctness.
- Native FP16 output-half, aligned substantial work: r8_native_sw64. Low-CTA long-K native: r6_split. Other cases use r81_keep including existing a04-type small native path; A6/A8 unchanged. No exact-case or seed dispatch.
- Keep existing R5 arena across eligible CRT calls; release before non-CRT temporary buffers or fallback. Only capacity retained; recompute all input-dependent data.
- R81 screen best individual timings are descriptive, not a valid integrated estimate. Goal local ~280 ms, historical 172.5 ms remains long-term target. No full Judge before validation.

## GPU4 validation
Use official starter copies and the existing GPU lock; CUDA 13.3. BASE must be independently built from source 366098b; check hash against R81 evidence, or document rebuild provenance.
```bash
cd ~/PP-HW4
git fetch origin
git worktree add --detach ~/PP-HW4-r82 origin/research/r8.2
cd ~/PP-HW4-r82
module load cuda/13.3
BASE="$HOME/hw4-r81-build"
NEW="$HOME/hw4-r82-build"
# Both directories require independent official starter files.
python3 scripts/package_hw4a.py --out submission/hw4a --check
python3 scripts/package_hw4a.py --out "$NEW"
(cd "$NEW" && make -B hw4a)
python3 scripts/r82_bench.py --self-test
python3 scripts/r82_bench.py --stage regression --trials 3 \
  --baseline "$BASE/hw4a" --candidate "$NEW/hw4a" \
  --candidate-sha "$(git rev-parse HEAD)" --case-dir "$NEW/testcases" \
  --out results/gpu4-r82/regression
python3 scripts/r82_bench.py --stage independent --trials 1 \
  --baseline "$BASE/hw4a" --candidate "$NEW/hw4a" \
  --candidate-sha "$(git rev-parse HEAD)" --case-dir "$NEW/testcases" \
  --out results/gpu4-r82/independent
python3 scripts/r82_bench.py --stage engine --trials 3 \
  --baseline "$NEW/hw4a" --baseline-sha "$(git rev-parse HEAD)" --baseline-mode r82_keep \
  --candidate "$NEW/hw4a" --candidate-sha "$(git rev-parse HEAD)" --candidate-mode r82_sync \
  --case-dir "$NEW/testcases" --out results/gpu4-r82/engine
```
Three paired observations per public case, alternating order. Separate ordinary candidate AC count, paired AC and trace-path validity; baseline/trace TLE does not stop remaining cases. Independent intended-path probes plus fallback shapes. For engine single/double comparison require actual observed r8_tma_sync/r8_tma_sw64 paths. Save logs and all CSV/JSON even if failed; quota stops new launches. On failed guard record fallback, not new-kernel evidence. If ordinary failures, report exact paths/errors and do not promote. If needed use existing R81 profiler for isolated backend diagnostics only, with source/binary provenance corrected; NCU replay workspace failure is not ordinary WA. No automatic tuning, official Judge, or main merge. Push results/gpu4-r82/ and REPORT.md (build logs/hashes, category sums, path coverage and independent/engine results) to research/r8.2. No copied course files/binaries/tmp. Student must review and comply with course own-code requirement.

Pre-push: all 17 inline module bodies preserved and source roundtrip checked. No CUDA compilation or on-device validation performed by author of this integration.
