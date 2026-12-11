# R9 research: reduce A2/A3 packing and numerical work; retain R82 control

Baseline R8.2 source b9c6542f780ff1ed17a43a080b8096266948b258, mode r82_keep, 96/96 ordinary paired AC, sum of per-case medians 272.885 ms. User reports official retry AC, but repository at R9 branch point f00311a still contains only previous 31/32 Judge attempt; do not invent a new official score. Historical two-times target 172.5 ms. R9 is opt-in and fallback is unchanged R82. No new measured performance claims.

## Evidence and experiments
Archived R81 Nsys: a05 linear-scaled pack ~2.63 ms, GEMM ~6.39 ms; a08 segmented pack ~2.62 ms, GEMM ~7.45 ms; a09 SW64 medium CRT pack ~1.70 ms, analysis ~1.89 ms, GEMM ~18.7 ms, reconstruction ~2.63 ms (separate diagnostic captures, not fresh R82). R7 FP8 multi-product and old mixed backend failed performance; do not simply repeat those modes.
- A2: r9_reuse_full / r9_reuse_seg retain only scratch capacity using existing scaling/guard and same TMA kernel. r9_direct_full / r9_direct_seg use coalesced physical-layout tiled loads, shared transpose, direct FP16 quantization, per-vector L2 guard assembled from tile partials, and no per-vector exponent normalization. Reject nonfinite or extreme values; wide-range input uses fallback if guard fails. Direct path has extra guard kernels; actual speed unknown. Guard has margin for FP32 conversion and reductions; not proof for arbitrary epilogue values.
- A3: r9_crt64 uses exact uint64 CRT when n<=8, same q as R82 planner; r9_crt_exact64 adds data-checked q selection. r9_mixed64 / r9_mixed_kahan fuse high product + two cross terms in TMA shared-memory tile, no global intermediate output, 64-K segments, compare FP64 summation vs compensated FP32. Existing two-plane pack, arithmetic-model margin, no universal hardware rounding guarantee.
- A4/A5: r9_crt_bound analytic quantization budget tol/4 instead of tol/8; r9_crt_exact uses four q choices and measured row/column error plus conservative norm bound. Never drop a modulus without adequate CRT product bound. r9_pairk uses two adjacent SW64 boxes (effective BK128), one barrier, 24 KiB shared; same validated byte mapping and MMA tile, compare against R82 BK64. No new SW128 mapping.
- A1/A6/A7/A8 retain R82 in this round, no claim of new kernels. All 32 cases checked on unchanged R82 control. No automatic combined R9 until individual results reviewed.
- Scope: sequential caller, live stream, all data-dependent computation on GPU, capacity only retained, 3 GiB scratch budget plus base workspace; release on mode fallback. Verify arbitrary input and actual ordinary workspace. Course own-code requirement applies.

## Run
Use independent official starter copies and existing GPU4 lock; CUDA 13.3. Build baseline from verified b9c6542 with mode r82_keep and candidate from this branch. Do not edit shared course files.
```bash
cd ~/PP-HW4
git fetch origin
git worktree add --detach ~/PP-HW4-r9 origin/research/r9
cd ~/PP-HW4-r9
module load cuda/13.3
BASE="$HOME/hw4-r82-build"
NEW="$HOME/hw4-r9-build"
# Both need independent official starter files; baseline binary verified.
python3 scripts/package_hw4a.py --out submission/hw4a --check
python3 scripts/package_hw4a.py --out "$NEW"
(cd "$NEW" && make -B hw4a)
python3 scripts/r9_bench.py --self-test
for STAGE in independent screen stability regression profile; do
  python3 scripts/r9_bench.py --stage "$STAGE" \
    --baseline "$BASE/hw4a" --candidate "$NEW/hw4a" \
    --candidate-sha "$(git rev-parse HEAD)" --case-dir "$NEW/testcases" \
    --out "$PWD/results/gpu4-r9/$STAGE" --repeat 5
done
```
Start with independent probes (guard fallback is not optimized-path AC). Screen all listed mode/cases, 1 paired run then 3 repeats for >=2% gain; skip remaining tests for a mode after genuine WA, RE or TLE, but do not misclassify baseline failure or guard rejection as new-kernel numerical failure. Runner retains per-case failures and does not enforce global stop between separate stages: agent must filter via --mode/--case and record skipped rows. Preserve raw logs for every attempt. Quota/partition stop: preserve results and stop launching. Stability a07 old vs reuse/direct: five alternating pairs and telemetry; record individual samples not just medians. Engine stage optional same-binary three-way control for CRT modes, not required if quota tight.

Profile R82 a05/a07/a08/a09/a11/a17 and corresponding intended-path AC candidates (filter failed modes), record Nsys pack/check, alloc/free, GEMM, reconstruction, per-call cold/warm, q/moduli, NCU tensor activity, eligible warps, registers/spill and shared bank conflict counters if available. Do not treat NCU replay workspace WA as ordinary WA. R82 control regression independently all 32, not an integrated R9 score. Save results/gpu4-r9/ REPORT.md, CSV/JSON, logs, source/binary SHA, profiles, actual-path and failure classifications. No auto promotion, no Judge, no main merge. Push evidence to research/r9. 
Pre-push source packaging check only: 18 modules, unchanged prior kernel bodies. CUDA compilation, parser self-test and correctness require agent execution. Goal: explore <220ms next integration, not a prediction.
