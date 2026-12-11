# R9.1 integration candidate

Baseline: R82 source b9c6542, mode r82_keep, 272.885 ms paired case-median sum, 96/96 AC. R9 evidence 49b3870: 17 confirmed mode/case wins. R91 is opt-in; unset mode unchanged. No production kernel bodies modified. No new verified score.

## Policy
- A2: guarded Direct FP16 full/seg first; on rejection reuse the retained arena and recompute scaled packing at most once, then unchanged R82. This is NOT a fused one-pass repair: a rejected direct path still incurs an extra scan and sync. No exact public shape, seed, or case-name selection. Reuse means capacity only.
- A3: Mixed Kahan for sufficiently large aligned FP32/FP64, then CRT64 if eligible, then R82. Medium-size work threshold is an integration hypothesis, not a proven crossover. R9 mixed Kahan won all four public A3 cases, but small independent case was slower. R91_safe disables direct and mixed, uses scaled reuse/guarded CRT64, and keeps original strict CRT. Keep safe control separate.
- A4/A5: analytic bound planner for moderate aligned strict workloads, unchanged R82 large CRT. R91_pairk separately tests large strict BK128; do not default to a marginal 2% gain.
- A1/A6/A7/A8 retain R82. Retained capacity released before R82 fallback, stream change, finalize.
- Mixed map audit: R8 map is UINT8, width and K stride both in bytes. R9 uses k=0,64,... over 2*K bytes, two residual planes concatenated along rows. Host source inspection matches this convention. Exhaustive host enumeration of the 128x32 output tile verifies 4096 unique in-range output indices. This is NOT an on-device TMA address/fragment proof. Independent probes cover all four layouts, nontrivial leading dimensions, K not divisible by segment length, FP32/FP64, alpha/beta, wide range and guard fallback. No claim of universal precision correctness.
- Do not merge main or set default until validation. Student-authored coursework rules apply.

## Test
Use independent official starter copies, existing GPU4 lock, CUDA13.3. Baseline binary from b9c6542, SHA verified against R82 evidence (or document rebuild).
```bash
cd ~/PP-HW4
git fetch origin
git worktree add --detach ~/PP-HW4-r91 origin/research/r9.1
cd ~/PP-HW4-r91
module load cuda/13.3
BASE="$HOME/hw4-r82-build"
NEW="$HOME/hw4-r91-build"
# NEW must already contain independent official starter files.
python3 scripts/package_hw4a.py --out submission/hw4a --check
python3 scripts/package_hw4a.py --out "$NEW"
(cd "$NEW" && make -B hw4a)
python3 scripts/r91_bench.py --self-test
for STAGE in independent regression stability; do
  TRIALS=3
  [ "$STAGE" = independent ] && TRIALS=1
  [ "$STAGE" = stability ] && TRIALS=5
  python3 scripts/r91_bench.py --stage "$STAGE" --trials "$TRIALS" \
    --baseline "$BASE/hw4a" --candidate "$NEW/hw4a" \
    --candidate-sha "$(git rev-parse HEAD)" --case-dir "$NEW/testcases" \
    --out "$PWD/results/gpu4-r91/$STAGE"
done
```
Independent run first. If any ordinary WA/RE, do not launch full candidate regression before reviewing the failure; use --candidate-mode r91_safe as diagnostic. Expected-path mismatch is not ordinary WA; investigate guard fallback and record observed paths. If quota interrupted stop new launches and preserve partial evidence. Runner separates candidate and paired AC, records individual timing samples and over-limit counts, trace verdicts and path. On failed ordinary cases save evidence, no unlimited retry. Optional engine stage same candidate binary with --baseline-mode r91_keep --candidate-mode r91_pairk --baseline-sha and --candidate-sha both actual candidate source, three repeats on a14/a17/a20. Baseline or trace failure must not conceal ordinary candidate failure. Profile a06 direct retry if slow and a07 allocation stability; use actual path and existing R9 Nsys tooling; no NCU replay verdict conflation. Save results/gpu4-r91/ REPORT.md, CSV/JSON, raw logs, source/binary hashes. No copied course files/binaries, no auto Judge or main merge. Target <255 ms all AC, not a predicted/verified score.

Source-level checks: old inline bodies unchanged, 18 module package reverse expansion, device header equality, mixed output coverage. CUDA build and runtime validation not executed by author.
