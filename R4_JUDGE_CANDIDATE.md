# R4 integrated candidate

Base research/r4 evidence 2f65f25b43f7ce7b4ccf3973358b6fdedece552d. Kernels unchanged; new dispatcher only. Default unset PP_GEMM_MODE uses r4_submit, explicit integration is R1, historical judge is V4.

- Large strict FP64: BK64 adaptive CRT, existing numerical and workspace checks. Generic work-amortization threshold 3e11 FLOPs, min(M,N)>=2048, K>=4096, single batch and tolerance [1e-13,1e-5).
- Existing R1 tight-loose tolerance band: R2 single-pass dual-guard pack.
- Native low-CTA long-K: R2 direct split-K, target 680 CTAs.
- Small native batched: R2 vector loads, same R1 shape eligibility.
- Everything else falls back to R1. No FP8, medium-precision CRT or blanket digit-async promotion.

BK64 selected because BK128 was nearly tied in ordinary tests but had worse a17 profiled engine time. R4 a14/a17/a20 repeated candidate medians 79.938/80.934/44.657 ms. a08 paired packing 17.486 ->14.733 ms. a28 candidate AC in all three repeats (one paired baseline TLE), independent split AC. Small batched public gains, independent batch slightly slower. Previous keep-only regression 31/32 AC (a01 TLE with unchanged R1 kernel). These are separate experiments, not a full integrated result.

## Build/preflight
```bash
cd ~/PP-HW4
git fetch origin
git worktree add --detach ~/PP-HW4-r4-submit origin/integration/r4
cd ~/PP-HW4-r4-submit
module load cuda/13.3
python3 scripts/package_hw4a.py --out submission/hw4a --check
# WORK must already be your own independent official starter copy:
WORK="$HOME/hw4-r4-submit-build"
python3 scripts/package_hw4a.py --out "$WORK"
cd "$WORK"
make -B hw4a
unset PP_GEMM_MODE PP_GEMM_TRACE
```
Verify full 32-case driver regression on GPU4 before submission. For paired runner use --baseline-mode integration --candidate-mode r4_submit with the separately verified R1 binary. Repeat unstable cases, check exact paths, numerical tolerance, workspace and independent input correctness. Only two packaged sources are needed; official headers and drivers unchanged. Student-authored coursework rule applies; research code is not authorization to submit code you did not write. No judge executed, no official R4 score.

Pre-push: both package round-trips match, all 13 inlined kernel bodies and device header identical to R4 tested package. Integration has not been compiled or timed. Main and research/r4 unchanged.
