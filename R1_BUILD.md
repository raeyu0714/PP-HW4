# R1 experimental build

r1: direct register FP16/BF16 warp fragment assembly and epilogue, removing shared staging. r1_old_batch: old batch policy control. FP32 and non-batched shapes retain default judge. HW4-b device API sharing remains a separate task.

Default judge remains unchanged. Research candidate, not GPU validated or an authorized course submission.

Run `python3 scripts/package_hw4a.py --out submission/hw4a --check`, package into a separate course build copy, compile with official CUDA flags. Use scripts/next_round.py with --baseline-mode judge --candidate-mode r1, source SHAs, executable paths, --case-dir and --out. Actual new kernel regex: `batched_direct`. If the candidate is rejected, trace shows original judge path: do not count it as a new-kernel improvement. Independently validate strides, layouts and numerical accuracy before promotion.
