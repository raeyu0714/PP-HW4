# R1 experimental build

r1: narrow FP64 SIMT 64x16 / 64x32; r1_skinny32: 32x16 control.

Default judge remains unchanged. Research candidate, not GPU validated or an authorized course submission.

Run `python3 scripts/package_hw4a.py --out submission/hw4a --check`, package into a separate course build copy, compile with official CUDA flags. Use scripts/next_round.py with --baseline-mode judge --candidate-mode r1, source SHAs, executable paths, --case-dir and --out. Actual new kernel regex: `simt_kernel`. If the candidate is rejected, trace shows original judge path: do not count it as a new-kernel improvement. Independently validate varied shapes, layout, precision and error before promotion.
