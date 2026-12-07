# R1 experimental build

r1: native low-precision split-K with target 340 CTAs; r1_split8: target 680 CTAs; double workspace and final epilogue.

Default judge remains unchanged. Research candidate, not GPU validated or an authorized course submission.

Run `python3 scripts/package_hw4a.py --out submission/hw4a --check`, package into a separate course build copy, compile with official CUDA flags. Use scripts/next_round.py with --baseline-mode judge --candidate-mode r1, source SHAs, executable paths, --case-dir and --out. Actual new kernel regex: `split_native|split_reduce_kernel`. If the candidate is rejected, trace shows original judge path: do not count it as a new-kernel improvement. Independently validate varied shapes, layout, precision and error before promotion.
