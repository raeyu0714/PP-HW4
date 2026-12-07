# R1 experimental build

r1: guarded FP64-storage mixed3 segmented; r1_preconvert: FP64-to-FP32 one-time conversion then 64x64 SIMT; r1_simt128: larger FP32 tile.

Default judge remains unchanged. Research candidate, not GPU validated or an authorized course submission. 

Run `python3 scripts/package_hw4a.py --out submission/hw4a --check`, package into a separate course build copy, compile with official CUDA flags. Use scripts/next_round.py with --baseline-mode judge --candidate-mode r1, source SHAs, executable paths, --case-dir and --out. Actual new kernel regex: `rectangular_tiles|simt_fp32|convert64`. If the candidate is rejected, trace shows original judge path: do not count it as a new-kernel improvement. Independently validate varied shapes, layout, precision and error before promotion.
