# R1 experimental build

New mode `r1`: 128x64 native tensor tile. `r1_async64`: existing async tile control. Default judge remains unchanged. These are research candidates, not GPU-validated code or an authorized course submission.

Generate two-file sources with `python3 scripts/package_hw4a.py --out submission/hw4a --check`, then package into your separate course build copy. Compile with CUDA 13.3 and official flags. Use scripts/next_round.py with --baseline-mode judge --candidate-mode r1 and separate binary paths/source SHAs; identical binary permitted for different modes. Include --case-dir and --out. Profile actual kernel native128. If candidate is rejected, trace will show judge backend; do not count that as R1 improvement. Run independent shapes and layouts before promotion.
