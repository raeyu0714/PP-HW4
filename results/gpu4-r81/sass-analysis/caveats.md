# R81 SASS analysis caveats

- Evidence is the supplied `sm_120` cubin SASS dump and its `cuobjdump --dump-resource-usage`-style `resources.txt`; analysis did not run on a GPU.
- The kernel symbols are mangled template specializations of `tma_tiles<KIND,SW,S,SEG>`. The mode-to-symbol mapping is static dispatch in `gemm_r8.cuh:203-210`: `r8_tma_linear -> crt<false,2>`, `r81_sync_linear -> crt<false,1>`, `r8_tma_sync -> crt<true,1>`, `r8_tma_sw64 -> crt<true,2>`. The associated `crt` path instantiates `tma_tiles<0,SW,S>` (see `gemm_r8.cuh:44-45, 157-159`). Thus all four have `KIND=0` and `SEG=0`.
- Register counts are compiler-reported registers per thread; STACK/LOCAL and SHARED are reported bytes for the kernel resource record. All four report `STACK:0` and `LOCAL:0`, so there is no compiler-reported local-memory spill allocation in this binary. In the corresponding function spans, no `LDL`, `STL`, `LD.LOCAL`, or `ST.LOCAL` instruction was found. This is static binary evidence, not runtime spill counters or proof about another build/configuration.
- `SHARED` is allocated shared memory, not spill storage. Values differ with S (single stage 13,320 bytes; double stage 25,616 bytes) for both SW modes.
- SASS line numbers in CSV and excerpts are 1-based positions in the uncompressed dump; resource lines are 1-based positions in `resources.txt`.
- Excerpts are deliberately selective: setup, TMA, IMMA, synchronization and output-store sites, not full disassembly. TMA load mnemonics are `UTMALDG.2D`; output stores use global `STG.E desc[...]`, not local stack stores.
- No GPU execution, timing, occupancy measurement, source modification, or rebuild was performed.
