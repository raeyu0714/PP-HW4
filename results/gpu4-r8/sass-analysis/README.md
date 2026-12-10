# R8 SASS static analysis (sm_120)

Compared exact selected device kernels for a17 `r8_tma_linear` and `r6_x4` from saved CUDA fatbin SASS and cuobjdump resources. Inputs: evidence SASS gzip/resources and source `gemm_r8.cuh`, `gemm_r6.cuh`. Compiler record: CUDA 13.3.73, arch sm_120. No GPU execution and no source edits.

## Exact specializations
- R8: `r8::tma_tiles<KIND=0,SW=false,S=2,SEG=0>`; linear swizzle, two-stage TMA, integer/CRT. Source dispatch invokes `crt<false,2>`. Not the optional sync/sw64 WA candidate.
- R6: `r6::pipeline<S=2,X4=true,P=0>`; two-stage cp.async staging and X4 LDSM fragment path. Dispatcher invokes `crt<2,true,true,256>` (pipeline P=0).

## Findings
`static_counts.csv` holds counts/resources plus full mnemonic histogram; selected bodies are in the two `.sass.txt` files. R8 linear: 4 `UTMALDG.2D`, 0 `LDGSTS`, 8 `LDSM.16.M88.4`, 16 `IMMA.16832.S8.S8`. R6 X4: 0 `UTMALDG.2D`, 30 `LDGSTS.E.BYPASS.128`, 72 LDSM, 144 IMMA. SASS body count: R8 312, R6 608. Resource records: R8 56 registers/thread and 25,616 B shared; R6 64 registers/thread and 25,600 B shared. Both report stack=0 and local=0.

## Caveats
Counts are static instruction sites per SASS function (include control flow and unrolled loop-body sites), not dynamic per launch/loop or runtime performance. TMA transaction instructions cannot be compared one-for-one with LDGSTS sites or bytes transferred. Sync/barrier presence does not establish runtime correctness or WA; specifically it gives no independent evidence for sync/sw64 candidate correctness. Resource data is compiler reported, not observed occupancy/runtime spills; zero stack/local indicates no such reported storage for these kernels only. The fatbin contains many other specializations; only symbols matching a17 dispatches were counted. No GPU was used; no runtime, correctness, speedup, or WA claim is made.
