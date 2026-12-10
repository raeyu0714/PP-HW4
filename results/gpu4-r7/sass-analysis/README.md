# R7 SASS inspection (sm_120)

Source evidence: `/var/lib/hermes-native/pp-hw4-r7-evidence/sass/hw4a.sass.txt` (SHA-256 `ba7f5c6037e9a1e0345e6f146432cb620b428ce1aabd71fa9d51d798251c806f`); resources: `/var/lib/hermes-native/pp-hw4-r7-evidence/sass/resources.txt` (SHA-256 `77d21f502e95b14136d3554b2ed80c0e319a2a5a2594596a9c18e024a891d2a4`). Disassembly/resource files are existing evidence; this output makes no GPU calls and changes no source.

`selected_functions.raw.sass.txt` is a verbatim extraction of the target function blocks. `sass_instruction_counts.csv` counts static instruction *sites* within each function block, not dynamic executions. It retains mangled names for identity.

## Interpretation and caveats

- Producer/prefetch/control are identified from the R7 source template `engine<PRODUCER,PREFETCH,FP8,P>`: prefetch-only=`<false,true,false,0>`, producer=`<true,false,false,0>`, combined=`<true,true,false,0>`. The R7 source dispatch exposes no separate no-prefetch control specialization here; `<false,true,false,0>` is the R7 prefetch-only path, not a control. The compiled symbol identity is the mangled name in CSV; these count only the distinct emitted specialization in this cubin, not a per-run active path.
- SASS has `LDGSTS` instructions, not a literal `CPASYNC` mnemonic. Preserve this distinction: this report does **not** relabel LDGSTS counts as CPASYNC counts or infer one-to-one PTX-to-SASS mapping. `CPASYNC_literal` reports exact spelling matches only.
- Tensor operation counts are separated by emitted opcode (`IMMA`, `HMMA`, and other `MMA*`). In particular, IMMA is not folded into an assumed MMA mnemonic. LDSM forms and BAR.SYNC are exact SASS mnemonic matches.
- Counts are static per-function-site counts: loops, predicates, branches, and call paths mean they are not dynamic instruction counts or performance data. Compiler unrolling/inlining affect sites.
- Registers/stack/shared/local values are copied from matching ptxas resource records; zero stack/local means no reported allocation in this resource record, not proof of no runtime spills in all situations. The resource file reports per-kernel static resource usage, not occupancy.
- FP8 engine and finish/pack functions are separate kernels/roles; don't sum their counts as if they were one function or one CTA. Mixed128 symbols `<64>` and `<128>` are the two compiled segment specializations.
- This is the provided R7 cubin evidence, not proof every specialization was launched by a tested workload. The TMA gate passed as stated in task context, but no live GPU profile is available; no dynamic behavior or speed claim is made.
