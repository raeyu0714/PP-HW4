# R10 profiling evidence analysis

## Scope and evidence
Offline analysis of `evidence/`. No GPU work, source edits, or repository edits were performed. The matrix contains five cases (`a09`, `a11`, `a14`, `a17`, `a20`) in `r10_keep` and `r92_keep` configurations. `metrics.csv` preserves literal NCU kernel names, report files, per-row units, exit status, and corrected R10 NSYS scoped-gap fields.

NCU produced one data row and a `.ncu-repz` report per case/configuration (10/10); each capture log's profiler command exited 0. Captured kernel names were read from NCU CSV, not inferred from requested configuration. R10 captures show `mixed_pipe<64, 0>` on a09/a11 and `crt_pipe` on a14/a17/a20. R92 captures show `mixed_tma<64, 1>` on a09/a11 and `tma_tiles<0, 1, 2, 0>` on a14/a17/a20. Thus capture identity is case/config dependent.

## Metric definitions
- NCU `gpu__time_duration.avg`: **ms**, captured kernel launch duration under instrumented replay, not ordinary end-to-end time. `sm__warps_active.avg.pct_of_peak_sustained_active`: **% of peak sustained active warps**, a kernel-level occupancy/utilization proxy, not whole-program efficiency. Registers: `launch__registers_per_thread` (**register/thread**). Static shared memory: `launch__shared_mem_per_block_static` (**Kbyte/block**, as emitted). DRAM: `dram__bytes.avg.per_second` (**Gbyte/s**) and `gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed` (**% of peak sustained elapsed**).
- NSYS gap is the corrected `gpu_gap_ns` from `nsys/profile/<case>/r10_keep/nsys/r10-analysis/call_summary.csv`, summed over call ordinals. It is the linked GPU activity span less the union of recorded kernels and copies, and is **not whole-run/device idle**. The CSV also records summed active union/span and call count. No warmup-versus-timed ordinal identity is inferred.
- NSYS offers no whole-program SM utilization or achieved occupancy here. NCU metrics are diagnostic for the captured kernel, not the complete pipeline. DRAM byte-rate is not a throughput percentage; shared-memory footprint is not shared wavefront utilization.

## Findings and caveats
The R10 NCU capture logs contain instrumented replay validation results: `a09` is AC in both profiles; `a11`, `a14`, `a17`, and `a20` are WA in both. The profiler process and report succeeded even where the *instrumented replay's* validator returned WA. These are separate facts: WA is not NCU capture failure, and profiler success is not correctness acceptance. Do not attribute replay WA to ordinary correctness or infer its cause from profiler metrics; all eight WA result lines explicitly report `reason="workspace exceeded"`; ordinary uninstrumented traces and timing are separate.

For a09, captured R10 kernel duration is 18.215 ms versus R92 20.127 ms. Replay instrumentation can perturb measures; all ten rows are retained in the CSV. NSYS has four linked call ordinals per case; gaps vary per call. Kernel sums may overlap. The scoped gaps do not establish device idle outside those linked spans.

## Output
`metrics_complete.csv` contains 10 rows (5 cases × 2 configurations): actual captured kernel, launch geometry, duration, active-warps percentage, registers, static, dynamic and total shared memory, tensor-pipe active cycles, DRAM rates, ordinary status, NCU exit/report, and scoped NSYS gap/active/span totals.

`metrics_complete.csv` adds tensor pipe cycles active (% peak sustained active), dynamic and total shared memory (Kbyte/block); units are the NCU CSV units.
