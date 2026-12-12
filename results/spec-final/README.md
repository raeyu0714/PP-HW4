# HW4 final report measurement evidence — partial

Source commit: `619f3499e6136c0cb171d24949800f928d7a2dd9`, corrected production base `a73f549`. GPU4 RTX 5090, CUDA toolkit 13.3. No official Judge or production kernel modifications. Each srun is separately allocated; ordinary timing excludes trace and profiler replays.

## Coverage and actual results
- `nvidia/public_samples.csv` and `public_trace.csv`: 60/60 each AC (32 GEMM, 28 attention); `category_totals.csv` covers A1–A8 and B1–B6. One driver invocation per case with three internal timed runs; median sums GEMM 137.705 ms, attention 29.448 ms, not Judge scores or same-allocation paired results.
- `nvidia/roofline.csv` and `roofline.png`: logical bytes and useful operations, not hardware utilization; illustrative ceiling depends on route and assumptions.
- `sweeps-fix/sweep_summary.csv`, tolerance/skinny plots and raw logs: 10 tolerance and 9 skinny cases, all AC; actual driver descriptors verified. Original failed case-format run is retained under `nvidia/`.
- `nvidia/profiles/nvidia/`: nine NCU compressed reports, nine Nsys reports plus logs and exported metrics. NCU imports originally failed because output ended `.ncu-repz`; `ncu_metrics_recovered.csv` are successful offline imports. Profiler-replay times are not ordinary times.
- `nvidia/history_samples.csv`: three modes on eight shapes, 24/24 AC on same corrected binary; actual per-mode dispatch was not traced, so cannot prove historical implementation identity or rule out fallback. Historical experiments and limitations are in `HISTORICAL_SECTION_6.md`.
- `phase-fix2/raw/phases/b21.log`: instrumentation AC, `bad_clock=0`; warp-leader elapsed-cycle attribution, not wall-clock stage timing. b13 underflow remained invalid after two corrections: `bad_clock=16842752`, and its phase ratio is NOT valid despite runner exit 0. `phase-fix2/attention_phase_cycles.csv` contains the invalid b13 row: **do not use that row**. Earlier failed diagnostic retained under `nvidia/` and `phase-fix/`. Instrumentation includes warm-up and can perturb results.

## Missing or qualified requirements
1. b13 large-attention QK/PV/other phase attribution is invalid due to clock-delta anomalies. Nsys traces are available but do not replace the required valid breakdown.
2. No optimized or generic HW4 HIP source implementation was found in accessible local and course locations. AMD two-per-category timings, cross-GPU and AMD-specific optimization comparison, and rocprofv3 captures are missing; not fabricated.
3. Official Section 6 requires at least two rounds linking implemented work, measured profiling bottleneck, change, and measured outcome. The historical account identifies multiple rounds and one separately attributed Stage 4 profile; per-round profiler-based bottleneck attribution is incomplete. Do not claim Section 6 complete.
4. History runs use same corrected binary and requested mode; actual mode dispatch was not traced. No causal claim from them alone.
5. GPU4 lacked matplotlib; PNGs were generated later from saved CSV with local matplotlib, not on GPU4. The retained plot_note and `issues.json` are original run outputs, not the current coverage summary.
6. Profiler and phase instrumentation are diagnostics; captures may alter time, dispatch or workspace. Source identity is recorded in manifests. Course starter files, binaries and generated diagnostic sources are excluded; their hashes and output data are retained.

`benchmark-scripts/` contains the locally fixed diagnostic scripts; repository changes are confined to benchmark scripts and tests. The follow-up script now rejects nonzero `bad_clock`, but the retained fix2 run predates that validation and exited 0 incorrectly.
