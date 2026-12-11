# HW4 R10 archived benchmark analysis

Source evidence: `evidence/`; source commit `91817143be96686bd5caae356def34585277e632`. Captures are GPU4 experiments, not official Judge results.

## Coverage and interpretation

- Full keep A02–A32: 31 cases; each has 3 timing trials per side and trace AC. Archived paired-median sums: baseline 255.769 ms, candidate 248.348 ms (-2.90%); do not treat sum of rounded case medians as official aggregate.
- Full balanced A02–A32: 31 cases; 3 trials each and trace AC. Paired-median sums: baseline 253.751 ms, candidate 250.037 ms (-1.46%).
- A01 full-keep stopped after new trace TLE; all three ordinary timing pairs were AC; full-balanced stopped on baseline timing trial 3 after a01 TLE. These are incomplete stages, not full-suite outcomes.
- stability-a01 contains only baseline timing sample and STOP marker; no stability conclusion. stability-a04-on has complete 10-trial repetitions for a04/a07/a14/a17/a20/a27, all AC on both sides.
- Independent set contains 14 distinct cases, 2 candidate modes each (keep and balanced), one timing trial each; 28 comparisons, all AC with trace AC. These are targeted independent checks, not a statistically powered benchmark.
- Focus tuning contains A09–A12 mixed precision, A14/A17/A20 CRT candidates, A27 judge; each result has 5 timing trials and trace AC. Candidate outcomes are fully listed in CSV.
- A1–A8 categories derived from the official case ordering are in `keep_categories_verified.csv`; workload-type groupings in `per_category.csv` are separate. Individual cases remain authoritative in per_case.csv. Raw timing and trace records retain source stage, role, log, status, ms, and dispatch path.
- 10 Nsys reports and 10 NCU reports are archived. The R10 Nsys classifier was corrected offline; eight NCU replay results report WA due to workspace exceeded, distinct from ordinary correctness; see PROFILE.md.

## Outcome highlights

- Keep has 32/32 cases with all 3 ordinary timing pairs AC: case-median sum 249.360 ms vs 256.899 ms baseline; its a01 trace TLE prevents a clean full trace pass. Balanced a01 has only two completed pairs and a third baseline TLE, so no complete 32-case paired total is available.
- In the six-case stability-a04-on run, archived 10-trial medians and AC counts are in per_case.csv; a01 stability remains unavailable.
- Independent targeted trials passed correctness across direct, mixed, strict, wide, and batched cases; single trial timing deltas are exploratory only.

## Files

- `per_case.csv`: archived summary rows, one row per stage/case/candidate.
- `per_category.csv`: grouped stage/category workload summaries.
- `raw_samples.csv`: one row per invocation; `individual_samples.csv` includes each printed individual timing sample and max error.
- `report.md`: this analysis and coverage caveats.

## Acceptance and dispatch

- Focus 22 case/mode groups, 264 invocations, all AC: 14 forced-mode groups hit the expected path, 7 used fallback, plus a27 judge policy. Fast64 a14/a17/a20 falls back to `r8_tma_sw64`; SEG128 a09–a12 falls back to `r9_mixed_kahan`. Do not count fallback as new kernel performance.
- `r10_keep` a01 candidate trace TLE (4.255 ms > 4 ms); `r10_balanced` a01 baseline third timing TLE (6.943 ms > 4 ms); stability a01 baseline first timing TLE (5.189 ms > 4 ms). TLEs preserved; no repeated retry of failed runs. a01 balanced and stability remain incomplete; target 32/32 complete acceptance and <230 ms not met.
- a04/a07/a14/a17/a20/a27 stability each 10 paired timings and both traces AC (132 runs); a01 incomplete. Independent 14 cases x two policies: 112 invocations AC.
- Same R10 binary used in baseline r92_keep and candidate modes; the original starter Makefile hash, sources, binary SHA and all 46 case hashes are in `evidence/provenance/`. Source packaging does not change kernels. Some initial Slurm/NVML setup failed before any measurement; logs preserved.
- Captures are instrumented; NCU replay WA was `workspace exceeded` in 8 logs. Per-command capture return code 0 is not a correctness verdict. No official Judge, main merge, kernel modification, or hidden-score claim.
