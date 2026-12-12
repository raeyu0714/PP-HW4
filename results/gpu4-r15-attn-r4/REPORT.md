# GEMM R15 and Attention R4 analysis report

## Outcome

Analyzed the single-allocation `--arch --suite both --trials 2` evidence in `pp-r15-attn-r4-evidence`. Timings and trace runs were audited separately. Independent parsing of each timing log found **240 successful timing samples over all 60 cases** (32 GEMM `a` cases; 28 attention `b` cases). The candidate category totals, formed by summing per-case two-trial medians, are:

| Category | Pair | Cases | Timing rows | Baseline sum (ms) | Candidate sum (ms) | Change |
|---|---|---:|---:|---:|---:|---:|
| GEMM (`a`) | `r13_keep` → `r15_keep` | 32 | 128 | 201.0360 | 192.0225 | −4.48% |
| Attention (`b`) | `r3` → `r4` | 28 | 112 | 41.3205 | 39.4975 | −4.41% |

These are sums of per-case medians, **not** a single full-suite timing or an official score formula. The logged aggregate thresholds are not met: GEMM candidate sum is above 150 ms, and attention candidate sum is above 30 ms.

## Independent acceptance checks

- **A1 — timing coverage:** Parsed individual run logs, not just the supplied rollup: 240 timing rows = 60 cases × 2 modes × 2 trials. Each category's row count (128/112) reconciles to 32/28 cases.
- **A2 — AC and raw sample integrity:** Every timing row has exit 0 and `AC`; independently extracted case/mode/trial/status/exit/time agrees with the supplied `samples.csv` ledger. The individual unaggregated rows are in `raw_individual_samples.csv`.
- **A3 — per-case/category totals:** Recomputed each two-trial median, then independently summed those 60 medians into `category_totals.csv`. The resulting totals agree with the runner's emitted sums.
- **A4 — trace coverage, kept separate:** Found 12 trace logs for 12 unique cases; all trace `RESULT`s are matching-case `AC`. Trace timings are retained only in `trace_audit.csv`, never counted as ordinary timing samples.
- **A5 — intended trace routes:** The 4 attention traces all report `r4_bulk`; GEMM traces resolve to `r15_mixed` for a09/a10/a11/a12, `r15_compact` for a14/a17/a20, and `r14_skinny16` for a22. These match the dispatch allowlist, including the a22 exception.
- **A6 — numeric correctness/workspace:** Re-read each individual timing and trace log. Every maximum error is within its case's logged tolerance; every reported workspace is within the logged limit. Trace workspace/error are audited separately from timing rows.
- **A7 — same binaries/provenance:** The run manifest hashes for `hw4a` and `hw4b` match the provenance build hash ledger (respectively `3530ba522dfefb87f16ac5c77f9167e6c577734d35e0c02c5027e317fa514d4b` and `677b8c699e8ab7d38d6b7d6d4f9a0addb9cf32330ecc10973f83549efa0f09f6`).
- **A8 — full case reconciliation:** The 60 unique timing case IDs cover exactly `a01–a32` and `b01–b28`; category totals derive from those unique per-case medians, not trial-row sums. Trace suite remains a distinct 12-case subset.

## Reproducibility and files

Evidence source: `evidence/` (logs, supplied rollups, and provenance). No GPU work, judge invocation, or repository/source edits were performed. Build and suite exit markers in provenance are 0.

Analysis deliverables:

- `REPORT.md` — this report.
- `raw_individual_samples.csv` — 240 invocation-level timing rows reparsed from the per-run logs, with category, case, mode, trial, verdict, timing, max error, limit/workspace, and source log.
- `per_case_timing.csv` — per-case medians, ratio, MAD, and timing row count.
- `category_totals.csv` — independent sums of per-case medians and category coverage.
- `trace_audit.csv` — independent trace-only path, AC, error, timing, and workspace extraction.
- `trace_reconciliation.json` — trace counts/routes summary; explicitly states trace timings are excluded from timing totals.
- `analyze.py` — reproducible analysis script.

No blocking evidence issue found. The emitted exit markers are 0; aggregate target thresholds remain unmet as noted above.

`internal_timing_samples.csv` contains the driver’s individual run samples from ordinary and trace logs; trace samples are not used in ordinary totals. No official Judge was submitted.
