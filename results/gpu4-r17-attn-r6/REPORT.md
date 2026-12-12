# R17 GEMM / R6 attention paired run analysis

## Scope and evidence

- One paired GPU allocation; `--r17 --suite both --trials 2`; source checkout HEAD `d913e8a78db1b2e8302b5ef59d9777cd9b2b6223`.
- Evidence: `evidence/all` and `evidence/provenance`.
- Build and suite exit files both contain `0`. The compilation log has only unused-variable warnings.
- Timing and diagnostic traces are treated as separate datasets. `raw_samples.csv` includes only the 240 timed sample records; `trace_checks.csv` independently parses the 20 trace invocations.

## Independently reconciled timing

Each of the 60 cases has four timing records: base trials 1/2 and candidate trials 1/2. Every record has process exit 0 and `AC`; each mode has exactly two samples. Recomputed per-case medians match all 60 rows in the supplied `summary.csv`. Totals below sum the per-case medians (matching the runner's method), rather than summing all individual timed runs.

| Category | Cases | Timed samples | Base sum (ms) | Candidate sum (ms) | Change |
|---|---:|---:|---:|---:|---:|
| GEMM | 32 | 128 | 169.2325 | 159.6010 | -5.69% |
| Attention | 28 | 112 | 38.7855 | 40.3250 | +3.97% |
| **Total** | **60** | **240** | **208.0180** | **199.9260** | **-3.89%** |

Attention category is b01–b28 (`r5`→`r6`); GEMM category is a01–a32 (`r16_keep`→`r17_keep`). Detailed per-case trial values and median/MAD are in `case_summary.csv`; exact individual rows and source log names are in `raw_samples.csv`. `category_totals.csv` also includes the geometric mean of per-case candidate/base ratios.

## Trace / correctness / resource checks (separate from timing)

Parsed 20/20 expected trace logs. Every trace has exactly one `RESULT` for its expected case with `status=AC`, and the set of observed dispatch paths exactly matches the expected path for that case. No trace invocation is counted as a timed sample. Max numeric error and reported workspace per trace are in `trace_checks.csv`; each trace reports workspace under the stated category limits (GEMM 4096 MiB, attention 1024 MiB). The trace run’s `time_ms` is diagnostic metadata only and is not included in timing totals.

## Provenance qualification

The tested source commit is `d913e8a78db1b2e8302b5ef59d9777cd9b2b6223`. A clean `git archive` of that commit was repackaged using `scripts/package_hw4a.py --with-attn` and independently verified with `--check`. SHA-256 of all three regenerated packaged source files matches the build manifest: `gemm.cu` `1478423c9abdacd7ff7d2938f2ad96c63d87c3898256281f9ada973e086ef02c`, `gemm_device.cuh` `68bc1b173ff6cdc1579f7138d930f191b003e680d46d7d51ffa82c684ece5edb`, and `attn.cu` `ef370528b116de2e5119499428c8d2644ea26f080586708bf5d3de524cf05704`. The repository's modular `gemm.cu` has a different hash because packaging incorporates source; direct comparison of that file to the generated submission is invalid. The two executable hashes are recorded in the manifest. No official Judge was submitted.

## Deliverables

- `REPORT.md` — findings, count/totals reconciliation, trace separation, provenance caveat.
- `case_summary.csv` — per-case paired trials, medians, ratios, MAD.
- `category_totals.csv` — category count and median-sum reconciliation.
- `raw_samples.csv` — all 240 individual timing rows, annotated category.
- `trace_checks.csv` — separate 20-row trace/AC/path/error/workspace table.
- `analyze.py` — deterministic reconciliation and assertions.
