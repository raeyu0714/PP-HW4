# R11 evidence analysis

Source: `evidence/`. Source commit `a10eac5fd2b031a0a5d860318d73322de01359cc`. Generated data are parsed from captured logs and index manifests; no benchmark was rerun.

## Method and scope

- Full paired timing samples: a01–a03 use trials 1–2 from `full`; a04–a16 from `full-two-a04-on`; a17–a32 from `full-batch-a17-on`. Only paired trial numbers 1 and 2 are included, respecting the two-trial cap.
- a03 trial 3 is excluded: only the base timing completed; candidate log records cancellation. No missing value is imputed.
- Full paired metrics use the median of the selected per-run `RESULT time_ms` values for each role; candidate/base is ratio of those medians. CSV retains exact raw time strings and errors.
- Focus results include all indexed timing samples (five paired runs per case/category); those runs preceded the user’s revised maximum of two paired trials. No new runs exceed the revised limit.
- Trace availability is assessed by indexed trace logs and file presence, separately from timing completeness.

## Coverage and validation

- Full cases with paired timing samples: 32; expected set a01–a32 except any missing rows is verified by `full_case.csv`.
- Full timing raw samples: 128; paired full trials: 64.
- Focus case/category groups: 13; distinct focus cases: 7 (a09, a10, a11, a12, a14, a17, a20); raw timing samples: 130.
- Focus categories: r11_crt, r11_lazy, r11_leader, r11_mixed.
- All parsed timing RESULT rows were captured in `raw_samples.csv`; non-RESULT indexed timing logs: none.
- Trace gap: full a03 has no base or candidate trace log; its expected trace pair is absent (neither trace indexed nor captured). The recorded a03 trial-3 candidate timing also failed to complete.

## Full paired measurements

| Case | Paired n | Base median ms | Candidate median ms | Candidate/base | AC base/new | Trace |
|---|---:|---:|---:|---:|---:|---|
| a01 | 2 | 2.075 | 1.038 | 0.500240963855 | 2/2 | present |
| a02 | 2 | 5.87 | 5.855 | 0.997444633731 | 2/2 | present |
| a03 | 2 | 3.385 | 2.921 | 0.862924667651 | 2/2 | absent |
| a04 | 2 | 0.298 | 0.3 | 1.0067114094 | 2/2 | present |
| a05 | 2 | 7.1845 | 7.145 | 0.994502053031 | 2/2 | present |
| a06 | 2 | 9.9445 | 9.921 | 0.99763688471 | 2/2 | present |
| a07 | 2 | 1.0145 | 1.014 | 0.999507146378 | 2/2 | present |
| a08 | 2 | 8.092 | 8.041 | 0.993697478992 | 2/2 | present |
| a09 | 2 | 20.964 | 20.7235 | 0.988527952681 | 2/2 | present |
| a10 | 2 | 12.127 | 12.065 | 0.994887441247 | 2/2 | present |
| a11 | 2 | 21.27 | 21.3595 | 1.00420780442 | 2/2 | present |
| a12 | 2 | 9.59 | 9.362 | 0.976225234619 | 2/2 | present |
| a13 | 2 | 6.0515 | 6.078 | 1.00437907957 | 2/2 | present |
| a14 | 2 | 40.9695 | 39.4295 | 0.962411061888 | 2/2 | present |
| a15 | 2 | 12.937 | 12.7885 | 0.988521295509 | 2/2 | present |
| a16 | 2 | 1.1785 | 1.1695 | 0.992363173526 | 2/2 | present |
| a17 | 2 | 40.384 | 38.8655 | 0.962398474643 | 2/2 | present |
| a18 | 2 | 6.4245 | 6.4195 | 0.999221729317 | 2/2 | present |
| a19 | 2 | 6.057 | 6.047 | 0.998349017666 | 2/2 | present |
| a20 | 2 | 20.4055 | 19.639 | 0.962436597976 | 2/2 | present |
| a21 | 2 | 0.972 | 0.971 | 0.998971193416 | 2/2 | present |
| a22 | 2 | 6.128 | 6.161 | 1.00538511749 | 2/2 | present |
| a23 | 2 | 0.9675 | 0.966 | 0.998449612403 | 2/2 | present |
| a24 | 2 | 2.5965 | 2.5985 | 1.00077026767 | 2/2 | present |
| a25 | 2 | 0.008 | 0.0085 | 1.0625 | 2/2 | present |
| a26 | 2 | 1.3655 | 1.369 | 1.00256316368 | 2/2 | present |
| a27 | 2 | 1.751 | 1.7165 | 0.980296973158 | 2/2 | present |
| a28 | 2 | 0.0515 | 0.0515 | 1 | 2/2 | present |
| a29 | 2 | 0.0845 | 0.0865 | 1.02366863905 | 2/2 | present |
| a30 | 2 | 0.07 | 0.071 | 1.01428571429 | 2/2 | present |
| a31 | 2 | 0.12 | 0.119 | 0.991666666667 | 2/2 | present |
| a32 | 2 | 0.153 | 0.1535 | 1.00326797386 | 2/2 | present |

## Focus categories

Counts and the detailed per-group measurements are in `focus_case_category.csv`; the complete per-index timing samples, including statuses and errors, are in `raw_samples.csv`.

## Acceptance and aggregate

32 cases × first two ordinary paired trials all AC, sum of per-case median times **250.4895 ms baseline → 244.4535 ms candidate** (2.4097% lower). These are descriptive sums, not official Judge scores. a03 trace pair absent because user interrupted the old runner to enforce two trials; do not claim full trace coverage. a01/a02 old third pairs and a03 third baseline were run before that instruction; preserved, excluded from two-trial aggregate. Focus 13 groups all timing and trace AC, expected candidate paths confirmed. Same R11 binary compares r10_keep and r11_keep. No Judge, main merge, kernel edits, or new >2 trial runs. Original runner was adapted for 5-minute allocation and fail-closed behavior; scripts/logs retained.
