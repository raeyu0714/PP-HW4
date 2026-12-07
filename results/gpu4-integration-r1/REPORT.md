# GPU4 R1 integration test

Source `8a8da77959d36420bafc36c6eb4bc2f61d580eb9`; frozen baseline `8d0333d071a7dd0436aace40a19d5d1f18fb444c`. GPU4, CUDA 13.3. See build.sha256, pair provenance and raw logs. Package check and integration runner self-test passed. No source/kernel changes.

## Verdict and limitations

- Screen: 32/32 paired AC. Repeats: 96/96 candidate AC; baseline a18 trial 1 TLE 47.732 ms / 43 ms, 95/96 paired AC. Preserve the TLE; runner exits 1.
- `integration_safe` a18 one paired trial AC: baseline 24.165 ms, safe 23.872 ms, both v4_fused_int7. This is not a replacement for the TLE or a full safe-mode run.
- Independent input suite: seven fresh shape/layout/distribution cases all AC on candidate and baseline using the official driver reference; this is independent input coverage, not an independently implemented CPU oracle. `ind-native` falls back to v3_ptx_async.
- Formal judge NOT run: full repeat paired-AC gate failed, independent CPU-oracle verification not established, and authoritative authorship/assistance rules unavailable. This report does not determine course compliance.
- Max candidate error among repeats 2.531e-4 (a04); max workspace 1088 MiB (a14/a17). Errors across dtypes/tolerances are not directly comparable.
- GPU clock stability is unverified when NVML is unavailable. These are isolated driver results, not official judge or scoreboard results.

## Category timing

Each total is the sum of four separate per-case medians of three trials, not a single complete-suite run. Baseline A5 includes one TLE and its median hides that event; A5 and overall speedups are therefore qualified.
- A1: 13.170 → 10.438 ms; speedup 1.262×; all paired AC=True.
- A2: 48.911 → 47.227 ms; speedup 1.036×; all paired AC=True.
- A3: 94.551 → 78.555 ms; speedup 1.204×; all paired AC=True.
- A4: 235.334 → 198.852 ms; speedup 1.183×; all paired AC=True.
- A5: 323.851 → 243.132 ms; speedup 1.332×; all paired AC=False.
- A6: 17.297 → 10.975 ms; speedup 1.576×; all paired AC=True.
- A7: 3.716 → 3.658 ms; speedup 1.016×; all paired AC=True.
- A8: 0.754 → 0.455 ms; speedup 1.657×; all paired AC=True.
- All 32 median sums: 737.584 → 593.292 ms, 1.243× (qualified as above).

## Focus cases

- a03: baseline [3.771, 3.758, 3.772] ms; integration [3.176, 3.168, 3.174] ms; medians 3.771 → 3.174 ms; max error 2.94e-05; peak workspace 128.0 MiB; dispatch r1_native128.
- a14: baseline [201.369, 183.597, 183.993] ms; integration [148.268, 148.341, 148.114] ms; medians 183.993 → 148.268 ms; max error 6.24e-17; peak workspace 1088.0 MiB; dispatch r1_int_stream_p8.
- a17: baseline [184.286, 184.163, 186.924] ms; integration [148.413, 148.19, 169.782] ms; medians 184.286 → 148.413 ms; max error 5.94e-17; peak workspace 1088.0 MiB; dispatch r1_int_stream_p8.
- a20: baseline [89.83, 91.69, 90.204] ms; integration [59.791, 60.405, 61.072] ms; medians 90.204 → 60.405 ms; max error 6.86e-16; peak workspace 832.0 MiB; dispatch r1_int_stream_p7.

## Files

`screen/`, `repeat/`, `safe-a18/` and `independent/` contain original pair logs, JSON and summaries. `trials.csv` preserves per-trial status, error, workspace and actual dispatch. `independent-cases/` and `extra.py` reproduce additional inputs. `build.log` and `build.sha256` document the compiled artifact. No official judge log exists.

## Formal judge

Explicitly requested after this report: formal hw4a-judge compiled the unchanged 8a8da77 package and accepted 32/32, exit 0. Output: `Scoreboard: updated {32 749.07} --> {32 593.36}`. Source and binary hashes were checked before submission. The scoreboard output does not label tuple fields; see `judge-r1.log` and `judge-cases.csv`. Earlier gate limitations and authorship uncertainty remain as documented above.
