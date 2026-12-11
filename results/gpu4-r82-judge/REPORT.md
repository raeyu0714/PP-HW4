# R8.2 keep — official Judge attempt

- Source: `b9c6542f780ff1ed17a43a080b8096266948b258`. Independent submission copy changed only the unset-mode default from `r4_submit` to `r82_keep`; exact submitted source SHA-256 is in `source.sha256`. No kernel algorithm was modified.
- Judge recompiled with CUDA 13.3 and exited 0, but **31/32 accepted**: a07 TLE, **19.121 ms > 7.4 ms**. Exit 0 is not an all-AC verdict.
- Exact scoreboard: `Scoreboard: not updating {32 394.62} -x-> {31 272.09}`. Existing 32/32 394.62 entry remains.
- `judge.log` is the complete saved judge output; `judge-cases.csv` is parsed from its 32 unique case rows; `judge-start.txt` / `judge-end.txt` capture timestamps and `judge.exit` the process exit. Previous local R8.2 paired benchmark evidence is in `../gpu4-r82/`.
