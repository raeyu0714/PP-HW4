# Frozen R1 detailed GPU4 profile

Source: integration/r1 official Judge 32/32 AC, 593.36 ms (be92737; source package 8a8da77). No submission source or dispatcher modifications. Diagnostic builds only, not judge submissions.

## Run

On the login node, use a user-owned course directory containing the official driver and headers. Load CUDA 13.3 and verify nsys/ncu availability. Hold the usual local benchmark lock; no parallel GPU tests. Set COURSE to your existing official starter copy (example below). Build/out directories must be fresh.

```bash
cd ~/PP-HW4-r1-integration
git fetch origin
git checkout --detach origin/integration/r1
module load cuda/13.3

COURSE="$HOME/hw4-r1-exp" # adjust to actual official starter/build copy
BUILD="$HOME/hw4-r1-profile-$(date +%Y%m%d_%H%M%S)"
OUT="$PWD/results/gpu4-r1-detailed-profile"

python3 scripts/build_r1_profile.py --self-test
python3 scripts/profile_r1.py --self-test
python3 scripts/r1_timeline_sqlite.py --self-test
python3 scripts/build_r1_profile.py --course-dir "$COURSE" --out "$BUILD"
python3 scripts/profile_r1.py --build "$BUILD" --case-dir "$COURSE/testcases" --out "$OUT"
```

The build generator verifies the exact official package SHA-256 before generating separate release, NVTX timeline and phase sources in BUILD. The release is compiled with the same flags as Judge. Do not commit copied official driver/header files or generated binaries. If a diagnostic build fails, keep its build log and use available builds; release-only timing and NCU remain usable. The runner checks binary hashes; no silently substituted binary.

Default cases: a02,a03,a05,a08,a09,a11,a14,a17,a20,a22,a28,a32. For a quota-limited run use --cases a14 a17 a20, or --only timing/nsys/ncu/phase, and a fresh output directory for each part; move/merge only result artifacts afterwards (preserve provenance). Each case has 3 normal runs (a03 has 5) and one separate trace. Nsys, NCU and phase each have at most one retry; allocation limit 5 min, profiler timeout 240 s. NCU and Nsys never run together. GPU4 is pinned via --node (default gpu4); respect the cluster quota. Do not repeatedly retry a quota denial; stop and preserve partial coverage.

## Output and analysis

- timing.csv, timing_summary.csv: uninstrumented release timings, per-trial statuses, actual dispatch, min/median/max vs judge; preserve TLE.
- call_summary.csv, kernel_summary.csv: successful NVTX/Nsys per-call linked summaries, individual call ordinal; raw per-case cpu_api_timeline.csv and gpu_timeline.csv contain timestamps and correlation IDs.
- ncu_summary.csv: real GEMM kernel, targeted regex and raw metrics (NCU uses release binary; replay can alter timing/workspace verdict).
- phase_summary.csv: clock64 cycle samples for native128, rectangular_tiles, compact_warp8, simt_fp32, simt_kernel and batched_direct; V3 ptx_tiles uses existing KERNEL_PROFILE. No phase samples from packing kernels; Nsys measures them separately.
- status.json: each attempt, failures and diagnostic verdict; per-case .nsys-rep, .sqlite, .ncu-rep, logs and tool exports retained. build.json is in provenance; copy build logs and compiler version (not source or official files) into results.

NVTX labels bracket the host pp_gemm call only. GPU kernels can run after host return. CUDA runtime correlation IDs link candidate GPU work and exclude unrelated reference/generator/checker. GPU activity union and internal gaps are distinct from device-wide idle. CPU allocation/copy/sync/launch times can overlap GPU activity: do not add them to GPU kernel sums. Missing SQLite schema/correlation data is a failed analysis, not a substitute by whole-process totals. Call ordinals are not automatically assumed warmup or timed calls. The diagnostic build can perturb timing.

Phase sampling uses thread 0 in first/middle/last CTA (legacy V3 one sample). Cycles include instruction issue, dependency and waiting, loop/control and instrumentation. Stage is load/issue, not necessarily completed transfer. Tensor fragment and MMA groups are sampled separately where possible; SIMT load+FMA is a combined phase. Most epilogues are combined, INT8 has reconstruction vs finish marks. These values are not additive wall time; compare with NCU stall data. Do not use phase or NVTX binaries for performance claims or submission.

## REPORT.md to prepare after measurement

For each case: actual dispatch, normal runtime min/median/max, candidate-only packing/compute/reduction, API allocation/copy/sync and launch gaps, NCU issue/eligible/occupancy/register/spill/stall/pipe/memory metrics, phase samples and supported bottleneck inference. For a08 inspect repeated pack count and guard-rejected pass; a03 contrast 7.414 ms Judge vs 5 ordinary trials; a14/a17/a20 compare INT8 stream issue and stage/fragment/MMA/reconstruction; a22 effective 2MNK/time. Record any missing captures, clock/NVML failure, unlinked events, and instrumentation-induced workspace failures. Do not alter CUDA optimizations, run judge or merge main.

Commit only results and analysis under results/gpu4-r1-detailed-profile to integration/r1, then stop.