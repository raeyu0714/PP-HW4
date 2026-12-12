# PP-HW4 — attention R8 and GEMM R19

[Issue #1](https://github.com/raeyu0714/PP-HW4/issues/1) tracks the R8 judge rejection. The original 29.2870 ms was a local result. The [source fix and verification plan](R19_R8.md) await GPU4 and official confirmation. Run `python3 scripts/test_attn_rules.py` for the local packaging regression check.

With COURSE set to a disposable starter tree and the CUDA module loaded, run `bash scripts/run_r19_gpu4.sh`. Earlier branch notes follow.

# PP-HW4 — GEMM R18 and attention R7

See [R18_R7.md](R18_R7.md) for the new defaults, CPU checks and GPU4 commands. Run `scripts/paired_gpu4.py OUT --r18 --suite both --trials 4` against R17 and R5. Earlier branch notes follow.

# PP-HW4 — GEMM R17 and attention R6

See [R17_R6.md](R17_R6.md) for the experimental defaults, error checks and GPU4 commands. Run `scripts/paired_gpu4.py --r17 --suite both` against R16 and R5. Earlier branch notes follow.

# PP-HW4 — GEMM R16 and attention R5

See [R16_R5.md](R16_R5.md) for the experimental defaults, the measured R15/R4 baseline and GPU4 commands. Use `scripts/paired_gpu4.py --next --suite both` to compare. Earlier branch notes follow.

# PP-HW4 — GEMM R15 and attention R4

See [ARCHITECTURE.md](ARCHITECTURE.md) for the new experimental defaults and paired GPU4 run. Compare against R13 and R3 with `scripts/paired_gpu4.py --arch --suite both`. The sections below describe earlier branches.

# PP-HW4 — GEMM R14 and Attention R3

See [GEMM_R14.md](GEMM_R14.md) for the experimental HW4-a default, the R13 comparison and GPU4 commands. HW4-b retains [Attention R3](ATTENTION_R3.md). Earlier branch notes follow.

# PP-HW4 — Attention R3

See [ATTENTION_R3.md](ATTENTION_R3.md) for the attention candidate, latest paired evidence, and GPU4 test commands. The default GEMM policy remains R13. Earlier versions are documented below.

# PP-HW4 — Attention R2 and GEMM R13

See [GPU4_R2.md](GPU4_R2.md) for the new branch defaults, paired GPU4 runs and limitations.
The historical notes below describe earlier revisions.

# PP-HW4 — HW4-b R1 on R12

See [HW4B.md](HW4B.md) for the fused attention design, shared device API and GPU4 checks.
This experimental branch defaults to R12 for HW4-a. Use the modular packer with
`--with-attn` to build both programs from one library. The submission snapshot
and the notes below describe earlier experiments.

# PP-HW4 — GEMM experiments
Experimental learning/reference implementation, not a validated submission. Course spec requires students to write their own code; verify permitted AI assistance and avoid sharing coursework solutions publicly. The repository is public as of initialization; no course-provided drivers, cases, or headers are included.

See EXPERIMENTS.md for build, ablation, timing, and profiling instructions. Copy only your own implementation into a separate copy of the course starter directory on GPU4. Do not overwrite the original baseline.

Status: CUDA GEMM Stage 4 achieved 31/32 public AC, 32/32 numerical pass. The default `judge` policy is a new untested candidate that retains V4 except for moderate native GEMMs requiring both operands to be packed, which use V3. Explicit `auto`, `auto2`, `auto3`, `auto4` retain the historical policies. See JUDGE.md for verification and judge commands. FlashAttention and HIP remain separate milestones.

Judge packaging: use `python3 scripts/package_hw4a.py --out /path/to/course-copy` to generate the two accepted student files. The checked-in `submission/hw4a/` snapshot can be verified using `--out submission/hw4a --check`. See JUDGE.md; do not copy the modular headers into the official submission.

## R1 integration branch
Default `integration` combines selected R1 candidates; explicit `judge` is the original 32/32 AC policy. `integration_safe` uses async64 for native GEMM and retains original INT8. See R1_INTEGRATION.md. Integration is not yet compiled or validated; no new judge result.

