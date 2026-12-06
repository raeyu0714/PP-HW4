#!/usr/bin/env python3
"""Three additional candidate-specific paired trials within each held allocation."""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_stage4_batch as stage4


def result(path, case):
    ok, status, got, ms = stage4.parse(path)
    return ok and got == case, status, got, ms


def selected(out, workload, case, mode):
    ok, _, _, ms = result(out / f"{case}.{mode}.timing.1.log", case)
    traceok, _ = stage4.intended(mode, out / f"{case}.{mode}.trace.1.log")
    if not ok or not traceok:
        return False, None
    for baseline in stage4.baseline_modes(workload):
        bok, _, _, bms = result(out / f"{case}.{baseline}.timing.1.log", case)
        baseline_trace = out / f"{case}.{baseline}.trace.1.log"
        basepath, labels = stage4.intended(baseline, baseline_trace)
        if bok and basepath and not any('fallback' in x for x in labels) and ms < bms:
            return True, baseline
    return False, None


def pair_stem(case, candidate, baseline, pair, role):
    mode = baseline if role == "baseline" else candidate
    return f"{case}.{candidate}.pair{pair}.{role}.{mode}"


def snapshot_clocks():
    cmd = ["nvidia-smi", "--query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu", "--format=csv,noheader"]
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT, timeout=5).strip().replace("\t", " ").replace("\n", " | ")
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as exc:
        return f"UNAVAILABLE: {type(exc).__name__} {getattr(exc, 'output', '')}".strip().replace("\t", " ").replace("\n", " | ")


def execute(out, case, candidate, baseline, role, kind, exe, deadline, margin, pair):
    stem = pair_stem(case, candidate, baseline, pair, role)
    log = out / f"{stem}.{kind}.log"
    if any(Path(str(log) + s).exists() for s in ("", ".started", ".exit")):
        return "existing", log
    budget = int(deadline - time.monotonic() - margin)
    if budget < 1:
        return "allocation safety margin reached", None
    if kind == "trace":
        ok, _, got, _ = result(out / f"{stem}.timing.log", case)
        if not ok or got != case:
            return "trace blocked: paired timing is not AC/TLE", None
    mode = baseline if role == "baseline" else candidate
    env = os.environ.copy()
    env["PP_GEMM_MODE"] = mode
    if kind == "trace": env["PP_GEMM_TRACE"] = "1"
    else: env.pop("PP_GEMM_TRACE", None)
    Path(str(log) + ".started").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z\n"))
    with log.open("x") as f:
        try:
            rc = subprocess.run([str(exe), f"testcases/{case}.case"], cwd=exe.parent, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=budget).returncode
        except subprocess.TimeoutExpired:
            rc = 124
            f.write(f"\nBATCH_TIMEOUT after {budget}s\n")
    Path(str(log) + ".exit").write_text(f"{rc}\n")
    return "completed", log


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("results/gpu4-stage4"))
    p.add_argument("--executable", type=Path, default=Path("hw4a"))
    p.add_argument("--allocation-seconds", type=int, default=300)
    p.add_argument("--margin-seconds", type=int, default=25)
    p.add_argument("--lock-held", action="store_true")
    a = p.parse_args()
    if not a.lock_held: p.error("must run inside caller-held GPU lock/allocation")
    if not a.executable.is_file(): p.error(f"executable missing: {a.executable}")
    if not 1 <= a.margin_seconds < a.allocation_seconds <= 300: p.error("allocation must be <=300s and margin smaller")
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + a.allocation_seconds
    index = out / "repeat-index.tsv"
    if not index.exists(): index.write_text("workload\tcase\tcandidate\tbaseline\tpair\trole\tstatus\tms\tclocks\tlog\n")
    for workload, cases, _, candidates in stage4.WORKLOADS:
        for case in cases:
            for candidate in candidates:
                if (candidate == "v4_batch_fp32" and case != "a31") or (candidate == "v4_batch_warp" and case == "a31"):
                    continue
                eligible, baseline = selected(out, workload, case, candidate)
                if not eligible: continue
                for pair in range(2, 5):
                    pair_id = f"{case}.{candidate}.pair{pair}.{baseline}"
                    complete = out / f"{pair_id}.complete"
                    started = out / f"{pair_id}.started"
                    if complete.exists() or started.exists(): continue
                    clocks = snapshot_clocks()
                    started.write_text(f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')}\t{clocks}\n")
                    pair_rows = []
                    pair_ok = True
                    for role in ("baseline", "candidate"):
                        status, timing = execute(out, case, candidate, baseline, role, "timing", a.executable.resolve(), deadline, a.margin_seconds, pair)
                        if timing is None: pair_ok = False; break
                        valid, rstatus, _, ms = result(timing, case)
                        with index.open("a") as f: f.write(f"{workload}\t{case}\t{candidate}\t{baseline}\t{pair}\t{role}\t{rstatus or status}\t{ms or ''}\t{clocks}\t{timing}\n")
                        if not valid: pair_ok = False; break
                        status, trace = execute(out, case, candidate, baseline, role, "trace", a.executable.resolve(), deadline, a.margin_seconds, pair)
                        if trace is None: pair_ok = False; break
                        mode = baseline if role == "baseline" else candidate
                        trace_ok, labels = stage4.intended(mode, trace)
                        with index.open("a") as f: f.write(f"{workload}\t{case}\t{candidate}\t{baseline}\t{pair}\t{role}-trace\t{int(trace_ok)}:{','.join(sorted(labels))}\t{ms}\t{clocks}\t{trace}\n")
                        if not trace_ok: pair_ok = False; break
                        pair_rows.append((role, ms))
                        if time.monotonic() >= deadline - a.margin_seconds: pair_ok = False; break
                    if pair_ok and len(pair_rows) == 2:
                        (r0, m0), (r1, m1) = pair_rows
                        if r0 == "baseline" and r1 == "candidate":
                            complete.write_text(f"baseline_ms={m0}\tcandidate_ms={m1}\tratio={m1 / m0}\tclocks={clocks}\n")
                    if time.monotonic() >= deadline - a.margin_seconds: return

if __name__ == "__main__":
    main()
