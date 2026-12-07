#!/usr/bin/env python3
"""Screen R2 opt-in research candidates against separately built frozen R1.
Run from login node with CUDA 13.3 tools loaded. Never changes source or submits judge.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
BASE="8a8da77959d36420bafc36c6eb4bc2f61d580eb9"
# Each entry has category, mode, cases, exact trace regex, profiler kernel regex.
PLAN=[
 ("A1","r2_a1","a01 a02 a03","^r2_native64x128$","native64x128"),
 ("A2","r2_a2","a05 a06 a07 a08","^r2_pack_once_(full|seg256|seg128)$","rectangular_tiles"),
 ("A3","r2_a3","a09 a10 a11 a12","^r2_mixed64$","rectangular_tiles"),
 ("A3","r2_a3_control","a09 a11","^r2_mixed32$","rectangular_tiles"),
 ("A4","r2_a4","a13 a14 a15 a16","^r2_int_async_stream_p[678]$","compact_async8"),
 ("A5","r2_a5","a17 a18 a19 a20","^r2_int_async_stream_p[678]$","compact_async8"),
 ("A6","r2_a6","a22","^r2_fp64_16x16$","simt_kernel"),
 ("A6","r2_a6_tensor","a22","^(r1_int_stream_p[78]|v4_fused_int6)$","compact_warp8|compact_tiles"),
 ("A7","r2_a7","a28","^r2_direct_split$","split_direct"),
 ("A7","r2_a7_wide","a28","^r2_direct_split$","split_direct"),
 ("A8","r2_a8","a29 a30 a32","^r2_batch_vector$","batched_vector"),
]
def read_summary(path):
    if not path.is_file():return {}
    with path.open(newline="") as f:
        rows=list(csv.DictReader(f))
    return rows[0] if len(rows)==1 else {}
def all_ac(row):return row.get("all_ac","").lower()=="true"
def run(cmd,log):
    with log.open("w") as f:
        try:return subprocess.run(cmd,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT).returncode
        except OSError as e:f.write(str(e));return 1
def write_rows(path,rows):
    if not rows:return
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--baseline",type=Path)
    p.add_argument("--candidate",type=Path)
    p.add_argument("--candidate-sha")
    p.add_argument("--case-dir",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--category",action="append",choices=["A%d"%i for i in range(1,9)])
    p.add_argument("--case",action="append")
    p.add_argument("--profile",action="store_true",help="NCU at most one confirmed winner per category, plus Nsys for a08/a14/a17/a20 if confirmed")
    a=p.parse_args()
    if a.self_test:
        import re
        assert len({x[0] for x in PLAN})==8
        assert all(re.compile(x[3]) for x in PLAN)
        assert all_ac({"all_ac":"True"})
        print("R2 plan self-test OK");return 0
    if not all((a.baseline,a.candidate,a.candidate_sha,a.case_dir,a.out)):p.error("missing paths/source SHA")
    baseline=a.baseline.resolve();candidate=a.candidate.resolve();cases=a.case_dir.resolve();out=a.out.resolve()
    if not baseline.is_file() or not candidate.is_file():p.error("build binaries first")
    out.mkdir(parents=True,exist_ok=False)
    tmp=out/"tmp";tmp.mkdir(mode=0o700)
    rows=[];winners=[]
    for cat,mode,case_list,trace,kernel in PLAN:
        if a.category and cat not in a.category:continue
        for c in case_list.split():
            if a.case and c not in a.case:continue
            prefix=out/cat/(c+"-"+mode);prefix.mkdir(parents=True)
            cmd=[sys.executable,str(ROOT/"scripts/integration_bench.py"),
                "--baseline",str(baseline),"--candidate",str(candidate),
                "--baseline-sha",BASE,"--candidate-sha",a.candidate_sha,
                "--baseline-mode","integration","--candidate-mode",mode,
                "--case-dir",str(cases),"--case",c,"--expected-path",trace,
                "--slurm-arg=--nodelist=gpu4"]
            def bench(n,label):
                dest=prefix/label
                rc=run(cmd+["--trials",str(n),"--out",str(dest)],prefix/(label+".log"))
                return rc,read_summary(dest/"summary.csv")
            print("SCREEN",cat,c,mode,flush=True)
            rc,s=bench(1,"screen")
            row=dict(category=cat,case=c,mode=mode,screen_exit=rc,screen_ac=all_ac(s),
                     screen_base_ms=s.get("baseline_ms",""),screen_new_ms=s.get("candidate_ms",""),
                     screen_ratio=s.get("paired_ratio",""),decision="screen_failed_or_fallback")
            try:improved=rc==0 and all_ac(s) and float(s["paired_ratio"])<=.98
            except (KeyError,ValueError):improved=False
            if improved:
                rc2,r=bench(3,"repeat")
                row.update(repeat_exit=rc2,repeat_ac=all_ac(r),repeat_base_ms=r.get("baseline_ms",""),
                    repeat_new_ms=r.get("candidate_ms",""),repeat_ratio=r.get("paired_ratio",""))
                try:win=rc2==0 and all_ac(r) and float(r["paired_ratio"])<=.98
                except (KeyError,ValueError):win=False
                row["decision"]="confirmed_candidate" if win else "repeat_failed_or_no_gain"
                if win:winners.append((float(r["paired_ratio"]),cat,c,mode,kernel,prefix))
            elif rc==0 and all_ac(s):row["decision"]="screen_no_gain"
            rows.append(row);write_rows(out/"screen_repeat.csv",rows)
            if rc==42 or (improved and rc2==42):
                print("STOP quota restriction",file=sys.stderr,flush=True);return 42
            # Don't keep submitting allocations if cluster quota interrupts.
            logs=[prefix/"screen.log"]
            if (prefix/"repeat.log").exists():logs.append(prefix/"repeat.log")
            logs+=list(prefix.glob("*/"+c+".pair*.log"))
            if any(any(w in f.read_text(errors="replace").lower() for w in
                   ("qosmaxsubmitjobperuserlimit","qosmaxjobsperuserlimit","job violates accounting/qos policy"))
                   for f in logs if f.is_file()):
                print("Quota interruption: preserve partial results and stop",file=sys.stderr);return 1
    if a.profile:
        selected={}
        for item in sorted(winners):
            selected.setdefault(item[1],item)
        slurm=["srun","--input=none","-p","nvidia","-N1","-n1","--gres=gpu:nvidia:1","-t","00:05:00","--nodelist=gpu4",
               "env","TMPDIR="+str(tmp),"TMP="+str(tmp),"TEMP="+str(tmp)]
        status=[]
        def profile(item,kind):
            _,cat,c,mode,kernel,prefix=item
            d=prefix/kind;d.mkdir()
            env=["env","-u","PP_GEMM_TRACE","PP_GEMM_MODE="+mode,"timeout","240"]
            capture=d/"capture"
            if kind=="ncu":
                cmd=["ncu","--kernel-name-base","function","--kernel-name","regex:"+kernel,"--launch-skip","1","--launch-count","1"]
                for sec in ("SpeedOfLight","LaunchStats","Occupancy","SchedulerStats","WarpStateStats","ComputeWorkloadAnalysis","MemoryWorkloadAnalysis"):
                    cmd+=["--section",sec]
                cmd+=["-o",str(capture)]
            else:cmd=["nsys","profile","--trace=cuda","--sample=none","--cpuctxsw=none","-o",str(capture)]
            rc=run(slurm+env+cmd+[str(candidate),str(cases/(c+".case"))],d/"capture.log")
            reps=list(d.glob("capture.ncu-rep*")) if kind=="ncu" else list(d.glob("capture.nsys-rep"))
            export=-1
            if rc==0 and len(reps)==1:
                if kind=="ncu":export=run(["ncu","--import",str(reps[0]),"--csv","--page","raw"],d/"metrics.csv")
                else:export=run(["nsys","stats","--report","cuda_gpu_kern_sum,cuda_api_sum,cuda_gpu_mem_time_sum","--format","csv",str(reps[0])],d/"stats.csv")
            status.append(dict(category=cat,case=c,mode=mode,kind=kind,capture_exit=rc,report=str(reps[0]) if len(reps)==1 else "",export_exit=export))
            write_rows(out/"profile_status.csv",status)
            text=(d/"capture.log").read_text(errors="replace").lower()
            if any(x in text for x in ("qosmax","job violates accounting","quota exceeded","disk quota")):
                print("STOP quota restriction during profile",file=sys.stderr,flush=True);sys.exit(42)
        for item in selected.values():profile(item,"ncu")
        # One Nsys capture per focus case; preserve failures, no retries.
        for c in ("a08","a14","a17","a20"):
            eligible=[x for x in winners if x[2]==c]
            if eligible:profile(min(eligible),"nsys")
    print("R2 screening finished; no automatic promotion. Keep all logs.")
    return 0
if __name__=="__main__":sys.exit(main())
