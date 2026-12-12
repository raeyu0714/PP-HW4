#!/usr/bin/env python3
"""Bounded profiling of frozen R1. Run from the login node with CUDA tools loaded."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
from report_paths import find_ncu_report

CASES={"a02":"native128","a03":"native128","a05":"rectangular_tiles",
       "a08":"rectangular_tiles","a09":"simt_fp32","a11":"rectangular_tiles",
       "a14":"compact_warp8","a17":"compact_warp8","a20":"compact_warp8",
       "a22":"simt_kernel","a28":"ptx_tiles","a32":"batched_direct"}
JUDGE=dict(zip(CASES,[5.649,7.414,13.449,17.147,27.329,28.494,147.647,147.582,57.766,6.333,.588,.173]))
RESULT=re.compile(r"RESULT case=(\S+) status=(\S+) err=(\S+).*?time_ms=(\S+) limit_ms=(\S+).*?workspace_mib=(\S+)")
PHASE=re.compile(r"PP_R1_PHASE kernel=(\S+) cta=(\S+) iterations=(\d+) stage=(\d+) sync=(\d+) frag=(\d+) mma=(\d+) merge=(\d+) recon=(\d+) output=(\d+) simt=(\d+)")
OLD_PHASE=re.compile(r"PP_PHASE (\S+) iterations=(\d+) stage=(\d+) sync=(\d+) frag=(\d+) mma=(\d+) output=(\d+)")
PATH=re.compile(r"PP_GEMM path=(\S+)")
ENV=["env","-u","PP_GEMM_TRACE","PP_GEMM_MODE=integration"]

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def result(s):
    m=RESULT.findall(s)
    if len(m)!=1:return {}
    c,status,e,t,limit,mem=m[0]
    try:
        v=[float(x) for x in (e,t,limit,mem)]
        if not all(math.isfinite(x) and x>=0 for x in v):return {}
        return dict(driver_case=c,status=status,error=v[0],ms=v[1],limit_ms=v[2],workspace_mib=v[3])
    except ValueError:return {}

def phase_rows(c,s):
    rows=[]
    for i,m in enumerate(PHASE.findall(s)):
        k,cta,*nums=m
        rows.append(dict(case=c,sample=i,kernel=k,cta=cta,**dict(zip(
            ["iterations","stage","sync","frag","mma","merge","recon","output","simt"],map(int,nums)))))
    for i,m in enumerate(OLD_PHASE.findall(s)):
        k,*nums=m
        rows.append(dict(case=c,sample=i,kernel=k,cta="0,0,0",**dict(zip(
            ["iterations","stage","sync","frag","mma","output"],map(int,nums)))))
    return rows

def write_csv(p,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with p.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def run(cmd,log,timeout=None):
    log.parent.mkdir(parents=True,exist_ok=True)
    print("RUN",str(log),flush=True)
    with log.open("w") as f:
        try:
            rc=subprocess.run(cmd,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,timeout=timeout).returncode
        except (OSError,subprocess.TimeoutExpired) as e:
            f.write("\nRUNNER ERROR: "+str(e)+"\n");rc=124
    log.with_suffix(log.suffix+".exit").write_text(str(rc)+"\n")
    return rc

# All repetitions of a case use the same allocation. The trace is separate.
TIMING_SH=r"""
set -uo pipefail
exe=$1; file=$2; n=$3
hostname
nvidia-smi --query-gpu=name,clocks.gr,clocks.mem,temperature.gpu,power.draw --format=csv || true
for ((i=1;i<=n;i++)); do
    echo "@@TIMING $i"
    env -u PP_GEMM_TRACE PP_GEMM_MODE=integration timeout 35 "$exe" "$file"
    echo "@@EXIT $?"
done
echo "@@TRACE"
env PP_GEMM_TRACE=1 PP_GEMM_MODE=integration timeout 35 "$exe" "$file"
echo "@@EXIT $?"
"""
def parse_timing(c,s):
    rows=[]
    chunks=re.split(r"^@@TIMING (\d+)\s*$",s.split("@@TRACE")[0],flags=re.M)
    for i in range(1,len(chunks)-1,2):
        trial=int(chunks[i]);body=chunks[i+1];x=result(body);rc=re.findall(r"^@@EXIT (\d+)$",body,re.M)
        rows.append(dict(case=c,trial=trial,exit=int(rc[0]) if len(rc)==1 else -1,**x))
    trace=s.split("@@TRACE",1)[1] if "@@TRACE" in s else ""
    return rows,sorted(set(PATH.findall(trace)))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--build",type=Path)
    p.add_argument("--case-dir",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--cases",nargs="+",choices=list(CASES),default=list(CASES))
    p.add_argument("--only",choices=["all","timing","nsys","ncu","phase"],default="all")
    p.add_argument("--node",default="gpu4")
    p.add_argument("--slurm-arg",action="append",default=[])
    p.add_argument("--retries",type=int,choices=(0,1),default=1)
    a=p.parse_args()
    if a.self_test:
        fixture="@@TIMING 1\nRESULT case=a02 status=AC err=1e-7 time_ms=5 limit_ms=34 workspace_mib=32\n@@EXIT 0\n@@TRACE\nPP_GEMM path=r1_native128\n"
        rows,paths=parse_timing("a02",fixture)
        assert rows[0]["ms"]==5 and paths==["r1_native128"]
        assert not result("bad log")
        assert phase_rows("a02","PP_R1_PHASE kernel=native128 cta=0,0,0 iterations=1 stage=1 sync=2 frag=3 mma=4 merge=0 recon=0 output=5 simt=0")[0]["mma"]==4
        print("profile parser self-test OK");return 0
    if not all((a.build,a.case_dir,a.out)):p.error("--build --case-dir --out required")
    build=a.build.resolve();case_dir=a.case_dir.resolve();out=a.out.resolve()
    if len(set(a.cases))!=len(a.cases):p.error("duplicate cases")
    files={c:case_dir/(c+".case") for c in a.cases}
    if not all(f.is_file() for f in files.values()):p.error("missing case files")
    manifest=json.loads((build/"build.json").read_text())
    modes=["timing","nsys","ncu","phase"] if a.only=="all" else [a.only]
    binaries={k:build/("hw4a_"+k) for k in ("release","timeline","phase")}
    good={k:x.is_file() and manifest["builds"].get(k,{}).get("binary_sha256")==digest(x)
          for k,x in binaries.items()}
    if not good["release"]:p.error("frozen release binary missing or hash mismatch")
    out.mkdir(parents=True,exist_ok=False)
    (out/"provenance.json").write_text(json.dumps(dict(build=manifest,binaries=good,
        case_hashes={c:digest(f) for c,f in files.items()},argv=sys.argv),indent=2)+"\n")
    # Private writable directory instead of /tmp/nvidia/nsight_systems.
    # The path is on shared user-owned storage and visible to the GPU node.
    tmp=out/"tmp";tmp.mkdir(mode=0o700)
    slurm=["srun","--input=none","-p","nvidia","-N1","-n1","--gres=gpu:nvidia:1",
           "-t","00:05:00","--nodelist="+a.node,*a.slurm_arg]
    def gpu(cmd,log):
        return run(slurm+["env","TMPDIR="+str(tmp),"TMP="+str(tmp),"TEMP="+str(tmp)]+cmd,log)
    states=[];timings=[];phases=[];metrics=[];summaries=[]
    for c,f in files.items():
        folder=out/c;folder.mkdir()
        if "timing" in modes:
            n=5 if c=="a03" else 3
            log=folder/"timing.log"
            rc=gpu(["bash","-c",TIMING_SH,"_",str(binaries["release"]),str(f),str(n)],log)
            rows,paths=parse_timing(c,log.read_text(errors="replace"))
            for row in rows:row["paths"]="|".join(paths);row["slurm_exit"]=rc
            timings.extend(rows)
            complete=rc==0 and len(rows)==n and all(x.get("status")=="AC" and x["exit"]==0 and x.get("driver_case")==c for x in rows)
            v=[x["ms"] for x in rows if "ms" in x]
            summaries.append(dict(case=c,requested=n,observed=len(rows),all_ac=complete,
                min_ms=min(v) if v else "",median_ms=statistics.median(v) if v else "",
                max_ms=max(v) if v else "",judge_ms=JUDGE[c],paths="|".join(paths)))
            states.append(dict(case=c,kind="timing",ok=complete,exit=rc))
        for kind in ("nsys","ncu","phase"):
            if kind not in modes:continue
            key={"nsys":"timeline","ncu":"release","phase":"phase"}[kind]
            if not good[key]:
                states.append(dict(case=c,kind=kind,ok=False,reason="diagnostic binary missing or hash mismatch"));continue
            for attempt in range(1,a.retries+2):
                d=folder/("%s-%d"%(kind,attempt));d.mkdir()
                report=None
                if kind=="nsys":
                    prefix=d/"capture"
                    rc=gpu(ENV+["timeout","240","nsys","profile","--trace=cuda,nvtx",
                        "--sample=none","--cpuctxsw=none","--force-overwrite=true","-o",str(prefix),
                        str(binaries[key]),str(f)],d/"capture.log")
                    report=Path(str(prefix)+".nsys-rep")
                    ok=rc==0 and report.is_file()
                    if ok:
                        stats=run(["nsys","stats","--report","cuda_gpu_kern_sum,cuda_api_sum,cuda_gpu_mem_time_sum",
                            "--format","csv",str(report)],d/"stats.csv",240)
                        db=d/"capture.sqlite"
                        if not db.exists():
                            export=run(["nsys","export","--type","sqlite","--output",str(db),str(report)],d/"export.log",240)
                        else:export=0
                        # Export is a distinct gate; preserve report even if the analysis fails.
                        if export==0 and db.is_file():
                            analysis=run([sys.executable,str(Path(__file__).with_name("r1_timeline_sqlite.py")),
                                "--db",str(db),"--case",c,"--out",str(d)],d/"analysis.log",120)
                        else:analysis=1
                        ok=ok and stats==0 and export==0 and analysis==0
                elif kind=="ncu":
                    prefix=d/"capture"
                    cmd=ENV+["timeout","240","ncu","--kernel-name-base","function","--kernel-name","regex:"+CASES[c],
                        "--launch-skip","1","--launch-count","1"]
                    for sec in ("SpeedOfLight","LaunchStats","Occupancy","SchedulerStats","WarpStateStats",
                                "ComputeWorkloadAnalysis","MemoryWorkloadAnalysis","InstructionStats"):
                        cmd+=["--section",sec]
                    rc=gpu(cmd+["-o",str(prefix),str(binaries[key]),str(f)],d/"capture.log")
                    report=find_ncu_report(prefix);ok=rc==0 and report is not None
                    if ok:
                        rc2=run(["ncu","--import",str(report),"--csv","--page","raw"],d/"metrics.csv",180)
                        raw=(d/"metrics.csv").read_text(errors="replace")
                        ok=rc2==0 and CASES[c] in raw and "Metric Name" in raw
                        if ok:
                            for row in csv.DictReader(raw.splitlines()):
                                if CASES[c] in row.get("Kernel Name",""):
                                    metrics.append(dict(case=c,kernel=row.get("Kernel Name"),section=row.get("Section Name"),
                                        metric=row.get("Metric Name"),unit=row.get("Metric Unit"),value=row.get("Metric Value")))
                else:
                    rc=gpu(ENV+["timeout","240",str(binaries[key]),str(f)],d/"capture.log")
                    s=(d/"capture.log").read_text(errors="replace")
                    pr=phase_rows(c,s);ok=rc==0 and bool(pr)
                    if ok:phases.extend(pr)
                logtxt=(d/"capture.log").read_text(errors="replace")
                states.append(dict(case=c,kind=kind,attempt=attempt,exit=rc,ok=ok,
                    diagnostic_verdict=result(logtxt),report=str(report) if report else ""))
                (out/"status.json").write_text(json.dumps(states,indent=2)+"\n")
                if ok:break
        write_csv(out/"timing.csv",timings);write_csv(out/"timing_summary.csv",summaries)
        write_csv(out/"phase_summary.csv",phases);write_csv(out/"ncu_summary.csv",metrics)
        (out/"status.json").write_text(json.dumps(states,indent=2)+"\n")
    # Consolidate successful per-case Nsys exports, but preserve all attempts.
    for filename in ("call_summary.csv","kernel_summary.csv"):
        combined=[]
        for c in a.cases:
            choices=[]
            for state in states:
                if state["case"]==c and state["kind"]=="nsys" and state["ok"]:
                    choices.append(out/c/("nsys-%d"%state["attempt"])/filename)
            if choices and choices[-1].is_file():
                with choices[-1].open(newline="") as f:combined.extend(csv.DictReader(f))
        write_csv(out/filename,combined)
    # Retain each attempt; final status reflects successful capture/export, not diagnostic AC.
    final={}
    for s in states:final[(s["case"],s["kind"])]=s["ok"]
    return 0 if all(final.values()) else 1
if __name__=="__main__":sys.exit(main())
