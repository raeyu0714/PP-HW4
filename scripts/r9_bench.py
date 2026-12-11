#!/usr/bin/env python3
"""R9 corrected swizzle and matched linear controls.
No auto promotion, no judge. Run on login node with GPU4 Slurm access.
"""
import argparse,csv,hashlib,json,os,re,statistics,subprocess,sys
from pathlib import Path
from integration_bench import PAIR,parse_pair,sha256,RESULT,PATH as PATH_RE

STABILITY_PAIR = r"""
if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=timestamp,index,name,clocks.gr,clocks.mem,power.draw,temperature.gpu,utilization.gpu,memory.used --format=csv -l 1 > "$7" 2>&1 &
    MON=$!
    trap 'kill "$MON" 2>/dev/null || true; wait "$MON" 2>/dev/null || true' EXIT
fi
""" + PAIR

ROOT=Path(__file__).resolve().parents[1]
BASE_SHA="b9c6542f780ff1ed17a43a080b8096266948b258"
EXPERIMENTS=[
 ("r9_reuse_full","a05 a06 a07","^r9_reuse_full$"),
 ("r9_reuse_seg","a08","^r9_reuse_seg$"),
 ("r9_direct_full","a05 a06 a07","^r9_direct_full$"),
 ("r9_direct_seg","a08","^r9_direct_seg$"),
 ("r9_crt64","a09 a10 a11 a12","^r9_crt64$"),
 ("r9_crt_exact64","a09 a10 a11 a12","^r9_crt_exact64$"),
 ("r9_mixed64","a09 a10 a11 a12","^r9_mixed64$"),
 ("r9_mixed_kahan","a09 a10 a11 a12","^r9_mixed_kahan$"),
 ("r9_crt_bound","a13 a14 a15 a16 a17 a18 a19 a20","^r9_crt_bound$"),
 ("r9_crt_exact","a13 a14 a15 a16 a17 a18 a19 a20","^r9_crt_exact$"),
 ("r9_pairk","a14 a17 a20","^r9_pairk$"),
]
PROFILE=[
 ("a05","r82_keep","tma_tiles"),
 ("a07","r82_keep","tma_tiles"),
 ("a08","r82_keep","tma_tiles"),
 ("a09","r82_keep","tma_tiles"),
 ("a11","r82_keep","tma_tiles"),
 ("a17","r82_keep","tma_tiles"),
 ("a05","r9_reuse_full","tma_tiles"),
 ("a07","r9_reuse_full","tma_tiles"),
 ("a05","r9_direct_full","tma_tiles"),
 ("a08","r9_direct_seg","tma_tiles"),
 ("a09","r9_crt64","reconstruct64"),
 ("a09","r9_crt_exact64","tma_tiles"),
 ("a11","r9_mixed64","mixed_tma"),
 ("a09","r9_mixed_kahan","mixed_tma"),
 ("a17","r9_crt_bound","tma_tiles"),
 ("a17","r9_crt_exact","tma_tiles"),
 ("a17","r9_pairk","pairk"),
]
INDEPENDENT=[
 ("direct-full-nt","r9_direct_full",dict(M=640,N=576,K=576,typeAB="fp32",typeC="fp32",tol=".01",opB="T",ldb=583,alpha=.5,beta=.25)),
 ("direct-seg-tn","r9_direct_seg",dict(M=640,N=576,K=576,typeAB="fp32",typeC="fp32",tol=".001",opA="T",lda=649,alpha=.5,beta=0)),
 ("reuse-full-wide","r9_reuse_full",dict(M=640,N=576,K=576,typeAB="fp64",typeC="fp64",tol=".01",opB="T",ldb=583,alpha=-.75,beta=.25,distA="outer(normal(0,1),30)",distB="inner(normal(0,1),10)")),
 ("crt64-odd-k","r9_crt64",dict(M=640,N=576,K=577,typeAB="fp32",typeC="fp32",tol="1e-5",opB="T",ldb=583,alpha=-.75,beta=.25)),
 ("exact64-wide","r9_crt_exact64",dict(M=640,N=576,K=577,typeAB="fp64",typeC="fp64",tol="1e-5",opB="T",ldb=583,alpha=-.75,beta=.25,distA="outer(normal(0,1),30)",distB="inner(normal(0,1),10)")),
 ("exact-strict-wide","r9_crt_exact",dict(M=640,N=576,K=577,typeAB="fp64",typeC="fp64",tol="1e-12",alpha=-.75,beta=.25,distA="outer(normal(0,1),30)",distB="inner(normal(0,1),10)")),
 ("bound-strict-tn","r9_crt_bound",dict(M=640,N=576,K=577,typeAB="fp64",typeC="fp64",tol="1e-12",opA="T",lda=649,alpha=.5,beta=0)),
 ("pairk-odd-k","r9_pairk",dict(M=640,N=576,K=577,typeAB="fp64",typeC="fp64",tol="1e-12",opB="T",ldb=583,alpha=-.75,beta=.25)),
 ("mixed-fp64","r9_mixed64",dict(M=640,N=576,K=576,typeAB="fp64",typeC="fp64",tol="1e-5",opB="T",ldb=583,alpha=-.75,beta=.25)),
 ("mixed-kahan-fp32","r9_mixed_kahan",dict(M=640,N=576,K=576,typeAB="fp32",typeC="fp32",tol="1e-5",opA="T",lda=649,alpha=.5,beta=0)),
]
QUOTA=("qosmaxsubmitjobperuserlimit","qosmaxjobsperuserlimit","job violates accounting/qos policy","required partition not available","partition is inactive","partition is down")
def write_csv(p,rows):
    if not rows:return
    with p.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader();w.writerows(rows)
def run(cmd,log,timeout=None,cwd=None):
    log.parent.mkdir(parents=True,exist_ok=True)
    print("RUN",log,flush=True)
    with log.open("w") as f:
        try:rc=subprocess.run(cmd,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,timeout=timeout,cwd=cwd).returncode
        except (OSError,subprocess.TimeoutExpired) as e:f.write("\n"+str(e)+"\n");rc=124
    log.with_suffix(log.suffix+".exit").write_text(str(rc)+"\n")
    if any(q in log.read_text(errors="replace").lower() for q in QUOTA):
        raise SystemExit("GPU quota or partition interruption; preserve partial results and stop launching")
    return rc
def summarize(rr):
    ok=bool(rr) and all(x["valid"] and x["base"]["status"]=="AC" and x["new"]["status"]=="AC" for x in rr)
    if not ok:return {"all_ac":False}
    return dict(all_ac=True,base_ms=statistics.median(x["base"]["ms"] for x in rr),
                new_ms=statistics.median(x["new"]["ms"] for x in rr),
                ratio=statistics.median(x["new"]["ms"]/x["base"]["ms"] for x in rr))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",choices=("all","screen","regression","independent","profile","stability","engine"),default="all")
    p.add_argument("--baseline",type=Path);p.add_argument("--candidate",type=Path)
    p.add_argument("--candidate-sha");p.add_argument("--case-dir",type=Path);p.add_argument("--out",type=Path)
    p.add_argument("--case",action="append");p.add_argument("--mode",action="append")
    p.add_argument("--repeat",type=int,choices=(1,3,5),default=3)
    p.add_argument("--nvcc",default="nvcc");p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if a.self_test:
        assert summarize([])=={"all_ac":False}
        assert len(EXPERIMENTS)==11 and len(PROFILE)==17
        print("R9 runner plan self-test OK");return 0
    if not a.out:p.error("--out required")
    stages=["independent","screen","stability","regression","profile"] if a.stage=="all" else [a.stage]
    if not all((a.baseline,a.candidate,a.candidate_sha,a.case_dir)):
        p.error("--baseline --candidate --candidate-sha --case-dir required")
    base=a.baseline.resolve() if a.baseline else None;new=a.candidate.resolve() if a.candidate else None
    cases=a.case_dir.resolve() if a.case_dir else None
    if not all(x.is_file() for x in (base,new)):p.error("missing binary")
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    tmp=out/"tmp";tmp.mkdir(mode=0o700)
    slurm=["srun","--input=none","-p","nvidia","-N1","-n1","--gres=gpu:nvidia:1","-t","00:05:00","--nodelist=gpu4",
           "env","TMPDIR="+str(tmp),"TMP="+str(tmp),"TEMP="+str(tmp)]
    meta={"baseline_sha":BASE_SHA,"candidate_sha":a.candidate_sha,"argv":sys.argv,"stage":a.stage}
    if base and new:meta.update(baseline_sha256=sha256(base),candidate_sha256=sha256(new))
    (out/"provenance.json").write_text(json.dumps(meta,indent=2)+"\n")
    rows=[];summaries=[];profiles=[]
    def pair(mode,c,f,pattern,n,dest,trial_offset=0,control="r82_keep",control_binary=None):
        rr=[];dest.mkdir(parents=True,exist_ok=False)
        for i in range(1,n+1):
            log=dest/("pair%d.log"%i)
            pair_script=STABILITY_PAIR if a.stage=="stability" else PAIR
            rc=run(slurm+["bash","-c",pair_script,"_",str(control_binary or base),str(new),control,mode,str(f),str(i+trial_offset),str(log.with_suffix(".gpu.csv"))],log)
            row=dict(mode=mode,control=control,case=c,trial=i,valid=False,exit=rc,log=str(log),case_sha256=sha256(f))
            try:
                b,x,num,tr=parse_pair(log.read_text(errors="replace"))
                matched=(not pattern or all(re.fullmatch(pattern,v) for v in x["paths"])) and (control!="r8_tma_linear" or b["paths"]==["r8_tma_linear"])
                row.update(base=b,new=x,expected_path=matched,valid=rc==0 and num and tr and matched and b["case"]==c and x["case"]==c and b["ms"]>0 and x["ms"]>0)
                row["guard_fallback"]=not matched
            except ValueError as e:row["reason"]=str(e)
            rr.append(row);rows.append(row)
            (out/"pairs.json").write_text(json.dumps(rows,indent=2)+"\n")
            if not row["valid"] or row["base"]["status"]!="AC" or row["new"]["status"]!="AC":break
        return summarize(rr) if len(rr)==n else {"all_ac":False}
    def selected(c,mode):return (not a.case or c in a.case) and (not a.mode or mode in a.mode)
    def screen(mode,c,f,pat,repeat):
        if not selected(c,mode):return
        d=out/"screen"/mode/c
        one=pair(mode,c,f,pat,1,d/"screen")
        row=dict(mode=mode,case=c,screen=one,decision="failed_or_guard_fallback")
        if one["all_ac"]:
            row["decision"]="no_gain"
            if repeat and one["ratio"]<=.98:
                three=pair(mode,c,f,pat,3,d/"repeat");row["repeat"]=three
                row["decision"]="confirmed" if three["all_ac"] and three["ratio"]<=.98 else "repeat_failed_or_no_gain"
            elif not repeat:row["decision"]="ordinary_ac"
        summaries.append(row);(out/"summary.json").write_text(json.dumps(summaries,indent=2)+"\n")
        flat=[]
        for r in summaries:
            z={k:v for k,v in r.items() if k not in ("screen","repeat")}
            for phase in ("screen","repeat"):
                for k,v in r.get(phase,{}).items():z[phase+"_"+k]=v
            flat.append(z)
        write_csv(out/"summary.csv",flat)
    def nvtx_binary():
        d=out/"nvtx-build";d.mkdir(exist_ok=True)
        exe=d/"hw4a_nvtx"
        if exe.is_file():return exe
        src=new.parent/"gemm.cu"
        if not src.is_file():raise SystemExit("candidate must be built from packaged gemm.cu")
        s=src.read_text()
        anchor='extern "C" int pp_gemm(const pp_gemm_desc* desc,const void* A,const void* B,void* C,cudaStream_t st) {'
        assert s.count(anchor)==1
        header=r'''
#include <nvtx3/nvToolsExt.h>
#include <cstdio>
struct R3Range {
    R3Range(){static thread_local unsigned seq=0;char name[64];std::snprintf(name,sizeof(name),"PP_R1_CALL_%u",++seq);nvtxRangePushA(name);}
    ~R3Range(){nvtxRangePop();}
};
'''
        cu=d/"gemm_nvtx.cu";cu.write_text(header+s.replace(anchor,anchor+"\n    R3Range r3_scope;"))
        rc=run([a.nvcc,"-O3","-std=c++17","-arch=sm_120","-I",str(new.parent),"-o",str(exe),
                str(new.parent/"driver_gemm.cu"),str(cu),"-ldl"],d/"build.log")
        if rc:return None
        (d/"sha256.json").write_text(json.dumps({"source":sha256(cu),"binary":sha256(exe)},indent=2))
        return exe
    def profile(c,mode,kernel,kind):
        if not selected(c,mode):return
        d=out/"profile"/c/mode/kind;d.mkdir(parents=True,exist_ok=False)
        env=["env","PP_GEMM_TRACE=1","PP_GEMM_MODE="+mode,"timeout","240"]
        if kind=="ncu":
            exe=new
            cmd=["ncu","--kernel-name-base","function","--kernel-name","regex:"+kernel,"--launch-skip","1","--launch-count","1"]
            for sec in ("SpeedOfLight","LaunchStats","Occupancy","SchedulerStats","WarpStateStats","ComputeWorkloadAnalysis","MemoryWorkloadAnalysis"):
                cmd+=["--section",sec]
            cmd+=["-o",str(d/"capture")]
        else:
            exe=nvtx_binary()
            cmd=["nsys","profile","--trace=cuda,nvtx","--sample=none","--cpuctxsw=none","-o",str(d/"capture")]
        rc=run(slurm+env+cmd+[str(exe),str(cases/(c+".case"))],d/"capture.log") if exe else 1
        reports=list(d.glob("capture.ncu-rep*")) if kind=="ncu" else list(d.glob("capture.nsys-rep"))
        row=dict(case=c,mode=mode,kind=kind,kernel=kernel,exit=rc,report=str(reports[0]) if len(reports)==1 else "")
        if len(reports)==1:
            if kind=="ncu":row["export_exit"]=run(["ncu","--import",str(reports[0]),"--csv","--page","raw"],d/"metrics.csv",180)
            else:
                row["stats_exit"]=run(["nsys","stats","--report","cuda_gpu_kern_sum,cuda_api_sum,cuda_gpu_mem_time_sum","--format","csv",str(reports[0])],d/"stats.csv",240)
                db=d/"capture.sqlite"
                if not db.exists():row["export_exit"]=run(["nsys","export","--type","sqlite","--output",str(db),str(reports[0])],d/"export.log",240)
                if db.exists():row["analysis_exit"]=run([sys.executable,str(ROOT/"scripts/r1_timeline_sqlite.py"),"--db",str(db),"--case",c,"--out",str(d)],d/"analysis.log",120)
        profiles.append(row);write_csv(out/"profile_status.csv",profiles)
    for stage in stages:
        if stage=="screen":
            for mode,ids,pat in EXPERIMENTS:
                for c in ids.split():screen(mode,c,cases/(c+".case"),pat,True)
        elif stage=="independent":
            d=out/"independent-cases";d.mkdir()
            for i,(c,mode,vals) in enumerate(INDEPENDENT):
                if not selected(c,mode):continue
                vals={"kind":"gemm","distA":"normal(0,1)","distB":"normal(0,1)","distC":"uniform(-1,1)",**vals,
                      "seed":127201+i,"time_limit_ms":10000,"category":"independent"}
                if vals.get("beta",0)==0:vals["distC"]="none"
                f=d/(c+".case");f.write_text("".join("%s=%s\n"%(k,v) for k,v in vals.items()))
                pat=next(pat for m,_,pat in EXPERIMENTS if m==mode)
                screen(mode,c,f,pat,False)
        elif stage=="stability":
            rr=[]
            for c,mode,pat in (("a07","r9_reuse_full","^r9_reuse_full$"),("a07","r9_direct_full","^r9_direct_full$"),("a05","r9_reuse_full","^r9_reuse_full$")):
                if not selected(c,mode):continue
                for i in range(a.repeat):
                    z=pair(mode,c,cases/(c+".case"),pat,1,out/"stability"/c/mode/str(i+1),trial_offset=i)
                    rr.append(dict(case=c,mode=mode,repeat=i+1,**z));write_csv(out/"stability.csv",rr)
        elif stage=="engine":
            rr=[]
            for c in ("a14","a17","a20"):
                for mode in ("r9_crt_bound","r9_crt_exact","r9_pairk"):
                    if not selected(c,mode):continue
                    for i in range(a.repeat):
                        z=pair(mode,c,cases/(c+".case"),"^"+mode+"$",1,out/"engine"/c/mode/str(i+1),trial_offset=i,control="r82_keep",control_binary=new)
                        rr.append(dict(case=c,mode=mode,repeat=i+1,**z));write_csv(out/"engine.csv",rr)
        elif stage=="profile":
            for c,mode,kernel in PROFILE:
                if not selected(c,mode):continue
                d=out/"trace"/mode/c;d.mkdir(parents=True)
                log=d/"trace.log"
                rc=run(slurm+["env","PP_GEMM_TRACE=1","PP_GEMM_MODE="+mode,"timeout","45",str(new),str(cases/(c+".case"))],log)
                content=log.read_text(errors="replace")
                paths=set(PATH_RE.findall(content))
                pat="^(r81_scaled_full_linear|r8_scaled_seg256|r8_crt_medium|r81_medium_linear|r8_tma_sw64)$" if mode=="r82_keep" else next(pat for m,_,pat in EXPERIMENTS if m==mode)
                found=RESULT.findall(content)
                if rc==0 and paths and all(re.fullmatch(pat,x) for x in paths) and len(found)==1 and found[0][1] in ("AC","TLE"):
                    for k in ("nsys","ncu"):profile(c,mode,kernel,k)
                else:
                    profiles.append(dict(case=c,mode=mode,kind="trace_gate",kernel=kernel,exit=rc,report="",observed_paths="|".join(sorted(paths))))
                    write_csv(out/"profile_status.csv",profiles)
        elif stage=="regression":
            # Independently run R8 keep-only candidate, no baseline/trace gate.
            # A control TLE must not abort all other cases.
            rr=[]
            for i in range(1,33):
                c="a%02d"%i
                if not selected(c,"r82_keep"):continue
                log=out/"regression"/(c+".log")
                rc=run(slurm+["env","-u","PP_GEMM_TRACE","PP_GEMM_MODE=r82_keep","timeout","45",str(new),str(cases/(c+".case"))],log)
                results=RESULT.findall(log.read_text(errors="replace"))
                row=dict(case=c,exit=rc,status="missing")
                if len(results)==1:
                    name,status,error,ms,limit,memory=results[0]
                    row.update(status=status,reported_case=name,error=float(error),ms=float(ms),limit_ms=float(limit),workspace_mib=float(memory))
                rr.append(row);write_csv(out/"regression.csv",rr)
            complete=len(rr)==32 and all(x["exit"]==0 and x["status"]=="AC" and x.get("reported_case")==x["case"] for x in rr)
            z=dict(complete_32_ac=complete,rows=len(rr),ac=sum(x["status"]=="AC" for x in rr))
            if complete:z["new_sum_ms"]=sum(x["ms"] for x in rr)
            (out/"regression.json").write_text(json.dumps(z,indent=2)+"\n")
    print("R9 experiments finished. Inspect individual results; exit is not an AC or promotion verdict.")
    return 0
if __name__=="__main__":sys.exit(main())
