#!/usr/bin/env python3
"""R4 bounded experiments: adaptive precision, larger INT8 tiles, FP8 guard and real profiles.
No auto promotion, no judge. Run on login node with GPU4 Slurm access.
"""
import argparse,csv,hashlib,json,os,re,statistics,subprocess,sys
from pathlib import Path
from integration_bench import PAIR,parse_pair,sha256,RESULT,PATH as PATH_RE

ROOT=Path(__file__).resolve().parents[1]
BASE_SHA="8a8da77959d36420bafc36c6eb4bc2f61d580eb9"
EXPERIMENTS=[
 ("r4_adaptive_old","a09 a13 a14 a17 a20","^r4_adaptive_old$"),
 ("r4_crt","a09 a11 a13 a14 a17 a20","^r4_crt_async$"),
 ("r4_crt_sync","a09 a14 a17","^r4_crt_sync$"),
 ("r4_crt_bk128","a14 a17 a20","^r4_crt_bk128$"),
 ("r4_crt_safe","a14 a17 a20","^r4_crt_safe$"),
 ("r4_fp8","a05 a06 a07 a08","^r4_fp8_direct$"),
 ("r3_crt_safe","a14 a17 a20","^r3_crt_async$"),
 ("r2_a2","a08","^r2_pack_once_(full|seg256|seg128)$"),
 ("r4_keep","a13 a15 a16 a18 a19 a28 a29 a30 a32","^(r2_int_async_stream_p[678]|r2_direct_split|r2_batch_vector)$"),
]
# Profile the known a17 successful CRT path and R4 independently of speed.
PROFILE=[
 ("a17","r3_crt_safe","residue_gemm64"),
 ("a09","r4_adaptive_old","residue_gemm64"),
 ("a09","r4_crt","int8_engine"),
 ("a14","r4_crt","int8_engine"),
 ("a17","r4_crt","int8_engine"),
 ("a20","r4_crt","int8_engine"),
 ("a17","r4_crt_sync","int8_engine"),
 ("a17","r4_crt_bk128","int8_engine"),
 ("a08","r2_a2","rectangular_tiles"),
 ("a05","r4_fp8","fp8_engine"),
]
INDEPENDENT=[
 ("crt-odd-nt","r4_crt",dict(M=513,N=521,K=517,typeAB="fp64",typeC="fp64",tol="1e-12",opB="T",ldb=527,lda=523,ldc=529,alpha=-.75,beta=.25,distA="normal(0,1)",distB="uniform(-1,1)")),
 ("crt-wide-tn","r4_crt",dict(M=513,N=521,K=517,typeAB="fp64",typeC="fp64",tol="1e-12",opA="T",lda=521,ldb=529,ldc=531,alpha=.5,beta=0,distA="outer(normal(0,1),30)",distB="inner(normal(0,1),10)")),
 ("crt-fp32","r4_crt",dict(M=513,N=521,K=517,typeAB="fp32",typeC="fp32",tol="1e-5",alpha=.5,beta=-.25,distA="uniform(-1,1)",distB="normal(0,1)")),
 ("fp8-nt","r4_fp8",dict(M=513,N=521,K=517,typeAB="fp32",typeC="fp32",tol=".01",opB="T",ldb=527,alpha=.25,beta=0,distA="uniform(-1,1)",distB="uniform(-1,1)")),
 ("fp8-loose","r4_fp8",dict(M=513,N=521,K=517,typeAB="fp32",typeC="fp32",tol=".1",opA="T",lda=521,alpha=.25,beta=.5,distA="normal(0,1)",distB="normal(0,1)")),
 ("keep-split","r4_keep",dict(M=1537,N=23,K=4099,typeAB="bf16",typeC="bf16",tol=".03",opA="T",lda=1543,opB="T",ldb=4105,ldc=29,alpha=.5,beta=.25)),
 ("keep-batch","r4_keep",dict(M=129,N=123,K=67,typeAB="fp16",typeC="fp32",tol=".01",batch=32,lda=73,ldb=129,ldc=131,alpha=.125,beta=.25))
]
QUOTA=("qosmaxsubmitjobperuserlimit","qosmaxjobsperuserlimit","job violates accounting/qos policy")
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
        raise SystemExit("GPU quota interruption; preserve partial results")
    return rc
def summarize(rr):
    ok=bool(rr) and all(x["valid"] and x["base"]["status"]=="AC" and x["new"]["status"]=="AC" for x in rr)
    if not ok:return {"all_ac":False}
    return dict(all_ac=True,base_ms=statistics.median(x["base"]["ms"] for x in rr),
                new_ms=statistics.median(x["new"]["ms"] for x in rr),
                ratio=statistics.median(x["new"]["ms"]/x["base"]["ms"] for x in rr))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",choices=("all","screen","regression","independent","profile","packing"),default="all")
    p.add_argument("--baseline",type=Path);p.add_argument("--candidate",type=Path)
    p.add_argument("--candidate-sha");p.add_argument("--case-dir",type=Path);p.add_argument("--out",type=Path)
    p.add_argument("--case",action="append");p.add_argument("--mode",action="append")
    p.add_argument("--nvcc",default="nvcc");p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if a.self_test:
        assert summarize([])=={"all_ac":False}
        assert len(EXPERIMENTS)==9 and len(PROFILE)==10
        print("R4 runner plan self-test OK");return 0
    if not a.out:p.error("--out required")
    stages=["screen","independent","packing","profile","regression"] if a.stage=="all" else [a.stage]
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
    def pair(mode,c,f,pattern,n,dest):
        rr=[];dest.mkdir(parents=True,exist_ok=False)
        for i in range(1,n+1):
            log=dest/("pair%d.log"%i)
            rc=run(slurm+["bash","-c",PAIR,"_",str(base),str(new),"integration",mode,str(f),str(i)],log)
            row=dict(mode=mode,case=c,trial=i,valid=False,exit=rc,log=str(log),case_sha256=sha256(f))
            try:
                b,x,num,tr=parse_pair(log.read_text(errors="replace"))
                matched=not pattern or all(re.fullmatch(pattern,v) for v in x["paths"])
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
        elif stage=="packing":
            # Three paired runs regardless of first ratio: R2 a08 had a real
            # trace saving but inconclusive ordinary timing.
            if selected("a08","r2_a2"):
                z=pair("r2_a2","a08",cases/"a08.case","^r2_pack_once_(full|seg256|seg128)$",3,out/"packing"/"a08")
                (out/"packing.json").write_text(json.dumps(z,indent=2)+"\n")
        elif stage=="profile":
            for c,mode,kernel in PROFILE:
                if not selected(c,mode):continue
                d=out/"trace"/mode/c;d.mkdir(parents=True)
                log=d/"trace.log"
                rc=run(slurm+["env","PP_GEMM_TRACE=1","PP_GEMM_MODE="+mode,"timeout","45",str(new),str(cases/(c+".case"))],log)
                content=log.read_text(errors="replace")
                paths=set(PATH_RE.findall(content))
                pat=next(pat for m,_,pat in EXPERIMENTS if m==mode)
                found=RESULT.findall(content)
                if rc==0 and paths and all(re.fullmatch(pat,x) for x in paths) and len(found)==1 and found[0][1]=="AC":
                    for k in ("nsys","ncu"):profile(c,mode,kernel,k)
                else:
                    profiles.append(dict(case=c,mode=mode,kind="trace_gate",kernel=kernel,exit=rc,report="",observed_paths="|".join(sorted(paths))))
                    write_csv(out/"profile_status.csv",profiles)
        elif stage=="regression":
            # Keep-only policy, no CRT. Full coverage is required before any promotion.
            rr=[]
            for i in range(1,33):
                c="a%02d"%i
                if not selected(c,"r4_keep"):continue
                z=pair("r4_keep",c,cases/(c+".case"),None,1,out/"regression"/c)
                rr.append(dict(case=c,**z));write_csv(out/"regression.csv",rr)
            complete=len(rr)==32 and all(x["all_ac"] for x in rr)
            result=dict(complete_32_ac=complete,rows=len(rr))
            if complete:
                result.update(base_sum_ms=sum(x["base_ms"] for x in rr),new_sum_ms=sum(x["new_ms"] for x in rr))
            (out/"regression.json").write_text(json.dumps(result,indent=2)+"\n")
    print("R4 experiments finished. Inspect individual results; exit is not an AC or promotion verdict.")
    return 0
if __name__=="__main__":sys.exit(main())
