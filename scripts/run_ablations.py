#!/usr/bin/env python3
"""Run ablations from TSV (category,mode,case,path), retaining existing logs."""
import argparse,csv,os,shlex,subprocess,sys,time
from pathlib import Path

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument("config");p.add_argument("--out",default="results/ablations");p.add_argument("--trials",type=int,default=1);p.add_argument("--timeout",type=int,default=270);p.add_argument("--lock",default="~/hw3-work/coord/nvidia.lock");p.add_argument("--partition",default="nvidia");p.add_argument("--trace",action="store_true");p.add_argument("--no-lock",action="store_true");a=p.parse_args()
 if a.trials<1 or not 1<=a.timeout<=270:p.error("trials >=1 and timeout 1..270 required")
 out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 with open(a.config,newline="") as f:rows=list(csv.DictReader(f,delimiter="\t"))
 if not rows or not {"category","mode","case","path"}.issubset(rows[0]):p.error("TSV header: category<TAB>mode<TAB>case<TAB>path")
 lock=os.path.expanduser(a.lock)
 if not a.no_lock:Path(lock).parent.mkdir(parents=True,exist_ok=True)
 idx=out/"index.tsv";new=not idx.exists()
 with open(idx,"a",newline="") as f:
  w=csv.DictWriter(f,fieldnames=["category","mode","case","kind","trial","exit_code","command","log"],delimiter="\t")
  if new:w.writeheader()
  for x in rows:
   for kind,count in (("timing",a.trials),("trace",1)):
    if kind=="trace" and not a.trace:continue
    case=Path(x["path"])
    if not case.is_file():print(f"skip missing case: {case}",file=sys.stderr);continue
    prior=sorted(out.glob(f"{x['case']}.{x['mode']}.{kind}.*.log"))
    for trial in range(1,count+1):
     log=out/f"{x['case']}.{x['mode']}.{kind}.{trial}.log"
     # Never overwrite/re-run a started or completed job: retain prior logs and avoid duplicate GPU work.
     if log.exists() or Path(str(log)+".started").exists() or Path(str(log)+".exit").exists():
      print(f"skip existing (not rerunning): {log}");continue
     if kind=="trace":
      timing=sorted(out.glob(f"{x['case']}.{x['mode']}.timing.*.log"))
      if not any("RESULT case=" in q.read_text(errors="replace") for q in timing):print(f"skip trace without timing RESULT: {x['case']} {x['mode']}");continue
     Path(str(log)+".started").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z\n"))
     env=os.environ.copy();env["PP_GEMM_MODE"]=x["mode"]
     # PP_GEMM_TRACE is enabled by presence; remove it for timed runs even if inherited as '0'.
     if kind=="trace":env["PP_GEMM_TRACE"]="1"
     else:env.pop("PP_GEMM_TRACE",None)
     cmd=["srun","-p",a.partition,"-N1","-n1","--gres=gpu:nvidia:1","-t","00:05:00","timeout",str(a.timeout),"./hw4a",str(case)]
     if not a.no_lock:cmd=["flock","-w","300",lock,*cmd]
     cmdstr=" ".join(shlex.quote(v) for v in cmd);print(f"{cmdstr} > {shlex.quote(str(log))} 2>&1",file=sys.stderr)
     with open(log,"w") as lf:r=subprocess.run(cmd,env=env,stdout=lf,stderr=subprocess.STDOUT)
     Path(str(log)+".exit").write_text(f"{r.returncode}\n")
     w.writerow({"category":x["category"],"mode":x["mode"],"case":x["case"],"kind":kind,"trial":trial,"exit_code":r.returncode,"command":cmdstr,"log":str(log)});f.flush()
     if r.returncode:break
 return 0
if __name__=="__main__":raise SystemExit(main())
