"""Pair the measured R1/R12 policies with R2/R13 on one GPU allocation."""
import argparse
import csv
import hashlib
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys

parser = argparse.ArgumentParser()
parser.add_argument('out',type=Path)
parser.add_argument('--suite',choices=['focus','b','a','both'],default='focus')
parser.add_argument('--attention',choices=['r2','narrow'],default='r2')
parser.add_argument('--gemm',choices=['r13_keep','r13_strict','r13_float'],default='r13_keep')
args = parser.parse_args()
modes = {'b':('r1',args.attention), 'a':('r12_keep',args.gemm)}
cases = [f'{k}{i:02}' for k,n in [('b',28),('a',32)] if args.suite in (k,'both')
         for i in range(1,n+1)]
if args.suite=='focus':
    cases = 'b03 b13 b14 b15 b16 b18 b20 b24 b27 a09 a10 a11 a12 a13 a14 a15 a17 a18 a19 a20'.split()
cases = [c for c in cases if c[0] != 'b' or int(c[1:]) >= 25]
files = ['gemm.cu','gemm_device.cuh']+(['attn.cu'] if 'b' in {c[0] for c in cases} else [])
files += sorted({'hw4'+c[0] for c in cases})
for name in files+[f'testcases/{c}.case' for c in cases]:
    if not Path(name).is_file():
        parser.error('Missing '+name)
args.out.mkdir(parents=True)
with (args.out/'sha256.txt').open('w') as f:
    for name in files:
        print(hashlib.sha256(Path(name).read_bytes()).hexdigest(),name,file=f)

def run(case,mode,trial):
    key=case[0]
    env=os.environ.copy()
    for name in ['PP_GEMM_MODE','PP_ATTN_MODE','PP_GEMM_TRACE']:
        env.pop(name,None)
    env['PP_GEMM_MODE' if key=='a' else 'PP_ATTN_MODE']=mode
    path=args.out/f'{case}.{mode}.{trial}.log'
    with path.open('w') as f:
        try:
            rc=subprocess.run(['./hw4'+key,f'testcases/{case}.case'],env=env,stdout=f,
                              stderr=subprocess.STDOUT,timeout=180).returncode
        except subprocess.TimeoutExpired:
            rc=124
    s=path.read_text(errors='replace')
    hit=re.findall(r'^RESULT case=(\S+) status=(\S+).*?\btime_ms=([\d.eE+-]+)',s,re.M)
    status,ms='CHECK_LOG',None
    if len(hit)==1 and hit[0][0]==case:
        status,ms=hit[0][1],float(hit[0][2])
    raw.writerow([case,mode,trial,rc,status,ms,path.name])
    log.flush()
    if rc or status!='AC' or ms is None or not math.isfinite(ms) or ms<=0:
        print('FAIL-CLOSED',case,mode,trial,rc,status,flush=True)
        raise SystemExit(70)
    return ms

totals={}
failed=set()
with (args.out/'summary.csv').open('w',newline='') as summary,(args.out/'samples.csv').open('w',newline='') as log:
    raw=csv.writer(log)
    raw.writerow(['case','mode','trial','exit','status','ms','log'])
    out=csv.writer(summary)
    out.writerow(['case','base','candidate','base_ms','candidate_ms','ratio'])
    for case in cases:
        key=case[0]
        pair=modes[key]
        values={m:[] for m in pair}
        for trial,order in enumerate([pair,pair[::-1]],1):
            for m in order:
                values[m].append(run(case,m,trial))
        med=[statistics.median(values[m]) if None not in values[m] else None for m in pair]
        if None in med:
            failed.add(key)
        else:
            prev=totals.get(key,[0.,0.])
            totals[key]=[x+y for x,y in zip(prev,med)]
        row=[case,*pair,*med,med[1]/med[0] if None not in med else '']
        out.writerow(row)
        summary.flush()
        print(*row,flush=True)
for k in sorted({c[0] for c in cases}):
    if k in failed:
        print(k,'incomplete, inspect samples.csv')
    else:
        base,new=totals[k]
        print(k,args.suite,f'{base:.4f} -> {new:.4f} ms ({100*(new/base-1):+.2f}%)')
sys.exit(int(bool(failed)))
