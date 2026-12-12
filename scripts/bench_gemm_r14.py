"""GPU4 GEMM comparison. Use a fresh directory in a GPU allocation."""
import argparse
import csv
import hashlib
import math
import os
from pathlib import Path
import re
import statistics
import subprocess

parser=argparse.ArgumentParser()
parser.add_argument('out',type=Path)
parser.add_argument('--base',choices=['r13_keep','none'],default='r13_keep')
parser.add_argument('--candidate',choices=['r14_keep','r14_strict','r14_float','r14_skinny'],default='r14_keep')
parser.add_argument('--focus',action='store_true')
args=parser.parse_args()
cases=[f'a{i:02d}' for i in range(1,33)]
if args.focus:
    cases=cases[8:20]+['a22']
modes=[args.candidate] if args.base=='none' else [args.base,args.candidate]
files=['hw4a','gemm_device.cuh','gemm.cu']+[f'testcases/{c}.case' for c in cases]
for name in files:
    if not Path(name).is_file():
        parser.error('Missing '+name)
args.out.mkdir(parents=True,exist_ok=False)
with (args.out/'sha256.txt').open('w') as f:
    for name in files:
        print(hashlib.sha256(Path(name).read_bytes()).hexdigest(),name,file=f)

def run(case,mode,trial):
    env=os.environ.copy()
    for name in ['PP_GEMM_MODE','PP_GEMM_TRACE','PP_ATTN_MODE']:
        env.pop(name,None)
    if mode!='r14_keep':  # Test the actual unset default.
        env['PP_GEMM_MODE']=mode
    path=args.out/f'{case}.{mode}.{trial}.log'
    with path.open('w') as log:
        try:
            rc=subprocess.run(['./hw4a',f'testcases/{case}.case'],env=env,
                              timeout=180,stdout=log,stderr=subprocess.STDOUT).returncode
        except subprocess.TimeoutExpired:
            rc=124
    lines=[line for line in path.read_text(errors='replace').splitlines() if line.startswith('RESULT ')]
    fields=dict(re.findall(r'(\w+)=(\S+)',lines[0])) if len(lines)==1 else {}
    status=fields.get('status','MISSING') if fields.get('case')==case else 'CHECK_LOG'
    try:
        ms=float(fields.get('time_ms','nan'))
    except ValueError:
        ms=math.nan
    ok=rc==0 and status=='AC' and math.isfinite(ms) and ms>0
    raw.writerow([case,mode,trial,rc,status,ms,fields.get('err'),fields.get('limit_ms'),
                  fields.get('workspace_mib'),path.name])
    samples.flush()
    return ms if ok else None

totals={m:[] for m in modes}
with (args.out/'samples.csv').open('w',newline='') as samples,(args.out/'summary.csv').open('w',newline='') as summary:
    raw=csv.writer(samples)
    raw.writerow(['case','mode','trial','exit','status','ms','err','limit_ms','workspace_mib','log'])
    out=csv.writer(summary)
    out.writerow(['case']+[m+'_ms' for m in modes]+['candidate_over_base'])
    for case in cases:
        rows={m:[] for m in modes}
        for trial,order in enumerate((modes,modes[::-1]),1):
            for m in order:
                rows[m].append(run(case,m,trial))
        med=[]
        for m in modes:
            x=statistics.median(rows[m]) if None not in rows[m] else None
            med.append(x)
            if x is not None: totals[m].append(x)
        ratio=med[1]/med[0] if len(med)==2 and None not in med else None
        out.writerow([case,*med,ratio])
        summary.flush()
        print(case,*med,flush=True)
with (args.out/'totals.txt').open('w') as f:
    for m,series in totals.items():
        result=f'{m} {len(series)}/{len(cases)} complete'
        if len(series)==len(cases):
            t=sum(series)
            result+=f', sum {t:.4f} ms'
            if not args.focus: result+=f', below 150 ms: {t<150}'
        print(result)
        print(result,file=f)
raise SystemExit(int(any(len(t)!=len(cases) for t in totals.values())))
