"""Compare two GEMM and attention policies on one GPU allocation."""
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
compare=parser.add_mutually_exclusive_group()
compare.add_argument('--arch',action='store_true',help='R13 vs R15 and R3 vs R4')
compare.add_argument('--next',action='store_true',help='R15 vs R16, R4 vs R5')
compare.add_argument('--r17',action='store_true',help='R16 vs R17, R5 vs R6')
compare.add_argument('--r18',action='store_true',help='R17 vs R18, R5 vs R7')
compare.add_argument('--r19',action='store_true',help='R18 vs default R19, R5 vs default R8')
compare.add_argument('--qk',action='store_true',help='R5 vs R8 with half QK and float PV on long sequences')
compare.add_argument('--safe',action='store_true',help='R5 vs R8 with unchanged native math')
compare.add_argument('--panels',action='store_true',help='R7 fixed softmax with 64 vs 128 keys on D=64')
compare.add_argument('--stages',action='store_true',help='R17 two vs three stages, CRT cases only')
parser.add_argument('--trials',type=int,default=None)
args = parser.parse_args()
latest=args.r19 or args.qk or args.safe
current=latest or args.r17 or args.stages or args.r18 or args.panels
paired=args.arch or args.next or current
if args.trials is None:
    args.trials=6 if paired else 2
if args.trials<2 or args.trials%2:
    parser.error('Choose an even number of trials >= 2')
if paired and (args.gemm!='r13_keep' or args.attention!='r2'):
    parser.error('This comparison selects its own modes')
modes = {'b':('r1',args.attention), 'a':('r12_keep',args.gemm)}
if args.arch:
    modes={'a':('r13_keep','r15_keep'),'b':('r3','r4')}
if args.next:
    modes={'a':('r15_keep','r16_keep'),'b':('r4','r5')}
if current:
    modes={'a':('r17_two' if args.stages else 'r16_keep','r17_keep'),'b':('r5','r6')}
if latest or args.r18 or args.panels:
    modes={'a':('r17_keep','r18_keep'),'b':('r7_narrow' if args.panels else 'r5','r7')}
if latest:
    modes={'a':('r18_keep','r19_keep'),'b':('r5','r8_qk' if args.qk else 'r8_safe' if args.safe else 'r8')}
cases = [f'{k}{i:02}' for k,n in [('b',28),('a',32)] if args.suite in (k,'both')
         for i in range(1,n+1)]
if args.suite=='focus':
    cases = 'b03 b13 b14 b15 b16 b18 b20 b24 b27 a09 a10 a11 a12 a13 a14 a15 a17 a18 a19 a20'.split()
    if args.next or current:
        cases.extend(['a02','a05','a06','a08'])
    if paired:
        cases.extend(['a16','a22','a27'])
if args.qk or args.safe:
    if args.suite!='focus':
        parser.error('Use --qk or --safe with the default focus suite')
    cases=['b13','b14','b15','b16'] if args.qk else [f'b{i:02}' for i in range(1,29)]
if args.r19 and args.suite=='focus':
    cases.extend(['b11','b12','b19'])
if args.panels:
    if args.suite!='focus':
        parser.error('--panels only supports the default focus suite')
    cases=['b14','b15']
if args.stages:
    if args.suite!='focus':
        parser.error('--stages only supports the default focus suite')
    cases=[f'a{i:02}' for i in range(9,21) if i!=16]
files = ['gemm.cu','gemm_device.cuh']+(['attn.cu'] if 'b' in {c[0] for c in cases} else [])
files += sorted({'hw4'+c[0] for c in cases})
files += [f'testcases/{c}.case' for c in cases]
for name in files:
    if not Path(name).is_file():
        parser.error('Missing '+name)
args.out.mkdir(parents=True)
with (args.out/'sha256.txt').open('w') as f:
    for name in files:
        print(hashlib.sha256(Path(name).read_bytes()).hexdigest(),name,file=f)

def run(case,mode,trial):
    key=case[0]
    env=os.environ.copy()
    for name in ['PP_GEMM_MODE','PP_ATTN_MODE','PP_GEMM_TRACE','PP_ATTN_TRACE']:
        env.pop(name,None)
    if not args.r19 or mode!=modes[key][1]:
        env['PP_GEMM_MODE' if key=='a' else 'PP_ATTN_MODE']=mode
    if trial=='trace':
        env['PP_GEMM_TRACE' if key=='a' else 'PP_ATTN_TRACE']='1'
    path=args.out/f'{case}.{mode}.{trial}.log'
    with path.open('w') as f:
        try:
            rc=subprocess.run(['./hw4'+key,f'testcases/{case}.case'],env=env,stdout=f,
                              stderr=subprocess.STDOUT,timeout=180).returncode
        except subprocess.TimeoutExpired:
            rc=124
    s=path.read_text(errors='replace')
    if trial=='trace':
        paths=set(re.findall(r'PP_(?:ATTN|GEMM) path=(\w+)',s))
        result=re.findall(r'^RESULT case=(\S+) status=(\S+)',s,re.M)
        if rc!=0 or result!=[(case,'AC')]:
            print('FAIL-CLOSED TRACE',case,mode,rc,result,flush=True)
            raise SystemExit(70)
        return paths
    hit=re.findall(r'^RESULT case=(\S+) status=(\S+).*?\btime_ms=([\d.eE+-]+)',s,re.M)
    status,ms='CHECK_LOG',None
    if len(hit)==1 and hit[0][0]==case:
        try:
            status,ms=hit[0][1],float(hit[0][2])
        except ValueError:
            pass
    raw.writerow([case,mode,trial,rc,status,ms,path.name])
    log.flush()
    if rc or status!='AC' or ms is None or not math.isfinite(ms) or ms<=0:
        print('FAIL-CLOSED',case,mode,trial,rc,status,flush=True)
        raise SystemExit(70)
    return ms

totals={}
failed=set()
route_errors=[]
expected={'b13','b14','b15','b16','a09','a10','a11','a12','a14','a17','a20','a22'}
new_paths={'a02':{'r16_native'},'a05':{'r16_half'},'a06':{'r16_half','r16_scaled'},
           'a08':{'r16_half_seg'},'a22':{'r14_skinny16'}}
for i in range(9,21):
    if i!=16:
        new_paths[f'a{i:02}']={'r16_medium' if i<=12 else 'r16_strict'}
for i in range(13,17):
    new_paths[f'b{i:02}']={'r5_bulk'}
if current:
    new_paths['a06']={'r17_scaled'}
    for i in range(9,21):
        if i!=16:
            new_paths[f'a{i:02}']={'r17_three'}
    for i in range(13,17):
        new_paths[f'b{i:02}']={'r6_stagger'}
if latest or args.r18 or args.panels:
    for i in range(9,21):
        if i!=16:
            new_paths[f'a{i:02}']={'r18_wide'}
    for i in (13,16):
        new_paths[f'b{i:02}']={'r7_fixed64'}
    for i in (14,15):
        new_paths[f'b{i:02}']={'r7_fixed128'}
    for i in (18,19,20,27):
        new_paths[f'b{i:02}']={'r7_split16'}
    for i in (5,6):
        new_paths[f'a{i:02}'].add('r18_int8')
    new_paths['a27']={'r18_padded'}
if latest:
    for i in (5,6):
        new_paths[f'a{i:02}']={'r19_int8'}
    for i in (11,12):
        new_paths[f'b{i:02}']={'r5_bulk'}
    for i in range(13,17):
        new_paths[f'b{i:02}']={'r8_qk' if args.qk else 'r5_bulk' if args.safe else 'r8_half'}
    for i in (18,19,20):
        new_paths[f'b{i:02}']={'r8_split16'}
    new_paths['b27']={'r8_tf32'}
if args.next or current:
    expected=set(new_paths)
with (args.out/'summary.csv').open('w',newline='') as summary,(args.out/'samples.csv').open('w',newline='') as log:
    raw=csv.writer(log)
    raw.writerow(['case','mode','trial','exit','status','ms','log'])
    out=csv.writer(summary)
    out.writerow(['case','base','candidate','base_ms','candidate_ms','ratio','base_mad_ms','candidate_mad_ms','trace_paths'])
    for case in cases:
        key=case[0]
        pair=modes[key]
        values={m:[] for m in pair}
        for trial in range(1,args.trials+1):
            order=pair if trial%2 else pair[::-1]
            for m in order:
                values[m].append(run(case,m,trial))
        med=[statistics.median(values[m]) if None not in values[m] else None for m in pair]
        if None in med:
            failed.add(key)
        else:
            prev=totals.get(key,[0.,0.])
            totals[key]=[x+y for x,y in zip(prev,med)]
        row=[case,*pair,*med,med[1]/med[0] if None not in med else '']
        for m,x in zip(pair,med):
            row.append(statistics.median(abs(v-x) for v in values[m]) if x is not None else '')
        if paired and case in expected:
            paths=run(case,pair[1],'trace')
            allowed=({'r4_bulk'} if key=='b' else {'r14_skinny16'} if case=='a22' else
                     {'r15_mixed'} if int(case[1:])<=12 else {'r15_compact','r15_radius'})
            if args.next or current: allowed=new_paths[case]
            if latest and case in ('b13','b14','b15','b16') and run(case,pair[0],'trace')!={'r5_bulk'}:
                route_errors.append(case+'-control')
            if args.panels and run(case,pair[0],'trace')!={'r7_fixed64'}:
                route_errors.append(case+'-control')
            if args.stages and run(case,pair[0],'trace')!={'r17_two'}:
                route_errors.append(case+'-control')
            if args.r18 and case in ('a05','a06') and paths and paths!={'r18_int8'}:
                print(case,'INT8 guard declined or kernel unavailable, inspect trace')
            if len(paths)!=1 or not paths<=allowed:
                route_errors.append(case)
            row.append('|'.join(sorted(paths)) or 'CHECK_LOG')
        else:
            row.append('')
        out.writerow(row)
        summary.flush()
        print(*row,flush=True)
for k in sorted({c[0] for c in cases}):
    if k in failed:
        print(k,'incomplete, inspect samples.csv')
    else:
        base,new=totals[k]
        print(k,args.suite,f'{base:.4f} -> {new:.4f} ms ({100*(new/base-1):+.2f}%)')
        if paired and (args.suite!='focus' or args.safe):
            target=150 if k=='a' else 30
            print(k,'below',target,'ms',new<target)
if route_errors:
    print('Inspect candidate trace logs for fallback or failed launch:',*route_errors)
sys.exit(int(bool(failed or route_errors)))
