#!/usr/bin/env python3
"""HW4 report sections 3,5,6,7. Run on GPU4 login node; one bounded Slurm job per invocation.
Usage: python3 scripts/spec_bench.py --out "$HOME/hw4-spec" [--stage all|public|sweeps|profile|history|amd]
No official judge, no changes to official inputs/headers, no production kernel edits.
"""
import argparse, csv, hashlib, json, math, os, pathlib, re, shutil, statistics, subprocess, sys, time
from pathlib import Path
from report_paths import find_ncu_report
from case_fields import set_optional_field

P=argparse.ArgumentParser(description=__doc__)
P.add_argument('--out',required=True,type=Path)
P.add_argument('--stage',choices=['all','nvidia','public','sweeps','profile','history','amd'],default='all')
P.add_argument('--starter',type=Path,default=Path('/work/share/pp26/hw4'))
P.add_argument('--trials',type=int,default=1,help='driver already runs 3 timed calls per invocation')
P.add_argument('--hip-src',type=Path,help='directory with the three student HIP files')
P.add_argument('--hip-base',type=Path,help='optional separate HIP baseline source directory; defaults to --hip-src with amd_base policy')
P.add_argument('--amd-base-all',action='store_true',help='compare baseline across all selected AMD cases instead of four focused shapes')
P.add_argument('--amd-vector-only',action='store_true',help='explicitly disable rocWMMA in disposable HIP build; record variant')
P.add_argument('--amd-all',action='store_true',help='run all 60 AMD public cases instead of two per category')
P.add_argument('--nvidia-results',type=Path,help='existing NVIDIA public_summary.csv, for separate AMD stage')
P.add_argument('--skip-ncu',action='store_true')
P.add_argument('--skip-nsys',action='store_true')
P.add_argument('--skip-phases',action='store_true',help='skip instrumented attention phase diagnostic')
P.add_argument('--case-timeout',type=int,default=270)
A=P.parse_args()
if A.trials<1 or not 1<=A.case_timeout<=270: P.error('invalid trials/timeout')
if os.getenv('SLURM_JOB_ID'): P.error('Run on the login node; this script schedules bounded individual GPU jobs')
ROOT=Path(__file__).resolve().parents[1]
A.out=A.out.resolve()
A.starter=A.starter.resolve()
A.out.mkdir(parents=True,exist_ok=False)
OUT=A.out
COURSE=OUT/'course'
shutil.copytree(A.starter,COURSE,symlinks=False)
ENV=os.environ.copy()
for k in list(ENV):
    if k.startswith(('PP_GEMM_','PP_ATTN_')): ENV.pop(k)
issues=[]
def capture(cmd,log,cwd=COURSE,env=ENV,timeout=None):
    log.parent.mkdir(parents=True,exist_ok=True)
    print(str(log.relative_to(OUT)),flush=True)
    with log.open('w') as f:
        try: rc=subprocess.run(list(map(str,cmd)),cwd=cwd,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=timeout).returncode
        except subprocess.TimeoutExpired: rc=124
        except OSError as e: print(e,file=f); rc=127
    log.with_suffix(log.suffix+'.exit').write_text(str(rc)+'\n')
    return rc
def gpu(cmd,log,amd=False,cwd=COURSE,env=ENV):
    p='amd' if amd else 'nvidia'
    return capture(['srun','--input=none','-p',p,'-N1','-n1','-c1','--gres=gpu:'+p+':1',
                    '-t','00:05:00','timeout',str(A.case_timeout),*cmd],log,cwd,env)
def need(rc,what):
    if rc: raise SystemExit(f'{what} failed ({rc}); evidence: {OUT}')
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''): h.update(chunk)
    return h.hexdigest()
def manifest(paths,target):
    target.write_text(''.join(f'{sha(p)}  {p}\n' for p in paths if p.is_file()))
def writecsv(path,rows,fields=None):
    rows=list(rows)
    with path.open('w',newline='') as f:
        if fields is None: fields=list(dict.fromkeys(k for r in rows for k in r))
        if fields:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def readtext(path): return path.read_text(errors='replace')
def kv(s): return dict(re.findall(r'(\w+)=([^\s]+)',s))
def finite(s):
    try:
        x=float(s);return x if math.isfinite(x) else None
    except (TypeError,ValueError): return None
def parse(log,rc,case,stage,mode,trial,amd=False):
    s=readtext(log)
    matches=re.findall(r'^RESULT\s+(.+)$',s,re.M)
    f=kv(matches[0]) if len(matches)==1 else {}
    head=re.search(r'^case\s+\S+:\s+(?:gemm|attention)\s+(.+)$',s,re.M)
    d=kv(head.group(1)) if head else {}
    dtype=re.search(r'\b(fp16|bf16|fp32|fp64)(?:->(fp16|bf16|fp32|fp64))?\b',head.group(1) if head else '',re.I)
    raw=re.findall(r'^run\s+(\d+):\s*([\d.eE+-]+)\s+ms,\s*max err\s+([\d.eE+-]+)',s,re.M)
    err=finite(f.get('err'));tol=finite(d.get('tol'));ms=finite(f.get('time_ms'));limit=finite(f.get('limit_ms'))
    ws=finite(f.get('workspace_mib'))
    errors=[finite(x[2]) for x in raw]
    numeric_ok=err is not None and tol is not None and err<=tol and len(raw)==3 and all(e is not None and e<=tol for e in errors)
    status=f.get('status','MISSING') if len(matches)==1 else 'MISSING'
    if not amd and status=='AC' and (limit is None or ms is None or ms>limit): status='CHECK_LIMIT'
    # AMD uses RTX time limits: a timing-only TLE is not numerical failure.
    exit_ok=rc==0 or (amd and rc==1 and status=='TLE')
    ok=(exit_ok and numeric_ok and ms is not None and ms>0 and
        ws is not None and 0<=ws<=(4096 if case.startswith('a') or stage in ('tol','skinny') else 1024)
        and (status=='AC' or (amd and status=='TLE')))
    row=dict(stage=stage,case=case,mode=mode,trial=trial,exit=rc,status=status,ok=int(ok),
             numerical_ok=int(numeric_ok),ms=ms,err=err,tol=tol,limit_ms=limit,workspace_mib=ws,
             dtype=dtype.group(1).lower() if dtype else '',outdtype=(dtype.group(2) or dtype.group(1)).lower() if dtype else '',
             paths='|'.join(dict.fromkeys(re.findall(r'PP_(?:GEMM|ATTN)\s+path=(\S+)',s))),log=str(log.relative_to(OUT)))
    for key in ('M','N','K','batch','lda','ldb','ldc','op','alpha','beta','B','Nq','Nkv','D','causal','scale'):
        row[key]=d.get(key,'')
    for n,t,e in raw: row['run'+n+'_ms']=t;row['run'+n+'_err']=e
    return row
def enrich(r):
    sizes={'fp16':2,'bf16':2,'fp32':4,'fp64':8}
    try:
        a=sizes[r['dtype']];c=sizes[r['outdtype']]
        if r['M']:
            m,n,k,b=map(int,(r['M'],r['N'],r['K'],r['batch']))
            flops=2*m*n*k*b
            # Logical compulsory bytes, not measured DRAM traffic; padding and scratch excluded.
            bytes_=b*(a*(m*k+k*n)+c*m*n*(1+(float(r['beta'])!=0)))
        else:
            b,q,k,d=map(int,(r['B'],r['Nq'],r['Nkv'],r['D']))
            pairs=q*k if int(r['causal'])==0 else q*k-q*(q-1)//2
            flops=4*b*pairs*d
            bytes_=a*b*(2*q+2*k)*d
        r.update(useful_flops=flops,logical_bytes=bytes_,arithmetic_intensity=flops/bytes_)
        if r['ms'] and r['ms']>0:
            r.update(effective_tflops=flops/(r['ms']*1e9),logical_gbs=bytes_/(r['ms']*1e6))
    except (ValueError,TypeError,KeyError,ZeroDivisionError): pass
    return r
def group(case):
    if re.fullmatch(r'a\d\d',case):
        return 'A'+str((int(case[1:])-1)//4+1)
    if re.fullmatch(r'b\d\d',case):
        i=int(case[1:]);return 'B'+str(1 if i<=4 else 2 if i<=12 else 3 if i<=16 else 4 if i<=20 else 5 if i<=24 else 6)
    return ''
def summary(rows,path):
    buckets={}
    for r in rows:
        buckets.setdefault((r['stage'],r['case'],r['mode']),[]).append(r)
    out=[]
    for _,rs in buckets.items():
        r=dict(rs[0]);r['trials']=len(rs);r['passed_trials']=sum(x['ok'] for x in rs)
        r['category']=group(r['case'])
        times=[x['ms'] for x in rs if x['ok']]
        r['ms']=statistics.median(times) if len(times)==len(rs) else None
        r['mad_ms']=statistics.median(abs(t-r['ms']) for t in times) if r['ms'] is not None else None
        es=[x['err'] for x in rs if x['err'] is not None];r['err']=max(es) if es else None
        for key in ('effective_tflops','logical_gbs'): r.pop(key,None)
        out.append(enrich(r))
    writecsv(path,out)
    return out
def mode_env(key,mode,trace=False):
    e=ENV.copy();prefix='PP_GEMM' if key=='a' else 'PP_ATTN'
    if mode!='default':e[prefix+'_MODE']=mode
    if trace:e[prefix+'_TRACE']='1'
    return e
def amd_build_targets(): return ('hw4a','hw4b')
def amd_executables(hip): return (hip/'hw4a',hip/'hw4b')
def executable(key,amd=False): return './hw4'+key
def amd_policy(mode,separate_base=False):
    return 'amd_base' if mode=='amd_base' and not separate_base else 'default'
def test(case,path,stage,mode='default',trial=1,trace=False,amd=False,cwd=COURSE,env_mode=None):
    key='a' if stage in ('tol','skinny') else case[0]
    label=stage+('_trace' if trace else '')
    log=OUT/'raw'/label/f'{case}.{mode}.{trial}.log'
    exe=executable(key,amd)
    run_mode=env_mode if env_mode is not None else ('default' if amd else mode)
    rc=gpu([exe,str(path)],log,amd,cwd,mode_env(key,run_mode,trace))
    row=enrich(parse(log,rc,case,stage,mode,trial,amd))
    # Custom input case identifier may be derived from file name by driver.
    actual=re.findall(r'^RESULT case=(\S+)',readtext(log),re.M)
    row['driver_case']='|'.join(actual)
    if actual!=[case]:row['ok']=0
    # Validate the generated descriptor in the actual driver, not only the file.
    if stage=='tol':
        target_tol=float(('1e-2','3e-3','1e-3','3e-4','1e-4','1e-5','1e-6','1e-8','1e-10','1e-12')[int(case[-2:])])
        if (row['M'],row['N'],row['K'])!=('8192','8192','8192') or row['tol']!=target_tol:row['ok']=0;row['descriptor_mismatch']=1
    if stage=='skinny':
        n=int(case[-3:])
        if (row['M'],row['N'],row['K'],row['ldb'],row['ldc'])!=('16384',str(n),'16384',str(n),str(n)):row['ok']=0;row['descriptor_mismatch']=1
    return row
def save_stage(stage,rows):
    writecsv(OUT/(stage+'_samples.csv'),rows)
    ss=summary(rows,OUT/(stage+'_summary.csv'))
    if not rows or any(not r['ok'] for r in rows): issues.append(stage)
    return ss
CASES=[f'a{i:02}' for i in range(1,33)]+[f'b{i:02}' for i in range(1,29)]
def casefile(c):return COURSE/'testcases'/f'{c}.case'
def replace_field(s,key,value):
    # Match documented key/value records, never silently generate wrong shape.
    pat=r'(?im)(?<![\w])('+re.escape(key)+r'["\']?\s*(?:[:=]\s*|\s+))([^\s,#;}]+)'
    s,n=re.subn(pat,lambda m:m.group(1)+str(value),s)
    if n!=1:raise ValueError(f'expected one {key} field, got {n}; inspect starter README/case syntax')
    return s
def rename_case(s,old,new):
    # Some case files contain an explicit name; if absent the driver uses the file stem.
    return re.sub(r'(?m)(?<![\w])'+re.escape(old)+r'(?![\w])',new,s)
def sweep_files():
    dest=OUT/'custom_cases';dest.mkdir()
    try:
        square=readtext(casefile('a14'))
        for i,tol in enumerate(('1e-2','3e-3','1e-3','3e-4','1e-4','1e-5','1e-6','1e-8','1e-10','1e-12')):
            c=f'a_tol{i:02}';s=rename_case(replace_field(square,'tol',tol),'a14',c)
            p=dest/(c+'.case');p.write_text(s);yield c,p,'tol'
        skinny=readtext(casefile('a22'))
        for n in (1,2,4,8,16,32,64,128,256):
            c=f'a_skinny{n:03}';s=skinny
            s=replace_field(s,'N',n)
            for k in ('ldb','ldc'):s=set_optional_field(s,k,n)
            s=rename_case(s,'a22',c);p=dest/(c+'.case');p.write_text(s);yield c,p,'skinny'
    except ValueError as e:
        (OUT/'sweep_format_error.txt').write_text(str(e)+'\n')
        issues.append('sweep_case_format')
def profile(case,tool,amd=False,cwd=COURSE,mode='default'):
    key=case[0];folder=OUT/'profiles'/('amd' if amd else 'nvidia')/case/mode;folder.mkdir(parents=True,exist_ok=True)
    exe=executable(key,amd)
    arg=str(casefile(case));e=mode_env(key,mode,True)
    if tool=='ncu':
        # Match student kernels (not input generators/reference kernels). Full report retained.
        # Kernel selection can be overridden for local profiler naming/version differences.
        names={'a02':'tma_tiles|crt_pipe|tensor_kernel|ptx|native','a09':'crt_pipe','a14':'crt_pipe','a22':'skinny16',
               'b13':'bulk::attend|native_pipe|forward','b15':'bulk::attend|native_pipe|forward','b21':'forward|native_pipe|bulk::attend'}
        filt=os.environ.get('NCU_KERNEL_REGEX_'+case.upper(), 'regex:.*('+names.get(case,'tma_tiles|crt_pipe|mixed_pipe|skinny16|forward|native_pipe|bulk::attend')+').*')
        # skip/launch count are configurable; default collect up to 12 matching launches.
        cmd=['ncu','--target-processes','all','--kernel-name-base','demangled','--kernel-name',filt,
             '--launch-count',os.environ.get('NCU_LAUNCH_COUNT','1'),'--section','SpeedOfLight',
             '--section','Occupancy','--section','MemoryWorkloadAnalysis','--section','ComputeWorkloadAnalysis',
             '--section','LaunchStats','--force-overwrite','-o',str(folder/'capture'),exe,arg]
    elif tool=='nsys':
        cmd=['nsys','profile','--trace=cuda,nvtx,osrt','--sample=none','--force-overwrite=true',
             '-o',str(folder/'capture'),exe,arg]
    else:
        cmd=['rocprofv3','--kernel-trace','--hip-trace','--output-format','csv','--output-directory',str(folder),'--',exe,arg]
    rc=gpu(cmd,folder/(tool+'.log'),amd,cwd,e)
    if rc:issues.append(f'{tool}:{case}');return
    if tool=='ncu':
        report=find_ncu_report(folder/'capture')
        if report is None:
            issues.append(f'ncu:report:{case}')
            return
        rc=capture(['ncu','--import',str(report),'--page','raw','--csv'],folder/'ncu_metrics.csv')
    elif tool=='nsys':
        rc=capture(['nsys','stats','--report','cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_api_sum','--format','csv',
                    str(folder/'capture.nsys-rep')],folder/'nsys_stats.csv')
    if rc:issues.append(f'{tool}:export:{case}')
# Record environment and exact source; do not alter official driver/header inputs.
(OUT/'revision.txt').write_text(subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True))
capture(['git','-C',str(ROOT),'status','--short'],OUT/'git_status.txt')
manifest([COURSE/x for x in ('pp_gemm.h','pp_attn.h','driver_gemm.cu','driver_attn.cu','driver_common.cuh','Makefile')]+[casefile(c) for c in CASES],OUT/'official_inputs.sha256')
if A.stage!='amd':
    need(capture([sys.executable,ROOT/'scripts/package_hw4a.py','--out',COURSE,'--with-attn'],OUT/'package.log'),'package')
    need(capture([sys.executable,ROOT/'scripts/package_hw4a.py','--out',COURSE,'--with-attn','--check'],OUT/'package_check.log'),'package check')
    need(capture(['make','-B','hw4a','hw4b'],OUT/'build.log'),'CUDA build (load cuda/13.3 first)')
    manifest([COURSE/x for x in ('gemm.cu','gemm_device.cuh','attn.cu','hw4a','hw4b')],OUT/'nvidia_sources.sha256')
    gpu(['bash','-c','hostname; nvidia-smi -q; nvcc --version; ncu --version; nsys --version'],OUT/'nvidia_environment.log')
if A.stage in ('all','nvidia','public'):
    rows=[];traces=[]
    for c in CASES:
        for t in range(1,A.trials+1):
            rows.append(test(c,casefile(c),'public',trial=t))
            writecsv(OUT/'public_samples.csv',rows)
        traces.append(test(c,casefile(c),'public',trace=True))
        writecsv(OUT/'public_trace.csv',traces)
    ss=save_stage('public',rows)
    # Associate independent default-path trace; never mix trace timing into speed.
    for r in ss:
        r['paths']=next(x['paths'] for x in traces if x['case']==r['case'])
    writecsv(OUT/'public_summary.csv',ss)
    if any(not r['ok'] for r in traces):issues.append('public_trace')
    cat=[]
    for g in [f'A{i}' for i in range(1,9)]+[f'B{i}' for i in range(1,7)]+['Attention','GEMM']:
        rr=[r for r in ss if (r['category']==g or (g=='Attention' and r['case'][0]=='b') or (g=='GEMM' and r['case'][0]=='a'))]
        passed=[r for r in rr if r['ms'] is not None]
        total=sum(r['ms'] for r in passed) if passed and len(passed)==len(rr) else None
        flop=sum(r.get('useful_flops',0) for r in passed);bytes_=sum(r.get('logical_bytes',0) for r in passed)
        cat.append(dict(category=g,cases=len(rr),passed=len(passed),median_sum_ms=total,
            effective_tflops=flop/(total*1e9) if total else None,logical_gbs=bytes_/(total*1e6) if total else None))
    writecsv(OUT/'category_totals.csv',cat)
    if capture([sys.executable,ROOT/'scripts/spec_plots.py',OUT],OUT/'plot_public.log'):issues.append('plots_public')
if A.stage in ('all','nvidia','sweeps'):
    rows=[];traces=[]
    for c,p,stage in sweep_files():
        for t in range(1,A.trials+1):rows.append(test(c,p,stage,trial=t))
        traces.append(test(c,p,stage,trace=True))
        writecsv(OUT/'sweep_samples.csv',rows);writecsv(OUT/'sweep_trace.csv',traces)
    ss=save_stage('sweep',rows)
    for r in ss:r['paths']=next(x['paths'] for x in traces if x['case']==r['case'])
    writecsv(OUT/'sweep_summary.csv',ss)
    if capture([sys.executable,ROOT/'scripts/spec_plots.py',OUT],OUT/'plot_sweep.log'):issues.append('plots_sweep')
if A.stage in ('all','nvidia','profile'):
    # Square low, FP32-level, strict/wide, skinny; large and few-query attention.
    # Override after inspecting public headers if the course changes cases.
    targets=os.environ.get('SPEC_PROFILE_CASES','a02 a09 a14 a22 b13 b15 b21').split()
    for c in targets:
        if not A.skip_ncu:profile(c,'ncu')
        if not A.skip_nsys:profile(c,'nsys')
    if not A.skip_phases:
        diag=OUT/'phase_course';shutil.copytree(COURSE,diag)
        (diag/'attn.cu').unlink()
        rc=capture([sys.executable,ROOT/'scripts/spec_attn_phases.py',COURSE/'attn.cu',diag/'attn.cu'],OUT/'phase_generate.log')
        if not rc:rc=capture(['make','-B','hw4b'],OUT/'phase_build.log',diag)
        if rc:issues.append('phase_build')
        else:
            manifest([diag/'attn.cu',diag/'hw4b'],OUT/'phase_sources.sha256')
            phase_rows=[]
            for c in ('b13','b21'):
                log=OUT/'raw'/'phases'/f'{c}.log'
                rc=gpu(['./hw4b',str(casefile(c))],log,cwd=diag,env=mode_env('b','default',True))
                check=parse(log,rc,c,'phase','default',1)
                found=0
                for m in re.findall(r'^SPEC_PHASE (.+)$',readtext(log),re.M):
                    f=kv(m);total=int(f['total']);qk=int(f['qk']);pv=int(f['pv']);both=int(f['combined']);gemm=qk+pv+both
                    if int(f.get('bad_clock','0')) or total<=0 or gemm>total:issues.append('phase_invalid:'+c);continue
                    found+=1
                    phase_rows.append(dict(case=c,kernel=f['kernel'],warp_leaders=int(f['warps']),total_cycles=total,qk_cycles=qk,pv_cycles=pv,combined_cycles=both,non_gemm_cycles=total-gemm,gemm_fraction=gemm/total,non_gemm_fraction=1-gemm/total,numerical_ok=check['numerical_ok'],instrumented_status=check['status'],path=check['paths'],log=str(log.relative_to(OUT))))
                if not found or not check['numerical_ok']:issues.append('phase:'+c)
            writecsv(OUT/'attention_phase_cycles.csv',phase_rows)
if A.stage in ('all','nvidia','history'):
    # Same corrected binary, explicit historical modes. This is a policy comparison,
    # not a reconstruction of historical source binaries.
    rows=[]
    for c in ('b13','b14','b15','b16','b18','b19','b20','b27'):
        for t in range(1,A.trials+1):
            modes=['r3','r5','default']
            for mode in modes if t%2 else reversed(modes):rows.append(test(c,casefile(c),'history',mode,t))
        writecsv(OUT/'history_samples.csv',rows)
    save_stage('history',rows)
    if not A.skip_ncu:
        for m in ('r3','r5'):profile('b13','ncu',mode=m)
    if not A.skip_nsys:
        for m in ('r3','r5'):profile('b13','nsys',mode=m)
if A.stage in ('all','amd'):
    if not A.hip_src and (ROOT/'hip/gemm.hip').is_file():A.hip_src=ROOT/'hip'
    if not A.hip_src:
        (OUT/'amd_missing.txt').write_text('Supply --hip-src containing gemm.hip, gemm_device_hip.h, attn.hip. No CUDA-to-HIP performance is fabricated.\n')
        issues.append('amd_sources_missing')
    else:
        base_src=A.hip_base or A.hip_src
        names=('gemm.hip','gemm_device_hip.h','attn.hip')
        rows=[];traces=[]
        amd_cases=CASES if A.amd_all else [f'a{i:02}' for i in (1,2,5,8,9,10,13,14,17,20,21,22,25,27,29,32)]+[f'b{i:02}' for i in (1,4,6,8,13,15,17,18,21,24,25,27)]
        (OUT/'amd_case_selection.txt').write_text(' '.join(amd_cases)+'\n')
        shutil.copy2(ROOT/'SPEC_AMD_PREDICTIONS.md',OUT/'amd_predictions_before_run.md')
        for mode,src in [('amd_final',A.hip_src),('amd_base',base_src)]:
            if not src:continue
            src=src.resolve();hip=COURSE/'hip'
            for name in names:
                if not (src/name).is_file():raise SystemExit('missing HIP source '+str(src/name))
                shutil.copy2(src/name,hip/name)
            if A.amd_vector_only:
                p=hip/'gemm_device_hip.h';p.write_text('#define PP_AMD_DISABLE_WMMA 1\n'+p.read_text())
            manifest([hip/name for name in names],OUT/(mode+'_sources.sha256'))
            if gpu(['make','-B',*amd_build_targets()],OUT/(mode+'_build.log'),True,hip):
                issues.append(mode+'_build');continue
            manifest(amd_executables(hip),OUT/(mode+'_binaries.sha256'))
            gpu(['bash','-c','hostname; rocminfo; hipcc --version; rocprofv3 --version'],OUT/(mode+'_environment.log'),True,hip)
            # Default: two public cases per category. --amd-all extends coverage.
            selected=amd_cases if mode=='amd_final' or A.amd_base_all else [c for c in ('a21','a22','b21','b24') if c in amd_cases]
            for c in selected:
                for t in range(1,A.trials+1):
                    # A same-source comparison selects policy via PP_*_MODE; a
                    # separately supplied baseline tree is tested in its default mode.
                    policy=amd_policy(mode,A.hip_base is not None)
                    rows.append(test(c,casefile(c),'amd',mode,t,amd=True,cwd=hip,env_mode=policy))
                policy=amd_policy(mode,A.hip_base is not None)
                traces.append(test(c,casefile(c),'amd',mode,trace=True,amd=True,cwd=hip,env_mode=policy))
                writecsv(OUT/'amd_samples.csv',rows);writecsv(OUT/'amd_trace.csv',traces)
            if mode=='amd_final':
                for c in ('a14','b13'):profile(c,'rocprofv3',True,hip)
        ss=save_stage('amd',rows)
        for r in ss:r['paths']=next(x['paths'] for x in traces if x['case']==r['case'] and x['mode']==r['mode'])
        writecsv(OUT/'amd_summary.csv',ss)
        if any(not r['ok'] or not r['paths'] for r in traces):issues.append('amd_trace')
        final={r['case']:r for r in ss if r['mode']=='amd_final'};base={r['case']:r for r in ss if r['mode']=='amd_base'}
        pairs=[]
        for c in sorted(final.keys()&base.keys()):
            a,b=final[c],base[c];at,bt=a['ms'],b['ms']
            pairs.append(dict(case=c,base_path=b['paths'],final_path=a['paths'],base_ms=bt,final_ms=at,speedup=bt/at if at and bt else None,base_error=b['err'],final_error=a['err']))
        writecsv(OUT/'amd_optimization.csv',pairs)
        if not pairs:issues.append('amd_optimization_missing')
        nv=A.nvidia_results or OUT/'public_summary.csv'
        if not nv.is_file() and (ROOT/'results/spec-final/nvidia/public_summary.csv').is_file():nv=ROOT/'results/spec-final/nvidia/public_summary.csv'
        if nv.is_file():
            other={r['case']:r for r in csv.DictReader(nv.open())};comparison=[]
            for r in ss:
                n=other.get(r['case'],{});nt=finite(n.get('ms'));at=r['ms']
                comparison.append(dict(case=r['case'],category=r['category'],amd_mode=r['mode'],nvidia_ms=nt,amd_ms=at,amd_over_nvidia=at/nt if at and nt else None,nvidia_path=n.get('paths'),amd_path=r['paths'],nvidia_err=n.get('err'),amd_err=r['err'],nvidia_effective_tflops=n.get('effective_tflops'),amd_effective_tflops=r.get('effective_tflops'),nvidia_logical_gbs=n.get('logical_gbs'),amd_logical_gbs=r.get('logical_gbs'),nvidia_logical_bw_fraction=finite(n.get('logical_gbs'))/1792 if finite(n.get('logical_gbs')) is not None else None,amd_logical_bw_fraction=r['logical_gbs']/640 if r.get('logical_gbs') is not None else None,amd_peak_tflops=191. if 'amd_wmma' in r['paths'] else 1.5 if r['paths'].startswith(('amd_fp64','amd_wave32')) else None,amd_useful_over_peak=r['effective_tflops']/(191. if 'amd_wmma' in r['paths'] else 1.5) if r.get('effective_tflops') is not None and ('amd_wmma' in r['paths'] or r['paths'].startswith(('amd_fp64','amd_wave32'))) else None))
            writecsv(OUT/'cross_gpu.csv',comparison)
(OUT/'issues.json').write_text(json.dumps(issues,indent=2)+'\n')
print('Evidence:',OUT,'issues:',issues,flush=True)
sys.exit(bool(issues))