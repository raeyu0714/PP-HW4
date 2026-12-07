#!/usr/bin/env python3
"""CPU-only synthetic tests for isolated R5 fail-fast orchestration."""
import json, os, subprocess, sys, tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'scripts'))
from integration_bench import PAIR, parse_pair
import r5_bench

def make_exe(path, status, mode_name):
    path.write_text('''#!/usr/bin/env python3
import os,sys
mode=os.environ.get("PP_GEMM_MODE", "")
label="base" if mode=="base" else "new"
status = %r if mode==%r else "AC"
print("RESULT case=%%s status=%%s err=0 time_ms=1 limit_ms=10 workspace_mib=1" %% (os.path.basename(sys.argv[1]).split('.')[0], status))
if os.environ.get("PP_GEMM_TRACE"):
    print("PP_GEMM path=%%s split=1" %% ("expected" if status=="AC" else "fallback"))
'''%(status,mode_name));path.chmod(0o755)

def run(status, label, expected_calls, expected='^expected$'):
    with tempfile.TemporaryDirectory() as td:
        d=Path(td);base=d/'base';candidate=d/'candidate';case=d/'a01.case'
        make_exe(base,'AC','never');make_exe(candidate,status,label);case.write_text('x')
        log=subprocess.run(['bash','-c',PAIR,'_',str(base),str(candidate),'base',label,str(case),'1',expected],text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        starts=[line for line in log.stdout.splitlines() if line.startswith('@@RUN ')]
        if starts != expected_calls: raise AssertionError((status,starts,expected_calls,log.stdout))
        if status=='AC' and expected=='^expected$':
            b,n,numeric,trace=parse_pair(log.stdout)
            assert numeric and trace and n['status']=='AC'
            assert '@@RUN TIMING new' in log.stdout
            timing=log.stdout.split('@@RUN TIMING new',1)[1].split('@@RUN TRACE',1)[0]
            assert 'PP_GEMM path=' not in timing
            assert 'PP_GEMM path=expected split=1' in log.stdout
        else:
            if expected!='^expected$':
                assert '@@PAIR_ABORT candidate_TRACE fallback_path' in log.stdout
                assert log.returncode != 0
            else:
                assert '@@PAIR_ABORT candidate_TIMING' in log.stdout
                try: parse_pair(log.stdout)
                except ValueError: pass
                else: raise AssertionError('failed pair accepted as complete')

def main():
    complete=['@@RUN TIMING base','@@RUN TIMING new','@@RUN TRACE base','@@RUN TRACE new']
    stopped=['@@RUN TIMING base','@@RUN TIMING new']
    run('AC','candidate',complete)
    run('WA','candidate',stopped)
    run('AC','candidate',complete,'^nonmatching$')
    test_quota_global()
    test_coordinator_args_and_regression()
    test_stability_stops()
    print('synthetic fail-fast tests passed (untraced timing, split path, WA stop, fallback, quota, stability stop, 6-arg coordinator, regression)')

def test_quota_global():
    with tempfile.TemporaryDirectory() as td:
        d=Path(td); log=d/'quota.log'; state=d/'stopped.json'
        old_run=subprocess.run
        def fake_run(*args,**kwargs):
            Path(kwargs['stdout'].name).write_text('QOSMaxSubmitJobPerUserLimit')
            return subprocess.CompletedProcess(args[0],1)
        r5_bench.QUOTA_STATE=state;r5_bench.QUOTA_OUT=d
        subprocess.run=fake_run
        try:
            try:r5_bench.run(['fake'],log)
            except SystemExit as exc:assert 'quota interruption' in str(exc)
            else:raise AssertionError('quota did not abort')
        finally:subprocess.run=old_run
        assert json.loads(state.read_text())['__quota__']['reason']=='quota-stop'

def test_coordinator_args_and_regression():
    with tempfile.TemporaryDirectory() as td:
        d=Path(td); stub=d/'bin';stub.mkdir(); stages=d/'stages.log'
        py=stub/'python3'
        py.write_text('''#!%s
import pathlib,sys
args=sys.argv[1:]
stage=args[args.index("--stage")+1]
out=pathlib.Path(args[args.index("--out")+1]);out.mkdir(parents=True,exist_ok=True)
(out/"stage_complete.json").write_text("{}")
with open(%r,"a") as f:f.write(stage+"\\n")
'''%(sys.executable,str(stages)));py.chmod(0o755)
        out=d/'out'; base=d/'base';new=d/'candidate';cases=d/'cases';cases.mkdir()
        base.touch();new.touch()
        env=dict(os.environ,PATH=str(stub)+os.pathsep+os.environ['PATH'])
        cmd=['bash',str(Path(__file__).resolve().parents[1]/'run_stages.sh'),str(out),str(base),str(new),'sha',str(cases),str(d/'lock')]
        got=subprocess.run(cmd,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        assert got.returncode==0,(got.stdout,got.stderr)
        assert stages.read_text().splitlines()==['stability','screen','independent','profile','regression']

def test_stability_stops():
    with tempfile.TemporaryDirectory() as td:
        d=Path(td); bindir=d/'bin';bindir.mkdir();cases=d/'cases';cases.mkdir()
        base=d/'base';candidate=d/'candidate';case=cases/'a14.case'
        case.write_text('fixture')
        make_exe(base,'AC','never');make_exe(candidate,'WA','r5_workspace')
        srun=bindir/'srun'
        srun.write_text('''#!/usr/bin/env bash
while [[ "$1" != bash ]]; do shift; done
shift
exec "$@"
''');srun.chmod(0o755)
        env=dict(os.environ,PATH=str(bindir)+os.pathsep+os.environ['PATH'])
        out=d/'out'
        got=subprocess.run([sys.executable,str(Path(r5_bench.__file__).resolve()),
            '--stage','stability','--baseline',str(base),'--candidate',str(candidate),
            '--candidate-sha','synthetic','--case-dir',str(cases),'--out',str(out),
            '--case','a14','--mode','r5_workspace','--repeat','5'],
            env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=20)
        assert got.returncode==0,(got.stdout,got.stderr)
        logs=list((out/'stability'/'a14'/'r5_workspace').glob('*/pair1.log'))
        assert len(logs)==1,logs
        assert json.loads((out/'stopped_modes.json').read_text())['r5_workspace']['reason']=='missing-candidate-result', (got.stdout, got.stderr, [p.read_text() for p in (out/'stability').rglob('*.log')])
if __name__=='__main__':main()
