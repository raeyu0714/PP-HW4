"""Run from an isolated GPU4 build directory in a GPU allocation."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import re
import subprocess

parser = argparse.ArgumentParser()
parser.add_argument('out', type=Path)
parser.add_argument('--both', action='store_true', help='also run all HW4-a cases')
parser.add_argument('--timeout', type=int, default=180)
args = parser.parse_args()
jobs = [('b', 28)]
if args.both:
    jobs.append(('a', 32))
files = ['gemm.cu', 'gemm_device.cuh', 'attn.cu'] + ['hw4'+key for key, _ in jobs]
cases = [(key, f'{key}{i:02}') for key, count in jobs for i in range(1, count+1)]
for path in files + [f'testcases/{case}.case' for _, case in cases]:
    if not Path(path).is_file():
        parser.error(f'Missing {path}')
args.out.mkdir(parents=True, exist_ok=False)
with (args.out/'hashes.txt').open('w') as f:
    for name in files:
        print(hashlib.sha256(Path(name).read_bytes()).hexdigest(), name, file=f)
env = os.environ.copy()
env.pop('PP_GEMM_MODE', None)
env.pop('PP_GEMM_TRACE', None)
bad = 0
with (args.out/'summary.csv').open('w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['case','status','exit','time_ms'])
    for key, case in cases:
        log = args.out/(case+'.log')
        with log.open('w') as out:
            try:
                rc = subprocess.run(['./hw4'+key, f'testcases/{case}.case'], env=env,
                                    stdout=out, stderr=subprocess.STDOUT,
                                    timeout=args.timeout).returncode
            except subprocess.TimeoutExpired:
                rc = 124
        s = log.read_text(errors='replace')
        hits = re.findall(r'RESULT case=(\S+) status=(\S+)', s)
        status = hits[0][1] if len(hits)==1 and hits[0][0]==case else 'CHECK_LOG'
        ms = re.search(r'\btime_ms=([\d.eE+-]+)', s)
        writer.writerow([case,status,rc,ms[1] if ms else ''])
        f.flush()
        print(case,status,rc,flush=True)
        bad += int(rc!=0 or status!='AC')
        if rc!=0 or status!='AC':
            print('FAIL-CLOSED stopping after preserved failure',case,status,rc,flush=True)
            raise SystemExit(1)
print(f'{len(cases)-bad}/{len(cases)} AC. Logs in {args.out}')
raise SystemExit(int(bad!=0))
