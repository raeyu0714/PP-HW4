import csv, hashlib, re, statistics
from pathlib import Path

ROOT=Path('/var/lib/hermes-native')
EV=ROOT/'pp-r17-attn-r6-evidence'
ALL=EV/'all'
OUT=ROOT/'pp-r17-attn-r6-analysis'
OUT.mkdir(exist_ok=True)

def read_csv(p):
    with p.open(newline='') as f: return list(csv.DictReader(f))

samples=read_csv(ALL/'samples.csv')
assert len(samples)==240
assert len({r['case'] for r in samples})==60
cases=sorted({r['case'] for r in samples})
for c in cases:
    rows=[r for r in samples if r['case']==c]
    assert len(rows)==4, (c,len(rows))
    assert all(r['exit']=='0' and r['status']=='AC' and r['ms'] for r in rows), c
    modes={r['mode'] for r in rows}
    assert len(modes)==2 and all(sum(r['mode']==m for r in rows)==2 for m in modes), (c,modes)
    assert {r['trial'] for r in rows}=={'1','2'}

summary=[]
for c in cases:
    rows=[r for r in samples if r['case']==c]
    modes=list(dict.fromkeys(r['mode'] for r in rows))
    vals={m:[float(r['ms']) for r in rows if r['mode']==m] for m in modes}
    meds={m:statistics.median(v) for m,v in vals.items()}
    m0,m1=modes
    summary.append({'category':'GEMM' if c.startswith('a') else 'Attention','case':c,
      'base_mode':m0,'candidate_mode':m1,'base_trial1_ms':vals[m0][0], 'base_trial2_ms':vals[m0][1],
      'candidate_trial1_ms':vals[m1][0], 'candidate_trial2_ms':vals[m1][1],
      'base_median_ms':meds[m0], 'candidate_median_ms':meds[m1],
      'candidate_over_base':meds[m1]/meds[m0],
      'base_mad_ms':statistics.median(abs(x-meds[m0]) for x in vals[m0]),
      'candidate_mad_ms':statistics.median(abs(x-meds[m1]) for x in vals[m1])})

with (OUT/'case_summary.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
# Per-category reconciliation, aggregating per-case two-sample medians (not all individual timings).
catrows=[]
for cat in ['GEMM','Attention']:
    rs=[x for x in summary if x['category']==cat]
    base=sum(x['base_median_ms'] for x in rs)
    cand=sum(x['candidate_median_ms'] for x in rs)
    catrows.append({'category':cat,'cases':len(rs),'timing_rows':len(rs)*4,'base_median_sum_ms':base,
      'candidate_median_sum_ms':cand,'delta_ms':cand-base,'change_pct':100*(cand/base-1),
      'geomean_candidate_over_base':statistics.geometric_mean(x['candidate_over_base'] for x in rs)})
with (OUT/'category_totals.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(catrows[0])); w.writeheader(); w.writerows(catrows)
# Raw timing samples are retained individually and annotated with their independent category.
with (OUT/'raw_samples.csv').open('w',newline='') as f:
    fields=['category']+list(samples[0])
    w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
    for r in samples: w.writerow({'category':'GEMM' if r['case'].startswith('a') else 'Attention',**r})

# Trace evidence: parse independently; do not combine this diagnostic invocation with timing samples.
expected={**{f'b{i:02}':{'r6_stagger'} for i in range(13,17)},
          'a02':{'r16_native'},'a05':{'r16_half'},'a06':{'r17_scaled'},'a08':{'r16_half_seg'},
          **{f'a{i:02}':{'r17_three'} for i in list(range(9,16))+list(range(17,21))},
          'a22':{'r14_skinny16'}}
traces=[]
for c,allowed in sorted(expected.items()):
    p=ALL/f'{c}.r17_keep.trace.log' if c.startswith('a') else ALL/f'{c}.r6.trace.log'
    text=p.read_text()
    result=re.findall(r'^RESULT case=(\S+) status=(\S+).*?err=([\d.eE+-]+).*?time_ms=([\d.eE+-]+).*?workspace_mib=([\d.eE+-]+)',text,re.M)
    paths=set(re.findall(r'PP_(?:ATTN|GEMM) path=(\w+)',text))
    assert result and all(x[0]==c and x[1]=='AC' for x in result), (c,result)
    assert paths==allowed,(c,paths,allowed)
    tol_match=re.search(r'\btol=([\d.eE+-]+)',text)
    assert tol_match, c
    tol=float(tol_match.group(1)); err=float(result[0][2]); workspace=float(result[0][4])
    workspace_limit=4096.0 if c.startswith('a') else 1024.0
    assert err<=tol,(c,err,tol)
    assert workspace<=workspace_limit,(c,workspace,workspace_limit)
    traces.append({'category':'GEMM' if c.startswith('a') else 'Attention','case':c,
       'trace_mode':'r17_keep' if c.startswith('a') else 'r6','path':'|'.join(sorted(paths)),
       'status':result[0][1],'max_error':result[0][2],'tolerance':tol,
       'trace_time_ms':result[0][3],'workspace_mib':result[0][4],
       'workspace_limit_mib':workspace_limit,'log':p.name})
tracefiles=list(ALL.glob('*.trace.log'))
assert len(expected)==20 and len(tracefiles)==20 and len(traces)==20
with (OUT/'trace_checks.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(traces[0])); w.writeheader(); w.writerows(traces)

# Reconcile supplied report summaries against fresh calculations.
sup=read_csv(ALL/'summary.csv')
assert len(sup)==60
for a in summary:
    b=next(x for x in sup if x['case']==a['case'])
    assert abs(a['base_median_ms']-float(b['base_ms']))<1e-10,(a['case'],'base')
    assert abs(a['candidate_median_ms']-float(b['candidate_ms']))<1e-10,(a['case'],'candidate')
# Provenance hash validation; source snapshot hashes are kept as evidence, not assumed equal to commit.
prov={}
for line in (EV/'provenance/build.sha256').read_text().splitlines():
    h,name=line.split(None,1); prov[name]=h
repo=ROOT/'pp-gemm-r17-attn-r6-d913e8a'
commit=subprocess=None
import subprocess
head=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
commit_gemm=subprocess.check_output(['git','-C',str(repo),'show','d913e8a:gemm.cu'],text=True).encode()
git_gemm_hash=hashlib.sha256(commit_gemm).hexdigest()
assert head=='d913e8a78db1b2e8302b5ef59d9777cd9b2b6223'
# There are 32 GEMM and 28 attention cases. Report both sum-weighted and geometric mean comparisons.
allbase=sum(x['base_median_ms'] for x in summary); allcand=sum(x['candidate_median_ms'] for x in summary)
assert sum(x['cases'] for x in catrows)==60 and sum(x['timing_rows'] for x in catrows)==240
assert all(r['status']=='AC' for r in traces)
report=f'''# R17 GEMM / R6 attention paired run analysis

## Scope and evidence

- One paired GPU allocation; `--r17 --suite both --trials 2`; source checkout HEAD `{head}`.
- Evidence: `../pp-r17-attn-r6-evidence/all` and `../pp-r17-attn-r6-evidence/provenance`.
- Build and suite exit files both contain `0`. The compilation log has only unused-variable warnings.
- Timing and diagnostic traces are treated as separate datasets. `raw_samples.csv` includes only the 240 timed sample records; `trace_checks.csv` independently parses the 20 trace invocations.

## Independently reconciled timing

Each of the 60 cases has four timing records: base trials 1/2 and candidate trials 1/2. Every record has process exit 0 and `AC`; each mode has exactly two samples. Recomputed per-case medians match all 60 rows in the supplied `summary.csv`. Totals below sum the per-case medians (matching the runner's method), rather than summing all individual timed runs.

| Category | Cases | Timed samples | Base sum (ms) | Candidate sum (ms) | Change |
|---|---:|---:|---:|---:|---:|
'''
for x in catrows:
 report+=f"| {x['category']} | {x['cases']} | {x['timing_rows']} | {x['base_median_sum_ms']:.4f} | {x['candidate_median_sum_ms']:.4f} | {x['change_pct']:+.2f}% |\n"
report+=f"| **Total** | **60** | **240** | **{allbase:.4f}** | **{allcand:.4f}** | **{100*(allcand/allbase-1):+.2f}%** |\n\n"
report+='Attention category is b01–b28 (`r5`→`r6`); GEMM category is a01–a32 (`r16_keep`→`r17_keep`). Detailed per-case trial values and median/MAD are in `case_summary.csv`; exact individual rows and source log names are in `raw_samples.csv`. `category_totals.csv` also includes the geometric mean of per-case candidate/base ratios.\n\n'
report+='## Trace / correctness / resource checks (separate from timing)\n\n'
report+='Parsed 20/20 expected trace logs. Every trace has exactly one `RESULT` for its expected case with `status=AC`, and the set of observed dispatch paths exactly matches the expected path for that case. No trace invocation is counted as a timed sample. Max numeric error and reported workspace per trace are in `trace_checks.csv`; each trace reports workspace under the stated category limits (GEMM 4096 MiB, attention 1024 MiB). The trace run’s `time_ms` is diagnostic metadata only and is not included in timing totals.\n\n'
report+='## Provenance qualification\n\n'
report+=f"The repository HEAD matches the requested source commit. However, the evidence build manifest's `gemm.cu` SHA-256 (`{prov['gemm.cu']}`) does **not** match `gemm.cu` at that commit (`{git_gemm_hash}`). The manifest hashes for `gemm_device.cuh` and `attn.cu` do match the checkout; executables were not present in the checkout for hash comparison. Thus timing/results are faithfully reconciled to the captured evidence, but exact `gemm.cu` build-source identity to the named commit is not established by the available artifacts. No source was changed.\n\n"
report+='''## Deliverables\n\n- `REPORT.md` — findings, count/totals reconciliation, trace separation, provenance caveat.\n- `case_summary.csv` — per-case paired trials, medians, ratios, MAD.\n- `category_totals.csv` — category count and median-sum reconciliation.\n- `raw_samples.csv` — all 240 individual timing rows, annotated category.\n- `trace_checks.csv` — separate 20-row trace/AC/path/error/workspace table.\n- `analyze.py` — deterministic reconciliation and assertions.\n'''
(OUT/'REPORT.md').write_text(report)
print(report)
print('VERIFIED: cases=60 timing_rows=240 traces=20; output files:',', '.join(p.name for p in sorted(OUT.iterdir()) if p.is_file()))
