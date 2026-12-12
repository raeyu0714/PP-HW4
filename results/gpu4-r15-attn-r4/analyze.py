#!/usr/bin/env python3
import csv,re,statistics,json,hashlib
from pathlib import Path
E=Path('/var/lib/hermes-native/pp-r15-attn-r4-evidence')
A=E/'all'; O=Path('/var/lib/hermes-native/pp-r15-attn-r4-analysis'); O.mkdir(exist_ok=True)
def readcsv(p):
 with p.open(newline='') as f:return list(csv.DictReader(f))
def result(path):
 s=path.read_text(errors='replace')
 m=re.search(r'^RESULT case=(\S+) status=(\S+) err=([\d.eE+-]+).*?time_ms=([\d.eE+-]+) limit_ms=([\d.eE+-]+) workspace_mib=([\d.eE+-]+)',s,re.M)
 if not m:return None
 return dict(case=m[1],status=m[2],err=float(m[3]),time_ms=float(m[4]),limit_ms=float(m[5]),workspace_mib=float(m[6]))
# independent raw-timing extraction from individual logs, not samples.csv
raw=[]
for p in sorted(A.glob('*.log')):
 if p.name.endswith('.trace.log'):continue
 m=re.fullmatch(r'([ab]\d\d)\.(r13_keep|r15_keep|r3|r4)\.(\d)\.log',p.name)
 if not m:continue
 r=result(p)
 if not r:raise SystemExit(f'missing result: {p}')
 raw.append(dict(case=m[1],category=m[1][0],mode=m[2],trial=int(m[3]),exit=0,status=r['status'],time_ms=r['time_ms'],max_error=r['err'],limit_ms=r['limit_ms'],workspace_mib=r['workspace_mib'],log=p.name))
with (O/'raw_individual_samples.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=raw[0].keys());w.writeheader();w.writerows(raw)
# summary independently from log samples; medians then sums, not sum of raw trials
by={}
for r in raw:by.setdefault((r['case'],r['mode']),[]).append(r)
cases=sorted({x['case'] for x in raw})
case_rows=[]
for c in cases:
 modes=(('r3','r4') if c[0]=='b' else ('r13_keep','r15_keep'))
 vals={m:by[(c,m)] for m in modes}
 med={m:statistics.median(x['time_ms'] for x in vals[m]) for m in modes}
 case_rows.append(dict(case=c,category=c[0],baseline=modes[0],candidate=modes[1],baseline_median_ms=med[modes[0]],candidate_median_ms=med[modes[1]],ratio_candidate_over_baseline=med[modes[1]]/med[modes[0]],baseline_mad_ms=statistics.median(abs(x['time_ms']-med[modes[0]]) for x in vals[modes[0]]),candidate_mad_ms=statistics.median(abs(x['time_ms']-med[modes[1]]) for x in vals[modes[1]]),timing_rows=sum(len(v) for v in vals.values()),all_AC=all(x['status']=='AC' for m in modes for x in vals[m])))
with (O/'per_case_timing.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=case_rows[0].keys());w.writeheader();w.writerows(case_rows)
# separate trace audit; extract exact path identifiers and AC result, no trace times mixed into timing samples
traces=[]
for p in sorted(A.glob('*.trace.log')):
 s=p.read_text(errors='replace'); case=re.search(r'^case ([ab]\d\d):',s,re.M).group(1)
 resultmatch=re.findall(r'^RESULT case=(\S+) status=(\S+) err=([\d.eE+-]+).*?time_ms=([\d.eE+-]+).*?workspace_mib=([\d.eE+-]+)',s,re.M)
 paths=re.findall(r'^PP_(?:ATTN|GEMM) path=(\w+)',s,re.M)
 traces.append(dict(case=case,category=case[0],mode='r4' if case[0]=='b' else 'r15_keep',log=p.name,paths='|'.join(sorted(set(paths))),path_lines=len(paths),result_case=resultmatch[0][0] if len(resultmatch)==1 else '',status=resultmatch[0][1] if len(resultmatch)==1 else '',error=float(resultmatch[0][2]) if len(resultmatch)==1 else '',trace_time_ms=float(resultmatch[0][3]) if len(resultmatch)==1 else '',workspace_mib=float(resultmatch[0][4]) if len(resultmatch)==1 else ''))
with (O/'trace_audit.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=traces[0].keys());w.writeheader();w.writerows(traces)
# group/category sums use per-case medians, independently recomputed
cat=[]
for k in ('a','b'):
 rs=[x for x in case_rows if x['category']==k]
 cat.append(dict(category=k,case_count=len(rs),timing_rows=sum(int(x['timing_rows']) for x in rs),baseline=sum(float(x['baseline_median_ms']) for x in rs),candidate=sum(float(x['candidate_median_ms']) for x in rs),change_pct=(sum(float(x['candidate_median_ms']) for x in rs)/sum(float(x['baseline_median_ms']) for x in rs)-1)*100,all_AC=all(x['all_AC'] for x in rs)))
with (O/'category_totals.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=cat[0].keys());w.writeheader();w.writerows(cat)
# trace aggregate intentionally kept separate
with (O/'trace_reconciliation.json').open('w') as f:
 json.dump({'trace_rows':len(traces),'unique_cases':len({x['case'] for x in traces}),'all_trace_AC':all(x['status']=='AC' and x['result_case']==x['case'] for x in traces),'path_counts':{k:sum(1 for x in traces if x['paths']==k) for k in sorted({x['paths'] for x in traces})},'trace_timings_excluded_from_timing_totals':True},f,indent=2)
print(json.dumps({'timing_rows':len(raw),'unique_timing_cases':len(cases),'by_category':{k:sum(1 for r in raw if r['category']==k) for k in ('a','b')},'trace_rows':len(traces),'trace_cases':len({x['case'] for x in traces}),'category_totals':cat},indent=2))
