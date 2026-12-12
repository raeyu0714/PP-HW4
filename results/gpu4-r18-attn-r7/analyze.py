#!/usr/bin/env python3
import csv, re, statistics
from pathlib import Path
from collections import defaultdict, Counter

SRC=Path('/var/lib/hermes-native/pp-r18-attn-r7-evidence/all')
OUT=Path('/var/lib/hermes-native/pp-r18-attn-r7-analysis')
OUT.mkdir(parents=True,exist_ok=True)
raw=list(csv.DictReader((SRC/'samples.csv').open(newline='')))
parsed=[]
for row in raw:
    log=SRC/row['log']
    text=log.read_text(errors='replace')
    result=re.search(r'^RESULT case=(\S+) status=(\S+) err=([\deE.+-]+).*?time_ms=([\deE.+-]+) limit_ms=([\deE.+-]+) workspace_mib=([\deE.+-]+)',text,re.M)
    detail=re.search(r'^case (\S+): (.*)$',text,re.M)
    if not result or not detail:
        raise SystemExit(f'cannot parse {log}')
    case,status,err,t,limit,workspace=result.groups()
    if case!=row['case'] or status!=row['status'] or float(t)!=float(row['ms']) or int(row['exit'])!=0:
        raise SystemExit(f'sample/individual-log mismatch {row}')
    runline=re.search(r'^time: (.*)$',text,re.M)
    runs=[float(x) for x in re.findall(r'[\d.]+',runline.group(1).split('median')[0])] if runline else []
    parsed.append({k:v for k,v in {**row,'category':'attention' if case.startswith('b') else 'gemm','case_desc':detail.group(2),'error':float(err),'time_ms':float(t),'limit_ms':float(limit),'workspace_mib':float(workspace),'run_times_ms':'|'.join(map(str,runs)),'runs_median_ms':statistics.median(runs) if runs else ''}.items() if k not in ('ms','log') or k=='log'})

with (OUT/'raw_samples.csv').open('w',newline='') as f:
    cols=['case','case_desc','mode','trial','exit','status','time_ms','limit_ms','error','workspace_mib','run_times_ms','runs_median_ms','log']
    w=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore'); w.writeheader(); w.writerows(parsed)

bycase=defaultdict(list)
for r in parsed: bycase[r['case']].append(r)
summary_rows=[]
for case,rs in sorted(bycase.items()):
    modes=sorted(set(r['mode'] for r in rs))
    row={'case':case,'category':'attention' if case.startswith('b') else 'gemm','samples':len(rs),'status_all_ac':all(r['status']=='AC' and r['exit']=='0' for r in rs)}
    for mode in modes:
        ms=[r['time_ms'] for r in rs if r['mode']==mode]
        row[f'{mode}_samples']=len(ms); row[f'{mode}_median_ms']=statistics.median(ms); row[f'{mode}_sum_ms']=sum(ms)
        row[f'{mode}_median_error']=statistics.median(r['error'] for r in rs if r['mode']==mode)
        row[f'{mode}_max_workspace_mib']=max(r['workspace_mib'] for r in rs if r['mode']==mode)
        row[f'{mode}_max_limit_ms']=max(r['limit_ms'] for r in rs if r['mode']==mode)
    row['fallback_r5_bulk']='yes' if case in {'b14','b16'} else 'no'
    row['trace_paths']='|'.join(sorted(set(re.findall(r'PP_ATTN path=(\w+)|PP_GEMM path=(\w+)',(SRC/f'{case}.{modes[-1]}.trace.log').read_text(errors='replace'))[0] for _ in []))) if False else ''
    # Record trace paths from the candidate trace, where present.
    candidates={'a':'r18_keep','b':'r7'}
    trace=SRC/f'{case}.{candidates[case[0]]}.trace.log'
    if trace.exists():
        paths=sorted(set(re.findall(r'PP_(?:ATTN|GEMM) path=(\w+)',trace.read_text(errors='replace'))))
        row['trace_paths']='|'.join(paths)
    if len(modes)==2:
        base,cand=modes
        row['ratio_candidate_over_base']=row[f'{cand}_median_ms']/row[f'{base}_median_ms']
        row['delta_pct']=100*(row['ratio_candidate_over_base']-1)
    else:
        row['ratio_candidate_over_base']=''; row['delta_pct']=''
    summary_rows.append(row)
cols=['case','category','samples','status_all_ac','fallback_r5_bulk']
for mode in ('r17_keep','r18_keep','r5','r7'):
    for suffix in ('samples','median_ms','sum_ms','median_error','max_workspace_mib','max_limit_ms'):
        k=f'{mode}_{suffix}'
        if any(k in r for r in summary_rows): cols.append(k)
cols += ['ratio_candidate_over_base','delta_pct','trace_paths']
with (OUT/'per_case.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore'); w.writeheader(); w.writerows(summary_rows)

categories=[]
for cat in ('gemm','attention'):
    cr=[r for r in summary_rows if r['category']==cat]
    modes=sorted({m for m in ('r17_keep','r18_keep','r5','r7') if any(f'{m}_sum_ms' in r for r in cr)})
    rec={'category':cat,'cases':len(cr),'raw_rows':sum(r['samples'] for r in cr),'all_samples_ac':all(r['status_all_ac'] for r in cr)}
    for mode in modes:
        # aggregate defined as sum of per-case medians, matching runner; raw medians/sums independently included
        rec[f'{mode}_sum_case_medians_ms']=sum(r[f'{mode}_median_ms'] for r in cr if f'{mode}_median_ms' in r)
        rec[f'{mode}_raw_individual_ms_sum']=sum(r[f'{mode}_sum_ms'] for r in cr if f'{mode}_sum_ms' in r)
        rec[f'{mode}_case_count']=sum(f'{mode}_median_ms' in r for r in cr)
    if len(modes)==2:
        rec['delta_pct']=100*(rec[f'{modes[1]}_sum_case_medians_ms']/rec[f'{modes[0]}_sum_case_medians_ms']-1)
    categories.append(rec)
cat_cols=list(dict.fromkeys(k for r in categories for k in r))
with (OUT/'per_category.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=cat_cols); w.writeheader(); w.writerows(categories)

traces=[]
for p in sorted(SRC.glob('*.trace.log')):
    text=p.read_text(errors='replace')
    case=p.name.split('.')[0]
    paths=sorted(set(re.findall(r'PP_(?:ATTN|GEMM) path=(\w+)',text)))
    res=re.search(r'^RESULT case=(\S+) status=(\S+) err=([\deE.+-]+).*?time_ms=([\deE.+-]+) limit_ms=([\deE.+-]+) workspace_mib=([\deE.+-]+)',text,re.M)
    traces.append({'case':case,'trace_file':p.name,'routes':'|'.join(paths),'result_status':res.group(2) if res else '', 'error':res.group(3) if res else '', 'time_ms':res.group(4) if res else '', 'limit_ms':res.group(5) if res else '', 'workspace_mib':res.group(6) if res else '', 'fallback_r5_bulk':'yes' if case in {'b14','b16'} and 'r5_bulk' in paths else 'no'})
with (OUT/'trace_summary.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(traces[0])); w.writeheader(); w.writerows(traces)

# Independent reconciliations: exact expected workload dimensions, all logged sample values vs source CSV.
assert len(parsed)==240, len(parsed)
assert len(bycase)==60, len(bycase)
assert len(traces)==25, len(traces)
assert Counter(r['category'] for r in summary_rows)=={'gemm':32,'attention':28}
assert Counter((r['category'],r['mode']) for r in parsed)==Counter({('gemm','r17_keep'):64,('gemm','r18_keep'):64,('attention','r5'):56,('attention','r7'):56})
assert all(r['status']=='AC' for r in parsed)
assert all(r['exit']=='0' for r in parsed)
assert [r['category'] for r in categories]==['gemm','attention']
print('validated rows=240 cases=60 (32 GEMM, 28 attention) traces=25; all individual status=AC and exit=0')
for r in categories: print(r)
