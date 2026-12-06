#!/usr/bin/env python3
import csv,re,pathlib,collections
root=pathlib.Path.home()/'hw4-category-study-8d0333d';p=root/'results';manifest=list(csv.DictReader((root/'manifest.tsv').open(),delimiter='\t'));out=[]
for row in manifest:
 b,c,m=(row[x] for x in ('branch','case','mode')); matches=list((p/b).rglob(f'{c}.{m}.1.log')); rec={**row,'log':str(matches[0]) if len(matches)==1 else '', 'valid':'0','ratio':'','reason':''}
 if len(matches)!=1:rec['reason']='missing/duplicate';out.append(rec);continue
 text=matches[0].read_text(errors='replace');sections=re.split(r'^(TIMING|TRACE) mode=(\S+)\s*$',text,flags=re.M);data={}
 for i in range(1,len(sections)-2,3):
  kind,mode,body=sections[i:i+3];res=re.search(r'RESULT case=(\S+) status=(\S+) err=(\S+).*?time_ms=(\S+) limit_ms=(\S+).*?workspace_mib=(\S+)',body);paths=set(re.findall(r'PP_GEMM path=([^\s]+)',body));data[(kind,mode)]=(res.groups() if res else None,paths)
 try:
  bt,bp=data['TIMING','judge'];ct,cp=data['TIMING',m];btr,bpaths=data['TRACE','judge'];ctr,cpaths=data['TRACE',m]; assert bt and ct and btr and ctr and bt[0]==ct[0]==btr[0]==ctr[0]==c
  rec.update(baseline_status=bt[1],baseline_ms=bt[3],candidate_status=ct[1],candidate_ms=ct[3],max_error=ct[2],limit_ms=ct[4],workspace=ct[5],baseline_path='|'.join(sorted(bpaths)),candidate_path='|'.join(sorted(cpaths)))
  def match_path(x):
   if m in ('auto3','auto2','auto4','judge'): return True
   if m=='reg': return x=='reg_fp64'
   if m=='skinny': return x in ('skinny_cols_fp64','skinny_dot_fp64')
   if m in ('v3_adaptive_int','v4_adaptive_int'): return x in {m+str(n) for n in (6,7,8)}
   if m=='v4_fused_int_stream': return x in {'v4_fused_int'+str(n) for n in (6,7,8)}
   if m.startswith('v4_longk'): return x=='v4_longk_split'
   return x==m
  target=bool(cpaths) and not any('fallback' in x for x in cpaths) and all(match_path(x) for x in cpaths)
  if bt[1] not in ('AC','TLE') or ct[1] not in ('AC','TLE') or btr[1] not in ('AC','TLE') or ctr[1] not in ('AC','TLE'):rec['reason']='incorrect/unknown'
  elif not target:rec['reason']='fallback or wrong path'
  elif cpaths==bpaths:rec['reason']='same dispatch as baseline'
  else:rec['valid']='1';rec['ratio']=str(float(ct[3])/float(bt[3]));rec['reason']='valid'
 except (KeyError,AssertionError,ValueError,TypeError) as e:rec['reason']='missing or malformed sections '+str(e)
 out.append(rec)
fields=['branch','case','mode','valid','reason','baseline_status','baseline_ms','candidate_status','candidate_ms','ratio','max_error','limit_ms','workspace','baseline_path','candidate_path','log']
with (root/'screen.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(out)
print('count',len(out),'reasons',collections.Counter(x['reason'] for x in out));print('valid',[(x['branch'],x['case'],x['mode'],x['ratio']) for x in out if x['valid']=='1'])
