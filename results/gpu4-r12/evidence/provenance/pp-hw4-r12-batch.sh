#!/usr/bin/env bash
# Run on a GPU allocation, inside an isolated course build directory.
# Usage: bash /repo/scripts/r10_bench.sh focus|full|stability|r11-focus|r11-full|r11-stability|r12-focus|r12-full|r12-stability /absolute/output
set -euo pipefail
stage=${1:?stage required}; out=${2:?output directory required}
[[ -x ./hw4a ]] || { echo "Build isolated hw4a first" >&2; exit 2; }
[[ ! -e "$out" ]] || { echo "Refusing to overwrite evidence: $out" >&2; exit 2; }
mkdir -p "$out"; out=$(realpath "$out")
base=r92_keep
candidate=${CANDIDATE:-r10_keep}
if [[ $stage == r12-* ]]; then
 base=${BASE:-r10_keep}
 candidate=${CANDIDATE:-r12_keep}
fi
if [[ $stage == r11-* ]]; then
 base=r10_keep
 candidate=${CANDIDATE:-r11_keep}
fi
case "$stage" in
 focus|r11-focus|r12-focus) trials=${TRIALS:-5};;
 full|r11-full|r12-full) trials=${TRIALS:-3};;
 stability|r11-stability|r12-stability) trials=${TRIALS:-10};;
 *) exit 2;;
esac
[[ "$trials" =~ ^[1-9][0-9]*$ ]] || exit 2
case_root=${CASE_ROOT:-testcases}
timeout_s=${CASE_TIMEOUT:-120}
hostname > "$out/host.txt"
nvidia-smi > "$out/nvidia-smi.txt"
sha256sum hw4a gemm.cu gemm_device.cuh > "$out/source.sha256"
printf 'case\ttrial\tbase\tcandidate\tphase\trole\tmode\texit\tlog\n' > "$out/index.tsv"
run_one(){
 local c=$1 t=$2 new=$3 phase=$4 role=$5 mode=$6 file=$7
 local rel="$c.$new.$t.$phase.$role.log" rc=0
 if [[ "$phase" == trace ]]; then
   env PP_GEMM_MODE="$mode" PP_GEMM_TRACE=1 timeout "$timeout_s" ./hw4a "$file" > "$out/$rel" 2>&1 || rc=$?
 else
   env -u PP_GEMM_TRACE PP_GEMM_MODE="$mode" timeout "$timeout_s" ./hw4a "$file" > "$out/$rel" 2>&1 || rc=$?
 fi
 printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$c" "$t" "$base" "$new" "$phase" "$role" "$mode" "$rc" "$rel" >> "$out/index.tsv"
 if ! python3 - "$out/$rel" "$c" "$rc" <<'CHECK'
import re,sys
from pathlib import Path
p,c,rc=sys.argv[1:];s=Path(p).read_text(errors='replace');r=re.findall(r'RESULT case=(\S+) status=(\S+)',s)
if rc!='0' or len(r)!=1 or r[0]!=(c,'AC'):
 print('FAIL-CLOSED',p,'exit',rc,'result',r,flush=True);sys.exit(1)
CHECK
 then printf 'STOP case=%s trial=%s phase=%s role=%s mode=%s exit=%s log=%s\n' "$c" "$t" "$phase" "$role" "$mode" "$rc" "$rel" | tee "$out/STOP.txt"; exit 70; fi
}
pair(){
 local c=$1 new=$2 file="$case_root/$1.case" t
 [[ -f "$file" ]] || { echo "Missing $file" >&2; exit 2; }
 for ((t=1;t<=trials;t++)); do
   if ((t%2)); then
     run_one "$c" "$t" "$new" timing base "$base" "$file"
     run_one "$c" "$t" "$new" timing new "$new" "$file"
   else
     run_one "$c" "$t" "$new" timing new "$new" "$file"
     run_one "$c" "$t" "$new" timing base "$base" "$file"
   fi
 done
 run_one "$c" 1 "$new" trace base "$base" "$file"
 run_one "$c" 1 "$new" trace new "$new" "$file"
}
case "$stage" in
 focus)
   for c in a14 a17 a20; do
     for m in r92_pairk r10_crt_pipe r10_crt_fast64; do pair "$c" "$m"; done
   done
   for c in a09 a10 a11 a12; do
     for m in r10_mixed_pipe r10_mixed_balanced r10_mixed_seg128; do pair "$c" "$m"; done
   done
   # Compare the original judge route against R92 for irregular FP64; no promotion.
   pair a27 judge
   ;;
 r12-focus)
   for c in a14 a17 a20; do pair "$c" r12_radius; pair "$c" r12_compact; done
   for c in a09 a10 a11 a12; do pair "$c" r12_join; done
   ;;
 r11-focus)
   for c in a14 a17 a20; do
     for m in r11_leader r11_lazy r11_crt; do pair "$c" "$m"; done
   done
   for c in a09 a10 a11 a12; do pair "$c" r11_mixed; done
   ;;
 full|r11-full|r12-full)
   for i in $(seq -w 1 32); do pair "a$i" "$candidate"; done
   ;;
 stability|r11-stability|r12-stability)
   for c in a01 a04 a07 a14 a17 a20 a27; do pair "$c" "$candidate"; done
   ;;
esac
python3 - "$out" <<'PY'
import csv, pathlib, re, statistics, sys
out=pathlib.Path(sys.argv[1])
rows=list(csv.DictReader((out/'index.tsv').open(), delimiter='\t'))
groups={}
for r in rows:
    s=(out/r['log']).read_text(errors='replace')
    m=re.findall(r'RESULT case=(\S+) status=(\S+).*?time_ms=([\d.eE+-]+)',s)
    r['status']='PARSE_ERROR'; r['ms']=''; r['paths']='|'.join(dict.fromkeys(re.findall(r'PP_GEMM path=(\S+)',s)))
    if len(m)==1 and m[0][0]==r['case']:
        r['status']=m[0][1]; r['ms']=m[0][2]
    if r['exit']!='0': r['status']='EXIT_'+r['exit']
    groups.setdefault((r['case'],r['candidate']),[]).append(r)
with (out/'parsed.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
bad=False
with (out/'summary.csv').open('w',newline='') as f:
    w=csv.writer(f); w.writerow(['case','candidate','base_AC','new_AC','trials','base_median_ms','new_median_ms','new_over_base','trace_status','trace_paths','selected'])
    for (c,m),rr in sorted(groups.items()):
        b=[r for r in rr if r['phase']=='timing' and r['role']=='base']
        n=[r for r in rr if r['phase']=='timing' and r['role']=='new']
        t=next(r for r in rr if r['phase']=='trace' and r['role']=='new')
        bm=[float(r['ms']) for r in b if r['status']=='AC']
        nm=[float(r['ms']) for r in n if r['status']=='AC']
        # A forced experiment that falls back is not evidence for its kernel.
        selected=(m in t['paths'].split('|')) if m.startswith(('r10_crt_','r10_mixed_')) else (('r9_pairk' in t['paths'].split('|')) if m=='r92_pairk' else 'policy')
        if m in ('r12_compact','r12_radius','r12_join','r11_crt','r11_leader','r11_lazy','r11_mixed'):
            selected=m in t['paths'].split('|')
        ok=all(r['status']=='AC' for r in rr) and (not m.startswith(('r11_','r12_')) or selected is not False)
        bad |= not ok
        bv=statistics.median(bm) if bm else None; nv=statistics.median(nm) if nm else None
        ratio=nv/bv if ok and bv and nv is not None else ''
        w.writerow([c,m,len(bm),len(nm),len(n),bv,nv,ratio,t['status'],t['paths'],selected])
print('Evidence:',out,'; inspect summary.csv and actual trace paths; no official judge performed')
sys.exit(1 if bad else 0)
PY
