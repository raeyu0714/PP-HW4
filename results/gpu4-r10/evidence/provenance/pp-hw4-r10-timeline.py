#!/usr/bin/env python3
"""Correlate NVTX host pp_gemm calls with CUDA runtime and GPU activities.

Nsys SQLite schema differs by version: require supported tables/columns
rather than silently attributing driver reference work to a GEMM call.
Times are in ns. GPU union and CPU union are separate, not additive.
"""
import argparse
import csv
import json
from pathlib import Path
import sqlite3
import sys

def union_len(intervals):
    spans=sorted((int(a),int(b)) for a,b in intervals if b is not None and a is not None and b>=a)
    total=0;end=None
    for a,b in spans:
        if end is None or a>end:total+=b-a;end=b
        elif b>end:total+=b-end;end=b
    return total

def write_csv(p,rows,fields):
    with p.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def classify(name):
    n=name.lower()
    if "r4::analyze" in n or "analyze_exact" in n:return "other_kernel"
    if "pack" in n or "convert" in n or "range_kernel" in n or "digit_norm" in n:return "packing"
    if "reduce" in n or "crt_reconstruct" in n or "digit_finish" in n or "reconstruct64" in n or "fp8_finish" in n:return "reduction"
    if any(k in n for k in ("native128","rectangular_tiles","compact_warp8","compact_tiles","ptx_tiles","simt_kernel","simt_fp32","batched_direct","gemv","tensor_kernel","float_tiles","skinny","compact_async8","residue_gemm64","int8_engine","fp8_engine","pipeline","native64","gemv_ilp","batch32","r5::engine","r7::engine","tma_tiles","mixed_tma","crt_pipe","mixed_pipe","pairk","mixed128","native_direct","native64x128","split_direct","batched_vector")):return "gemm"
    return "other_kernel"

def analyze(db,case,out):
    con=sqlite3.connect("file:"+str(db.resolve())+"?mode=ro",uri=True)
    con.row_factory=sqlite3.Row
    tables={r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    cols=lambda t:{r[1] for r in con.execute('PRAGMA table_info("'+t+'")')}
    def require(t,fields):
        if t not in tables or not set(fields)<=cols(t):
            raise ValueError("unsupported SQLite schema: "+t+" missing "+str(set(fields)-(cols(t) if t in tables else set())))
    require("StringIds",["id","value"])
    strings=dict(con.execute("SELECT id,value FROM StringIds"))
    require("NVTX_EVENTS",["start","end","globalTid"])
    require("CUPTI_ACTIVITY_KIND_RUNTIME",["start","end","globalTid","correlationId","nameId"])
    nv=cols("NVTX_EVENTS")
    if not {"text","textId"}&nv:raise ValueError("NVTX text columns unavailable")
    def name(x):
        return str(strings.get(x,x)) if x is not None else ""
    calls=[]
    for row in con.execute("SELECT * FROM NVTX_EVENTS WHERE end IS NOT NULL ORDER BY start"):
        label=(row["text"] if "text" in nv else None) or (name(row["textId"]) if "textId" in nv else "")
        if label and label.startswith("PP_R1_CALL_"):
            calls.append(dict(call=label,tid=row["globalTid"],start=row["start"],end=row["end"]))
    if not calls:raise ValueError("no complete PP_R1_CALL NVTX ranges")
    rt=[dict(r) for r in con.execute("SELECT start,end,globalTid,correlationId,nameId FROM CUPTI_ACTIVITY_KIND_RUNTIME ORDER BY start")]
    # This is a single-process driver invocation; duplicate correlation IDs
    # across selected calls are rejected to avoid ambiguous attribution.
    owners={};cpu=[]
    for call in calls:
        rr=[r for r in rt if r["globalTid"]==call["tid"] and call["start"]<=r["start"]<=call["end"]]
        for r in rr:
            corr=r["correlationId"]
            if corr is not None:
                if corr in owners and owners[corr]!=call["call"]:
                    raise ValueError("correlation ID reused across GEMM calls")
                owners[corr]=call["call"]
            cpu.append(dict(case=case,call=call["call"],name=name(r["nameId"]),correlation_id=corr,
                            start_ns=r["start"],end_ns=r["end"],duration_ns=r["end"]-r["start"]))
    gpu=[];available=[]
    kernel_tables=[t for t in ("CUPTI_ACTIVITY_KIND_KERNEL","CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL") if t in tables]
    if not kernel_tables:raise ValueError("no CUDA kernel activity table")
    # Nsys versions use one of these; avoid double counting if both exist.
    kernel_table=next((t for t in kernel_tables if con.execute('SELECT count(*) FROM "'+t+'"').fetchone()[0]),kernel_tables[0])
    for t,kind in [(kernel_table,"kernel"),("CUPTI_ACTIVITY_KIND_MEMCPY","memcpy"),("CUPTI_ACTIVITY_KIND_MEMSET","memset")]:
        if t not in tables:continue
        require(t,["start","end","correlationId"]);available.append(kind)
        fields=cols(t)
        for row in con.execute('SELECT * FROM "'+t+'" ORDER BY start'):
            corr=row["correlationId"]
            if corr not in owners:continue
            if kind=="kernel":
                n=next((name(row[k]) for k in ("demangledName","shortName","nameId") if k in fields and row[k] is not None),"unknown_kernel")
                cat=classify(n)
            else:n=kind;cat=kind
            gpu.append(dict(case=case,call=owners[corr],name=n,category=cat,correlation_id=corr,
                            start_ns=row["start"],end_ns=row["end"],duration_ns=row["end"]-row["start"],
                            bytes=row["bytes"] if "bytes" in fields else ""))
    if not any(r["category"]=="gemm" for r in gpu):raise ValueError("no GEMM kernels linked to NVTX calls")
    write_csv(out/"cpu_api_timeline.csv",cpu,["case","call","name","correlation_id","start_ns","end_ns","duration_ns"])
    write_csv(out/"gpu_timeline.csv",gpu,["case","call","name","category","correlation_id","start_ns","end_ns","duration_ns","bytes"])
    rows=[];kern=[]
    for i,call in enumerate(calls):
        cc=call["call"];gs=[r for r in gpu if r["call"]==cc];cs=[r for r in cpu if r["call"]==cc]
        host=call["end"]-call["start"]
        api=union_len((max(call["start"],r["start_ns"]),min(call["end"],r["end_ns"])) for r in cs)
        span=max((r["end_ns"] for r in gs),default=0)-min((r["start_ns"] for r in gs),default=0)
        active=union_len((r["start_ns"],r["end_ns"]) for r in gs)
        sums={k:sum(r["duration_ns"] for r in gs if r["category"]==k) for k in ("packing","gemm","reduction","other_kernel","memcpy","memset")}
        row=dict(case=case,call=cc,ordinal=i+1,host_start_ns=call["start"],host_end_ns=call["end"],
                 host_ns=host,api_union_ns=api,host_non_cuda_api_ns=max(0,host-api),
                 gpu_span_ns=span,gpu_active_union_ns=active,gpu_gap_ns=max(0,span-active),
                 enqueue_to_last_gpu_end_ns=max(0,max((r["end_ns"] for r in gs),default=call["start"])-call["start"]),
                 kernel_count=sum(r["category"] not in ("memcpy","memset") for r in gs),
                 gemm_count=sum(r["category"]=="gemm" for r in gs),
                 pack_count=sum(r["category"]=="packing" for r in gs),
                 **{k+"_sum_ns":v for k,v in sums.items()})
        # CPU API sums are descriptive; overlapping API intervals use unions.
        # Blocking API time can overlap linked device activities.
        for key,tokens in {
            "alloc_free":("malloc","free"),
            "launch":("launch",),
            "synchronize":("synchronize",),
            "copy":("memcpy","memset"),
        }.items():
            matched=[r for r in cs if any(t in r["name"].lower() for t in tokens)]
            row["cpu_"+key+"_count"]=len(matched)
            row["cpu_"+key+"_sum_ns"]=sum(r["duration_ns"] for r in matched)
        compute=union_len((r["start_ns"],r["end_ns"]) for r in gs if r["category"]=="gemm")
        transfer=union_len((r["start_ns"],r["end_ns"]) for r in gs if r["category"] in ("memcpy","memset"))
        both=union_len((r["start_ns"],r["end_ns"]) for r in gs if r["category"] in ("gemm","memcpy","memset"))
        row["gpu_compute_transfer_overlap_ns"]=max(0,compute+transfer-both)
        rows.append(row)
        for n in sorted({r["name"] for r in gs}):
            rs=[r for r in gs if r["name"]==n]
            kern.append(dict(case=case,call=cc,name=n,category=rs[0]["category"],count=len(rs),
                             sum_ns=sum(r["duration_ns"] for r in rs),min_ns=min(r["duration_ns"] for r in rs),max_ns=max(r["duration_ns"] for r in rs)))
    write_csv(out/"call_summary.csv",rows,list(rows[0]))
    write_csv(out/"kernel_summary.csv",kern,list(kern[0]))
    (out/"timeline_metadata.json").write_text(json.dumps(dict(case=case,activity_tables=available,
        calls=len(calls),linked_gpu_events=len(gpu),linked_runtime_events=len(cpu),
        warning="Host NVTX call ends at enqueue/return, not driver cudaDeviceSynchronize. GPU gap is within linked activity span, not whole-device idle. Kernel sums can overlap. No warmup/timed call identity inferred; retain every ordinal. Unlinked activities excluded."),indent=2)+"\n")
    con.close()
    print("Correlated",len(calls),"calls",len(gpu),"GPU events")
def selftest():
    assert union_len([(0,10),(5,20),(25,30)])==25
    assert classify("r1_a2::pack_fast")=="packing"
    assert classify("r1_a4::compact_warp8")=="gemm"
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true");p.add_argument("--db",type=Path);p.add_argument("--case");p.add_argument("--out",type=Path)
    a=p.parse_args()
    if a.self_test:selftest();print("timeline parser self-test OK");return 0
    if not all((a.db,a.case,a.out)):p.error("--db --case --out required")
    try:analyze(a.db,a.case,a.out)
    except (ValueError,sqlite3.Error) as e:print("TIMELINE ANALYSIS FAILED:",e,file=sys.stderr);return 1
    return 0
if __name__=="__main__":sys.exit(main())
