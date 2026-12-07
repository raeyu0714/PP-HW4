#!/usr/bin/env python3
"""Build frozen release and separate NVTX/clock64 diagnostic variants.
No course starter or submission files are changed. Python 3.8+.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
FROZEN = {
    "gemm.cu": "7ae4a2cde720ddaac8102c6c7eb64969d56402963a872cf4c178ec9a0ded1467",
    "gemm_device.cuh": "1fbd2198f0e7e0ca8019a17fb89b390b00bdc7b25d983e212d91c040217a8475",
}
PATCHES = {
  "native128": [
    [
      "float acc[2][4][4]={};",
      "float acc[2][4][4]={};\n    R1_PHASE;"
    ],
    [
      "v3::commit_copy();v3::wait_copy();__syncthreads();",
      "v3::commit_copy();R1_MARK(0);v3::wait_copy();__syncthreads();R1_MARK(1);"
    ],
    [
      "        #pragma unroll\n        for(int kk=0;kk<2;kk++){",
      "        R1_MARK(0);\n        #pragma unroll\n        for(int kk=0;kk<2;kk++){"
    ],
    [
      "                v3::mma_f<BF>(acc[0][j],a0,z);",
      "                R1_MARK(2);\n                v3::mma_f<BF>(acc[0][j],a0,z);"
    ],
    [
      "                v3::mma_f<BF>(acc[1][j],a1,z);",
      "                v3::mma_f<BF>(acc[1][j],a1,z);R1_MARK(3);"
    ],
    [
      "        __syncthreads();\n    }",
      "        __syncthreads();R1_MARK(1);R1_ITER;\n    }"
    ]
  ],
  "rectangular_tiles": [
    [
      "double sum[SEG?J:1][4]={};",
      "double sum[SEG?J:1][4]={};\n    R1_PHASE;"
    ],
    [
      "v3::commit_copy();v3::wait_copy();__syncthreads();",
      "v3::commit_copy();R1_MARK(0);v3::wait_copy();__syncthreads();R1_MARK(1);"
    ],
    [
      "            __syncthreads();\n        }\n        #pragma unroll",
      "            R1_MARK(0);__syncthreads();R1_MARK(1);\n        }\n        R1_MARK(0);\n        #pragma unroll"
    ],
    [
      "                v3::mma_f<BF>(acc[0][j],af[0],b0);",
      "                R1_MARK(2);v3::mma_f<BF>(acc[0][j],af[0],b0);R1_MARK(3);"
    ],
    [
      "                    v3::mma_f<BF>(acc[1][j],af[0],b1);",
      "                    R1_MARK(2);v3::mma_f<BF>(acc[1][j],af[0],b1);"
    ],
    [
      "                    v3::mma_f<BF>(acc[1][j],af[1],b0);",
      "                    v3::mma_f<BF>(acc[1][j],af[1],b0);R1_MARK(3);"
    ],
    [
      "        if constexpr(ASYNC){if(k0+32<d.K)v3::wait_copy();}",
      "        R1_MARK(4);\n        if constexpr(ASYNC){if(k0+32<d.K)v3::wait_copy();}"
    ],
    [
      "        __syncthreads();\n    }",
      "        __syncthreads();R1_MARK(1);R1_ITER;\n    }"
    ]
  ],
  "compact_warp8": [
    [
      "int acc[P][1][4]={};",
      "int acc[P][1][4]={};\n    R1_PHASE;"
    ],
    [
      "        __syncthreads();\n        if constexpr(STREAM_A)",
      "        R1_MARK(0);__syncthreads();R1_MARK(1);\n        if constexpr(STREAM_A)"
    ],
    [
      "                    #pragma unroll\n                    for(int j=0;j<P-i;j++)v3::mma_i(acc[i+j][n],af,bf[j]);",
      "                    R1_MARK(2);\n                    #pragma unroll\n                    for(int j=0;j<P-i;j++)v3::mma_i(acc[i+j][n],af,bf[j]);\n                    R1_MARK(3);"
    ],
    [
      "            #pragma unroll\n            for(int n=0;n<1;n++)for(int i=0;i<P;i++)for(int j=0;j<P-i;j++)",
      "            R1_MARK(2);\n            #pragma unroll\n            for(int n=0;n<1;n++)for(int i=0;i<P;i++)for(int j=0;j<P-i;j++)"
    ],
    [
      "                v3::mma_i(acc[i+j][n],af[i],bf[j][n]);\n        }",
      "                v3::mma_i(acc[i+j][n],af[i],bf[j][n]);\n            R1_MARK(3);\n        }"
    ],
    [
      "        __syncthreads();\n    }",
      "        __syncthreads();R1_MARK(1);R1_ITER;\n    }"
    ],
    [
      "            ppg::finish(d,C,b,i,j,val);",
      "            R1_MARK(5);ppg::finish(d,C,b,i,j,val);R1_MARK(6);"
    ]
  ],
  "simt_fp32": [
    [
      "float acc[TM][TN]={};",
      "float acc[TM][TN]={};\n    R1_PHASE;"
    ],
    [
      "        __syncthreads();\n        #pragma unroll\n        for(int k=0;k<BK;k++){",
      "        R1_MARK(0);__syncthreads();R1_MARK(1);\n        #pragma unroll\n        for(int k=0;k<BK;k++){"
    ],
    [
      "        __syncthreads();\n    }",
      "        R1_MARK(7);__syncthreads();R1_MARK(1);R1_ITER;\n    }"
    ]
  ],
  "simt_kernel": [
    [
      "T acc[TM][TN]={};",
      "T acc[TM][TN]={};\n    R1_PHASE;"
    ],
    [
      "        __syncthreads();\n        simt_tile<T,BM,BN,BK,TM,TN>(As,Bs,ty,tx,acc);\n        __syncthreads();",
      "        R1_MARK(0);__syncthreads();R1_MARK(1);\n        simt_tile<T,BM,BN,BK,TM,TN>(As,Bs,ty,tx,acc);\n        R1_MARK(7);__syncthreads();R1_MARK(1);R1_ITER;"
    ]
  ],
  "batched_direct": [
    [
      "float acc[2][4]={};",
      "float acc[2][4]={};\n    R1_PHASE;"
    ],
    [
      "            v3::mma_f<BF>(acc[n],a,z);",
      "            R1_MARK(2);v3::mma_f<BF>(acc[n],a,z);R1_MARK(3);"
    ],
    [
      "        }\n    }\n    #pragma unroll",
      "        }\n        R1_ITER;\n    }\n    #pragma unroll"
    ]
  ]
}
# No extra barriers. Only thread (0,0,0) in first/middle/last CTA reads
# clock64 or prints; all threads compile the diagnostic control flow.
PHASE = r"""
struct R1Phase {
    bool active;
    unsigned long long last, t[8];
    int iters;
    __device__ R1Phase():active(false),last(0),t{},iters(0){
        unsigned long long id=(static_cast<unsigned long long>(blockIdx.z)*gridDim.y+blockIdx.y)*gridDim.x+blockIdx.x;
        unsigned long long total=static_cast<unsigned long long>(gridDim.x)*gridDim.y*gridDim.z;
        active=(threadIdx.x==0&&threadIdx.y==0&&threadIdx.z==0)&&
               (id==0||id==total/2||id+1==total);
        if(active)last=clock64();
    }
    __device__ __forceinline__ void mark(int p){
        if(active){asm volatile("" ::: "memory");auto now=clock64();t[p]+=now-last;last=now;}
    }
    __device__ __forceinline__ void iter(){if(active)++iters;}
    __device__ void print(const char* name){
        if(active)printf("PP_R1_PHASE kernel=%s cta=%u,%u,%u iterations=%d stage=%llu sync=%llu frag=%llu mma=%llu merge=%llu recon=%llu output=%llu simt=%llu\n",
            name,blockIdx.x,blockIdx.y,blockIdx.z,iters,t[0],t[1],t[2],t[3],t[4],t[5],t[6],t[7]);
    }
};
#define R1_PHASE R1Phase r1phase
#define R1_MARK(p) r1phase.mark(p)
#define R1_ITER r1phase.iter()
#define R1_PRINT(name) r1phase.print(name)
"""
# NVTX ranges identify pp_gemm host calls; GPU work can outlive the range.
# Correlate launches to device activities by CUPTI correlationId.
NVTX = r"""
#include <nvtx3/nvToolsExt.h>
struct R1CallRange {
    R1CallRange(){
        static thread_local unsigned seq=0;
        char label[64];
        std::snprintf(label,sizeof(label),"PP_R1_CALL_%u",++seq);
        nvtxRangePushA(label);
    }
    ~R1CallRange(){nvtxRangePop();}
};
"""
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def replace_once(s,a,b,where):
    if s.count(a)!=1:
        raise ValueError("anchor changed: %s: %r (count %d)"%(where,a[:80],s.count(a)))
    return s.replace(a,b,1)

def phase_source(s):
    s=replace_once(s,"namespace {\nconstexpr size_t WORKSPACE", "namespace {\n"+PHASE+"\nconstexpr size_t WORKSPACE","phase helper")
    for name,patches in PATCHES.items():
        start=s.index("__global__ void "+name+"(")
        end=s.index("\n}\n",start)
        body=s[start:end]
        for a,b in patches:
            body=replace_once(body,a,b,name)
        # compact_warp8 explicitly marks reconstruction/output per scalar;
        # the final mark also captures tail/loop control. Others have a combined epilogue.
        body += '\n    R1_MARK(6);R1_PRINT("'+name+'");'
        s=s[:start]+body+s[end:]
    # Existing V3 diagnostic for the a28 fallback (single CTA/thread print).
    return "#define KERNEL_PROFILE 1\n"+s

def timeline_source(s):
    s=replace_once(s,"#include <cfloat>","#include <cfloat>\n"+NVTX,"nvtx helper")
    anchor='extern "C" int pp_gemm(const pp_gemm_desc* desc,const void* A,const void* B,void* C,cudaStream_t st) {'
    return replace_once(s,anchor,anchor+"\n    R1CallRange r1_call_range;","nvtx call scope")

def verify_sources():
    for name,sha in FROZEN.items():
        p=ROOT/"submission/hw4a"/name
        if digest(p)!=sha:
            raise SystemExit("Frozen Judge source hash mismatch: "+name)
    subprocess.run([sys.executable,str(ROOT/"scripts/package_hw4a.py"),"--out",str(ROOT/"submission/hw4a"),"--check"],check=True)
    s=(ROOT/"submission/hw4a/gemm.cu").read_text()
    return s,timeline_source(s),phase_source(s)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--course-dir",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--nvcc",default="nvcc")
    a=p.parse_args()
    release,timeline,phase=verify_sources()
    if a.self_test:
        assert timeline.count("R1CallRange r1_call_range;")==1
        assert phase.count("R1_PRINT(")==len(PATCHES)+1
        print("Frozen package hashes and all diagnostic anchors OK")
        return 0
    if not a.course_dir or not a.out:p.error("--course-dir and --out required")
    src=a.course_dir.resolve();out=a.out.resolve()
    if out==src or out==ROOT or ROOT in out.parents:
        p.error("use a fresh build directory outside the course directory and repository")
    required=["driver_gemm.cu","driver_common.cuh","pp_gemm.h","pp_attn.h"]
    for name in required:
        if not (src/name).is_file():p.error("missing course file "+name)
    out.mkdir(parents=True,exist_ok=False)
    for name in required:shutil.copy2(src/name,out/name)
    shutil.copy2(ROOT/"submission/hw4a/gemm_device.cuh",out/"gemm_device.cuh")
    source_sha=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip()
    manifest={"repo_sha":source_sha,"frozen":FROZEN,"course_hashes":{n:digest(out/n) for n in required},"builds":{}}
    (out/"nvcc-version.txt").write_text(subprocess.check_output([a.nvcc,"--version"],text=True))
    failures=0
    for kind,source in (("release",release),("timeline",timeline),("phase",phase)):
        cu="gemm_"+kind+".cu";exe="hw4a_"+kind
        (out/cu).write_text(source)
        if kind=="release" and digest(out/cu)!=FROZEN["gemm.cu"]:
            raise SystemExit("release changed during generation")
        cmd=[a.nvcc,"-O3","-std=c++17","-arch=sm_120","-o",exe,"driver_gemm.cu",cu]
        if kind=="timeline":cmd+=["-ldl"]
        # No -G or -lineinfo on release: match official judge compiler flags.
        if kind=="phase":cmd+=["-lineinfo"]
        with (out/("build-"+kind+".log")).open("w") as log:
            rc=subprocess.run(cmd,cwd=out,stdout=log,stderr=subprocess.STDOUT).returncode
        manifest["builds"][kind]={"source_sha256":digest(out/cu),"command":cmd,"exit":rc}
        if rc==0 and (out/exe).is_file():
            manifest["builds"][kind]["binary_sha256"]=digest(out/exe)
        else:
            failures+=1
        (out/"build.json").write_text(json.dumps(manifest,indent=2)+"\n")
        print(kind, "OK" if rc==0 else "FAILED",flush=True)
        if kind=="release" and rc!=0:return 1
    return 1 if failures else 0
if __name__=="__main__":sys.exit(main())
