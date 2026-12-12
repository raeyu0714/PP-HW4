"""Host-check the exact CUDA CRT arithmetic against native unsigned __int128."""
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
old = (root / "gemm_r3.cuh").read_text()
new = (root / "gemm_r10.cuh").read_text()
src = """
#include <random>
#include <cassert>
#include <climits>
#define __device__
#define __forceinline__ inline
""" + old[old.index("namespace r3 {"):old.index("// Each addend")] + """
}
""" + new[new.index("struct WideSum"):new.index("template<class Scale,")] + """
using U = unsigned __int128;
U unpack(r3::U128 a) {
    U x=0;
    for(int j=3;j>=0;j--) x=(x<<32)|a.w[j];
    return x;
}
template<class Sum> r3::U128 replay(const r3::Plan& plan,const int* raw){
    int plane=1,idx=0;
""" + new[new.index("        Sum sum{};"):new.index("        bool neg=")] + """
    return x;
}
int main(){
    std::mt19937 rng(42);
    for(auto plan:r3::plans){
        U m=unpack(plan.modulus);
        assert(m < (U(1)<<124));
        for(int test=0;test<10000;test++){
            int raw[16];
            U ref=0;
            for(int i=0;i<plan.n;i++){
                unsigned p=plan.mod[i];
                int x=test==0?0:test==1?INT_MIN:test==2?INT_MAX:
                      test==3?-int((m/p)%p):test==4?1:test==5?-1:int(rng());
                raw[i]=x;
                unsigned r=(x%int(p)+int(p))%int(p);
                ref+=(m/p)*((r*plan.inv[i])%p);
            }
            assert(unpack(replay<WideSum>(plan,raw))==ref%m);
            auto q=plan.n<=12 ? replay<QuotientSum<3>>(plan,raw):replay<QuotientSum<4>>(plan,raw);
            assert(unpack(q)==ref%m);
        }
    }
}
"""
with tempfile.TemporaryDirectory() as tmp:
    exe = Path(tmp) / "verify"
    subprocess.run(["g++", "-std=c++17", "-O2", "-fsanitize=undefined",
                    "-fno-sanitize-recover=all", "-x", "c++", "-", "-o", exe],
                   input=src, text=True, check=True)
    subprocess.run([exe], check=True)
print("All 160000 CRT reconstruction checks passed")
