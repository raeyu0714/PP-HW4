"""Serial arithmetic check. No GPU timing, parallel reduction or TMA emulation."""
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
r3 = (root / 'gemm_r3.cuh').read_text()
r10 = (root / 'gemm_r10.cuh').read_text()
r12 = (root / 'gemm_r12.cuh').read_text()
# Serialize one vector, leaving the other seven warp partials at zero.
r12 = r12.replace('k+=256', 'k++').replace('sums[8],peaks[8]', 'sums[8]{},peaks[8]{}')
src = r'''
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>
using std::isfinite;
using std::min;
unsigned __umulhi(unsigned x,unsigned y){return (uint64_t(x)*y)>>32;}
#define __device__
#define __grid_constant__
#define __global__
#define __shared__
#define __forceinline__ inline
#define __syncthreads()
#define __shfl_down_sync(mask,x,s) (x)
#define __double2ll_rn(x) llrint(x)
#define atomicOr(p,v) (*(p)|=(v))
struct pp_gemm_desc {int M,N,K; double tol;};
struct Dim {int x;int y=0;};
Dim threadIdx{0},blockIdx{0},blockDim{1},gridDim{1};
namespace ppg {
double warp_sum(double x){return x;}
void finish(pp_gemm_desc,void* p,int,int,int,double x){*static_cast<double*>(p)=x;}
}
namespace v2 {
double operand(pp_gemm_desc,const void* src,bool,int,int,int k){return static_cast<const double*>(src)[k];}
}
''' + r3[r3.index('namespace r3 {'):r3.index('template<bool DIRECT>')] + r3[r3.index('bool choose_plan'):r3.index('template<bool ASYNC,bool DIRECT>',r3.index('bool choose_plan'))] + '}\n' + r12 + r10[r10.index('struct WideSum'):r10.index('template<bool LEADER,')] + r'''
int main(){
    std::mt19937 rng(1234);
    {
        pp_gemm_desc loose{1,1,8192,.01};
        int k=loose.K;
        std::vector<double> x(k),y(k);
        std::vector<signed char> a(k),b(k);
        for(int t=0;t<100;t++){
            long double na=0,nb=0,dot=0;
            for(int j=0;j<k;j++){
                x[j]=int(rng())*0x1p-31;
                y[j]=t%2?x[j]:int(rng())*0x1p-31;
                if(t==0)x[j]=0;
                if(t==1)y[j]*=0x1p-60;
                na+=x[j]*x[j];nb+=y[j]*y[j];dot+=x[j]*y[j];
            }
            double ia,ib;
            int bad=0,raw=0;
            r12::pack_radius<8>(loose,x.data(),a.data(),&ia,&bad,true,1,k,0);
            r12::pack_radius<8>(loose,y.data(),b.data(),&ib,&bad,false,1,k,0);
            assert(!bad);
            for(int j=0;j<k;j++)raw+=int(a[j])*int(b[j]);
            assert(fabsl((raw*ia)*ib-dot)<=.00963*sqrtl(na*nb));
        }
        int bad=0;
        double inv;
        x.assign(k,.49/127);x[0]=1;
        r12::pack_radius<8>(loose,x.data(),a.data(),&inv,&bad,true,1,k,0);
        assert(bad);
        pp_gemm_desc pad{128,128,777,1e-12};
        r3::Plan plan{};Projection proj{};double radius=0;
        assert(r12::radius_plan(pad.K,pad.tol,radius,plan,false,true));
        assert(radius<.999*0x1p47&&project_plan(plan,pad.K,radius,pad.tol,proj));
        std::vector<signed char> data(128*896*plan.n,123);
        double ea[128]={},eb[128]={};
        blockIdx.x=127;bad=0;
        r12::pack_radius<48>(pad,nullptr,data.data(),ea,&bad,true,plan.n,896,radius,false,false,127);
        for(int j=0;j<plan.n;j++)for(int t=0;t<896;t++){
            assert(data[(j*128+127)*896+t]==0);
            assert(data[(j*128+126)*896+t]==123);
        }
        blockIdx.x=0;
        double output=7;
        threadIdx.x=127;
        project_rows<0,true>(pad,nullptr,&output,ea,eb,proj,0,128,127,127);
        threadIdx.x=0;blockIdx.y=127;
        project_rows<0,true>(pad,nullptr,&output,ea,eb,proj,0,128,127,127);
        assert(output==7);
        blockIdx.y=0;
        printf("100 INT8 comparisons, guard rejection and ragged CRT padding passed\n");
    }
    for(auto plan:r3::plans){
        auto table=make_reducers(plan);
        for(int j=0;j<plan.n;j++){
            int p=plan.mod[j],bound=65536*127*127;
            for(int t=0;t<10000;t++){
                int x=t==0?-bound:t==1?bound:t==2?-1:t==3?0:int(rng()%(2*bound+1))-bound;
                assert(int(residue_byte(x,table.plane[j]))==(x%p+p)%p);
            }
        }
    }
    for(int ny=1;ny<=75;ny++)for(int nx:{1,13,64,128}){
        std::vector<int> hits(nx*ny);
        for(int i=0;i<ny;i++)for(int j=0;j<nx;j++){
            int y=i,x=j;
            grouped_tile(y,x,ny,nx);
            assert(x>=0&&x<nx&&y>=0&&y<ny&&++hits[y*nx+x]==1);
        }
    }
    rng.seed(1234);
    int projected=0;
    for(int j=0;j<100000;j++){
        long long wide=(int64_t(rng())<<15)-int64_t(1ull<<46);
        int small=int(rng()%(1u<<30))-(1<<29);
        if(j<2){wide=(1ll<<47)-1;small=(1<<29)-1;if(j==1){wide=-wide;small=-small;}}
#define VERIFY(P) assert((r12::centered<48,P>(wide)==r3::residue<P>(wide)));assert((r12::centered<32,P>(small)==r3::residue<P>(small)))
        VERIFY(251); VERIFY(241); VERIFY(239); VERIFY(233);
        VERIFY(229); VERIFY(227); VERIFY(223); VERIFY(211);
        VERIFY(199); VERIFY(197); VERIFY(193); VERIFY(191);
        VERIFY(181); VERIFY(179); VERIFY(173); VERIFY(167);
#undef VERIFY
    }
    rng.seed(1234);
    int checked=0,rejected=0,fewer=0,equal=0,more=0;
    for(bool compact:{false,true})
    for(int k:{64,127,512,1025,2048,4096,6144,8192,16384,65536})
    for(double tol:{1e-5,1e-6,1e-8,1e-10,1e-12,1e-13})
    for(int shape=0;shape<8;shape++){
        if(compact&&(k<2048||tol<1e-12))continue;
        int kp=(k+127)/128*128;
        pp_gemm_desc d{1,1,k,tol};
        r3::Plan plan{},old{};
        double radius=0;
        assert(r12::radius_plan(k,tol,radius,plan,compact,tol>=1e-5));
        if(compact&&tol==1e-5&&k==8192)assert(plan.n==6);
        if(compact&&tol==1e-5&&k==16384)assert(plan.n==7);
        if(k==8192&&tol==1e-12)assert(plan.n==(compact?12:13));
        std::vector<double> a(k),b(k);
        long double dot=0,aa=0,bb=0;
        for(int i=0;i<k;i++){
            double x=int(rng())*0x1p-31,y=int(rng())*0x1p-31;
            if(shape==0)x=y=0;
            if(shape==1)x=y=i==0?1:0;
            if(shape==2)y=-x;
            if(shape==3){x=ldexp(x,440);y=ldexp(y,-440);}
            if(shape==4){x=ldexp(x,-440);y=ldexp(y,-440);}
            if(shape==5){x=ldexp(x,440);y=ldexp(y,440);}
            if(shape==6){x=1;y=i%2?-1:1;}
            a[i]=x;b[i]=y;
            dot+=(long double)x*y;aa+=(long double)x*x;bb+=(long double)y*y;
        }
        std::vector<signed char> u(plan.n*kp),v(plan.n*kp);
        double ia,ib,out=0;int bad=0;
        r12::pack_radius(d,a.data(),u.data(),&ia,&bad,true,plan.n,kp,radius,compact);
        r12::pack_radius(d,b.data(),v.data(),&ib,&bad,false,plan.n,kp,radius,compact);
        if(bad){assert(compact);rejected++;continue;}
        int raw[16]={};
        for(int j=0;j<plan.n;j++)for(int i=j*kp;i<(j+1)*kp;i++)
            raw[j]+=int(u[i])*int(v[i]);
        reconstruct_lazy(d,raw,&out,&ia,&ib,plan,0,1);
        double fast;
        if(plan.n<=12)reconstruct_lazy<double,QuotientSum<3>>(d,raw,&fast,&ia,&ib,plan,0,1);
        else reconstruct_lazy<double,QuotientSum<4>>(d,raw,&fast,&ia,&ib,plan,0,1);
        assert(fast==out);
        unsigned char bytes[16]={};
        auto table=make_reducers(plan);
        for(int i=0;i<plan.n;i++)bytes[i]=residue_byte(raw[i],table.plane[i]);
        double packed;
        if(plan.n<=12)reconstruct_lazy<double,QuotientSum<3,true>>(d,bytes,&packed,&ia,&ib,plan,0,1);
        else reconstruct_lazy<double,QuotientSum<4,true>>(d,bytes,&packed,&ia,&ib,plan,0,1);
        assert(packed==out);
        Projection proj{};
        if(compact&&k<=16384&&project_plan(plan,k,radius,tol,proj)){
            double v=projected_dot<0>(proj,bytes,1)*ia*ib;
            if(plan.n==6)assert(projected_dot<6>(proj,bytes,1)==projected_dot<0>(proj,bytes,1));
            if(plan.n==12)assert(projected_dot<12>(proj,bytes,1)==projected_dot<0>(proj,bytes,1));
            assert(fabsl(v-out)<=.05*tol*sqrtl(aa*bb));
            assert(fabsl(v-dot)<=tol*sqrtl(aa*bb));
            projected++;
        }
        assert(fabsl(out-dot)<=tol*sqrtl(aa*bb));
        checked++;
        if(shape==7&&!compact){
            // R4 analyzer for the two generated dense vectors.
            auto bits=[&](const std::vector<double>& z,long double norm){
                double mx=0;for(auto value:z)mx=fmax(mx,fabs(value));
                int e;frexp(mx,&e);
                return int(ceil(log2(4*sqrt(k/ldexp(double(norm),-2*e))/tol)))+1;
            };
            int q=std::max(bits(a,aa),bits(b,bb));
            if(r3::choose_plan(k,q,old)){
                if(plan.n<old.n)fewer++;else if(plan.n==old.n)equal++;else more++;
            }
        }
        if(compact){
            // Almost every scaled entry lies just below a rounding midpoint.
            a.assign(k,0.49/radius);a[0]=1;bad=0;
            r12::pack_radius(d,a.data(),u.data(),&ia,&bad,true,plan.n,kp,radius,true);
            assert(bad);
        }
        for(double invalid:{0x1p-480,0x1p480,double(NAN),double(INFINITY)}){
            a.assign(k,invalid);bad=0;
            r12::pack_radius(d,a.data(),u.data(),&ia,&bad,true,plan.n,kp,radius,compact);
            assert(bad);
        }
    }
    assert(checked>=400 && projected>=100);
    printf("Projected dot comparisons %d\n",projected);
    const int k=16384;
    pp_gemm_desc d{1,1,k,1e-5};
    double radius;
    r3::Plan plan{};
    assert(r12::radius_plan(k,d.tol,radius,plan,true,true,true)&&plan.n==6);
    Projection proj{};
    assert(project_plan(plan,k,radius,d.tol,proj));
    std::vector<double> a(k),b(k);
    std::vector<signed char> u(k*6),v(k*6);
    for(int t=0;t<96;t++){
        long double ref=0,na=0,nb=0;
        for(int j=0;j<k;j++){
            a[j]=int(rng())*0x1p-31;
            b[j]=t%2?int(rng())*0x1p-31:a[j];
            ref+=a[j]*b[j];na+=a[j]*a[j];nb+=b[j]*b[j];
        }
        int bad=0;
        double ia,ib;
        r12::pack_radius<32>(d,a.data(),u.data(),&ia,&bad,true,6,k,radius,true,true);
        r12::pack_radius<32>(d,b.data(),v.data(),&ib,&bad,false,6,k,radius,true,true);
        assert(!bad);
        unsigned char residues[6]={};
        for(int j=0;j<6;j++){
            int x=0;
            for(int i=j*k;i<(j+1)*k;i++)x+=int(u[i])*int(v[i]);
            residues[j]=residue_byte(x,make_reducers(plan).plane[j]);
        }
        assert(fabsl(projected_dot<6>(proj,residues,1)*ia*ib-ref)<d.tol*sqrtl(na*nb));
    }
    printf("Serial dot checks %d, guard rejections %d, dense plans fewer/equal/more %d/%d/%d\n",
           checked,rejected,fewer,equal,more);
}
'''
with tempfile.TemporaryDirectory() as tmp:
    exe = Path(tmp) / 'verify'
    subprocess.run(['g++','-std=c++17','-O2','-fsanitize=undefined',
                    '-fno-sanitize-recover=all','-x','c++','-','-o',exe],
                   input=src,text=True,check=True)
    subprocess.run([exe], check=True)
for tile in (32,64,128):
    for tiles in (1,2,7,64):
        rows = set()
        for r in range(tile*tiles):
            for digit in range(2):
                packed = 2*(r//tile)*tile + r%tile + digit*tile
                start = r-r%tile
                assert packed == 2*start + digit*tile + (r-start)
                rows.add(packed)
        assert rows == set(range(2*tile*tiles))
print('Joined high/low row coverage passed')
