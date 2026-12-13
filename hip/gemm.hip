// AMD report port of GEMM: shared register tiles, guarded precision dispatch,
// wave32 matrix tiles where rocWMMA is available, conservative FP64 fallback.
#include "gemm_device_hip.h"
#include <algorithm>
#include <limits>

namespace {
using namespace pphip;

template<int BM,int BN,int BK,int TM,int TN,bool Comp>
__global__ void vector_gemm(pp_gemm_desc d,const void* A,const void* B,void* C){
    constexpr int TX=BN/TN,TH=(BM/TM)*TX;
    __shared__ double a[BM][BK+1],b[BK][BN+1];
    int t=threadIdx.x,rr=t/TX*TM,cc=t%TX*TN;
    int row=blockIdx.y*BM,col=blockIdx.x*BN,batch=blockIdx.z;
    double total[TM][TN]={},corr[TM][TN]={};
    for(int k0=0;k0<d.K;k0+=BK){
        for(int x=t;x<BM*BK;x+=TH){
            int i=x/BK,k=x%BK;
            a[i][k]=row+i<d.M&&k0+k<d.K?load(A,d.typeAB,ai(d,batch,row+i,k0+k)):0.;
        }
        for(int x=t;x<BK*BN;x+=TH){
            int k=x/BN,j=x%BN;
            b[k][j]=col+j<d.N&&k0+k<d.K?load(B,d.typeAB,bi(d,batch,k0+k,col+j)):0.;
        }
        __syncthreads();
        if constexpr(Comp){
            double part[TM][TN]={};
            tile::simt<double,BM,BN,BK,TM,TN>(a,b,rr,cc,part);
            #pragma unroll
            for(int i=0;i<TM;++i)
                #pragma unroll
                for(int j=0;j<TN;++j)compensated(part[i][j],total[i][j],corr[i][j]);
        }else tile::simt<double,BM,BN,BK,TM,TN>(a,b,rr,cc,total);
        __syncthreads();
    }
    #pragma unroll
    for(int i=0;i<TM;++i)
        #pragma unroll
        for(int j=0;j<TN;++j)
            if(row+rr+i<d.M&&col+cc+j<d.N)finish(d,C,batch,row+rr+i,col+cc+j,total[i][j]);
}

template<int BM,int BN,int TM,int TN>
void launch_vector(pp_gemm_desc d,const void* A,const void* B,void* C,hipStream_t st){
    dim3 grid(ceildiv(d.N,BN),ceildiv(d.M,BM),d.batch);
    constexpr int TH=(BM/TM)*(BN/TN);
    if(d.K>8192&&d.tol<1e-10)
        vector_gemm<BM,BN,16,TM,TN,true><<<grid,TH,0,st>>>(d,A,B,C);
    else vector_gemm<BM,BN,16,TM,TN,false><<<grid,TH,0,st>>>(d,A,B,C);
}

// AMD-specific wave32 mapping: contiguous K lanes, one wave per output.
// No partial output workspace; reduction stays within a wave.
__global__ void skinny_wave32(pp_gemm_desc d,const void* A,const void* B,void* C){
    int lane=threadIdx.x&31,w=threadIdx.x>>5;
    int64_t count=int64_t(d.M)*d.N*d.batch;
    for(int64_t z=int64_t(blockIdx.x)*8+w;z<count;z+=int64_t(gridDim.x)*8){
        int j=z%d.N,i=z/d.N%d.M,b=z/(int64_t(d.M)*d.N);
        double sum=0.,corr=0.,part=0.;
        int t=0;
        for(int k=lane;k<d.K;k+=32){
            part=fma(load(A,d.typeAB,ai(d,b,i,k)),load(B,d.typeAB,bi(d,b,k,j)),part);
            if(++t==128){compensated(part,sum,corr);part=0.;t=0;}
        }
        compensated(part,sum,corr);
        #pragma unroll
        for(int step=16;step;step/=2)sum+=__shfl_down(sum,step,32);
        if(!lane)finish(d,C,b,i,j,sum);
    }
}

#if PP_AMD_WMMA
// Row-wise relative L2 guard, matching the normalized GEMM error model.
// Explicitly zero half subnormals in both guard and compute.
__global__ void half_guard(pp_gemm_desc d,const void* p,bool left,int* reject,double eps){
    int rows=left?d.M:d.N;
    int64_t total=int64_t(rows)*d.batch;
    __shared__ double norms[256],errs[256];
    int tid=threadIdx.x;
    for(int64_t z=blockIdx.x;z<total;z+=gridDim.x){
        int batch=z/rows,r=z%rows;
        double n=0.,e=0.;bool bad=false;
        for(int k=tid;k<d.K;k+=256){
            double v=load(p,d.typeAB,left?ai(d,batch,r,k):bi(d,batch,k,r));
            if(!isfinite(v)||fabs(v)>32768.){bad=true;continue;}
            double delta=double(tile::half_value(v))-v;
            n=fma(v,v,n);e=fma(delta,delta,e);
        }
        if(bad)atomicExch(reject,1);
        norms[tid]=n;errs[tid]=e;__syncthreads();
        for(int step=128;step;step/=2){
            if(tid<step){norms[tid]+=norms[tid+step];errs[tid]+=errs[tid+step];}
            __syncthreads();
        }
        if(!tid&&errs[0]>eps*eps*norms[0])atomicExch(reject,1);
        __syncthreads();
    }
}
bool guarded_half(pp_gemm_desc d,const void* A,const void* B,hipStream_t st){
    // FP32 dot error bound gamma_K and a conservative conversion margin.
    double u=0x1p-24,ku=d.K*u,eps=std::min(0.0005,d.tol/16.);
    if(ku>=.5||2*eps+eps*eps+ku/(1-ku)*(1+eps)*(1+eps)>d.tol/2.)return false;
    int* flag=nullptr;int host=1;
    if(hipMalloc(reinterpret_cast<void**>(&flag),sizeof(int))!=hipSuccess)return false;
    bool ok=hipMemsetAsync(flag,0,sizeof(int),st)==hipSuccess;
    if(ok){
        half_guard<<<int(std::min<int64_t>(65535,int64_t(d.M)*d.batch)),256,0,st>>>(d,A,true,flag,eps);
        half_guard<<<int(std::min<int64_t>(65535,int64_t(d.N)*d.batch)),256,0,st>>>(d,B,false,flag,eps);
        ok=hipGetLastError()==hipSuccess&&hipMemcpyAsync(&host,flag,sizeof(int),hipMemcpyDeviceToHost,st)==hipSuccess;
    }
    // Free only after queued uses finish, including a failed copy/launch.
    bool synced=hipStreamSynchronize(st)==hipSuccess;
    hipFree(flag);return ok&&synced&&!host;
}
template<int WM,int WN>
__global__ void matrix_gemm(pp_gemm_desc d,const void* A,const void* B,void* C){
    constexpr int BM=16*WM,BN=16*WN,TH=32*WM*WN;
    using H=tile::Half;
    __shared__ __align__(16) H a[BM][16],b[16][BN];
    __shared__ __align__(16) float out[BM][BN];
    int tid=threadIdx.x,w=tid/32,r=w/WN*16,c=w%WN*16;
    int row=blockIdx.y*BM,col=blockIdx.x*BN,batch=blockIdx.z;
    tile::Acc accum;tile::clear(accum);
    for(int k0=0;k0<d.K;k0+=16){
        for(int x=tid;x<BM*16;x+=TH){
            int i=x/16,k=x%16;
            a[i][k]=tile::half_stage(row+i<d.M&&k0+k<d.K?load(A,d.typeAB,ai(d,batch,row+i,k0+k)):0.);
        }
        for(int x=tid;x<16*BN;x+=TH){
            int k=x/BN,j=x%BN;
            b[k][j]=tile::half_stage(col+j<d.N&&k0+k<d.K?load(B,d.typeAB,bi(d,batch,k0+k,col+j)):0.);
        }
        __syncthreads();
        tile::product<false>(accum,&a[r][0],16,&b[0][c],BN);
        __syncthreads();
    }
    tile::write(&out[r][c],BN,accum);__syncthreads();
    for(int x=tid;x<BM*BN;x+=TH){
        int i=x/BN,j=x%BN;
        if(row+i<d.M&&col+j<d.N)finish(d,C,batch,row+i,col+j,double(out[i][j]));
    }
}
#endif
} // namespace

int pp_gemm_init(){return 0;}
void pp_gemm_finalize(){}
int pp_gemm(const pp_gemm_desc* desc,const void* A,const void* B,void* C,hipStream_t st){
    if(!desc||!A||!B||!C)return 1;
    pp_gemm_desc d=*desc;
    if(d.M<=0||d.N<=0||d.K<=0||d.batch<=0||d.batch>65535||
       !std::isfinite(d.alpha)||!std::isfinite(d.beta)||!std::isfinite(d.tol)||d.tol<=0)return 1;
    const bool base=base_mode("PP_GEMM_MODE"),vec=vector_only("PP_GEMM_MODE");
    const char* path=nullptr;
    if(!base&&!vec&&std::min(d.M,d.N)<=16&&d.K>=64&&wave32()){
        int blocks=int(std::min<int64_t>(65535,(int64_t(d.M)*d.N*d.batch+7)/8));
        skinny_wave32<<<blocks,256,0,st>>>(d,A,B,C);
        path="amd_wave32_skinny";
    }
#if PP_AMD_WMMA
    else if(!vec&&d.tol>=.001&&d.M>=16&&d.N>=16&&d.K>=16&&matrix_device()&&guarded_half(d,A,B,st)){
        if(base){
            matrix_gemm<1,1><<<dim3(ceildiv(d.N,16),ceildiv(d.M,16),d.batch),32,0,st>>>(d,A,B,C);
            path="amd_wmma16";
        }else{
            matrix_gemm<2,2><<<dim3(ceildiv(d.N,32),ceildiv(d.M,32),d.batch),128,0,st>>>(d,A,B,C);
            path="amd_wmma32";
        }
    }
#endif
    else if(base||vec){
        launch_vector<32,32,2,2>(d,A,B,C,st);path="amd_fp64_tile32";
    }else if(d.N>=d.M/2){
        launch_vector<32,64,4,2>(d,A,B,C,st);path="amd_fp64_tile32x64";
    }else{
        launch_vector<64,32,2,4>(d,A,B,C,st);path="amd_fp64_tile64x32";
    }
    trace("PP_GEMM_TRACE","PP_GEMM",path);
    return hipGetLastError()==hipSuccess?0:1;
}
