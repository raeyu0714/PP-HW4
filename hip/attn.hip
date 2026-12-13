// HIP FlashAttention: every QK and PV product uses gemm_device_hip.h.
// Full S/P is never allocated, and no result is reused between calls.
#include "gemm_device_hip.h"
#if __has_include("pp_attn_hip.h")
#include "pp_attn_hip.h"
#elif __has_include("pp_attn.h")
#include "pp_attn.h"
#else
#error "Use the official HIP attention header"
#endif
#include <algorithm>

namespace {
using namespace pphip;

template<int D,int R>
__global__ void fused_vector(pp_attn_desc d,const void* Q,const void* K,const void* V,void* O){
    constexpr int N=16,TH=R*16;
    __shared__ double qs[R][D],ks[N][D],vs[D][N];
    __shared__ double scores[R][N],weights[R][N],mx[R],den[R],rescale[R];
    int t=threadIdx.x,r=t/16,l=t%16,b=blockIdx.y,q0=blockIdx.x*R;
    int shift=d.Nkv-d.Nq;
    int end=d.Nkv;
    if(d.causal&&q0+R+shift<end)end=q0+R+shift;
    int64_t qb=int64_t(b)*d.Nq*D,kb=int64_t(b)*d.Nkv*D;
    for(int x=t;x<R*D;x+=TH){
        int i=x/D,c=x%D;qs[i][c]=q0+i<d.Nq?load(Q,d.dtype,qb+int64_t(q0+i)*D+c):0.;
    }
    if(t<R){mx[t]=-INFINITY;den[t]=0.;}
    double out[D/16]={};
    __syncthreads();
    for(int key=0;key<end;key+=N){
        for(int x=t;x<N*D;x+=TH){
            int j=x/D,c=x%D;bool valid=key+j<end;
            ks[j][c]=valid?load(K,d.dtype,kb+int64_t(key+j)*D+c):0.;
            vs[c][j]=valid?load(V,d.dtype,kb+int64_t(key+j)*D+c):0.;
        }
        __syncthreads();
        bool valid=q0+r<d.Nq&&key+l<end&&(!d.causal||key+l<=q0+r+shift);
        scores[r][l]=valid?d.scale*tile::dot<double,D>(qs[r],ks[l]):-INFINITY;
        __syncthreads();
        if(!l){
            double top=mx[r];
            for(int j=0;j<N;++j)top=fmax(top,scores[r][j]);
            double a=den[r]>0.?exp(mx[r]-top):0.,sum=0.;
            for(int j=0;j<N;++j){
                double p=scores[r][j]==-INFINITY?0.:exp(scores[r][j]-top);
                weights[r][j]=p;sum+=p;
            }
            rescale[r]=a;den[r]=den[r]*a+sum;mx[r]=top;
        }
        __syncthreads();
        #pragma unroll
        for(int j=0;j<D/16;++j)out[j]=tile::dot<double,N>(weights[r],vs[l+16*j],out[j]*rescale[r]);
        __syncthreads();
    }
    if(q0+r<d.Nq){
        #pragma unroll
        for(int j=0;j<D/16;++j)store(O,d.dtype,qb+int64_t(q0+r)*D+l+16*j,den[r]>0.?out[j]/den[r]:0.);
    }
}

#if PP_AMD_WMMA
// A row L2 conversion check for Q/K; their original RMS is <= 4.
// Cauchy-Schwarz then bounds the perturbation of each score.
template<int D>
__global__ void qk_guard(pp_attn_desc d,const void* p,int rows,double eps,int* flag){
    __shared__ double err[128];int t=threadIdx.x;
    int64_t total=int64_t(d.B)*rows;
    for(int64_t r=blockIdx.x;r<total;r+=gridDim.x){
        double e=0.;
        if(t<D){
            double v=load(p,d.dtype,r*D+t);
            if(!isfinite(v)||fabs(v)>4.)atomicExch(flag,1);
            else{double delta=double(tile::half_value(v))-v;e=delta*delta;}
        }
        err[t]=e;__syncthreads();
        for(int step=64;step;step/=2){
            if(t<step)err[t]+=err[t+step];
            __syncthreads();
        }
        if(!t&&err[0]>D*eps*eps)atomicExch(flag,1);
        __syncthreads();
    }
}
// V is checked using the exact denominator of the attention error metric:
// maximum original |V| in each batch/column.
template<int D>
__global__ void value_guard(pp_attn_desc d,const void* V,int* flag){
    __shared__ double maxv[128],maxe[128];
    int t=threadIdx.x,b=blockIdx.x/D,c=blockIdx.x%D;
    double v0=0.,e0=0.;
    for(int j=t;j<d.Nkv;j+=128){
        double v=load(V,d.dtype,(int64_t(b)*d.Nkv+j)*D+c);
        if(!isfinite(v)||fabs(v)>32768.)atomicExch(flag,1);
        else{v0=fmax(v0,fabs(v));e0=fmax(e0,fabs(double(tile::half_value(v))-v));}
    }
    maxv[t]=v0;maxe[t]=e0;__syncthreads();
    for(int step=64;step;step/=2){
        if(t<step){maxv[t]=fmax(maxv[t],maxv[t+step]);maxe[t]=fmax(maxe[t],maxe[t+step]);}
        __syncthreads();
    }
    if(!t&&maxe[0]>d.tol/8.*maxv[0])atomicExch(flag,1);
}
template<int D>
__global__ void fused_matrix(pp_attn_desc d,const void* Q,const void* K,const void* V,void* O,int* flag){
    constexpr int R=16,N=32,TH=128;
    using H=tile::Half;
    __shared__ __align__(16) H qs[R][D],ks[N][D],vs[N][D],p[R][N];
    __shared__ __align__(16) float scores[R][N],product[R][D],out[R][D];
    __shared__ float mx[R],den[R],rescale[R],errsum[R];
    int t=threadIdx.x,w=t/32,b=blockIdx.y,q0=blockIdx.x*R,shift=d.Nkv-d.Nq;
    int end=d.Nkv;
    if(d.causal&&q0+R+shift<end)end=q0+R+shift;
    int64_t qb=int64_t(b)*d.Nq*D,kb=int64_t(b)*d.Nkv*D;
    for(int x=t;x<R*D;x+=TH){
        int r=x/D,c=x%D;qs[r][c]=tile::half_stage(q0+r<d.Nq?load(Q,d.dtype,qb+int64_t(q0+r)*D+c):0.);
        out[r][c]=0.f;
    }
    if(t<R){mx[t]=-INFINITY;den[t]=0.f;errsum[t]=0.f;}
    __syncthreads();
    for(int key=0;key<end;key+=N){
        for(int x=t;x<N*D;x+=TH){
            int j=x/D,c=x%D;bool valid=key+j<end;
            ks[j][c]=tile::half_stage(valid?load(K,d.dtype,kb+int64_t(key+j)*D+c):0.);
            vs[j][c]=tile::half_stage(valid?load(V,d.dtype,kb+int64_t(key+j)*D+c):0.);
        }
        __syncthreads();
        if(w<2){
            tile::Acc acc;tile::clear(acc);
            #pragma unroll
            for(int k=0;k<D;k+=16)tile::product<true>(acc,&qs[0][k],D,&ks[w*16][k],D);
            tile::write(&scores[0][w*16],N,acc);
        }
        __syncthreads();
        if(t<R){
            int r=t;float top=mx[r];
            for(int j=0;j<N;++j){
                bool ok=q0+r<d.Nq&&key+j<end&&(!d.causal||key+j<=q0+r+shift);
                scores[r][j]=ok?float(d.scale)*scores[r][j]:-INFINITY;
                top=fmaxf(top,scores[r][j]);
            }
            float a=den[r]>0.f?expf(mx[r]-top):0.f,sum=0.f,e=0.f;
            // Scale the positive weights by 32 to reduce half underflow.
            // Track actual quantization error over all key panels in the same scale.
            for(int j=0;j<N;++j){
                float x=scores[r][j]==-INFINITY?0.f:32.f*expf(scores[r][j]-top);
                float h=tile::half_value(x);p[r][j]=H(h);sum+=x;e+=fabsf(h-x);
            }
            den[r]=den[r]*a+sum;errsum[r]=errsum[r]*a+e;
            mx[r]=top;rescale[r]=a;
        }
        __syncthreads();
        for(int c=w*16;c<D;c+=64){
            tile::Acc acc;tile::clear(acc);
            tile::product<false>(acc,&p[0][0],N,&vs[0][c],D);
            tile::product<false>(acc,&p[0][16],N,&vs[16][c],D);
            tile::write(&product[0][c],D,acc);
        }
        __syncthreads();
        for(int x=t;x<R*D;x+=TH){
            int r=x/D,c=x%D;out[r][c]=fmaf(out[r][c],rescale[r],product[r][c]);
        }
        __syncthreads();
    }
    if(t<R&&q0+t<d.Nq&&(!(den[t]>0.f)||errsum[t]>float(d.tol/8.)*den[t]))atomicExch(flag,1);
    for(int x=t;x<R*D;x+=TH){
        int r=x/D,c=x%D;
        if(q0+r<d.Nq)store(O,d.dtype,qb+int64_t(q0+r)*D+c,den[r]>0.f?double(out[r][c]/den[r]):0.);
    }
}
// 0: completed and accepted guard; 1: error; -1: safe fallback/recompute.
template<int D>
int try_matrix(pp_attn_desc d,const void* Q,const void* K,const void* V,void* O,hipStream_t st){
    if(d.dtype==PP_FP32||d.tol<.02||d.Nq<128||d.Nkv<128||!matrix_device())return -1;
    // Bound score perturbation from converted Q/K and FP32 accumulation.
    double ku=D*0x1p-24,gamma=ku/(1-ku),scale=fabs(d.scale);
    double eps=0x1p-11;
    if(scale>0.){
        // Score perturbation <= tol/8; softmax L1 perturbation <= 2*delta.
        double budget=d.tol/(8.*scale*D)-16.*gamma;
        if(budget<=0.)return -1;
        eps=std::min(eps,budget/9.);
    }
    // Host reads only a single GPU-computed status flag; no input data.
    int* flag=nullptr;int host=1;
    if(hipMalloc(reinterpret_cast<void**>(&flag),sizeof(int))!=hipSuccess)return -1;
    bool ok=hipMemsetAsync(flag,0,sizeof(int),st)==hipSuccess;
    if(ok){
        qk_guard<D><<<std::min(65535,d.B*d.Nq),128,0,st>>>(d,Q,d.Nq,eps,flag);
        qk_guard<D><<<std::min(65535,d.B*d.Nkv),128,0,st>>>(d,K,d.Nkv,eps,flag);
        value_guard<D><<<d.B*D,128,0,st>>>(d,V,flag);
        ok=hipGetLastError()==hipSuccess&&hipMemcpyAsync(&host,flag,sizeof(int),hipMemcpyDeviceToHost,st)==hipSuccess;
    }
    bool sync=hipStreamSynchronize(st)==hipSuccess;
    if(!ok||!sync||host){hipFree(flag);return sync?-1:1;}
    fused_matrix<D><<<dim3(ceildiv(d.Nq,16),d.B),128,0,st>>>(d,Q,K,V,O,flag);
    ok=hipGetLastError()==hipSuccess&&hipMemcpyAsync(&host,flag,sizeof(int),hipMemcpyDeviceToHost,st)==hipSuccess;
    sync=hipStreamSynchronize(st)==hipSuccess;
    hipFree(flag);
    if(!ok||!sync)return 1;
    return host?-1:0;
}
#endif

template<int D>
int dispatch(pp_attn_desc d,const void* Q,const void* K,const void* V,void* O,hipStream_t st){
    bool base=base_mode("PP_ATTN_MODE"),vec=vector_only("PP_ATTN_MODE");
#if PP_AMD_WMMA
    if(!vec){
        int rc=try_matrix<D>(d,Q,K,V,O,st);
        if(rc>=0){if(!rc)trace("PP_ATTN_TRACE","PP_ATTN","amd_wmma_online");return rc;}
    }
#endif
    if(base||vec){
        fused_vector<D,4><<<dim3(ceildiv(d.Nq,4),d.B),64,0,st>>>(d,Q,K,V,O);
        trace("PP_ATTN_TRACE","PP_ATTN","amd_fp64_online4");
    }else{
        fused_vector<D,8><<<dim3(ceildiv(d.Nq,8),d.B),128,0,st>>>(d,Q,K,V,O);
        trace("PP_ATTN_TRACE","PP_ATTN","amd_fp64_online8");
    }
    return hipGetLastError()==hipSuccess?0:1;
}
} // namespace

int pp_attn_init(){return 0;}
void pp_attn_finalize(){}
int pp_attention(const pp_attn_desc* desc,const void* Q,const void* K,const void* V,void* O,hipStream_t st){
    if(!desc||!Q||!K||!V||!O)return 1;
    pp_attn_desc d=*desc;
    if(d.B<1||d.B>256||d.Nq<1||d.Nq>32768||d.Nkv<1||d.Nkv>131072||
       (d.causal&&d.Nq>d.Nkv)||!std::isfinite(d.scale)||!std::isfinite(d.tol)||d.tol<=0)return 1;
    if(d.D==64)return dispatch<64>(d,Q,K,V,O,st);
    if(d.D==128)return dispatch<128>(d,Q,K,V,O,st);
    return 1;
}
