#pragma once
// HIP version of the common GEMM device API. No NVIDIA PTX/TMA dependency.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#if __has_include("pp_gemm_hip.h")
#include "pp_gemm_hip.h"
#elif __has_include("pp_gemm.h")
#include "pp_gemm.h"
#else
#error "Use the official HIP course interface header"
#endif
#include <stdint.h>
#include <cmath>
#include <type_traits>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#if !defined(PP_AMD_DISABLE_WMMA) && __has_include(<rocwmma/rocwmma.hpp>)
#include <rocwmma/rocwmma.hpp>
#define PP_AMD_WMMA 1
#else
#define PP_AMD_WMMA 0
#endif
namespace pphip {
inline bool base_mode(const char* key) {
    const char* s=std::getenv(key);
    return s && !std::strcmp(s,"amd_base");
}
inline bool vector_only(const char* key) {
    const char* s=std::getenv(key);
    return s && !std::strcmp(s,"amd_vector");
}
inline void trace(const char* key,const char* prefix,const char* path) {
    if(std::getenv(key))std::fprintf(stderr,"%s path=%s\n",prefix,path);
}
__host__ __device__ inline int ceildiv(int a,int b){return (a+b-1)/b;}
__device__ __forceinline__ float bf_read(uint16_t b) {
    return __uint_as_float(uint32_t(b)<<16);
}
__device__ __forceinline__ double load(const void* p,pp_dtype_t t,int64_t i) {
    switch(t){
    case PP_FP16:return double(__half2float(static_cast<const __half*>(p)[i]));
    case PP_BF16:return double(bf_read(static_cast<const uint16_t*>(p)[i]));
    case PP_FP32:return double(static_cast<const float*>(p)[i]);
    default:return static_cast<const double*>(p)[i];
    }
}
// Direct double -> bfloat16 RNE, avoids float double-rounding at a BF16 midpoint.
// Inputs are finite under the spec; NaN/Inf are still represented explicitly.
__device__ __forceinline__ uint16_t bf_write(double x){
    union {double f;uint64_t u;} v;v.f=x;
    uint16_t sign=uint16_t((v.u>>48)&0x8000u);
    double a=fabs(x);
    if(isnan(a))return sign|0x7fc0u;
    if(isinf(a))return sign|0x7f80u;
    if(a==0)return sign;
    int e;frexp(a,&e);--e;
    if(e>127)return sign|0x7f80u;
    int exp=e<-126?-126:e;
    double scaled=ldexp(a,7-exp),lo=floor(scaled),f=scaled-lo;
    unsigned q=unsigned(lo);
    if(f>0.5||(f==0.5&&(q&1)))++q;
    if(e<-126)return sign|uint16_t(q);
    if(q==256){q=128;++exp;}
    if(exp>127)return sign|0x7f80u;
    return sign|uint16_t((exp+127)*128+q-128);
}
__device__ __forceinline__ uint16_t half_write(double x){
    union {double f;uint64_t u;} v;v.f=x;
    uint16_t sign=uint16_t((v.u>>48)&0x8000u);
    double a=fabs(x);
    if(isnan(a))return sign|0x7e00u;
    if(isinf(a))return sign|0x7c00u;
    if(a==0)return sign;
    int e;frexp(a,&e);--e;
    if(e>15)return sign|0x7c00u;
    int exp=e<-14?-14:e;
    double scaled=ldexp(a,10-exp),lo=floor(scaled),f=scaled-lo;
    unsigned q=unsigned(lo);
    if(f>0.5||(f==0.5&&(q&1)))++q;
    if(e<-14)return sign|uint16_t(q);
    if(q==2048){q=1024;++exp;}
    if(exp>15)return sign|0x7c00u;
    return sign|uint16_t((exp+15)*1024+q-1024);
}
__device__ __forceinline__ void store(void* p,pp_dtype_t t,int64_t i,double x) {
    switch(t){
    case PP_FP16:static_cast<uint16_t*>(p)[i]=half_write(x);break;
    case PP_BF16:static_cast<uint16_t*>(p)[i]=bf_write(x);break;
    case PP_FP32:static_cast<float*>(p)[i]=float(x);break;
    default:static_cast<double*>(p)[i]=x;break;
    }
}
__device__ __forceinline__ int64_t ai(const pp_gemm_desc& d,int b,int i,int k){
    return int64_t(b)*d.strideA+(d.opA==PP_OP_N?int64_t(i)*d.lda+k:int64_t(k)*d.lda+i);
}
__device__ __forceinline__ int64_t bi(const pp_gemm_desc& d,int b,int k,int j){
    return int64_t(b)*d.strideB+(d.opB==PP_OP_N?int64_t(k)*d.ldb+j:int64_t(j)*d.ldb+k);
}
__device__ __forceinline__ void finish(const pp_gemm_desc& d,void* c,int b,int i,int j,double x){
    int64_t pos=int64_t(b)*d.strideC+int64_t(i)*d.ldc+j;
    double y=d.alpha*x;
    if(d.beta!=0)y=fma(d.beta,load(c,d.typeC,pos),y);
    store(c,d.typeC,pos,y);
}
template<class F> __device__ __forceinline__ F madd(F a,F b,F c){
    if constexpr(std::is_same<F,float>::value)return fmaf(a,b,c);
    else return fma(a,b,c);
}
template<class F> __device__ __forceinline__ void compensated(F x,F& total,F& correction){
    F y=x-correction,t=total+y;correction=(t-total)-y;total=t;
}
namespace tile {
// Shared device entry points: each multiplication in attn.hip calls one of these.
template<class F,int K>
__device__ __forceinline__ F dot(const F* a,const F* b,F sum=F(0)){
    #pragma unroll 4
    for(int k=0;k<K;++k)sum=madd(a[k],b[k],sum);
    return sum;
}
template<class F,int BM,int BN,int BK,int TM,int TN>
__device__ __forceinline__ void simt(const F (&a)[BM][BK+1],const F (&b)[BK][BN+1],
                                    int r,int c,F (&out)[TM][TN]){
    #pragma unroll
    for(int k=0;k<BK;++k){
        F x[TM],y[TN];
        #pragma unroll
        for(int i=0;i<TM;++i)x[i]=a[r+i][k];
        #pragma unroll
        for(int j=0;j<TN;++j)y[j]=b[k][c+j];
        #pragma unroll
        for(int i=0;i<TM;++i)
            #pragma unroll
            for(int j=0;j<TN;++j)out[i][j]=madd(x[i],y[j],out[i][j]);
    }
}
#if PP_AMD_WMMA
using Half=rocwmma::float16_t;
// Explicitly flush half subnormals; guards measure this same conversion.
__device__ __forceinline__ float half_value(double v){
    float q=__half2float(__float2half_rn(float(v)));
    return fabsf(q)<0x1p-14f?0.f:q;
}
__device__ __forceinline__ Half half_stage(double v){return Half(half_value(v));}
using Acc=rocwmma::fragment<rocwmma::accumulator,16,16,16,float>;
__device__ __forceinline__ void clear(Acc& c){rocwmma::fill_fragment(c,0.f);}
template<bool BT>
__device__ __forceinline__ void product(Acc& c,const Half* a,int lda,const Half* b,int ldb){
    using BLayout=typename std::conditional<BT,rocwmma::col_major,rocwmma::row_major>::type;
    rocwmma::fragment<rocwmma::matrix_a,16,16,16,Half,rocwmma::row_major> af;
    rocwmma::fragment<rocwmma::matrix_b,16,16,16,Half,BLayout> bf;
    rocwmma::load_matrix_sync(af,a,lda);rocwmma::load_matrix_sync(bf,b,ldb);
    rocwmma::mma_sync(c,af,bf,c);
}
__device__ __forceinline__ void write(float* p,int ld,const Acc& c){
    rocwmma::store_matrix_sync(p,c,ld,rocwmma::mem_row_major);
}
#endif
} // namespace tile
inline bool wave32(){
    int id;hipDeviceProp_t p{};
    return hipGetDevice(&id)==hipSuccess&&hipGetDeviceProperties(&p,id)==hipSuccess&&p.warpSize==32;
}
inline bool matrix_device(){
    int id;hipDeviceProp_t p{};
    return hipGetDevice(&id)==hipSuccess&&hipGetDeviceProperties(&p,id)==hipSuccess
        &&p.warpSize==32&&std::strstr(p.gcnArchName,"gfx120")!=nullptr;
}
} // namespace pphip
