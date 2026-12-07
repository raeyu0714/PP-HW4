// Standalone register-only MMA microbenchmark; not linked into pp_gemm.
// KIND=0 FP16, 1 BF16, 2 INT8, 3 FP8 E4M3, 4 TF32.
// Compile each kind separately to isolate unsupported PTX.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cmath>
#ifndef KIND
#define KIND 2
#endif
#define CHECK(x) do{auto e=(x);if(e!=cudaSuccess){std::fprintf(stderr,"%s: %s\n",#x,cudaGetErrorString(e));std::exit(1);}}while(0)
#if KIND==2
using Acc=int;
#define OP "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
#define OUT "+r"
constexpr int K=32;
constexpr unsigned ONE=0x01010101u;
#else
using Acc=float;
#define OUT "+f"
#if KIND==0
#define OP "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
constexpr int K=16;constexpr unsigned ONE=0x3c003c00u;
#elif KIND==1
#define OP "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
constexpr int K=16;constexpr unsigned ONE=0x3f803f80u;
#elif KIND==3
#define OP "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
constexpr int K=32;constexpr unsigned ONE=0x38383838u;
#elif KIND==4
#define OP "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
constexpr int K=8;constexpr unsigned ONE=0x3f800000u;
#else
#error invalid KIND
#endif
#endif
__device__ __forceinline__ void mma(Acc (&c)[4],unsigned a,unsigned b){
    asm volatile(OP "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      :OUT(c[0]),OUT(c[1]),OUT(c[2]),OUT(c[3])
      :"r"(a),"r"(a),"r"(a),"r"(a),"r"(b),"r"(b));
}
template<int CHAINS>
__global__ void bench(Acc* out,int iters,unsigned a,unsigned b){
    Acc acc[CHAINS][4]={};
    #pragma unroll 4
    for(int i=0;i<iters;i++){
        #pragma unroll
        for(int j=0;j<CHAINS;j++)mma(acc[j],a,b);
    }
    Acc sum=0;
    #pragma unroll
    for(int j=0;j<CHAINS;j++)for(int k=0;k<4;k++)sum+=acc[j][k];
    out[blockIdx.x*blockDim.x+threadIdx.x]=sum;
}
template<int C> void measure(int blocks,int iters){
    Acc* d=nullptr;size_t n=size_t(blocks)*256;CHECK(cudaMalloc(&d,n*sizeof(Acc)));
    cudaEvent_t start,end;CHECK(cudaEventCreate(&start));CHECK(cudaEventCreate(&end));
    bench<C><<<blocks,256>>>(d,iters,ONE,ONE);CHECK(cudaGetLastError());CHECK(cudaDeviceSynchronize());
    float ms[5];for(int j=0;j<5;j++){CHECK(cudaEventRecord(start));
        bench<C><<<blocks,256>>>(d,iters,ONE,ONE);CHECK(cudaGetLastError());
        CHECK(cudaEventRecord(end));CHECK(cudaEventSynchronize(end));CHECK(cudaEventElapsedTime(&ms[j],start,end));}
    std::sort(ms,ms+5);
    std::vector<Acc> host(n);CHECK(cudaMemcpy(host.data(),d,n*sizeof(Acc),cudaMemcpyDeviceToHost));
    const Acc expected=Acc(4*C*iters*K);
    for(Acc x:host)if(x!=expected){std::fprintf(stderr,"bad MMA result: %.9g expected %.9g\n",double(x),double(expected));std::exit(2);}
    double ops=double(blocks)*8*C*iters*2*16*8*K;
    std::printf("kind=%d,chains=%d,blocks=%d,iters=%d,min_ms=%.6f,median_ms=%.6f,max_ms=%.6f,tera_ops=%.4f,check=AC\n",
        KIND,C,blocks,iters,ms[0],ms[2],ms[4],ops/(double(ms[2])*1e9));
    CHECK(cudaEventDestroy(start));CHECK(cudaEventDestroy(end));CHECK(cudaFree(d));
}
int main(){
    cudaDeviceProp p{};CHECK(cudaGetDeviceProperties(&p,0));
    std::printf("device=%s,sm=%d%d,sms=%d\n",p.name,p.major,p.minor,p.multiProcessorCount);
    int blocks=p.multiProcessorCount*8;measure<1>(blocks,2048);measure<4>(blocks,2048);measure<8>(blocks,2048);
}
