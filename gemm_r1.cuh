// R1 research candidate: direct register fragments for small native batched GEMM.
// Reuse V3 scalar fragment lane mapping; eliminate shared staging and WMMA output store.
namespace r1 {
__device__ __forceinline__ unsigned pair_bits(const uint16_t* p,int64_t a,int64_t b,bool va,bool vb){
    unsigned x=va?p[a]:0,y=vb?p[b]:0;return x|(y<<16);
}
template<bool BF>
__global__ void batched_direct(pp_gemm_desc d,const uint16_t* A,const uint16_t* B,void* C){
    int lane=threadIdx.x%32,w=threadIdx.x/32;
    int nt=(d.N+15)/16,mt=(d.M+15)/16;
    int64_t tile=int64_t(blockIdx.x)*4+w,total=int64_t(nt)*mt*d.batch;
    if(tile>=total)return;
    int b=tile/(int64_t(nt)*mt),r=int(tile/nt%mt)*16,c=int(tile%nt)*16;
    int row=r+lane/4,kk=(lane%4)*2;
    float acc[2][4]={};
    for(int k=0;k<d.K;k+=16){
        v3::ARegs a;
        #pragma unroll
        for(int z=0;z<4;z++){
            int i=row+(z&1)*8,q=k+kk+(z>>1)*8;
            a.x[z]=pair_bits(A,ppg::ai(d,b,i,q),ppg::ai(d,b,i,q+1),i<d.M&&q<d.K,i<d.M&&q+1<d.K);
        }
        #pragma unroll
        for(int n=0;n<2;n++){
            int j=c+8*n+lane/4;
            v3::BRegs z;
            #pragma unroll
            for(int h=0;h<2;h++){
                int q=k+kk+8*h;
                z.x[h]=pair_bits(B,ppg::bi(d,b,q,j),ppg::bi(d,b,q+1,j),j<d.N&&q<d.K,j<d.N&&q+1<d.K);
            }
            v3::mma_f<BF>(acc[n],a,z);
        }
    }
    #pragma unroll
    for(int n=0;n<2;n++)for(int z=0;z<4;z++){
        int i=r+lane/4+(z>=2?8:0),j=c+8*n+(lane%4)*2+(z&1);
        if(i<d.M&&j<d.N)ppg::finish(d,C,b,i,j,acc[n][z]);
    }
}
bool dispatch(const char* mode,pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st){
    if(!same(mode,"r1")&&!same(mode,"r1_old_batch"))return false;
    if((d.typeAB!=PP_FP16&&d.typeAB!=PP_BF16)||d.batch<=1||d.tol<0.005)return false;
    if(same(mode,"r1_old_batch"))return v3::dispatch("auto3",d,A,B,C,st);
    int64_t tiles=int64_t(divup(d.M,16))*divup(d.N,16)*d.batch;
    if(tiles<=0||(tiles+3)/4>2147483647ll)return false;
    log_path("r1_batch_direct");
    if(d.typeAB==PP_FP16)batched_direct<false><<<unsigned((tiles+3)/4),128,0,st>>>(d,static_cast<const uint16_t*>(A),static_cast<const uint16_t*>(B),C);
    else batched_direct<true><<<unsigned((tiles+3)/4),128,0,st>>>(d,static_cast<const uint16_t*>(A),static_cast<const uint16_t*>(B),C);
    return true;
}
}
