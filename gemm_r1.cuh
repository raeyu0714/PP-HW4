// R1 research candidate. 128x64 CTA, eight 32x32 warp tiles.
// Same native packing and async stage as V4; reuse each B fragment for two A rows.
namespace r1 {
template<bool BF>
__global__ void native128(pp_gemm_desc d,const uint16_t* A,const uint16_t* B,void* C,
                           int64_t lda,int64_t ldb,int64_t sa,int64_t sb){
    __shared__ __align__(16) unsigned As[2][128*16],Bs[2][64*16];
    int lane=threadIdx.x%32,w=threadIdx.x/32,wr=(w/2)*32,wc=(w%2)*32;
    int b=blockIdx.z,row,col;v4_float::coords<128,64,true>(d,row,col);
    float acc[2][4][4]={};
    v4_float::stage<128,1,true>(As[0],A,d.M,d.K,row,0,b,lda,sa,0);
    v4_float::stage<64,1,true>(Bs[0],B,d.N,d.K,col,0,b,ldb,sb,0);
    v3::commit_copy();v3::wait_copy();__syncthreads();
    for(int k=0;k<d.K;k+=32){
        int buf=(k/32)&1;
        if(k+32<d.K){
            v4_float::stage<128,1,true>(As[buf^1],A,d.M,d.K,row,k+32,b,lda,sa,0);
            v4_float::stage<64,1,true>(Bs[buf^1],B,d.N,d.K,col,k+32,b,ldb,sb,0);
            v3::commit_copy();
        }
        #pragma unroll
        for(int kk=0;kk<2;kk++){
            auto a0=v3::load_a<true,true>(As[buf],wr,kk*8,lane);
            auto a1=v3::load_a<true,true>(As[buf],wr+16,kk*8,lane);
            #pragma unroll
            for(int j=0;j<4;j++){
                auto z=v3::load_b<true,true>(Bs[buf],wc+8*j,kk*8,lane);
                v3::mma_f<BF>(acc[0][j],a0,z);
                v3::mma_f<BF>(acc[1][j],a1,z);
            }
        }
        if(k+32<d.K)v3::wait_copy();
        __syncthreads();
    }
    #pragma unroll
    for(int m=0;m<2;m++)for(int j=0;j<4;j++)for(int z=0;z<4;z++){
        int i=row+wr+16*m+lane/4+(z>=2?8:0),c=col+wc+8*j+(lane%4)*2+(z&1);
        if(i<d.M&&c<d.N)ppg::finish(d,C,b,i,c,acc[m][j][z]);
    }
}
bool dispatch(const char* mode,pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st){
    if(!same(mode,"r1")&&!same(mode,"r1_async64"))return false;
    bool low=d.typeAB==PP_FP16||d.typeAB==PP_BF16;
    if(!low||d.batch!=1||d.tol<0.005||std::min(d.M,d.N)<64||d.K<128)return false;
    if(d.opA!=PP_OP_N&&d.opB==PP_OP_N&&2.0*d.M*d.N*d.K<32e9)return false;
    if(same(mode,"r1_async64"))return v4_float::native<64,true,true>(d,A,B,C,st,"r1_async64");
    v3::Native p(st);if(!p.prepare(d,A,B,st))return false;
    log_path("r1_native128");
    dim3 grid(divup(d.N,64),divup(d.M,128),d.batch);
    if(d.typeAB==PP_FP16)native128<false><<<grid,256,0,st>>>(d,p.a,p.b,C,p.lda,p.ldb,p.sa,p.sb);
    else native128<true><<<grid,256,0,st>>>(d,p.a,p.b,C,p.lda,p.ldb,p.sa,p.sb);
    return true;
}
}
