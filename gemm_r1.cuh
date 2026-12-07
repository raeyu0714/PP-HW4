// R1 research candidate: native FP16/BF16 split-K, aligned 32-element K tiles.
// Exact native bits are packed once. Partial FP32 accumulators stored as double,
// then existing split_reduce_kernel applies alpha/beta exactly once.
namespace r1 {
template<bool BF>
__global__ void split_native(pp_gemm_desc d,const uint16_t* A,const uint16_t* B,double* out,
                             int64_t lda,int64_t ldb,int64_t sa,int64_t sb,int split){
    __shared__ __align__(16) unsigned As[32*16],Bs[32*16];
    int t=threadIdx.x,lane=t%32,w=t/32,wr=w/2*16,wc=w%2*16;
    int b=blockIdx.z/split,s=blockIdx.z%split,row=blockIdx.y*32,col=blockIdx.x*32;
    int tiles=(d.K+31)/32,lo=int(int64_t(tiles)*s/split)*32,hi=int(int64_t(tiles)*(s+1)/split)*32;
    float acc[2][4]={};
    for(int k=lo;k<hi;k+=32){
        v4_float::stage<32,1,false>(As,A,d.M,d.K,row,k,b,lda,sa,0);
        v4_float::stage<32,1,false>(Bs,B,d.N,d.K,col,k,b,ldb,sb,0);
        __syncthreads();
        #pragma unroll
        for(int kk=0;kk<2;kk++){
            auto a=v3::load_a<true,true>(As,wr,kk*8,lane);
            #pragma unroll
            for(int n=0;n<2;n++)v3::mma_f<BF>(acc[n],a,v3::load_b<true,true>(Bs,wc+n*8,kk*8,lane));
        }
        __syncthreads();
    }
    #pragma unroll
    for(int n=0;n<2;n++)for(int z=0;z<4;z++){
        int i=row+wr+lane/4+(z>=2?8:0),j=col+wc+n*8+(lane%4)*2+(z&1);
        if(i<d.M&&j<d.N)out[((int64_t(b)*split+s)*d.M+i)*d.N+j]=double(acc[n][z]);
    }
}
bool dispatch(const char* mode,pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st){
    if(!same(mode,"r1")&&!same(mode,"r1_split8"))return false;
    if((d.typeAB!=PP_FP16&&d.typeAB!=PP_BF16)||d.tol<0.005||d.K<512||!workspace)return false;
    int64_t blocks=int64_t(divup(d.M,32))*divup(d.N,32)*d.batch,count=int64_t(d.batch)*d.M*d.N;
    if(blocks<=0||blocks>=170||count<=0)return false;
    int target=same(mode,"r1_split8")?680:340;
    int split=int(std::min<int64_t>({16,(target+blocks-1)/blocks,int64_t(WORKSPACE/sizeof(double)/size_t(count)),int64_t(65535/d.batch),int64_t(divup(d.K,32))}));
    if(split<2)return false;
    v3::Native p(st);if(!p.prepare(d,A,B,st))return false;
    log_path("r1_native_split",split);
    dim3 grid(divup(d.N,32),divup(d.M,32),d.batch*split);
    if(d.typeAB==PP_FP16)split_native<false><<<grid,128,0,st>>>(d,p.a,p.b,workspace,p.lda,p.ldb,p.sa,p.sb,split);
    else split_native<true><<<grid,128,0,st>>>(d,p.a,p.b,workspace,p.lda,p.ldb,p.sa,p.sb,split);
    split_reduce_kernel<<<int(std::min<int64_t>(4096,(count+255)/256)),256,0,st>>>(d,workspace,C,split);return true;
}
}
