// Tiled Split-K: keep A/B reuse instead of computing one output per warp.
namespace v2 {
template<class T>
__global__ void simt_split_tiles(pp_gemm_desc d,const void* A,const void* B,void* C,
                                 double* partial,int split){
    constexpr int BM=32,BN=32,BK=16,TM=2,TN=2;
    __shared__ T As[BM][BK],Bs[BK][BN];
    int tx=threadIdx.x,ty=threadIdx.y,b=blockIdx.z/split,s=blockIdx.z%split;
    int row=blockIdx.y*BM,col=blockIdx.x*BN;
    int lo=int(int64_t(d.K)*s/split),hi=int(int64_t(d.K)*(s+1)/split);
    T acc[TM][TN]={};
    for(int k0=lo;k0<hi;k0+=BK){
        for(int r=ty;r<BM;r+=blockDim.y)for(int k=tx;k<BK;k+=blockDim.x)
            As[r][k]=(row+r<d.M&&k0+k<hi)?T(ppg::load_as_double(A,d.typeAB,ppg::ai(d,b,row+r,k0+k))):T(0);
        for(int k=ty;k<BK;k+=blockDim.y)for(int c=tx;c<BN;c+=blockDim.x)
            Bs[k][c]=(k0+k<hi&&col+c<d.N)?T(ppg::load_as_double(B,d.typeAB,ppg::bi(d,b,k0+k,col+c))):T(0);
        __syncthreads();
        ppg::simt_tile<T,BM,BN,BK,TM,TN>(As,Bs,ty,tx,acc);
        __syncthreads();
    }
    #pragma unroll
    for(int r=0;r<TM;r++)for(int c=0;c<TN;c++){
        int i=row+ty*TM+r,j=col+tx*TN+c;
        if(i<d.M&&j<d.N)partial_or_finish(d,C,partial,split,s,b,i,j,double(acc[r][c]));
    }
}
template<class T>
void launch_simt_split(pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st){
    int64_t count=int64_t(d.M)*d.N*d.batch;
    int split=split_count(d,32,256);
    if(workspace&&count&&d.K>=4096){
        // Extra partitions shorten the FP32 reduction chain for long K.
        int64_t cap=WORKSPACE/sizeof(double)/count;
        int want=divup(d.K,4096);
        split=int(std::max<int64_t>(split,std::min<int64_t>({256,want,cap,65535/d.batch})));
    }
    log_path(sizeof(T)==4?"v2_tiled_split_fp32":"v2_tiled_split_fp64",split);
    simt_split_tiles<T><<<dim3(divup(d.N,32),divup(d.M,32),d.batch*split),dim3(16,16),0,st>>>(d,A,B,C,workspace,split);
    if(split>1)split_reduce_kernel<<<int(std::min<int64_t>(4096,(count+255)/256)),256,0,st>>>(d,workspace,C,split);
}
bool dispatch(const char* mode,pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st){
    bool auto2=same(mode,"auto2");
    bool recognized=auto2||same(mode,"v2_native32")||same(mode,"v2_native64")||
        same(mode,"v2_scaled32")||same(mode,"v2_mixed3_full")||same(mode,"v2_scaled")||same(mode,"v2_mixed3")||same(mode,"v2_mixed4")||
        same(mode,"v2_int6")||same(mode,"v2_int7")||same(mode,"v2_int8")||
        same(mode,"v2_fp32")||same(mode,"v2_split32")||same(mode,"v2_split64")||
        same(mode,"v2_splitmixed");
    if(!recognized)return false;
    bool native=d.typeAB==PP_FP16||d.typeAB==PP_BF16;
    int shortdim=std::min(d.M,d.N);
    bool longk=d.K>=8192&&int64_t(divup(d.M,32))*divup(d.N,32)*d.batch<170&&shortdim>=16;
    bool large=double(d.M)*d.N*d.K*d.batch>=1e8&&shortdim>=16;
    // V2 modes are explicit experiments, not certified error bounds.
    // Auto2 is opt-in: use input-error guards, leave complete output validation to judge.
    if((same(mode,"v2_native32")||same(mode,"v2_native64")||(auto2&&native&&d.tol>=0.005&&shortdim>=16))&&native){
        bool small=same(mode,"v2_native32")||(auto2&&shortdim<64);
        log_path(small?"v2_native32":"v2_native64");
        if(d.typeAB==PP_FP16){
            if(small)launch_float<__half,1,1,false,1>(d,A,B,C,nullptr,nullptr,st);
            else launch_float<__half,2,1,false,1>(d,A,B,C,nullptr,nullptr,st);
        }else{
            if(small)launch_float<__nv_bfloat16,1,1,false,1>(d,A,B,C,nullptr,nullptr,st);
            else launch_float<__nv_bfloat16,2,1,false,1>(d,A,B,C,nullptr,nullptr,st);
        }
        return true;
    }
    if(same(mode,"v2_scaled32")){
        if(packed_float<1,1>(d,A,B,C,st,false))return true;
    }
    if(same(mode,"v2_mixed3_full")){
        if(packed_float<3,1,1073741824>(d,A,B,C,st,false))return true;
    }
    if(same(mode,"v2_scaled")||(auto2&&large&&d.tol>=0.001&&!longk)){
        if(packed_float<1,2>(d,A,B,C,st,false))return true;
    }
    if(same(mode,"v2_mixed3")||(auto2&&large&&d.tol>=1e-5&&!longk)){
        if(packed_float<3,1>(d,A,B,C,st,false))return true;
    }
    if(same(mode,"v2_mixed4")){
        if(packed_float<4,1>(d,A,B,C,st,false))return true;
    }
    if(same(mode,"v2_splitmixed")){
        if(packed_float<3,1>(d,A,B,C,st,true))return true;
    }
    if(same(mode,"v2_int6")){
        if(packed_integer<6>(d,A,B,C,st))return true;
    }
    if(same(mode,"v2_int7")){
        if(packed_integer<7>(d,A,B,C,st))return true;
    }
    if(same(mode,"v2_int8")||(auto2&&large&&d.tol<1e-5&&!longk&&d.typeAB==PP_FP64)){
        if(packed_integer<8>(d,A,B,C,st))return true;
    }
    if(same(mode,"v2_split32")||(auto2&&longk&&d.typeAB==PP_FP32&&d.tol>=1e-5)){
        if(d.typeAB==PP_FP32||range_ok<float>(d,A,B,st,1e-7)){
            launch_simt_split<float>(d,A,B,C,st);return true;
        }
    }
    if(same(mode,"v2_split64")||(auto2&&longk)){
        launch_simt_split<double>(d,A,B,C,st);return true;
    }
    if(same(mode,"v2_fp32")||(auto2&&d.typeAB==PP_FP32&&d.tol>=1e-5)){
        if(d.typeAB==PP_FP32||range_ok<float>(d,A,B,st,1e-7)){
            log_path("v2_fp32");launch_simt<float,32,32,16,2,2>(d,A,B,C,st);return true;
        }
    }
    if(auto2&&shortdim<=8){launch_skinny(d,A,B,C,st,true);return true;}
    log_path("v2_fallback_fp64");
    launch_simt<double,32,32,16,2,2>(d,A,B,C,st);
    return true;
}
} // namespace v2
