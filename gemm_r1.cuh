// R1 research candidates. Existing guarded mixed3 route for FP64 storage;
// independent 128x64 SIMT template instantiation for FP32 storage.
namespace r1 {
__global__ void convert64(pp_gemm_desc d,const double* in,float* out,bool a){
    int rows=a?d.M:d.K,cols=a?d.K:d.N;
    int64_t plane=int64_t(rows)*cols,total=plane*d.batch;
    for(int64_t x=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;x<total;x+=int64_t(gridDim.x)*blockDim.x){
        int b=x/plane,r=(x%plane)/cols,c=x%cols;
        out[x]=float(in[a?ppg::ai(d,b,r,c):ppg::bi(d,b,r,c)]);
    }
}
bool preconvert(pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st){
    if(!range_ok<float>(d,A,B,st,1e-7))return false;
    int64_t na=int64_t(d.batch)*d.M*d.K,nb=int64_t(d.batch)*d.K*d.N;
    if(na<=0||nb<=0||(na+nb)>int64_t(v2::MAX_TEMP/4))return false;
    v2::Temp a(st),b(st);if(!a.get(na*4)||!b.get(nb*4))return false;
    convert64<<<int(std::min<int64_t>(4096,(na+255)/256)),256,0,st>>>(d,static_cast<const double*>(A),static_cast<float*>(a.p),true);
    convert64<<<int(std::min<int64_t>(4096,(nb+255)/256)),256,0,st>>>(d,static_cast<const double*>(B),static_cast<float*>(b.p),false);
    if(cudaGetLastError()!=cudaSuccess)return false;
    d.typeAB=PP_FP32;d.opA=d.opB=PP_OP_N;d.lda=d.K;d.ldb=d.N;d.strideA=int64_t(d.M)*d.K;d.strideB=int64_t(d.K)*d.N;
    log_path("r1_preconvert32");v4_shape::launch_simt_layout<64,64,8,4,PP_FP32>(d,a.p,b.p,C,st);return true;
}
bool dispatch(const char* mode,pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st){
    if(!same(mode,"r1")&&!same(mode,"r1_preconvert")&&!same(mode,"r1_simt128"))return false;
    if(d.tol<1e-5||d.tol>=0.001||std::min(d.M,d.N)<16||2.0*d.M*d.N*d.K*d.batch<2e8)return false;
    if(d.typeAB==PP_FP64){
        if(same(mode,"r1_preconvert"))return preconvert(d,A,B,C,st);
        if(same(mode,"r1"))return v4_float::scaled<2,256,false>(d,A,B,C,st,"r1_mixed3_seg");
        return false;
    }
    if(d.typeAB==PP_FP32&&same(mode,"r1_simt128"))return v4_shape::fp32<128,64,8,4>(d,A,B,C,st,"r1_simt128");
    return false;
}
}
