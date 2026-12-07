// R1 research candidate: narrower FP64 tiles, retain A reuse across all output columns.
// V1 shared-memory primitive, different CTA and register tiles only.
namespace r1 {
bool dispatch(const char* mode,pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st){
    if(!same(mode,"r1")&&!same(mode,"r1_skinny64")&&!same(mode,"r1_skinny32"))return false;
    if(d.typeAB!=PP_FP64||d.tol>=1e-5||d.K<64||d.N<2||d.N>32||d.M<64)return false;
    if(d.N<=16){
        if(same(mode,"r1_skinny32")){log_path("r1_fp64_32x16");launch_simt<double,32,16,16,2,2>(d,A,B,C,st);}
        else{log_path("r1_fp64_64x16");launch_simt<double,64,16,16,4,2>(d,A,B,C,st);}
    }else{
        log_path("r1_fp64_64x32");launch_simt<double,64,32,16,4,2>(d,A,B,C,st);
    }
    return true;
}
}
