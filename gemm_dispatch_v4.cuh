// Workload dispatcher: new routes are opt-in, V3 is the fallback.
// No public case identifiers, exact-shape tables or data-value specialization.
namespace v4 {
bool dispatch(const char* mode,pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st){
    bool automatic=same(mode,"auto4");
    if(!automatic&&std::strncmp(mode,"v4_",3)!=0)return false;
    bool low=d.typeAB==PP_FP16||d.typeAB==PP_BF16;
    int small=std::min(d.M,d.N);
    bool large=2.0*d.M*d.N*d.K*d.batch>=2e8&&small>=16;
    bool longk=d.K>=8192&&int64_t(divup(d.M,32))*divup(d.N,32)*d.batch<170&&small>=16;
    if(same(mode,"v4_native64x32")){
        if(v4_float::native<32,false,false>(d,A,B,C,st,mode))return true;
    }else if(same(mode,"v4_native64x64")){
        if(v4_float::native<64,false,false>(d,A,B,C,st,mode))return true;
    }else if(same(mode,"v4_native_group")){
        if(v4_float::native<64,true,false>(d,A,B,C,st,mode))return true;
    }else if(same(mode,"v4_native_async")){
        if(v4_float::native<64,true,true>(d,A,B,C,st,mode))return true;
    }else if(same(mode,"v4_scaled")){
        if(v4_float::scaled<1,0,false>(d,A,B,C,st,mode))return true;
    }else if(same(mode,"v4_scaled_seg")){
        if(v4_float::scaled<1,128,false>(d,A,B,C,st,mode))return true;
    }else if(same(mode,"v4_scaled_budget")){
        if(v4_float::scaled<1,128,true>(d,A,B,C,st,mode))return true;
    }else if(same(mode,"v4_mixed3")){
        if(v4_float::scaled<2,0,false>(d,A,B,C,st,mode))return true;
    }else if(same(mode,"v4_mixed3_seg")){
        if(v4_float::scaled<2,256,false>(d,A,B,C,st,mode))return true;
    }else if(same(mode,"v4_fp32_4x4")){
        if(v4_shape::fp32<64,64,4,4>(d,A,B,C,st,mode))return true;
    }else if(same(mode,"v4_fp32_8x4")){
        if(v4_shape::fp32<64,64,8,4>(d,A,B,C,st,mode))return true;
    }else if(same(mode,"v4_fp32_4x8")){
        if(v4_shape::fp32<64,64,4,8>(d,A,B,C,st,mode))return true;
    }else if(same(mode,"v4_int6")){
        if(v4_int::fixed<6,false>(d,A,B,C,st,mode))return true;
    }else if(same(mode,"v4_int7")){
        if(v4_int::fixed<7,false>(d,A,B,C,st,mode))return true;
    }else if(same(mode,"v4_int8")){
        if(v4_int::fixed<8,false>(d,A,B,C,st,mode))return true;
    }else if(same(mode,"v4_int7_stream")){
        if(v4_int::fixed<7,true>(d,A,B,C,st,mode))return true;
    }else if(same(mode,"v4_adaptive_int")){
        if(v4_int::adaptive<false,false>(d,A,B,C,st))return true;
    }else if(same(mode,"v4_fused_int")){
        if(v4_int::adaptive<true,false>(d,A,B,C,st))return true;
    }else if(same(mode,"v4_fused_int_stream")){
        if(v4_int::adaptive<true,true>(d,A,B,C,st))return true;
    }else if(same(mode,"v4_gemv_vec")){
        if(v4_shape::gemv(d,A,B,C,st))return true;
    }else if(same(mode,"v4_shortk")){
        if(low&&d.K<=64&&v4_float::native<64,false,false>(d,A,B,C,st,mode))return true;
    }else if(same(mode,"v4_longk64")||same(mode,"v4_longk128")||same(mode,"v4_longk256")){
        int split=same(mode,"v4_longk64")?64:same(mode,"v4_longk128")?128:256;
        if(v4_shape::longk(d,A,B,C,st,split))return true;
    }else if(same(mode,"v4_batch_warp")){
        if(v4_shape::batch(d,A,B,C,st))return true;
    }else if(same(mode,"v4_batch_fp32")){
        if(v4_shape::fp32<32,32,4,2>(d,A,B,C,st,mode))return true;
    }else if(automatic){
        // Explicit experimental policy. Change only after isolated validation.
        if(longk)return v3::dispatch("auto3",d,A,B,C,st);
        if(small<=8){
            if(v4_shape::gemv(d,A,B,C,st))return true;
            return v3::dispatch("auto3",d,A,B,C,st);
        }
        if(d.batch>1){
            if(low&&d.tol>=0.005&&v4_shape::batch(d,A,B,C,st))return true;
            if(d.typeAB==PP_FP32&&d.tol>=1e-5&&v4_shape::fp32<32,32,4,2>(d,A,B,C,st,"v4_batch_fp32"))return true;
            return v3::dispatch("auto3",d,A,B,C,st);
        }
        if(low&&d.tol>=0.005){
            if(d.K<=64&&small>=64&&v4_float::native<64,false,false>(d,A,B,C,st,"v4_shortk"))return true;
            if(small>=64&&d.K>=128&&v4_float::native<64,true,false>(d,A,B,C,st,"v4_native_group"))return true;
            return v3::dispatch("auto3",d,A,B,C,st);
        }
        if(large&&d.tol>=0.001){
            if(v4_float::scaled<1,0,false>(d,A,B,C,st,"v4_scaled"))return true;
            if(v4_float::scaled<1,128,true>(d,A,B,C,st,"v4_scaled_budget"))return true;
            if(v4_float::scaled<2,256,false>(d,A,B,C,st,"v4_mixed3_seg"))return true;
        }
        if(large&&d.tol>=1e-5){
            if(v4_shape::fp32<64,64,8,4>(d,A,B,C,st,"v4_fp32_8x4"))return true;
            if(v4_float::scaled<2,256,false>(d,A,B,C,st,"v4_mixed3_seg"))return true;
        }
        if(large&&d.typeAB==PP_FP64&&d.tol<1e-5&&small>=64){
            if(v4_int::adaptive<true,false>(d,A,B,C,st))return true;
        }
        return v3::dispatch("auto3",d,A,B,C,st);
    }
    // A forced mode rejection is not a measurement of that backend.
    log_path("v4_fallback_fp64");
    launch_simt<double,32,32,16,2,2>(d,A,B,C,st);
    return true;
}
} // namespace v4
