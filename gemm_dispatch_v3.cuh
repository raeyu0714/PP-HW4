// V3 precision and shape policies. Uses V2 packer and original Judge ABI.
namespace v3 {
// For each vector estimate ||scaled digit_i||_2 / ||scaled original||_2.
// Separate A and B maxima give a conservative bound on omitted products.
// This bounds representation/truncation, not all floating reconstruction error.
__global__ void digit_norms(pp_gemm_desc d,const void* src,const signed char* digits,
                            const int* exps,unsigned long long* maxima,bool isA){
    int nr=isA?d.M:d.N,r=blockIdx.x%nr,b=blockIdx.x/nr,t=threadIdx.x;
    int64_t plane=int64_t(nr)*d.batch*d.K,base=int64_t(blockIdx.x)*d.K;
    double q[9]={};
    for(int k=t;k<d.K;k+=128){
        double x=scalbn(v2::operand(d,src,isA,b,r,k),-exps[blockIdx.x]);
        q[8]=fma(x,x,q[8]);
        #pragma unroll
        for(int i=0;i<8;i++){
            double y=double(digits[int64_t(i)*plane+base+k]);
            q[i]=fma(y,y,q[i]);
        }
    }
    __shared__ double tmp[9][4];
    int lane=t%32,warp=t/32;
    #pragma unroll
    for(int i=0;i<9;i++){
        double v=ppg::warp_sum(q[i]);
        if(lane==0)tmp[i][warp]=v;
    }
    __syncthreads();
    if(t<8){
        double norm=tmp[8][0]+tmp[8][1]+tmp[8][2]+tmp[8][3];
        double n=tmp[t][0]+tmp[t][1]+tmp[t][2]+tmp[t][3];
        if(norm>0){
            double ratio=ldexp(sqrt(n/norm),-6-7*t);
            // Positive double bit patterns have unsigned integer order.
            atomicMax(maxima+t,static_cast<unsigned long long>(__double_as_longlong(ratio)));
        }
    }
}
bool adaptive_int(pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st){
    if(d.typeAB!=PP_FP64||d.tol<=0)return false;
    v2::Packed p(st);
    // One eight-digit pack, no repeated packing of six/seven/eight candidates.
    if(!p.prepare<8,true>(d,A,B,st,d.tol/32))return false;
    v2::Temp stats(st);
    if(!stats.get(16*sizeof(unsigned long long)))return false;
    auto* ptr=static_cast<unsigned long long*>(stats.p);
    if(cudaMemsetAsync(ptr,0,16*sizeof(unsigned long long),st)!=cudaSuccess)return false;
    digit_norms<<<d.M*d.batch,128,0,st>>>(d,A,static_cast<const signed char*>(p.a.p),p.ea,ptr,true);
    digit_norms<<<d.N*d.batch,128,0,st>>>(d,B,static_cast<const signed char*>(p.b.p),p.eb,ptr+8,false);
    if(cudaGetLastError()!=cudaSuccess)return false;
    unsigned long long bits[16];double ratios[16];
    if(cudaMemcpyAsync(bits,ptr,sizeof(bits),cudaMemcpyDeviceToHost,st)!=cudaSuccess||
       cudaStreamSynchronize(st)!=cudaSuccess)return false;
    std::memcpy(ratios,bits,sizeof(bits));
    int chosen=0;
    const double eps=d.tol/32;
    for(int pcount=6;pcount<=8;pcount++){
        if(int64_t(pcount)*4096*d.K>2147483647ll)continue;
        double omitted=0;
        for(int i=0;i<8;i++)for(int j=0;j<8;j++)
            if(i+j>=pcount)omitted+=ratios[i]*ratios[8+j];
        double bound=2*eps+eps*eps+omitted;
        if(std::isfinite(bound)&&bound<=d.tol/4){chosen=pcount;break;}
    }
    if(!chosen)return false;
    if(trace)std::fprintf(stderr,"PP_GEMM adaptive digits=%d\n",chosen);
    if(chosen==6){log_path("v3_adaptive_int6");packed_launch<6,true,false>(d,p,C,st);}
    else if(chosen==7){log_path("v3_adaptive_int7");packed_launch<7,true,false>(d,p,C,st);}
    else {log_path("v3_adaptive_int8");packed_launch<8,true,false>(d,p,C,st);}
    return true;
}

// TF32 candidate with explicit conversion, conventional WMMA m16n16k8.
// Forced experimental mode only. The range/rounding guard uses the
// normalized row/column L2 error, not per-element relative error.
__global__ void tf32_guard(pp_gemm_desc d,const void* src,int* bad,bool isA,double budget){
    int nr=isA?d.M:d.N,r=blockIdx.x%nr,b=blockIdx.x/nr,t=threadIdx.x;
    double mx=0;
    bool fail=false;
    for(int k=t;k<d.K;k+=128){
        double x=v2::operand(d,src,isA,b,r,k);
        if(!isfinite(x)||fabs(x)>0x1p60)fail=true;else mx=fmax(mx,fabs(x));
    }
    __shared__ double norm[128],loss[128];
    norm[t]=mx;__syncthreads();
    for(int s=64;s;s/=2){if(t<s)norm[t]=fmax(norm[t],norm[t+s]);__syncthreads();}
    double scale=norm[0];__syncthreads();
    double a=0,z=0;
    for(int k=t;k<d.K;k+=128){
        double x=v2::operand(d,src,isA,b,r,k);
        float y=nvcuda::wmma::__float_to_tf32(float(x));
        if(!isfinite(y)){fail=true;continue;}
        if(scale>0){
            double u=x/scale,e=(x-double(y))/scale;
            a=fma(u,u,a);z=fma(e,e,z);
        }
    }
    norm[t]=a;loss[t]=z;__syncthreads();
    for(int s=64;s;s/=2){if(t<s){norm[t]+=norm[t+s];loss[t]+=loss[t+s];}__syncthreads();}
    if(t==0&&loss[0]>budget*budget*norm[0])fail=true;
    if(fail)atomicOr(bad,1);
}
__global__ void tf32_tiles(pp_gemm_desc d,const void* A,const void* B,void* C){
    namespace w=nvcuda::wmma;
    __shared__ __align__(32) float As[32][8],Bs[32][8],out[32][32];
    int t=threadIdx.x,warp=t/32,wr=warp/2*16,wc=warp%2*16,b=blockIdx.z;
    int row=blockIdx.y*32,col=blockIdx.x*32;
    w::fragment<w::accumulator,16,16,8,float> acc;
    w::fill_fragment(acc,0.0f);
    for(int k0=0;k0<d.K;k0+=8){
        for(int x=t;x<256;x+=128){
            int r=x/8,k=x%8;
            float a=(row+r<d.M&&k0+k<d.K)?float(ppg::load_as_double(A,d.typeAB,ppg::ai(d,b,row+r,k0+k))):0;
            float z=(col+r<d.N&&k0+k<d.K)?float(ppg::load_as_double(B,d.typeAB,ppg::bi(d,b,k0+k,col+r))):0;
            As[r][k]=w::__float_to_tf32(a);Bs[r][k]=w::__float_to_tf32(z);
        }
        __syncthreads();
        w::fragment<w::matrix_a,16,16,8,w::precision::tf32,w::row_major> af;
        w::fragment<w::matrix_b,16,16,8,w::precision::tf32,w::col_major> bf;
        w::load_matrix_sync(af,&As[wr][0],8);w::load_matrix_sync(bf,&Bs[wc][0],8);
        w::mma_sync(acc,af,bf,acc);
        __syncthreads();
    }
    w::store_matrix_sync(&out[wr][wc],acc,32,w::mem_row_major);__syncthreads();
    for(int x=t;x<1024;x+=128){
        int r=x/32,c=x%32;
        if(row+r<d.M&&col+c<d.N)ppg::finish(d,C,b,row+r,col+c,out[r][c]);
    }
}
bool tf32(pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st){
    if(!bad_device||d.tol<1e-4)return false;
    double budget=std::min(0.0005,d.tol/8);
    int bad=1;
    if(cudaMemsetAsync(bad_device,0,sizeof(int),st)!=cudaSuccess)return false;
    tf32_guard<<<d.M*d.batch,128,0,st>>>(d,A,bad_device,true,budget);
    tf32_guard<<<d.N*d.batch,128,0,st>>>(d,B,bad_device,false,budget);
    if(cudaGetLastError()!=cudaSuccess)return false;
    if(cudaMemcpyAsync(&bad,bad_device,sizeof(int),cudaMemcpyDeviceToHost,st)!=cudaSuccess||
       cudaStreamSynchronize(st)!=cudaSuccess||bad)return false;
    log_path("v3_tf32");
    tf32_tiles<<<dim3(divup(d.N,32),divup(d.M,32),d.batch),128,0,st>>>(d,A,B,C);
    return true;
}

template<bool SW,bool VEC,bool LDM,bool ASYNC>
bool native_mode(pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st,const char* label){
    if(d.typeAB==PP_FP16)return native<false,SW,VEC,LDM,ASYNC>(d,A,B,C,st,label);
    if(d.typeAB==PP_BF16)return native<true,SW,VEC,LDM,ASYNC>(d,A,B,C,st,label);
    return false;
}
bool dispatch(const char* mode,pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st){
    bool auto3=same(mode,"auto3");
    if(!auto3&&std::strncmp(mode,"v3_",3)!=0)return false;
    bool low=d.typeAB==PP_FP16||d.typeAB==PP_BF16;
    int shortdim=std::min(d.M,d.N);
    double flops=2.0*d.M*d.N*d.K*d.batch;
    bool large=flops>=2e8&&shortdim>=16;
    bool longk=d.K>=8192&&int64_t(divup(d.M,32))*divup(d.N,32)*d.batch<170&&shortdim>=16;
    if(same(mode,"v3_ptx_scalar")){
        if(native_mode<false,false,false,false>(d,A,B,C,st,"v3_ptx_scalar"))return true;
    }else if(same(mode,"v3_ptx_ldmatrix")){
        if(native_mode<false,false,true,false>(d,A,B,C,st,"v3_ptx_ldmatrix"))return true;
    }else if(same(mode,"v3_ptx_vector")){
        if(native_mode<false,true,true,false>(d,A,B,C,st,"v3_ptx_vector"))return true;
    }else if(same(mode,"v3_ptx_swizzle")){
        if(native_mode<true,true,true,false>(d,A,B,C,st,"v3_ptx_swizzle"))return true;
    }else if(same(mode,"v3_ptx_async")){
        if(native_mode<true,true,true,true>(d,A,B,C,st,"v3_ptx_async"))return true;
    }else if(same(mode,"v3_scaled")){
        if(scaled<1,false>(d,A,B,C,st))return true;
    }else if(same(mode,"v3_scaled_async")){
        if(scaled<1,true>(d,A,B,C,st))return true;
    }else if(same(mode,"v3_mixed3")){
        if(scaled<2,false>(d,A,B,C,st))return true;
    }else if(same(mode,"v3_int6")){
        if(integer<6>(d,A,B,C,st))return true;
    }else if(same(mode,"v3_int7")){
        if(integer<7>(d,A,B,C,st))return true;
    }else if(same(mode,"v3_int8")){
        if(integer<8>(d,A,B,C,st))return true;
    }else if(same(mode,"v3_adaptive_int")){
        if(adaptive_int(d,A,B,C,st))return true;
    }else if(same(mode,"v3_tf32")){
        if(tf32(d,A,B,C,st))return true;
    }else if(same(mode,"v3_fp32_4x4")){
        if(d.typeAB==PP_FP32||range_ok<float>(d,A,B,st,1e-7)){
            log_path("v3_fp32_4x4");launch_simt<float,64,64,16,4,4>(d,A,B,C,st);return true;
        }
    }else if(auto3){
        // Opt-in heuristic. Preserve the independently successful long-K path.
        if(longk&&d.typeAB==PP_FP32&&d.tol>=1e-5){
            v2::launch_simt_split<float>(d,A,B,C,st);return true;
        }
        if(low&&d.tol>=0.005&&shortdim>=16){
            if(d.batch>1||d.K<=64)return v2::dispatch("auto2",d,A,B,C,st);
            if(native_mode<true,true,true,true>(d,A,B,C,st,"v3_ptx_async"))return true;
        }
        if(shortdim<=8){launch_skinny(d,A,B,C,st,true);return true;}
        if(d.typeAB==PP_FP32&&d.tol>=1e-5&&(!large||d.batch>1)){
            log_path("v3_small_fp32");launch_simt<float,32,32,16,2,2>(d,A,B,C,st);return true;
        }
        if(large&&d.tol>=0.001&&!longk){
            if(scaled<1,true>(d,A,B,C,st))return true;
        }
        if(d.tol>=1e-5&&(d.typeAB==PP_FP32||
           (d.typeAB==PP_FP64&&range_ok<float>(d,A,B,st,1e-7)))){
            log_path("v3_fp32_4x4");launch_simt<float,64,64,16,4,4>(d,A,B,C,st);return true;
        }
        if(large&&d.tol>=1e-5&&scaled<2,false>(d,A,B,C,st))return true;
        if(large&&d.typeAB==PP_FP64&&d.tol<1e-5&&shortdim>=64&&!longk){
            if(adaptive_int(d,A,B,C,st))return true;
        }
        if(longk){v2::launch_simt_split<double>(d,A,B,C,st);return true;}
    }
    log_path("v3_fallback_fp64");launch_simt<double,32,32,16,2,2>(d,A,B,C,st);return true;
}
} // namespace v3
