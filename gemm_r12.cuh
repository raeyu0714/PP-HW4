// Scale each logical vector to a common L2 radius. This makes the number
// of modular products independent of outlier rows and exponent range.
namespace r12 {
bool radius_plan(int k,double tol,double& radius,r3::Plan& plan,bool compact=false,bool medium=false,bool tighter=false){
    if(k<64||k>65536||!std::isfinite(tol)||tol<1e-13||tol>=(medium?.001:1e-5))return false;
    double root=std::sqrt(double(k));
    // Compact packing trades the worst-case rounding guarantee for a
    // measured per-vector test. Never use it when the guard rejects.
    radius=(tighter?0.728:compact?0.84:4.25)*root/tol;
    // Bound on the rounded integer norm, with slack for FP64 reductions.
    double limit=(radius+0.5*root)*1.000001;
    double required=2.0*limit*limit;
    for(const auto& p:r3::plans){
        double m=0;
        for(int j=3;j>=0;j--)m=m*4294967296.0+p.modulus.w[j];
        if(m>required*1.000001){plan=p;return true;}
    }
    return false;
}

// Reduce a bounded signed integer using just one 32-bit remainder.
// For 48 bits, add 2^47, fold the three limbs, then remove the bias.
template<int Bits,int P>
__device__ __forceinline__ signed char centered(long long v){
    if constexpr(Bits==0)return r3::residue<P>(v);
    unsigned x;
    if constexpr(Bits==32){
        constexpr unsigned bias=(1u<<30)/P*P;
        x=unsigned(v)+bias;
    }else{
        auto u=static_cast<unsigned long long>(v)+(1ull<<47);
        x=(unsigned(u)&65535u)+((unsigned(u)>>16)*(65536u%P))+
          unsigned(u>>32)*unsigned((1ull<<32)%P)+P-unsigned((1ull<<47)%P);
    }
    return static_cast<signed char>(int((x+P/2)%P)-P/2);
}

template<int Bits=0>
__global__ void pack_radius(pp_gemm_desc d,const void* src,signed char* dst,
                            double* inverse,int* bad,bool isA,int n,int kp,double radius,bool compact=false,bool tighter=false,int valid=0){
    int r=blockIdx.x,t=threadIdx.x,lane=t&31,w=t>>5;
    int64_t plane=int64_t(isA?d.M:d.N)*kp;
    // Only the internal packed matrices are padded. Never read a padded row.
    if(valid&&r>=valid){
        if(!t)inverse[r]=0;
        for(int k=t;k<kp;k+=256)
            for(int j=0;j<n;j++)dst[j*plane+int64_t(r)*kp+k]=0;
        return;
    }
    __shared__ double sums[8],peaks[8],scale,undo,norm_total;
    double norm=0,peak=0;
    for(int k=t;k<d.K;k+=256){
        double x=v2::operand(d,src,isA,0,r,k);
        norm=fma(x,x,norm);
        peak=fmax(peak,fabs(x));
    }
    norm=ppg::warp_sum(norm);
    for(int s=16;s;s>>=1)peak=fmax(peak,__shfl_down_sync(0xffffffff,peak,s));
    if(!lane){sums[w]=norm;peaks[w]=peak;}
    __syncthreads();
    if(!t){
        double total=0,mx=0;
        for(int j=0;j<8;j++){total+=sums[j];mx=fmax(mx,peaks[j]);}
        // Accepted nonzero vectors have a normal squared norm in FP64.
        if(!isfinite(total)||(mx!=0&&(mx<0x1p-451||mx>=0x1p450))){
            atomicOr(bad,1);scale=0;undo=0;
        }else{
            // A single signed byte is sufficient only if the measured loss passes.
            if constexpr(Bits==8)scale=mx==0?1.0:127.0/mx;
            else scale=mx==0?1.0:radius/sqrt(total);
            undo=1.0/scale;
        }
        norm_total=total;inverse[r]=undo;
    }
    __syncthreads();
    if(scale==0)return;
    double loss=0,qn=0;
    for(int k=t;k<kp;k+=256){
        double x=k<d.K?v2::operand(d,src,isA,0,r,k):0;
        long long v=__double2ll_rn(x*scale);
        double error=fma(double(v),undo,-x);
        loss=fma(error,error,loss);
        qn=fma(double(v),double(v),qn);
        int64_t off=int64_t(r)*kp+k;
        if constexpr(Bits==8){
            dst[off]=static_cast<signed char>(v);
            continue;
        }
        if(n>0)dst[int64_t(0)*plane+off]=centered<Bits,251>(v);
        if(n>1)dst[int64_t(1)*plane+off]=centered<Bits,241>(v);
        if(n>2)dst[int64_t(2)*plane+off]=centered<Bits,239>(v);
        if(n>3)dst[int64_t(3)*plane+off]=centered<Bits,233>(v);
        if(n>4)dst[int64_t(4)*plane+off]=centered<Bits,229>(v);
        if(n>5)dst[int64_t(5)*plane+off]=centered<Bits,227>(v);
        if(n>6)dst[int64_t(6)*plane+off]=centered<Bits,223>(v);
        if(n>7)dst[int64_t(7)*plane+off]=centered<Bits,211>(v);
        if(n>8)dst[int64_t(8)*plane+off]=centered<Bits,199>(v);
        if(n>9)dst[int64_t(9)*plane+off]=centered<Bits,197>(v);
        if(n>10)dst[int64_t(10)*plane+off]=centered<Bits,193>(v);
        if(n>11)dst[int64_t(11)*plane+off]=centered<Bits,191>(v);
        if(n>12)dst[int64_t(12)*plane+off]=centered<Bits,181>(v);
        if(n>13)dst[int64_t(13)*plane+off]=centered<Bits,179>(v);
        if(n>14)dst[int64_t(14)*plane+off]=centered<Bits,173>(v);
        if(n>15)dst[int64_t(15)*plane+off]=centered<Bits,167>(v);
    }
    loss=ppg::warp_sum(loss);
    qn=ppg::warp_sum(qn);
    if(!lane){sums[w]=loss;peaks[w]=qn;}
    __syncthreads();
    if(!t){
        double e=0,q2=0;
        for(int j=0;j<8;j++){e+=sums[j];q2+=peaks[j];}
        // Cauchy-Schwarz bounds the dot perturbation by (2 eps + eps^2)
        // times the product of input norms, before the FP64 epilogue.
        double eps=d.tol*(tighter?0.42:compact?0.39:0.125),limit=(radius+0.5*sqrt(double(d.K)))*1.000001;
        if constexpr(Bits==8){
            if(!(e<=0.0048*0.0048*norm_total))atomicOr(bad,1);
        }else if(!(e<=eps*eps*norm_total && q2<=limit*limit))atomicOr(bad,1);
    }
}
} // namespace r12

