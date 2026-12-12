// Scale each logical vector to a common L2 radius. This makes the number
// of modular products independent of outlier rows and exponent range.
namespace r12 {
bool radius_plan(int k,double tol,double& radius,r3::Plan& plan,bool compact=false,bool medium=false){
    if(k<64||k>65536||!std::isfinite(tol)||tol<1e-13||tol>=(medium?.001:1e-5))return false;
    double root=std::sqrt(double(k));
    // Compact packing trades the worst-case rounding guarantee for a
    // measured per-vector test. Never use it when the guard rejects.
    radius=(compact?0.84:4.25)*root/tol;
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

__global__ void pack_radius(pp_gemm_desc d,const void* src,signed char* dst,
                            double* inverse,int* bad,bool isA,int n,int kp,double radius,bool compact=false){
    int r=blockIdx.x,t=threadIdx.x,lane=t&31,w=t>>5;
    int64_t plane=int64_t(isA?d.M:d.N)*kp;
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
            scale=mx==0?1.0:radius/sqrt(total);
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
        if(n>0)dst[int64_t(0)*plane+off]=r3::residue<251>(v);
        if(n>1)dst[int64_t(1)*plane+off]=r3::residue<241>(v);
        if(n>2)dst[int64_t(2)*plane+off]=r3::residue<239>(v);
        if(n>3)dst[int64_t(3)*plane+off]=r3::residue<233>(v);
        if(n>4)dst[int64_t(4)*plane+off]=r3::residue<229>(v);
        if(n>5)dst[int64_t(5)*plane+off]=r3::residue<227>(v);
        if(n>6)dst[int64_t(6)*plane+off]=r3::residue<223>(v);
        if(n>7)dst[int64_t(7)*plane+off]=r3::residue<211>(v);
        if(n>8)dst[int64_t(8)*plane+off]=r3::residue<199>(v);
        if(n>9)dst[int64_t(9)*plane+off]=r3::residue<197>(v);
        if(n>10)dst[int64_t(10)*plane+off]=r3::residue<193>(v);
        if(n>11)dst[int64_t(11)*plane+off]=r3::residue<191>(v);
        if(n>12)dst[int64_t(12)*plane+off]=r3::residue<181>(v);
        if(n>13)dst[int64_t(13)*plane+off]=r3::residue<179>(v);
        if(n>14)dst[int64_t(14)*plane+off]=r3::residue<173>(v);
        if(n>15)dst[int64_t(15)*plane+off]=r3::residue<167>(v);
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
        double eps=d.tol*(compact?0.39:0.125),limit=(radius+0.5*sqrt(double(d.K)))*1.000001;
        if(!(e<=eps*eps*norm_total && q2<=limit*limit))atomicOr(bad,1);
    }
}
} // namespace r12

