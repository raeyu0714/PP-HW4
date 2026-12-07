// R1 research candidate: warp-reduced pack with vector loads on contiguous logical rows.
// Quantization formula, norm guard, and output planes are unchanged.
namespace r1 {
template<int P>
__global__ void pack_fast(pp_gemm_desc d,const void* src,__half* dst,int* exps,int* bad,bool isA,double budget){
    int nr=isA?d.M:d.N,b=blockIdx.x/nr,r=blockIdx.x%nr,t=threadIdx.x,lane=t%32,w=t/32;
    int64_t plane=int64_t(nr)*d.batch*d.K,base=int64_t(blockIdx.x)*d.K;
    bool cont=isA?d.opA==PP_OP_N:d.opB!=PP_OP_N;
    int64_t off=isA?ppg::ai(d,b,r,0):ppg::bi(d,b,0,r);
    bool fp32=d.typeAB==PP_FP32;
    int width=fp32?4:2;
    uintptr_t ptr=reinterpret_cast<uintptr_t>(src)+off*(fp32?4:8);
    bool vector=cont&&((ptr&15)==0);
    __shared__ double temp[3][8];
    __shared__ int exponent;
    double mx=0;bool fail=false;
    for(int k=t*(vector?width:1);k<d.K;k+=256*(vector?width:1)){
        double x[4];int n=vector?min(width,d.K-k):1;
        if(vector&&n==width){
            if(fp32){auto v=*reinterpret_cast<const float4*>(static_cast<const float*>(src)+off+k);x[0]=v.x;x[1]=v.y;x[2]=v.z;x[3]=v.w;}
            else{auto v=*reinterpret_cast<const double2*>(static_cast<const double*>(src)+off+k);x[0]=v.x;x[1]=v.y;}
        }else for(int j=0;j<n;j++)x[j]=v2::operand(d,src,isA,b,r,k+j);
        for(int j=0;j<n;j++){if(!isfinite(x[j]))fail=true;else mx=fmax(mx,fabs(x[j]));}
    }
    for(int s=16;s;s/=2)mx=fmax(mx,__shfl_down_sync(0xffffffff,mx,s));
    if(lane==0)temp[0][w]=mx;
    __syncthreads();
    if(t==0){double m=0;for(int i=0;i<8;i++)m=fmax(m,temp[0][i]);int e=0;if(m!=0)frexp(m,&e);exponent=e;exps[blockIdx.x]=e;}
    __syncthreads();
    double norm=0,loss=0;
    for(int k=t*(vector?width:1);k<d.K;k+=256*(vector?width:1)){
        double x[4];int n=vector?min(width,d.K-k):1;
        if(vector&&n==width){
            if(fp32){auto v=*reinterpret_cast<const float4*>(static_cast<const float*>(src)+off+k);x[0]=v.x;x[1]=v.y;x[2]=v.z;x[3]=v.w;}
            else{auto v=*reinterpret_cast<const double2*>(static_cast<const double*>(src)+off+k);x[0]=v.x;x[1]=v.y;}
        }else for(int j=0;j<n;j++)x[j]=v2::operand(d,src,isA,b,r,k+j);
        for(int j=0;j<n;j++){
            double v=isfinite(x[j])?scalbn(x[j],-exponent):0;
            __half h=__double2half(v);dst[base+k+j]=h;double recon=__half2float(h);
            if constexpr(P==2){__half l=__double2half((v-recon)*1024.0);dst[plane+base+k+j]=l;recon+=double(__half2float(l))/1024.0;}
            double e=v-recon;norm=fma(v,v,norm);loss=fma(e,e,loss);
        }
    }
    norm=ppg::warp_sum(norm);loss=ppg::warp_sum(loss);
    if(lane==0){temp[1][w]=norm;temp[2][w]=loss;}__syncthreads();
    if(t==0){double n=0,e=0;for(int i=0;i<8;i++){n+=temp[1][i];e+=temp[2][i];}if(e>budget*budget*n)fail=true;}
    if(fail)atomicOr(bad,1);
}
template<int P,int SEG,bool RELAX>
bool scaled(pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st,const char* label){
    double budget=RELAX?std::min(0.0005,d.tol*0.34):std::min(P==1?0.0005:0.000001,d.tol/16);
    if constexpr(RELAX){double ku=SEG*0x1p-24;if(2*budget+budget*budget+4*ku/(1-ku)+2e-7>=d.tol)return false;}
    v2::Packed p(st);size_t ra=size_t(d.M)*d.batch,rb=size_t(d.N)*d.batch;
    if(ra>2147483647ull||rb>2147483647ull||ra+rb>v2::MAX_TEMP/(size_t(d.K)*P*2+sizeof(int)))return false;
    if(!p.a.get(ra*d.K*P*2)||!p.b.get(rb*d.K*P*2)||!p.scales.get((ra+rb)*sizeof(int))||!p.flag.get(sizeof(int)))return false;
    p.ea=static_cast<int*>(p.scales.p);p.eb=p.ea+ra;int* bad=static_cast<int*>(p.flag.p);int host=1;
    if(cudaMemsetAsync(bad,0,sizeof(int),st)!=cudaSuccess)return false;
    pack_fast<P><<<unsigned(ra),256,0,st>>>(d,A,static_cast<__half*>(p.a.p),p.ea,bad,true,budget);
    pack_fast<P><<<unsigned(rb),256,0,st>>>(d,B,static_cast<__half*>(p.b.p),p.eb,bad,false,budget);
    if(cudaGetLastError()!=cudaSuccess||cudaMemcpyAsync(&host,bad,sizeof(int),cudaMemcpyDeviceToHost,st)!=cudaSuccess||cudaStreamSynchronize(st)!=cudaSuccess||host)return false;
    log_path(label);v4_float::launch<32,P,false,true,true,SEG>(d,p.a.p,p.b.p,C,d.K,d.K,int64_t(d.M)*d.K,int64_t(d.N)*d.K,p.ea,p.eb,st);
    return true;
}
bool dispatch(const char* mode,pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st){
    if(!same(mode,"r1")&&!same(mode,"r1_seg256"))return false;
    if((d.typeAB!=PP_FP32&&d.typeAB!=PP_FP64)||d.tol<0.001||std::min(d.M,d.N)<16||2.0*d.M*d.N*d.K*d.batch<2e8)return false;
    if(scaled<1,0,false>(d,A,B,C,st,"r1_pack_full"))return true;
    if(same(mode,"r1_seg256")&&scaled<1,256,true>(d,A,B,C,st,"r1_pack_seg256"))return true;
    return scaled<1,128,true>(d,A,B,C,st,"r1_pack_seg128");
}
}
