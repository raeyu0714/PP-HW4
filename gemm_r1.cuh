// R1 research: asymmetric norm-bounded INT8 term pruning; runtime uniform mask.
namespace r1 {
template<int P>
__global__ void compact_mask(pp_gemm_desc d,const signed char* A,const signed char* B,void* C,const int* ea,const int* eb,unsigned long long mask){
    constexpr int LD=8;
    __shared__ __align__(16) unsigned As[P*32*LD],Bs[P*32*LD];
    int lane=threadIdx.x%32,w=threadIdx.x/32,wr=w/2*16,wc=w%2*16;
    int row=blockIdx.y*32,col=blockIdx.x*32,b=blockIdx.z;
    int64_t pa=int64_t(d.batch)*d.M*d.K,pb=int64_t(d.batch)*d.N*d.K;
    int acc[P][2][4]={};
    for(int k0=0;k0<d.K;k0+=32){
        v4_int::stage<P,true>(As,A,d.M,d.K,row,k0,b,pa);
        v4_int::stage<P,true>(Bs,B,d.N,d.K,col,k0,b,pb);
        __syncthreads();
            v3::ARegs af[P];v3::BRegs bf[P][2];
            #pragma unroll
            for(int p=0;p<P;p++){
                af[p]=v4_int::a_load<true>(As+p*32*LD,wr,lane);
                bf[p][0]=v4_int::b_load<true>(Bs+p*32*LD,wc,lane);
                bf[p][1]=v4_int::b_load<true>(Bs+p*32*LD,wc+8,lane);
            }
            #pragma unroll
            for(int n=0;n<2;n++)for(int i=0;i<P;i++)for(int j=0;j<P-i;j++)
                if(mask&(1ull<<(8*i+j)))v3::mma_i(acc[i+j][n],af[i],bf[j][n]);
        __syncthreads();
    }
    #pragma unroll
    for(int n=0;n<2;n++)for(int z=0;z<4;z++){
        int i=row+wr+lane/4+(z>=2?8:0),j=col+wc+n*8+(lane%4)*2+(z&1);
        if(i<d.M&&j<d.N){
            double val=0;
            #pragma unroll
            for(int q=P-1;q>=0;q--)val+=ldexp(double(acc[q][n][z]),-12-7*q);
            val=scalbn(val,ea[int64_t(b)*d.M+i]+eb[int64_t(b)*d.N+j]);
            ppg::finish(d,C,b,i,j,val);
        }
    }
}
template<int P>
void launch_mask(pp_gemm_desc d,v2::Packed& p,void* C,cudaStream_t st,unsigned long long mask){
    compact_mask<P><<<dim3(divup(d.N,32),divup(d.M,32),d.batch),128,0,st>>>(d,static_cast<const signed char*>(p.a.p),static_cast<const signed char*>(p.b.p),C,p.ea,p.eb,mask);
}
template<bool FUSED>
bool adaptive(pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st){
    if(d.typeAB!=PP_FP64||d.tol<=0)return false;
    v2::Packed p(st);v2::Temp stats(st);
    const size_t ra=size_t(d.M)*d.batch,rb=size_t(d.N)*d.batch;
    const double eps=d.tol/32;
    if(ra>2147483647ull||rb>2147483647ull||ra+rb>v2::MAX_TEMP/(size_t(d.K)*8+sizeof(int)))return false;
    if(!stats.get(16*sizeof(unsigned long long)))return false;
    auto* ptr=static_cast<unsigned long long*>(stats.p);
    if(cudaMemsetAsync(ptr,0,16*sizeof(unsigned long long),st)!=cudaSuccess)return false;
    int bad=0;
    if constexpr(FUSED){
        if(!p.a.get(ra*d.K*8)||!p.b.get(rb*d.K*8)||!p.scales.get((ra+rb)*sizeof(int))||!p.flag.get(sizeof(int)))return false;
        p.ea=static_cast<int*>(p.scales.p);p.eb=p.ea+ra;
        int* flag=static_cast<int*>(p.flag.p);
        if(cudaMemsetAsync(flag,0,sizeof(int),st)!=cudaSuccess)return false;
        v4_int::pack_norm<<<unsigned(ra),128,0,st>>>(d,A,static_cast<signed char*>(p.a.p),p.ea,ptr,flag,true,eps);
        v4_int::pack_norm<<<unsigned(rb),128,0,st>>>(d,B,static_cast<signed char*>(p.b.p),p.eb,ptr+8,flag,false,eps);
        if(cudaGetLastError()!=cudaSuccess||cudaMemcpyAsync(&bad,flag,sizeof(int),cudaMemcpyDeviceToHost,st)!=cudaSuccess)return false;
    }else{
        if(!p.prepare<8,true>(d,A,B,st,eps))return false;
        v3::digit_norms<<<unsigned(ra),128,0,st>>>(d,A,static_cast<const signed char*>(p.a.p),p.ea,ptr,true);
        v3::digit_norms<<<unsigned(rb),128,0,st>>>(d,B,static_cast<const signed char*>(p.b.p),p.eb,ptr+8,false);
    }
    unsigned long long bits[16];double ratios[16];
    if(cudaGetLastError()!=cudaSuccess||cudaMemcpyAsync(bits,ptr,sizeof(bits),cudaMemcpyDeviceToHost,st)!=cudaSuccess||
       cudaStreamSynchronize(st)!=cudaSuccess||bad)return false;
    std::memcpy(ratios,bits,sizeof(bits));
    int chosen=0;
    for(int n=6;n<=8;n++){
        if(int64_t(n)*4096*d.K>2147483647ll)continue;
        double omitted=0;
        for(int i=0;i<8;i++)for(int j=0;j<8;j++)if(i+j>=n)omitted+=ratios[i]*ratios[8+j];
        double bound=2*eps+eps*eps+omitted;
        if(std::isfinite(bound)&&bound<=d.tol/4){chosen=n;break;}
    }
    if(!chosen)return false;
    // Preserve original degree guard. Drop individual retained terms only if
    // the conservative sum of omitted norm products remains below tol/8.
    // This does not establish a universal floating-point error proof.
    double bound=2*eps+eps*eps;
    unsigned long long mask=0;
    for(int i=0;i<8;i++)for(int j=0;j<8;j++){
        if(i+j>=chosen)bound+=ratios[i]*ratios[8+j];
        else mask|=1ull<<(8*i+j);
    }
    int dropped=0;
    for(int iter=0;iter<36;iter++){
        int best=-1;double cost=DBL_MAX;
        for(int i=0;i<chosen;i++)for(int j=0;j<chosen-i;j++){
            int bit=8*i+j;
            if(bit==0||!(mask&(1ull<<bit)))continue;
            double v=ratios[i]*ratios[8+j];
            if(std::isfinite(v)&&v>=0&&v<cost){cost=v;best=bit;}
        }
        if(best<0||bound+cost>d.tol/8)break;
        mask&=~(1ull<<best);bound+=cost;dropped++;
    }
    if(trace)std::fprintf(stderr,"PP_GEMM r1 degree=%d dropped=%d bound=%.17g mask=%llx\n",chosen,dropped,bound,mask);
    log_path(chosen==6?"r1_mask_p6":chosen==7?"r1_mask_p7":"r1_mask_p8");
    if(chosen==6)launch_mask<6>(d,p,C,st,mask);
    else if(chosen==7)launch_mask<7>(d,p,C,st,mask);
    else launch_mask<8>(d,p,C,st,mask);
    return true;
}
bool dispatch(const char* mode,pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st){
    if(!same(mode,"r1"))return false;
    if(d.typeAB!=PP_FP64||d.tol>=1e-5||std::min(d.M,d.N)<64||2.0*d.M*d.N*d.K*d.batch<2e8)return false;
    return adaptive<true>(d,A,B,C,st);
}
}
