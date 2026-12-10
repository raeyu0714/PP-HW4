// R7 isolated engine experiments; no change to default policy.
namespace r7 {
template<bool PRODUCER,bool PREFETCH,bool FP8,int P>
__global__ void engine(pp_gemm_desc d,const signed char* A,const signed char* B,int kp,int row0,int rows,typename std::conditional<FP8,float,int>::type* out){
    constexpr int S=2,BM=128,BN=64,BK=64,AS=BM*BK,BS=BN*BK;
    __shared__ __align__(16) unsigned As[S][AS/4],Bs[S][BS/4];
    int t=threadIdx.x,lane=t&31,w=t>>5,wr=(w/2)*32,wc=(w%2)*32;
    int local=blockIdx.y*BM,row=row0+local,col=blockIdx.x*BN,term=blockIdx.z,ap=term,bp=term;
    if constexpr(FP8){ap=(term==2||term==3);bp=(term==1||term==3);}
    A+=int64_t(ap)*d.M*kp;B+=int64_t(bp)*d.N*kp;
    unsigned sa=static_cast<unsigned>(__cvta_generic_to_shared(As)),sb=static_cast<unsigned>(__cvta_generic_to_shared(Bs));
    int r=t/4,j=(t&3)*16,kj=j&31;
    unsigned oa=(j/32)*BM*32+r*32+((kj/16)^((r>>2)&1))*16;
    unsigned ob=(j/32)*BN*32+r*32+((kj/16)^((r>>2)&1))*16;
    const signed char* ga=A+int64_t(row+r)*kp+j,*gb=B+int64_t(col+r)*kp+j;
    // Two contiguous 16B transfers per A thread, one per B thread.
    auto stage=[&](int slot,int k){
        if constexpr(PRODUCER){
            if(t>=256){
                int pt=t-256;
                for(int x=pt;x<768;x+=64){
                    bool a=x<512;int z=a?x:x-512,rr=z/4,jj=(z&3)*16,R=a?BM:BN;
                    unsigned dst=(a?sa+slot*AS:sb+slot*BS)+(jj/32)*R*32+rr*32+(((jj&31)/16)^((rr>>2)&1))*16;
                    const signed char* g=(a?A+int64_t(row+rr)*kp:B+int64_t(col+rr)*kp)+k+jj;
                    r6::cp16(dst,g);
                }
                v3::commit_copy();
            }
        }else{
            r6::cp16(sa+slot*AS+oa,ga+k);r6::cp16(sa+slot*AS+oa+64*32,ga+int64_t(64)*kp+k);
            r6::cp16(sb+slot*BS+ob,gb+k);v3::commit_copy();
        }
    };
    int ar=wr+(lane&15),ak=(lane>>4)*16;
    unsigned af=ar*32+((ak/16)^((ar>>2)&1))*16;
    int br=wc+(lane&7),bk=((lane>>3)&1)*16;
    br+=(lane>>4)*8;
    unsigned bf=br*32+((bk/16)^((br>>2)&1))*16;
    using Acc=typename std::conditional<FP8,float,int>::type;
    Acc acc[2][4][4]={};int tiles=kp/BK;
    stage(0,0);
    if(!PRODUCER||t>=256)v3::wait_copy();
    __syncthreads();
    for(int tile=0;tile<tiles;tile++){
        int buf=tile%S,next=tile+S-1;
        if(next<tiles)stage(next%S,next*BK);
        if(!PRODUCER||t<256){
            #pragma unroll
            for(int kk=0;kk<2;kk++){
                unsigned aa=sa+buf*AS+kk*BM*32+af,bb=sb+buf*BS+kk*BN*32+bf;
                auto a0=r6::frag_a(aa),a1=r6::frag_a(aa+16*32);
                auto apply=[&](int n,v3::ARegs b){
                    v3::BRegs b0{{b.x[0],b.x[1]}},b1{{b.x[2],b.x[3]}};
                    if constexpr(FP8){
                        r4::mma8(acc[0][2*n],a0,b0);r4::mma8(acc[1][2*n],a1,b0);
                        r4::mma8(acc[0][2*n+1],a0,b1);r4::mma8(acc[1][2*n+1],a1,b1);
                    }else{
                        v3::mma_i(acc[0][2*n],a0,b0);v3::mma_i(acc[1][2*n],a1,b0);
                        v3::mma_i(acc[0][2*n+1],a0,b1);v3::mma_i(acc[1][2*n+1],a1,b1);
                    }
                };
                if constexpr(PREFETCH){
                    auto b01=r6::frag_a(bb),b23=r6::frag_a(bb+16*32);
                    apply(0,b01);apply(1,b23);
                }else{
                    apply(0,r6::frag_a(bb));apply(1,r6::frag_a(bb+16*32));
                }
            }
        }
        if(!PRODUCER||t>=256)v3::wait_copy();
        __syncthreads();
    }
    if(PRODUCER&&t>=256)return;
    #pragma unroll
    for(int a=0;a<2;a++)for(int n=0;n<4;n++)for(int z=0;z<4;z++){
        int i=local+wr+16*a+lane/4+(z>=2?8:0),jout=col+wc+8*n+(lane%4)*2+(z&1);
        out[(int64_t(term)*rows+i)*d.N+jout]=acc[a][n][z];
    }
}
template<bool PRODUCER,bool PREFETCH>
bool crt(pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st,const char* label){
    if((d.typeAB!=PP_FP64&&d.typeAB!=PP_FP32)||d.batch!=1||d.K<64||d.K>65536||
        d.M%128||d.N%64||!std::isfinite(d.tol)||d.tol<1e-13||d.tol>=1e-5||
        (d.typeC!=PP_FP64&&d.typeC!=PP_FP32)||(d.typeC==PP_FP32&&d.tol<1e-6)||
        !std::isfinite(d.alpha)||!std::isfinite(d.beta)||2.0*d.M*d.N*d.K<2e8)return false;
    constexpr size_t BUDGET=3ull<<30,SLAB=256ull<<20;
    int kp=divup(d.K,64)*64;
    if(int64_t(d.K)*127*127>2147483647ll)return false;
    size_t es=r5::align256(size_t(d.M+d.N)*4);
    v2::Temp scales(st),info(st);
    if(!scales.get(es)||!info.get(8))return false;
    int* ea=static_cast<int*>(scales.p),*eb=ea+d.M,*dev=static_cast<int*>(info.p);
    int host[2]={0,1};double eps=d.tol/8;
    if(cudaMemsetAsync(dev,0,8,st)!=cudaSuccess)return false;
    r4::analyze<<<d.M,256,0,st>>>(d,A,ea,dev,true,eps);
    r4::analyze<<<d.N,256,0,st>>>(d,B,eb,dev,false,eps);
    if(cudaGetLastError()!=cudaSuccess||cudaMemcpyAsync(host,dev,8,cudaMemcpyDeviceToHost,st)!=cudaSuccess||
       cudaStreamSynchronize(st)!=cudaSuccess||host[1]||host[0]>52)return false;
    int q=std::max(8,host[0]);r3::Plan plan{};
    if(!r3::choose_plan(d.K,q,plan))return false;
    size_t pa=size_t(plan.n)*d.M*kp,pb=size_t(plan.n)*d.N*kp,rb=size_t(plan.n)*d.N*4;
    if(pa>BUDGET||pb>BUDGET-pa||es+256>BUDGET-pa-pb)return false;
    size_t cap=std::min(SLAB,BUDGET-pa-pb-es-256)/rb;
    if(cap<size_t(d.M))cap=cap/128*128;
    if(!cap)return false;
    int rows=int(std::min<size_t>(cap,d.M));size_t total=pa+pb+size_t(rows)*rb;
    void* buf=nullptr;
    if(!r5::reserve(total,st))return false;buf=r5::arena;
    auto* a=static_cast<signed char*>(buf);auto* b=a+pa;auto* partial=reinterpret_cast<int*>(b+pb);
    r4::pack<<<d.M,256,0,st>>>(d,A,a,ea,true,plan.n,q,kp);
    r4::pack<<<d.N,256,0,st>>>(d,B,b,eb,false,plan.n,q,kp);
    if(cudaGetLastError()!=cudaSuccess)return false;
    log_path(label);
    if(trace)std::fprintf(stderr,"PP_GEMM r7 q=%d moduli=%d slab_rows=%d producer=%d prefetch=%d scratch=%zu\n",q,plan.n,rows,int(PRODUCER),int(PREFETCH),size_t(rows)*rb);
    for(int r=0;r<d.M;r+=rows){
        int n=std::min(rows,d.M-r);
        engine<PRODUCER,PREFETCH,false,0><<<dim3(d.N/64,n/128,plan.n),PRODUCER?320:256,0,st>>>(d,a,b,kp,r,n,partial);
        int64_t elements=int64_t(n)*d.N;
        r3::crt_reconstruct<<<int(std::min<int64_t>(65535,(elements+255)/256)),256,0,st>>>(d,partial,C,ea,eb,plan,r,n);
    }
    return true;
}
} // namespace r7
