// V3 warp-level primitives and staging. Original V1/V2 remain available.
// PTX ISA mma.m16n8k16 f16/bf16 and mma.m16n8k32 s8; SM80+.
// This header is included inside the existing anonymous namespace.
namespace v3 {
struct ARegs { unsigned x[4]; };
struct BRegs { unsigned x[2]; };
template<bool SW> __device__ __forceinline__ int slot(int r,int word){
    // 16 words/row; preserve each 16-byte vector and permute its bank group.
    if constexpr(SW) return ((word/4)^((r>>1)&3))*4+word%4;
    return word;
}
template<bool SW> __device__ __forceinline__ unsigned* addr(unsigned* base,int r,int word){
    return base+r*16+slot<SW>(r,word);
}
template<bool SW,bool LDM> __device__ __forceinline__ ARegs load_a(unsigned* base,int r,int k,int lane){
    ARegs a;
    if constexpr(LDM){
        int rr=r+(lane&15),kk=k+(lane>>4)*4;
        unsigned s=static_cast<unsigned>(__cvta_generic_to_shared(addr<SW>(base,rr,kk)));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     :"=r"(a.x[0]),"=r"(a.x[1]),"=r"(a.x[2]),"=r"(a.x[3]):"r"(s));
    }else{
        int rr=r+lane/4,kk=k+lane%4;
        a.x[0]=*addr<SW>(base,rr,kk);
        a.x[1]=*addr<SW>(base,rr+8,kk);
        a.x[2]=*addr<SW>(base,rr,kk+4);
        a.x[3]=*addr<SW>(base,rr+8,kk+4);
    }
    return a;
}
template<bool SW,bool LDM> __device__ __forceinline__ BRegs load_b(unsigned* base,int r,int k,int lane){
    BRegs b;
    if constexpr(LDM){
        int rr=r+(lane&7),kk=k+((lane>>3)&1)*4;
        unsigned s=static_cast<unsigned>(__cvta_generic_to_shared(addr<SW>(base,rr,kk)));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                     :"=r"(b.x[0]),"=r"(b.x[1]):"r"(s));
    }else{
        int rr=r+lane/4,kk=k+lane%4;
        b.x[0]=*addr<SW>(base,rr,kk);
        b.x[1]=*addr<SW>(base,rr,kk+4);
    }
    return b;
}
template<bool BF> __device__ __forceinline__ void mma_f(float (&c)[4],ARegs a,BRegs b){
    if constexpr(BF){
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     :"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
                     :"r"(a.x[0]),"r"(a.x[1]),"r"(a.x[2]),"r"(a.x[3]),"r"(b.x[0]),"r"(b.x[1]));
    }else{
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     :"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
                     :"r"(a.x[0]),"r"(a.x[1]),"r"(a.x[2]),"r"(a.x[3]),"r"(b.x[0]),"r"(b.x[1]));
    }
}
__device__ __forceinline__ void mma_i(int (&c)[4],ARegs a,BRegs b){
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 :"+r"(c[0]),"+r"(c[1]),"+r"(c[2]),"+r"(c[3])
                 :"r"(a.x[0]),"r"(a.x[1]),"r"(a.x[2]),"r"(a.x[3]),"r"(b.x[0]),"r"(b.x[1]));
}
__device__ __forceinline__ void async16(unsigned* dst,const void* src){
    unsigned s=static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(s),"l"(src):"memory");
}
__device__ __forceinline__ void commit_copy(){asm volatile("cp.async.commit_group;":::"memory");}
__device__ __forceinline__ void wait_copy(){asm volatile("cp.async.wait_group 0;":::"memory");}

// Native layout packing: no arithmetic conversion, preserve exact 16-bit bits.
// Row-major logical K vectors. Transpose uses a padded 32x32 shared tile.
template<bool TRANS>
__global__ void pack_native16(const uint16_t* in,uint16_t* out,int nr,int K,int64_t ld,int64_t stride){
    int b=blockIdx.z; int t=threadIdx.x,tx=t%32,ty=t/32;
    int r0=blockIdx.y*32,k0=blockIdx.x*32;
    __shared__ uint16_t tile[32][33];
    if constexpr(TRANS){
        for(int u=ty;u<32;u+=8){
            int r=r0+tx,k=k0+u;
            tile[tx][u]=(r<nr&&k<K)?in[int64_t(b)*stride+int64_t(k)*ld+r]:0;
        }
        __syncthreads();
        for(int u=ty;u<32;u+=8){
            int r=r0+u,k=k0+tx;
            if(r<nr&&k<K)out[(int64_t(b)*nr+r)*K+k]=tile[u][tx];
        }
    }else{
        for(int u=ty;u<32;u+=8){
            int r=r0+u,k=k0+tx;
            if(r<nr&&k<K)out[(int64_t(b)*nr+r)*K+k]=in[int64_t(b)*stride+int64_t(r)*ld+k];
        }
    }
}
struct Native {
    v2::Temp aa,bb;
    const uint16_t* a=nullptr; const uint16_t* b=nullptr;
    int64_t lda=0,ldb=0,sa=0,sb=0;
    explicit Native(cudaStream_t st):aa(st),bb(st){}
    bool prepare(pp_gemm_desc d,const void* A,const void* B,cudaStream_t st){
        a=static_cast<const uint16_t*>(A);b=static_cast<const uint16_t*>(B);
        lda=d.lda;ldb=d.ldb;sa=d.strideA;sb=d.strideB;
        size_t na=d.opA==PP_OP_N?0:size_t(d.batch)*d.M*d.K*2;
        size_t nb=d.opB!=PP_OP_N?0:size_t(d.batch)*d.N*d.K*2;
        if(na>v2::MAX_TEMP||nb>v2::MAX_TEMP-na)return false;
        if(na){
            if(!aa.get(na))return false;
            pack_native16<true><<<dim3(divup(d.K,32),divup(d.M,32),d.batch),256,0,st>>>(a,static_cast<uint16_t*>(aa.p),d.M,d.K,d.lda,d.strideA);
            a=static_cast<const uint16_t*>(aa.p);lda=d.K;sa=int64_t(d.M)*d.K;
        }
        if(nb){
            if(!bb.get(nb))return false;
            pack_native16<true><<<dim3(divup(d.K,32),divup(d.N,32),d.batch),256,0,st>>>(b,static_cast<uint16_t*>(bb.p),d.N,d.K,d.ldb,d.strideB);
            b=static_cast<const uint16_t*>(bb.p);ldb=d.K;sb=int64_t(d.N)*d.K;
        }
        return cudaGetLastError()==cudaSuccess;
    }
};

// Each lane stages independent 16-byte vectors. Scalar edge path never
// reads padded or invalid global memory. Swizzle leaves vectors contiguous.
template<class E,int P,bool SW,bool VEC,bool ASYNC,int BK>
__device__ __forceinline__ void stage(unsigned* s,const E* g,int rows,int K,int row0,int k0,
                                      int b,int64_t ld,int64_t stride,int64_t plane,int t){
    constexpr int V=16/sizeof(E),NV=BK/V;
    for(int x=t;x<P*32*NV;x+=128){
        int p=x/(32*NV),r=(x/NV)%32,k=(x%NV)*V;
        unsigned* dst=addr<SW>(s+p*32*16,r,k*sizeof(E)/4);
        if(row0+r<rows&&k0+k+V<=K){
            const E* src=g+p*plane+int64_t(b)*stride+int64_t(row0+r)*ld+k0+k;
            if constexpr(VEC||ASYNC){
                if((reinterpret_cast<uintptr_t>(src)&15)==0){
                    if constexpr(ASYNC) async16(dst,src);
                    else *reinterpret_cast<uint4*>(dst)=*reinterpret_cast<const uint4*>(src);
                    continue;
                }
            }
        }
        E* out=reinterpret_cast<E*>(dst);
        #pragma unroll
        for(int j=0;j<V;j++)out[j]=(row0+r<rows&&k0+k+j<K)?
            g[p*plane+int64_t(b)*stride+int64_t(row0+r)*ld+k0+k+j]:E(0);
    }
}
#ifdef KERNEL_PROFILE
// Diagnostic build only. Sample one thread per launch. Elapsed cycles
// include scheduling, dependencies and instrumentation; not additive wall time.
struct Phase {
    unsigned long long last=0,t[5]={};
    int iters=0;
    __device__ void start(){last=clock64();}
    __device__ void mark(int p){auto now=clock64();t[p]+=now-last;last=now;}
    __device__ void print(const char* name){
        if(blockIdx.x==0&&blockIdx.y==0&&blockIdx.z==0&&threadIdx.x==0)
            printf("PP_PHASE %s iterations=%d stage=%llu sync=%llu frag=%llu mma=%llu output=%llu\n",
                   name,iters,t[0],t[1],t[2],t[3],t[4]);
    }
};
#define PP_START() phase.start()
#define PP_MARK(x) phase.mark(x)
#define PP_ITER() ++phase.iters
#define PP_PRINT(x) phase.print(x)
#define PP_PHASE Phase phase
#else
#define PP_START() ((void)0)
#define PP_MARK(x) ((void)0)
#define PP_ITER() ((void)0)
#define PP_PRINT(x) ((void)0)
#define PP_PHASE
#endif

// 32x32 CTA, four warps, each warp 16x16. Two m16n8 accumulators per
// warp. P=1 native/scaled, P=2 three-product mixed, P>=6 integer digits.
// ASYNC requires two shared buffers and is enabled only for P<=2.
template<int P,bool INT,bool BF,bool SW,bool VEC,bool LDM,bool ASYNC>
__global__ void ptx_tiles(pp_gemm_desc d,const void* A,const void* B,void* C,
        int64_t lda,int64_t ldb,int64_t sa,int64_t sb,const int* ea,const int* eb){
    using E=std::conditional_t<INT,signed char,uint16_t>;
    constexpr int BK=32,S=ASYNC?2:1,DEG=INT?P:(P==2?2:1);
    __shared__ __align__(16) unsigned As[S][P*32*16],Bs[S][P*32*16];
    const E* ga=static_cast<const E*>(A);const E* gb=static_cast<const E*>(B);
    int t=threadIdx.x,lane=t%32,w=t/32,wr=w/2*16,wc=w%2*16;
    int b=blockIdx.z,row=blockIdx.y*32,col=blockIdx.x*32;
    int64_t pa=int64_t(d.batch)*d.M*d.K,pb=int64_t(d.batch)*d.N*d.K;
    using Acc=std::conditional_t<INT,int,float>;
    Acc acc[DEG][2][4]={};
    PP_PHASE;
    PP_START();
    if constexpr(ASYNC){
        stage<E,P,SW,VEC,true,BK>(As[0],ga,d.M,d.K,row,0,b,lda,sa,pa,t);
        stage<E,P,SW,VEC,true,BK>(Bs[0],gb,d.N,d.K,col,0,b,ldb,sb,pb,t);
        commit_copy();wait_copy();__syncthreads();
    }
    PP_MARK(0);
    for(int k0=0;k0<d.K;k0+=BK){
        int buf=ASYNC?(k0/BK)&1:0;
        if constexpr(ASYNC){
            if(k0+BK<d.K){
                stage<E,P,SW,VEC,true,BK>(As[buf^1],ga,d.M,d.K,row,k0+BK,b,lda,sa,pa,t);
                stage<E,P,SW,VEC,true,BK>(Bs[buf^1],gb,d.N,d.K,col,k0+BK,b,ldb,sb,pb,t);
                commit_copy();
            }
        }else{
            stage<E,P,SW,VEC,false,BK>(As[0],ga,d.M,d.K,row,k0,b,lda,sa,pa,t);
            stage<E,P,SW,VEC,false,BK>(Bs[0],gb,d.N,d.K,col,k0,b,ldb,sb,pb,t);
        }
        PP_MARK(0);
        if constexpr(!ASYNC)__syncthreads();
        PP_MARK(1);
        #pragma unroll
        for(int kk=0;kk<(INT?1:2);kk++){
            ARegs af[P];BRegs bf[P][2];
            #pragma unroll
            for(int p=0;p<P;p++){
                af[p]=load_a<SW,LDM>(As[buf]+p*32*16,wr,kk*8,lane);
                bf[p][0]=load_b<SW,LDM>(Bs[buf]+p*32*16,wc,kk*8,lane);
                bf[p][1]=load_b<SW,LDM>(Bs[buf]+p*32*16,wc+8,kk*8,lane);
            }
            PP_MARK(2);
            #pragma unroll
            for(int n=0;n<2;n++){
                if constexpr(INT){
                    #pragma unroll
                    for(int i=0;i<P;i++){
                        #pragma unroll
                        for(int j=0;j<P-i;j++)mma_i(acc[i+j][n],af[i],bf[j][n]);
                    }
                }else{
                    mma_f<BF>(acc[0][n],af[0],bf[0][n]);
                    if constexpr(P==2){
                        mma_f<BF>(acc[1][n],af[0],bf[1][n]);
                        mma_f<BF>(acc[1][n],af[1],bf[0][n]);
                    }
                }
            }
            PP_MARK(3);
        }
        if constexpr(ASYNC){if(k0+BK<d.K)wait_copy();}
        __syncthreads();
        PP_MARK(1);PP_ITER();
    }
    // PTX accumulator mapping: direct epilogue avoids shared store/reload.
    #pragma unroll
    for(int n=0;n<2;n++){
        #pragma unroll
        for(int z=0;z<4;z++){
            int i=row+wr+lane/4+(z>=2?8:0),j=col+wc+n*8+(lane%4)*2+(z&1);
            if(i<d.M&&j<d.N){
                double v=0;
                if constexpr(INT){
                    #pragma unroll
                    for(int q=P-1;q>=0;q--)v+=ldexp(double(acc[q][n][z]),-12-7*q);
                }else{
                    v=double(acc[0][n][z]);
                    if constexpr(P==2)v+=double(acc[1][n][z])*0x1p-10;
                }
                if(ea)v=scalbn(v,ea[int64_t(b)*d.M+i]+eb[int64_t(b)*d.N+j]);
                ppg::finish(d,C,b,i,j,v);
            }
        }
    }
    PP_MARK(4);PP_PRINT(INT?"int8_ptx":"float_ptx");
}
#undef PP_START
#undef PP_MARK
#undef PP_ITER
#undef PP_PRINT
#undef PP_PHASE

template<int P,bool INT,bool BF,bool SW,bool VEC,bool LDM,bool ASYNC>
void launch(pp_gemm_desc d,const void* A,const void* B,void* C,int64_t lda,int64_t ldb,
            int64_t sa,int64_t sb,const int* ea,const int* eb,cudaStream_t st){
    ptx_tiles<P,INT,BF,SW,VEC,LDM,ASYNC><<<dim3(divup(d.N,32),divup(d.M,32),d.batch),128,0,st>>>
        (d,A,B,C,lda,ldb,sa,sb,ea,eb);
}
template<bool BF,bool SW,bool VEC,bool LDM,bool ASYNC>
bool native(pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st,const char* label){
    Native p(st);if(!p.prepare(d,A,B,st))return false;
    log_path(label);
    launch<1,false,BF,SW,VEC,LDM,ASYNC>(d,p.a,p.b,C,p.lda,p.ldb,p.sa,p.sb,nullptr,nullptr,st);
    return true;
}
template<int P,bool INT,bool ASYNC>
void packed_launch(pp_gemm_desc d,v2::Packed& p,void* C,cudaStream_t st){
    launch<P,INT,false,true,true,true,ASYNC>(d,p.a.p,p.b.p,C,d.K,d.K,
        int64_t(d.M)*d.K,int64_t(d.N)*d.K,p.ea,p.eb,st);
}
template<int P>
bool integer(pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st){
    if(int64_t(P)*4096*d.K>2147483647ll)return false;
    v2::Packed p(st);
    if(!p.prepare<P,true>(d,A,B,st,d.tol/32))return false;
    log_path(P==6?"v3_int6":P==7?"v3_int7":"v3_int8");
    packed_launch<P,true,false>(d,p,C,st);return true;
}
template<int P,bool ASYNC>
bool scaled(pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st){
    v2::Packed p(st);
    if(!p.prepare<P,false>(d,A,B,st,std::min(P==1?0.0005:0.000001,d.tol/16)))return false;
    log_path(P==1?(ASYNC?"v3_scaled_async":"v3_scaled"):"v3_mixed3");
    packed_launch<P,false,ASYNC>(d,p,C,st);return true;
}
} // namespace v3
