// R3 research prototype: fixed-point residues, independent modular INT8 GEMMs,
// exact multiword CRT and bounded row-slab workspace. No external GEMM.
// Forced modes only; default remains R1. Not a validated Ozaki-II implementation.
namespace r3 {
struct U128 { unsigned w[4]; };
struct Plan {
    int n,q;
    unsigned mod[16],inv[16];
    U128 modulus,half,coeff[16];
};
static const int plan_bits[16]={8,16,24,32,40,48,56,63,71,79,86,94,101,109,116,124};
static const Plan plans[16]={
    {1,0,{251},{1},{{0xfbu,0x0u,0x0u,0x0u}},{{0x7du,0x0u,0x0u,0x0u}},{{{0x1u,0x0u,0x0u,0x0u}}}},
    {2,0,{251,241},{25,217},{{0xec4bu,0x0u,0x0u,0x0u}},{{0x7625u,0x0u,0x0u,0x0u}},{{{0xf1u,0x0u,0x0u,0x0u}},{{0xfbu,0x0u,0x0u,0x0u}}}},
    {3,0,{251,241,239},{228,12,10},{{0xdc9a05u,0x0u,0x0u,0x0u}},{{0x6e4d02u,0x0u,0x0u,0x0u}},{{{0xe0ffu,0x0u,0x0u,0x0u}},{{0xea55u,0x0u,0x0u,0x0u}},{{0xec4bu,0x0u,0x0u,0x0u}}}},
    {4,0,{251,241,239,233},{71,119,78,209},{{0xc8c82e8du,0x0u,0x0u,0x0u}},{{0x64641746u,0x0u,0x0u,0x0u}},{{{0xccc817u,0x0u,0x0u,0x0u}},{{0xd5475du,0x0u,0x0u,0x0u}},{{0xd71043u,0x0u,0x0u,0x0u}},{{0xdc9a05u,0x0u,0x0u,0x0u}}}},
    {5,0,{251,241,239,233,229},{31,211,40,6,185},{{0x9b11a421u,0xb3u,0x0u,0x0u}},{{0xcd88d210u,0x59u,0x0u,0x0u}},{{{0xb72efc93u,0x0u,0x0u,0x0u}},{{0xbec8d631u,0x0u,0x0u,0x0u}},{{0xc0618befu,0x0u,0x0u,0x0u}},{{0xc555c679u,0x0u,0x0u,0x0u}},{{0xc8c82e8du,0x0u,0x0u,0x0u}}}},
    {6,0,{251,241,239,233,229,227},{51,71,156,232,22,172},{{0x80a48943u,0x9f42u,0x0u,0x0u}},{{0x405244a1u,0x4fa1u,0x0u,0x0u}},{{{0x6ea9f659u,0xa2u,0x0u,0x0u}},{{0x2c15ed73u,0xa9u,0x0u,0x0u}},{{0x967f14edu,0xaau,0x0u,0x0u}},{{0xfb0efd4bu,0xaeu,0x0u,0x0u}},{{0x9814707u,0xb2u,0x0u,0x0u}},{{0x9b11a421u,0xb3u,0x0u,0x0u}}}},
    {7,0,{251,241,239,233,229,227,223},{43,63,50,70,149,184,133},{{0xf53915du,0x8abaeeu,0x0u,0x0u}},{{0x7a9c8aeu,0x455d77u,0x0u,0x0u}},{{{0x660d9787u,0x8d7eu,0x0u,0x0u}},{{0x6719d72du,0x935du,0x0u,0x0u}},{{0x18b33a73u,0x9499u,0x0u,0x0u}},{{0xb20ea455u,0x986cu,0x0u,0x0u}},{{0x479cdf19u,0x9b16u,0x0u,0x0u}},{{0x145df8bfu,0x9c74u,0x0u,0x0u}},{{0x80a48943u,0x9f42u,0x0u,0x0u}}}},
    {8,0,{251,241,239,233,229,227,223,211},{206,22,186,18,208,102,119,72},{{0xa1e0cfa7u,0x72581236u,0x0u,0x0u}},{{0x50f067d3u,0x392c091bu,0x0u,0x0u}},{{{0x1d33e445u,0x749f2eu,0x0u,0x0u}},{{0xfa4c5a17u,0x7975fbu,0x0u,0x0u}},{{0x5bb92cc9u,0x7a7a2fu,0x0u,0x0u}},{{0xc211720fu,0x7da196u,0x0u,0x0u}},{{0x64be19bu,0x7fd35du,0x0u,0x0u}},{{0xc974056du,0x80f3acu,0x0u,0x0u}},{{0x79d2239u,0x8343d0u,0x0u,0x0u}},{{0xf53915du,0x8abaeeu,0x0u,0x0u}}}},
    {9,0,{251,241,239,233,229,227,223,211,199},{25,229,79,68,161,45,153,205,153},{{0xd5c16ad1u,0xe2762877u,0x58u,0x0u}},{{0xeae0b568u,0x713b143bu,0x2cu,0x0u}},{{{0xb35671a3u,0x5aa7bcd8u,0x0u,0x0u}},{{0x915a07e1u,0x5e6ab6dfu,0x0u,0x0u}},{{0x4cf1d03fu,0x5f34fad0u,0x0u,0x0u}},{{0xdb8fa9a9u,0x61a89c30u,0x0u,0x0u}},{{0xe4fc5f7du,0x635d4d4fu,0x0u,0x0u}},{{0x993037bbu,0x643d6b50u,0x0u,0x0u}},{{0xeb259a4fu,0x6609b6b5u,0x0u,0x0u}},{{0xe9f5ff4bu,0x6bd74f0du,0x0u,0x0u}},{{0xa1e0cfa7u,0x72581236u,0x0u,0x0u}}}},
    {10,0,{251,241,239,233,229,227,223,211,199,197},{218,66,129,24,88,112,37,121,23,95},{{0x7dd732d5u,0x44ed2437u,0x4466u,0x0u}},{{0xbeeb996au,0x2276921bu,0x2233u,0x0u}},{{{0x185726fu,0xc31452c2u,0x45u,0x0u}},{{0xda481025u,0xa81eba0au,0x48u,0x0u}},{{0x3615407bu,0x43c5024bu,0x49u,0x0u}},{{0xf58d8f0du,0x26c03198u,0x4bu,0x0u}},{{0x36357b31u,0x76cc7e7bu,0x4cu,0x0u}},{{0xe21ae2e7u,0x23439505u,0x4du,0x0u}},{{0xf3efbecbu,0x857999fdu,0x4eu,0x0u}},{{0xa4d74b7u,0xfcafd5b5u,0x52u,0x0u}},{{0x91ffcb83u,0xfdc6040au,0x57u,0x0u}},{{0xd5c16ad1u,0xe2762877u,0x58u,0x0u}}}},
    {11,0,{251,241,239,233,229,227,223,211,199,197,193},{178,89,231,46,23,197,140,5,162,124,134},{{0xdf3d5295u,0xf6c84dd5u,0x339119u,0x0u}},{{0xef9ea94au,0xfb6426eau,0x19c88cu,0x0u}},{{{0x259b45afu,0x12526443u,0x3498u,0x0u}},{{0x90542be5u,0xbf2a422eu,0x36c6u,0x0u}},{{0xc6059cbbu,0x1786bab3u,0x373cu,0x0u}},{{0x1fb8d8cdu,0x36e56451u,0x38a8u,0x0u}},{{0xde51dff1u,0x902b5ae3u,0x39a5u,0x0u}},{{0x76451027u,0x95f3596fu,0x3a27u,0x0u}},{{0xe7bed70bu,0xa0ad1874u,0x3b32u,0x0u}},{{0xc464fdf7u,0x80901d7cu,0x3e90u,0x0u}},{{0x11d86dc3u,0x52490bf8u,0x4256u,0x0u}},{{0x26d18791u,0xbb148258u,0x4302u,0x0u}},{{0x7dd732d5u,0x44ed2437u,0x4466u,0x0u}}}},
    {12,0,{251,241,239,233,229,227,223,211,199,197,193,191},{156,138,40,10,138,190,135,158,129,45,126,52},{{0x8ec09d2bu,0x1f721291u,0x2679425fu,0x0u}},{{0xc7604e95u,0x8fb90948u,0x133ca12fu,0x0u}},{{{0xed8fd91u,0xab78ce19u,0x273d75u,0x0u}},{{0xaeccbfdbu,0xa08760bdu,0x28de48u,0x0u}},{{0xbe2fef85u,0x8d854c20u,0x2935d5u,0x0u}},{{0xaae9c0f3u,0xf525d886u,0x2a4580u,0x0u}},{{0xdf1614cfu,0x9058d002u,0x2b0286u,0x0u}},{{0x3d870d19u,0xe08fba29u,0x2b6388u,0x0u}},{{0xe7627135u,0xe1253f38u,0x2c2ac5u,0x0u}},{{0x87597b49u,0xeb860016u,0x2eadcfu,0x0u}},{{0x5079e47du,0x647fee15u,0x317e67u,0x0u}},{{0xf654252fu,0x944d3fc4u,0x31ff09u,0x0u}},{{0xe38eecebu,0x6cee0566u,0x33084du,0x0u}},{{0xdf3d5295u,0xf6c84dd5u,0x339119u,0x0u}}}},
    {13,0,{251,241,239,233,229,227,223,211,199,197,193,191,181},{91,70,57,188,83,213,172,51,26,108,86,33,125},{{0xee2f1f67u,0x3ba720e9u,0x33bbed41u,0x1bu}},{{0xf7178fb3u,0x9dd39074u,0x99ddf6a0u,0xdu}},{{{0x7f6b4785u,0x3c69b7b7u,0x1bbe7432u,0x0u}},{{0x96c3a5d7u,0x7fb7661cu,0x1ce52959u,0x0u}},{{0x77e45909u,0xf3ed326u,0x1d230ffdu,0x0u}},{{0xd7456bcfu,0x53c21736u,0x1de3242du,0x0u}},{{0xba9cb65bu,0xecb1207u,0x1e68c924u,0x0u}},{{0x807c42adu,0xc59e9f28u,0x1ead5fc6u,0x0u}},{{0x989a0a79u,0x2f55b33bu,0x1f3a3de8u,0x0u}},{{0xb2442a9du,0x85be0fedu,0x2100e401u,0x0u}},{{0xe62e8c61u,0xe735511u,0x22fe5f1au,0x0u}},{{0x297e4a3bu,0xda9e1642u,0x235951c5u,0x0u}},{{0xe40d8227u,0x449d1beu,0x2414debeu,0x0u}},{{0xd65b6359u,0x7b9f0836u,0x2475975bu,0x0u}},{{0x8ec09d2bu,0x1f721291u,0x2679425fu,0x0u}}}},
    {14,0,{251,241,239,233,229,227,223,211,199,197,193,191,181,179},{58,201,11,195,122,180,138,5,138,191,49,45,28,139},{{0x8af2f505u,0xb5dc0391u,0x2c66e49cu,0x1305u}},{{0xc5797a82u,0x5aee01c8u,0x9633724eu,0x982u}},{{{0x180301ffu,0x3deb754eu,0x662b3f20u,0x13u}},{{0x6accf555u,0x4d3c65fdu,0x343be994u,0x14u}},{{0xd4aa414bu,0xa8eda3e5u,0x5f842df1u,0x14u}},{{0x858a61bdu,0x90b63b58u,0xe5d24bb1u,0x14u}},{{0x7b9381a1u,0x57fd9b67u,0x4344a436u,0x15u}},{{0xd6e29ef7u,0x2de94951u,0x7339f7fcu,0x15u}},{{0xb3b5529bu,0x18ec52abu,0xd5b94959u,0x15u}},{{0xa5a9cbc7u,0x83e52333u,0x139f6d10u,0x17u}},{{0xf28c27d3u,0x1aa47b83u,0x77dc7f38u,0x18u}},{{0x34de741u,0xdc899043u,0xb7742d57u,0x18u}},{{0x75720145u,0xff9da879u,0x3a97bedcu,0x19u}},{{0xe1e6773bu,0x7032be57u,0x7e38d4f7u,0x19u}},{{0xd0ade511u,0xfcc2fbc6u,0xe6c96882u,0x1au}},{{0xee2f1f67u,0x3ba720e9u,0x33bbed41u,0x1bu}}}},
    {15,0,{251,241,239,233,229,227,223,211,199,197,193,191,181,179,173},{25,114,199,55,6,148,24,172,10,148,123,93,87,126,112},{{0xe62f9461u,0xe5ae695au,0x1887de6u,0xcda7fu}},{{0x7317ca30u,0x72d734adu,0x80c43ef3u,0x66d3fu}},{{{0x3a085953u,0xd81e45c6u,0xb39a8c9u,0xd1cu}},{{0x2c81ca71u,0x31d0ec41u,0x4c7cd938u,0xda7u}},{{0xb70e1fafu,0x2897c250u,0x8c530c4fu,0xdc4u}},{{0x3e840cb9u,0xcb261ad2u,0x4f1d26feu,0xe1fu}},{{0x82ae99cdu,0x766204eeu,0x7562f8b9u,0xe5eu}},{{0x37256cebu,0x6a68c4eu,0xde2c956bu,0xe7eu}},{{0x7188d2bfu,0xd7b3de08u,0x6e369135u,0xec1u}},{{0xf3beb57bu,0x21d8c9e6u,0x42bcb429u,0xf98u}},{{0xe8b6e997u,0x127782au,0x1f8eau,0x1089u}},{{0x3ba546edu,0x8f67d49u,0xf982a460u,0x10b3u}},{{0x5e0adba1u,0xbd8ada14u,0x988bfb58u,0x110cu}},{{0xa8be92dfu,0xd24aa163u,0x4c67eb36u,0x113au}},{{0x583cc7du,0xcfc4255bu,0xf61ba084u,0x122du}},{{0xf5d8389bu,0x4ff13e15u,0xf5ff5515u,0x1261u}},{{0x8af2f505u,0xb5dc0391u,0x2c66e49cu,0x1305u}}}},
    {16,0,{251,241,239,233,229,227,223,211,199,197,193,191,181,179,173,167},{176,18,213,38,59,164,127,92,37,87,166,20,136,79,39,29},{{0x2909cb47u,0xd4c6ba4cu,0xa219fu,0x86288dau}},{{0x1484e5a3u,0xea635d26u,0x510cfu,0x431446du}},{{{0xdb724525u,0xfbbf844fu,0x529d1babu,0x88d4bu}},{{0x8ab0fb7u,0x7f4a1e84u,0xe571b3a8u,0x8e822u}},{{0x6a36ab29u,0x7affc2a7u,0x8a2d07a3u,0x8fb37u}},{{0xc8244cafu,0x85db7f26u,0x9c047036u,0x9366cu}},{{0x3fe654bbu,0x39f13797u,0x939040fcu,0x95f9eu}},{{0xf96a0d4du,0x56a58705u,0xef1578d1u,0x974c2u}},{{0x10417a99u,0xb655d782u,0xe598ba1fu,0x9a02eu}},{{0x168633du,0x146bb5a9u,0x891986d5u,0xa2c53u}},{{0xcf526181u,0xc0bf63fdu,0x14960a6u,0xac95fu}},{{0xe8d1449bu,0xd8cbbac5u,0xc4393aa5u,0xae567u}},{{0x59154607u,0xa5944349u,0x8350f6e3u,0xb1f37u}},{{0x1451cf79u,0x2eaf4803u,0xd7ca70c3u,0xb3d07u}},{{0x98fa658bu,0x88f45e60u,0x8c05b6a3u,0xbdbfbu}},{{0x600ced1du,0x265f8053u,0x799080e7u,0xbfde7u}},{{0xa47dd643u,0xa28653f1u,0xf71f223au,0xc685fu}},{{0xe62f9461u,0xe5ae695au,0x1887de6u,0xcda7fu}}}}
};

__device__ __forceinline__ int compare(U128 a,U128 b){
    #pragma unroll
    for(int j=3;j>=0;--j){if(a.w[j]>b.w[j])return 1;if(a.w[j]<b.w[j])return -1;}
    return 0;
}
__device__ __forceinline__ U128 sub(U128 a,U128 b){
    unsigned long long borrow=0;
    #pragma unroll
    for(int i=0;i<4;++i){
        unsigned long long bi=(unsigned long long)b.w[i]+borrow;
        unsigned long long ai=a.w[i];a.w[i]=(unsigned)(ai-bi);borrow=ai<bi;
    }
    return a;
}
// Each addend is < M and sum < 2*M < 2^125. No 128-bit overflow.
template<int P> __device__ __forceinline__ void add_residue(U128& x,int dot,unsigned inv,U128 coeff,U128 M){
    int r=dot%P;if(r<0)r+=P;
    unsigned t=(unsigned(r)*inv)%P;
    unsigned long long carry=0,addcarry=0;
    #pragma unroll
    for(int i=0;i<4;++i){
        unsigned long long prod=(unsigned long long)coeff.w[i]*t+carry;
        carry=prod>>32;
        unsigned long long sum=(unsigned long long)x.w[i]+(unsigned)prod+addcarry;
        x.w[i]=(unsigned)sum;addcarry=sum>>32;
    }
    if(compare(x,M)>=0)x=sub(x,M);
}
__device__ __forceinline__ double to_double(U128 a){
    // Convert nonnegative magnitude, never subtract two rounded huge doubles.
    double v=double(a.w[3]);
    #pragma unroll
    for(int i=2;i>=0;--i)v=fma(v,4294967296.0,double(a.w[i]));
    return v;
}
template<int P> __device__ __forceinline__ signed char residue(long long x){
    unsigned long long mag=x<0?static_cast<unsigned long long>(-x):static_cast<unsigned long long>(x);
    unsigned r=(((unsigned)(mag>>32)%P)*(unsigned(0x100000000ull%P))+(unsigned)mag%P)%P;
    int s=x<0?-int(r):int(r);
    if(s>P/2)s-=P;if(s<-(P/2))s+=P;
    return static_cast<signed char>(s);
}
template<bool DIRECT>
__global__ void pack_residues(pp_gemm_desc d,const void* src,signed char* dst,int* exps,int* bad,bool isA,int n,int q,int kp,double eps){
    int nr=isA?d.M:d.N,r=blockIdx.x,t=threadIdx.x,lane=t%32,w=t/32;
    int64_t plane=int64_t(nr)*kp;
    __shared__ double temp[3][8];
    __shared__ int exponent,invalid;
    double mx=0;bool fail=false;
    for(int k=t;k<d.K;k+=256){
        double x=v2::operand(d,src,isA,0,r,k);
        if(!isfinite(x))fail=true;else mx=fmax(mx,fabs(x));
    }
    for(int s=16;s;s/=2)mx=fmax(mx,__shfl_down_sync(0xffffffff,mx,s));
    if(lane==0)temp[0][w]=mx;
    __syncthreads();
    if(t==0){
        double a=0;for(int i=0;i<8;++i)a=fmax(a,temp[0][i]);
        int e=0;if(a!=0)frexp(a,&e);
        invalid=(e<-450||e>450);
        exponent=invalid?0:e;exps[r]=exponent;
    }
    __syncthreads();
    if(invalid){if(t==0)atomicOr(bad,1);return;}
    double norm=0,loss=0;
    for(int k=t;k<kp;k+=256){
        double x=k<d.K?v2::operand(d,src,isA,0,r,k):0.0;
        double z=isfinite(x)?scalbn(x,-exponent):0.0;
        if(!isfinite(z)||fabs(z)>1.0){fail=true;z=0;}
        long long v=__double2ll_rn(scalbn(z,q));
        if constexpr(DIRECT){if(v>127)v=127;if(v<-127)v=-127;}
        double e=z-scalbn(double(v),-q);
        norm=fma(z,z,norm);loss=fma(e,e,loss);
        int64_t offset=int64_t(r)*kp+k;
        if constexpr(DIRECT)dst[offset]=static_cast<signed char>(v);
        else {
            if(n>0)dst[int64_t(0)*plane+offset]=residue<251>(v);
            if(n>1)dst[int64_t(1)*plane+offset]=residue<241>(v);
            if(n>2)dst[int64_t(2)*plane+offset]=residue<239>(v);
            if(n>3)dst[int64_t(3)*plane+offset]=residue<233>(v);
            if(n>4)dst[int64_t(4)*plane+offset]=residue<229>(v);
            if(n>5)dst[int64_t(5)*plane+offset]=residue<227>(v);
            if(n>6)dst[int64_t(6)*plane+offset]=residue<223>(v);
            if(n>7)dst[int64_t(7)*plane+offset]=residue<211>(v);
            if(n>8)dst[int64_t(8)*plane+offset]=residue<199>(v);
            if(n>9)dst[int64_t(9)*plane+offset]=residue<197>(v);
            if(n>10)dst[int64_t(10)*plane+offset]=residue<193>(v);
            if(n>11)dst[int64_t(11)*plane+offset]=residue<191>(v);
            if(n>12)dst[int64_t(12)*plane+offset]=residue<181>(v);
            if(n>13)dst[int64_t(13)*plane+offset]=residue<179>(v);
            if(n>14)dst[int64_t(14)*plane+offset]=residue<173>(v);
            if(n>15)dst[int64_t(15)*plane+offset]=residue<167>(v);
        }
    }
    norm=ppg::warp_sum(norm);loss=ppg::warp_sum(loss);
    if(lane==0){temp[1][w]=norm;temp[2][w]=loss;}
    __syncthreads();
    if(t==0){double a=0,b=0;for(int i=0;i<8;++i){a+=temp[1][i];b+=temp[2][i];}
        // Margin for the double norm reduction and underflow of negligible terms.
        if(!isfinite(a)||!isfinite(b)||b>eps*eps*a)fail=true;
    }
    if(fail)atomicOr(bad,1);
}
// 32 contiguous INT8 values per row. Padded K permits aligned 16B copies.
// Each CTA owns one modulus, with no cross-digit accumulator dependency.
template<int R,bool ASYNC>
__device__ __forceinline__ void stage(unsigned* s,const signed char* src,int rows,int r0,int k,int kp){
    for(int x=threadIdx.x;x<R*2;x+=blockDim.x){
        int r=x/2,j=(x&1)*16;
        unsigned* dst=v4_int::addr<true>(s,r,j/4);
        if(r0+r<rows){
            const signed char* p=src+int64_t(r0+r)*kp+k+j;
            if constexpr(ASYNC)v3::async16(dst,p);
            else *reinterpret_cast<uint4*>(dst)=*reinterpret_cast<const uint4*>(p);
        }else *reinterpret_cast<uint4*>(dst)=make_uint4(0,0,0,0);
    }
}
template<bool ASYNC,bool DIRECT>
__global__ void residue_gemm64(pp_gemm_desc d,const signed char* A,const signed char* B,
    int kp,int row0,int rows,int* partial,void* C,const int* ea,const int* eb,int q){
    constexpr int S=ASYNC?2:1;
    __shared__ __align__(16) unsigned As[S][64*8],Bs[S][64*8];
    int lane=threadIdx.x%32,w=threadIdx.x/32,wr=w/2*16,wc=w%2*32;
    int local=blockIdx.y*64,row=row0+local,col=blockIdx.x*64,mod=blockIdx.z;
    A+=int64_t(mod)*d.M*kp;B+=int64_t(mod)*d.N*kp;
    int acc[4][4]={};
    if constexpr(ASYNC){
        stage<64,true>(As[0],A,row0+rows,row,0,kp);stage<64,true>(Bs[0],B,d.N,col,0,kp);
        v3::commit_copy();v3::wait_copy();__syncthreads();
    }
    for(int k=0;k<kp;k+=32){
        int buf=ASYNC?(k/32)&1:0;
        if constexpr(ASYNC){
            if(k+32<kp){
                stage<64,true>(As[buf^1],A,row0+rows,row,k+32,kp);
                stage<64,true>(Bs[buf^1],B,d.N,col,k+32,kp);v3::commit_copy();
            }
        }else{
            stage<64,false>(As[0],A,row0+rows,row,k,kp);
            stage<64,false>(Bs[0],B,d.N,col,k,kp);__syncthreads();
        }
        auto a=v4_int::a_load<true>(As[buf],wr,lane);
        #pragma unroll
        for(int n=0;n<4;++n){
            auto b=v4_int::b_load<true>(Bs[buf],wc+n*8,lane);
            v3::mma_i(acc[n],a,b);
        }
        if constexpr(ASYNC){if(k+32<kp)v3::wait_copy();}
        __syncthreads();
    }
    #pragma unroll
    for(int n=0;n<4;++n)for(int z=0;z<4;++z){
        int i=local+wr+lane/4+(z>=2?8:0),j=col+wc+n*8+(lane%4)*2+(z&1);
        if(i<rows&&j<d.N){
            if constexpr(DIRECT)ppg::finish(d,C,0,row0+i,j,scalbn(double(acc[n][z]),ea[row0+i]+eb[j]-2*q));
            else partial[(int64_t(mod)*rows+i)*d.N+j]=acc[n][z];
        }
    }
}
__global__ void crt_reconstruct(pp_gemm_desc d,const int* raw,void* C,const int* ea,const int* eb,Plan plan,int row0,int rows){
    int64_t plane=int64_t(rows)*d.N;
    for(int64_t idx=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;idx<plane;idx+=int64_t(gridDim.x)*blockDim.x){
        U128 x{};
        if(plan.n>0)add_residue<251>(x,raw[int64_t(0)*plane+idx],plan.inv[0],plan.coeff[0],plan.modulus);
        if(plan.n>1)add_residue<241>(x,raw[int64_t(1)*plane+idx],plan.inv[1],plan.coeff[1],plan.modulus);
        if(plan.n>2)add_residue<239>(x,raw[int64_t(2)*plane+idx],plan.inv[2],plan.coeff[2],plan.modulus);
        if(plan.n>3)add_residue<233>(x,raw[int64_t(3)*plane+idx],plan.inv[3],plan.coeff[3],plan.modulus);
        if(plan.n>4)add_residue<229>(x,raw[int64_t(4)*plane+idx],plan.inv[4],plan.coeff[4],plan.modulus);
        if(plan.n>5)add_residue<227>(x,raw[int64_t(5)*plane+idx],plan.inv[5],plan.coeff[5],plan.modulus);
        if(plan.n>6)add_residue<223>(x,raw[int64_t(6)*plane+idx],plan.inv[6],plan.coeff[6],plan.modulus);
        if(plan.n>7)add_residue<211>(x,raw[int64_t(7)*plane+idx],plan.inv[7],plan.coeff[7],plan.modulus);
        if(plan.n>8)add_residue<199>(x,raw[int64_t(8)*plane+idx],plan.inv[8],plan.coeff[8],plan.modulus);
        if(plan.n>9)add_residue<197>(x,raw[int64_t(9)*plane+idx],plan.inv[9],plan.coeff[9],plan.modulus);
        if(plan.n>10)add_residue<193>(x,raw[int64_t(10)*plane+idx],plan.inv[10],plan.coeff[10],plan.modulus);
        if(plan.n>11)add_residue<191>(x,raw[int64_t(11)*plane+idx],plan.inv[11],plan.coeff[11],plan.modulus);
        if(plan.n>12)add_residue<181>(x,raw[int64_t(12)*plane+idx],plan.inv[12],plan.coeff[12],plan.modulus);
        if(plan.n>13)add_residue<179>(x,raw[int64_t(13)*plane+idx],plan.inv[13],plan.coeff[13],plan.modulus);
        if(plan.n>14)add_residue<173>(x,raw[int64_t(14)*plane+idx],plan.inv[14],plan.coeff[14],plan.modulus);
        if(plan.n>15)add_residue<167>(x,raw[int64_t(15)*plane+idx],plan.inv[15],plan.coeff[15],plan.modulus);
        bool neg=compare(x,plan.half)>0;
        if(neg)x=sub(plan.modulus,x);
        int i=row0+int(idx/d.N),j=int(idx%d.N);
        double v=scalbn(to_double(x),ea[i]+eb[j]-2*plan.q);
        ppg::finish(d,C,0,i,j,neg?-v:v);
    }
}
bool choose_plan(int k,int q,Plan& plan){
    int lg=0;for(int t=k-1;t>0;t>>=1)++lg;
    // M > 2*K*2^(2q); since M is odd, bit_length >= exponent+1 suffices.
    const int exponent=1+lg+2*q;
    for(int i=0;i<16;++i)if(plan_bits[i]>exponent){plan=plans[i];plan.q=q;return true;}
    return false;
}
template<bool ASYNC,bool DIRECT>
bool fixed(pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st,bool safe){
    if((d.typeAB!=PP_FP64&&d.typeAB!=PP_FP32)||d.batch!=1||d.K<32||d.K>65536||
       std::min(d.M,d.N)<16||2.0*d.M*d.N*d.K<2e8||!std::isfinite(d.tol)||d.tol<1e-13||
       (d.typeC!=PP_FP64&&d.typeC!=PP_FP32)|| (d.typeC==PP_FP32&&d.tol<1e-6)||
       !std::isfinite(d.alpha)||!std::isfinite(d.beta))return false;
    if constexpr(DIRECT){if(d.tol<0.002)return false;}
    const int kp=divup(d.K,32)*32;
    // Optimistic data-checked q vs conservative worst-row q. Both must pass
    // actual per-vector L2 guard. No data-sized host work or persistent input cache.
    int q=7;
    if constexpr(!DIRECT){
        q=std::max(8,int(std::ceil(-std::log2(d.tol)))+4);
        if(safe)q+=int(std::ceil(0.5*std::log2(double(d.K))));
        if(q>52)return false;
    }
    const double eps=DIRECT?d.tol*0.35:d.tol/16;
    Plan plan{};
    if constexpr(DIRECT){plan.n=1;plan.q=q;}
    else if(!choose_plan(d.K,q,plan))return false;
    // INT32 bound even for arbitrary centered residues and zero padded tails.
    if(int64_t(d.K)*127*127>2147483647ll)return false;
    constexpr size_t BUDGET=3ull<<30,SLAB=256ull<<20;
    size_t pa=size_t(plan.n)*d.M*kp,pb=size_t(plan.n)*d.N*kp,es=size_t(d.M+d.N)*sizeof(int);
    if(pa>BUDGET||pb>BUDGET-pa||es+sizeof(int)>BUDGET-pa-pb)return false;
    size_t left=BUDGET-pa-pb-es-sizeof(int);
    int rows=d.M;size_t partial_bytes=0;
    if constexpr(!DIRECT){
        size_t rowbytes=size_t(plan.n)*d.N*sizeof(int),cap=std::min(SLAB,left)/rowbytes;
        if(cap==0)return false;
        if(cap<size_t(d.M))cap=cap/64*64;
        if(cap==0)return false;
        rows=int(std::min<size_t>(cap,d.M));partial_bytes=size_t(rows)*rowbytes;
    }
    v2::Packed p(st);v2::Temp partial(st);
    if(!p.a.get(pa)||!p.b.get(pb)||!p.scales.get(es)||!p.flag.get(sizeof(int)))return false;
    if constexpr(!DIRECT){if(!partial.get(partial_bytes))return false;}
    p.ea=static_cast<int*>(p.scales.p);p.eb=p.ea+d.M;
    int* bad=static_cast<int*>(p.flag.p);int host=1;
    if(cudaMemsetAsync(bad,0,sizeof(int),st)!=cudaSuccess)return false;
    pack_residues<DIRECT><<<d.M,256,0,st>>>(d,A,static_cast<signed char*>(p.a.p),p.ea,bad,true,plan.n,q,kp,eps);
    pack_residues<DIRECT><<<d.N,256,0,st>>>(d,B,static_cast<signed char*>(p.b.p),p.eb,bad,false,plan.n,q,kp,eps);
    if(cudaGetLastError()!=cudaSuccess||cudaMemcpyAsync(&host,bad,sizeof(int),cudaMemcpyDeviceToHost,st)!=cudaSuccess||
       cudaStreamSynchronize(st)!=cudaSuccess||host)return false;
    log_path(DIRECT?"r3_int8_direct":ASYNC?"r3_crt_async":"r3_crt_sync");
    if(trace)std::fprintf(stderr,"PP_GEMM r3 q=%d moduli=%d slab_rows=%d scratch=%zu\n",q,plan.n,rows,partial_bytes);
    for(int r=0;r<d.M;r+=rows){
        int count=std::min(rows,d.M-r);
        residue_gemm64<ASYNC,DIRECT><<<dim3(divup(d.N,64),divup(count,64),plan.n),256,0,st>>>(
            d,static_cast<const signed char*>(p.a.p),static_cast<const signed char*>(p.b.p),kp,r,count,
            static_cast<int*>(partial.p),C,p.ea,p.eb,q);
        if constexpr(!DIRECT){
            int64_t elements=int64_t(count)*d.N;
            crt_reconstruct<<<int(std::min<int64_t>(65535,(elements+255)/256)),256,0,st>>>(
                d,static_cast<const int*>(partial.p),C,p.ea,p.eb,plan,r,count);
        }
    }
    return true;
}
bool keep(pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st){
    bool low=d.typeAB==PP_FP16||d.typeAB==PP_BF16;
    if(low&&d.batch>1&&std::max(d.M,d.N)<=512&&d.K<=256)
        if(r2_a8::dispatch("r1",d,A,B,C,st))return true;
    if(low&&d.K>=512&&d.batch==1&&int64_t(divup(d.M,32))*divup(d.N,32)<170)
        if(r2_a7::dispatch("r1_split8",d,A,B,C,st))return true;
    if(d.typeAB==PP_FP64&&d.batch==1&&d.tol<1e-5&&std::min(d.M,d.N)>=64&&
       (2.0*d.M*d.N*d.K<=150e9||d.K<=2048))
        if(r2_int::dispatch("r1_stream",d,A,B,C,st))return true;
    return false;
}
bool dispatch(const char* mode,pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st){
    if(same(mode,"r3_keep"))return keep(d,A,B,C,st);
    if(same(mode,"r3_crt"))return fixed<true,false>(d,A,B,C,st,false);
    if(same(mode,"r3_crt_sync"))return fixed<false,false>(d,A,B,C,st,false);
    if(same(mode,"r3_crt_safe"))return fixed<true,false>(d,A,B,C,st,true);
    if(same(mode,"r3_int8"))return fixed<true,true>(d,A,B,C,st,false);
    return false;
}
} // namespace r3
