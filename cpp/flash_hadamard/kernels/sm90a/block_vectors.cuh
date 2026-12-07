// In a complete H32 or H128, the lane's panel bit can be exchanged
// with logical element bit 2 on both sides: P H P^-1 = H. Now each
// lane's two float4 results are ADJACENT, not 16 columns apart.
template<class Cuts>
__device__ __forceinline__ unsigned nv4_word(float4 a,Cuts c) {
    float x[4]={a.x,a.y,a.z,a.w}; unsigned p=0;
    #pragma unroll
    for(int j=0;j<4;j++) p|=(rank(fabsf(x[j]),c)|(unsigned(x[j]<0.f)<<3))<<(4*j);
    return p;
}

// Signed quarter-cell index. Both the scale and binary32 inputs are
// dyadic, whereas the H32 normalization contains sqrt(2). Consequently
// no nonzero input is exactly at an E2M1 midpoint; nearestfloat(sqrt32)
// brackets all seven thresholds by the same input floats as sqrt32.
// Round the biased FMA DOWN, even on the negative half: its low code is
// floor(4*q), so the negative cells use the bitwise complement of it.
__device__ __forceinline__ unsigned mx_cell(int j) {
    int a=j<0 ? ~j : j;
    unsigned r=(a>=1)+(a>=3)+(a>=5)+(a>=7)+(a>=10)+(a>=14)+(a>=20);
    return r|((j<0)?8:0);
}
constexpr float mx_bias=0x1.8p21f;
__device__ __forceinline__ unsigned scaled_word(float4 v,float k,unsigned base) {
    unsigned word=0; float x[4]={v.x,v.y,v.z,v.w};
    #pragma unroll
    for(int i=0;i<4;i++) {
        unsigned key=__float_as_uint(__fmaf_rz(x[i],k,mx_bias)),q;
        asm("ld.shared.u8 %0,[%1];" : "=r"(q) : "r"((key&127u)+base));
        word|=q<<(4*i);
    }
    return word;
}

template<class T,int B,ScaleMode Mode,bool UseBook>
__device__ __forceinline__ void vector_compute(const uint4* src,unsigned* dst,uint8_t* scales,int64_t p,Global gs,const ScaleCuts* tab,unsigned mxbase) {
    auto z=src[p];
    float4 a,b; walsh_pair<T,B>(make_uint2(z.x,z.y),make_uint2(z.z,z.w),a,b);
    if constexpr (B==128) {high4(a); high4(b);}
    float peak=fmaxf(peak4(a),peak4(b));
    unsigned code,bits;
    if constexpr(B==32) {
        code=mx_code<Mode==ScaleMode::UE8M0_POW2>(across4(peak));
        unsigned e=256u-max(2u,code);
        float k=__uint_as_float((e<<23)|0x3504f3u);
        if(code==1) {
            a=make_float4(2*a.x,2*a.y,2*a.z,2*a.w);
            b=make_float4(2*b.x,2*b.y,2*b.z,2*b.w);
        }
        bits=scaled_word(a,k,mxbase)|(scaled_word(b,k,mxbase)<<16);
        if(!(threadIdx.x&3)) scales[p/4]=code;
    } else {
        static_assert(B==128 && Mode==ScaleMode::FP32_EXACT);
        peak=fmaxf(peak,__shfl_xor_sync(~0u,peak,1));
        constexpr double fac=11.31370849898476039;
        code=__nv_fp8_e4m3(fmaxf(float(double(peak)*(fac*gs.inv6)),1e-6f)).__x;
        double eff;
        auto c=endpoints<B,UseBook>(code,tab,gs,eff);
        bits=nv4_word(a,c)|(nv4_word(b,c)<<16);
        if(!(threadIdx.x&1)) scales[p/2]=code;
    }
    dst[p]=bits;
}

template<class T,int B,ScaleMode Mode,int P>
__global__ __launch_bounds__(128) void vector_flat(const uint4* src,unsigned* dst,uint8_t* scales,int64_t count,Global gs) {
    __shared__ ScaleBook<false> tab;
    unsigned mxbase=0;
    if constexpr (B==32) {
        // At the clamped exponents even the largest finite input has
        // |q| < 12. Otherwise |q| <= 8 directly by scale construction.
        // Thus the signed cell fits in seven bits. This one-line table
        // has just one 32-bit word per shared-memory bank.
        __shared__ __align__(128) uint8_t cells[128];
        cells[threadIdx.x]=mx_cell(int(threadIdx.x^64u)-64); __syncthreads();
        mxbase=unsigned(__cvta_generic_to_shared(cells));
    } else {init_book<B,false>(tab,gs); __syncthreads();}
    int64_t start=int64_t(blockIdx.x)*(128*P)+threadIdx.x;
    #pragma unroll
    for(int i=0;i<P;i++) if(start+i*128<count)
        vector_compute<T,B,Mode,B==128>(src,dst,scales,start+i*128,gs,&tab,mxbase);
}

// A physical H16 spans two adjacent uint4 packets. Split each 16-wide
// contraction in K on lane bit 1: it now holds two independent H8s,
// rather than mixing the two quantization groups. The remaining radix-2
// is packet bit 2, i.e. the two A panels already in this lane's registers.
template<class T>
__device__ __forceinline__ void vector_h16(uint4 z,float4& a,float4& b) {
    int g=(threadIdx.x%32)/4,t=threadIdx.x%4;
    constexpr unsigned one = std::is_same_v<T, __half> ? 0x2c002c00u : 0x3d803d80u;
    bool in_tile=((g^(2*t))&4)==0;
    unsigned h=one^((g&1)<<31)^((g&(2*t)&2)?0x80008000u:0u);
    unsigned L=in_tile?h:0u,H=in_tile?(h^0x80008000u):0u;
    auto lo=right_mma<T>(make_uint2(z.x,z.y),make_uint2(z.z,z.w),L,L);
    auto hi=right_mma<T>(make_uint2(z.x,z.y),make_uint2(z.z,z.w),L,H);
    a=make_float4(lo.x+lo.z,lo.y+lo.w,hi.x+hi.z,hi.y+hi.w);
    b=make_float4(lo.x-lo.z,lo.y-lo.w,hi.x-hi.z,hi.y-hi.w);
}

// Index a *common* decoder for both candidate scales. In units of a
// quarter of the scale, the seven transitions are integers. Each integer
// gets two slots: the exact point and the open interval to its right.
// Encode the FP64 reconstruction coefficient's high word and rank in one
// table entry (the low word of every coefficient is zero).
struct QuarterBook { double2 scales[128]; unsigned digit[44]; };
__device__ __forceinline__ void init_quarters(QuarterBook& t,Global gs) {
    int i=threadIdx.x;
    double s=effective<16>(min(i,126),gs);
    t.scales[i]=make_double2(4./s,-s);
    if (i<44) {
        unsigned r=(i>2)+(i>=6)+(i>10)+(i>=14)+(i>20)+(i>=28)+(i>40);
        double l=.5*double((0xc8643210u>>(4*r))&15);
        t.digit[i]=unsigned(__double2hiint(l))|r;
    }
}

// At a midpoint n, n*s has <= 33 significant bits (FP32 global scale,
// E4M3 coefficient, small integer n). Nearby binary32 values of a thus
// differ from the midpoint in 4*a/s by at least 2^-28: write s as an
// integer <2^28 times a power of two. The bias rounds to a 2^-32 grid,
// absorbing reciprocal error at equality while preserving each side.
// For the 1e-12 floor the closest binary32 is >3e-9 away in these units.
__device__ __forceinline__ unsigned quarter_digit(const QuarterBook& t,double a,double rcp) {
    double u=__fma_rn(a,rcp,0x1p20);
    constexpr int bias=0x41300000;
    int cell=min(__double2hiint(u),bias+21)-bias;
    return t.digit[2*cell+(__double2loint(u)!=0)];
}

template<class T,ScaleMode Mode,int P>
__global__ __launch_bounds__(128) void vector_4o6(const uint4* src,unsigned* dst,uint8_t* scales,int64_t count,Global gs) {
    static_assert(Mode==ScaleMode::NVFP4_FOUR_OVER_SIX_MAE || Mode==ScaleMode::NVFP4_FOUR_OVER_SIX_MSE);
    __shared__ QuarterBook tab;
    init_quarters(tab,gs);
    __syncthreads();
    int64_t start=int64_t(blockIdx.x)*(128*P)+threadIdx.x;
    #pragma unroll 1
    for(int i=0;i<P;i++) {
        int64_t p=start+i*128;
        if(p>=count) return;
        float4 a,b; vector_h16<T>(src[p],a,b);
        float peak=fmaxf(peak4(a),peak4(b));
        peak=fmaxf(peak,__shfl_xor_sync(~0u,peak,1));
        float f6=fmaxf(float(double(peak)*(4.*gs.inv6)),1e-6f),f4=fmaxf(float(double(peak)*(4.*gs.inv4)),1e-6f);
        uint16_t pair;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0,%1,%2;" : "=h"(pair) : "f"(f4),"f"(f6));
        unsigned c6=pair&255,c4=pair>>8;
        double2 s6=tab.scales[c6],s4=tab.scales[c4];
        float x[]={a.x,a.y,a.z,a.w,b.x,b.y,b.z,b.w};
        unsigned w6=0,w4=0,signs=0;
        double e6=0.,e4=0.;
        #pragma unroll
        for(int j=0;j<8;j++) {
            float h=fabsf(x[j]);
            signs|=unsigned(x[j]<0.f)<<(4*j+3);
            double v=double(h);
            unsigned k6=quarter_digit(tab,v,s6.x),k4=quarter_digit(tab,v,s4.x);
            w6|=(k6&7u)<<(4*j);w4|=(k4&7u)<<(4*j);
            double d6=fma(s6.y,__hiloint2double(k6&~7u,0),v);
            double d4=fma(s4.y,__hiloint2double(k4&~7u,0),v);
            if constexpr (Mode==ScaleMode::NVFP4_FOUR_OVER_SIX_MAE) {e6+=fabs(d6);e4+=fabs(d4);}
            else {e6=fma(d6,d6,e6);e4=fma(d4,d4,e4);}
        }
        e6+=__shfl_xor_sync(~0u,e6,1);e4+=__shfl_xor_sync(~0u,e4,1);
        bool pick4=e4<e6;
        dst[p]=(pick4?w4:w6)|signs;
        if(!(threadIdx.x&1)) scales[p/2]=pick4?c4:c6;
    }
}
