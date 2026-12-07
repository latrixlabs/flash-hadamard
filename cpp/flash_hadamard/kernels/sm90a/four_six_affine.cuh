// A nonzero E4M3 scale is m * 2^(e-10), including subnormals if
// e=max(1,field). With a dyadic global scale all midpoint and level
// coordinates of *both* candidates are integers in one power-of-two unit.
// On each resulting interval the MAE difference is just A*u+B, with
// A in {-2,0,2} and B a small signed integer. Look up the digits AND
// this local error function at once; no dequantization of either digit.
namespace joint46 {
constexpr int NC=769; // integer or open-right half-cell, up to u=384
constexpr int level(int m,int q) {return (2*m)*int((0xc8643210u>>(q*4))&15);}
constexpr int digit(int m,int k) {
    return (k>2*m)+(k>=6*m)+(k>10*m)+(k>=14*m)+(k>20*m)+(k>=28*m)+(k>40*m);
}
// Compile just one slice per small interval of significands. Normalizing
// the coordinates to the exponent of b6 makes the tables exponent-free.
struct Slice {
    unsigned v[10][NC];
    constexpr Slice(int M):v{} {
        for(int j=0;j<10;j++) for(int k=0;k<NC;k++) {
            int m4=M+j, r6=digit(M,k), r4=digit(m4,k);
            int l6=level(M,r6),l4=level(m4,r4);
            int s4=k>=2*l4?1:-1,s6=k>=2*l6?1:-1;
            int b=s6*l6-s4*l4,a=s4-s6;
            // A small integer B has >= 12 unused low bits in binary32.
            v[j][k]=std::bit_cast<unsigned>(float(b)) | (unsigned(a!=0)<<8) | (unsigned(a<0)<<9) | (r4<<4) | r6;
        }
    }
};
// One separately evaluated constexpr initializer for each m6. The
// device object is read-only data (no runtime setup or mutable cache).
template<int M> static constexpr Slice slice{M};
static __device__ const Slice functions[16]={slice<0>,slice<1>,slice<2>,slice<3>,slice<4>,slice<5>,slice<6>,slice<7>,slice<8>,slice<9>,slice<10>,slice<11>,slice<12>,slice<13>,slice<14>,slice<15>};

template<ScaleMode Mode>
__device__ __forceinline__ Choice precise(const float (&x)[8],unsigned c6,unsigned c4,Global gs) {
    double s6=effective<16>(c6,gs),s4=effective<16>(c4,gs);
    auto b6=bounds(s6),b4=bounds(s4);
    double e6=0.,e4=0.; unsigned w6=0,w4=0;
    #pragma unroll 1
    for(int j=0;j<8;j++) {
        float v=fabsf(x[j]); unsigned sign=unsigned(x[j]<0.f)<<3;
        unsigned r6=rank(v,b6),r4=rank(v,b4);
        w6|=(r6|sign)<<(4*j); w4|=(r4|sign)<<(4*j);
        double d6=fma(-.5*s6,double((0xc8643210u>>(4*r6))&15u),double(v));
        double d4=fma(-.5*s4,double((0xc8643210u>>(4*r4))&15u),double(v));
        if constexpr(Mode==ScaleMode::NVFP4_FOUR_OVER_SIX_MAE) { e6+=fabs(d6);e4+=fabs(d4); }
        else { e6=fma(d6,d6,e6); e4=fma(d4,d4,e4); }
    }
    unsigned mask=3u<<(threadIdx.x&30);
    e6+=__shfl_xor_sync(mask,e6,1); e4+=__shfl_xor_sync(mask,e4,1);
    return (e4<e6)?Choice{w4,c4}:Choice{w6,c6};
}

template<class T,ScaleMode Mode,int P>
__global__ __launch_bounds__(128) void packets(const uint4* src,unsigned* dst,uint8_t* scales,int64_t count,int gexp,Global gs) {
    int64_t base=int64_t(blockIdx.x)*128*P+threadIdx.x;
    float invg=__uint_as_float(unsigned(127-gexp)<<23);
    constexpr bool mae=Mode==ScaleMode::NVFP4_FOUR_OVER_SIX_MAE;
    #pragma unroll 1
    for(int i=0;i<P;i++) {
        int64_t p=base+i*128;
        if(p>=count) return;
        float4 a,b; vector_h16<T>(src[p],a,b);
        float peak=fmaxf(peak4(a),peak4(b));
        peak=fmaxf(peak,__shfl_xor_sync(~0u,peak,1));
        float f4=fminf(peak*invg,1024.f),f6=f4*(2.f/3.f);
        f6=fmaf(fmaf(-1.5f,f6,f4),2.f/3.f,f6);
        unsigned short pair;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0,%1,%2;" : "=h"(pair):"f"(fmaxf(f4,1e-6f)),"f"(fmaxf(f6,1e-6f)));
        unsigned c6=pair&255,c4=pair>>8;
        int e6=max(1,int(c6/8)),e4=max(1,int(c4/8));
        int m6=int(c6)-8*(e6-1),m4=(int(c4)-8*(e4-1))<<(e4-e6);
        float iu=__uint_as_float(unsigned(127+14-e6-gexp)<<23);
        float x[8]={a.x,a.y,a.z,a.w,b.x,b.y,b.z,b.w};
        unsigned w6=0,w4=0,sign=0; float sum=0.f; int fixed=0;
        Choice out;
        if(c6) {
            const unsigned* table=functions[m6].v[m4-m6];
            // A nonzero slope requires u>=m6, so 2*u is a multiple
            // of 2^(ilogb(m6)-22). On these intervals 2*u and L6+L4
            // are within a factor of two: the subtracted F32s give an
            // exact difference. Each distortion is <= max(12,4*m4)
            // in lattice units, so 16 differences fit a signed word.
            float fix=__uint_as_float(unsigned(127+22-31+__clz(m6))<<23);
            #pragma unroll
            for(int j=0;j<8;j++) {
                float u=fminf(fabsf(x[j])*iu,384.f);
                int idx=__float2int_rd(u)+__float2int_ru(u);
                unsigned f=table[idx],r6=f&7u,r4=(f>>4)&7u;
                w6|=r6<<(4*j);w4|=r4<<(4*j);sign|=unsigned(x[j]<0.f)<<(4*j+3);
                if constexpr(mae) {
                    float slope=__uint_as_float((f&0x300u)<<22),bias=__uint_as_float(f&0xfffffc00u);
                    fixed+=__float2int_rn(fix*fmaf(slope,u,bias));
                } else {
                    int l4=(2*m4)*int((0xc8643210u>>(4*r4))&15u);
                    int l6=(2*m6)*int((0xc8643210u>>(4*r6))&15u);
                    sum=fmaf(float(l6-l4),fmaf(2.f,u,-float(l6+l4)),sum);
                }
            }
            bool choose;
            if constexpr(mae) {fixed+=__shfl_xor_sync(3u<<(threadIdx.x&30),fixed,1); choose=fixed<0;}
            else {sum+=__shfl_xor_sync(3u<<(threadIdx.x&30),sum,1); choose=sum<0.f;}
            out=choose?Choice{w4|sign,c4}:Choice{w6|sign,c6};
        }
        // Zero codes use the effective scale floor. A very close squared-
        // error difference can cancel beyond binary32 precision.
        if(!c6 || (!mae && c4!=c6 && fabsf(sum)<2.f)) out=precise<Mode>(x,c6,c4,gs);
        dst[p]=out.bits;
        if(!(threadIdx.x&1)) scales[p/2]=out.scale;
    }
}
} // namespace joint46
