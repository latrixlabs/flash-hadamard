#pragma once

#include "launch_utils.cuh"
#include "octet_mma.cuh"
#include <type_traits>
#include <bit>
#include <cuda_fp8.h>

namespace fhad::sm90a::block_fp4 {

// Every four adjacent lanes collaborate on two neighbouring H16 blocks.
// Treat x as the native A operand: lane (g,t) holds four adjacent columns
// from each of two rows. The bit order in k is (i0,t0,t1,i1); use the
// same permutation for the columns of the Walsh B operand. Thus C's first
// panel is columns 4*t+{0,1}, the second 4*t+{2,3}. No transpose needed.
template<class T>
__device__ __forceinline__ float4 right_mma(uint2 a,uint2 b,unsigned h0,unsigned h1) {
    float4 v;
    if constexpr (std::is_same_v<T,__half>)
        asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
            : "=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w) : "r"(a.x),"r"(b.x),"r"(a.y),"r"(b.y),"r"(h0),"r"(h1),"f"(0.f));
    else
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
            : "=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w) : "r"(a.x),"r"(b.x),"r"(a.y),"r"(b.y),"r"(h0),"r"(h1),"f"(0.f));
    return v;
}

template<class T,int B>
__device__ __forceinline__ void walsh_pair(uint2 a,uint2 b,float4& x,float4& y) {
    int g=(threadIdx.x&31)/4,t=threadIdx.x%4;
    // Use 1/B so the intermediate never needs more range than the input.
    constexpr unsigned one=std::is_same_v<T,__half> ? (B==16 ? 0x2c00u : B==32 ? 0x2800u : 0x2000u) : (B==16 ? 0x3d80u : B==32 ? 0x3d00u : 0x3c00u);
    unsigned h=one*0x10001u ^ ((__popc(g&(2*t))&1)*0x80008000u) ^ ((g&1)<<31);
    auto lo=right_mma<T>(a,b,h,h), hi=right_mma<T>(a,b,h,h^0x80008000u);
    if constexpr (B>=32) {
        x=make_float4(lo.x+lo.z,lo.y+lo.w,hi.x+hi.z,hi.y+hi.w);
        y=make_float4(lo.x-lo.z,lo.y-lo.w,hi.x-hi.z,hi.y-hi.w);
    } else {
        x=make_float4(lo.x,lo.y,hi.x,hi.y); y=make_float4(lo.z,lo.w,hi.z,hi.w);
    }
}

__device__ __forceinline__ float peak4(float4 v) {
    return fmaxf(fmaxf(fabsf(v.x),fabsf(v.y)),fmaxf(fabsf(v.z),fabsf(v.w)));
}
__device__ __forceinline__ float across4(float a) {
    a=fmaxf(a,__shfl_xor_sync(~0u,a,1)); return fmaxf(a,__shfl_xor_sync(~0u,a,2));
}
// Work in coordinates a=|H32/32|/scale.  For each of the seven E2M1
// midpoints m, m/sqrt(32) and m/C are bracketed by the same two binary32
// numbers, where C is the nearest binary32 to sqrt(32). Thus using C
// preserves the integer rounding decisions provided there is *no separate
// rounding of a*C*. Fold it into the RNE of each affine rank coordinate.
__device__ __forceinline__ unsigned mx_nibble(float x,float inv) {
    constexpr float C=0x1.6a09e6p+2f,M=0x1p23f;
    float a=fabsf(x)*inv;
    float m0=fmaf(a,2.f*C,M),m1=fmaf(a,C,M+2.f),m2=fmaf(a,.5f*C,M+4.f);
    unsigned mag=__float_as_uint(fminf(M+7.f,fminf(m0,fminf(m1,m2))))&7u;
    return (unsigned(x<0.f)<<3)|mag;
}
__device__ __forceinline__ unsigned mx_word(float4 x,float inv) {
    return mx_nibble(x.x,inv)|(mx_nibble(x.y,inv)<<4)|(mx_nibble(x.z,inv)<<8)|(mx_nibble(x.w,inv)<<12);
}

template<bool OCP>
__device__ __forceinline__ unsigned mx_code(float p) {
    // For p=mantissa*2^E, the scale exponent is E or E+1. The transition
    // is at sqrt(2) for floor(log2(p*sqrt(32)))-2 and at 6/sqrt(32)
    // for ceil(log2(p*sqrt(32)/6)).
    unsigned bits=__float_as_uint(p);
    constexpr double threshold=OCP ? 1.4142135623730950488 : 1.0606601717798212866;
    unsigned cut=__float_as_uint(__double2float_rd(threshold))&0x7fffffu;
    int e=int(bits>>23)+int((bits&0x7fffffu)>cut);
    return bits ? unsigned(min(254,max(1,e))) : 0;
}

struct Global { double g,inv6,inv4; };
struct Choice { unsigned bits,scale; };

// h is itself a float times a common normalizing factor. Compare the
// unscaled float against *directedly rounded* midpoints. For > the bound
// can be rounded down and for >= it can be rounded up, with exactly the
// same result as a binary64 comparison. Each bound is shared by four
// different decisions in this lane.
struct Bounds { float a,b,c,d,e,f,g; };
__device__ __forceinline__ Bounds bounds(double sc) {
    return {__double2float_rd(sc*.25),__double2float_ru(sc*.75),__double2float_rd(sc*1.25),__double2float_ru(sc*1.75),
            __double2float_rd(sc*2.5),__double2float_ru(sc*3.5),__double2float_rd(sc*5.)};
}
__device__ __forceinline__ unsigned rank(float a,Bounds z) {
    bool hi=a>=z.d,pair=a>=(hi?z.f:z.b);
    return 4*unsigned(hi)+2*unsigned(pair)+unsigned(a>(hi?(pair?z.g:z.e):(pair?z.c:z.a)));
}

// The scale code is common to a 4-lane group. A vector load of the four
// exceptional/basis cutoffs suffices to classify any transformed sample.
// Row-major levels keep the post-rank address calculation on the short
// dependent path to one scaled index.
struct ScaleCuts { int4 cuts[128]; };
template<bool Error> struct ScaleBook : ScaleCuts {};
template<> struct ScaleBook<true> : ScaleCuts { double level[128][8]; };
template<int B>
__device__ __forceinline__ double effective(unsigned code,Global gs) {
    constexpr double fac=B==16 ? 4. : 11.31370849898476039;
    __nv_fp8_e4m3 s; s.__x=code;
    return fmax(double(float(s))*gs.g,1e-12)/fac;
}
template<int B,bool Error>
__device__ __forceinline__ void init_book(ScaleBook<Error>& tab,Global gs) {
    unsigned i=threadIdx.x;
    double eff=effective<B>(min(i,126u),gs);
    auto z=bounds(eff);
    tab.cuts[i]=make_int4(__float_as_int(z.a)+1,__float_as_int(z.b),__float_as_int(z.c)+1,__float_as_int(z.d));
    if constexpr (Error) {
        #pragma unroll
        for (int r=0;r<8;r++) tab.level[i][r]=.5*eff*double((0xc8643210u>>(4*r))&15u);
    }
}
template<int B,bool UseBook>
__device__ __forceinline__ auto endpoints(unsigned i,const ScaleCuts* tab,Global gs,double& eff) {
    if constexpr (UseBook) {
        return tab->cuts[i];
    } else {
        eff=effective<B>(i,gs);
        return bounds(eff);
    }
}

// For positive normal binary32 cutoffs, doubling advances exactly 2^23
// encodings. The high ranks count crossings of two such geometric series,
// starting at 1.25*s (exclusive) and 1.75*s (inclusive). Extending the
// series to negative powers can only *underestimate* the low ranks at
// .25*s and .75*s; the maximum with the two explicit comparisons is exact.
__device__ __forceinline__ unsigned rank(float a,int4 c) {
    int i=__float_as_int(a);
    int norm=4+((i-c.z)>>23)+((i-c.w)>>23);
    int low=int(i>=c.x)+int(i>=c.y);
    return min(7,max(norm,low));
}

template<int B,ScaleMode Mode,bool UseBook>
__device__ __forceinline__ Choice native_nv(float4 v,float peak,Global gs,const ScaleBook<Mode!=ScaleMode::FP32_EXACT>* tab) {
    constexpr double fac=B==16 ? 4. : 11.31370849898476039;
    constexpr bool cmp=Mode==ScaleMode::NVFP4_FOUR_OVER_SIX_MAE || Mode==ScaleMode::NVFP4_FOUR_OVER_SIX_MSE;
    unsigned code4=0,code6;
    float f6=fmaxf(float(double(peak)*(fac*gs.inv6)),1e-6f);
    if constexpr (cmp) {
        float f4=fmaxf(float(double(peak)*(fac*gs.inv4)),1e-6f);
        uint16_t pair;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0,%1,%2;" : "=h"(pair) : "f"(f4),"f"(f6));
        code6=pair&255; code4=pair>>8;
    } else code6=__nv_fp8_e4m3(f6).__x;
    double eff6,eff4=0.,e6=0.,e4=0.;
    auto s6=endpoints<B,UseBook>(code6,tab,gs,eff6);
    decltype(s6) s4;
    if constexpr (cmp) s4=endpoints<B,UseBook>(code4,tab,gs,eff4);
    unsigned p4=0,p6=0,signs=0;
    float x[4]={v.x,v.y,v.z,v.w};
    #pragma unroll
    for (int i=0;i<4;i++) {
        float a=fabsf(x[i]); signs|=unsigned(x[i]<0.f)<<(i*4+3);
        unsigned r6=rank(a,s6); p6|=r6<<(i*4);
        if constexpr (cmp) {
            unsigned r4=rank(a,s4); p4|=r4<<(i*4);
            // Nibble LUT contains twice each decoded magnitude.
            double d6,d4;
            if constexpr (UseBook) {
                d6=double(a)-tab->level[code6][r6];
                d4=double(a)-tab->level[code4][r4];
            } else {
                d6=fma(-(.5*eff6),double((0xc8643210u>>(4*r6))&15u),double(a));
                d4=fma(-(.5*eff4),double((0xc8643210u>>(4*r4))&15u),double(a));
            }
            if constexpr (Mode==ScaleMode::NVFP4_FOUR_OVER_SIX_MAE) { e6+=fabs(d6); e4+=fabs(d4); }
            else { e6=fma(d6,d6,e6); e4=fma(d4,d4,e4); }
        }
    }
    if constexpr (cmp) {
        #pragma unroll
        for (int s=2;s;s>>=1) {e4+=__shfl_xor_sync(~0u,e4,s); e6+=__shfl_xor_sync(~0u,e6,s);}
        if (e4<e6) return {p4|signs,code4};
    }
    return {p6|signs,code6};
}

__device__ __forceinline__ void high4(float4& a) {
    #pragma unroll
    for (int s=4;s<=8;s*=2) {
        float sign=(threadIdx.x&s)?-1.f:1.f;
        a.x=fmaf(a.x,sign,__shfl_xor_sync(~0u,a.x,s)); a.y=fmaf(a.y,sign,__shfl_xor_sync(~0u,a.y,s));
        a.z=fmaf(a.z,sign,__shfl_xor_sync(~0u,a.z,s)); a.w=fmaf(a.w,sign,__shfl_xor_sync(~0u,a.w,s));
    }
}

// One row slice per CTA, independent warp tiles. Using M as the slow grid
// axis keeps the large x/out streams contiguous without any cross-row tile.
template<class T,int B,ScaleMode Mode,bool UseBook>
__device__ __forceinline__ void packet_row(const RmsNormHadamardQuantDesc& d,Global gs,int64_t row,const ScaleBook<Mode!=ScaleMode::FP32_EXACT>* tab) {
    int lane=threadIdx.x%32;
    auto* src=reinterpret_cast<const uint2*>(static_cast<const T*>(d.x_ptr)+row*d.x_row_stride);
    auto* dst=reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(d.out_ptr)+row*d.out_row_stride);
    auto* scales=static_cast<uint8_t*>(d.scales_ptr)+row*d.scale_stride;
    int tile=int(blockIdx.x)*4+threadIdx.x/32;
    if (tile>=d.dim/256) return;
    int p=tile*64+(lane/4)*8+lane%4;
    float4 a,b; walsh_pair<T,B>(src[p],src[p+4],a,b);
    if constexpr (B==32) {
        float peak=across4(fmaxf(peak4(a),peak4(b)));
        unsigned code=mx_code<Mode==ScaleMode::UE8M0_POW2>(peak);
        float inv=code==254 ? 0x1p-127f : __uint_as_float((254-code)<<23);
        dst[p]=uint16_t(mx_word(a,inv)); dst[p+4]=uint16_t(mx_word(b,inv));
        if (!(lane&3)) scales[p>>3]=uint8_t(code);
    } else {
        if constexpr (B==128) { high4(a); high4(b); }
        auto u=native_nv<B,Mode,UseBook>(a,across4(peak4(a)),gs,tab);
        auto v=native_nv<B,Mode,UseBook>(b,across4(peak4(b)),gs,tab);
        dst[p]=uint16_t(u.bits); dst[p+4]=uint16_t(v.bits);
        if (!(lane&3)) reinterpret_cast<uint16_t*>(scales)[p>>3]=uint16_t(u.scale|(v.scale<<8));
    }
}

template<class T,int B,ScaleMode Mode>
__global__ __launch_bounds__(128) void block_packets(const __grid_constant__ RmsNormHadamardQuantDesc d,Global gs) {
    packet_row<T,B,Mode,false>(d,gs,blockIdx.y,nullptr);
}

template<class T,int B,ScaleMode Mode,int Rows>
__global__ __launch_bounds__(128) void nv_strips(const __grid_constant__ RmsNormHadamardQuantDesc d,Global gs) {
    __shared__ ScaleBook<Mode!=ScaleMode::FP32_EXACT> tab;
    init_book<B,Mode!=ScaleMode::FP32_EXACT>(tab,gs);
    __syncthreads();
    int first=int(blockIdx.y)*Rows,last=min(first+Rows,int(d.rows));
    #pragma unroll 1
    for (int row=first;row<last;row++)
        packet_row<T,B,Mode,true>(d,gs,row,&tab);
}

#include "block_vectors.cuh"
#include "four_six_affine.cuh"
#include "nv_octet.cuh"

template<class T,int B,ScaleMode Mode>
void issue(const RmsNormHadamardQuantDesc& d,cudaStream_t stream) {
    constexpr int span=1024;
    dim3 grid(int((d.dim+span-1)/span),int(d.rows));
    double g=std::max(double(d.global_scale),1e-12);
    Global gs={g,1./(6.*g),1./(4.*g)};
    if constexpr (B==32 || B==128 || Mode==ScaleMode::NVFP4_FOUR_OVER_SIX_MAE || Mode==ScaleMode::NVFP4_FOUR_OVER_SIX_MSE) {
        if(!((uintptr_t(d.x_ptr)&15)|(d.x_row_stride&7)|(uintptr_t(d.out_ptr)&3)|(d.out_row_stride&3))) {
            constexpr int P=B==16?8:4;
            int64_t packets=d.rows*(d.dim/8), ctas=(packets+128*P-1)/(128*P);
            if (d.rows>=256 && (B==32 || g<=1e35) && ctas<=INT_MAX && d.x_row_stride==d.dim &&
                d.out_row_stride==d.dim/2 && d.scale_stride==d.dim/(B==32?32:16)) {
                if constexpr(B==16) {
                    // Nonzero block scales use an exact power-of-two unit
                    // when the global is dyadic. Avoid the 1e-12 effective
                    // floor at the smallest nonzero scale in this dispatch.
                    int exp=0;
                    if(std::frexp(g,&exp)==0.5 && exp>=-23 && exp<=65)
                        joint46::packets<T,Mode,P><<<int(ctas),128,0,stream>>>(static_cast<const uint4*>(d.x_ptr),
                            static_cast<unsigned*>(d.out_ptr),static_cast<uint8_t*>(d.scales_ptr),packets,exp-1,gs);
                    else vector_4o6<T,Mode,P><<<int(ctas),128,0,stream>>>(static_cast<const uint4*>(d.x_ptr),
                        static_cast<unsigned*>(d.out_ptr),static_cast<uint8_t*>(d.scales_ptr),packets,gs);
                }
                else if constexpr(B==128) {
                    // Four octets per CTA step, four steps per scale book; permit
                    // a warp tail but never partially fill an MMA fragment.
                    if (!(packets%128) && !(uintptr_t(d.out_ptr)&7))
                        nv_octet::packets<T><<<int((ctas+3)/4),128,0,stream>>>(static_cast<const uint4*>(d.x_ptr),
                            static_cast<uint2*>(d.out_ptr),static_cast<uint8_t*>(d.scales_ptr),packets/128,gs);
                    else vector_flat<T,B,Mode,P><<<int(ctas),128,0,stream>>>(static_cast<const uint4*>(d.x_ptr),
                        static_cast<unsigned*>(d.out_ptr),static_cast<uint8_t*>(d.scales_ptr),packets,gs);
                }
                else vector_flat<T,B,Mode,P><<<int(ctas),128,0,stream>>>(static_cast<const uint4*>(d.x_ptr),
                    static_cast<unsigned*>(d.out_ptr),static_cast<uint8_t*>(d.scales_ptr),packets,gs);
                return;
            }
        }
    }
    if constexpr (B!=32) {
        // Keep every tabulated transition normal and finite after rounding.
        if (d.rows>=2048 && g<=1e35) {
            constexpr int R=8;
            grid.y=(grid.y+R-1)/R;
            nv_strips<T,B,Mode,R><<<grid,128,0,stream>>>(d,gs);
            return;
        }
    }
    block_packets<T,B,Mode><<<grid,128,0,stream>>>(d,gs);
}

template<class T>
bool try_launch(const RmsNormHadamardQuantDesc& d,cudaStream_t stream) {
    if (d.quant_mode!=QuantMode::MXFP4 && d.quant_mode!=QuantMode::NVFP4) return false;
    if (d.residual_ptr || d.norm_weight_ptr || d.signs_ptr || d.scale_layout!=ScaleLayout::ROW_MAJOR ||
        d.rows>65535 || d.dim>INT_MAX-1024 || (uintptr_t(d.x_ptr)&7) || (d.x_row_stride&3) ||
        (uintptr_t(d.out_ptr)&1) || (d.out_row_stride&1)) return false;
    if (d.quant_mode==QuantMode::MXFP4 && d.hadamard_block_size==32 && d.dim%256==0) {
        if (d.scale_mode==ScaleMode::UE8M0_POW2) issue<T,32,ScaleMode::UE8M0_POW2>(d,stream);
        else issue<T,32,ScaleMode::FP32_EXACT>(d,stream);
    } else if (d.quant_mode==QuantMode::NVFP4 && d.hadamard_block_size==16 && d.dim%256==0 && !(uintptr_t(d.scales_ptr)&1) && !(d.scale_stride&1)) {
        if (d.scale_mode==ScaleMode::NVFP4_FOUR_OVER_SIX_MAE) issue<T,16,ScaleMode::NVFP4_FOUR_OVER_SIX_MAE>(d,stream);
        else if (d.scale_mode==ScaleMode::NVFP4_FOUR_OVER_SIX_MSE) issue<T,16,ScaleMode::NVFP4_FOUR_OVER_SIX_MSE>(d,stream);
        else issue<T,16,ScaleMode::FP32_EXACT>(d,stream);
    } else if (d.quant_mode==QuantMode::NVFP4 && d.hadamard_block_size==128 && d.scale_mode==ScaleMode::FP32_EXACT) {
        if (d.dim%256==0 && !(uintptr_t(d.scales_ptr)&1) && !(d.scale_stride&1)) issue<T,128,ScaleMode::FP32_EXACT>(d,stream);
        else return false;
    } else return false;
    return true;
}

} // namespace fhad::sm90a::block_fp4
