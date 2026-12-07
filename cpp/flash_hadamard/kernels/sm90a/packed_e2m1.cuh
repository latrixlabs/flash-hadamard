#pragma once

#include "group_quant.cuh"

namespace fhad::sm90a {

__device__ __forceinline__ unsigned bf_splat(float x) {
    unsigned i=__float_as_uint(x); return __byte_perm(i,i,0x3232);
}

// Compress only *after* the float transform and absmax. At a nonzero
// stored scale, each E2M1 midpoint times the scale and the dyadic normalization is a dyadic
// with at most 7 significant bits (4 for E4M3 times at most 3 for the
// midpoint). Its BF16 LSB is zero. Jamming rather than rounding to nearest
// thus preserves equality and both strict and inclusive comparisons.
__device__ __forceinline__ unsigned jam_bf_pair(float a,float b) {
    unsigned x=__float_as_uint(a),y=__float_as_uint(b);
    return __byte_perm(x,y,0x7632)|__vminu2(__byte_perm(x,y,0x5410),0x10001u);
}

// From 126 up to 128 BF16 has spacing 1/2, then spacing 1: a single
// rounded FMA generates consecutive keys 0x42fc through 0x4302 at
// q={0,.5,1,1.5,2,3,4}. The second affine piece supplies the 4->6
// bin. Both bases have even LSB; RNE commutes with the minimum.
template<bool NV>
__device__ __forceinline__ unsigned affine_octet(const unsigned (&keys)[4],float inv) {
    unsigned c1=bf_splat(NV ? 1.f : inv),c2=bf_splat(NV ? .5f : .5f*inv);
    unsigned rhi=0,rlo=0;
    if constexpr (NV) {
        asm("cvt.rn.bf16x2.f32 %0,%1,%1;" : "=r"(rhi) : "f"(inv));
        float delta=inv-__uint_as_float(rhi&0xffff0000u);
        asm("cvt.rn.bf16x2.f32 %0,%1,%1;" : "=r"(rlo) : "f"(delta));
    }
    unsigned word=0;
    #pragma unroll
    for (int i=0;i<4;i++) {
        unsigned h=keys[i],a=h&0x7fff7fff;
        if constexpr (NV) {
            // Adjacent BF16 inputs at a midpoint are at least 8/15 of a
            // BF16 quotient ulp away (the largest scale mantissa is 15/8).
            // Split its reciprocal and multiply the residual first. The
            // relative error before the final FMA rounds is < 3 * 2^-16,
            // less than the 1/30-ulp margin. Exact ties round back to the
            // midpoint, and distinct inputs stay on the correct side.
            unsigned tail;
            asm("mul.rn.bf16x2 %0,%1,%2;" : "=r"(tail) : "r"(a),"r"(rlo));
            asm("fma.rn.bf16x2 %0,%1,%2,%3;" : "=r"(a) : "r"(a),"r"(rhi),"r"(tail));
        }
        unsigned u,z,sgn;
        asm("fma.rn.bf16x2 %0,%1,%2,%3;" : "=r"(u) : "r"(a),"r"(c1),"r"(0x42fc42fcu));
        asm("fma.rn.bf16x2 %0,%1,%2,%3;" : "=r"(z) : "r"(a),"r"(c2),"r"(0x43004300u));
        unsigned m=__vminu2(u,z);
        // NV can exceed the last bin when the group scale saturates.
        if constexpr (NV) m=__vminu2(m,0x43034303u);
        asm("set.lt.u32.bf16x2 %0,%1,%2;" : "=r"(sgn) : "r"(h),"r"(0u));
        word|=((m&0x70007)|(sgn&0x80008))<<(4*i);
    }
    return word^0x44444444u;  // subtract the rank base modulo 8 in each nibble
}

// The E4M3 zero code alone has a non-dyadic denominator; don't narrow
// its inputs. All seven comparisons are relative to the effective floor.
template<int Den>
__device__ __forceinline__ unsigned nv_zero_octet(const float (&x)[8]) {
    unsigned word=0;
    #pragma unroll
    for (int i=0;i<8;++i) word|=unsigned(e2m1(double(x[i])/(double(Den)*1e-12)))<<(4*i);
    return word;
}

template<QuantMode Mode,int Den=64>
__device__ __forceinline__ void write_folded_fp4(uint4* out,uint8_t* scales,int idx,const float (&x)[4][8]) {
    constexpr bool NV=Mode==QuantMode::NVFP4;
    constexpr int P=NV?2:4;
    unsigned words[4],codes[4/P];
    #pragma unroll
    for(int g=0;g<4/P;g++) {
        // Scale transitions survive the same ordering compression. For MX
        // the boundary is (6*Den)*2^e; for NV it is (6*Den) times an E4M3 midpoint
        // (at most 5+2=7 significant bits). Compute two absmax streams
        // at once and merge them only at the end of the group.
        unsigned keys[P][4],tops=0;
        #pragma unroll
        for(int j=0;j<P;j++) {
            #pragma unroll
            for(int i=0;i<4;i++) {
                unsigned h=jam_bf_pair(x[g*P+j][i],x[g*P+j][i+4]);
                keys[j][i]=h;
                tops=__vmaxu2(tops,h&0x7fff7fffu);
            }
        }
        float peak=__uint_as_float(max(tops>>16,tops&0xffffu)<<16),inv;
        unsigned code;
        if constexpr(NV) {
            __nv_fp8_e4m3 s(fmaxf(float(double(peak)*(1./(6.*Den))),1e-6f));
            code=s.__x;
            float unit=float(Den)*float(s);
            asm("rcp.approx.ftz.f32 %0,%1;" : "=f"(inv) : "f"(unit));
        } else {
            code=mx_biased_exponent(peak*(1.f/Den));
            inv=code ? (code==254 ? 0x1p-127f : __uint_as_float((254u-code)<<23))*(1.f/Den) : 1.f;
        }
        codes[g]=code;
        #pragma unroll
        for(int j=0;j<P;j++) {
            int p=g*P+j;
            if constexpr(NV) words[p]=code ? affine_octet<true>(keys[j],inv) : nv_zero_octet<Den>(x[p]);
            else words[p]=code ? affine_octet<false>(keys[j],inv) : 0;
        }
    }
    if constexpr(NV) reinterpret_cast<uint16_t*>(scales)[idx]=codes[0]|(codes[1]<<8);
    else scales[idx]=codes[0];
    out[idx]=make_uint4(words[0],words[1],words[2],words[3]);
}

} // namespace fhad::sm90a
