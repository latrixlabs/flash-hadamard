#pragma once

#include "flash_hadamard/api.h"
#include <cuda_fp8.h>

namespace fhad::sm90a {

// The two FP4 formats share the value alphabet, not the scale encoding.
// Hopper has native E4M3 conversion; E2M1 is encoded explicitly. At each
// midpoint choose the magnitude index whose low bit is zero (RNE).
__device__ inline int e2m1(double x) {
    double a = fabs(x);
    int mag = (a > 0.25) + (a >= 0.75) + (a > 1.25) + (a >= 1.75) +
              (a > 2.5) + (a >= 3.5) + (a > 5.0);
    return (x < 0.0 ? 8 : 0) | mag;
}

template <QuantMode Mode>
struct GroupCodec;

template <>
struct GroupCodec<QuantMode::FP8_E4M3> {
    using Scale = float;
    __device__ static Scale scale(double peak) { return float(fmax(peak / 448.0, 1e-12)); }
    __device__ static __nv_fp8_e4m3 encode(double h, Scale s) {
        // The CUDA constructor uses saturating RNE (finite range [-448,448]).
        return __nv_fp8_e4m3(float(h / s));
    }
};

template <>
struct GroupCodec<QuantMode::MXFP4> {
    using Scale = uint8_t;
    static constexpr int kGroup = 32;
    __device__ static Scale scale(double peak) {
        if (peak == 0.0) return 0;
        // 6 = 0.75 * 2^3. Comparing binary fractions computes
        // ceil(log2(peak/6)) without rounding close peaks across a boundary.
        int e;
        double fraction = frexp(peak, &e);
        return uint8_t(127 + max(-126, min(127, e - 3 + (fraction > 0.75))));
    }
    __device__ static int encode(double h, Scale s) {
        // For nonzero s its bits are exactly the biased exponent of the
        // corresponding power of two in IEEE single precision.
        return s == 0 ? 0 : e2m1(h / __uint_as_float(uint32_t(s) << 23));
    }
};

template <>
struct GroupCodec<QuantMode::NVFP4> {
    using Scale = __nv_fp8_e4m3;
    static constexpr int kGroup = 16;
    __device__ static Scale scale(double peak) { return Scale(float(fmax(peak / 6.0, 1e-6))); }
    __device__ static int encode(double h, Scale s) {
        // Normalize by the *stored* scale, including when E4M3 rounded to zero.
        return e2m1(h / fmax(double(float(s)), 1e-12));
    }
};

// width divides 32; XOR exchanges never leave their aligned subgroup.
__device__ inline double subgroup_max(double a, int width) {
    for (int step = width / 2; step; step /= 2)
        a = fmax(a, __shfl_xor_sync(0xffffffff, a, step));
    return a;
}

// One lane per element; one subgroup elects the scale for the entire group.
// All lanes participate even when n < 32. Packed bytes have one writer each.
template <QuantMode Mode>
__device__ void store_narrow_groups(const FusedHadamardDesc& d, int64_t row, int start,
                                    const double* tile, int n) {
    using Codec = GroupCodec<Mode>;
    int group;
    if constexpr (Mode == QuantMode::FP8_E4M3) group = d.group_size;
    else group = Codec::kGroup;
    auto* scales = static_cast<typename Codec::Scale*>(d.scales_ptr) + row * (d.dim / group);
    const int64_t out_base = row * d.out_row_stride;
    for (int i = threadIdx.x; i < ((n + 31) & ~31); i += blockDim.x) {
        const int col = start + i;
        double h = i < n ? tile[i] * d.scale : 0.0;
        auto s = Codec::scale(subgroup_max(fabs(h), group));
        if (i < n && (col & (group - 1)) == 0) scales[col / group] = s;
        auto q = Codec::encode(h, s);
        if constexpr (Mode == QuantMode::FP8_E4M3) {
            if (i < n) static_cast<__nv_fp8_e4m3*>(d.out_ptr)[out_base + col] = q;
        } else {
            int other = __shfl_xor_sync(0xffffffff, q, 1);
            if (i < n && (i & 1) == 0)
                static_cast<uint8_t*>(d.out_ptr)[out_base + col / 2] = uint8_t(q | (other << 4));
        }
    }
}

// Register-packet epilogues. Each lane owns eight adjacent outputs, so
// Four packets now make one contiguous lane-owned FP4 output vector.
__device__ __forceinline__ float packet_amax(const float (&h)[8]) {
    float peak=0.f;
    #pragma unroll
    for (int j=0;j<8;++j) peak=fmaxf(peak,fabsf(h[j]));
    return peak;
}

__device__ __forceinline__ unsigned mx_biased_exponent(float peak) {
    unsigned bits=__float_as_uint(peak);
    // 6 = 1.5 * 2^2, so ceil(log2(peak/6)) just needs a test
    // against the exact mantissa of 1.5. Clamp to normal scales.
    int e=int(bits>>23)-2+((bits&0x7fffff)>0x400000);
    return bits ? unsigned(min(254,max(1,e))) : 0;
}

// The piecewise-linear magnitude -> code coordinate for E2M1 is
// min(2*z, z+2, z/2+4, 7), z=abs(h/scale). Nearest-even commutes
// with min. Fusing the 2^23 bias into EACH affine piece puts the
// rounded integer in the low mantissa bits (no pre-round at a tie).
template<QuantMode Mode>
__device__ __forceinline__ unsigned affine_nibble(float h,float sc,float inv) {
    constexpr float M=0x1p23f;
    float a=fabsf(h);
    if constexpr (Mode==QuantMode::NVFP4) {
        // sc is a rounded E4M3, not generally a power of two. Correct
        // the reciprocal product before code selection at exact ties.
        float u=a*inv;
        a=fminf(fmaf(fmaf(-u,sc,a),inv,u),6.f);
        inv=1.f;
    }
    float m0=fmaf(a,2.f*inv,M);
    float m1=fmaf(a,inv,M+2.f);
    float m2=fmaf(a,.5f*inv,M+4.f);
    unsigned mag=__float_as_uint(fminf(m2,fminf(m0,m1)))&7u;
    return (h<0.f ? 8u : 0u) | mag;
}

// The consumer owns either one full MX group or two full NV groups.
// Reuse each scale across the lane's packets without any lane exchange.
template<QuantMode Mode>
__device__ __forceinline__ void write_fp4_group32(uint4* out,uint8_t* scales,int idx,
                                                  const float (&v)[4][8]) {
    constexpr int P=GroupCodec<Mode>::kGroup/8;
    unsigned words[4], codes[4/P];
    #pragma unroll
    for (int group=0;group<4/P;++group) {
        float peak=0.f;
        #pragma unroll
        for (int j=0;j<P;++j) peak=fmaxf(peak,packet_amax(v[group*P+j]));
        unsigned code;
        float sc=1.f,inv;
        if constexpr (Mode==QuantMode::MXFP4) {
            code=mx_biased_exponent(peak);
            inv=code ? (code==254 ? 0x1p-127f : __uint_as_float((254u-code)<<23)) : 1.f;
        } else {
            __nv_fp8_e4m3 s(fmaxf(float(double(peak)*(1.0/6.0)),1e-6f));
            code=s.__x;
            sc=fmaxf(float(s),1e-12f);
            inv=__frcp_rn(sc);
        }
        codes[group]=code;
        #pragma unroll
        for (int j=0;j<P;++j) {
            int packet=group*P+j;
            unsigned packed=0;
            #pragma unroll
            for (int i=0;i<8;++i) packed |= affine_nibble<Mode>(v[packet][i],sc,inv)<<(4*i);
            words[packet]=packed;
        }
    }
    if constexpr (Mode==QuantMode::MXFP4) scales[idx]=uint8_t(codes[0]);
    else reinterpret_cast<uint16_t*>(scales)[idx]=uint16_t(codes[0]|(codes[1]<<8));
    out[idx]=make_uint4(words[0],words[1],words[2],words[3]);
}

__device__ __forceinline__ unsigned short fp8_pair(float a,float b) {
    unsigned short d;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0,%2,%1;" : "=h"(d) : "f"(a),"f"(b));
    return d;
}

__device__ __forceinline__ void write_fp8_packet(uint2* out,int col8,const float (&h)[8],float sc,float inv) {
    float q[8];
    #pragma unroll
    for (int i=0;i<8;++i) {
        // Refine the quotient before rounding to E4M3, including near ties.
        float u=h[i]*inv;
        q[i]=fmaf(fmaf(-u,sc,h[i]),inv,u);
    }
    out[col8]=make_uint2(unsigned(fp8_pair(q[0],q[1]))|(unsigned(fp8_pair(q[2],q[3]))<<16),
                         unsigned(fp8_pair(q[4],q[5]))|(unsigned(fp8_pair(q[6],q[7]))<<16));
}

} // namespace fhad::sm90a
