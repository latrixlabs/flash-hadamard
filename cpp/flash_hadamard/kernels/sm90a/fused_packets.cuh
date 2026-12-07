#pragma once

#include "mma_slab.cuh"

namespace fhad::sm90a {

// A packet is 8 logically consecutive prologue values. Even for a gather
// the *indices*, gates and signs can be read in wide coalesced operations.
template<class T>
__device__ __forceinline__ unsigned gated_pair(unsigned x,unsigned gate) {
    float a,b,g,h;
    unpack_pair<T>(x,a,b); unpack_pair<T>(gate,g,h);
    a*=__fdividef(g,1.f+__expf(-g));
    b*=__fdividef(h,1.f+__expf(-h));
    return pack_rn<T>(a,b);
}

__device__ __forceinline__ unsigned gather_pair(const unsigned short* x,int i,int j) {
    return unsigned(x[i]) | (unsigned(x[j])<<16);
}

template<class T,bool Gate>
__device__ __forceinline__ uint4 prologue_packet(const uint4* x,const uint4* gate,const int8_t* signs,
                                                 const int32_t* perm,int col8) {
    uint4 p;
    if (perm) {
        const auto* idx=reinterpret_cast<const int4*>(perm)+2*col8;
        int4 a=idx[0], b=idx[1];
        const auto* raw=reinterpret_cast<const unsigned short*>(x);
        p=make_uint4(gather_pair(raw,a.x,a.y),gather_pair(raw,a.z,a.w),
                     gather_pair(raw,b.x,b.y),gather_pair(raw,b.z,b.w));
    } else p=x[col8];
    if constexpr (Gate) {
        uint4 g=gate[col8];
        p=make_uint4(gated_pair<T>(p.x,g.x),gated_pair<T>(p.y,g.y),
                     gated_pair<T>(p.z,g.z),gated_pair<T>(p.w,g.w));
    }
    if (signs) {
        uint2 s=reinterpret_cast<const uint2*>(signs)[col8];
        // Spread the sign of each int8 into the sign bit of one halfword.
        p.x^=__byte_perm(s.x,0u,0x1404)&0x80008000u;
        p.y^=__byte_perm(s.x,0u,0x3424)&0x80008000u;
        p.z^=__byte_perm(s.y,0u,0x1404)&0x80008000u;
        p.w^=__byte_perm(s.y,0u,0x3424)&0x80008000u;
    }
    return p;
}

template<class T,bool Gate,int N>
__global__ __launch_bounds__(128) void fused_native_warp(const __grid_constant__ FusedHadamardDesc d) {
    int64_t row=int64_t(blockIdx.x)*4+threadIdx.x/32;
    if (row>=d.rows) return;
    int lane=threadIdx.x&31;
    const auto* x=reinterpret_cast<const uint4*>(static_cast<const T*>(d.x_ptr)+row*d.x_row_stride);
    const uint4* g=nullptr;
    if constexpr (Gate) g=reinterpret_cast<const uint4*>(static_cast<const T*>(d.gate_ptr)+row*d.gate_row_stride);
    auto* y=reinterpret_cast<uint4*>(static_cast<T*>(d.out_ptr)+row*d.out_row_stride);
    auto h0=h_fragment<T,true,false>(lane), h1=h_fragment<T,false,false>(lane);
    float f[N/256][8];
    #pragma unroll
    for (int i=0;i<N/256;++i) {
        uint4 p=prologue_packet<T,Gate>(x,g,d.signs_ptr,d.perm_ptr,32*i+lane);
        warp_tile256<T>(p,h0,h1,f[i]);
    }
    register_wht(f);
    #pragma unroll
    for (int i=0;i<N/256;++i) y[32*i+lane]=pack_scaled<T>(f[i],d.scale*16.f);
}

// 4096 = 16 slabs of 256. Each of four producer warps combines a strip
// of 64 columns across *all* slabs. The four consumer warps each take
// four complete transformed slabs. Only one CTA barrier and no scalar
// shared-memory butterflies. All intermediate MMA dots accumulate in f32.
template<class T,bool Gate>
__global__ __launch_bounds__(128) void fused_native_slab(const __grid_constant__ FusedHadamardDesc d) {
    __shared__ uint4 stage[16*32];
    const int lane=threadIdx.x%32, strip=threadIdx.x/32, g=lane/4, t=lane%4;
    const int64_t row=blockIdx.x;
    const auto* x=reinterpret_cast<const uint4*>(static_cast<const T*>(d.x_ptr)+row*d.x_row_stride);
    const uint4* gate=nullptr;
    if constexpr (Gate) gate=reinterpret_cast<const uint4*>(static_cast<const T*>(d.gate_ptr)+row*d.gate_row_stride);
    int src=2*t*32+strip*8+g;
    uint4 a=prologue_packet<T,Gate>(x,gate,d.signs_ptr,d.perm_ptr,src);
    uint4 b=prologue_packet<T,Gate>(x,gate,d.signs_ptr,d.perm_ptr,src+32);
    uint4 c=prologue_packet<T,Gate>(x,gate,d.signs_ptr,d.perm_ptr,src+8*32);
    uint4 e=prologue_packet<T,Gate>(x,gate,d.signs_ptr,d.perm_ptr,src+9*32);
    uint4 h=h_fragment<T,true,false>(lane);
    uint4 o0,o1,o2,o3;
    high_word<T>(h,a.x,b.x,c.x,e.x,o0.x,o1.x,o2.x,o3.x);
    high_word<T>(h,a.y,b.y,c.y,e.y,o0.y,o1.y,o2.y,o3.y);
    high_word<T>(h,a.z,b.z,c.z,e.z,o0.z,o1.z,o2.z,o3.z);
    high_word<T>(h,a.w,b.w,c.w,e.w,o0.w,o1.w,o2.w,o3.w);
    int col=(strip*8+2*t)^(g&1);
    stage[g*32+col]=o0; stage[g*32+(col^1)]=o1;
    stage[(g+8)*32+col]=o2; stage[(g+8)*32+(col^1)]=o3;
    __syncthreads();
    auto* y=reinterpret_cast<uint4*>(static_cast<T*>(d.out_ptr)+row*d.out_row_stride);
    #pragma unroll
    for (int slab=strip;slab<16;slab+=4) {
        warp_finish<T,256>(stage+slab*32+(lane^(slab&1)), y+slab*32+lane, d.scale*256.f);
    }
}

// All row pointers and auxiliary vectors used by the packet path must
// retain their natural alignment. Misaligned/strided slices still have
// the scalar generic implementation.
inline bool fused_packet_aligned(const FusedHadamardDesc& d) {
    return !((uintptr_t(d.x_ptr)|uintptr_t(d.gate_ptr)|uintptr_t(d.out_ptr)|uintptr_t(d.perm_ptr)) & 15) &&
           !(uintptr_t(d.signs_ptr)&7) && !(d.x_row_stride&7) && !(d.out_row_stride&7) &&
           (!d.gate_ptr || !(d.gate_row_stride&7)) && d.rows<=INT_MAX;
}

template<class T,bool Gate>
cudaError_t native_packets(const FusedHadamardDesc& d,cudaStream_t stream) {
    if (d.dim==4096) fused_native_slab<T,Gate><<<int(d.rows),128,0,stream>>>(d);
    else fused_native_warp<T,Gate,1024><<<1+(d.rows-1)/4,128,0,stream>>>(d);
    return cudaGetLastError();
}

} // namespace fhad::sm90a
