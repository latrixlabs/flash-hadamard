#pragma once

#include "launch_utils.cuh"
#include <type_traits>

namespace fhad::sm90a {

// A lane holds eight successive input elements. From the m16n8k16 B view,
// the low 3 bits of k are (element_bit0, lane_bit0, lane_bit1), and
// n is lane[4:2]. From the D view it is the other way around. Hence
// H * B both applies four butterfly axes and swaps the two triples. A
// second H * B, with the two pairs drawn from different first MMAs,
// applies the disjoint four axes and swaps the triples back. No cross-lane
// shuffles, shared memory, or fragment transpose instruction is needed.
struct QuadF { float x,y,z,w; };

template<class T>
__device__ __forceinline__ unsigned pack_rn(float x, float y) {
    unsigned p;
    if constexpr (std::is_same_v<T,__half>)
        asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(p) : "f"(x), "f"(y));
    else
        asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(p) : "f"(x), "f"(y));
    return p;
}

template<class T>
__device__ __forceinline__ QuadF left_mma(uint4 h, unsigned b0, unsigned b1) {
    QuadF d;
    if constexpr (std::is_same_v<T,__half>)
        asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
            : "=f"(d.x),"=f"(d.y),"=f"(d.z),"=f"(d.w)
            : "r"(h.x),"r"(h.y),"r"(h.z),"r"(h.w),"r"(b0),"r"(b1),"f"(0.f));
    else
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
            : "=f"(d.x),"=f"(d.y),"=f"(d.z),"=f"(d.w)
            : "r"(h.x),"r"(h.y),"r"(h.z),"r"(h.w),"r"(b0),"r"(b1),"f"(0.f));
    return d;
}

// Fragment of the symmetric Sylvester H16. With Keep4 set, bit 2
// separates two independent H8s (consecutive N=128 rows).
template<class T, bool Average, bool Keep4, bool Paired=false>
__device__ __forceinline__ uint4 h_fragment(int lane) {
    constexpr unsigned val = std::is_same_v<T,__half>
        ? (Average ? (Paired ? 0x2800 : 0x2c00) : 0x3c00)
        : (Average ? (Paired ? 0x3d00 : 0x3d80) : 0x3f80);
    const unsigned row = lane >> 2, col = (lane & 3) << 1;
    unsigned sign = (__popc((row & col) & (Keep4 ? 11u : 15u)) & 1u) * 0x80008000u;
    unsigned pair = val * 0x10001u ^ sign ^ ((row & 1u) << 31);
    unsigned diag = pair ^ 0x80008000u;
    if constexpr (Keep4) { if ((row ^ col) & 4u) pair = diag = 0u; }
    return make_uint4(pair,pair,pair,diag);
}

template<class T>
__device__ __forceinline__ void warp_tile256(uint4 p, uint4 h0, uint4 h1, float (&v)[8]) {
    QuadF lo = left_mma<T>(h0, p.x, p.y);
    QuadF hi = left_mma<T>(h0, p.z, p.w);
    QuadF a = left_mma<T>(h1, pack_rn<T>(lo.x,lo.y), pack_rn<T>(hi.x,hi.y));
    QuadF b = left_mma<T>(h1, pack_rn<T>(lo.z,lo.w), pack_rn<T>(hi.z,hi.w));
    v[0]=a.x; v[1]=a.y; v[2]=b.x; v[3]=b.y;
    v[4]=a.z; v[5]=a.w; v[6]=b.z; v[7]=b.w;
}

template<int Parts>
__device__ __forceinline__ void register_wht(float (&v)[Parts][8]) {
    #pragma unroll
    for (int stride=1;stride<Parts;stride*=2) {
        #pragma unroll
        for (int i=0;i<Parts;++i) if (!(i & stride)) {
            #pragma unroll
            for (int j=0;j<8;++j) {
                float a=v[i][j], b=v[i+stride][j];
                v[i][j]=a+b; v[i+stride][j]=a-b;
            }
        }
    }
}

template<class T>
__device__ __forceinline__ uint4 pack_scaled(float (&v)[8], float scale) {
    #pragma unroll
    for (int j=0;j<8;++j) v[j]*=scale;
    return make_uint4(pack_rn<T>(v[0],v[1]),pack_rn<T>(v[2],v[3]),
                      pack_rn<T>(v[4],v[5]),pack_rn<T>(v[6],v[7]));
}

template<class T, int N>
__device__ __forceinline__ void warp_finish(const uint4* x, uint4* y, float scale) {
    constexpr int Parts = N < 256 ? 1 : N/256;
    const int lane = threadIdx.x & 31;
    // Scale the first dot product by exactly 1/16. Thus even a constant
    // full-scale fp16 input cannot overflow the native B intermediate.
    const uint4 h0 = h_fragment<T,true,false>(lane);
    const uint4 h1 = h_fragment<T,false,N==128>(lane);
    float v[Parts][8];
    #pragma unroll
    for (int i=0;i<Parts;++i) warp_tile256<T>(x[32*i], h0, h1, v[i]);
    register_wht(v);
    #pragma unroll
    for (int i=0;i<Parts;++i) y[32*i]=pack_scaled<T>(v[i],scale);
}

template<class T, int N, int Warps>
__global__ __launch_bounds__(Warps*32) void packet_warp(const uint4* x, uint4* y, int64_t count, float scale) {
    constexpr int Parts = N < 256 ? 1 : N/256;
    const int64_t tile = int64_t(blockIdx.x)*Warps + threadIdx.x/32;
    if (tile >= count) return;
    const int64_t off = tile * (32*Parts) + (threadIdx.x & 31);
    warp_finish<T,N>(x+off, y+off, scale);
}

template<class T, int N>
cudaError_t packets(const HadamardPow2Desc& d, cudaStream_t stream) {
    constexpr int W = 4;
    const int64_t count = N==128 ? d.rows/2 : d.rows;
    packet_warp<T,N,W><<<grid_size((count-1)/W+1),W*32,0,stream>>>(
        static_cast<const uint4*>(d.x_ptr), static_cast<uint4*>(d.out_ptr), count, d.scale*16.f);
    return cudaGetLastError();
}

} // namespace fhad::sm90a
