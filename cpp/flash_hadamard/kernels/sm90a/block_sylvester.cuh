#pragma once

#include "mma_warp.cuh"

namespace fhad::sm90a {

// LDG.128 gives the lane a packet (r=0..7) with element index
// [ ggg | tt | rrr ], g=lane/4, t=lane%4. Never cross a block boundary
// with a butterfly: disable axes in an MMA by making H block-diagonal.
template<class T, int N>
__device__ __forceinline__ uint4 block_high_fragment(int lane) {
    if constexpr (N != 64) return h_fragment<T,false,N==128>(lane);
    // Second k16 uses original bits [5,6,7,2] in increasing k-bit
    // order. Bits 6 and 7 label *independent* 64-element blocks.
    int row=lane>>2, col=2*(lane&3);
    constexpr unsigned val=std::is_same_v<T,__half> ? 0x3c003c00u : 0x3f803f80u;
    unsigned pair=val ^ (unsigned(row&1)<<31);
    unsigned neg=pair^0x80008000u;
    if ((row^col)&6) pair=neg=0;
    return make_uint4(pair,pair,pair,neg);
}

template<class T,int N>
__device__ __forceinline__ uint4 small_block_packet(uint4 p, uint4 h, float scale) {
    // Use x on the *left*: k16 bits are [r0,t0,t1,r1], while r2
    // selects an independent MMA row. D preserves the physical layout of A.
    // Therefore one final (register) butterfly across r2 finishes the job.
    uint4 a=make_uint4(p.x,p.z,p.y,p.w);
    QuadF lo=left_mma<T>(a,h.x,h.x);
    QuadF hi=left_mma<T>(a,h.x,h.w);
    float f[8]={lo.x+lo.z,lo.y+lo.w,hi.x+hi.z,hi.y+hi.w,
                lo.x-lo.z,lo.y-lo.w,hi.x-hi.z,hi.y-hi.w};
    return pack_scaled<T>(f,scale);
}

template<class T,int N,int W,int P>
__global__ __launch_bounds__(32*W) void sylvester_packets(const uint4* x,uint4* y,
                                                           int64_t packets,float scale) {
    int lane=threadIdx.x&31;
    uint4 h0, h1;
    if constexpr (N<=32) h0=h_fragment<T,false,N==16>(lane);
    else {
        h0=h_fragment<T,true,false>(lane);
        h1=block_high_fragment<T,N>(lane);
    }
    int64_t start=(int64_t(blockIdx.x)*W*P + threadIdx.x/32);
    #pragma unroll
    for (int i=0;i<P;++i) {
        int64_t tile=start+i*W;
        if (tile>=packets) return;
        int64_t pos=tile*32+lane;
        uint4 p=x[pos];
        if constexpr (N<=32) y[pos]=small_block_packet<T,N>(p,h0,scale);
        else {
            float v[8];
            warp_tile256<T>(p,h0,h1,v);
            y[pos]=pack_scaled<T>(v,scale);
        }
    }
}

template<class T,int N>
cudaError_t launch_sylvester_packets(const BlockHadamardDesc& d,cudaStream_t stream) {
    constexpr int W=4,P=4;
    const int64_t tiles=d.num_blocks/(256/N);
    // Dispatcher checked tile divisibility, grid bound, and alignment.
    sylvester_packets<T,N,W,P><<<1+(tiles-1)/(W*P),W*32,0,stream>>>(
        static_cast<const uint4*>(d.x_ptr),static_cast<uint4*>(d.out_ptr),tiles,
        N<=32 ? d.scale : d.scale*16.f);
    return cudaGetLastError();
}

} // namespace fhad::sm90a
