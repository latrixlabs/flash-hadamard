#pragma once
#include "pow2_packets.cuh"

namespace fhad::sm100a::packets {

__device__ __forceinline__ unsigned eighth_bf2(unsigned x) {
    unsigned y;
    asm("mul.rn.bf16x2 %0,%1,%2;":"=r"(y):"r"(x),"r"(0x3e003e00u));
    return y;
}
__device__ __forceinline__ void butterfly_bf2(unsigned& a,unsigned& b) {
    unsigned s,d;
    asm("add.rn.bf16x2 %0,%1,%2;":"=r"(s):"r"(a),"r"(b));
    asm("sub.rn.bf16x2 %0,%1,%2;":"=r"(d):"r"(a),"r"(b));
    a=s; b=d;
}

// [8,1024] row. First each thread sees all 8 ranks for four adjacent
// columns. Divide by 8 *before* the packed operations to protect range.
// Unit-stride stores hand off to 8 warps, each finishing its entire H1024
// in registers, and storing in full vector packets. Only one CTA barrier.
__global__ __launch_bounds__(256) void bf_rank_8192(const uint2* x,uint4* y,float scale) {
    using T=__nv_bfloat16;
    __shared__ uint4 mid[1024];
    int t=threadIdx.x,lane=t%32,w=t/32;
    x+=int64_t(blockIdx.x)*2048+t; y+=int64_t(blockIdx.x)*1024+w*128+lane;
    uint2 p[8];
    #pragma unroll
    for(int j=0;j<8;j++) {
        uint2 a=x[j*256]; p[j]=make_uint2(eighth_bf2(a.x),eighth_bf2(a.y));
    }
    #pragma unroll
    for(int s=1;s<8;s*=2) {
        #pragma unroll
        for(int j=0;j<8;j++) if(!(j&s)) {
            butterfly_bf2(p[j].x,p[j+s].x); butterfly_bf2(p[j].y,p[j+s].y);
        }
    }
    #pragma unroll
    for(int j=0;j<8;j++) reinterpret_cast<uint2*>(mid)[j*256+t]=p[j];
    __syncthreads();
    uint4 norm=matrix<T,true>(lane),h=matrix<T,false>(lane);
    float4 c[4],d[4];
    #pragma unroll
    for(int j=0;j<4;j++) {
        uint4 a=mid[w*128+j*32+lane];
        float4 u=dot<T>(norm,a.x,a.y),v=dot<T>(norm,a.z,a.w);
        c[j]=dot<T>(h,pack_pair<T>(u.x,u.y),pack_pair<T>(v.x,v.y));
        d[j]=dot<T>(h,pack_pair<T>(u.z,u.w),pack_pair<T>(v.z,v.w));
    }
    outer_butterfly(c); outer_butterfly(d);
    #pragma unroll
    for(int j=0;j<4;j++) {
        y[j*32]=make_uint4(pack_pair<T>(c[j].x*scale,c[j].y*scale),pack_pair<T>(d[j].x*scale,d[j].y*scale),
                           pack_pair<T>(c[j].z*scale,c[j].w*scale),pack_pair<T>(d[j].z*scale,d[j].w*scale));
    }
}

inline cudaError_t ranks(const HadamardPow2Desc& d,cudaStream_t stream) {
    if(d.rows>INT32_MAX) return cudaErrorNotSupported;
    bf_rank_8192<<<int(d.rows),256,0,stream>>>(static_cast<const uint2*>(d.x_ptr),
        static_cast<uint4*>(d.out_ptr),d.scale*128.f);
    return cudaGetLastError();
}

} // namespace fhad::sm100a::packets
