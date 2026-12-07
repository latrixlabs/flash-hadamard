#pragma once
#include "pow2_packets.cuh"

namespace fhad::sm120a::rank_carry {
using namespace packets;
using T=__nv_bfloat16;

// Bit-preserving moves between CUDA float pairs and PTX .f32x2 operands.
__device__ __forceinline__ uint64_t words(float2 v) {
    uint64_t result;
    asm("mov.b64 %0,{%1,%2};":"=l"(result):"f"(v.x),"f"(v.y));
    return result;
}
__device__ __forceinline__ unsigned narrow(uint64_t v) {
    float x,y;
    asm("mov.b64 {%0,%1},%2;":"=f"(x),"=f"(y):"l"(v));
    return pack_pair<T>(x,y);
}

// A warp owns a complete, contiguous H1024. Final two index bits are
// combined in FP32 before scaling and storing whole vector packets.
__device__ __forceinline__ void low_slab(const uint4* s,uint4* y,float scale,int l) {
    uint4 h=matrix<T,true>(l),u=matrix<T,false>(l);
    float4 c[4],d[4];
    #pragma unroll
    for(int j=0;j<4;j++) {
        uint4 a=s[j*32+l];
        float4 v=dot<T>(h,a.x,a.y),w=dot<T>(h,a.z,a.w);
        c[j]=dot<T>(u,pack_pair<T>(v.x,v.y),pack_pair<T>(w.x,w.y));
        d[j]=dot<T>(u,pack_pair<T>(v.z,v.w),pack_pair<T>(w.z,w.w));
    }
    outer_butterfly(c); outer_butterfly(d);
    #pragma unroll
    for(int j=0;j<4;j++) y[j*32+l]=make_uint4(
        pack_pair<T>(c[j].x*scale,c[j].y*scale),pack_pair<T>(d[j].x*scale,d[j].y*scale),
        pack_pair<T>(c[j].z*scale,c[j].w*scale),pack_pair<T>(d[j].z*scale,d[j].w*scale));
}

__global__ __launch_bounds__(256) void bf_carry64(const unsigned* x,uint4* y,float scale) {
    constexpr int S=24;  // 48 KiB, no dynamic shared-memory opt-in
    __shared__ uint4 mid[S*128];
    int t=threadIdx.x,w=t/32,l=t%32;
    x+=int64_t(blockIdx.x)*32768+t; y+=int64_t(blockIdx.x)*8192;
    unsigned carry[2][64-S];
    auto sm=reinterpret_cast<unsigned*>(mid);
    // Compute H64 on a strip of pairs. The first S rank outputs go
    // directly to shared; carry the rest packed in registers. Two strips
    // cover all columns. No global writes before the first CTA rendezvous.
    #pragma unroll
    for(int q=0;q<2;q++) {
        uint64_t v[64];
        #pragma unroll
        for(int j=0;j<64;j++) {
            float2 a=unpack_pair<T>(x[j*512+q*256]);
            v[j]=words(make_float2(a.x*(1.f/64),a.y*(1.f/64)));
        }
        #pragma unroll
        for(int k=1;k<64;k*=2) {
            #pragma unroll
            for(int j=0;j<64;j++) if(!(j&k)) {
                uint64_t a=v[j],b=v[j+k];
                asm("add.rn.f32x2 %0,%1,%2;":"=l"(v[j]):"l"(a),"l"(b));
                asm("sub.rn.f32x2 %0,%1,%2;":"=l"(v[j+k]):"l"(a),"l"(b));
            }
        }
        #pragma unroll
        for(int j=0;j<S;j++) sm[j*512+q*256+t]=narrow(v[j]);
        #pragma unroll
        for(int j=S;j<64;j++) carry[q][j-S]=narrow(v[j]);
    }
    #pragma unroll
    for(int start=0;start<64;start+=S) {
        if(start) {
            __syncthreads();
            #pragma unroll
            for(int q=0;q<2;q++) {
                #pragma unroll
                for(int j=0;j<S && start+j<64;j++) sm[j*512+q*256+t]=carry[q][start-S+j];
            }
        }
        __syncthreads();
        for(int j=w;j<S && start+j<64;j+=8) low_slab(mid+j*128,y+(start+j)*128,scale,l);
    }
}
inline cudaError_t launch(const HadamardPow2Desc& d,cudaStream_t stream) {
    if(d.rows>INT32_MAX) return cudaErrorNotSupported;
    bf_carry64<<<int(d.rows),256,0,stream>>>(static_cast<const unsigned*>(d.x_ptr),
        static_cast<uint4*>(d.out_ptr),d.scale*1024.f);
    return cudaGetLastError();
}
} // namespace fhad::sm120a::rank_carry
