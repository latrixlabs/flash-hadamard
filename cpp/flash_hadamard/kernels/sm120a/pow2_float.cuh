#pragma once
#include "mma_primitives.cuh"

namespace fhad::sm120a::fp_radix {

__device__ __forceinline__ void pair(float& a,float& b) {
    float x=a+b,y=a-b; a=x; b=y;
}

template<int P>
__device__ __forceinline__ void vector_axis(float4 (&v)[P]) {
    #pragma unroll
    for(int s=1;s<P;s*=2) {
        #pragma unroll
        for(int i=0;i<P;i++) if(!(i&s)) {
            pair(v[i].x,v[i+s].x); pair(v[i].y,v[i+s].y);
            pair(v[i].z,v[i+s].z); pair(v[i].w,v[i+s].w);
        }
    }
}

__device__ __forceinline__ float exchange(float a,float sign,int s) {
    return fmaf(a,sign,__shfl_xor_sync(0xffffffffu,a,s));
}

template<int L>
__device__ __forceinline__ void warp_finish(const float4* shared_in,float4* out,float scale) {
    constexpr int P=L/128;
    int lane=threadIdx.x%32;
    float4 v[P];
    #pragma unroll
    for(int i=0;i<P;i++) {
        float4 a=shared_in[i*32+lane];
        pair(a.x,a.y); pair(a.z,a.w); pair(a.x,a.z); pair(a.y,a.w);
        v[i]=a;
    }
    vector_axis(v);
    #pragma unroll
    for(int s=1;s<32;s*=2) {
        float sign=(lane&s) ? -1.f : 1.f;
        #pragma unroll
        for(int i=0;i<P;i++) {
            v[i].x=exchange(v[i].x,sign,s); v[i].y=exchange(v[i].y,sign,s);
            v[i].z=exchange(v[i].z,sign,s); v[i].w=exchange(v[i].w,sign,s);
        }
    }
    #pragma unroll
    for(int i=0;i<P;i++) {
        auto a=v[i]; out[i*32+lane]=make_float4(a.x*scale,a.y*scale,a.z*scale,a.w*scale);
    }
}

// [H, L] row: transform H in registers, keeping the result live while
// groups of S rows pass through a single shared slab. A consumer warp
// computes a complete length-L transform. All arithmetic stays in FP32.
template<int H,int L,int S>
__global__ __launch_bounds__(L/4) void float_slab(const float4* x,float4* y,float scale) {
    constexpr int pitch=L/4,warps=pitch/32;
    static_assert((H%S)==0 && (L%128)==0 && pitch<=1024);
    extern __shared__ float4 buf[];
    const int t=threadIdx.x,warp=t/32;
    x+=int64_t(blockIdx.x)*(H*pitch)+t;
    y+=int64_t(blockIdx.x)*(H*pitch);
    float4 v[H];
    #pragma unroll
    for(int i=0;i<H;i++) v[i]=x[i*pitch];
    vector_axis(v);
    #pragma unroll
    for(int start=0;start<H;start+=S) {
        if(start) __syncthreads();
        #pragma unroll
        for(int j=0;j<S;j++) buf[j*pitch+t]=v[start+j];
        __syncthreads();
        for(int j=warp;j<S;j+=warps) warp_finish<L>(buf+j*pitch,y+(start+j)*pitch,scale);
    }
}

template<int H,int L,int S>
cudaError_t launch(const HadamardPow2Desc& d,cudaStream_t stream) {
    constexpr int bytes=S*L*sizeof(float);
    static_assert(bytes<=99*1024);
    if(d.rows>INT32_MAX) return cudaErrorNotSupported;
    if constexpr(bytes>48*1024) {
        auto err=cudaFuncSetAttribute(float_slab<H,L,S>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
        if(err!=cudaSuccess) return err;
    }
    float_slab<H,L,S><<<int(d.rows),L/4,bytes,stream>>>(
        static_cast<const float4*>(d.x_ptr),static_cast<float4*>(d.out_ptr),d.scale);
    return cudaGetLastError();
}

template<int L>
__global__ __launch_bounds__(128) void float_warp_rows(const float4* x,float4* y,int64_t rows,float scale) {
    constexpr int pitch=L/4;
    const int64_t row=int64_t(blockIdx.x)*4+(threadIdx.x>>5);
    if(row>=rows) return;
    warp_finish<L>(x+row*pitch,y+row*pitch,scale);
}

template<int L>
cudaError_t launch_warp(const HadamardPow2Desc& d,cudaStream_t stream) {
    const int64_t blocks=(d.rows+3)>>2;
    if(blocks>INT32_MAX) return cudaErrorNotSupported;
    float_warp_rows<L><<<int(blocks),128,0,stream>>>(
        static_cast<const float4*>(d.x_ptr),static_cast<float4*>(d.out_ptr),d.rows,d.scale);
    return cudaGetLastError();
}

// A complete 256 KiB FP32 row with no duplicated reads. Transform
// columns a quarter at a time so the first 24 completed H64 rows can
// be deposited directly in SMEM as each quarter finishes. Retain the
// other 40 rows in the register file, never more than 160 values/lane
// across the sweep. All reads precede the first global write.
__global__ __launch_bounds__(256) void float_full64k(const float* x,float4* y,float scale) {
    extern __shared__ float4 buf[];
    auto mid=reinterpret_cast<float*>(buf);
    int t=threadIdx.x,warp=t/32;
    x+=int64_t(blockIdx.x)*65536;
    y+=int64_t(blockIdx.x)*16384;
    float keep[4][40];
    #pragma unroll
    for(int q=0;q<4;q++) {
        float v[64];
        #pragma unroll
        for(int i=0;i<64;i++) v[i]=x[i*1024+q*256+t];
        #pragma unroll
        for(int s=1;s<64;s*=2) {
            #pragma unroll
            for(int i=0;i<64;i++) if(!(i&s)) pair(v[i],v[i+s]);
        }
        #pragma unroll
        for(int i=0;i<24;i++) mid[i*1024+q*256+t]=v[i];
        #pragma unroll
        for(int i=24;i<64;i++) keep[q][i-24]=v[i];
    }
    __syncthreads();
    for(int i=warp;i<24;i+=8) warp_finish<1024>(buf+i*256,y+i*256,scale);
    #pragma unroll
    for(int start=0;start<40;start+=24) {
        __syncthreads();
        #pragma unroll
        for(int q=0;q<4;q++) {
            #pragma unroll
            for(int i=0;i<24 && i+start<40;i++) mid[i*1024+q*256+t]=keep[q][start+i];
        }
        __syncthreads();
        for(int i=warp;i<24 && start+i<40;i+=8) warp_finish<1024>(buf+i*256,y+(24+start+i)*256,scale);
    }
}

inline cudaError_t full64k(const HadamardPow2Desc& d,cudaStream_t stream) {
    if(d.rows>INT32_MAX) return cudaErrorNotSupported;
    constexpr int bytes=96*1024;
    auto err=cudaFuncSetAttribute(float_full64k,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
    if(err!=cudaSuccess) return err;
    float_full64k<<<int(d.rows),256,bytes,stream>>>(static_cast<const float*>(d.x_ptr),static_cast<float4*>(d.out_ptr),d.scale);
    return cudaGetLastError();
}

} // namespace fhad::sm120a::fp_radix
