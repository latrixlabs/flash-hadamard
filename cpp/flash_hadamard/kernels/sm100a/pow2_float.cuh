#pragma once
#include "mma_primitives.cuh"

namespace fhad::sm100a::fp_radix {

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
    static_assert(bytes<=224*1024);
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

// High-occupancy 1024-thread single-sweep single-barrier FP32 32K kernel (128 KiB SMEM, ~48 regs):
// Each of 1024 threads owns 1 column of [32, 1024] -> 32 warps = 50% SM occupancy, 0 keep regs
__global__ __launch_bounds__(1024) void float_full32k(const float* x, float4* y, float scale) {
    extern __shared__ float4 buf[];  // 32 * 256 float4 = 128 KiB
    auto mid = reinterpret_cast<float*>(buf);
    const int t = threadIdx.x, warp = t >> 5;
    x += int64_t(blockIdx.x) * 32768 + t;
    y += int64_t(blockIdx.x) * 8192;
    float v[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) v[i] = x[i * 1024];
    #pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        #pragma unroll
        for (int i = 0; i < 32; ++i) if (!(i & s)) pair(v[i], v[i + s]);
    }
    #pragma unroll
    for (int i = 0; i < 32; ++i) mid[i * 1024 + t] = v[i];
    __syncthreads();
    warp_finish<1024>(buf + warp * 256, y + warp * 256, scale);
}

inline cudaError_t full32k(const HadamardPow2Desc& d, cudaStream_t stream) {
    if (d.rows > INT32_MAX) return cudaErrorNotSupported;
    constexpr int bytes = 32 * 1024 * int(sizeof(float));  // 128 KiB
    auto err = cudaFuncSetAttribute(float_full32k, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (err != cudaSuccess) return err;
    float_full32k<<<int(d.rows), 1024, bytes, stream>>>(
        static_cast<const float*>(d.x_ptr), static_cast<float4*>(d.out_ptr), d.scale);
    return cudaGetLastError();
}

// High-occupancy 512-thread (16-warp, 2x occupancy vs 256-thread) B200/B300 FP32 64K kernel:
// 192 KiB SMEM holds 48 of 64 H64 rows; only 2 columns per thread (float keep[2][16] = 32 floats).
__global__ __launch_bounds__(512) void float_full64k(const float* x, float4* y, float scale) {
    constexpr int kFirst = 48;
    constexpr int kRest = 64 - kFirst;  // 16
    extern __shared__ float4 buf[];
    auto mid = reinterpret_cast<float*>(buf);
    const int t = threadIdx.x, warp = t >> 5;
    x += int64_t(blockIdx.x) * 65536;
    y += int64_t(blockIdx.x) * 16384;
    float keep[2][kRest];
    #pragma unroll
    for (int q = 0; q < 2; ++q) {
        float v[64];
        #pragma unroll
        for (int i = 0; i < 64; ++i) v[i] = x[i * 1024 + q * 512 + t];
        #pragma unroll
        for (int s = 1; s < 64; s <<= 1) {
            #pragma unroll
            for (int i = 0; i < 64; ++i) if (!(i & s)) pair(v[i], v[i + s]);
        }
        #pragma unroll
        for (int i = 0; i < kFirst; ++i) mid[i * 1024 + q * 512 + t] = v[i];
        #pragma unroll
        for (int i = kFirst; i < 64; ++i) keep[q][i - kFirst] = v[i];
    }
    __syncthreads();
    for (int i = warp; i < kFirst; i += 16) warp_finish<1024>(buf + i * 256, y + i * 256, scale);
    __syncthreads();
    #pragma unroll
    for (int q = 0; q < 2; ++q) {
        #pragma unroll
        for (int i = 0; i < kRest; ++i) mid[i * 1024 + q * 512 + t] = keep[q][i];
    }
    __syncthreads();
    warp_finish<1024>(buf + warp * 256, y + (kFirst + warp) * 256, scale);
}

inline cudaError_t full64k(const HadamardPow2Desc& d, cudaStream_t stream) {
    if (d.rows > INT32_MAX) return cudaErrorNotSupported;
    constexpr int bytes = 48 * 1024 * int(sizeof(float));  // 192 KiB <= 227 KiB B200/B300 opt-in SMEM
    auto err = cudaFuncSetAttribute(float_full64k, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (err != cudaSuccess) return err;
    float_full64k<<<int(d.rows), 512, bytes, stream>>>(
        static_cast<const float*>(d.x_ptr), static_cast<float4*>(d.out_ptr), d.scale);
    return cudaGetLastError();
}

} // namespace fhad::sm100a::fp_radix
