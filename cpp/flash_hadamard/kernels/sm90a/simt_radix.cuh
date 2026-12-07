#pragma once

#include "launch_utils.cuh"

namespace fhad::sm90a {

// FP32 butterflies, no contraction/downcast/FTZ. Distinct float4s occupy
// distinct registers; both butterfly outputs stay in the same lane.
__device__ __forceinline__ void f4_pair(float& a, float& b) {
    float s = a+b, d = a-b;
    a=s; b=d;
}

template<int P>
__device__ __forceinline__ void vector_axis(float4 (&v)[P]) {
    #pragma unroll
    for (int bit=1; bit<P; bit*=2) {
        #pragma unroll
        for (int i=0; i<P; ++i) if (!(i&bit)) {
            f4_pair(v[i].x,v[i+bit].x); f4_pair(v[i].y,v[i+bit].y);
            f4_pair(v[i].z,v[i+bit].z); f4_pair(v[i].w,v[i+bit].w);
        }
    }
}

__device__ __forceinline__ float lane_axis(float v, int stride, unsigned mask, unsigned neg) {
    float peer = __shfl_xor_sync(mask, v, stride);
    return peer + __uint_as_float(__float_as_uint(v) ^ neg);
}

template<int Sub, int P>
__device__ __forceinline__ void group_quad(const float4* x, float4 (&v)[P]) {
    #pragma unroll
    for (int i=0;i<P;++i) {
        float4 a=x[i*Sub];
        f4_pair(a.x,a.y); f4_pair(a.z,a.w);
        f4_pair(a.x,a.z); f4_pair(a.y,a.w);
        v[i]=a;
    }
}

// High packet axes use register butterfly pairs; only the lane axes use SHFL.
template<int Sub, int P>
__device__ __forceinline__ void group_axis(float4 (&v)[P], unsigned mask) {
    vector_axis(v);
    #pragma unroll
    for (int bit=1;bit<Sub;bit*=2) {
        unsigned neg = (threadIdx.x & bit) ? 0x80000000u : 0u;
        #pragma unroll
        for (int i=0;i<P;++i) {
            v[i].x=lane_axis(v[i].x,bit,mask,neg); v[i].y=lane_axis(v[i].y,bit,mask,neg);
            v[i].z=lane_axis(v[i].z,bit,mask,neg); v[i].w=lane_axis(v[i].w,bit,mask,neg);
        }
    }
}

template<int Low, int Sub>
__device__ __forceinline__ void group_finish(const float4* x, float4* y, float scale, unsigned mask) {
    float4 v[Low/(4*Sub)];
    group_quad<Sub>(x,v);
    group_axis<Sub>(v,mask);
    #pragma unroll
    for (int i=0;i<Low/(4*Sub);++i) y[i*Sub]=make_float4(v[i].x*scale,v[i].y*scale,v[i].z*scale,v[i].w*scale);
}

template<int N,int Sub,int Threads>
__global__ __launch_bounds__(Threads) void group_rows(const float4* x,float4* y,int64_t count,float scale) {
    constexpr int groups=Threads/Sub;
    int64_t row=int64_t(blockIdx.x)*groups+threadIdx.x/Sub;
    unsigned mask=__ballot_sync(0xffffffff,row<count);
    if (row<count) {
        int64_t off=row*(N/4)+(threadIdx.x&(Sub-1));
        group_finish<N,Sub>(x+off,y+off,scale,mask);
    }
}

// Coalesced fp32 High x Low slab exchange. First every thread owns a full
// High index for four Low columns. Next each subgroup consumes a Low slab.
// In both views each half-warp transaction covers distinct shared banks.
template<int High,int Low,int Sub,int Threads>
__global__ __launch_bounds__(Threads) void fp_slab(const float4* x,float4* y,float scale) {
    extern __shared__ float4 fs[];
    constexpr int pitch=Low/4;
    int64_t base=int64_t(blockIdx.x)*(pitch*High);
    for (int col=threadIdx.x; col<pitch; col+=Threads) {
        float4 v[High];
        #pragma unroll
        for (int i=0;i<High;++i) v[i]=x[base+i*pitch+col];
        vector_axis(v);
        #pragma unroll
        for (int i=0;i<High;++i) fs[i*pitch+col]=v[i];
    }
    __syncthreads();
    static_assert(Threads/Sub <= High && High % (Threads/Sub) == 0);
    for (int slab=threadIdx.x/Sub; slab<High; slab+=Threads/Sub) {
        int col=slab*pitch+(threadIdx.x&(Sub-1));
        group_finish<Low,Sub>(fs+col,y+base+col,scale,0xffffffffu);
    }
}

template<int N,int Sub>
cudaError_t fp_groups(const HadamardPow2Desc& d,cudaStream_t stream) {
    constexpr int threads=128;
    group_rows<N,Sub,threads><<<grid_size(1+(d.rows-1)/(threads/Sub)),threads,0,stream>>>(
        static_cast<const float4*>(d.x_ptr),static_cast<float4*>(d.out_ptr),d.rows,d.scale);
    return cudaGetLastError();
}

template<int High,int Low,int Sub,int Threads>
cudaError_t fp_slabs(const HadamardPow2Desc& d,cudaStream_t stream) {
    constexpr int bytes=sizeof(float)*High*Low;
    if constexpr (bytes>48*1024) {
        auto e=cudaFuncSetAttribute(fp_slab<High,Low,Sub,Threads>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
        if (e!=cudaSuccess) return e;
    }
    fp_slab<High,Low,Sub,Threads><<<int(d.rows),Threads,bytes,stream>>>(
        static_cast<const float4*>(d.x_ptr),static_cast<float4*>(d.out_ptr),d.scale);
    return cudaGetLastError();
}

} // namespace fhad::sm90a
