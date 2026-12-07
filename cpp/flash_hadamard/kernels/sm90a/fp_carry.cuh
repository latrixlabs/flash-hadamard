#pragma once
#include "simt_radix.cuh"

namespace fhad::sm90a {

template<int Bytes>
__device__ __forceinline__ void carry_copy(unsigned bar, float4* dst, const float4* src) {
    unsigned sm=uint32_t(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];"
                 :: "r"(sm),"l"(src),"n"(Bytes),"r"(bar) : "memory");
}

__device__ __forceinline__ void carry_wait(unsigned bar) {
    unsigned done;
    do {
        asm volatile("{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[%1],0; selp.u32 %0,1,0,p;}"
                     : "=r"(done) : "r"(bar) : "memory");
    } while (!done);
    __syncwarp();
}

// H2 x H16 x H2048: the two independent H32768 halves each start with
// a column-local H16, followed by a warp-local H2048. Retire the H2 last.
// The first half starts computing as soon as its own TMA is complete.
template<int Parked>
__global__ __launch_bounds__(512) void fp_carry_row(const float4* x,float4* y,float scale) {
    constexpr int H=16, Low=2048, pitch=Low/4, half=H*pitch, P=Low/(4*32);
    static_assert(P==H && Parked>0 && Parked<H);
    constexpr int bytes=half*sizeof(float4), early=Parked*pitch;
    extern __shared__ float4 fp_stage[];
    float4* stage=fp_stage;
    float4* b_prefix=stage+half;
    // Once we have read the first half into warp registers the old input
    // allocation becomes [B suffix | parked A packets].
    float4* b_suffix=stage;
    float4* park=stage+(H-Parked)*pitch;
    const int t=threadIdx.x,w=t/32,l=t%32;
    const int64_t base=int64_t(blockIdx.x)*2*half;
    __shared__ unsigned long long ready[2];
    unsigned bar=uint32_t(__cvta_generic_to_shared(ready));
    if (t==0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(bar) : "memory");
        asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(bar+8) : "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar),"n"(bytes) : "memory");
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar+8),"n"(bytes) : "memory");
        carry_copy<bytes>(bar,stage,x+base);
        carry_copy<early*sizeof(float4)>(bar+8,b_prefix,x+base+half);
    }
    __syncthreads();
    carry_wait(bar);
    float4 v[H], carry[P-Parked];
    #pragma unroll
    for (int h=0;h<H;h++) v[h]=stage[h*pitch+t];
    vector_axis(v);
    #pragma unroll
    for (int h=0;h<H;h++) stage[h*pitch+t]=v[h];
    __syncthreads();
    group_quad<32>(stage+w*pitch+l,v);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    if (t==0) carry_copy<bytes-early*sizeof(float4)>(bar+8,b_suffix,x+base+half+early);
    group_axis<32>(v,~0u);
    #pragma unroll
    for (int i=0;i<P;i++) {
        if (i<Parked) park[(w*Parked+i)*32+l]=v[i];
        else carry[i-Parked]=v[i];
    }

    carry_wait(bar+8);
    #pragma unroll
    for (int h=0;h<H;h++) v[h]=(h<Parked ? b_prefix+h*pitch : b_suffix+(h-Parked)*pitch)[t];
    vector_axis(v);
    #pragma unroll
    for (int h=0;h<H;h++) (h<Parked ? b_prefix+h*pitch : b_suffix+(h-Parked)*pitch)[t]=v[h];
    __syncthreads(); // all input (including the B suffix) consumed, safe for in-place
    group_quad<32>((w<Parked ? b_prefix+w*pitch : b_suffix+(w-Parked)*pitch)+l,v);
    group_axis<32>(v,~0u);
    #pragma unroll
    for (int i=0;i<P;i++) {
        float4 a=i<Parked ? park[(w*Parked+i)*32+l] : carry[i-Parked], b=v[i];
        f4_pair(a.x,b.x); f4_pair(a.y,b.y); f4_pair(a.z,b.z); f4_pair(a.w,b.w);
        int j=w*pitch+i*32+l;
        y[base+j]=make_float4(a.x*scale,a.y*scale,a.z*scale,a.w*scale);
        y[base+half+j]=make_float4(b.x*scale,b.y*scale,b.z*scale,b.w*scale);
    }
}

template<int Parked>
cudaError_t fp_carry(const HadamardPow2Desc& d,cudaStream_t stream) {
    constexpr int bytes=(16+Parked)*2048*sizeof(float);
    auto err=cudaFuncSetAttribute(fp_carry_row<Parked>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
    if (err!=cudaSuccess) return err;
    fp_carry_row<Parked><<<int(d.rows),512,bytes,stream>>>(static_cast<const float4*>(d.x_ptr),
                                                          static_cast<float4*>(d.out_ptr),d.scale);
    return cudaGetLastError();
}

} // namespace fhad::sm90a
