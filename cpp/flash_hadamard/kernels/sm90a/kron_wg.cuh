#pragma once
#include "kron_tile.cuh"
#include <cute/arch/mma_sm90_gmma.hpp>
#include <utility>

namespace fhad::sm90a {

// Large q: keep H or H^T resident in a CTA. Each warpgroup works on a
// different row. Use H as A, so the row dimension of the accumulator is
// an output chunk and grouping four n8 planes gives one complete uint4.
template<int Q,int Mp=(Q+63)/64*64>
__device__ __forceinline__ void kron_weight_panel(uint4* dst,const unsigned short* h,bool tr) {
    constexpr int mp=Mp, kp=(Q+15)/16*16;
    static_assert(mp>=Q && mp%16==0);
    for (int i=threadIdx.x;i<mp*kp/8;i+=blockDim.x) {
        int m=i/(kp/8), k=i%(kp/8)*8;
        uint4 u;
        if constexpr (Q%8==0) {
            if (!tr) u=(m<Q && k<Q) ? reinterpret_cast<const uint4*>(h)[m*(Q/8)+k/8] : make_uint4(0,0,0,0);
            else u=make_uint4(kron_hword<Q>(h,m,k,true),kron_hword<Q>(h,m,k+2,true),
                              kron_hword<Q>(h,m,k+4,true),kron_hword<Q>(h,m,k+6,true));
        } else {
            u=make_uint4(kron_hword<Q>(h,m,k,tr),kron_hword<Q>(h,m,k+2,tr),
                         kron_hword<Q>(h,m,k+4,tr),kron_hword<Q>(h,m,k+6,tr));
        }
        // K-major B32 swizzle: each K16 panel has 32 bytes per row.
        dst[((k/16)*mp+m)*2+(((k/8)&1)^((m>>2)&1))]=u;
    }
}

template<class T,int Q,int N>
__device__ __forceinline__ void kron_wg_inner(const uint4* x,unsigned* b) {
    constexpr int kp=(Q+15)/16*16;
    int lane=threadIdx.x&31;
    uint4 h0=h_fragment<T,true,false>(lane), h1=kron_inner_h1<T,N>(lane);
    #pragma unroll 2
    for (int i=threadIdx.x%128;i<kp*(N/8);i+=128) {
        int k=i/(N/8), p=i%(N/8);
        uint4 xi = k<Q ? x[i] : make_uint4(0,0,0,0);
        float v[8];
        warp_tile256<T>(xi,h0,h1,v);
        uint4 a=pack_scaled<T>(v,16.f/N);
        // Each tile of N64 has B128 swizzle, contiguous along N.
        // Swap packet_lo2 with the pair-plane bits within groups of 32
        // columns. This reorders columns but commutes with Hq on K.
        unsigned* dest=b+((p/8)*kp+k)*32;
        int j=(p/4%2)*16+p%4, sw=(k%8)*4;
        dest[j^sw]=a.x; dest[(j+4)^sw]=a.y;
        dest[(j+8)^sw]=a.z; dest[(j+12)^sw]=a.w;
    }
}

template<int Leading,int Stride,int SwizzleType>
__device__ __forceinline__ uint64_t kron_gdesc(const void* ptr) {
    return (uint32_t(__cvta_generic_to_shared(ptr))>>4) | (uint64_t(Leading/16)<<16) |
           (uint64_t(Stride/16)<<32) | (uint64_t(SwizzleType)<<62);
}

template<class T,int N,size_t... I>
__device__ __forceinline__ void kron_wgmma(uint64_t a,uint64_t b,float (&d)[N/2],bool add,
                                          std::index_sequence<I...>) {
    using namespace cute::SM90::GMMA;
    constexpr auto A=Major::K, B=Major::MN;
    auto s=add ? ScaleOut::One : ScaleOut::Zero;
    if constexpr (N==64 && std::is_same_v<T,__half>) MMA_64x64x16_F32F16F16_SS<A,B>::fma(a,b,d[I]...,s);
    if constexpr (N==64 && !std::is_same_v<T,__half>) MMA_64x64x16_F32BF16BF16_SS<A,B>::fma(a,b,d[I]...,s);
    if constexpr (N==128 && std::is_same_v<T,__half>) MMA_64x128x16_F32F16F16_SS<A,B>::fma(a,b,d[I]...,s);
    if constexpr (N==128 && !std::is_same_v<T,__half>) MMA_64x128x16_F32BF16BF16_SS<A,B>::fma(a,b,d[I]...,s);
}

template<class T,int Q,int N,int Groups>
__global__ __launch_bounds__(128*Groups) void kron_wg_rows(const uint4* x,uint4* y,const unsigned short* h,
                                                           bool tr,int64_t count,float scale) {
    static_assert(N==64 || N==128);
    constexpr int mp=(Q+63)/64*64, kp=(Q+15)/16*16;
    extern __shared__ __align__(1024) char wgsm[];
    int group=threadIdx.x/128, tid=threadIdx.x%128;
    uint4* weights=reinterpret_cast<uint4*>(wgsm);
    unsigned* b=reinterpret_cast<unsigned*>(weights+(mp*kp/8))+group*(kp*N/2);
    kron_weight_panel<Q>(weights,h,tr);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    // All groups share the read-only weights. Their B buffers and rows
    // are disjoint, so group-local barriers suffice inside this loop.
    for (int64_t r=int64_t(blockIdx.x)*Groups+group;r<count;r+=int64_t(gridDim.x)*Groups) {
        int64_t base=r*(Q*N/8);
        kron_wg_inner<T,Q,N>(x+base,b);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        asm volatile("bar.sync %0, 128;" :: "r"(group+1) : "memory");
        #pragma unroll 1
        for (int mb=0;mb<Q;mb+=64) {
            float d[N/2]={};
            #pragma unroll
            for (int i=0;i<N/2;i++) cute::warpgroup_fence_operand(d[i]);
            cute::warpgroup_arrive();
            #pragma unroll
            for (int ki=0;ki<kp/16;ki++) {
                uint64_t da=kron_gdesc<16,256,3>(weights+(ki*mp+mb)*2);
                uint64_t db=kron_gdesc<kp*128,1024,1>(b+ki*16*32);
                kron_wgmma<T,N>(da,db,d,ki!=0,std::make_index_sequence<N/2>{});
            }
            cute::warpgroup_commit_batch();
            cute::warpgroup_wait<0>();
            #pragma unroll
            for (int i=0;i<N/2;i++) cute::warpgroup_fence_operand(d[i]);
            int m=mb+(tid/32)*16+(tid%32)/4;
            #pragma unroll
            for (int s=0;s<N/32;s++) {
                #pragma unroll
                for (int u=0;u<2;u++) {
                    float* z=d+s*16+2*u;
                    uint4 v=make_uint4(pack_rn<T>(z[0]*scale,z[1]*scale), pack_rn<T>(z[4]*scale,z[5]*scale),
                                       pack_rn<T>(z[8]*scale,z[9]*scale), pack_rn<T>(z[12]*scale,z[13]*scale));
                    if (m+8*u<Q) y[base+(m+8*u)*(N/8)+s*4+tid%4]=v;
                }
            }
        }
        asm volatile("bar.sync %0, 128;" :: "r"(group+1) : "memory");
    }
}

template<class T,int Q,int N,int Groups,int CtasPerSm>
cudaError_t kron_shared_weights(const HadamardKronDesc& d,cudaStream_t stream) {
    constexpr int mp=(Q+63)/64*64,kp=(Q+15)/16*16;
    constexpr int bytes=sizeof(T)*(mp+Groups*N)*kp;
    if constexpr (bytes>48*1024) {
        auto err=cudaFuncSetAttribute(kron_wg_rows<T,Q,N,Groups>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
        if (err!=cudaSuccess) return err;
    }
    // Persistent grid: reuse one panel for the life of each resident CTA
    // and distribute whole warpgroup rows evenly over the available SMs.
    int device, sms;
    auto status=cudaGetDevice(&device);
    if (status!=cudaSuccess) return status;
    status=cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,device);
    if (status!=cudaSuccess) return status;
    int grid=std::min(grid_size((d.rows-1)/Groups+1),sms*CtasPerSm);
    kron_wg_rows<T,Q,N,Groups><<<grid,128*Groups,bytes,stream>>>(static_cast<const uint4*>(d.x_ptr),
        static_cast<uint4*>(d.out_ptr),static_cast<const unsigned short*>(d.hq_native_ptr),d.transpose,d.rows,d.scale*N);
    return cudaGetLastError();
}

} // namespace fhad::sm90a
