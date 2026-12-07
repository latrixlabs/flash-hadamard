#pragma once
#include "kron_wg.cuh"
#include <cute/arch/mma_sm90_gmma_ext.hpp>

namespace fhad::sm90a {

template<class T,int N,size_t... I>
__device__ __forceinline__ void kron_rs(uint4 a,uint64_t b,float (&d)[N/2],bool add,std::index_sequence<I...>) {
    using namespace cute::SM90::GMMA;
    auto s=add ? ScaleOut::One : ScaleOut::Zero;
    if constexpr (N==224) {
        if constexpr (std::is_same_v<T,__half>) MMA_64x224x16_F32F16F16_RS<Major::K,Major::K>::fma(a.x,a.y,a.z,a.w,b,d[I]...,s);
        else MMA_64x224x16_F32BF16BF16_RS<Major::K,Major::K>::fma(a.x,a.y,a.z,a.w,b,d[I]...,s);
    } else {
        static_assert(N==112);
        if constexpr (std::is_same_v<T,__half>) MMA_64x112x16_F32F16F16_RS<Major::K,Major::K>::fma(a.x,a.y,a.z,a.w,b,d[I]...,s);
        else MMA_64x112x16_F32BF16BF16_RS<Major::K,Major::K>::fma(a.x,a.y,a.z,a.w,b,d[I]...,s);
    }
}

__device__ __forceinline__ void kron_fence_a(uint4& a) {
    cute::warpgroup_fence_operand(a.x); cute::warpgroup_fence_operand(a.y);
    cute::warpgroup_fence_operand(a.z); cute::warpgroup_fence_operand(a.w);
}

// Both GEMMs have the same M=64 (in-chunk) axis. For each contiguous 16
// columns of a C fragment the eight floats in a lane are two K-adjacent
// values for rows m,m+8 at K=k,k+8. Pair conversion therefore gives the
// exact four registers of the RS A fragment, with no transpose/shuffle.
template<class T>
__device__ __forceinline__ void kron_chain_inner(const uint4* slot,uint4 (&a)[14]) {
    constexpr int q=224;
    auto indices=std::make_index_sequence<q/2>{};
    int tid=threadIdx.x%128, lane=tid%32;
    auto base=h_fragment<T,true,false>(lane); // the lane's block of H16/16
    uint4 s[4];
    #pragma unroll
    for (int k=0;k<4;k++) {
        // H64/64 consists of +/- H16/64 blocks. Include 1/64 in A so
        // every finite fp16 input has a representable native intermediate.
        unsigned mask=(std::is_same_v<T,__half> ? 0x08000800u : 0x01000100u) ^
                      ((__popc((tid/32)&k)&1)*0x80008000u);
        s[k]=make_uint4(base.x^mask,base.y^mask,base.z^mask,base.w^mask);
        kron_fence_a(s[k]);
    }
    float tmp[112]={};
    #pragma unroll
    for (int i=0;i<112;i++) cute::warpgroup_fence_operand(tmp[i]);
    cute::warpgroup_arrive();
    #pragma unroll
    for (int k=0;k<4;k++) {
        // B is a K-major view of a K16 slice in the TMA-swizzled row.
        auto b=kron_gdesc<16,1024,1>(slot+2*k);
        kron_rs<T,q>(s[k],b,tmp,k!=0,indices);
    }
    cute::warpgroup_commit_batch();
    cute::warpgroup_wait<0>();
    #pragma unroll
    for (int i=0;i<112;i++) cute::warpgroup_fence_operand(tmp[i]);

    #pragma unroll
    for (int k=0;k<q/16;k++) {
        auto* z=tmp+8*k;
        a[k]=make_uint4(pack_rn<T>(z[0],z[1]),pack_rn<T>(z[2],z[3]),pack_rn<T>(z[4],z[5]),pack_rn<T>(z[6],z[7]));
        kron_fence_a(a[k]);
    }
}

template<class T,int N>
__device__ __forceinline__ void kron_chain_outer(uint4 (&a)[14],const uint4* h,float (&d)[N/2]) {
    constexpr int q=224;
    #pragma unroll
    for (int i=0;i<N/2;i++) cute::warpgroup_fence_operand(d[i]);
    cute::warpgroup_arrive();
    #pragma unroll
    for (int k=0;k<q/16;k++) {
        auto b=kron_gdesc<16,256,3>(h+k*q*2);
        kron_rs<T,N>(a[k],b,d,k!=0,std::make_index_sequence<N/2>{});
    }
    cute::warpgroup_commit_batch();
    cute::warpgroup_wait<0>();
    #pragma unroll
    for (int i=0;i<N/2;i++) cute::warpgroup_fence_operand(d[i]);
}

} // namespace fhad::sm90a
