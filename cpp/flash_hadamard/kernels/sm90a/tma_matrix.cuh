#pragma once
#include "mma_warp.cuh"

namespace fhad::sm90a {

template<class T,int Low,int Warps>
__global__ __launch_bounds__(Warps*32) void tma_h16(const uint4* x,uint4* y,float scale) {
    extern __shared__ uint4 rowbuf[];
    __shared__ unsigned long long ready;
    constexpr int pitch=Low/8, sp=pitch+1;
    int64_t base=int64_t(blockIdx.x)*16*pitch;
    unsigned bar=static_cast<unsigned>(__cvta_generic_to_shared(&ready));
    if (threadIdx.x==0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar) : "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar),"r"(16*Low*2) : "memory");
        #pragma unroll
        for (int r=0;r<16;++r) {
            unsigned dst=static_cast<unsigned>(__cvta_generic_to_shared(rowbuf+r*sp));
            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                :: "r"(dst),"l"(x+base+r*pitch),"r"(Low*2),"r"(bar) : "memory");
        }
    }
    __syncthreads();
    unsigned done;
    do {
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0; selp.u32 %0, 1, 0, p; }"
                     : "=r"(done) : "r"(bar) : "memory");
    } while (!done);
    __syncwarp();
    int warp=threadIdx.x/32,lane=threadIdx.x%32;
    uint4 h=h_fragment<T,true,false>(lane);
    // All four submatrices have row-major storage. LDSM.T places K in
    // the MMA B pair/quad coordinates. STSM writes the D row/column
    // coordinates back without a lane wise shuffle or PRMT.
    for (int strip=warp; strip<Low/16; strip+=Warps) {
        unsigned addr=static_cast<unsigned>(__cvta_generic_to_shared(rowbuf+(lane%16)*sp+strip*2+lane/16));
        uint4 b;
        asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(b.x),"=r"(b.y),"=r"(b.z),"=r"(b.w) : "r"(addr) : "memory");
        QuadF d0=left_mma<T>(h,b.x,b.y), d1=left_mma<T>(h,b.z,b.w);
        uint4 d=make_uint4(pack_rn<T>(d0.x,d0.y),pack_rn<T>(d0.z,d0.w),
                           pack_rn<T>(d1.x,d1.y),pack_rn<T>(d1.z,d1.w));
        __syncwarp(); // protect in-place matrix store vs peer lanes' reads
        asm volatile("stmatrix.sync.aligned.x4.m8n8.shared.b16 [%0], {%1,%2,%3,%4};"
            :: "r"(addr),"r"(d.x),"r"(d.y),"r"(d.z),"r"(d.w) : "memory");
    }
    __syncthreads();
    for (int slab=warp;slab<16;slab+=Warps)
        warp_finish<T,Low>(rowbuf+slab*sp+lane,y+base+slab*pitch+lane,scale);
}

template<class T,int Low,int Warps>
cudaError_t tma_tiles(const HadamardPow2Desc& d,cudaStream_t stream) {
    constexpr int bytes=16*(Low/8+1)*sizeof(uint4);
    if constexpr (bytes>48*1024-8) {
        auto e=cudaFuncSetAttribute(tma_h16<T,Low,Warps>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
        if (e!=cudaSuccess) return e;
    }
    tma_h16<T,Low,Warps><<<int(d.rows),32*Warps,bytes,stream>>>(static_cast<const uint4*>(d.x_ptr),
            static_cast<uint4*>(d.out_ptr),d.scale*256.f);
    return cudaGetLastError();
}

} // namespace fhad::sm90a
