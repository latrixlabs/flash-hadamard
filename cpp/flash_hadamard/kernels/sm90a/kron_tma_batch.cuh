#pragma once
#include "kron_wg.cuh"
#include <cute/arch/mma_sm90_gmma_ext.hpp>
#include <cuda.h>

namespace fhad::sm90a {

// One tensor box is a half-panel from all Q chunks of B adjacent rows.
// TMA supplies zero chunks at the K tail (also suppressing the
// corresponding store), and unswizzles and scatters the results back into
// the right half of each chunk. No padded/reshaped tensor in global memory.
template<int Q> inline constexpr int panel_k = (Q+15)/16*16;

template<int Q,int B>
inline CUresult kron_panel_map(CUtensorMap& map,void* p,int64_t rows) {
    const cuuint64_t dims[]={128,Q,cuuint64_t(rows)}, strides[]={256,Q*256};
    const cuuint32_t box[]={64,panel_k<Q>,B}, steps[]={1,1,1};
    return cuTensorMapEncodeTiled(&map,CU_TENSOR_MAP_DATA_TYPE_UINT16,3,p,dims,strides,box,steps,
             CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_NONE,
             CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

template<class T,int N,size_t... I>
__device__ __forceinline__ void kron_panel_mma(uint64_t a,uint64_t b,float (&d)[N/2],bool add,
                                        std::index_sequence<I...>) {
    using namespace cute::SM90::GMMA;
    auto s=add ? ScaleOut::One : ScaleOut::Zero;
    static_assert(N==80 || N==128);
    if constexpr (N==80) {
        if constexpr (std::is_same_v<T,__half>) MMA_64x80x16_F32F16F16_SS<Major::MN,Major::K>::fma(a,b,d[I]...,s);
        else MMA_64x80x16_F32BF16BF16_SS<Major::MN,Major::K>::fma(a,b,d[I]...,s);
    } else {
        if constexpr (std::is_same_v<T,__half>) MMA_64x128x16_F32F16F16_SS<Major::MN,Major::K>::fma(a,b,d[I]...,s);
        else MMA_64x128x16_F32BF16BF16_SS<Major::MN,Major::K>::fma(a,b,d[I]...,s);
    }
}

template<int K,int B>
__device__ __forceinline__ void kron_batch_load(const CUtensorMap* map,uint4* dst,unsigned bar,int r) {
    constexpr int panel=B*K*8;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar),"n"(2*panel*16) : "memory");
    #pragma unroll
    for (int p=0;p<2;p++) {
        unsigned sm=uint32_t(__cvta_generic_to_shared(dst+p*panel));
        asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1,{%2,0,%3}], [%4];"
                     :: "r"(sm),"l"(map),"r"(64*p),"r"(r),"r"(bar) : "memory");
    }
}

template<int K,int B>
__device__ __forceinline__ void kron_batch_store(const CUtensorMap* map,const uint4* src,int r) {
    constexpr int panel=B*K*8;
    #pragma unroll
    for (int p=0;p<2;p++) {
        unsigned sm=uint32_t(__cvta_generic_to_shared(src+p*panel));
        asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0,{%1,0,%2}], [%3];"
                     :: "l"(map),"r"(64*p),"r"(r),"r"(sm) : "memory");
    }
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}

template<class T,int K,int M,int B>
__device__ __forceinline__ void kron_compute_panels(uint4* row,const uint4* h,int wg,float scale) {
    constexpr int panel=B*K*8;
    int tid=threadIdx.x%128, lane=tid%32;
    auto h0=h_fragment<T,true,false>(lane), h1=kron_inner_h1<T,128>(lane);
    // Logical warp packets span both half-panels. During the FWHT each
    // lane reads and overwrites only its own SW128 packet locations.
    #pragma unroll 2
    for (int i=tid;i<K*16;i+=128) {
        int c=i/16, p=i/8%2;
        int idx=p*panel+c*8+((i%8)^(c%8));
        float v[8];
        warp_tile256<T>(row[idx],h0,h1,v);
        row[idx]=pack_scaled<T>(v,16.f/128.f);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("bar.sync %0,128;" :: "r"(wg+1) : "memory");

    float d[2][K/2]={};
    #pragma unroll
    for (int p=0;p<2;p++) {
        #pragma unroll
        for (int i=0;i<K/2;i++) cute::warpgroup_fence_operand(d[p][i]);
    }
    cute::warpgroup_arrive();
    #pragma unroll
    for (int k=0;k<K/16;k++) {
        auto b=kron_gdesc<16,256,3>(h+k*(M*2));
        #pragma unroll
        for (int p=0;p<2;p++) {
            auto a=kron_gdesc<K*128,1024,1>(row+p*panel+k*(16*8));
            kron_panel_mma<T,K>(a,b,d[p],k!=0,std::make_index_sequence<K/2>{});
        }
    }
    cute::warpgroup_commit_batch();
    cute::warpgroup_wait<0>();
    #pragma unroll
    for (int p=0;p<2;p++) {
        #pragma unroll
        for (int i=0;i<K/2;i++) cute::warpgroup_fence_operand(d[p][i]);
    }
    asm volatile("bar.sync %0,128;" :: "r"(wg+1) : "memory");
    // Transpose accumulator quadrants into the same SW128 panels. Their
    // contents are not used by another row's MMA.
    #pragma unroll
    for (int p=0;p<2;p++) {
        #pragma unroll
        for (int b=0;b<K/16;b++) {
            float* z=d[p]+8*b;
            auto u=make_uint4(pack_rn<T>(z[0]*scale,z[1]*scale),pack_rn<T>(z[2]*scale,z[3]*scale),
                              pack_rn<T>(z[4]*scale,z[5]*scale),pack_rn<T>(z[6]*scale,z[7]*scale));
            int c=16*b+(lane%8)+(lane/16)*8;
            int packet=(tid/32)*2+(lane/8)%2;
            unsigned addr=uint32_t(__cvta_generic_to_shared(row+p*panel+c*8+(packet^(c%8))));
            asm volatile("stmatrix.sync.aligned.x4.trans.m8n8.shared.b16 [%0], {%1,%2,%3,%4};"
                         :: "r"(addr),"r"(u.x),"r"(u.y),"r"(u.z),"r"(u.w) : "memory");
        }
    }
}

template<class T,int Q,int B>
__global__ __launch_bounds__(B*128) void kron_batch128(const __grid_constant__ CUtensorMap xm,
        const __grid_constant__ CUtensorMap ym,const unsigned short* h,bool tr,int64_t count,float scale) {
    constexpr int K=panel_k<Q>, M=(Q+63)/64*64;
    constexpr int tile=2*B*K*8;
    extern __shared__ __align__(1024) char panel_smem[];
    uint4* weights=reinterpret_cast<uint4*>(panel_smem);
    uint4* slots=weights+M*K/8;
    __shared__ unsigned long long barriers[2];
    unsigned bar=uint32_t(__cvta_generic_to_shared(barriers));
    int64_t row=int64_t(blockIdx.x)*B, step=int64_t(gridDim.x)*B;
    int wg=threadIdx.x/128;
    if (threadIdx.x==0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(bar) : "memory");
        asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(bar+8) : "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        kron_batch_load<K,B>(&xm,slots,bar,int(row));
    }
    kron_weight_panel<Q,M>(weights,h,tr);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    for (unsigned cycle=0;row<count;cycle++,row+=step) {
        int side=cycle%2;
        // The other slot was most recently the source of a TMA store.
        // Only the issuing thread needs to wait for that read to complete.
        if (threadIdx.x==0 && row+step<count) {
            asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
            kron_batch_load<K,B>(&xm,slots+(side^1)*tile,bar+(side^1)*8,int(row+step));
        }
        unsigned done;
        do {
            asm volatile("{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[%1],%2; selp.u32 %0,1,0,p;}"
                         : "=r"(done) : "r"(bar+side*8),"r"((cycle/2)&1) : "memory");
        } while (!done);
        __syncwarp();
        uint4* slot=slots+side*tile;
        kron_compute_panels<T,K,M,B>(slot+wg*K*8,weights,wg,scale);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();
        if (threadIdx.x==0) kron_batch_store<K,B>(&ym,slot,int(row));
    }
    if (threadIdx.x==0) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
}

template<class T,int Q,int B,int CtasPerSm>
cudaError_t kron_panel_batch(const HadamardKronDesc& d,cudaStream_t stream) {
    alignas(64) CUtensorMap xm,ym;
    if (kron_panel_map<Q,B>(xm,const_cast<void*>(d.x_ptr),d.rows)!=CUDA_SUCCESS ||
        kron_panel_map<Q,B>(ym,d.out_ptr,d.rows)!=CUDA_SUCCESS) return cudaErrorNotSupported;
    constexpr int bytes=sizeof(T)*panel_k<Q>*(((Q+63)/64)*64+2*B*128);
    auto err=cudaFuncSetAttribute(kron_batch128<T,Q,B>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
    if (err!=cudaSuccess) return err;
    int device,sms;
    err=cudaGetDevice(&device); if (err!=cudaSuccess) return err;
    err=cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,device); if (err!=cudaSuccess) return err;
    int grid=std::min(grid_size(1+(d.rows-1)/B),sms*CtasPerSm);
    kron_batch128<T,Q,B><<<grid,B*128,bytes,stream>>>(xm,ym,static_cast<const unsigned short*>(d.hq_native_ptr),
                                                   d.transpose,d.rows,d.scale*128.f);
    return cudaGetLastError();
}

} // namespace fhad::sm90a
