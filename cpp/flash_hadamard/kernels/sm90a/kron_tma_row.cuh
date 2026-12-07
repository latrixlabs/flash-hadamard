#pragma once
#include "kron_chain.cuh"
#include <cuda.h>

namespace fhad::sm90a {

// The two tensor maps address the same physical [row][chunk][j] layout.
// The load covers a full row, stores cover a panel of output chunks.
template<int Chunks>
inline CUresult kron_row_map(CUtensorMap& map,void* p,int64_t rows) {
    const cuuint64_t dims[]={64,224,cuuint64_t(rows)}, strides[]={128,224*128};
    const cuuint32_t box[]={64,Chunks,1}, steps[]={1,1,1};
    return cuTensorMapEncodeTiled(&map,CU_TENSOR_MAP_DATA_TYPE_UINT16,3,p,dims,strides,box,steps,
            CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_NONE,
            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

__device__ __forceinline__ void kron_fetch224(const CUtensorMap* map,uint4* slot,unsigned bar,int row) {
    unsigned sm=uint32_t(__cvta_generic_to_shared(slot));
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar),"n"(224*128) : "memory");
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {0,0,%2}], [%3];"
                 :: "r"(sm),"l"(map),"r"(row),"r"(bar) : "memory");
}

template<class T,int N>
__device__ __forceinline__ void kron_store_panel(uint4* out,float (&d)[N/2],float scale) {
    int tid=threadIdx.x%128,lane=tid%32;
    #pragma unroll
    for (int b=0;b<N/16;b++) {
        float* z=d+8*b;
        uint4 u=make_uint4(pack_rn<T>(z[0]*scale,z[1]*scale),pack_rn<T>(z[2]*scale,z[3]*scale),
                           pack_rn<T>(z[4]*scale,z[5]*scale),pack_rn<T>(z[6]*scale,z[7]*scale));
        int c=16*b+(lane&7)+(lane/16)*8;
        int p=(tid/32)*2+(lane/8)%2;
        unsigned addr=uint32_t(__cvta_generic_to_shared(out+c*8+(p^(c&7))));
        asm volatile("stmatrix.sync.aligned.x4.trans.m8n8.shared.b16 [%0], {%1,%2,%3,%4};"
                     :: "r"(addr),"r"(u.x),"r"(u.y),"r"(u.z),"r"(u.w) : "memory");
    }
}

template<class T,int G,int N>
__global__ __launch_bounds__(128*G) void kron_tma224(const __grid_constant__ CUtensorMap xm,
        const __grid_constant__ CUtensorMap ym,const unsigned short* h,bool tr,int64_t rows,float scale) {
    constexpr int q=224;
    static_assert(q%N==0);
    extern __shared__ __align__(1024) char ws[];
    __shared__ unsigned long long barriers[G];
    int tid=threadIdx.x%128, group=threadIdx.x/128, barid=group+1;
    uint4* weights=reinterpret_cast<uint4*>(ws);
    uint4* in=weights+q*q/8+group*((q+N)*8), *out=in+q*8;
    int64_t r=int64_t(blockIdx.x)*G+group, step=int64_t(gridDim.x)*G;
    unsigned bar=uint32_t(__cvta_generic_to_shared(barriers+group));
    if (tid==0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(bar) : "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        if (r<rows) kron_fetch224(&xm,in,bar,int(r));
    }
    kron_weight_panel<q,q>(weights,h,tr);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    for (unsigned cycle=0;r<rows;cycle++,r+=step) {
        unsigned done;
        do {
            asm volatile("{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[%1],%2; selp.u32 %0,1,0,p;}"
                         : "=r"(done) : "r"(bar),"r"(cycle&1) : "memory");
        } while (!done);
        __syncwarp();
        uint4 a[q/16];
        kron_chain_inner<T>(in,a);
        // The remainder of this row reads A exclusively from registers.
        // Refill now, in parallel with the long dense products.
        asm volatile("bar.sync %0,128;" :: "r"(barid) : "memory");
        if (tid==0 && r+step<rows) kron_fetch224(&xm,in,bar,int(r+step));
        #pragma unroll 1
        for (int col=0;col<q;col+=N) {
            float d[N/2]={};
            kron_chain_outer<T,N>(a,weights+col*2,d);
            if (tid==0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
            asm volatile("bar.sync %0,128;" :: "r"(barid) : "memory");
            kron_store_panel<T,N>(out,d,scale);
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            asm volatile("bar.sync %0,128;" :: "r"(barid) : "memory");
            if (tid==0) {
                unsigned src=uint32_t(__cvta_generic_to_shared(out));
                asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0,{0,%1,%2}], [%3];"
                             :: "l"(&ym),"r"(col),"r"(int(r)),"r"(src) : "memory");
                asm volatile("cp.async.bulk.commit_group;" ::: "memory");
            }
        }
    }
    if (tid==0) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
}

template<class T,int G,int N>
cudaError_t kron_whole224(const HadamardKronDesc& d,cudaStream_t stream) {
    alignas(64) CUtensorMap xm,ym;
    if (kron_row_map<224>(xm,const_cast<void*>(d.x_ptr),d.rows)!=CUDA_SUCCESS ||
        kron_row_map<N>(ym,d.out_ptr,d.rows)!=CUDA_SUCCESS) return cudaErrorNotSupported;
    constexpr int bytes=sizeof(T)*(224*224+G*(224+N)*64);
    auto err=cudaFuncSetAttribute(kron_tma224<T,G,N>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
    if (err!=cudaSuccess) return err;
    int device,sms;
    err=cudaGetDevice(&device); if (err!=cudaSuccess) return err;
    err=cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,device); if (err!=cudaSuccess) return err;
    int grid=std::min(grid_size((d.rows-1)/G+1),sms);
    kron_tma224<T,G,N><<<grid,G*128,bytes,stream>>>(xm,ym,static_cast<const unsigned short*>(d.hq_native_ptr),
                                                  d.transpose,d.rows,d.scale*64.f);
    return cudaGetLastError();
}

} // namespace fhad::sm90a
