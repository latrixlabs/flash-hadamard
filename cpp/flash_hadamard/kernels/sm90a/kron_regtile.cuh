#pragma once
#include "kron_tile.cuh"

namespace fhad::sm90a {

// A partial 8-wide K panel has no high half. Two transposed 8x8
// matrices are adjacent *planes*, rather than low/high K for one plane.
__device__ __forceinline__ uint2 kron_bfrag8(const unsigned* p) {
    uint2 b;
    unsigned addr=static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0,%1}, [%2];"
        : "=r"(b.x),"=r"(b.y) : "r"(addr));
    return b;
}

template<class T>
__device__ __forceinline__ void kron_mma8(QuadF& d,uint4 a,unsigned b) {
    if constexpr (std::is_same_v<T,__half>)
        asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
            : "+f"(d.x),"+f"(d.y),"+f"(d.z),"+f"(d.w) : "r"(a.x),"r"(a.y),"r"(b));
    else
        asm("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
            : "+f"(d.x),"+f"(d.y),"+f"(d.z),"+f"(d.w) : "r"(a.x),"r"(a.y),"r"(b));
}

// In the small-rank prefill case a warp can retain the entire K extent of
// its A tile in registers. Give it a fixed M block for the CTA's lifetime:
// resident blocks need not reload (or transpose) coefficients on each row.
template<class T,int Q,int N,int W,int J>
__global__ __launch_bounds__(W*32) void kron_reg_rows(const uint4* x,uint4* y,const unsigned short* h,
                                                       bool tr,float scale,int64_t rows) {
    constexpr int ms=(Q+15)/16, ks=(Q+15)/16, strips=N/(32*J);
    static_assert(W%ms==0 && strips%(W/ms)==0 && Q%4==0);
    constexpr int pitch=N/8, sp=pitch+4, plane=Q*sp;
    extern __shared__ __align__(16) unsigned rpairs[];
    int lane=threadIdx.x&31, warp=threadIdx.x/32;
    int m=16*(warp/(W/ms))+lane/4, t=lane&3;
    uint4 weights[ks];
    #pragma unroll
    for (int k=0;k<ks;k++) weights[k]=kron_hfrag<Q>(h,m,k*16+2*t,tr);

    for (int64_t row=blockIdx.x;row<rows;row+=gridDim.x) {
        int64_t base=row*(Q*pitch);
        kron_inner<T,Q,N,W>(x+base,rpairs);
        __syncthreads();
        #pragma unroll 1
        for (int strip=warp%(W/ms);strip<strips;strip+=W/ms) {
            int col=strip*(J*4);
            QuadF d[J][4]={};
            #pragma unroll
            for (int k=0;k<ks-(Q%16==4);k++) {
                const unsigned* ptr=rpairs+min(16*k+(lane&15),Q-1)*sp+(lane>>4)*plane+col;
                #pragma unroll
                for (int j=0;j<J;j++) {
                    uint4 b0=kron_bfrag(ptr+j*4), b1=kron_bfrag(ptr+2*plane+j*4);
                    kron_mma<T>(d[j][0],weights[k],b0.x,b0.y); kron_mma<T>(d[j][1],weights[k],b0.z,b0.w);
                    kron_mma<T>(d[j][2],weights[k],b1.x,b1.y); kron_mma<T>(d[j][3],weights[k],b1.z,b1.w);
                }
            }
            if constexpr (Q%16==4) {
                // Last four rows repeat for k in [4,8); corresponding A
                // columns are zero. No shared reads past the packed tile.
                auto ptr=rpairs+(Q-4+(lane&3))*sp+((lane>>3)&1)*plane+col;
                #pragma unroll
                for (int j=0;j<J;j++) {
                    auto b0=kron_bfrag8(ptr+j*4), b1=kron_bfrag8(ptr+2*plane+j*4);
                    kron_mma8<T>(d[j][0],weights[ks-1],b0.x); kron_mma8<T>(d[j][1],weights[ks-1],b0.y);
                    kron_mma8<T>(d[j][2],weights[ks-1],b1.x); kron_mma8<T>(d[j][3],weights[ks-1],b1.y);
                }
            }
            #pragma unroll
            for (int j=0;j<J;j++) {
                int dst=m*pitch+col+j*4+t;
                if (m<Q) y[base+dst]=kron_pack_d<T,false>(d[j],scale);
                if (m+8<Q) y[base+dst+pitch*8]=kron_pack_d<T,true>(d[j],scale);
            }
        }
        __syncthreads(); // readers must finish before the next producer tile
    }
}

template<class T,int Q,int N,int W,int J>
cudaError_t kron_register_tiles(const HadamardKronDesc& d,cudaStream_t stream) {
    constexpr int bytes=4*sizeof(unsigned)*Q*(N/8+4);
    auto kernel=kron_reg_rows<T,Q,N,W,J>;
    if constexpr (bytes>48*1024) {
        auto err=cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
        if (err!=cudaSuccess) return err;
    }
    int device,sms,occ;
    auto status=cudaGetDevice(&device);
    if (status!=cudaSuccess) return status;
    status=cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,device);
    if (status!=cudaSuccess) return status;
    status=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ,kernel,W*32,bytes);
    if (status!=cudaSuccess) return status;
    int grid=std::min(int(d.rows),sms*occ);
    auto x=static_cast<const uint4*>(d.x_ptr);
    auto y=static_cast<uint4*>(d.out_ptr);
    auto h=static_cast<const unsigned short*>(d.hq_native_ptr);
    bool tr=d.transpose;
    float scale=d.scale*N;
    int64_t rows=d.rows;
    void* args[]={&x,&y,&h,&tr,&scale,&rows};
    return cudaLaunchKernel(kernel,dim3(grid),dim3(W*32),args,bytes,stream);
}

} // namespace fhad::sm90a
