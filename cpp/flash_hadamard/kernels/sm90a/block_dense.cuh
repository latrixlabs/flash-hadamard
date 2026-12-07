#pragma once

#include "mma_warp.cuh"

namespace fhad::sm90a {

// One warp multiplies 16 independent input blocks by M^T. Map a lane
// (g=lane/4,t=lane%4) to a *contiguous* N/4-element vector of row g (and
// row g+8). Rather than rearranging all the activations into conventional
// MMA K order, change the order of the small weight fragment that we
// keep in registers across tiles. The D layout is already right for STG.
template<int N>
using BlockVec = std::conditional_t<N==32,uint4,uint2>;

template<int N, bool Tr>
__device__ __forceinline__ BlockVec<N> weight_words(const void* mat,int out,int t) {
    constexpr int V=N/4;
    if constexpr (!Tr) {
        return static_cast<const BlockVec<N>*>(mat)[out*4+t];
    } else {
        const auto* h=static_cast<const unsigned short*>(mat)+(t*V)*N+out;
        BlockVec<N> v;
        v.x=unsigned(h[0*N])|(unsigned(h[1*N])<<16);
        v.y=unsigned(h[2*N])|(unsigned(h[3*N])<<16);
        if constexpr (N==32) {
            v.z=unsigned(h[4*N])|(unsigned(h[5*N])<<16);
            v.w=unsigned(h[6*N])|(unsigned(h[7*N])<<16);
        }
        return v;
    }
}

template<class T>
__device__ __forceinline__ QuadF mma_add(QuadF c,uint4 a,unsigned b0,unsigned b1) {
    if constexpr (std::is_same_v<T,__half>)
        asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+f"(c.x),"+f"(c.y),"+f"(c.z),"+f"(c.w) : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b0),"r"(b1));
    else
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+f"(c.x),"+f"(c.y),"+f"(c.z),"+f"(c.w) : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b0),"r"(b1));
    return c;
}

template<class T,int N,bool Tr,int W,int P>
__global__ __launch_bounds__(32*W) void dense_packets(const BlockVec<N>* x, BlockVec<N>* y,
                                                       const void* mat, int64_t tiles, float scale) {
    constexpr int pairs=N/8;
    int lane=threadIdx.x&31,g=lane/4,t=lane%4;
    BlockVec<N> weight[pairs];
    #pragma unroll
    for (int j=0;j<pairs;++j) {
        // The two D columns per lane are adjacent within each vector.
        int out=(g/2)*(N/4)+(g&1)+2*j;
        weight[j]=weight_words<N,Tr>(mat,out,t);
    }
    int64_t start=int64_t(blockIdx.x)*W*P + threadIdx.x/32;
    #pragma unroll
    for (int i=0;i<P;++i) {
        int64_t tile=start+i*W;
        if (tile>=tiles) return;
        int64_t pos=tile*64+lane;
        auto p=x[pos], q=x[pos+32];
        unsigned lo[pairs],hi[pairs];
        #pragma unroll
        for (int j=0;j<pairs;++j) {
            auto w=weight[j];
            QuadF c=left_mma<T>(make_uint4(p.x,q.x,p.y,q.y),w.x,w.y);
            if constexpr (N==32) c=mma_add<T>(c,make_uint4(p.z,q.z,p.w,q.w),w.z,w.w);
            lo[j]=pack_rn<T>(c.x*scale,c.y*scale);
            hi[j]=pack_rn<T>(c.z*scale,c.w*scale);
        }
        if constexpr (N==32) {
            y[pos]=make_uint4(lo[0],lo[1],lo[2],lo[3]);
            y[pos+32]=make_uint4(hi[0],hi[1],hi[2],hi[3]);
        } else {
            y[pos]=make_uint2(lo[0],lo[1]);
            y[pos+32]=make_uint2(hi[0],hi[1]);
        }
    }
}

template<class T,int N>
cudaError_t launch_dense_packets(const BlockHadamardDesc& d,cudaStream_t stream) {
    constexpr int W=4,P=8;
    int64_t tiles=d.num_blocks/16;
    int grid=1+(tiles-1)/(W*P);
    auto* x=static_cast<const BlockVec<N>*>(d.x_ptr);
    auto* y=static_cast<BlockVec<N>*>(d.out_ptr);
    if (d.transpose) dense_packets<T,N,true,W,P><<<grid,32*W,0,stream>>>(x,y,d.mat_native_ptr,tiles,d.scale);
    else dense_packets<T,N,false,W,P><<<grid,32*W,0,stream>>>(x,y,d.mat_native_ptr,tiles,d.scale);
    return cudaGetLastError();
}

} // namespace fhad::sm90a
