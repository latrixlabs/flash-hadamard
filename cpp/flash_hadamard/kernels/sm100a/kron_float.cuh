#pragma once
#include "mma_primitives.cuh"

namespace fhad::sm100a::kron {

// Split H_N into independent high P and low L axes. A producer holds the
// P dimension in registers; a consumer subwarp owns L contiguous floats
// for each of R output chunks. The dense dot product is entirely FP32
// (neither a downcast nor a double accumulator is needed).
__device__ __forceinline__ void pair4(float4& a,float4& b) {
    float4 s={a.x+b.x,a.y+b.y,a.z+b.z,a.w+b.w};
    b={a.x-b.x,a.y-b.y,a.z-b.z,a.w-b.w}; a=s;
}

__device__ __forceinline__ float4 mac4(float4 a,float h,float4 c) {
    return {fmaf(a.x,h,c.x),fmaf(a.y,h,c.y),fmaf(a.z,h,c.z),fmaf(a.w,h,c.w)};
}

template<int L>
__device__ __forceinline__ float4 warp_low(float4 a,int lane,float scale) {
    float x=a.x+a.y,y=a.x-a.y,z=a.z+a.w,w=a.z-a.w;
    a={x+z,y+w,x-z,y-w};
    const unsigned mask=(~0u>>(32-L/4))<<((threadIdx.x%32)&~(L/4-1));
    #pragma unroll
    for (int s=1;s<L/4;s*=2) {
        float sign=(lane&s) ? -1.f : 1.f;
        a.x=fmaf(sign,a.x,__shfl_xor_sync(mask,a.x,s));
        a.y=fmaf(sign,a.y,__shfl_xor_sync(mask,a.y,s));
        a.z=fmaf(sign,a.z,__shfl_xor_sync(mask,a.z,s));
        a.w=fmaf(sign,a.w,__shfl_xor_sync(mask,a.w,s));
    }
    return {a.x*scale,a.y*scale,a.z*scale,a.w*scale};
}

// float4 is the aligned full-row IO policy; a scalar IO type handles a
// truncated row (and arbitrary alignment/row pitch) without vector reads
// across its end. Both policies publish exactly the same FP32 tile.
template<class IO>
__device__ __forceinline__ float4 read4(const IO* x,int i,int dim) {
    if constexpr(std::is_same_v<IO,float4>) return x[i];
    else {
        int j=4*i;
        return {j<dim ? float(x[j]) : 0.f, j+1<dim ? float(x[j+1]) : 0.f,
                j+2<dim ? float(x[j+2]) : 0.f, j+3<dim ? float(x[j+3]) : 0.f};
    }
}

template<class IO>
__device__ __forceinline__ void write4(IO* y,int i,int dim,float4 a) {
    if constexpr(std::is_same_v<IO,float4>) y[i]=a;
    else {
        int j=4*i;
        if(j<dim) y[j]=IO(a.x);
        if(j+1<dim) y[j+1]=IO(a.y);
        if(j+2<dim) y[j+2]=IO(a.z);
        if(j+3<dim) y[j+3]=IO(a.w);
    }
}

template<int Q,int N,int Threads,int R,int B,class IO=float4>
__global__ __launch_bounds__(Threads) void float_rows(const IO* x,IO* y,const float* h,
                                                        bool tr,float scale,int64_t xs,int64_t ys,int dim) {
    constexpr int L=N<128 ? N : 128, sub=L/4, P=N/L, SP=P/B, H=N/4;
    constexpr int cells=Q*sub, per_thr=(cells+Threads-1)/Threads;
    constexpr bool cache=Q<=40;
    static_assert(P%B==0 && Q%R==0 && sub<=32 && sub>0);
    extern __shared__ float4 fsm[];
    __shared__ float weights[cache ? Q*Q : 1];
    int t=threadIdx.x,l=t%sub;
    x+=int64_t(blockIdx.x)*xs; y+=int64_t(blockIdx.x)*ys;
    if constexpr (cache) {
        for(int i=t;i<Q*Q;i+=Threads) weights[i]=h[tr ? (i%Q)*Q+i/Q : i];
    }
    // For very wide rows only one slab of high-axis ranks is published
    // at a time. Retain the rest locally: no second pass over the input.
    float4 kept[per_thr][B==1 ? 1 : P-SP];
    #pragma unroll
    for (int j=0;j<per_thr;j++) {
        int cell=j*Threads+t;
        if (cell<cells) {
            int chunk=cell/sub;
            float4 v[P];
            #pragma unroll
            for (int p=0;p<P;p++) v[p]=read4(x,chunk*H+p*sub+l,dim);
            #pragma unroll
            for (int s=1;s<P;s*=2) {
                #pragma unroll
                for (int i=0;i<P;i++) if (!(i&s)) pair4(v[i],v[i+s]);
            }
            #pragma unroll
            for (int p=0;p<SP;p++) fsm[(chunk*SP+p)*sub+l]=v[p];
            #pragma unroll
            for (int p=SP;p<P;p++) kept[j][p-SP]=v[p];
        }
    }
    #pragma unroll
    for (int slab=0;slab<B;slab++) {
        if (slab>0) {
            __syncthreads();
            #pragma unroll
            for (int j=0;j<per_thr;j++) {
                int cell=j*Threads+t;
                if (cell<cells) {
                    #pragma unroll
                    for (int p=0;p<SP;p++) fsm[((cell/sub)*SP+p)*sub+l]=kept[j][(slab-1)*SP+p];
                }
            }
        }
        __syncthreads();
        // Tile R adjacent outputs, with four columns per lane. All lanes
        // share a coefficient. All R outputs reuse the same loaded B vector.
        for (int tile=t/sub;tile<(Q/R)*SP;tile+=Threads/sub) {
            int rank=tile%SP, m=(tile/SP)*R;
            float4 acc[R]={};
            #pragma unroll 4
            for (int k=0;k<Q;k++) {
                float4 a=fsm[(k*SP+rank)*sub+l];
                #pragma unroll
                for (int i=0;i<R;i++) {
                    float c;
                    if constexpr (cache) c=weights[(m+i)*Q+k];
                    else c=h[tr ? k*Q+m+i : (m+i)*Q+k];
                    acc[i]=mac4(a,c,acc[i]);
                }
            }
            #pragma unroll
            for (int i=0;i<R;i++) write4(y,(m+i)*H+(slab*SP+rank)*sub+l,dim,warp_low<L>(acc[i],l,scale));
        }
    }
}

template<int Q,int N,int Threads=256,int R=4,int B=1,class IO=float4>
cudaError_t simt(const HadamardKronDesc& d,cudaStream_t stream) {
    constexpr int bytes=Q*N*4/B, stat=(Q<=40 ? Q*Q : 1)*4;
    static_assert(bytes+stat<=224*1024);
    auto kernel=float_rows<Q,N,Threads,R,B,IO>;
    if constexpr(bytes+stat>48*1024) {
        auto err=cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
        if(err!=cudaSuccess) return err;
    }
    constexpr int unit=std::is_same_v<IO,float4> ? 4 : 1;
    kernel<<<int(d.rows),Threads,bytes,stream>>>(static_cast<const IO*>(d.x_ptr),static_cast<IO*>(d.out_ptr),
        d.hq_f32_ptr,d.transpose,d.scale,d.x_row_stride/unit,d.out_row_stride/unit,int(d.dim));
    return cudaGetLastError();
}

} // namespace fhad::sm100a::kron
