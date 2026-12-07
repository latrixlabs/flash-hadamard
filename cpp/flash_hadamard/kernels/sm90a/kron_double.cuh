#pragma once
#include "simt_radix.cuh"

namespace fhad::sm90a {

// A native FP32 FWHT and an FP64 Tensor Core dot: both TC inputs are
// exact promotions from float, including the caller-provided weights.
// No restriction to sign matrices, nor truncation of input mantissas.
template<int Q>
__device__ __forceinline__ double kron_coef(const float* h,int r,int k,bool tr) {
    if (r>=Q || k>=Q) return 0.;
    return double(h[tr ? k*Q+r : r*Q+k]);
}

__device__ __forceinline__ void kron_dmma(double4& d,double4 a,double b0,double b1) {
    asm("mma.sync.aligned.m16n8k8.row.col.f64.f64.f64.f64 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+d"(d.x),"+d"(d.y),"+d"(d.z),"+d"(d.w)
        : "d"(a.x),"d"(a.y),"d"(a.z),"d"(a.w),"d"(b0),"d"(b1));
}

template<int Q,int N,int W,int J>
__global__ __launch_bounds__(W*32) void kron_dtile(const float4* x,float4* y,const float* h,
                                                    bool tr,float scale) {
    constexpr int sub=16, pitch=N/4, sp=pitch+1;
    constexpr int strips=N/(16*J);
    extern __shared__ float4 ds[];
    int lane=threadIdx.x&31, g=lane>>2, t=lane&3;
    int64_t base=int64_t(blockIdx.x)*(Q*pitch);
    for (int c=threadIdx.x/sub;c<Q;c+=W*32/sub) {
        int j=lane&(sub-1);
        group_finish<N,sub>(x+base+c*pitch+j,ds+c*sp+j,1.f,0xffffffffu);
    }
    __syncthreads();
    for (int tile=threadIdx.x/32;tile<((Q+15)/16)*strips;tile+=W) {
        int m=(tile/strips)*16+g, col=(tile%strips)*(16*J);
        double4 d[J][2]={};
        #pragma unroll
        for (int k=0;k<Q;k+=8) {
            double4 a=make_double4(kron_coef<Q>(h,m,k+t,tr),kron_coef<Q>(h,m+8,k+t,tr),
                                   kron_coef<Q>(h,m,k+t+4,tr),kron_coef<Q>(h,m+8,k+t+4,tr));
            const float* src=reinterpret_cast<const float*>(ds)+col+(g/2)*4+(g&1);
            const float* lo=src+min(k+t,Q-1)*(sp*4);
            const float* hi=src+min(k+t+4,Q-1)*(sp*4);
            #pragma unroll
            for (int j=0;j<J;j++) {
                kron_dmma(d[j][0],a,double(lo[16*j]),double(hi[16*j]));
                kron_dmma(d[j][1],a,double(lo[16*j+2]),double(hi[16*j+2]));
            }
        }
        #pragma unroll
        for (int j=0;j<J;j++) {
            int i=m*pitch+(col/4)+4*j+t;
            double4 lo=d[j][0], hi=d[j][1];
            if (m<Q) y[base+i]=make_float4(float(lo.x)*scale,float(lo.y)*scale,float(hi.x)*scale,float(hi.y)*scale);
            if (m+8<Q) y[base+i+8*pitch]=make_float4(float(lo.z)*scale,float(lo.w)*scale,float(hi.z)*scale,float(hi.w)*scale);
        }
    }
}

template<int Q,int N,int W,int J>
cudaError_t kron_double_tile(const HadamardKronDesc& d,cudaStream_t stream) {
    constexpr int bytes=sizeof(float4)*Q*(N/4+1);
    if constexpr (bytes>48*1024) {
        auto e=cudaFuncSetAttribute(kron_dtile<Q,N,W,J>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
        if (e!=cudaSuccess) return e;
    }
    kron_dtile<Q,N,W,J><<<int(d.rows),32*W,bytes,stream>>>(static_cast<const float4*>(d.x_ptr),
        static_cast<float4*>(d.out_ptr),d.hq_f32_ptr,d.transpose,d.scale);
    return cudaGetLastError();
}

} // namespace fhad::sm90a
