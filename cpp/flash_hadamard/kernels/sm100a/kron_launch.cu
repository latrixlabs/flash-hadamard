// sm_100a: single-CTA Kronecker transforms, no cluster or FP64 dependency.
#include "backend_registry.h"
#include "sm100a/kron_native.cuh"
#include "sm100a/kron_float.cuh"

namespace fhad::sm100a {
namespace {

template<class T>
__global__ void shared_row(const __grid_constant__ HadamardKronDesc d) {
    extern __shared__ float tile[];
    const int n=d.inner_pow2, dim=int(d.padded_dim);
    for (int64_t row=blockIdx.x;row<d.rows;row+=gridDim.x) {
        auto x=static_cast<const T*>(d.x_ptr)+row*d.x_row_stride;
        auto y=static_cast<T*>(d.out_ptr)+row*d.out_row_stride;
        for (int a=threadIdx.x;a<dim;a+=blockDim.x) tile[a]=a<d.dim ? float(x[a]) : 0.f;
        __syncthreads();
        for (int s=1;s<n;s*=2) {
            for (int a=threadIdx.x;a<dim/2;a+=blockDim.x) {
                int lo=(a&~(s-1))*2+(a&(s-1)), hi=lo+s;
                float u=tile[lo],v=tile[hi]; tile[lo]=u+v; tile[hi]=u-v;
            }
            __syncthreads();
        }
        for (int a=threadIdx.x;a<d.dim;a+=blockDim.x) {
            int m=a/n, j=a&(n-1);
            float sum=0;
            for (int k=0;k<d.q;k++) {
                int64_t coeff=d.transpose ? int64_t(k)*d.q+m : int64_t(m)*d.q+k;
                sum=fmaf(d.hq_f32_ptr[coeff],tile[k*n+j],sum);
            }
            y[a]=T(sum*d.scale);
        }
        __syncthreads();
    }
}

template<class T>
cudaError_t launch_typed(const HadamardKronDesc& d,cudaStream_t stream) {
    bool aligned=d.dim==d.padded_dim && d.rows<=INT32_MAX &&
        !((uintptr_t(d.x_ptr)|uintptr_t(d.out_ptr))&15) &&
        !((d.x_row_stride|d.out_row_stride)%(16/sizeof(T)));
    int q=d.q,n=d.inner_pow2;
    if (aligned) {
        if constexpr (std::is_same_v<T,float>) {
            if (q==12 && n==1024) return kron::simt<12,1024,768,4,1>(d,stream);
            if (q==20 && n==1024) return kron::simt<20,1024,640,4,1>(d,stream);
            if (q==28 && n==512) return kron::simt<28,512,896,4,1>(d,stream);
            if (q==28 && n==1024) return kron::simt<28,1024,896,4,1>(d,stream);
            if (q==36 && n==512) return kron::simt<36,512,576,4,1>(d,stream);
            if (q==40 && n==1024) return kron::simt<40,1024,640,4,1>(d,stream);
            if (q==76 && n==128) return kron::simt<76,128>(d,stream);
            if (q==116 && n==128) return kron::simt<116,128>(d,stream);
            if (q==224 && n==64) return kron::simt<224,64>(d,stream);
        } else if (d.hq_native_ptr && !(uintptr_t(d.hq_native_ptr)&3)) {
            if (q==12 && n==1024) return kron::native<T,12,1024,8,2,true,true>(d,stream);
            if (q==20 && n==1024) return kron::native<T,20,1024,4,2,true,true>(d,stream);
            if (q==28 && n==512) return kron::native<T,28,512,4,2,true,true>(d,stream);
            if (q==28 && n==1024) return kron::native<T,28,1024,4,2,true,true>(d,stream);
            if (q==36 && n==512) return kron::native<T,36,512,4,1,true,true>(d,stream);
            if (q==40 && n==1024) return kron::native<T,40,1024,8,2,true,true>(d,stream);
            if (q==76 && n==128) return kron::native<T,76,128,2,2,true,true>(d,stream);
            if (q==116 && n==128) return kron::native<T,116,128,2,2,true,true>(d,stream);
            if (q==224 && n==64) return kron::native<T,224,64,1,1,true,true>(d,stream);
        }
    }
    // Wide 40x1024 fits in a single 166 KiB FP32 shared tile on B200/B300
    // (228 KiB opt-in SMEM), eliminating slab carry registers and extra barriers.
    if (q==40 && n==1024 && d.rows<=INT32_MAX)
        return kron::simt<40,1024,640,4,1,T>(d,stream);
    // General scalar layouts, including a truncated/padded last chunk.
    // B200/B300 (sm_100a/sm_103a) expose up to 228 KiB opt-in SMEM (57,344 FP32 elems).
    if (d.padded_dim>224*1024/int(sizeof(float))) return cudaErrorNotSupported;
    int bytes=int(d.padded_dim)*sizeof(float);
    if (bytes>48*1024) {
        auto err=cudaFuncSetAttribute(shared_row<T>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
        if (err!=cudaSuccess) return err;
    }
    shared_row<T><<<grid_size(d.rows),256,bytes,stream>>>(d);
    return cudaGetLastError();
}

} // namespace

cudaError_t launch_hadamard_kron(const HadamardKronDesc& d,cudaStream_t stream) {
    if (!is_pow2(d.inner_pow2) || d.q < 1 || int64_t(d.q)*d.inner_pow2!=d.padded_dim ||
        d.dim<1 || d.dim>d.padded_dim || !d.hq_f32_ptr) return cudaErrorInvalidValue;
    if (d.rows<=0) return cudaSuccess;
    if (d.dtype==DType::FP32) return launch_typed<float>(d,stream);
    if (d.dtype==DType::FP16) return launch_typed<__half>(d,stream);
    if (d.dtype==DType::BF16) return launch_typed<__nv_bfloat16>(d,stream);
    return cudaErrorNotSupported;
}

} // namespace fhad::sm100a
