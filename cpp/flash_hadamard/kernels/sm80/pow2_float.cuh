// Ampere (sm_80 A100 164 KiB SMEM & sm_86 GA102 99 KiB SMEM) FP32 Sylvester kernels.
// Adaptive SMEM:
//   - FP32 32K: 1-sweep 128 KiB on A100 sm_80, 2-sweep 64 KiB on GA102 sm_86
//   - FP32 64K: 512-thread float2 coalesced loads + st.global.cs.v4.f32 (<=128 regs, 0 spills):
//       * kFirst=16 (128 KiB, 2 balanced passes) on A100 sm_80
//       * kFirst=12 ( 96 KiB, 3 passes)           on GA102 sm_86
#pragma once
#include "mma_primitives.cuh"

namespace fhad::sm80::fp_radix {

__device__ __forceinline__ void pair(float& a, float& b) {
    float x = a + b, y = a - b;
    a = x;
    b = y;
}

template <int P>
__device__ __forceinline__ void vector_axis(float4 (&v)[P]) {
    #pragma unroll
    for (int s = 1; s < P; s *= 2) {
        #pragma unroll
        for (int i = 0; i < P; i++) {
            if (!(i & s)) {
                pair(v[i].x, v[i + s].x); pair(v[i].y, v[i + s].y);
                pair(v[i].z, v[i + s].z); pair(v[i].w, v[i + s].w);
            }
        }
    }
}

__device__ __forceinline__ float exchange(float a, float sign, int s) {
    return fmaf(a, sign, __shfl_xor_sync(0xffffffffu, a, s));
}

__device__ __forceinline__ void store_f4_cs(float4* dst, float4 v) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                 :
                 : "l"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
}

template <int L>
__device__ __forceinline__ void warp_finish(const float4* shared_in, float4* out, float scale) {
    constexpr int P = L / 128;
    int lane = threadIdx.x % 32;
    float4 v[P];
    #pragma unroll
    for (int i = 0; i < P; i++) {
        float4 a = shared_in[i * 32 + lane];
        pair(a.x, a.y); pair(a.z, a.w); pair(a.x, a.z); pair(a.y, a.w);
        v[i] = a;
    }
    vector_axis(v);
    #pragma unroll
    for (int s = 1; s < 32; s *= 2) {
        float sign = (lane & s) ? -1.f : 1.f;
        #pragma unroll
        for (int i = 0; i < P; i++) {
            v[i].x = exchange(v[i].x, sign, s); v[i].y = exchange(v[i].y, sign, s);
            v[i].z = exchange(v[i].z, sign, s); v[i].w = exchange(v[i].w, sign, s);
        }
    }
    #pragma unroll
    for (int i = 0; i < P; i++) {
        auto a = v[i];
        out[i * 32 + lane] = make_float4(a.x * scale, a.y * scale, a.z * scale, a.w * scale);
    }
}

template <int H, int L, int S>
__global__ __launch_bounds__(L / 4) void float_slab(const float4* x, float4* y, float scale) {
    constexpr int pitch = L / 4, warps = pitch / 32;
    static_assert((H % S) == 0 && (L % 128) == 0 && pitch <= 1024);
    extern __shared__ float4 buf[];
    const int t = threadIdx.x, warp = t / 32;
    x += int64_t(blockIdx.x) * (H * pitch) + t;
    y += int64_t(blockIdx.x) * (H * pitch);
    float4 v[H];
    #pragma unroll
    for (int i = 0; i < H; i++) v[i] = x[i * pitch];
    vector_axis(v);
    #pragma unroll
    for (int start = 0; start < H; start += S) {
        if (start) __syncthreads();
        #pragma unroll
        for (int j = 0; j < S; j++) buf[j * pitch + t] = v[start + j];
        __syncthreads();
        for (int j = warp; j < S; j += warps) warp_finish<L>(buf + j * pitch, y + (start + j) * pitch, scale);
    }
}

template <int H, int L, int S>
cudaError_t launch(const HadamardPow2Desc& d, cudaStream_t stream) {
    constexpr int bytes = S * L * int(sizeof(float));
    static_assert(bytes <= 128 * 1024);
    if (d.rows > INT32_MAX) return cudaErrorNotSupported;
    if constexpr (bytes > 48 * 1024) {
        auto err = cudaFuncSetAttribute(float_slab<H, L, S>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
        if (err != cudaSuccess) return err;
    }
    float_slab<H, L, S><<<int(d.rows), L / 4, bytes, stream>>>(
        static_cast<const float4*>(d.x_ptr), static_cast<float4*>(d.out_ptr), d.scale);
    return cudaGetLastError();
}

template <int L>
__global__ __launch_bounds__(128) void float_warp_rows(const float4* x, float4* y, int64_t rows, float scale) {
    constexpr int pitch = L / 4;
    const int64_t row = int64_t(blockIdx.x) * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    warp_finish<L>(x + row * pitch, y + row * pitch, scale);
}

template <int L>
cudaError_t launch_warp(const HadamardPow2Desc& d, cudaStream_t stream) {
    const int64_t blocks = (d.rows + 3) >> 2;
    if (blocks > INT32_MAX) return cudaErrorNotSupported;
    float_warp_rows<L><<<int(blocks), 128, 0, stream>>>(
        static_cast<const float4*>(d.x_ptr), static_cast<float4*>(d.out_ptr), d.rows, d.scale);
    return cudaGetLastError();
}

// Low-register H_1024 = H_2(bit 9) ⊗ H_512(bits 0..8) warp finish (<= 128 regs, 0 spills).
__device__ __forceinline__ void warp_finish_1024_lowreg_cs(
    const float4* __restrict__ shared_in,
    float4* __restrict__ out,
    float scale
) {
    const int lane = threadIdx.x & 31;
    #pragma unroll 1
    for (int h = 0; h < 2; ++h) {
        float4 v[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 a = shared_in[i * 32 + lane];
            const float4 b = shared_in[(i + 4) * 32 + lane];
            float4 r = (h == 0)
                ? make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w)
                : make_float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w);
            pair(r.x, r.y); pair(r.z, r.w); pair(r.x, r.z); pair(r.y, r.w);
            v[i] = r;
        }
        vector_axis<4>(v);
        #pragma unroll
        for (int s = 1; s < 32; s <<= 1) {
            const float sign = (lane & s) ? -1.f : 1.f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                v[i].x = exchange(v[i].x, sign, s); v[i].y = exchange(v[i].y, sign, s);
                v[i].z = exchange(v[i].z, sign, s); v[i].w = exchange(v[i].w, sign, s);
            }
        }
        const int base = h * 128;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 a = v[i];
            store_f4_cs(out + base + i * 32 + lane,
                        make_float4(a.x * scale, a.y * scale, a.z * scale, a.w * scale));
        }
    }
}

template <int kFirst>
__global__ __launch_bounds__(512) void float_full64k_512(
    const float2* __restrict__ x2,
    float4* __restrict__ y,
    float scale
) {
    static_assert(kFirst == 12 || kFirst == 16);
    constexpr int kRest = 32 - kFirst;
    extern __shared__ float4 buf[];
    auto mid2 = reinterpret_cast<float2*>(buf);

    const int t = threadIdx.x;
    const int warp = t >> 5;
    x2 += int64_t(blockIdx.x) * 32768;
    y  += int64_t(blockIdx.x) * 16384;

    float2 keep[2][kRest];
    #pragma unroll
    for (int q = 0; q < 2; ++q) {
        float2 v[32];
        #pragma unroll
        for (int i = 0; i < 32; ++i) v[i] = x2[i * 1024 + q * 512 + t];
        #pragma unroll
        for (int s = 1; s < 32; s <<= 1) {
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                if (!(i & s)) {
                    pair(v[i].x, v[i + s].x);
                    pair(v[i].y, v[i + s].y);
                }
            }
        }
        #pragma unroll
        for (int i = 0; i < kFirst; ++i) mid2[i * 1024 + q * 512 + t] = v[i];
        #pragma unroll
        for (int i = kFirst; i < 32; ++i) keep[q][i - kFirst] = v[i];
    }
    __syncthreads();

    #pragma unroll 1
    for (int i = 0; i < kFirst; ++i) {
        const float2 a = mid2[i * 1024 + t];
        const float2 b = mid2[i * 1024 + 512 + t];
        mid2[i * 1024 + t]       = make_float2(a.x + b.x, a.y + b.y);
        mid2[i * 1024 + 512 + t] = make_float2(a.x - b.x, a.y - b.y);
    }
    __syncthreads();

    for (int slab = warp; slab < kFirst * 2; slab += 16) {
        warp_finish_1024_lowreg_cs(buf + slab * 256, y + slab * 256, scale);
    }

    if constexpr (kFirst == 16) {
        // A100 sm_80: exactly 2 balanced passes (32 slabs + 32 slabs = 2 slabs/warp each)
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float2 a = keep[0][i];
            const float2 b = keep[1][i];
            mid2[i * 1024 + t]       = make_float2(a.x + b.x, a.y + b.y);
            mid2[i * 1024 + 512 + t] = make_float2(a.x - b.x, a.y - b.y);
        }
        __syncthreads();
        for (int slab = warp; slab < 32; slab += 16) {
            warp_finish_1024_lowreg_cs(buf + slab * 256, y + (32 + slab) * 256, scale);
        }
    } else {
        // GA102 sm_86: 96 KiB SMEM -> 12 + 12 + 8 rows
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 12; ++i) {
            const float2 a = keep[0][i];
            const float2 b = keep[1][i];
            mid2[i * 1024 + t]       = make_float2(a.x + b.x, a.y + b.y);
            mid2[i * 1024 + 512 + t] = make_float2(a.x - b.x, a.y - b.y);
        }
        __syncthreads();
        for (int slab = warp; slab < 24; slab += 16) {
            warp_finish_1024_lowreg_cs(buf + slab * 256, y + (24 + slab) * 256, scale);
        }

        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float2 a = keep[0][12 + i];
            const float2 b = keep[1][12 + i];
            mid2[i * 1024 + t]       = make_float2(a.x + b.x, a.y + b.y);
            mid2[i * 1024 + 512 + t] = make_float2(a.x - b.x, a.y - b.y);
        }
        __syncthreads();
        warp_finish_1024_lowreg_cs(buf + warp * 256, y + (48 + warp) * 256, scale);
    }
}

inline cudaError_t full64k(const HadamardPow2Desc& d, cudaStream_t stream) {
    if (d.rows > INT32_MAX) return cudaErrorNotSupported;
    if (sm80_has_128k_smem()) {
        constexpr int bytes = 16 * 2048 * int(sizeof(float));  // 128 KiB <= 164 KiB A100 SMEM
        auto err = cudaFuncSetAttribute(float_full64k_512<16>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
        if (err != cudaSuccess) return err;
        float_full64k_512<16><<<int(d.rows), 512, bytes, stream>>>(
            static_cast<const float2*>(d.x_ptr), static_cast<float4*>(d.out_ptr), d.scale);
        return cudaGetLastError();
    } else {
        constexpr int bytes = 12 * 2048 * int(sizeof(float));  // 96 KiB <= 99 KiB GA102 SMEM
        auto err = cudaFuncSetAttribute(float_full64k_512<12>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
        if (err != cudaSuccess) return err;
        float_full64k_512<12><<<int(d.rows), 512, bytes, stream>>>(
            static_cast<const float2*>(d.x_ptr), static_cast<float4*>(d.out_ptr), d.scale);
        return cudaGetLastError();
    }
}

}  // namespace fhad::sm80::fp_radix
