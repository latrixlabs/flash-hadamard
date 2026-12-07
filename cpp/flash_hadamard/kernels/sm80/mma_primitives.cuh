// Ampere (sm_80 A100/A30 & sm_86 RTX 3090/A6000/A40/A10) core warp-level MMA,
// vectorized load/store, radix butterfly, and cached SMEM capability primitives.
// Strictly cluster-free (cluster=1), zero TMA, zero FP64 hot loops, zero Hopper/Blackwell-only ALU.
#pragma once

#include "flash_hadamard/api.h"
#include "common/blackwell_ptx.cuh"
#include "common/swizzle_128x4.cuh"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <type_traits>

namespace fhad::sm80 {

constexpr int kWarpSize = 32;

inline bool is_pow2(int64_t v) { return v > 0 && (v & (v - 1)) == 0; }

inline int grid_size(int64_t n, int cap = 65535) {
    if (n <= 0) return 0;
    return int(n < cap ? n : cap);
}

// Lock-free cached query for A100 (sm_80, 164 KiB opt-in SMEM) vs GA102 (sm_86, 99 KiB opt-in SMEM).
// Zero hot-path CUDA driver calls; safe inside multi-arch universal fatbins (80;86;...).
inline bool sm80_has_128k_smem() {
    static std::atomic<int> g_cached_optin_smem[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    int val = g_cached_optin_smem[dev].load(std::memory_order_relaxed);
    if (val <= 0) {
        int attr = 0;
        if (cudaDeviceGetAttribute(&attr, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess && attr > 0) {
            val = attr;
            g_cached_optin_smem[dev].store(val, std::memory_order_relaxed);
        }
    }
    return val >= 131072;
}

template <class T>
__device__ __forceinline__ float2 unpack_pair(uint32_t w) {
    if constexpr (std::is_same_v<T, __half>) {
        return __half22float2(*reinterpret_cast<const __half2*>(&w));
    } else {
        return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w));
    }
}

template <class T>
__device__ __forceinline__ uint32_t pack_pair(float a, float b) {
    if constexpr (std::is_same_v<T, __half>) {
        __half2 h = __floats2half2_rn(a, b);
        return *reinterpret_cast<const uint32_t*>(&h);
    } else {
        __nv_bfloat162 bf = __floats2bfloat162_rn(a, b);
        return *reinterpret_cast<const uint32_t*>(&bf);
    }
}

// Warp-level in-register mma.sync.aligned.m16n8k16 (native on Ampere sm_80 & sm_86, zero SMEM).
template <class T>
__device__ __forceinline__ float4 mma_m16n8k16(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float4 c
) {
    float4 d;
    if constexpr (std::is_same_v<T, __half>) {
        asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13};"
            : "=f"(d.x), "=f"(d.y), "=f"(d.z), "=f"(d.w)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
              "f"(c.x), "f"(c.y), "f"(c.z), "f"(c.w));
    } else {
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13};"
            : "=f"(d.x), "=f"(d.y), "=f"(d.z), "=f"(d.w)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
              "f"(c.x), "f"(c.y), "f"(c.z), "f"(c.w));
    }
    return d;
}

// Zero-shuffle warp Tensor Core Sylvester Hadamard for N in {16, 32, 64, 128, 256}.
// First stage uses mag = 0.25f (exact pow2 -> H_16/4 orthonormal, zero FP16 overflow/underflow).
// Second stage uses mag = 1.0f into FP32 accumulator (total factor = 0.25 * H_N).
template <class T>
__device__ __forceinline__ float4 mma_m16n8k16_zero(uint2 a_ps, uint32_t b0, uint32_t b1) {
    return mma_m16n8k16<T>(a_ps.x, a_ps.x, a_ps.x, a_ps.y, b0, b1, make_float4(0.f, 0.f, 0.f, 0.f));
}

template <class T, int N, bool First>
__device__ __forceinline__ uint2 sylvester_mma_ps(int lane) {
    static_assert(N == 16 || N == 32 || N == 64 || N == 128 || N == 256);
    constexpr float mag = First ? 0.25f : 1.0f;
    const unsigned m = unsigned(lane) >> 2;
    const unsigned k = (unsigned(lane) & 3u) << 1;

    if constexpr (!First && (N == 16 || N == 32)) {
        const uint32_t mag_pair = pack_pair<T>(mag, mag);
        const uint32_t mag_lo = mag_pair & 0xFFFFu;
        const uint32_t neg_lo = mag_lo ^ 0x8000u;
        const bool lo_hit = (m == k);
        const bool hi_hit = (m == (k + 1u));
        const uint32_t p = (lo_hit ? mag_lo : 0u) | (hi_hit ? (mag_lo << 16) : 0u);
        const uint32_t s = (lo_hit ? neg_lo : 0u) | (hi_hit ? (neg_lo << 16) : 0u);
        return make_uint2(p, s);
    } else {
        constexpr unsigned keep = First
            ? (N == 16 ? 4u : 0u)
            : (N == 64 ? 6u : (N == 128 ? 4u : 0u));
        const unsigned neg = (__popc(m & k & ~keep) & 1u) * 0x80008000u;
        unsigned p = pack_pair<T>(mag, mag) ^ neg ^ ((m & 1u) << 31);
        unsigned s = p ^ 0x80008000u;
        if constexpr (keep != 0u) {
            if ((m ^ k) & keep) p = s = 0u;
        }
        return make_uint2(p, s);
    }
}

template <class T>
__device__ __forceinline__ void mma_hN_from_raw(
    uint4 raw, uint2 h0_ps, uint2 h1_ps, float4& a, float4& b
) {
    const float4 u = mma_m16n8k16_zero<T>(h0_ps, raw.x, raw.y);
    const float4 w = mma_m16n8k16_zero<T>(h0_ps, raw.z, raw.w);
    a = mma_m16n8k16_zero<T>(h1_ps, pack_pair<T>(u.x, u.y), pack_pair<T>(w.x, w.y));
    b = mma_m16n8k16_zero<T>(h1_ps, pack_pair<T>(u.z, u.w), pack_pair<T>(w.z, w.w));
}

template <class T>
__device__ __forceinline__ uint4 pack_ab_scaled(float4 a, float4 b, float s) {
    return make_uint4(
        pack_pair<T>(a.x * s, a.y * s),
        pack_pair<T>(b.x * s, b.y * s),
        pack_pair<T>(a.z * s, a.w * s),
        pack_pair<T>(b.z * s, b.w * s)
    );
}

__device__ __forceinline__ float warp_max_f32(float v, int width = 32) {
    #pragma unroll
    for (int s = width >> 1; s > 0; s >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, s));
    }
    return v;
}

__device__ __forceinline__ float warp_sum_f32(float v, int width = 32) {
    #pragma unroll
    for (int s = width >> 1; s > 0; s >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, s);
    }
    return v;
}

// In-register 8-element Sylvester WHT (3 stages, zero SMEM).
__device__ __forceinline__ void fwht8(float (&v)[8]) {
    #pragma unroll
    for (int step = 1; step < 8; step <<= 1) {
        #pragma unroll
        for (int i = 0; i < 8; i += (step << 1)) {
            #pragma unroll
            for (int k = 0; k < step; ++k) {
                const float a = v[i + k], b = v[i + k + step];
                v[i + k] = a + b;
                v[i + k + step] = a - b;
            }
        }
    }
}

// Warp-shuffle Sylvester WHT across `lanes` threads (lanes in {2, 4, 8, 16, 32}).
template <int Lanes>
__device__ __forceinline__ void warp_fwht_reg8(float (&v)[8], int lane) {
    #pragma unroll
    for (int s = 1; s < Lanes; s <<= 1) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float peer = __shfl_xor_sync(0xffffffffu, v[j], s);
            v[j] = (lane & s) ? (peer - v[j]) : (v[j] + peer);
        }
    }
}

// Load 8 half/bf16 elements from a 16B-aligned uint4 address into float[8].
template <class T>
__device__ __forceinline__ void load8_vec(const uint4* ptr, float (&v)[8]) {
    const uint4 raw = *ptr;
    const float2 p0 = unpack_pair<T>(raw.x);
    const float2 p1 = unpack_pair<T>(raw.y);
    const float2 p2 = unpack_pair<T>(raw.z);
    const float2 p3 = unpack_pair<T>(raw.w);
    v[0] = p0.x; v[1] = p0.y; v[2] = p1.x; v[3] = p1.y;
    v[4] = p2.x; v[5] = p2.y; v[6] = p3.x; v[7] = p3.y;
}

template <class T>
__device__ __forceinline__ void store8_vec(uint4* ptr, const float (&v)[8], float scale) {
    uint4 raw;
    raw.x = pack_pair<T>(v[0] * scale, v[1] * scale);
    raw.y = pack_pair<T>(v[2] * scale, v[3] * scale);
    raw.z = pack_pair<T>(v[4] * scale, v[5] * scale);
    raw.w = pack_pair<T>(v[6] * scale, v[7] * scale);
    *ptr = raw;
}

}  // namespace fhad::sm80
