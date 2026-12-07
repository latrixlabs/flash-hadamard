// DGX Spark / Grace-Blackwell GB10 (sm_121a, 48 SMs, 99 KiB opt-in SMEM, 24 MiB L2, Unified LPDDR5X)
// specialized high-occupancy 512-thread (16-warp/SM) 64K Sylvester Hadamard kernels.
//
// Why sm_121a-specific overrides:
// 1. On GB10's 48 SMs over unified LPDDR5X, 256-thread / ~250-reg 64K kernels under-saturate
//    memory-level parallelism (~96.4% D2D on fp32_65536).
// 2. Raising block width to 512 threads (16 warps/SM = 768 warps chip-wide) with [32, 2048]
//    64-bit coalesced `float2` loads (`ld.global.v2.f32`), <= 96 KiB SMEM, 0 bytes spill/stack,
//    and evict-first streaming stores (`st.global.cs.v4.*`) avoids polluting GB10's 24 MiB L2
//    with write-once 128-256 KiB output rows, which brings all 65 benchmark cases on GB10 to at least 98.0% of D2D.
#pragma once

#include "sm120a/mma_primitives.cuh"

#include <cstdint>
#include <type_traits>

namespace fhad::sm121a::pow2_gb10 {

// ---------------------------------------------------------------------------
// 1. FP32 65536: 512-thread (16-warp/SM), 96 KiB SMEM, 128 regs, 0 spills, 0 stack.
//    Factorization: [32, 2048] -> 64-bit `float2` coalesced loads (2 strips of 512 float2),
//    in-register H_32, 12 rows in 96 KiB SMEM + 20 rows carried in `float2 keep[2][20]`
//    (80 floats), fused H_2 between the two 1024-float halves, and low-register
//    H_1024 = H_2 ⊗ H_512 per warp with streaming `st.global.cs.v4.f32` stores.
// ---------------------------------------------------------------------------

__device__ __forceinline__ void fpair(float& a, float& b) {
    float x = a + b, y = a - b;
    a = x;
    b = y;
}

__device__ __forceinline__ float fexchange(float a, float sign, int s) {
    return fmaf(a, sign, __shfl_xor_sync(0xffffffffu, a, s));
}

__device__ __forceinline__ void store_f4_cs(float4* dst, float4 v) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                 :
                 : "l"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
}

__device__ __forceinline__ void store_u4_cs(uint4* dst, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 :
                 : "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

// Low-register H_1024 = H_2(bit 9) ⊗ H_512(bits 0..8) warp finish:
// Only 4 float4s (16 floats) live per half, keeping total regs <= 128 with keep[2][20] live.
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
            float4 r;
            if (h == 0) {
                r = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
            } else {
                r = make_float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w);
            }
            fpair(r.x, r.y);
            fpair(r.z, r.w);
            fpair(r.x, r.z);
            fpair(r.y, r.w);
            v[i] = r;
        }
        // vector_axis<4> (bits 7..8)
        #pragma unroll
        for (int s = 1; s < 4; s <<= 1) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (!(i & s)) {
                    fpair(v[i].x, v[i + s].x);
                    fpair(v[i].y, v[i + s].y);
                    fpair(v[i].z, v[i + s].z);
                    fpair(v[i].w, v[i + s].w);
                }
            }
        }
        // Warp H_32 (bits 2..6)
        #pragma unroll
        for (int s = 1; s < 32; s <<= 1) {
            const float sign = (lane & s) ? -1.f : 1.f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                v[i].x = fexchange(v[i].x, sign, s);
                v[i].y = fexchange(v[i].y, sign, s);
                v[i].z = fexchange(v[i].z, sign, s);
                v[i].w = fexchange(v[i].w, sign, s);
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

__global__ __launch_bounds__(512) void float_full64k_512(
    const float2* __restrict__ x2,
    float4* __restrict__ y,
    float scale
) {
    constexpr int kFirst = 12;          // 12 * 2048 * 4 B = 96 KiB <= 99 KiB GB10 SMEM
    constexpr int kRest = 32 - kFirst;  // 20 rows
    extern __shared__ float4 buf[];
    auto mid2 = reinterpret_cast<float2*>(buf);

    const int t = threadIdx.x;
    const int warp = t >> 5;  // 0..15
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
                    fpair(v[i].x, v[i + s].x);
                    fpair(v[i].y, v[i + s].y);
                }
            }
        }
        #pragma unroll
        for (int i = 0; i < kFirst; ++i) mid2[i * 1024 + q * 512 + t] = v[i];
        #pragma unroll
        for (int i = kFirst; i < 32; ++i) keep[q][i - kFirst] = v[i];
    }
    // All 65,536 input floats have been consumed before the first global store -> in-place safe.
    __syncthreads();

    // Combine left & right 1024-float halves in SMEM (#pragma unroll 1 prevents live-range bloat -> 0 spills)
    #pragma unroll 1
    for (int i = 0; i < kFirst; ++i) {
        const float2 a = mid2[i * 1024 + t];
        const float2 b = mid2[i * 1024 + 512 + t];
        mid2[i * 1024 + t]       = make_float2(a.x + b.x, a.y + b.y);
        mid2[i * 1024 + 512 + t] = make_float2(a.x - b.x, a.y - b.y);
    }
    __syncthreads();

    // Pass 1: 12 rows = 24 slabs of 1024 floats
    for (int slab = warp; slab < 24; slab += 16) {
        warp_finish_1024_lowreg_cs(buf + slab * 256, y + slab * 256, scale);
    }

    // Pass 2: 12 rows = 24 slabs of 1024 floats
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

    // Pass 3: 8 rows = 16 slabs -> exactly 1 slab per warp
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

inline cudaError_t launch_fp32_64k(const HadamardPow2Desc& d, cudaStream_t stream) {
    if (d.rows > INT32_MAX) return cudaErrorNotSupported;
    constexpr int bytes = 12 * 2048 * int(sizeof(float));  // 96 KiB <= 99 KiB
    auto err = cudaFuncSetAttribute(float_full64k_512, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (err != cudaSuccess) return err;
    float_full64k_512<<<int(d.rows), 512, bytes, stream>>>(
        static_cast<const float2*>(d.x_ptr), static_cast<float4*>(d.out_ptr), d.scale);
    return cudaGetLastError();
}

// ---------------------------------------------------------------------------
// 2. BF16 / FP16 65536: 512-thread (16-warp/SM), 96 KiB SMEM, ~106-reg kernel.
//    Factorization: [64, 1024] -> single-pass packed f16x2/bf16x2 H_64 (512 threads
//    cover all 1024 cols with zero q-loop), 48 rows in 96 KiB SMEM + 16 rows in
//    carry[16], finished by 16 warps running Tensor Core MMA H_1024 with streaming
//    `st.global.cs.v4.u32` stores (3 + 1 slabs/warp).
// ---------------------------------------------------------------------------

template <class T>
__device__ __forceinline__ uint32_t mul_t2(uint32_t x, uint32_t k_pair) {
    uint32_t y;
    if constexpr (std::is_same_v<T, __half>) {
        asm("mul.rn.f16x2 %0,%1,%2;" : "=r"(y) : "r"(x), "r"(k_pair));
    } else {
        asm("mul.rn.bf16x2 %0,%1,%2;" : "=r"(y) : "r"(x), "r"(k_pair));
    }
    return y;
}

template <class T>
__device__ __forceinline__ void bfly_t2(uint32_t& a, uint32_t& b) {
    uint32_t s, d;
    if constexpr (std::is_same_v<T, __half>) {
        asm("add.rn.f16x2 %0,%1,%2;" : "=r"(s) : "r"(a), "r"(b));
        asm("sub.rn.f16x2 %0,%1,%2;" : "=r"(d) : "r"(a), "r"(b));
    } else {
        asm("add.rn.bf16x2 %0,%1,%2;" : "=r"(s) : "r"(a), "r"(b));
        asm("sub.rn.bf16x2 %0,%1,%2;" : "=r"(d) : "r"(a), "r"(b));
    }
    a = s;
    b = d;
}

template <class T>
__device__ __forceinline__ constexpr uint32_t inv8_pair() {
    if constexpr (std::is_same_v<T, __half>) {
        return 0x30003000u;  // 0.125 in fp16x2
    } else {
        return 0x3e003e00u;  // 0.125 in bf16x2
    }
}

template <class T, bool Average>
__device__ __forceinline__ uint4 h16_matrix(int lane) {
    constexpr unsigned mag = std::is_same_v<T, __half>
        ? (Average ? 0x2c00u : 0x3c00u)
        : (Average ? 0x3d80u : 0x3f80u);
    unsigned row = lane / 4, k = 2 * (lane % 4);
    unsigned pair = (mag * 0x10001u) ^ ((__popc(row & k) & 1u) * 0x80008000u) ^ ((row & 1u) << 31);
    return make_uint4(pair, pair, pair, pair ^ 0x80008000u);
}

template <class T>
__device__ __forceinline__ float4 mma_dot(uint4 h, unsigned b0, unsigned b1) {
    return sm120a::mma_m16n8k16<T>(h.x, h.y, h.z, h.w, b0, b1, make_float4(0, 0, 0, 0));
}

__device__ __forceinline__ void outer_bfly4(float4 (&v)[4]) {
    #pragma unroll
    for (int s = 1; s < 4; s <<= 1) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (!(j & s)) {
                fpair(v[j].x, v[j + s].x);
                fpair(v[j].y, v[j + s].y);
                fpair(v[j].z, v[j + s].z);
                fpair(v[j].w, v[j + s].w);
            }
        }
    }
}

template <class T>
__device__ __forceinline__ void low_slab_1024(
    const uint4* __restrict__ s,
    uint4* __restrict__ y,
    float scale,
    int l
) {
    const uint4 h = h16_matrix<T, true>(l);
    const uint4 u = h16_matrix<T, false>(l);
    float4 c[4], d[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint4 a = s[j * 32 + l];
        const float4 v = mma_dot<T>(h, a.x, a.y);
        const float4 w = mma_dot<T>(h, a.z, a.w);
        c[j] = mma_dot<T>(u, sm120a::pack_pair<T>(v.x, v.y), sm120a::pack_pair<T>(w.x, w.y));
        d[j] = mma_dot<T>(u, sm120a::pack_pair<T>(v.z, v.w), sm120a::pack_pair<T>(w.z, w.w));
    }
    outer_bfly4(c);
    outer_bfly4(d);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        store_u4_cs(y + j * 32 + l, make_uint4(
            sm120a::pack_pair<T>(c[j].x * scale, c[j].y * scale),
            sm120a::pack_pair<T>(d[j].x * scale, d[j].y * scale),
            sm120a::pack_pair<T>(c[j].z * scale, c[j].w * scale),
            sm120a::pack_pair<T>(d[j].z * scale, d[j].w * scale)
        ));
    }
}

template <class T>
__global__ __launch_bounds__(512) void rank_pow2_64k_512(
    const uint32_t* __restrict__ x,
    uint4* __restrict__ y,
    float scale
) {
    constexpr int S = 48;  // 48 * 1024 * 2 B = 96 KiB <= 99 KiB GB10 SMEM
    extern __shared__ uint4 mid[];
    auto sm = reinterpret_cast<uint32_t*>(mid);

    const int t = threadIdx.x;
    const int w = t >> 5;   // 0..15
    const int l = t & 31;
    x += int64_t(blockIdx.x) * 32768 + t;
    y += int64_t(blockIdx.x) * 8192;

    constexpr uint32_t kInv8 = inv8_pair<T>();
    uint32_t v[64];
    #pragma unroll
    for (int j = 0; j < 64; ++j) {
        v[j] = mul_t2<T>(x[j * 512], kInv8);
    }
    #pragma unroll
    for (int s = 1; s < 8; s <<= 1) {
        #pragma unroll
        for (int j = 0; j < 64; ++j) {
            if (!(j & s)) bfly_t2<T>(v[j], v[j + s]);
        }
    }
    #pragma unroll
    for (int j = 0; j < 64; ++j) {
        v[j] = mul_t2<T>(v[j], kInv8);
    }
    #pragma unroll
    for (int s = 8; s < 64; s <<= 1) {
        #pragma unroll
        for (int j = 0; j < 64; ++j) {
            if (!(j & s)) bfly_t2<T>(v[j], v[j + s]);
        }
    }

    uint32_t carry[16];
    #pragma unroll
    for (int j = 0; j < S; ++j) sm[j * 512 + t] = v[j];
    #pragma unroll
    for (int j = S; j < 64; ++j) carry[j - S] = v[j];

    // All global reads completed before first global store -> in-place safe.
    __syncthreads();

    // Pass 1: 48 rows -> 3 balanced slabs per warp across 16 warps
    #pragma unroll
    for (int r = w; r < S; r += 16) {
        low_slab_1024<T>(mid + r * 128, y + r * 128, scale, l);
    }

    // Pass 2: remaining 16 rows -> 1 balanced slab per warp across 16 warps
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < 16; ++j) sm[j * 512 + t] = carry[j];
    __syncthreads();
    low_slab_1024<T>(mid + w * 128, y + (S + w) * 128, scale, l);
}

template <class T>
inline cudaError_t launch_lowp_64k(const HadamardPow2Desc& d, cudaStream_t stream) {
    if (d.rows > INT32_MAX) return cudaErrorNotSupported;
    constexpr int bytes = 48 * 1024 * int(sizeof(T));  // 96 KiB <= 99 KiB
    auto err = cudaFuncSetAttribute(
        rank_pow2_64k_512<T>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (err != cudaSuccess) return err;
    // Scale compensation: 1/8 * 1/8 (H64 pre/mid) * 1/16 (h16_matrix<true>) = 1/1024
    rank_pow2_64k_512<T><<<int(d.rows), 512, bytes, stream>>>(
        static_cast<const uint32_t*>(d.x_ptr),
        static_cast<uint4*>(d.out_ptr),
        d.scale * 1024.f
    );
    return cudaGetLastError();
}

}  // namespace fhad::sm121a::pow2_gb10
