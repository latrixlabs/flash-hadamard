// Multi-architecture vectorized zero/tiny-SMEM & single-CTA kernels for Operators 6 & 7:
//   - Operator 6: Fused RoPE (NeoX & Interleaved, forward & inverse) + H_{64/128/256} -> NONE/FP8/MXFP4/NVFP4
//   - Operator 7: Fused MoE Gather + SwiGLU + RouterWeight + Rademacher + H_{block/full} -> NONE/FP8/MXFP4/NVFP4
//
// Included inside arch-isolated translation units (sm90a/rope_moe.cu, sm120a/rope_moe.cu,
// sm100a/rope_moe.cu) via FHAD_ROPE_MOE_NS so each SM gets its own isolated fatbin image
// (hardware Blackwell cvt.e2m1x2 / cvt.ue8m0x2 on sm_120a/sm_100a, software exact on sm_90a)
// with 0 bytes register spill and 0 synccheck/racecheck hazards across all 4 architectures.
#pragma once

#include "flash_hadamard/api.h"
#include "common/blackwell_ptx.cuh"
#include "common/swizzle_128x4.cuh"

#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <type_traits>

#ifndef FHAD_ROPE_MOE_NS
#error "Define FHAD_ROPE_MOE_NS before including rope_moe_kernels.cuh"
#endif

namespace fhad::FHAD_ROPE_MOE_NS {
namespace rope_moe_detail {

inline bool is_pow2(int64_t v) { return v > 0 && (v & (v - 1)) == 0; }

inline int grid_cap(int64_t n, int cap = 65535) {
    if (n <= 0) return 0;
    return int(n < cap ? n : cap);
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

template <class T>
__device__ __forceinline__ void load8_vec(const uint4* __restrict__ ptr, float (&v)[8]) {
    const uint4 raw = *ptr;
    const float2 p0 = unpack_pair<T>(raw.x);
    const float2 p1 = unpack_pair<T>(raw.y);
    const float2 p2 = unpack_pair<T>(raw.z);
    const float2 p3 = unpack_pair<T>(raw.w);
    v[0] = p0.x; v[1] = p0.y; v[2] = p1.x; v[3] = p1.y;
    v[4] = p2.x; v[5] = p2.y; v[6] = p3.x; v[7] = p3.y;
}

template <class T>
__device__ __forceinline__ void store8_vec(uint4* __restrict__ ptr, const float (&v)[8]) {
    uint4 raw;
    raw.x = pack_pair<T>(v[0], v[1]);
    raw.y = pack_pair<T>(v[2], v[3]);
    raw.z = pack_pair<T>(v[4], v[5]);
    raw.w = pack_pair<T>(v[6], v[7]);
    *ptr = raw;
}

__device__ __forceinline__ float load1_rope(const void* __restrict__ ptr, int64_t idx, DType dt) {
    if (dt == DType::FP32) return static_cast<const float*>(ptr)[idx];
    if (dt == DType::BF16) return __bfloat162float(static_cast<const __nv_bfloat16*>(ptr)[idx]);
    return __half2float(static_cast<const __half*>(ptr)[idx]);
}

template <int Count>
__device__ __forceinline__ void load_rope_slice(
    const void* __restrict__ ptr, int64_t base, DType dt, float sign, float (&out)[Count]
) {
    if (dt == DType::FP32) {
        const float* p = static_cast<const float*>(ptr) + base;
        if constexpr (Count == 4) {
            if ((uintptr_t(p) & 15u) == 0u) {
                const float4 f = *reinterpret_cast<const float4*>(p);
                out[0] = sign * f.x; out[1] = sign * f.y; out[2] = sign * f.z; out[3] = sign * f.w;
                return;
            }
        } else if constexpr (Count == 8) {
            if ((uintptr_t(p) & 15u) == 0u) {
                const float4 f0 = reinterpret_cast<const float4*>(p)[0];
                const float4 f1 = reinterpret_cast<const float4*>(p)[1];
                out[0] = sign * f0.x; out[1] = sign * f0.y; out[2] = sign * f0.z; out[3] = sign * f0.w;
                out[4] = sign * f1.x; out[5] = sign * f1.y; out[6] = sign * f1.z; out[7] = sign * f1.w;
                return;
            }
        }
        #pragma unroll
        for (int j = 0; j < Count; ++j) out[j] = sign * p[j];
    } else if (dt == DType::BF16) {
        const __nv_bfloat16* p = static_cast<const __nv_bfloat16*>(ptr) + base;
        if constexpr (Count == 8) {
            if ((uintptr_t(p) & 15u) == 0u) {
                load8_vec<__nv_bfloat16>(reinterpret_cast<const uint4*>(p), out);
                #pragma unroll
                for (int j = 0; j < 8; ++j) out[j] *= sign;
                return;
            }
        }
        #pragma unroll
        for (int j = 0; j < Count; ++j) out[j] = sign * __bfloat162float(p[j]);
    } else {
        const __half* p = static_cast<const __half*>(ptr) + base;
        if constexpr (Count == 8) {
            if ((uintptr_t(p) & 15u) == 0u) {
                load8_vec<__half>(reinterpret_cast<const uint4*>(p), out);
                #pragma unroll
                for (int j = 0; j < 8; ++j) out[j] *= sign;
                return;
            }
        }
        #pragma unroll
        for (int j = 0; j < Count; ++j) out[j] = sign * __half2float(p[j]);
    }
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
#define FHAD_HAS_MMA_H128 1
#else
#define FHAD_HAS_MMA_H128 0
#endif

// Zero-shuffle Tensor Core warp Hadamard for N in {64, 128, 256}:
// Replaces 24..40 warp shuffles + 64..88 SIMT FP32 ops with 4 mma.sync.aligned.m16n8k16 ops.
// Stage 1 uses mag = 0.25f (exact pow2 -> H_16/4 is strictly orthonormal, RMS gain = 1.0,
// preventing both FP16 overflow and underflow on intermediate packing).
// Stage 2 uses mag = 1.0f into the FP32 accumulator (total factor = 0.25 * H_N).
template <class T>
__device__ __forceinline__ float4 mma_m16n8k16_zero(uint2 a_ps, uint32_t b0, uint32_t b1) {
    float4 d;
    const float z = 0.0f;
    if constexpr (std::is_same_v<T, __half>) {
        asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13};"
            : "=f"(d.x), "=f"(d.y), "=f"(d.z), "=f"(d.w)
            : "r"(a_ps.x), "r"(a_ps.x), "r"(a_ps.x), "r"(a_ps.y), "r"(b0), "r"(b1),
              "f"(z), "f"(z), "f"(z), "f"(z));
    } else {
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13};"
            : "=f"(d.x), "=f"(d.y), "=f"(d.z), "=f"(d.w)
            : "r"(a_ps.x), "r"(a_ps.x), "r"(a_ps.x), "r"(a_ps.y), "r"(b0), "r"(b1),
              "f"(z), "f"(z), "f"(z), "f"(z));
    }
    return d;
}

template <class T, int N, bool First>
__device__ __forceinline__ uint2 sylvester_mma_ps(int lane) {
    static_assert(N == 16 || N == 32 || N == 64 || N == 128 || N == 256);
    constexpr float mag = First ? 0.25f : 1.0f;
    const unsigned m = unsigned(lane) >> 2;
    const unsigned k = (unsigned(lane) & 3u) << 1;

    if constexpr (!First && (N == 16 || N == 32)) {
        // I_8 (x) H_2 on bit 3 of (m, k); exact zero off-diagonal, zero -0.0.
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

__device__ __forceinline__ float max_abs8(const float (&v)[8]) {
    const float m0 = fmaxf(fabsf(v[0]), fabsf(v[1]));
    const float m1 = fmaxf(fabsf(v[2]), fabsf(v[3]));
    const float m2 = fmaxf(fabsf(v[4]), fabsf(v[5]));
    const float m3 = fmaxf(fabsf(v[6]), fabsf(v[7]));
    return fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
}

template <class T>
__device__ __forceinline__ void mma_hN_from_raw(
    uint4 raw, uint2 h0_ps, uint2 h1_ps, float (&v)[8]
) {
    const float4 u = mma_m16n8k16_zero<T>(h0_ps, raw.x, raw.y);
    const float4 w = mma_m16n8k16_zero<T>(h0_ps, raw.z, raw.w);
    const float4 a = mma_m16n8k16_zero<T>(h1_ps, pack_pair<T>(u.x, u.y), pack_pair<T>(w.x, w.y));
    const float4 b = mma_m16n8k16_zero<T>(h1_ps, pack_pair<T>(u.z, u.w), pack_pair<T>(w.z, w.w));
    v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
    v[4] = a.z; v[5] = a.w; v[6] = b.z; v[7] = b.w;
}

template <class T>
__device__ __forceinline__ void mma_hN_inplace(
    float (&v)[8], uint2 h0_ps, uint2 h1_ps
) {
    uint4 raw;
    raw.x = pack_pair<T>(v[0], v[1]);
    raw.y = pack_pair<T>(v[2], v[3]);
    raw.z = pack_pair<T>(v[4], v[5]);
    raw.w = pack_pair<T>(v[6], v[7]);
    mma_hN_from_raw<T>(raw, h0_ps, h1_ps, v);
}

__device__ __forceinline__ float warp_max_f32(float v, int width) {
    if (width >= 2)  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    if (width >= 4)  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    if (width >= 8)  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    if (width >= 16) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    if (width >= 32) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    return v;
}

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

__device__ __forceinline__ uint2 pack_fp8x8(const float (&v)[8], float inv_s) {
    const uint16_t p0 = common::pack_fp8x2_f32(v[0] * inv_s, v[1] * inv_s);
    const uint16_t p1 = common::pack_fp8x2_f32(v[2] * inv_s, v[3] * inv_s);
    const uint16_t p2 = common::pack_fp8x2_f32(v[4] * inv_s, v[5] * inv_s);
    const uint16_t p3 = common::pack_fp8x2_f32(v[6] * inv_s, v[7] * inv_s);
    return make_uint2(
        uint32_t(p0) | (uint32_t(p1) << 16),
        uint32_t(p2) | (uint32_t(p3) << 16)
    );
}

__device__ __forceinline__ float ue8m0_inv_scale(uint8_t sc_u8) {
    if (sc_u8 == 0u) return 0.0f;
    if (sc_u8 == 254u) return __uint_as_float(0x00400000u);
    return __uint_as_float(uint32_t(254u - sc_u8) << 23);
}

__device__ __forceinline__ float silu_f32(float x) {
    return __fdividef(x, 1.0f + __expf(-x));
}

// Unified in-register warp quantization epilogue for 8 floats per thread.
// Fuses `val_scale` (e.g. d.scale or 4.0f*d.scale) directly into `eff_inv_s = val_scale * inv_s`
// to eliminate 8 redundant FP32 FMULs per thread on FP8/MXFP4/NVFP4 paths.
// All 32 warp lanes MUST enter this function (predicated by `valid` on global stores)
// so __shfl_xor_sync(0xffffffffu, ...) is 100% synccheck-clean. Zero 64-bit divisions.
template <class T, int QMode>
__device__ __forceinline__ void emit_quant_vec8(
    const float (&v)[8],
    float val_scale,
    bool valid,
    void* __restrict__ out_ptr,
    void* __restrict__ scales_ptr,
    int64_t vec_global,
    int64_t row,
    int64_t col_vec,
    int64_t dim_vecs,
    int64_t scale_stride,
    int32_t group_size,
    ScaleMode scale_mode,
    ScaleLayout scale_layout,
    float global_scale
) {
    if constexpr (QMode == 0) {
        if (valid) {
            uint4 raw;
            raw.x = pack_pair<T>(v[0] * val_scale, v[1] * val_scale);
            raw.y = pack_pair<T>(v[2] * val_scale, v[3] * val_scale);
            raw.z = pack_pair<T>(v[4] * val_scale, v[5] * val_scale);
            raw.w = pack_pair<T>(v[6] * val_scale, v[7] * val_scale);
            static_cast<uint4*>(out_ptr)[vec_global] = raw;
        }
    } else if constexpr (QMode == 1) {
        // FP8_E4M3: group_size in {32, 64, 128, 256} -> g_lanes in {4, 8, 16, 32}
        const int g_lanes = group_size >> 3;
        const int g_shift = __ffs(g_lanes) - 1;
        const float peak = warp_max_f32(max_abs8(v), g_lanes) * fabsf(val_scale);

        float inv_s = 0.0f;
        float sc_f32 = 0.0f;
        uint8_t sc_u8 = 0u;
        if (scale_mode == ScaleMode::UE8M0_POW2) {
            sc_u8 = common::ue8m0_rp_f32(peak * (1.0f / 448.0f));
            inv_s = ue8m0_inv_scale(sc_u8);
            sc_f32 = sc_u8 ? __uint_as_float(uint32_t(sc_u8) << 23) : 0.0f;
        } else {
            sc_f32 = fmaxf(peak * (1.0f / 448.0f), 1e-12f);
            inv_s = __fdividef(1.0f, sc_f32);
        }
        if (valid) {
            static_cast<uint2*>(out_ptr)[vec_global] = pack_fp8x8(v, val_scale * inv_s);
            if ((int(col_vec) & (g_lanes - 1)) == 0) {
                const int64_t g_col = col_vec >> g_shift;
                const int64_t num_groups = dim_vecs >> g_shift;
                if (scale_layout == ScaleLayout::ROW_MAJOR) {
                    static_cast<float*>(scales_ptr)[row * scale_stride + g_col] = sc_f32;
                } else if (scale_layout == ScaleLayout::DEEPGEMM_MN_MAJOR) {
                    static_cast<float*>(scales_ptr)[g_col * scale_stride + row] = sc_f32;
                } else if (scale_layout == ScaleLayout::BLACKWELL_SWIZZLED_128x4) {
                    static_cast<uint8_t*>(scales_ptr)[common::swizzle_128x4_offset(row, g_col, num_groups)] = sc_u8;
                }
            }
        }
    } else if constexpr (QMode == 2) {
        // MXFP4: group_size == 32 -> 4 lanes
        const float peak = warp_max_f32(max_abs8(v), 4) * fabsf(val_scale);
        const uint8_t sc_u8 = (scale_mode == ScaleMode::UE8M0_POW2)
                                  ? common::ue8m0_rz_f32(peak * 0.25f)
                                  : common::ue8m0_rp_f32(peak * (1.0f / 6.0f));
        const float eff_inv = val_scale * ue8m0_inv_scale(sc_u8);
        if (valid) {
            static_cast<uint32_t*>(out_ptr)[vec_global] = common::pack_e2m1x8_f32(
                v[0] * eff_inv, v[1] * eff_inv, v[2] * eff_inv, v[3] * eff_inv,
                v[4] * eff_inv, v[5] * eff_inv, v[6] * eff_inv, v[7] * eff_inv
            );
            if ((int(col_vec) & 3) == 0) {
                const int64_t g_col = col_vec >> 2;
                const int64_t num_groups = dim_vecs >> 2;
                const int64_t s_off = (scale_layout == ScaleLayout::BLACKWELL_SWIZZLED_128x4)
                                          ? common::swizzle_128x4_offset(row, g_col, num_groups)
                                          : (row * scale_stride + g_col);
                static_cast<uint8_t*>(scales_ptr)[s_off] = sc_u8;
            }
        }
    } else if constexpr (QMode == 3) {
        // NVFP4: group_size == 16 -> 2 lanes
        const float peak = warp_max_f32(max_abs8(v), 2) * fabsf(val_scale);
        const float gs = fmaxf(global_scale, 1e-12f);

        const uint8_t b6_u8 = common::f32_to_fp8_e4m3(fmaxf(__fdividef(peak, 6.0f * gs), 1e-6f));
        const float eff6 = fmaxf(common::fp8_e4m3_to_f32(b6_u8) * gs, 1e-12f);
        const float inv6 = __fdividef(val_scale, eff6);
        uint32_t packed = common::pack_e2m1x8_f32(
            v[0] * inv6, v[1] * inv6, v[2] * inv6, v[3] * inv6,
            v[4] * inv6, v[5] * inv6, v[6] * inv6, v[7] * inv6
        );
        uint8_t chosen_u8 = b6_u8;

        if (__builtin_expect(
                scale_mode == ScaleMode::NVFP4_FOUR_OVER_SIX_MAE ||
                scale_mode == ScaleMode::NVFP4_FOUR_OVER_SIX_MSE, 0)) {
            const bool use_mse = (scale_mode == ScaleMode::NVFP4_FOUR_OVER_SIX_MSE);
            const uint8_t b4_u8 = common::f32_to_fp8_e4m3(fmaxf(__fdividef(peak, 4.0f * gs), 1e-6f));
            const float eff4 = fmaxf(common::fp8_e4m3_to_f32(b4_u8) * gs, 1e-12f);
            const float inv4 = __fdividef(val_scale, eff4);
            const uint32_t p4 = common::pack_e2m1x8_f32(
                v[0] * inv4, v[1] * inv4, v[2] * inv4, v[3] * inv4,
                v[4] * inv4, v[5] * inv4, v[6] * inv4, v[7] * inv4
            );
            float err6 = 0.0f, err4 = 0.0f;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const float2 d6 = common::decode_e2m1x2_f32((packed >> (8 * b)) & 0xFFu);
                const float2 d4 = common::decode_e2m1x2_f32((p4 >> (8 * b)) & 0xFFu);
                const float va = v[2 * b] * val_scale;
                const float vb = v[2 * b + 1] * val_scale;
                const float r6a = va - eff6 * d6.x, r6b = vb - eff6 * d6.y;
                const float r4a = va - eff4 * d4.x, r4b = vb - eff4 * d4.y;
                if (use_mse) {
                    err6 += r6a * r6a + r6b * r6b;
                    err4 += r4a * r4a + r4b * r4b;
                } else {
                    err6 += fabsf(r6a) + fabsf(r6b);
                    err4 += fabsf(r4a) + fabsf(r4b);
                }
            }
            err6 += __shfl_xor_sync(0xffffffffu, err6, 1);
            err4 += __shfl_xor_sync(0xffffffffu, err4, 1);
            if (err4 < err6) {
                packed = p4;
                chosen_u8 = b4_u8;
            }
        }
        if (valid) {
            static_cast<uint32_t*>(out_ptr)[vec_global] = packed;
            if ((int(col_vec) & 1) == 0) {
                const int64_t g_col = col_vec >> 1;
                const int64_t num_groups = dim_vecs >> 1;
                const int64_t s_off = (scale_layout == ScaleLayout::BLACKWELL_SWIZZLED_128x4)
                                          ? common::swizzle_128x4_offset(row, g_col, num_groups)
                                          : (row * scale_stride + g_col);
                static_cast<uint8_t*>(scales_ptr)[s_off] = chosen_u8;
            }
        }
    }
}

// ============================================================================
// Operator 6: Zero-SMEM, Zero-Barrier, Tensor-Core mma_hN RoPE + H_{64/128/256} -> Quant
//   - Loads cos/sin directly through L1 cache into registers ONCE per token row (0 B SMEM, 0 barriers)
//   - Replaces SIMT warp-shuffle Hadamard with 4 single-cycle mma.sync.aligned.m16n8k16 ops
//   - Compile-time InverseRope specialization (0 dead code on forward inference)
//   - Zero 64-bit divisions, 100% synccheck-clean full-warp masks, 0 spills
// ============================================================================
template <class T, int HeadDim, bool Interleaved, bool InverseRope, int QMode>
__global__ __launch_bounds__(128, 4) void rope_hadamard_row_kernel(RopeHadamardDesc d) {
    constexpr int kLanes = HeadDim / 8;       // 8, 16, or 32
    constexpr int kHalfLanes = kLanes / 2;    // 4, 8, or 16
    constexpr int kHeadsPerWarp = 32 / kLanes;
    constexpr int kHeadsPerIter = 4 * kHeadsPerWarp;  // 16 (D=64), 8 (D=128), 4 (D=256)

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int sub = lane / kLanes;
    const int sub_lane = lane % kLanes;
    constexpr float kSinSign = InverseRope ? -1.0f : 1.0f;
    const bool is_upper = (sub_lane >= kHalfLanes);
    const int cs_base = Interleaved ? (sub_lane * 4) : ((sub_lane & (kHalfLanes - 1)) * 8);

#if FHAD_HAS_MMA_H128
    const uint2 h0_ps = sylvester_mma_ps<T, HeadDim, true>(lane);
    const uint2 h1_ps = sylvester_mma_ps<T, HeadDim, false>(lane);
    const float mma_scale = d.scale * 4.0f;
#endif

    for (int64_t row = blockIdx.x; row < d.rows; row += gridDim.x) {
        const int64_t cs_off = row * d.cos_row_stride + cs_base;
        // Preload thread's cos/sin slice directly from L1 cache into registers ONCE and reuse across all heads
        float c_reg[Interleaved ? 4 : 8];
        float s_reg[Interleaved ? 4 : 8];
        load_rope_slice<Interleaved ? 4 : 8>(d.cos_ptr, cs_off, d.rope_dtype, 1.0f, c_reg);
        load_rope_slice<Interleaved ? 4 : 8>(d.sin_ptr, cs_off, d.rope_dtype, kSinSign, s_reg);

        const int64_t row_mh_base = row * int64_t(d.num_heads);
        const uint4* __restrict__ x_u4 = static_cast<const uint4*>(d.x_ptr);

        auto process_head = [&](int h, bool valid, uint4 raw) {
            const int64_t mh = row_mh_base + h;
            const int64_t vec_global = mh * kLanes + sub_lane;
            float v[8];
            auto apply_rope_reg = [&]() {
                if constexpr (Interleaved) {
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const float x0 = v[2 * p];
                        const float x1 = v[2 * p + 1];
                        v[2 * p]     = x0 * c_reg[p] - x1 * s_reg[p];
                        v[2 * p + 1] = x1 * c_reg[p] + x0 * s_reg[p];
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float peer = __shfl_xor_sync(0xffffffffu, v[j], kHalfLanes);
                        v[j] = is_upper ? (v[j] * c_reg[j] + peer * s_reg[j])
                                        : (v[j] * c_reg[j] - peer * s_reg[j]);
                    }
                }
            };

            float out_val_scale = d.scale;
            if constexpr (!InverseRope) {
                const float2 p0 = unpack_pair<T>(raw.x);
                const float2 p1 = unpack_pair<T>(raw.y);
                const float2 p2 = unpack_pair<T>(raw.z);
                const float2 p3 = unpack_pair<T>(raw.w);
                v[0] = p0.x; v[1] = p0.y; v[2] = p1.x; v[3] = p1.y;
                v[4] = p2.x; v[5] = p2.y; v[6] = p3.x; v[7] = p3.y;
                apply_rope_reg();
#if FHAD_HAS_MMA_H128
                mma_hN_inplace<T>(v, h0_ps, h1_ps);
                out_val_scale = mma_scale;
#else
                fwht8(v);
                warp_fwht_reg8<kLanes>(v, sub_lane);
#endif
            } else {
#if FHAD_HAS_MMA_H128
                mma_hN_from_raw<T>(raw, h0_ps, h1_ps, v);
                out_val_scale = mma_scale;
#else
                const float2 p0 = unpack_pair<T>(raw.x);
                const float2 p1 = unpack_pair<T>(raw.y);
                const float2 p2 = unpack_pair<T>(raw.z);
                const float2 p3 = unpack_pair<T>(raw.w);
                v[0] = p0.x; v[1] = p0.y; v[2] = p1.x; v[3] = p1.y;
                v[4] = p2.x; v[5] = p2.y; v[6] = p3.x; v[7] = p3.y;
                fwht8(v);
                warp_fwht_reg8<kLanes>(v, sub_lane);
#endif
                apply_rope_reg();
            }

            emit_quant_vec8<T, QMode>(
                v, out_val_scale, valid, d.out_ptr, d.scales_ptr,
                vec_global, mh, sub_lane, kLanes,
                d.scale_stride, d.group_size, d.scale_mode, d.scale_layout, d.global_scale
            );
        };

        // ILP=2 dual-head prefetch hides HBM3e latency across B200/B300's 45-50 GB/s/SM
        int h_base = 0;
        for (; h_base + kHeadsPerIter < d.num_heads; h_base += 2 * kHeadsPerIter) {
            const int h0 = h_base + warp * kHeadsPerWarp + sub;
            const int h1 = h0 + kHeadsPerIter;
            const bool v0 = (h0 < d.num_heads);
            const bool v1 = (h1 < d.num_heads);
            const uint4 r0 = v0 ? x_u4[(row_mh_base + h0) * kLanes + sub_lane] : make_uint4(0u, 0u, 0u, 0u);
            const uint4 r1 = v1 ? x_u4[(row_mh_base + h1) * kLanes + sub_lane] : make_uint4(0u, 0u, 0u, 0u);
            process_head(h0, v0, r0);
            process_head(h1, v1, r1);
        }
        if (h_base < d.num_heads) {
            const int h0 = h_base + warp * kHeadsPerWarp + sub;
            const bool v0 = (h0 < d.num_heads);
            const uint4 r0 = v0 ? x_u4[(row_mh_base + h0) * kLanes + sub_lane] : make_uint4(0u, 0u, 0u, 0u);
            process_head(h0, v0, r0);
        }
    }
}

// ============================================================================
// Operator 7A: Row-Coalesced Zero-SMEM Block-Hadamard MoE Gather+SwiGLU -> Quant
//   - 1 CTA per routed row (grid-strided): loads token_indices[row] and router_weights[row] ONCE
//   - Tensor Core mma_hN fast-path for BlockSize in {64, 128, 256} (0 warp shuffles)
//   - Zero 64-bit divisions, 100% synccheck-clean full-warp masks, 0 spills
// ============================================================================
template <class T, int BlockSize, int QMode>
__global__ __launch_bounds__(128, 4) void moe_block_row_kernel(MoeFusedHadamardDesc d) {
    constexpr int kLanes = BlockSize / 8;       // 2, 4, 8, 16, or 32
    constexpr int kBlksPerWarp = 32 / kLanes;
    constexpr int kBlksPerIter = 4 * kBlksPerWarp;
    constexpr bool kUseMma = (BlockSize == 16 || BlockSize == 32 || BlockSize == 64 || BlockSize == 128 || BlockSize == 256);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int sub = lane / kLanes;
    const int sub_lane = lane % kLanes;

#if FHAD_HAS_MMA_H128
    uint2 h0_ps = make_uint2(0u, 0u), h1_ps = make_uint2(0u, 0u);
    if constexpr (kUseMma) {
        h0_ps = sylvester_mma_ps<T, BlockSize, true>(lane);
        h1_ps = sylvester_mma_ps<T, BlockSize, false>(lane);
    }
    const float mma_scale = d.scale * 4.0f;
#endif

    const int64_t blks_per_row = d.dim / BlockSize;
    const int64_t dim_vecs = d.dim >> 3;

    for (int64_t row = blockIdx.x; row < d.num_routed; row += gridDim.x) {
        const int64_t src_row = d.token_indices ? int64_t(d.token_indices[row]) : row;
        const float rw = d.router_weights ? d.router_weights[row] : 1.0f;
        const uint4* __restrict__ g_row = static_cast<const uint4*>(d.gate_ptr) + src_row * dim_vecs;
        const uint4* __restrict__ u_row = d.up_ptr ? (static_cast<const uint4*>(d.up_ptr) + src_row * dim_vecs) : nullptr;
        const int64_t out_row_vec = row * dim_vecs;

        for (int64_t b_base = 0; b_base < blks_per_row; b_base += kBlksPerIter) {
            const int64_t blk = b_base + warp * kBlksPerWarp + sub;
            const bool valid = (blk < blks_per_row);
            const int64_t col_vec = blk * kLanes + sub_lane;

            float v[8];
            if (valid) {
                load8_vec<T>(g_row + col_vec, v);
                if (u_row) {
                    float u[8];
                    load8_vec<T>(u_row + col_vec, u);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) v[j] = silu_f32(v[j]) * u[j];
                }
                if (d.router_weights) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) v[j] *= rw;
                }
                if (d.signs_ptr) {
                    const int8_t* sp = d.signs_ptr + col_vec * 8;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) v[j] *= float(sp[j]);
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) v[j] = 0.0f;
            }

            float out_val_scale = d.scale;
#if FHAD_HAS_MMA_H128
            if constexpr (kUseMma) {
                mma_hN_inplace<T>(v, h0_ps, h1_ps);
                out_val_scale = mma_scale;
            } else {
                fwht8(v);
                if constexpr (kLanes > 1) {
                    warp_fwht_reg8<kLanes>(v, sub_lane);
                }
            }
#else
            fwht8(v);
            if constexpr (kLanes > 1) {
                warp_fwht_reg8<kLanes>(v, sub_lane);
            }
#endif

            emit_quant_vec8<T, QMode>(
                v, out_val_scale, valid, d.out_ptr, d.scales_ptr,
                out_row_vec + col_vec, row, col_vec, dim_vecs,
                d.scale_stride, d.group_size, d.scale_mode, d.scale_layout, d.global_scale
            );
        }
    }
}

// ============================================================================
// Operator 7B: Single-CTA Full-Row MoE Gather + SwiGLU + RouterWeight + Signs + H_dim -> Quant
//   dim in {512, 1024, 2048, 4096, 8192}, SMEM = dim * 4B (<= 32 KiB), 0 spills via (256, 4)
//   Stage 1 uses Tensor Core mma_h256 (0 warp shuffles) before SMEM radix-2 upper stages.
// ============================================================================
template <class T, int Dim, int QMode>
__global__ __launch_bounds__(256, 4) void moe_fullrow_cta_kernel(MoeFusedHadamardDesc d) {
    extern __shared__ float smem[];  // Dim floats
    constexpr int kVecs = Dim / 8;
    const int tid = threadIdx.x;
    const int lane = tid & 31;

#if FHAD_HAS_MMA_H128
    const uint2 h0_ps = sylvester_mma_ps<T, 256, true>(lane);
    const uint2 h1_ps = sylvester_mma_ps<T, 256, false>(lane);
#endif

    for (int64_t row = blockIdx.x; row < d.num_routed; row += gridDim.x) {
        const int64_t src_row = d.token_indices ? int64_t(d.token_indices[row]) : row;
        const float rw = d.router_weights ? d.router_weights[row] : 1.0f;
        const uint4* __restrict__ g_row = static_cast<const uint4*>(d.gate_ptr) + src_row * kVecs;
        const uint4* __restrict__ u_row = d.up_ptr ? (static_cast<const uint4*>(d.up_ptr) + src_row * kVecs) : nullptr;

        // Stage 1: Gather + SwiGLU + router_weight + signs -> Tensor Core H256 -> SMEM
        for (int idx = tid; idx < kVecs; idx += blockDim.x) {
            float v[8];
            load8_vec<T>(g_row + idx, v);
            if (u_row) {
                float u[8];
                load8_vec<T>(u_row + idx, u);
                #pragma unroll
                for (int j = 0; j < 8; ++j) v[j] = silu_f32(v[j]) * u[j];
            }
            if (d.router_weights) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) v[j] *= rw;
            }
            if (d.signs_ptr) {
                const int8_t* sp = d.signs_ptr + idx * 8;
                #pragma unroll
                for (int j = 0; j < 8; ++j) v[j] *= float(sp[j]);
            }
#if FHAD_HAS_MMA_H128
            mma_hN_inplace<T>(v, h0_ps, h1_ps);
#else
            fwht8(v);
            warp_fwht_reg8<32>(v, lane);
#endif
            const int base = idx * 8;
            #pragma unroll
            for (int j = 0; j < 8; ++j) smem[base + j] = v[j];
        }
        __syncthreads();

        // Stage 2: Remaining radix-2 stages from step = 256 to Dim / 2.
        // For Dim in {512, 1024, 2048, 4096}, each thread loads S = Dim/256 zero-bank-conflict
        // floats across blocks and runs H_S in registers (1 barrier instead of log2(S) barriers).
        if constexpr (Dim <= 4096) {
            constexpr int S = Dim / 256;  // 2, 4, 8, or 16
            float u[S];
            #pragma unroll
            for (int b = 0; b < S; ++b) u[b] = smem[b * 256 + tid];
            #pragma unroll
            for (int step = 1; step < S; step <<= 1) {
                #pragma unroll
                for (int i = 0; i < S; i += (step << 1)) {
                    #pragma unroll
                    for (int k = 0; k < step; ++k) {
                        const float a = u[i + k], b = u[i + k + step];
                        u[i + k] = a + b;
                        u[i + k + step] = a - b;
                    }
                }
            }
            #pragma unroll
            for (int b = 0; b < S; ++b) smem[b * 256 + tid] = u[b];
            __syncthreads();
        } else {
            for (int step = 256; step < Dim; step <<= 1) {
                constexpr int kPairs = Dim >> 1;
                const int shift = __ffs(step) - 1;
                const int mask = step - 1;
                for (int p = tid; p < kPairs; p += blockDim.x) {
                    const int blk = p >> shift;
                    const int off = p & mask;
                    const int i = (blk << (shift + 1)) + off;
                    const int j = i + step;
                    const float a = smem[i], b = smem[j];
                    smem[i] = a + b;
                    smem[j] = a - b;
                }
                __syncthreads();
            }
        }

        // Stage 3: Vectorized load from SMEM + fused-scale quant epilogue
#if FHAD_HAS_MMA_H128
        const float out_val_scale = d.scale * 4.0f;
#else
        const float out_val_scale = d.scale;
#endif
        for (int idx = tid; idx < kVecs; idx += blockDim.x) {
            float v[8];
            const int base = idx * 8;
            #pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = smem[base + j];
            emit_quant_vec8<T, QMode>(
                v, out_val_scale, true, d.out_ptr, d.scales_ptr,
                row * kVecs + idx, row, idx, kVecs,
                d.scale_stride, d.group_size, d.scale_mode, d.scale_layout, d.global_scale
            );
        }
        if (row + gridDim.x < d.num_routed) __syncthreads();
    }
}

inline cudaError_t maybe_zero_swizzle_tail(
    void* scales_ptr,
    int64_t rows,
    int64_t num_groups,
    QuantMode qmode,
    ScaleLayout layout,
    cudaStream_t stream
) {
    if (!scales_ptr || qmode == QuantMode::NONE) return cudaSuccess;
    if (layout == ScaleLayout::BLACKWELL_SWIZZLED_128x4 &&
        ((rows % 128) != 0 || (num_groups % 4) != 0)) {
        const int64_t total =
            common::swizzle_128x4_padded_rows(rows) * common::swizzle_128x4_padded_cols(num_groups);
        return cudaMemsetAsync(scales_ptr, 0, size_t(total), stream);
    }
    return cudaSuccess;
}

template <class T, int HeadDim, bool Interleaved>
cudaError_t dispatch_rope_qmode(const RopeHadamardDesc& d, cudaStream_t stream) {
    const int grid = grid_cap(d.rows);
    if (d.inverse_rope) {
        if (d.quant_mode != QuantMode::NONE) return cudaErrorNotSupported;
        rope_hadamard_row_kernel<T, HeadDim, Interleaved, true, 0><<<grid, 128, 0, stream>>>(d);
        return cudaGetLastError();
    }
    switch (d.quant_mode) {
        case QuantMode::NONE:
            rope_hadamard_row_kernel<T, HeadDim, Interleaved, false, 0><<<grid, 128, 0, stream>>>(d);
            return cudaGetLastError();
        case QuantMode::FP8_E4M3:
            rope_hadamard_row_kernel<T, HeadDim, Interleaved, false, 1><<<grid, 128, 0, stream>>>(d);
            return cudaGetLastError();
        case QuantMode::MXFP4:
            rope_hadamard_row_kernel<T, HeadDim, Interleaved, false, 2><<<grid, 128, 0, stream>>>(d);
            return cudaGetLastError();
        case QuantMode::NVFP4:
            rope_hadamard_row_kernel<T, HeadDim, Interleaved, false, 3><<<grid, 128, 0, stream>>>(d);
            return cudaGetLastError();
    }
    return cudaErrorNotSupported;
}

template <class T, int BlockSize>
cudaError_t dispatch_moe_block_qmode(const MoeFusedHadamardDesc& d, cudaStream_t stream) {
    const int grid = grid_cap(d.num_routed);
    switch (d.quant_mode) {
        case QuantMode::NONE:
            moe_block_row_kernel<T, BlockSize, 0><<<grid, 128, 0, stream>>>(d);
            return cudaGetLastError();
        case QuantMode::FP8_E4M3:
            moe_block_row_kernel<T, BlockSize, 1><<<grid, 128, 0, stream>>>(d);
            return cudaGetLastError();
        case QuantMode::MXFP4:
            moe_block_row_kernel<T, BlockSize, 2><<<grid, 128, 0, stream>>>(d);
            return cudaGetLastError();
        case QuantMode::NVFP4:
            moe_block_row_kernel<T, BlockSize, 3><<<grid, 128, 0, stream>>>(d);
            return cudaGetLastError();
    }
    return cudaErrorNotSupported;
}

template <class T, int Dim>
cudaError_t dispatch_moe_cta_qmode(const MoeFusedHadamardDesc& d, cudaStream_t stream) {
    const int grid = grid_cap(d.num_routed);
    const size_t smem = size_t(Dim) * sizeof(float);
    switch (d.quant_mode) {
        case QuantMode::NONE:
            moe_fullrow_cta_kernel<T, Dim, 0><<<grid, 256, smem, stream>>>(d);
            return cudaGetLastError();
        case QuantMode::FP8_E4M3:
            moe_fullrow_cta_kernel<T, Dim, 1><<<grid, 256, smem, stream>>>(d);
            return cudaGetLastError();
        case QuantMode::MXFP4:
            moe_fullrow_cta_kernel<T, Dim, 2><<<grid, 256, smem, stream>>>(d);
            return cudaGetLastError();
        case QuantMode::NVFP4:
            moe_fullrow_cta_kernel<T, Dim, 3><<<grid, 256, smem, stream>>>(d);
            return cudaGetLastError();
    }
    return cudaErrorNotSupported;
}

}  // namespace rope_moe_detail

cudaError_t launch_rope_hadamard(const RopeHadamardDesc& d, cudaStream_t stream) {
    using namespace rope_moe_detail;
    if (d.rows < 0 || d.num_heads < 1 || d.head_dim < 16 || d.head_dim > 256 || !is_pow2(d.head_dim))
        return cudaErrorInvalidValue;
    if (d.rows == 0) return cudaSuccess;
    if (!d.x_ptr || !d.cos_ptr || !d.sin_ptr || !d.out_ptr) return cudaErrorInvalidValue;

    if (d.dtype == DType::FP32) return cudaErrorNotSupported;
    if (d.head_dim != 64 && d.head_dim != 128 && d.head_dim != 256) return cudaErrorNotSupported;

    const int64_t expected_x_stride = int64_t(d.num_heads) * d.head_dim;
    const int64_t expected_out_stride =
        (d.quant_mode == QuantMode::MXFP4 || d.quant_mode == QuantMode::NVFP4)
            ? (int64_t(d.num_heads) * (d.head_dim >> 1))
            : expected_x_stride;
    if (d.x_row_stride != expected_x_stride || d.out_row_stride != expected_out_stride)
        return cudaErrorNotSupported;
    if (d.cos_row_stride != 0 && d.cos_row_stride != (d.head_dim >> 1))
        return cudaErrorNotSupported;

    const uintptr_t align_mask =
        (d.quant_mode == QuantMode::NONE) ? 15u : ((d.quant_mode == QuantMode::FP8_E4M3) ? 7u : 3u);
    if ((uintptr_t(d.x_ptr) & 15u) != 0u || (uintptr_t(d.out_ptr) & align_mask) != 0u)
        return cudaErrorNotSupported;

    if (d.quant_mode != QuantMode::NONE) {
        if (!d.scales_ptr || d.group_size < 16 || !is_pow2(d.group_size) || (d.head_dim % d.group_size) != 0)
            return cudaErrorInvalidValue;
        if (d.quant_mode == QuantMode::FP8_E4M3 && (d.group_size < 32 || d.group_size > 256))
            return cudaErrorNotSupported;
        if (d.quant_mode == QuantMode::MXFP4 && d.group_size != 32) return cudaErrorInvalidValue;
        if (d.quant_mode == QuantMode::NVFP4 && d.group_size != 16) return cudaErrorInvalidValue;
        if (d.scale_layout != ScaleLayout::ROW_MAJOR &&
            d.scale_layout != ScaleLayout::BLACKWELL_SWIZZLED_128x4)
            return cudaErrorNotSupported;
        if (d.scale_layout == ScaleLayout::BLACKWELL_SWIZZLED_128x4 &&
            d.quant_mode == QuantMode::FP8_E4M3 && d.scale_mode != ScaleMode::UE8M0_POW2)
            return cudaErrorInvalidValue;

        cudaError_t err = maybe_zero_swizzle_tail(
            d.scales_ptr, d.rows * int64_t(d.num_heads),
            d.head_dim / d.group_size, d.quant_mode, d.scale_layout, stream
        );
        if (err != cudaSuccess) return err;
    }

    auto run_typed = [&]<class T>() -> cudaError_t {
        if (!d.interleaved) {
            switch (d.head_dim) {
                case 64:  return dispatch_rope_qmode<T, 64, false>(d, stream);
                case 128: return dispatch_rope_qmode<T, 128, false>(d, stream);
                case 256: return dispatch_rope_qmode<T, 256, false>(d, stream);
            }
        } else {
            switch (d.head_dim) {
                case 64:  return dispatch_rope_qmode<T, 64, true>(d, stream);
                case 128: return dispatch_rope_qmode<T, 128, true>(d, stream);
                case 256: return dispatch_rope_qmode<T, 256, true>(d, stream);
            }
        }
        return cudaErrorNotSupported;
    };

    if (d.dtype == DType::BF16) return run_typed.template operator()<__nv_bfloat16>();
    if (d.dtype == DType::FP16) return run_typed.template operator()<__half>();
    return cudaErrorNotSupported;
}

cudaError_t launch_moe_fused_hadamard(const MoeFusedHadamardDesc& d, cudaStream_t stream) {
    using namespace rope_moe_detail;
    if (d.num_routed < 0 || d.dim < 16) return cudaErrorInvalidValue;
    if (d.num_routed == 0) return cudaSuccess;
    if (!d.gate_ptr || !d.out_ptr) return cudaErrorInvalidValue;

    if (d.dtype == DType::FP32) return cudaErrorNotSupported;

    const int64_t expected_out_stride =
        (d.quant_mode == QuantMode::MXFP4 || d.quant_mode == QuantMode::NVFP4) ? (d.dim >> 1) : d.dim;
    if (d.gate_row_stride != d.dim || d.out_row_stride != expected_out_stride)
        return cudaErrorNotSupported;
    if (d.up_ptr && d.up_row_stride != d.dim) return cudaErrorNotSupported;

    const uintptr_t out_align =
        (d.quant_mode == QuantMode::NONE) ? 15u : ((d.quant_mode == QuantMode::FP8_E4M3) ? 7u : 3u);
    if ((uintptr_t(d.gate_ptr) & 15u) != 0u || (uintptr_t(d.out_ptr) & out_align) != 0u)
        return cudaErrorNotSupported;
    if (d.up_ptr && (uintptr_t(d.up_ptr) & 15u) != 0u) return cudaErrorNotSupported;

    if (d.quant_mode != QuantMode::NONE) {
        if (!d.scales_ptr || d.group_size < 16 || !is_pow2(d.group_size) || (d.dim % d.group_size) != 0)
            return cudaErrorInvalidValue;
        if (d.scale_layout == ScaleLayout::DEEPGEMM_UE8M0_PACKED)
            return cudaErrorNotSupported;  // Delegated cleanly to common/ exact packer
        if (d.quant_mode == QuantMode::FP8_E4M3 && (d.group_size < 32 || d.group_size > 256))
            return cudaErrorNotSupported;
        if (d.quant_mode == QuantMode::MXFP4 && d.group_size != 32) return cudaErrorInvalidValue;
        if (d.quant_mode == QuantMode::NVFP4 && d.group_size != 16) return cudaErrorInvalidValue;
        if (d.scale_layout == ScaleLayout::BLACKWELL_SWIZZLED_128x4 &&
            d.quant_mode == QuantMode::FP8_E4M3 && d.scale_mode != ScaleMode::UE8M0_POW2)
            return cudaErrorInvalidValue;
    }

    auto maybe_zero = [&]() -> cudaError_t {
        if (d.quant_mode == QuantMode::NONE) return cudaSuccess;
        return maybe_zero_swizzle_tail(
            d.scales_ptr, d.num_routed, d.dim / d.group_size, d.quant_mode, d.scale_layout, stream
        );
    };

    if (d.hadamard_block_size > 0) {
        const int b = d.hadamard_block_size;
        if (b != 16 && b != 32 && b != 64 && b != 128 && b != 256) return cudaErrorNotSupported;
        if ((d.dim % b) != 0) return cudaErrorInvalidValue;
        if (d.quant_mode != QuantMode::NONE && d.group_size > b) return cudaErrorNotSupported;

        cudaError_t zerr = maybe_zero();
        if (zerr != cudaSuccess) return zerr;

        auto run_block = [&]<class T>() -> cudaError_t {
            switch (b) {
                case 16:  return dispatch_moe_block_qmode<T, 16>(d, stream);
                case 32:  return dispatch_moe_block_qmode<T, 32>(d, stream);
                case 64:  return dispatch_moe_block_qmode<T, 64>(d, stream);
                case 128: return dispatch_moe_block_qmode<T, 128>(d, stream);
                case 256: return dispatch_moe_block_qmode<T, 256>(d, stream);
            }
            return cudaErrorNotSupported;
        };
        if (d.dtype == DType::BF16) return run_block.template operator()<__nv_bfloat16>();
        if (d.dtype == DType::FP16) return run_block.template operator()<__half>();
        return cudaErrorNotSupported;
    }

    // Full-row Sylvester H_dim
    if (!is_pow2(d.dim)) return cudaErrorInvalidValue;
    if (d.dim == 256) {
        if (d.quant_mode != QuantMode::NONE && d.group_size > 256) return cudaErrorNotSupported;
        cudaError_t zerr = maybe_zero();
        if (zerr != cudaSuccess) return zerr;
        if (d.dtype == DType::BF16) return dispatch_moe_block_qmode<__nv_bfloat16, 256>(d, stream);
        if (d.dtype == DType::FP16) return dispatch_moe_block_qmode<__half, 256>(d, stream);
        return cudaErrorNotSupported;
    }
    if (d.dim == 512 || d.dim == 1024 || d.dim == 2048 || d.dim == 4096 || d.dim == 8192) {
        cudaError_t zerr = maybe_zero();
        if (zerr != cudaSuccess) return zerr;
        auto run_cta = [&]<class T>() -> cudaError_t {
            switch (d.dim) {
                case 512:  return dispatch_moe_cta_qmode<T, 512>(d, stream);
                case 1024: return dispatch_moe_cta_qmode<T, 1024>(d, stream);
                case 2048: return dispatch_moe_cta_qmode<T, 2048>(d, stream);
                case 4096: return dispatch_moe_cta_qmode<T, 4096>(d, stream);
                case 8192: return dispatch_moe_cta_qmode<T, 8192>(d, stream);
            }
            return cudaErrorNotSupported;
        };
        if (d.dtype == DType::BF16) return run_cta.template operator()<__nv_bfloat16>();
        if (d.dtype == DType::FP16) return run_cta.template operator()<__half>();
    }
    return cudaErrorNotSupported;
}

}  // namespace fhad::FHAD_ROPE_MOE_NS
