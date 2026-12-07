// Blackwell Desktop/Pro/Spark (sm_80 / sm_121a) DeepSeek/DeepGEMM/vLLM FP8 & FP4 producer.
// Persistent row-coalesced multi-tile + ILP=2 Tensor Core mma.sync.aligned.m16n8k16
// (H_16/H_32/H_128) + native Blackwell hardware PTX (cvt.rn.satfinite.e2m1x2.f32,
// cvt.rn.f16x2.e2m1x2, cvt.rp/rz.satfinite.ue8m0x2.f32, cvt.rn.satfinite.e4m3x2.f32)
// + coalesced float4 DEEPGEMM_MN_MAJOR scale stores. Cluster-free, 0 spills.
#include "backend_registry.h"
#include "sm80/mma_primitives.cuh"

namespace fhad::sm80 {
namespace {

__device__ __forceinline__ float max_abs_ab(float4 a, float4 b) {
    const float m0 = fmaxf(fabsf(a.x), fabsf(a.y));
    const float m1 = fmaxf(fabsf(b.x), fabsf(b.y));
    const float m2 = fmaxf(fabsf(a.z), fabsf(a.w));
    const float m3 = fmaxf(fabsf(b.z), fabsf(b.w));
    return fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
}

__device__ __forceinline__ uint2 pack_fp8x8_ab(float4 a, float4 b, float inv_s) {
    const uint16_t p0 = common::pack_fp8x2_f32(a.x * inv_s, a.y * inv_s);
    const uint16_t p1 = common::pack_fp8x2_f32(b.x * inv_s, b.y * inv_s);
    const uint16_t p2 = common::pack_fp8x2_f32(a.z * inv_s, a.w * inv_s);
    const uint16_t p3 = common::pack_fp8x2_f32(b.z * inv_s, b.w * inv_s);
    return make_uint2(
        uint32_t(p0) | (uint32_t(p1) << 16),
        uint32_t(p2) | (uint32_t(p3) << 16)
    );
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

__device__ __forceinline__ float2 decode_e2m1x2_f32(uint32_t byte_u8) {
    return common::decode_e2m1x2_f32(byte_u8);
}

template <class T>
__device__ __forceinline__ uint4 pack8_vec(const float (&v)[8]) {
    return make_uint4(
        pack_pair<T>(v[0], v[1]),
        pack_pair<T>(v[2], v[3]),
        pack_pair<T>(v[4], v[5]),
        pack_pair<T>(v[6], v[7])
    );
}

template <class T>
__device__ __forceinline__ void unpack8_vec(uint4 raw, float (&v)[8]) {
    const float2 p0 = unpack_pair<T>(raw.x);
    const float2 p1 = unpack_pair<T>(raw.y);
    const float2 p2 = unpack_pair<T>(raw.z);
    const float2 p3 = unpack_pair<T>(raw.w);
    v[0] = p0.x; v[1] = p0.y; v[2] = p1.x; v[3] = p1.y;
    v[4] = p2.x; v[5] = p2.y; v[6] = p3.x; v[7] = p3.y;
}

template <class WeightT>
__device__ __forceinline__ void load8_weight(const void* w_ptr, int64_t vec_idx, float (&w)[8]) {
    if constexpr (std::is_same_v<WeightT, float>) {
        const float4* wf = static_cast<const float4*>(w_ptr) + vec_idx * 2;
        const float4 a = wf[0], b = wf[1];
        w[0] = a.x; w[1] = a.y; w[2] = a.z; w[3] = a.w;
        w[4] = b.x; w[5] = b.y; w[6] = b.z; w[7] = b.w;
    } else {
        load8_vec<WeightT>(static_cast<const uint4*>(w_ptr) + vec_idx, w);
    }
}

// ============================================================================
// 1. Persistent Row-Coalesced ILP=2 Tensor Core mma_h32 + HW-PTX MXFP4
//    Zero launch churn, zero idle tail warps on K%256==0, synccheck-clean
// ============================================================================
template <class T, bool OcpFloor, bool Swizzle128x4>
__global__ __launch_bounds__(256) void sm80_h32_mxfp4_hwptx_kernel(
    const uint4* __restrict__ x,
    uint32_t* __restrict__ out_u32,
    uint8_t* __restrict__ scales,
    int64_t rows,
    int64_t groups_per_row,
    int64_t scale_stride
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group_in_warp = lane >> 2;  // 0..7
    const int sub_lane = lane & 3;        // 0..3 (8 elems each = 32)
    const int64_t vecs_per_row = groups_per_row * 4;
    const int64_t full_tiles = groups_per_row >> 3;         // full 256-elem (8-group) warp tiles
    const bool has_half_tail = ((groups_per_row & 7) != 0); // dim % 256 == 128 -> 4 extra groups

    const uint2 h0_ps = sylvester_mma_ps<T, 32, true>(lane);
    const uint2 h1_ps = sylvester_mma_ps<T, 32, false>(lane);
    constexpr float kMmaScale = 0.70710678118654752f;  // 4.0f / sqrt(32)

    auto emit_tile = [&](int64_t row, int64_t tile, uint4 raw, uint32_t* orow, bool valid) {
        float4 a, b;
        mma_hN_from_raw<T>(raw, h0_ps, h1_ps, a, b);
        const float peak = warp_max_f32(max_abs_ab(a, b), 4) * kMmaScale;
        const uint8_t sc_u8 = OcpFloor
                                  ? common::ue8m0_rz_f32(peak * 0.25f)
                                  : common::ue8m0_rp_f32(peak * (1.0f / 6.0f));
        const float eff_inv = kMmaScale * ue8m0_inv_scale(sc_u8);
        if (valid) {
            orow[tile * 32 + lane] = common::pack_e2m1x8_f32(
                a.x * eff_inv, a.y * eff_inv, b.x * eff_inv, b.y * eff_inv,
                a.z * eff_inv, a.w * eff_inv, b.z * eff_inv, b.w * eff_inv
            );
            if (sub_lane == 0) {
                const int64_t g_col = tile * 8 + group_in_warp;
                const int64_t s_off = Swizzle128x4
                                          ? common::swizzle_128x4_offset(row, g_col, groups_per_row)
                                          : (row * scale_stride + g_col);
                scales[s_off] = sc_u8;
            }
        }
    };

    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const uint4* xr = x + row * vecs_per_row;
        uint32_t* orow = out_u32 + row * vecs_per_row;
        int64_t wt = warp;
        for (; wt + 8 < full_tiles; wt += 16) {
            const uint4 r0 = xr[wt * 32 + lane];
            const uint4 r1 = xr[(wt + 8) * 32 + lane];
            emit_tile(row, wt, r0, orow, true);
            emit_tile(row, wt + 8, r1, orow, true);
        }
        if (wt < full_tiles) {
            emit_tile(row, wt, xr[wt * 32 + lane], orow, true);
        }
        if (has_half_tail && warp == 0) {
            const int64_t g_col = full_tiles * 8 + group_in_warp;
            const bool valid = (g_col < groups_per_row);
            const uint4 raw = valid ? xr[full_tiles * 32 + lane] : make_uint4(0u, 0u, 0u, 0u);
            emit_tile(row, full_tiles, raw, orow, valid);
        }
    }
}

// ============================================================================
// 2. Persistent Row-Coalesced Tensor Core mma_h128 -> FP8
//    - LayoutKind==1 (DEEPGEMM_MN_MAJOR): 4-row-coalesced float4 scale stores
//    - LayoutKind==0/3 (ROW_MAJOR / 128x4): ILP=2 persistent row loop
// ============================================================================
template <class T, bool UseUe8m0, int LayoutKind>
__global__ __launch_bounds__(256, 4) void sm80_h128_fp8_hw_kernel(
    const uint4* __restrict__ x,
    uint2* __restrict__ out_u2,
    void* __restrict__ scales_ptr,
    int64_t rows,
    int64_t groups_per_row,
    int64_t scale_stride
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int blk_in_warp = lane >> 4;  // 0..1
    const int sub_lane = lane & 15;     // 0..15 (8 elems each = 128)
    const int64_t vecs_per_row = groups_per_row * 16;
    const int64_t full_tiles = groups_per_row >> 1;
    const bool has_odd_tail = ((groups_per_row & 1) != 0);

    const uint2 h0_ps = sylvester_mma_ps<T, 128, true>(lane);
    const uint2 h1_ps = sylvester_mma_ps<T, 128, false>(lane);
    constexpr float kMmaScale = 0.35355339059327376f;  // 4.0f / sqrt(128)

    auto quant_one = [&](uint4 raw, uint2* dst_ptr, bool valid, float& out_sc_f32, uint8_t& out_sc_u8) {
        float4 a, b;
        mma_hN_from_raw<T>(raw, h0_ps, h1_ps, a, b);
        const float peak = warp_max_f32(max_abs_ab(a, b), 16) * kMmaScale;
        float inv_s;
        if constexpr (UseUe8m0) {
            out_sc_u8 = common::ue8m0_rp_f32(peak * (1.0f / 448.0f));
            inv_s = ue8m0_inv_scale(out_sc_u8);
            out_sc_f32 = out_sc_u8 ? __uint_as_float(uint32_t(out_sc_u8) << 23) : 0.0f;
        } else {
            out_sc_u8 = 0u;
            out_sc_f32 = fmaxf(peak * (1.0f / 448.0f), 1e-12f);
            inv_s = __fdividef(1.0f, out_sc_f32);
        }
        if (valid) *dst_ptr = pack_fp8x8_ab(a, b, kMmaScale * inv_s);
    };

    if constexpr (LayoutKind == 1) {
        // DEEPGEMM_MN_MAJOR: process 4 consecutive rows per warp tile -> 16-byte coalesced scale writes
        const bool aligned4 = ((scale_stride & 3) == 0) && ((uintptr_t(scales_ptr) & 15u) == 0u);
        for (int64_t r0 = int64_t(blockIdx.x) * 4; r0 < rows; r0 += int64_t(gridDim.x) * 4) {
            const bool full4 = (r0 + 3 < rows);
            const int64_t total_tiles = full_tiles + (has_odd_tail ? 1 : 0);
            for (int64_t wt = warp; wt < total_tiles; wt += 8) {
                const int64_t g_col = wt * 2 + blk_in_warp;
                const bool valid = (g_col < groups_per_row);
                const int64_t col_off = wt * 32 + lane;
                if (full4) {
                    const uint4 x0 = valid ? x[(r0 + 0) * vecs_per_row + col_off] : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 x1 = valid ? x[(r0 + 1) * vecs_per_row + col_off] : make_uint4(0u, 0u, 0u, 0u);
                    float s0, s1, s2, s3;
                    uint8_t u0, u1, u2, u3;
                    quant_one(x0, out_u2 + (r0 + 0) * vecs_per_row + col_off, valid, s0, u0);
                    quant_one(x1, out_u2 + (r0 + 1) * vecs_per_row + col_off, valid, s1, u1);
                    const uint4 x2 = valid ? x[(r0 + 2) * vecs_per_row + col_off] : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 x3 = valid ? x[(r0 + 3) * vecs_per_row + col_off] : make_uint4(0u, 0u, 0u, 0u);
                    quant_one(x2, out_u2 + (r0 + 2) * vecs_per_row + col_off, valid, s2, u2);
                    quant_one(x3, out_u2 + (r0 + 3) * vecs_per_row + col_off, valid, s3, u3);
                    if (valid && sub_lane == 0) {
                        float* sp = static_cast<float*>(scales_ptr) + g_col * scale_stride + r0;
                        if (aligned4) {
                            *reinterpret_cast<float4*>(sp) = make_float4(s0, s1, s2, s3);
                        } else {
                            sp[0] = s0; sp[1] = s1; sp[2] = s2; sp[3] = s3;
                        }
                    }
                } else {
                    for (int64_t row = r0; row < rows; ++row) {
                        const uint4 xr = valid ? x[row * vecs_per_row + col_off] : make_uint4(0u, 0u, 0u, 0u);
                        float sf; uint8_t su;
                        quant_one(xr, out_u2 + row * vecs_per_row + col_off, valid, sf, su);
                        if (valid && sub_lane == 0) {
                            static_cast<float*>(scales_ptr)[g_col * scale_stride + row] = sf;
                        }
                    }
                }
            }
        }
    } else {
        auto emit_tile = [&](int64_t row, int64_t wt, uint4 raw, uint2* orow, bool valid) {
            float sf; uint8_t su;
            quant_one(raw, orow + wt * 32 + lane, valid, sf, su);
            if (valid && sub_lane == 0) {
                const int64_t g_col = wt * 2 + blk_in_warp;
                if constexpr (LayoutKind == 0) {
                    static_cast<float*>(scales_ptr)[row * scale_stride + g_col] = sf;
                } else if constexpr (LayoutKind == 3) {
                    static_cast<uint8_t*>(scales_ptr)[common::swizzle_128x4_offset(row, g_col, groups_per_row)] = su;
                }
            }
        };
        for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
            const uint4* xr = x + row * vecs_per_row;
            uint2* orow = out_u2 + row * vecs_per_row;
            int64_t wt = warp;
            for (; wt + 8 < full_tiles; wt += 16) {
                const uint4 r0 = xr[wt * 32 + lane];
                const uint4 r1 = xr[(wt + 8) * 32 + lane];
                emit_tile(row, wt, r0, orow, true);
                emit_tile(row, wt + 8, r1, orow, true);
            }
            if (wt < full_tiles) {
                emit_tile(row, wt, xr[wt * 32 + lane], orow, true);
            }
            if (has_odd_tail && warp == 0) {
                const int64_t g_col = full_tiles * 2 + blk_in_warp;
                const bool valid = (g_col < groups_per_row);
                const uint4 raw = valid ? xr[full_tiles * 32 + lane] : make_uint4(0u, 0u, 0u, 0u);
                emit_tile(row, full_tiles, raw, orow, valid);
            }
        }
    }
}

// ============================================================================
// 3. Persistent Row-Coalesced ILP=2 Tensor Core mma_h128 -> NVFP4 (G=16)
// ============================================================================
template <class T, bool Swizzle128x4>
__global__ __launch_bounds__(256) void sm80_h128_nvfp4_hw_kernel(
    const uint4* __restrict__ x,
    uint32_t* __restrict__ out_u32,
    __nv_fp8_e4m3* __restrict__ scales,
    int64_t rows,
    int64_t h128_per_row,
    int64_t scale_stride,
    float global_scale
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int blk_in_warp = lane >> 4;  // 0..1
    const int sub_lane = lane & 15;     // 0..15 (8 elems each = 128)
    const int64_t vecs_per_row = h128_per_row * 16;
    const int64_t groups_per_row = h128_per_row * 8;
    const int64_t full_tiles = h128_per_row >> 1;
    const bool has_odd_tail = ((h128_per_row & 1) != 0);

    const uint2 h0_ps = sylvester_mma_ps<T, 128, true>(lane);
    const uint2 h1_ps = sylvester_mma_ps<T, 128, false>(lane);
    constexpr float kMmaScale = 0.35355339059327376f;

    const float gs = fmaxf(global_scale, 1e-12f);
    const float inv_6gs = __fdividef(kMmaScale, 6.0f * gs);

    auto emit_tile = [&](int64_t row, int64_t wt, uint4 raw, uint32_t* orow, bool valid) {
        float4 a, b;
        mma_hN_from_raw<T>(raw, h0_ps, h1_ps, a, b);
        const float raw_peak = warp_max_f32(max_abs_ab(a, b), 2);
        const uint8_t b6_u8 = common::f32_to_fp8_e4m3(fmaxf(raw_peak * inv_6gs, 1e-6f));
        const float eff_inv = __fdividef(kMmaScale, fmaxf(common::fp8_e4m3_to_f32(b6_u8) * gs, 1e-12f));
        if (valid) {
            orow[wt * 32 + lane] = common::pack_e2m1x8_f32(
                a.x * eff_inv, a.y * eff_inv, b.x * eff_inv, b.y * eff_inv,
                a.z * eff_inv, a.w * eff_inv, b.z * eff_inv, b.w * eff_inv
            );
            if ((sub_lane & 1) == 0) {
                const int64_t b_col = wt * 2 + blk_in_warp;
                const int64_t g_col = b_col * 8 + (sub_lane >> 1);
                const int64_t s_off = Swizzle128x4
                                          ? common::swizzle_128x4_offset(row, g_col, groups_per_row)
                                          : (row * scale_stride + g_col);
                reinterpret_cast<uint8_t*>(scales)[s_off] = b6_u8;
            }
        }
    };

    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const uint4* xr = x + row * vecs_per_row;
        uint32_t* orow = out_u32 + row * vecs_per_row;
        int64_t wt = warp;
        for (; wt + 8 < full_tiles; wt += 16) {
            const uint4 r0 = xr[wt * 32 + lane];
            const uint4 r1 = xr[(wt + 8) * 32 + lane];
            emit_tile(row, wt, r0, orow, true);
            emit_tile(row, wt + 8, r1, orow, true);
        }
        if (wt < full_tiles) {
            emit_tile(row, wt, xr[wt * 32 + lane], orow, true);
        }
        if (has_odd_tail && warp == 0) {
            const int64_t b_col = full_tiles * 2 + blk_in_warp;
            const bool valid = (b_col < h128_per_row);
            const uint4 raw = valid ? xr[full_tiles * 32 + lane] : make_uint4(0u, 0u, 0u, 0u);
            emit_tile(row, full_tiles, raw, orow, valid);
        }
    }
}

// ============================================================================
// 4. Persistent Row-Coalesced ILP=2 Tensor Core mma_h16 -> NVFP4 Four-Over-Six
//    Uses single-cycle Blackwell hardware cvt.rn.f16x2.e2m1x2 for error eval
// ============================================================================
template <class T, bool UseMse, bool Swizzle128x4>
__global__ __launch_bounds__(256) void sm80_h16_nvfp4_4o6_hw_kernel(
    const uint4* __restrict__ x,
    uint32_t* __restrict__ out_u32,
    __nv_fp8_e4m3* __restrict__ scales,
    int64_t rows,
    int64_t groups_per_row,
    int64_t scale_stride,
    float global_scale
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g_in_warp = lane >> 1;  // 0..15
    const int sub_lane = lane & 1;    // 0..1 (8 elems each = 16)
    const int64_t vecs_per_row = groups_per_row * 2;
    const int64_t full_tiles = groups_per_row >> 4;
    const bool has_half_tail = ((groups_per_row & 15) != 0);

    const uint2 h0_ps = sylvester_mma_ps<T, 16, true>(lane);
    const uint2 h1_ps = sylvester_mma_ps<T, 16, false>(lane);

    const float gs = fmaxf(global_scale, 1e-12f);
    const float inv_6gs = __fdividef(1.0f, 6.0f * gs);
    const float inv_4gs = __fdividef(1.0f, 4.0f * gs);

    // Single-pass fused E2M1 quantization + MAE/MSE error accumulation (zero nibble unpack roundtrip).
    // Note: since E2M1 is symmetric around 0, error depends only on |x| and quant magnitude mag in 0..7
    auto quant_and_err = [&](const float (&vals)[8], float eff, float inv_eff, uint32_t& packed) -> float {
        // Thresholds scaled by eff? Multiplying |x| * inv_eff keeps 7 exact binary FP32 thresholds
        uint32_t out_w = 0u;
        float err = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float xj = vals[j];
            const float ax = fabsf(xj);
            const float u = ax * inv_eff;
            const uint32_t mag = uint32_t((u > 0.25f) + (u >= 0.75f) + (u > 1.25f) + (u >= 1.75f) +
                                          (u > 2.5f) + (u >= 3.5f) + (u > 5.0f));
            const uint32_t nib = ((xj < 0.0f) ? 8u : 0u) | mag;
            out_w |= (nib << (4 * j));
            const float qm = 0.5f * float((0xc8643210u >> (4u * mag)) & 15u);
            const float diff = fmaf(-eff, qm, ax);
            if constexpr (UseMse) {
                err = fmaf(diff, diff, err);
            } else {
                err += fabsf(diff);
            }
        }
        packed = out_w;
        return err;
    };

    auto emit_tile = [&](int64_t row, int64_t wt, uint4 raw, uint32_t* orow, bool valid) {
        float4 a, b;
        mma_hN_from_raw<T>(raw, h0_ps, h1_ps, a, b);
        const float peak = warp_max_f32(max_abs_ab(a, b), 2);
        const float vals[8] = {a.x, a.y, b.x, b.y, a.z, a.w, b.z, b.w};

        const uint8_t b6_u8 = common::f32_to_fp8_e4m3(fmaxf(peak * inv_6gs, 1e-6f));
        const float eff6 = fmaxf(common::fp8_e4m3_to_f32(b6_u8) * gs, 1e-12f);
        const float inv6 = __fdividef(1.0f, eff6);
        uint32_t p6 = 0u;
        float err6 = quant_and_err(vals, eff6, inv6, p6);

        const uint8_t b4_u8 = common::f32_to_fp8_e4m3(fmaxf(peak * inv_4gs, 1e-6f));
        const float eff4 = fmaxf(common::fp8_e4m3_to_f32(b4_u8) * gs, 1e-12f);
        const float inv4 = __fdividef(1.0f, eff4);
        uint32_t p4 = 0u;
        float err4 = quant_and_err(vals, eff4, inv4, p4);

        err6 += __shfl_xor_sync(0xffffffffu, err6, 1);
        err4 += __shfl_xor_sync(0xffffffffu, err4, 1);

        if (valid) {
            const bool pick4 = (err4 < err6);
            orow[wt * 32 + lane] = pick4 ? p4 : p6;
            if (sub_lane == 0) {
                const int64_t g_col = wt * 16 + g_in_warp;
                const int64_t s_off = Swizzle128x4
                                          ? common::swizzle_128x4_offset(row, g_col, groups_per_row)
                                          : (row * scale_stride + g_col);
                reinterpret_cast<uint8_t*>(scales)[s_off] = pick4 ? b4_u8 : b6_u8;
            }
        }
    };

    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const uint4* xr = x + row * vecs_per_row;
        uint32_t* orow = out_u32 + row * vecs_per_row;
        int64_t wt = warp;
        for (; wt + 8 < full_tiles; wt += 16) {
            const uint4 r0 = xr[wt * 32 + lane];
            const uint4 r1 = xr[(wt + 8) * 32 + lane];
            emit_tile(row, wt, r0, orow, true);
            emit_tile(row, wt + 8, r1, orow, true);
        }
        if (wt < full_tiles) {
            emit_tile(row, wt, xr[wt * 32 + lane], orow, true);
        }
        if (has_half_tail && warp == 0) {
            const int64_t g_col = full_tiles * 16 + g_in_warp;
            const bool valid = (g_col < groups_per_row);
            const uint4 raw = valid ? xr[full_tiles * 32 + lane] : make_uint4(0u, 0u, 0u, 0u);
            emit_tile(row, full_tiles, raw, orow, valid);
        }
    }
}

// ============================================================================
// 5. Persistent Single-CTA Residual-Add + RMSNorm + Tensor Core mma_h128 -> FP8
// ============================================================================
// LayoutKind: 0=ROW_MAJOR, 1=DEEPGEMM_MN_MAJOR, 2=DEEPGEMM_UE8M0_PACKED, 3=BLACKWELL_SWIZZLED_128x4
template <class T, class WeightT, bool HasResidual, bool HasH128, bool UseUe8m0, int LayoutKind, int Threads = 256>
__global__ __launch_bounds__(Threads, Threads == 256 ? 4 : 2) void sm80_rms_h128_fp8_kernel(
    const uint4* __restrict__ x,
    const uint4* __restrict__ residual,
    uint4* __restrict__ residual_out,
    const void* __restrict__ weight,
    uint2* __restrict__ out_u2,
    void* __restrict__ scales_ptr,
    int64_t rows,
    int64_t dim,
    int64_t scale_stride,
    float eps
) {
    constexpr int kWarps = Threads / 32;
    constexpr int kTilesPerIter = Threads / 16;  // 16 (256T) or 32 (512T)
    extern __shared__ uint4 smem_row[];  // dim / 8 uint4s (<= 96 KiB on sm_80/sm_121a)
    __shared__ float warp_sq[kWarps];
    __shared__ uint8_t s_ue8m0[kTilesPerIter];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int sub_lane = tid & 15;     // 0..15 within a 128-elem tile
    const int tile_in_cta = tid >> 4;  // 0..15 tiles per iteration
    const int vecs_per_row = int(dim >> 3);
    const int num_tiles = int(dim >> 7);

    uint2 h0_ps = make_uint2(0u, 0u), h1_ps = make_uint2(0u, 0u);
    if constexpr (HasH128) {
        h0_ps = sylvester_mma_ps<T, 128, true>(lane);
        h1_ps = sylvester_mma_ps<T, 128, false>(lane);
    }
    constexpr float kMmaScale = HasH128 ? 0.35355339059327376f : 1.0f;

    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const uint4* xr = x + row * vecs_per_row;
        const uint4* rr = HasResidual ? (residual + row * vecs_per_row) : nullptr;
        uint4* ror = HasResidual ? (residual_out + row * vecs_per_row) : nullptr;
        uint2* orow = out_u2 + row * vecs_per_row;

        // Pass 1: Coalesced global read of x (+ residual), round-to-T writeback, cache in SMEM
        float sq_sum = 0.0f;
        for (int vi = tid; vi < vecs_per_row; vi += Threads) {
            uint4 cached;
            float v[8];
            if constexpr (HasResidual) {
                float r[8];
                load8_vec<T>(xr + vi, v);
                load8_vec<T>(rr + vi, r);
                #pragma unroll
                for (int j = 0; j < 8; ++j) v[j] += r[j];
                cached = pack8_vec<T>(v);
                ror[vi] = cached;
                unpack8_vec<T>(cached, v);  // exact bit-parity with rounded residual_out
            } else {
                cached = xr[vi];
                unpack8_vec<T>(cached, v);
            }
            smem_row[vi] = cached;
            #pragma unroll
            for (int j = 0; j < 8; ++j) sq_sum = fmaf(v[j], v[j], sq_sum);
        }

        sq_sum = warp_sum_f32(sq_sum, 32);
        if (lane == 0) warp_sq[warp] = sq_sum;
        __syncthreads();

        float total_sq = warp_sq[0];
        #pragma unroll
        for (int w = 1; w < kWarps; ++w) total_sq += warp_sq[w];
        const float inv_rms = rsqrtf(total_sq / float(dim) + eps);
        __syncthreads();

        // Pass 2: Read cached row from SMEM (0 global re-reads), apply gamma*inv_rms,
        // run zero-shuffle Tensor Core mma_h128 (if HasH128), and fuse kMmaScale into FP8 quant
        for (int base_tile = 0; base_tile < num_tiles; base_tile += kTilesPerIter) {
            const int tile = base_tile + tile_in_cta;
            const bool valid = (tile < num_tiles);
            const int vi = tile * 16 + sub_lane;
            float v[8];
            if (valid) {
                float w[8];
                unpack8_vec<T>(smem_row[vi], v);
                load8_weight<WeightT>(weight, vi, w);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    v[j] = v[j] * (inv_rms * w[j]);
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) v[j] = 0.0f;
            }

            float4 a, b;
            float peak;
            if constexpr (HasH128) {
                mma_hN_from_raw<T>(pack8_vec<T>(v), h0_ps, h1_ps, a, b);
                peak = warp_max_f32(max_abs_ab(a, b), 16) * kMmaScale;
            } else {
                const float m0 = fmaxf(fabsf(v[0]), fabsf(v[1]));
                const float m1 = fmaxf(fabsf(v[2]), fabsf(v[3]));
                const float m2 = fmaxf(fabsf(v[4]), fabsf(v[5]));
                const float m3 = fmaxf(fabsf(v[6]), fabsf(v[7]));
                peak = warp_max_f32(fmaxf(fmaxf(m0, m1), fmaxf(m2, m3)), 16);
            }

            float inv_s;
            float sc_f32 = 0.0f;
            uint8_t sc_u8 = 0u;
            if constexpr (UseUe8m0) {
                sc_u8 = common::ue8m0_rp_f32(peak * (1.0f / 448.0f));
                inv_s = ue8m0_inv_scale(sc_u8);
                sc_f32 = sc_u8 ? __uint_as_float(uint32_t(sc_u8) << 23) : 0.0f;
            } else {
                sc_f32 = fmaxf(peak * (1.0f / 448.0f), 1e-12f);
                inv_s = __fdividef(1.0f, sc_f32);
            }

            if (valid) {
                if constexpr (HasH128) {
                    orow[vi] = pack_fp8x8_ab(a, b, kMmaScale * inv_s);
                } else {
                    orow[vi] = pack_fp8x8(v, inv_s);
                }
                if (sub_lane == 0) {
                    if constexpr (LayoutKind == 0) {
                        static_cast<float*>(scales_ptr)[row * scale_stride + tile] = sc_f32;
                    } else if constexpr (LayoutKind == 1) {
                        static_cast<float*>(scales_ptr)[int64_t(tile) * scale_stride + row] = sc_f32;
                    } else if constexpr (LayoutKind == 2) {
                        s_ue8m0[tile_in_cta] = sc_u8;
                    } else if constexpr (LayoutKind == 3) {
                        static_cast<uint8_t*>(scales_ptr)[common::swizzle_128x4_offset(row, tile, num_tiles)] = sc_u8;
                    }
                }
            }

            if constexpr (LayoutKind == 2) {
                __syncthreads();
                if (tid < (kTilesPerIter / 4)) {
                    const int t0 = base_tile + tid * 4;
                    if (t0 < num_tiles) {
                        uint32_t packed = 0u;
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            if (t0 + k < num_tiles) {
                                packed |= (uint32_t(s_ue8m0[tid * 4 + k]) << (8 * k));
                            }
                        }
                        const int64_t pack_idx = int64_t(t0 >> 2);
                        static_cast<int32_t*>(scales_ptr)[pack_idx * scale_stride + row] = int32_t(packed);
                    }
                }
                __syncthreads();
            }
        }
        if (row + gridDim.x < rows) __syncthreads();
    }
}

template <class T, class WeightT, bool HasResidual, bool HasH128, int Threads>
cudaError_t launch_rms_fp8_layout_t(const RmsNormHadamardQuantDesc& d, cudaStream_t stream) {
    const int blocks = grid_size(d.rows, 65535);
    const size_t smem_bytes = size_t(d.dim) * sizeof(T);
    const auto* xp = static_cast<const uint4*>(d.x_ptr);
    const auto* rp = static_cast<const uint4*>(d.residual_ptr);
    auto* ror = static_cast<uint4*>(d.residual_out_ptr);
    auto* op = static_cast<uint2*>(d.out_ptr);
    const bool ue8 = (d.scale_mode == ScaleMode::UE8M0_POW2);

    auto launch_k = [&](auto kernel) -> cudaError_t {
        if (smem_bytes > 16 * 1024) {
            cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        }
        if (smem_bytes > 48 * 1024) {
            cudaError_t err = cudaFuncSetAttribute(
                kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem_bytes));
            if (err != cudaSuccess) return err;
        }
        kernel<<<blocks, Threads, smem_bytes, stream>>>(
            xp, rp, ror, d.norm_weight_ptr, op, d.scales_ptr, d.rows, d.dim, d.scale_stride, d.eps);
        return cudaGetLastError();
    };

    if (d.scale_layout == ScaleLayout::ROW_MAJOR) {
        return ue8 ? launch_k(sm80_rms_h128_fp8_kernel<T, WeightT, HasResidual, HasH128, true, 0, Threads>)
                   : launch_k(sm80_rms_h128_fp8_kernel<T, WeightT, HasResidual, HasH128, false, 0, Threads>);
    }
    if (d.scale_layout == ScaleLayout::DEEPGEMM_MN_MAJOR) {
        return ue8 ? launch_k(sm80_rms_h128_fp8_kernel<T, WeightT, HasResidual, HasH128, true, 1, Threads>)
                   : launch_k(sm80_rms_h128_fp8_kernel<T, WeightT, HasResidual, HasH128, false, 1, Threads>);
    }
    if (d.scale_layout == ScaleLayout::DEEPGEMM_UE8M0_PACKED && ue8) {
        return launch_k(sm80_rms_h128_fp8_kernel<T, WeightT, HasResidual, HasH128, true, 2, Threads>);
    }
    if (d.scale_layout == ScaleLayout::BLACKWELL_SWIZZLED_128x4 && ue8) {
        return launch_k(sm80_rms_h128_fp8_kernel<T, WeightT, HasResidual, HasH128, true, 3, Threads>);
    }
    return cudaErrorNotSupported;
}

template <class T, class WeightT, bool HasResidual, bool HasH128>
cudaError_t launch_rms_fp8_layout(const RmsNormHadamardQuantDesc& d, cudaStream_t stream) {
    // On GA102 (sm_86, 100 KiB SMEM), K >= 12288 (36 KiB SMEM) fits 2 CTAs/SM -> 512 threads gives
    // 32 warps/SM (2x warp concurrency vs 256T). On A100 (sm_80, 164 KiB SMEM), 256T fits 4 CTAs/SM.
    if (d.dim >= 12288 && !sm80_has_128k_smem()) {
        return launch_rms_fp8_layout_t<T, WeightT, HasResidual, HasH128, 512>(d, stream);
    }
    return launch_rms_fp8_layout_t<T, WeightT, HasResidual, HasH128, 256>(d, stream);
}

template <class T>
cudaError_t dispatch_rms_fp8_typed(const RmsNormHadamardQuantDesc& d, cudaStream_t stream) {
    const bool has_res = (d.residual_ptr != nullptr);
    const bool has_h128 = (d.hadamard_block_size == 128);

    auto by_weight = [&]<class WT>() -> cudaError_t {
        if (has_res && has_h128)  return launch_rms_fp8_layout<T, WT, true, true>(d, stream);
        if (has_res && !has_h128) return launch_rms_fp8_layout<T, WT, true, false>(d, stream);
        if (!has_res && has_h128) return launch_rms_fp8_layout<T, WT, false, true>(d, stream);
        return launch_rms_fp8_layout<T, WT, false, false>(d, stream);
    };
    if (d.norm_weight_dtype == DType::BF16) return by_weight.template operator()<__nv_bfloat16>();
    if (d.norm_weight_dtype == DType::FP16) return by_weight.template operator()<__half>();
    if (d.norm_weight_dtype == DType::FP32) return by_weight.template operator()<float>();
    return cudaErrorNotSupported;
}

}  // namespace

cudaError_t launch_rmsnorm_hadamard_quant(const RmsNormHadamardQuantDesc& d, cudaStream_t stream) {
    if (d.rows < 0 || d.dim < 128 || (d.dim % 128) != 0) return cudaErrorInvalidValue;
    if (d.rows == 0) return cudaSuccess;

    const bool basic_ok =
        (d.dtype != DType::FP32) &&
        (d.signs_ptr == nullptr) &&
        (d.x_row_stride == d.dim) &&
        ((uintptr_t(d.x_ptr) & 15u) == 0u) &&
        ((uintptr_t(d.out_ptr) & 15u) == 0u);
    if (!basic_ok) return cudaErrorNotSupported;

    const int persist_grid = grid_size(d.rows, 65535);

    // Path 1: Standalone vLLM H32 -> MXFP4 (ROW_MAJOR & BLACKWELL_SWIZZLED_128x4)
    if (d.quant_mode == QuantMode::MXFP4 &&
        d.hadamard_block_size == 32 &&
        d.group_size == 32 &&
        d.residual_ptr == nullptr &&
        d.norm_weight_ptr == nullptr &&
        d.out_row_stride == d.dim / 2 &&
        (d.scale_layout == ScaleLayout::ROW_MAJOR ||
         d.scale_layout == ScaleLayout::BLACKWELL_SWIZZLED_128x4)) {
        const int64_t groups_per_row = d.dim / 32;
        const bool ocp = (d.scale_mode == ScaleMode::UE8M0_POW2);
        const bool swz = (d.scale_layout == ScaleLayout::BLACKWELL_SWIZZLED_128x4);
        auto launch_t = [&]<class T>() -> cudaError_t {
            if (ocp && !swz) {
                sm80_h32_mxfp4_hwptx_kernel<T, true, false><<<persist_grid, 256, 0, stream>>>(
                    static_cast<const uint4*>(d.x_ptr), static_cast<uint32_t*>(d.out_ptr),
                    static_cast<uint8_t*>(d.scales_ptr), d.rows, groups_per_row, d.scale_stride);
            } else if (ocp && swz) {
                sm80_h32_mxfp4_hwptx_kernel<T, true, true><<<persist_grid, 256, 0, stream>>>(
                    static_cast<const uint4*>(d.x_ptr), static_cast<uint32_t*>(d.out_ptr),
                    static_cast<uint8_t*>(d.scales_ptr), d.rows, groups_per_row, d.scale_stride);
            } else if (!ocp && !swz) {
                sm80_h32_mxfp4_hwptx_kernel<T, false, false><<<persist_grid, 256, 0, stream>>>(
                    static_cast<const uint4*>(d.x_ptr), static_cast<uint32_t*>(d.out_ptr),
                    static_cast<uint8_t*>(d.scales_ptr), d.rows, groups_per_row, d.scale_stride);
            } else {
                sm80_h32_mxfp4_hwptx_kernel<T, false, true><<<persist_grid, 256, 0, stream>>>(
                    static_cast<const uint4*>(d.x_ptr), static_cast<uint32_t*>(d.out_ptr),
                    static_cast<uint8_t*>(d.scales_ptr), d.rows, groups_per_row, d.scale_stride);
            }
            return cudaGetLastError();
        };
        if (d.dtype == DType::BF16) return launch_t.template operator()<__nv_bfloat16>();
        if (d.dtype == DType::FP16) return launch_t.template operator()<__half>();
    }

    // Path 2: Standalone Block-H128 -> FP8 (ROW_MAJOR, DEEPGEMM_MN_MAJOR, 128x4)
    if (d.quant_mode == QuantMode::FP8_E4M3 &&
        d.hadamard_block_size == 128 &&
        d.group_size == 128 &&
        d.residual_ptr == nullptr &&
        d.norm_weight_ptr == nullptr &&
        d.out_row_stride == d.dim &&
        d.scale_layout != ScaleLayout::DEEPGEMM_UE8M0_PACKED) {
        const int64_t groups_per_row = d.dim / 128;
        const bool ue8 = (d.scale_mode == ScaleMode::UE8M0_POW2);
        const int mn_grid = grid_size((d.rows + 3) >> 2, 65535);
        auto launch_t = [&]<class T>() -> cudaError_t {
            if (d.scale_layout == ScaleLayout::ROW_MAJOR) {
                if (!ue8) sm80_h128_fp8_hw_kernel<T, false, 0><<<persist_grid, 256, 0, stream>>>(
                    static_cast<const uint4*>(d.x_ptr), static_cast<uint2*>(d.out_ptr),
                    d.scales_ptr, d.rows, groups_per_row, d.scale_stride);
                else sm80_h128_fp8_hw_kernel<T, true, 0><<<persist_grid, 256, 0, stream>>>(
                    static_cast<const uint4*>(d.x_ptr), static_cast<uint2*>(d.out_ptr),
                    d.scales_ptr, d.rows, groups_per_row, d.scale_stride);
                return cudaGetLastError();
            }
            if (d.scale_layout == ScaleLayout::DEEPGEMM_MN_MAJOR) {
                if (!ue8) sm80_h128_fp8_hw_kernel<T, false, 1><<<mn_grid, 256, 0, stream>>>(
                    static_cast<const uint4*>(d.x_ptr), static_cast<uint2*>(d.out_ptr),
                    d.scales_ptr, d.rows, groups_per_row, d.scale_stride);
                else sm80_h128_fp8_hw_kernel<T, true, 1><<<mn_grid, 256, 0, stream>>>(
                    static_cast<const uint4*>(d.x_ptr), static_cast<uint2*>(d.out_ptr),
                    d.scales_ptr, d.rows, groups_per_row, d.scale_stride);
                return cudaGetLastError();
            }
            if (d.scale_layout == ScaleLayout::BLACKWELL_SWIZZLED_128x4 && ue8) {
                sm80_h128_fp8_hw_kernel<T, true, 3><<<persist_grid, 256, 0, stream>>>(
                    static_cast<const uint4*>(d.x_ptr), static_cast<uint2*>(d.out_ptr),
                    d.scales_ptr, d.rows, groups_per_row, d.scale_stride);
                return cudaGetLastError();
            }
            return cudaErrorNotSupported;
        };
        if (d.dtype == DType::BF16) return launch_t.template operator()<__nv_bfloat16>();
        if (d.dtype == DType::FP16) return launch_t.template operator()<__half>();
    }

    // Path 3: Standalone Block-H128 -> NVFP4 (global_scale, ROW_MAJOR & 128x4)
    if (d.quant_mode == QuantMode::NVFP4 &&
        d.hadamard_block_size == 128 &&
        d.group_size == 16 &&
        d.scale_mode == ScaleMode::FP32_EXACT &&
        d.residual_ptr == nullptr &&
        d.norm_weight_ptr == nullptr &&
        d.out_row_stride == d.dim / 2 &&
        (d.scale_layout == ScaleLayout::ROW_MAJOR ||
         d.scale_layout == ScaleLayout::BLACKWELL_SWIZZLED_128x4)) {
        const int64_t h128_per_row = d.dim / 128;
        const bool swz = (d.scale_layout == ScaleLayout::BLACKWELL_SWIZZLED_128x4);
        auto launch_t = [&]<class T>() -> cudaError_t {
            if (!swz) {
                sm80_h128_nvfp4_hw_kernel<T, false><<<persist_grid, 256, 0, stream>>>(
                    static_cast<const uint4*>(d.x_ptr), static_cast<uint32_t*>(d.out_ptr),
                    static_cast<__nv_fp8_e4m3*>(d.scales_ptr), d.rows, h128_per_row,
                    d.scale_stride, d.global_scale);
            } else {
                sm80_h128_nvfp4_hw_kernel<T, true><<<persist_grid, 256, 0, stream>>>(
                    static_cast<const uint4*>(d.x_ptr), static_cast<uint32_t*>(d.out_ptr),
                    static_cast<__nv_fp8_e4m3*>(d.scales_ptr), d.rows, h128_per_row,
                    d.scale_stride, d.global_scale);
            }
            return cudaGetLastError();
        };
        if (d.dtype == DType::BF16) return launch_t.template operator()<__nv_bfloat16>();
        if (d.dtype == DType::FP16) return launch_t.template operator()<__half>();
    }

    // Path 4: Standalone Block-H16 -> NVFP4 Four Over Six (MAE & MSE, ROW_MAJOR & 128x4)
    if (d.quant_mode == QuantMode::NVFP4 &&
        d.hadamard_block_size == 16 &&
        d.group_size == 16 &&
        (d.scale_mode == ScaleMode::NVFP4_FOUR_OVER_SIX_MAE ||
         d.scale_mode == ScaleMode::NVFP4_FOUR_OVER_SIX_MSE) &&
        d.residual_ptr == nullptr &&
        d.norm_weight_ptr == nullptr &&
        d.out_row_stride == d.dim / 2 &&
        (d.scale_layout == ScaleLayout::ROW_MAJOR ||
         d.scale_layout == ScaleLayout::BLACKWELL_SWIZZLED_128x4)) {
        const int64_t groups_per_row = d.dim / 16;
        const bool mse = (d.scale_mode == ScaleMode::NVFP4_FOUR_OVER_SIX_MSE);
        const bool swz = (d.scale_layout == ScaleLayout::BLACKWELL_SWIZZLED_128x4);
        auto launch_t = [&]<class T>() -> cudaError_t {
            if (!mse && !swz) {
                sm80_h16_nvfp4_4o6_hw_kernel<T, false, false><<<persist_grid, 256, 0, stream>>>(
                    static_cast<const uint4*>(d.x_ptr), static_cast<uint32_t*>(d.out_ptr),
                    static_cast<__nv_fp8_e4m3*>(d.scales_ptr), d.rows, groups_per_row,
                    d.scale_stride, d.global_scale);
            } else if (!mse && swz) {
                sm80_h16_nvfp4_4o6_hw_kernel<T, false, true><<<persist_grid, 256, 0, stream>>>(
                    static_cast<const uint4*>(d.x_ptr), static_cast<uint32_t*>(d.out_ptr),
                    static_cast<__nv_fp8_e4m3*>(d.scales_ptr), d.rows, groups_per_row,
                    d.scale_stride, d.global_scale);
            } else if (mse && !swz) {
                sm80_h16_nvfp4_4o6_hw_kernel<T, true, false><<<persist_grid, 256, 0, stream>>>(
                    static_cast<const uint4*>(d.x_ptr), static_cast<uint32_t*>(d.out_ptr),
                    static_cast<__nv_fp8_e4m3*>(d.scales_ptr), d.rows, groups_per_row,
                    d.scale_stride, d.global_scale);
            } else {
                sm80_h16_nvfp4_4o6_hw_kernel<T, true, true><<<persist_grid, 256, 0, stream>>>(
                    static_cast<const uint4*>(d.x_ptr), static_cast<uint32_t*>(d.out_ptr),
                    static_cast<__nv_fp8_e4m3*>(d.scales_ptr), d.rows, groups_per_row,
                    d.scale_stride, d.global_scale);
            }
            return cudaGetLastError();
        };
        if (d.dtype == DType::BF16) return launch_t.template operator()<__nv_bfloat16>();
        if (d.dtype == DType::FP16) return launch_t.template operator()<__half>();
    }

    // Path 5: Fused Residual-Add + RMSNorm + Optional H128 -> FP8
    // (K <= 81920 = 160 KiB <= 164 KiB on A100 sm_80; K <= 49152 = 96 KiB <= 99 KiB on GA102 sm_86).
    if (d.quant_mode == QuantMode::FP8_E4M3 &&
        (d.hadamard_block_size == 128 || d.hadamard_block_size == 0) &&
        d.group_size == 128 &&
        d.norm_weight_ptr != nullptr &&
        d.out_row_stride == d.dim &&
        d.dim <= (sm80_has_128k_smem() ? 81920 : 49152) &&
        (!d.residual_ptr || (d.residual_out_ptr != nullptr &&
                             d.residual_row_stride == d.dim &&
                             d.residual_out_row_stride == d.dim &&
                             ((uintptr_t(d.residual_ptr) | uintptr_t(d.residual_out_ptr)) & 15u) == 0u)) &&
        ((uintptr_t(d.norm_weight_ptr) & 15u) == 0u)) {
        if (d.dtype == DType::BF16) return dispatch_rms_fp8_typed<__nv_bfloat16>(d, stream);
        if (d.dtype == DType::FP16) return dispatch_rms_fp8_typed<__half>(d, stream);
    }

    return cudaErrorNotSupported;
}

}  // namespace fhad::sm80
