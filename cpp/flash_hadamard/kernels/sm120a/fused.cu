// Blackwell Desktop/Pro/Spark (sm_120a / sm_121a) fused Prologue -> H_N -> Quantization backend.
// - Fast 1-barrier [4, 1024] Tensor Core H_1024 + in-register FP8/MXFP4/NVFP4 epilogue for Dim=4096
// - General single-CTA vectorized kernel for Dim in {512, 1024, 2048, 4096, 8192}
// Native Blackwell hardware PTX (cvt.rn.satfinite.e2m1x2.f32, cvt.rp/rz.satfinite.ue8m0x2.f32,
// cvt.rn.satfinite.e4m3x2.f32) with ROW_MAJOR & BLACKWELL_SWIZZLED_128x4 layouts. 0 spills.
#include "backend_registry.h"
#include "sm120a/pow2_packets.cuh"

namespace fhad::sm120a {
namespace {

template <int N>
__device__ __forceinline__ void fwht_small(float (&u)[N]) {
    #pragma unroll
    for (int step = 1; step < N; step <<= 1) {
        #pragma unroll
        for (int i = 0; i < N; i += (step << 1)) {
            #pragma unroll
            for (int k = 0; k < step; ++k) {
                const float a = u[i + k], b = u[i + k + step];
                u[i + k] = a + b;
                u[i + k + step] = a - b;
            }
        }
    }
}

__device__ __forceinline__ float max_abs8(const float (&v)[8]) {
    const float m0 = fmaxf(fabsf(v[0]), fabsf(v[1]));
    const float m1 = fmaxf(fabsf(v[2]), fabsf(v[3]));
    const float m2 = fmaxf(fabsf(v[4]), fabsf(v[5]));
    const float m3 = fmaxf(fabsf(v[6]), fabsf(v[7]));
    return fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
}

__device__ __forceinline__ float max_abs_ab(float4 a, float4 b) {
    const float m0 = fmaxf(fabsf(a.x), fabsf(a.y));
    const float m1 = fmaxf(fabsf(b.x), fabsf(b.y));
    const float m2 = fmaxf(fabsf(a.z), fabsf(a.w));
    const float m3 = fmaxf(fabsf(b.z), fabsf(b.w));
    return fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
}

__device__ __forceinline__ uint2 pack_fp8x8_ab(float4 a, float4 b, float inv_s) {
    const __nv_fp8x2_storage_t p0 = __nv_cvt_float2_to_fp8x2(
        make_float2(a.x * inv_s, a.y * inv_s), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t p1 = __nv_cvt_float2_to_fp8x2(
        make_float2(b.x * inv_s, b.y * inv_s), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t p2 = __nv_cvt_float2_to_fp8x2(
        make_float2(a.z * inv_s, a.w * inv_s), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t p3 = __nv_cvt_float2_to_fp8x2(
        make_float2(b.z * inv_s, b.w * inv_s), __NV_SATFINITE, __NV_E4M3);
    return make_uint2(
        uint32_t(p0) | (uint32_t(p1) << 16),
        uint32_t(p2) | (uint32_t(p3) << 16)
    );
}

__device__ __forceinline__ uint2 pack_fp8x8(const float (&v)[8], float inv_s) {
    const __nv_fp8x2_storage_t p0 = __nv_cvt_float2_to_fp8x2(
        make_float2(v[0] * inv_s, v[1] * inv_s), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t p1 = __nv_cvt_float2_to_fp8x2(
        make_float2(v[2] * inv_s, v[3] * inv_s), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t p2 = __nv_cvt_float2_to_fp8x2(
        make_float2(v[4] * inv_s, v[5] * inv_s), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t p3 = __nv_cvt_float2_to_fp8x2(
        make_float2(v[6] * inv_s, v[7] * inv_s), __NV_SATFINITE, __NV_E4M3);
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

template <class T>
__device__ __forceinline__ uint4 pack8_u4(const float (&v)[8]) {
    return make_uint4(
        pack_pair<T>(v[0], v[1]),
        pack_pair<T>(v[2], v[3]),
        pack_pair<T>(v[4], v[5]),
        pack_pair<T>(v[6], v[7])
    );
}

// ============================================================================
// Fast 1-Barrier [4, 1024] Tensor Core H_4096 -> NONE / FP8_G128 / MXFP4 / NVFP4
//   - 128 threads/CTA (4 warps), 8 KiB SMEM (16 CTAs/SM -> 100% occupancy)
//   - Phase 1: 4 coalesced uint4 loads/thread -> H_4 * 0.5 (orthonormal) -> 8 KiB SMEM
//   - 1 single __syncthreads()
//   - Phase 2: 4 warps each run Tensor Core H_1024 in registers -> direct quant epilogue
//   - Zero second barrier, zero Phase-2 SMEM reload
// ============================================================================
template <class T, int EpilogueKind, bool UseUe8m0OrOcp, bool Swizzle128x4>
__global__ __launch_bounds__(128) void sm120_fused_rank4096_kernel(
    const uint4* __restrict__ x,
    const int8_t* __restrict__ signs,
    void* __restrict__ out_ptr,
    void* __restrict__ scales_ptr,
    int64_t rows,
    float scale,
    float global_scale
) {
    using Stage2T = std::conditional_t<EpilogueKind == 0, T, __half>;
    __shared__ uint4 smem[512];  // 4 * 128 uint4 = 8 KiB (16 CTAs/SM -> 100% occupancy, 11-bit FP16 MMA for quant)
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint2 h0_ps = sylvester_mma_ps<Stage2T, 256, true>(lane);
    const uint2 h1_ps = sylvester_mma_ps<Stage2T, 256, false>(lane);
    // Internal factor: 0.5f (H_4) * 0.25f (h0) * 1.0f (h1) = 0.125f -> restore with 8.0f * scale
    const float eff_scale = scale * 8.0f;
    const float gs = fmaxf(global_scale, 1e-12f);
    const float inv_6gs = __fdividef(fabsf(eff_scale), 6.0f * gs);

    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const uint4* xr = x + row * 512;
        float v[4][8];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int vi = r * 128 + tid;
            load8_vec<T>(xr + vi, v[r]);
            if (signs != nullptr) {
                const int8_t* sp = signs + vi * 8;
                #pragma unroll
                for (int j = 0; j < 8; ++j) v[r][j] *= float(sp[j]);
            }
        }
        // Orthonormal H_4 * 0.5 across 4 ranks, stored in 8 KiB SMEM (11-bit FP16 for quant epilogues)
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float a0 = v[0][j] + v[1][j], a1 = v[0][j] - v[1][j];
            const float b0 = v[2][j] + v[3][j], b1 = v[2][j] - v[3][j];
            v[0][j] = (a0 + b0) * 0.5f;
            v[1][j] = (a1 + b1) * 0.5f;
            v[2][j] = (a0 - b0) * 0.5f;
            v[3][j] = (a1 - b1) * 0.5f;
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            smem[r * 128 + tid] = pack8_u4<Stage2T>(v[r]);
        }
        __syncthreads();

        // Warp owns 1024-elem slab at smem + warp * 128: Tensor Core H_1024 in registers
        const uint4* slab = smem + warp * 128;
        float4 c[4], d[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            mma_hN_from_raw<Stage2T>(slab[j * 32 + lane], h0_ps, h1_ps, c[j], d[j]);
        }
        packets::outer_butterfly(c);
        packets::outer_butterfly(d);

        // Direct in-register quantization & coalesced global store
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int vec_off = warp * 128 + j * 32 + lane;
            if constexpr (EpilogueKind == 0) {
                static_cast<uint4*>(out_ptr)[row * 512 + vec_off] =
                    pack_ab_scaled<T>(c[j], d[j], eff_scale);
            } else if constexpr (EpilogueKind == 1) {
                // FP8 G=128 (16 lanes x 8 elems)
                const float peak = warp_max_f32(max_abs_ab(c[j], d[j]), 16) * fabsf(eff_scale);
                float inv_s;
                const int64_t g_idx = vec_off >> 4;
                if constexpr (UseUe8m0OrOcp) {
                    const uint8_t sc_u8 = common::ue8m0_rp_f32(peak * (1.0f / 448.0f));
                    inv_s = ue8m0_inv_scale(sc_u8);
                    if ((lane & 15) == 0) {
                        if constexpr (Swizzle128x4) {
                            static_cast<uint8_t*>(scales_ptr)[common::swizzle_128x4_offset(row, g_idx, 32)] = sc_u8;
                        } else {
                            static_cast<float*>(scales_ptr)[row * 32 + g_idx] =
                                sc_u8 ? __uint_as_float(uint32_t(sc_u8) << 23) : 0.0f;
                        }
                    }
                } else {
                    const float sc_f32 = fmaxf(peak * (1.0f / 448.0f), 1e-12f);
                    inv_s = __fdividef(1.0f, sc_f32);
                    if ((lane & 15) == 0) {
                        static_cast<float*>(scales_ptr)[row * 32 + g_idx] = sc_f32;
                    }
                }
                static_cast<uint2*>(out_ptr)[row * 512 + vec_off] =
                    pack_fp8x8_ab(c[j], d[j], eff_scale * inv_s);
            } else if constexpr (EpilogueKind == 3) {
                // MXFP4 G=32 (4 lanes x 8 elems)
                const float peak = warp_max_f32(max_abs_ab(c[j], d[j]), 4) * fabsf(eff_scale);
                const uint8_t sc_u8 = UseUe8m0OrOcp
                                          ? common::ue8m0_rz_f32(peak * 0.25f)
                                          : common::ue8m0_rp_f32(peak * (1.0f / 6.0f));
                const float eff_inv = eff_scale * ue8m0_inv_scale(sc_u8);
                static_cast<uint32_t*>(out_ptr)[row * 512 + vec_off] = common::pack_e2m1x8_f32(
                    c[j].x * eff_inv, c[j].y * eff_inv, d[j].x * eff_inv, d[j].y * eff_inv,
                    c[j].z * eff_inv, c[j].w * eff_inv, d[j].z * eff_inv, d[j].w * eff_inv
                );
                if ((lane & 3) == 0) {
                    const int64_t g_idx = vec_off >> 2;
                    const int64_t s_off = Swizzle128x4
                                              ? common::swizzle_128x4_offset(row, g_idx, 128)
                                              : (row * 128 + g_idx);
                    static_cast<uint8_t*>(scales_ptr)[s_off] = sc_u8;
                }
            } else if constexpr (EpilogueKind == 4) {
                // NVFP4 G=16 (2 lanes x 8 elems)
                const float raw_peak = warp_max_f32(max_abs_ab(c[j], d[j]), 2);
                const __nv_fp8_e4m3 b6(fmaxf(raw_peak * inv_6gs, 1e-6f));
                const float eff_inv = __fdividef(eff_scale, fmaxf(float(b6) * gs, 1e-12f));
                static_cast<uint32_t*>(out_ptr)[row * 512 + vec_off] = common::pack_e2m1x8_f32(
                    c[j].x * eff_inv, c[j].y * eff_inv, d[j].x * eff_inv, d[j].y * eff_inv,
                    c[j].z * eff_inv, c[j].w * eff_inv, d[j].z * eff_inv, d[j].w * eff_inv
                );
                if ((lane & 1) == 0) {
                    const int64_t g_idx = vec_off >> 1;
                    const int64_t s_off = Swizzle128x4
                                              ? common::swizzle_128x4_offset(row, g_idx, 256)
                                              : (row * 256 + g_idx);
                    static_cast<__nv_fp8_e4m3*>(scales_ptr)[s_off] = b6;
                }
            }
        }
        if (row + gridDim.x < rows) __syncthreads();
    }
}

// General Single-CTA vectorized fused Prologue -> Sylvester H_{Dim} -> Epilogue kernel.
// Dim in {512, 1024, 2048, 4096, 8192}, 256 threads (8 warps), 2 barriers total.
// Keeps full FP32 SwiGLU precision (when gate != nullptr) and Tensor Core mma_h256 when gate == nullptr
template <class T, int Dim, int EpilogueKind, bool UseUe8m0OrOcp, bool Swizzle128x4>
__global__ __launch_bounds__(256, Dim == 8192 ? 2 : 4) void sm120_fused_pow2_kernel(
    const uint4* __restrict__ x,
    const uint4* __restrict__ gate,
    const int8_t* __restrict__ signs,
    void* __restrict__ out_ptr,
    void* __restrict__ scales_ptr,
    int64_t rows,
    float scale,
    float global_scale
) {
    constexpr int kChunks = Dim / 256;    // 2, 4, 8, 16, 32
    constexpr int kStride = 260;          // +4 float padding -> 0 bank conflicts on column phase
    __shared__ float smem[kChunks * kStride];
    __shared__ float warp_red[8];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    constexpr int kVecsPerRow = Dim / 8;

    const uint2 h0_ps = sylvester_mma_ps<T, 256, true>(lane);
    const uint2 h1_ps = sylvester_mma_ps<T, 256, false>(lane);
    const bool use_mma = (gate == nullptr && signs == nullptr);
    const float out_scale = use_mma ? (scale * 4.0f) : scale;

    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const uint4* xr = x + row * kVecsPerRow;
        const uint4* gr = gate ? (gate + row * kVecsPerRow) : nullptr;

        // Phase 1: Coalesced 128-bit load + fused SwiGLU/Rademacher + H256
        #pragma unroll
        for (int c = warp; c < kChunks; c += 8) {
            const int vec_off = c * 32 + lane;
            float* dst = smem + c * kStride + lane * 8;
            if (use_mma) {
                float4 a, b;
                mma_hN_from_raw<T>(xr[vec_off], h0_ps, h1_ps, a, b);
                dst[0] = a.x; dst[1] = a.y; dst[2] = b.x; dst[3] = b.y;
                dst[4] = a.z; dst[5] = a.w; dst[6] = b.z; dst[7] = b.w;
            } else {
                float v[8];
                load8_vec<T>(xr + vec_off, v);
                if (gr != nullptr) {
                    float g[8];
                    load8_vec<T>(gr + vec_off, g);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        v[j] *= __fdividef(g[j], 1.0f + __expf(-g[j]));
                    }
                }
                if (signs != nullptr) {
                    const int8_t* sp = signs + vec_off * 8;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        v[j] *= float(sp[j]);
                    }
                }
                fwht8(v);
                warp_fwht_reg8<32>(v, lane);
                #pragma unroll
                for (int j = 0; j < 8; ++j) dst[j] = v[j];
            }
        }
        __syncthreads();

        // Phase 2: Zero-bank-conflict column radix-kChunks butterfly + scale in registers
        float u[kChunks];
        #pragma unroll
        for (int c = 0; c < kChunks; ++c) {
            u[c] = smem[c * kStride + tid];
        }
        fwht_small<kChunks>(u);

        float row_peak_local = 0.0f;
        #pragma unroll
        for (int c = 0; c < kChunks; ++c) {
            const float val = u[c] * out_scale;
            smem[c * kStride + tid] = val;
            if constexpr (EpilogueKind == 2) {
                row_peak_local = fmaxf(row_peak_local, fabsf(val));
            }
        }

        if constexpr (EpilogueKind == 2) {
            const float wp = warp_max_f32(row_peak_local, 32);
            if (lane == 0) warp_red[warp] = wp;
        }
        __syncthreads();

        float row_inv_s = 1.0f;
        if constexpr (EpilogueKind == 2) {
            float peak = warp_red[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) peak = fmaxf(peak, warp_red[w]);
            if constexpr (UseUe8m0OrOcp) {
                const uint8_t sc_u8 = common::ue8m0_rp_f32(peak * (1.0f / 448.0f));
                row_inv_s = ue8m0_inv_scale(sc_u8);
                if (tid == 0) {
                    if constexpr (Swizzle128x4) {
                        static_cast<uint8_t*>(scales_ptr)[common::swizzle_128x4_offset(row, 0, 1)] = sc_u8;
                    } else {
                        static_cast<float*>(scales_ptr)[row] = sc_u8 ? __uint_as_float(uint32_t(sc_u8) << 23) : 0.0f;
                    }
                }
            } else {
                const float sc_f32 = fmaxf(peak * (1.0f / 448.0f), 1e-12f);
                row_inv_s = __fdividef(1.0f, sc_f32);
                if (tid == 0) static_cast<float*>(scales_ptr)[row] = sc_f32;
            }
        }

        // Phase 3: Fused Blackwell hardware-PTX quantization epilogue + coalesced store
        #pragma unroll
        for (int c = warp; c < kChunks; c += 8) {
            const int vec_off = c * 32 + lane;
            const float* src = smem + c * kStride + lane * 8;
            float v[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = src[j];

            if constexpr (EpilogueKind == 0) {
                uint4* orow = static_cast<uint4*>(out_ptr) + row * kVecsPerRow;
                store8_vec<T>(orow + vec_off, v, 1.0f);
            } else if constexpr (EpilogueKind == 1) {
                const float peak = warp_max_f32(max_abs8(v), 16);
                float inv_s;
                const int64_t g_idx = vec_off >> 4;
                constexpr int64_t kNumGroups = Dim / 128;
                if constexpr (UseUe8m0OrOcp) {
                    const uint8_t sc_u8 = common::ue8m0_rp_f32(peak * (1.0f / 448.0f));
                    inv_s = ue8m0_inv_scale(sc_u8);
                    if ((lane & 15) == 0) {
                        if constexpr (Swizzle128x4) {
                            static_cast<uint8_t*>(scales_ptr)[common::swizzle_128x4_offset(row, g_idx, kNumGroups)] = sc_u8;
                        } else {
                            static_cast<float*>(scales_ptr)[row * kNumGroups + g_idx] =
                                sc_u8 ? __uint_as_float(uint32_t(sc_u8) << 23) : 0.0f;
                        }
                    }
                } else {
                    const float sc_f32 = fmaxf(peak * (1.0f / 448.0f), 1e-12f);
                    inv_s = __fdividef(1.0f, sc_f32);
                    if ((lane & 15) == 0) {
                        static_cast<float*>(scales_ptr)[row * kNumGroups + g_idx] = sc_f32;
                    }
                }
                uint2* orow = static_cast<uint2*>(out_ptr) + row * kVecsPerRow;
                orow[vec_off] = pack_fp8x8(v, inv_s);
            } else if constexpr (EpilogueKind == 2) {
                uint2* orow = static_cast<uint2*>(out_ptr) + row * kVecsPerRow;
                orow[vec_off] = pack_fp8x8(v, row_inv_s);
            } else if constexpr (EpilogueKind == 3) {
                const float peak = warp_max_f32(max_abs8(v), 4);
                const uint8_t sc_u8 = UseUe8m0OrOcp
                                          ? common::ue8m0_rz_f32(peak * 0.25f)
                                          : common::ue8m0_rp_f32(peak * (1.0f / 6.0f));
                const float inv_s = ue8m0_inv_scale(sc_u8);
                const uint32_t packed = common::pack_e2m1x8_f32(
                    v[0] * inv_s, v[1] * inv_s, v[2] * inv_s, v[3] * inv_s,
                    v[4] * inv_s, v[5] * inv_s, v[6] * inv_s, v[7] * inv_s
                );
                uint32_t* orow = static_cast<uint32_t*>(out_ptr) + row * kVecsPerRow;
                orow[vec_off] = packed;
                if ((lane & 3) == 0) {
                    const int64_t g_idx = vec_off >> 2;
                    constexpr int64_t kNumGroups = Dim / 32;
                    const int64_t s_off = Swizzle128x4
                                              ? common::swizzle_128x4_offset(row, g_idx, kNumGroups)
                                              : (row * kNumGroups + g_idx);
                    static_cast<uint8_t*>(scales_ptr)[s_off] = sc_u8;
                }
            } else if constexpr (EpilogueKind == 4) {
                const float peak = warp_max_f32(max_abs8(v), 2);
                const float gs = fmaxf(global_scale, 1e-12f);
                const __nv_fp8_e4m3 b6(fmaxf(__fdividef(peak, 6.0f * gs), 1e-6f));
                const float eff6 = fmaxf(float(b6) * gs, 1e-12f);
                const float inv_s = __fdividef(1.0f, eff6);
                const uint32_t packed = common::pack_e2m1x8_f32(
                    v[0] * inv_s, v[1] * inv_s, v[2] * inv_s, v[3] * inv_s,
                    v[4] * inv_s, v[5] * inv_s, v[6] * inv_s, v[7] * inv_s
                );
                uint32_t* orow = static_cast<uint32_t*>(out_ptr) + row * kVecsPerRow;
                orow[vec_off] = packed;
                if ((lane & 1) == 0) {
                    const int64_t g_idx = vec_off >> 1;
                    constexpr int64_t kNumGroups = Dim / 16;
                    const int64_t s_off = Swizzle128x4
                                              ? common::swizzle_128x4_offset(row, g_idx, kNumGroups)
                                              : (row * kNumGroups + g_idx);
                    static_cast<__nv_fp8_e4m3*>(scales_ptr)[s_off] = b6;
                }
            }
        }
        if (row + gridDim.x < rows) __syncthreads();
    }
}

template <class T, int Dim>
cudaError_t dispatch_fused_dim(const FusedHadamardDesc& d, cudaStream_t stream) {
    const int blocks = grid_size(d.rows, 65535);
    const int persist4k = blocks;
    const auto* xp = static_cast<const uint4*>(d.x_ptr);
    const auto* gp = static_cast<const uint4*>(d.gate_ptr);
    const bool swz = (d.scale_layout == ScaleLayout::BLACKWELL_SWIZZLED_128x4);
    const bool use_rank4k = (Dim == 4096 && gp == nullptr);

    if (d.quant_mode == QuantMode::NONE) {
        if (d.out_row_stride != d.dim) return cudaErrorNotSupported;
        if (use_rank4k) {
            sm120_fused_rank4096_kernel<T, 0, false, false><<<persist4k, 128, 0, stream>>>(
                xp, d.signs_ptr, d.out_ptr, d.scales_ptr, d.rows, d.scale, d.global_scale);
            return cudaGetLastError();
        }
        sm120_fused_pow2_kernel<T, Dim, 0, false, false><<<blocks, 256, 0, stream>>>(
            xp, gp, d.signs_ptr, d.out_ptr, d.scales_ptr, d.rows, d.scale, d.global_scale);
        return cudaGetLastError();
    }
    if (d.quant_mode == QuantMode::FP8_E4M3) {
        if (d.out_row_stride != d.dim) return cudaErrorNotSupported;
        if (d.scale_layout != ScaleLayout::ROW_MAJOR && !swz) return cudaErrorNotSupported;
        const bool ue8 = (d.scale_mode == ScaleMode::UE8M0_POW2);
        if (swz && !ue8) return cudaErrorNotSupported;
        if (d.group_size == 128) {
            if (use_rank4k) {
                if (!ue8) {
                    sm120_fused_rank4096_kernel<T, 1, false, false><<<persist4k, 128, 0, stream>>>(
                        xp, d.signs_ptr, d.out_ptr, d.scales_ptr, d.rows, d.scale, d.global_scale);
                } else if (!swz) {
                    sm120_fused_rank4096_kernel<T, 1, true, false><<<persist4k, 128, 0, stream>>>(
                        xp, d.signs_ptr, d.out_ptr, d.scales_ptr, d.rows, d.scale, d.global_scale);
                } else {
                    sm120_fused_rank4096_kernel<T, 1, true, true><<<persist4k, 128, 0, stream>>>(
                        xp, d.signs_ptr, d.out_ptr, d.scales_ptr, d.rows, d.scale, d.global_scale);
                }
                return cudaGetLastError();
            }
            if (!ue8) {
                sm120_fused_pow2_kernel<T, Dim, 1, false, false><<<blocks, 256, 0, stream>>>(
                    xp, gp, d.signs_ptr, d.out_ptr, d.scales_ptr, d.rows, d.scale, d.global_scale);
            } else if (!swz) {
                sm120_fused_pow2_kernel<T, Dim, 1, true, false><<<blocks, 256, 0, stream>>>(
                    xp, gp, d.signs_ptr, d.out_ptr, d.scales_ptr, d.rows, d.scale, d.global_scale);
            } else {
                sm120_fused_pow2_kernel<T, Dim, 1, true, true><<<blocks, 256, 0, stream>>>(
                    xp, gp, d.signs_ptr, d.out_ptr, d.scales_ptr, d.rows, d.scale, d.global_scale);
            }
            return cudaGetLastError();
        }
        if (d.group_size == d.dim) {
            if (!ue8) {
                sm120_fused_pow2_kernel<T, Dim, 2, false, false><<<blocks, 256, 0, stream>>>(
                    xp, gp, d.signs_ptr, d.out_ptr, d.scales_ptr, d.rows, d.scale, d.global_scale);
            } else if (!swz) {
                sm120_fused_pow2_kernel<T, Dim, 2, true, false><<<blocks, 256, 0, stream>>>(
                    xp, gp, d.signs_ptr, d.out_ptr, d.scales_ptr, d.rows, d.scale, d.global_scale);
            } else {
                sm120_fused_pow2_kernel<T, Dim, 2, true, true><<<blocks, 256, 0, stream>>>(
                    xp, gp, d.signs_ptr, d.out_ptr, d.scales_ptr, d.rows, d.scale, d.global_scale);
            }
            return cudaGetLastError();
        }
        return cudaErrorNotSupported;
    }
    if (d.quant_mode == QuantMode::MXFP4) {
        if (d.group_size != 32 || d.out_row_stride != d.dim / 2) return cudaErrorNotSupported;
        if (d.scale_layout != ScaleLayout::ROW_MAJOR && !swz) return cudaErrorNotSupported;
        const bool ocp = (d.scale_mode == ScaleMode::UE8M0_POW2);
        if (use_rank4k) {
            if (ocp && !swz) {
                sm120_fused_rank4096_kernel<T, 3, true, false><<<persist4k, 128, 0, stream>>>(
                    xp, d.signs_ptr, d.out_ptr, d.scales_ptr, d.rows, d.scale, d.global_scale);
            } else if (ocp && swz) {
                sm120_fused_rank4096_kernel<T, 3, true, true><<<persist4k, 128, 0, stream>>>(
                    xp, d.signs_ptr, d.out_ptr, d.scales_ptr, d.rows, d.scale, d.global_scale);
            } else if (!ocp && !swz) {
                sm120_fused_rank4096_kernel<T, 3, false, false><<<persist4k, 128, 0, stream>>>(
                    xp, d.signs_ptr, d.out_ptr, d.scales_ptr, d.rows, d.scale, d.global_scale);
            } else {
                sm120_fused_rank4096_kernel<T, 3, false, true><<<persist4k, 128, 0, stream>>>(
                    xp, d.signs_ptr, d.out_ptr, d.scales_ptr, d.rows, d.scale, d.global_scale);
            }
            return cudaGetLastError();
        }
        if (ocp && !swz) {
            sm120_fused_pow2_kernel<T, Dim, 3, true, false><<<blocks, 256, 0, stream>>>(
                xp, gp, d.signs_ptr, d.out_ptr, d.scales_ptr, d.rows, d.scale, d.global_scale);
        } else if (ocp && swz) {
            sm120_fused_pow2_kernel<T, Dim, 3, true, true><<<blocks, 256, 0, stream>>>(
                xp, gp, d.signs_ptr, d.out_ptr, d.scales_ptr, d.rows, d.scale, d.global_scale);
        } else if (!ocp && !swz) {
            sm120_fused_pow2_kernel<T, Dim, 3, false, false><<<blocks, 256, 0, stream>>>(
                xp, gp, d.signs_ptr, d.out_ptr, d.scales_ptr, d.rows, d.scale, d.global_scale);
        } else {
            sm120_fused_pow2_kernel<T, Dim, 3, false, true><<<blocks, 256, 0, stream>>>(
                xp, gp, d.signs_ptr, d.out_ptr, d.scales_ptr, d.rows, d.scale, d.global_scale);
        }
        return cudaGetLastError();
    }
    if (d.quant_mode == QuantMode::NVFP4) {
        if (d.group_size != 16 || d.out_row_stride != d.dim / 2) return cudaErrorNotSupported;
        if (d.scale_mode != ScaleMode::FP32_EXACT) return cudaErrorNotSupported;
        if (d.scale_layout != ScaleLayout::ROW_MAJOR && !swz) return cudaErrorNotSupported;
        if (use_rank4k) {
            if (!swz) {
                sm120_fused_rank4096_kernel<T, 4, false, false><<<persist4k, 128, 0, stream>>>(
                    xp, d.signs_ptr, d.out_ptr, d.scales_ptr, d.rows, d.scale, d.global_scale);
            } else {
                sm120_fused_rank4096_kernel<T, 4, false, true><<<persist4k, 128, 0, stream>>>(
                    xp, d.signs_ptr, d.out_ptr, d.scales_ptr, d.rows, d.scale, d.global_scale);
            }
            return cudaGetLastError();
        }
        if (!swz) {
            sm120_fused_pow2_kernel<T, Dim, 4, false, false><<<blocks, 256, 0, stream>>>(
                xp, gp, d.signs_ptr, d.out_ptr, d.scales_ptr, d.rows, d.scale, d.global_scale);
        } else {
            sm120_fused_pow2_kernel<T, Dim, 4, false, true><<<blocks, 256, 0, stream>>>(
                xp, gp, d.signs_ptr, d.out_ptr, d.scales_ptr, d.rows, d.scale, d.global_scale);
        }
        return cudaGetLastError();
    }
    return cudaErrorNotSupported;
}

}  // namespace

cudaError_t launch_fused_hadamard(const FusedHadamardDesc& d, cudaStream_t stream) {
    if (!is_pow2(d.dim) || d.rows < 0 || (d.rows && (!d.x_ptr || !d.out_ptr)) ||
        d.x_row_stride < 0 || (d.gate_ptr && d.gate_row_stride < 0) || d.dim > 65536)
        return cudaErrorInvalidValue;
    if (d.rows == 0) return cudaSuccess;

    const bool fast_aligned =
        (d.perm_ptr == nullptr) &&
        (d.dtype != DType::FP32) &&
        (d.x_row_stride == d.dim) &&
        (!d.gate_ptr || d.gate_row_stride == d.dim) &&
        ((uintptr_t(d.x_ptr) & 15u) == 0u) &&
        (!d.gate_ptr || (uintptr_t(d.gate_ptr) & 15u) == 0u) &&
        ((uintptr_t(d.out_ptr) & 15u) == 0u);

    if (fast_aligned) {
        auto launch_t = [&]<class T>() -> cudaError_t {
            switch (d.dim) {
                case 512:  return dispatch_fused_dim<T, 512>(d, stream);
                case 1024: return dispatch_fused_dim<T, 1024>(d, stream);
                case 2048: return dispatch_fused_dim<T, 2048>(d, stream);
                case 4096: return dispatch_fused_dim<T, 4096>(d, stream);
                case 8192: return dispatch_fused_dim<T, 8192>(d, stream);
                default:   return cudaErrorNotSupported;
            }
        };
        if (d.dtype == DType::BF16) return launch_t.template operator()<__nv_bfloat16>();
        if (d.dtype == DType::FP16) return launch_t.template operator()<__half>();
    }
    return cudaErrorNotSupported;
}

}  // namespace fhad::sm120a
