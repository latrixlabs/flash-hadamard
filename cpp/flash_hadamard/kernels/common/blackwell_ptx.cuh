// Blackwell (sm_100a/f, sm_103a/f, sm_120a/f) native FP4 E2M1 and UE8M0 PTX intrinsics,
// with bit-exact software fallbacks when compiled for non-Blackwell or non-a/f targets.
#pragma once

#include <cmath>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
#define FHAD_HAS_BLACKWELL_FP4_PTX 1
#else
#define FHAD_HAS_BLACKWELL_FP4_PTX 0
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
#define FHAD_HAS_HW_FP8_PTX 1
#else
#define FHAD_HAS_HW_FP8_PTX 0
#endif

namespace fhad::common {

// Bit-exact IEEE FP32 -> FP8 E4M3FN (RNE, satfinite, NaN -> 0x7F).
// Exhaustively verified 0 mismatches across all 2^32 (4,294,967,296) FP32 bit patterns
// vs hardware cvt.rn.satfinite.e4m3x2.f32.
// On Ada/Hopper/Blackwell (__CUDA_ARCH__ >= 890): native hardware PTX.
// On Ampere (__CUDA_ARCH__ < 890): 10-instruction branchless FP32/INT32 (~5x faster than <cuda_fp8.hpp> SW).
__device__ __forceinline__ uint8_t f32_to_fp8_e4m3(float x) {
#if FHAD_HAS_HW_FP8_PTX
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
#else
    const uint32_t bits = __float_as_uint(x);
    const uint32_t sign = (bits >> 24) & 0x80u;
    const uint32_t ax_bits = bits & 0x7FFFFFFFu;
    // Subnormal (< 2^-6 = 0x3C800000): hardware FP32 adder does exact RNE to multiples of 2^-9 via + 2^14
    const uint32_t q_sub = __float_as_uint(__uint_as_float(ax_bits) + 16384.0f) & 0xFu;
    // Normal (>= 2^-6): clamp to 448.0f (0x43E00000), subtract bias delta 120, RNE shift >> 20
    const uint32_t clamped = ax_bits > 0x43E00000u ? 0x43E00000u : ax_bits;
    const uint32_t u = clamped - (120u << 23);
    const uint32_t q_norm = (u + 0x7FFFFu + ((u >> 20) & 1u)) >> 20;
    const uint32_t q = (ax_bits < 0x3C800000u) ? q_sub : q_norm;
    return static_cast<uint8_t>((ax_bits > 0x7F800000u) ? 0x7Fu : (sign | q));
#endif
}

__device__ __forceinline__ uint16_t pack_fp8x2_f32(float a, float b) {
#if FHAD_HAS_HW_FP8_PTX
    return static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3));
#else
    return static_cast<uint16_t>(uint32_t(f32_to_fp8_e4m3(a)) | (uint32_t(f32_to_fp8_e4m3(b)) << 8));
#endif
}

// Bit-exact FP8 E4M3FN -> FP32 decode (verified 0/256 mismatches vs __nv_fp8_e4m3).
__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
#if FHAD_HAS_HW_FP8_PTX
    __nv_fp8_e4m3 f;
    f.__x = b;
    return float(f);
#else
    const uint32_t s = (uint32_t(b) & 0x80u) << 24;
    const uint32_t e = (uint32_t(b) >> 3) & 0xFu;
    const uint32_t m = uint32_t(b) & 0x7u;
    if (e == 0u) {
        const float mag = float(m) * (1.0f / 512.0f);
        return s ? -mag : mag;
    }
    if (e == 15u && m == 7u) return __uint_as_float(s | 0x7FC00000u);
    return __uint_as_float(s | ((e + 120u) << 23) | (m << 20));
#endif
}

// Exact software E2M1 RNE encoding: {±0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}, ties to even nibble.
__device__ __forceinline__ int e2m1_sw(double x) {
    const double a = fabs(x);
    const int mag = (a > 0.25) + (a >= 0.75) + (a > 1.25) + (a >= 1.75) +
                    (a > 2.5) + (a >= 3.5) + (a > 5.0);
    return (x < 0.0 ? 8 : 0) | mag;
}

// Pure-FP32 bit-exact E2M1 RNE encoding (all 7 thresholds are exact binary FP32 values -> 0 FP64 ops).
__device__ __forceinline__ int e2m1_sw_f32(float x) {
    const float a = fabsf(x);
    const int mag = (a > 0.25f) + (a >= 0.75f) + (a > 1.25f) + (a >= 1.75f) +
                    (a > 2.5f) + (a >= 3.5f) + (a > 5.0f);
    return (x < 0.0f ? 8 : 0) | mag;
}

// Decode a 4-bit E2M1 nibble to double.
__device__ __forceinline__ double e2m1_decode_f64(int nib) {
    const double m = 0.5 * double((0xc8643210u >> (4 * (nib & 7))) & 15u);
    return (nib & 8) ? -m : m;
}

// Pack two scaled float32 values into one uint8_t (v0 low nibble, v1 high nibble).
// On Blackwell (sm_100a/f, sm_103a/f, sm_120a/f): 1 hardware instruction (cvt.rn.satfinite.e2m1x2.f32).
__device__ __forceinline__ uint8_t pack_e2m1x2_f32(float v0, float v1) {
#if FHAD_HAS_BLACKWELL_FP4_PTX
    uint32_t tmp = 0u;
    asm("{\n\t"
        ".reg .b8 byte0;\n\t"
        ".reg .b8 byte1;\n\t"
        ".reg .b8 byte2;\n\t"
        ".reg .b8 byte3;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 byte0, %2, %1;\n\t"
        "mov.b32 %0, {byte0, byte1, byte2, byte3};\n\t"
        "}\n"
        : "=r"(tmp)
        : "f"(v0), "f"(v1));
    return static_cast<uint8_t>(tmp & 0xFFu);
#else
    const int q0 = e2m1_sw_f32(v0);
    const int q1 = e2m1_sw_f32(v1);
    return static_cast<uint8_t>(q0 | (q1 << 4));
#endif
}

// Pack 8 scaled float32 values into one uint32_t (4 packed E2M1 bytes, little-endian element order).
__device__ __forceinline__ uint32_t pack_e2m1x8_f32(
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7
) {
#if FHAD_HAS_BLACKWELL_FP4_PTX
    uint32_t out = 0u;
    asm("{\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n\t"
        "mov.b32 %0, {b0, b1, b2, b3};\n\t"
        "}\n"
        : "=r"(out)
        : "f"(v0), "f"(v1), "f"(v2), "f"(v3), "f"(v4), "f"(v5), "f"(v6), "f"(v7));
    return out;
#else
    const uint32_t b0 = pack_e2m1x2_f32(v0, v1);
    const uint32_t b1 = pack_e2m1x2_f32(v2, v3);
    const uint32_t b2 = pack_e2m1x2_f32(v4, v5);
    const uint32_t b3 = pack_e2m1x2_f32(v6, v7);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
#endif
}

// Single-cycle Blackwell hardware E2M1x2 -> FP16x2 -> float2 decode for Four-Over-Six error eval.
__device__ __forceinline__ float2 decode_e2m1x2_f32(uint32_t byte_u8) {
#if FHAD_HAS_BLACKWELL_FP4_PTX
    uint32_t h2 = 0u;
    const uint16_t b16 = static_cast<uint16_t>(byte_u8 & 0xFFu);
    asm("{\n\t"
        ".reg .b8 b0, b1;\n\t"
        "mov.b16 {b0, b1}, %1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
        "}\n"
        : "=r"(h2)
        : "h"(b16));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
    auto dec1 = [](uint32_t nib) -> float {
        const float m = 0.5f * float((0xc8643210u >> (4u * (nib & 7u))) & 15u);
        return (nib & 8u) ? -m : m;
    };
    return make_float2(dec1(byte_u8 & 15u), dec1((byte_u8 >> 4) & 15u));
#endif
}

// Blackwell native hardware UE8M0 conversions:
//   rp (round toward +inf): ceil(log2(ratio)) for cuDNN MXFP4 (peak/6) and DeepSeek FP8 (peak/448)
//   rz (round toward zero): floor(log2(ratio)) for OCP MX v1.1 (peak/4, i.e. floor(log2(peak)) - 2)
// Returns 0x00 for ratio <= 0 to preserve flash-hadamard's zero-group scale contract.
__device__ __forceinline__ uint8_t ue8m0_rp_f32(float ratio) {
    if (ratio <= 0.0f) return 0u;
#if FHAD_HAS_BLACKWELL_FP4_PTX
    uint16_t packed = 0u;
    asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %2, %1;" : "=h"(packed) : "f"(ratio), "f"(ratio));
    const uint32_t e = packed & 0xFFu;
    return static_cast<uint8_t>(e > 254u ? 254u : (e == 0u ? 1u : e));
#else
    // Pure-FP32 bit-exact ceil(log2(ratio)) + 127 (0 FP64 ops, matches hardware PTX & frexp(double)).
    const uint32_t bits = __float_as_uint(ratio);
    const uint32_t exp_bits = (bits >> 23) & 0xFFu;
    if (exp_bits == 0u) return 1u;      // subnormal -> clamp exp_val=-126 -> 127-126 = 1
    if (exp_bits >= 254u) return 254u;  // max normal or inf/nan -> clamp to 254
    const uint32_t e = exp_bits + ((bits & 0x7FFFFFu) != 0u ? 1u : 0u);
    return static_cast<uint8_t>(e > 254u ? 254u : e);
#endif
}

__device__ __forceinline__ uint8_t ue8m0_rz_f32(float ratio) {
    if (ratio <= 0.0f) return 0u;
#if FHAD_HAS_BLACKWELL_FP4_PTX
    uint16_t packed = 0u;
    asm("cvt.rz.satfinite.ue8m0x2.f32 %0, %2, %1;" : "=h"(packed) : "f"(ratio), "f"(ratio));
    const uint32_t e = packed & 0xFFu;
    return static_cast<uint8_t>(e > 254u ? 254u : (e == 0u ? 1u : e));
#else
    // Pure-FP32 bit-exact floor(log2(ratio)) + 127 (0 FP64 ops).
    const uint32_t bits = __float_as_uint(ratio);
    const uint32_t exp_bits = (bits >> 23) & 0xFFu;
    if (exp_bits == 0u) return 1u;
    return static_cast<uint8_t>(exp_bits > 254u ? 254u : exp_bits);
#endif
}

// Exact FP64 reference scale helpers (zero boundary drift around 6.0 / 448.0).
__device__ __forceinline__ uint8_t ue8m0_fp8_ceil_f64(double peak) {
    if (peak <= 0.0) return 0u;
    int e = 0;
    const double frac = frexp(peak, &e);
    const int exp_val = e - 9 + (frac > 0.875 ? 1 : 0);
    return static_cast<uint8_t>(127 + max(-126, min(127, exp_val)));
}

__device__ __forceinline__ uint8_t ue8m0_mx_cudnn_ceil_f64(double peak) {
    if (peak <= 0.0) return 0u;
    int e = 0;
    const double frac = frexp(peak, &e);
    const int exp_val = e - 3 + (frac > 0.75 ? 1 : 0);
    return static_cast<uint8_t>(127 + max(-126, min(127, exp_val)));
}

__device__ __forceinline__ uint8_t ue8m0_mx_ocp_floor_f64(double peak) {
    if (peak <= 0.0) return 0u;
    int e = 0;
    (void)frexp(peak, &e);
    const int exp_val = (e - 1) - 2;
    return static_cast<uint8_t>(127 + max(-126, min(127, exp_val)));
}

}  // namespace fhad::common
