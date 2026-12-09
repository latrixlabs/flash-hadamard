// Portable cluster-free exact FP64/FP32 fallback kernels for Operators 6 & 7:
//   - Operator 6: RopeHadamardDesc (NeoX / Interleaved RoPE + Block-Hadamard -> Optional FP8/MXFP4/NVFP4)
//   - Operator 7: MoeFusedHadamardDesc (Token-Grouped Gather + SwiGLU + RouterWeight + Signs + Hadamard -> Optional FP8/MXFP4/NVFP4)
// Compiled across all enabled base architectures (common/).
#include "backend_registry.h"
#include "common/blackwell_ptx.cuh"
#include "common/swizzle_128x4.cuh"

#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace fhad::common {
namespace {

constexpr int kThreads = 128;

inline bool is_pow2(int64_t v) { return v > 0 && (v & (v - 1)) == 0; }

inline int grid_for(int64_t n, int cap = 65535) {
    if (n <= 0) return 0;
    return int(n < cap ? n : cap);
}

__device__ __forceinline__ double load_elem_f64(const void* ptr, int64_t idx, DType dt) {
    switch (dt) {
        case DType::FP32:
            return double(static_cast<const float*>(ptr)[idx]);
        case DType::FP16:
            return double(__half2float(static_cast<const __half*>(ptr)[idx]));
        case DType::BF16:
            return double(__bfloat162float(static_cast<const __nv_bfloat16*>(ptr)[idx]));
    }
    return 0.0;
}

__device__ __forceinline__ void store_elem_f64(void* ptr, int64_t idx, double v, DType dt) {
    switch (dt) {
        case DType::FP32:
            static_cast<float*>(ptr)[idx] = float(v);
            break;
        case DType::FP16:
            static_cast<__half*>(ptr)[idx] = __float2half_rn(float(v));
            break;
        case DType::BF16:
            static_cast<__nv_bfloat16*>(ptr)[idx] = __float2bfloat16_rn(float(v));
            break;
    }
}

__device__ __forceinline__ double ue8m0_to_f64(uint8_t sc_u8) {
    if (sc_u8 == 0u) return 0.0;
    return ldexp(1.0, int(sc_u8) - 127);
}

__device__ __forceinline__ void fwht_smem_f64(double* buf, int n, int tid, int nthreads) {
    for (int step = 1; step < n; step <<= 1) {
        const int pairs = n >> 1;
        for (int p = tid; p < pairs; p += nthreads) {
            const int blk = p / step;
            const int off = p % step;
            const int i = blk * (step << 1) + off;
            const int j = i + step;
            const double a = buf[i];
            const double b = buf[j];
            buf[i] = a + b;
            buf[j] = a - b;
        }
        __syncthreads();
    }
}

// Generic group quantizer from FP64 buffer buf[0..dim) for a single logical row `row`.
__device__ void quantize_row_from_buf_f64(
    const double* buf,
    int64_t dim,
    int64_t row,
    void* out_ptr,
    int64_t out_row_stride,
    void* scales_ptr,
    int64_t scale_stride,
    DType dtype,
    QuantMode quant_mode,
    ScaleMode scale_mode,
    ScaleLayout scale_layout,
    int32_t group_size,
    float global_scale,
    int tid,
    int nthreads
) {
    if (quant_mode == QuantMode::NONE) {
        for (int64_t i = tid; i < dim; i += nthreads) {
            store_elem_f64(out_ptr, row * out_row_stride + i, buf[i], dtype);
        }
        return;
    }

    const int64_t num_groups = dim / group_size;
    if (quant_mode == QuantMode::FP8_E4M3) {
        auto* out_fp8 = static_cast<__nv_fp8_e4m3*>(out_ptr) + row * out_row_stride;
        for (int64_t g = tid; g < num_groups; g += nthreads) {
            const int64_t base = g * group_size;
            double peak = 0.0;
            for (int i = 0; i < group_size; ++i) {
                peak = fmax(peak, fabs(buf[base + i]));
            }
            double eff_s = 1.0;
            float sc_f32 = 0.0f;
            uint8_t sc_u8 = 0u;
            if (scale_mode == ScaleMode::UE8M0_POW2) {
                sc_u8 = ue8m0_fp8_ceil_f64(peak);
                eff_s = ue8m0_to_f64(sc_u8);
                sc_f32 = float(eff_s);
            } else {
                eff_s = fmax(peak / 448.0, 1e-12);
                sc_f32 = float(eff_s);
            }
            const double inv_s = (eff_s > 0.0) ? (1.0 / eff_s) : 0.0;
            for (int i = 0; i < group_size; ++i) {
                double qv = buf[base + i] * inv_s;
                qv = fmax(-448.0, fmin(448.0, qv));
                out_fp8[base + i] = __nv_fp8_e4m3(float(qv));
            }
            if (scale_layout == ScaleLayout::ROW_MAJOR) {
                static_cast<float*>(scales_ptr)[row * scale_stride + g] = sc_f32;
            } else if (scale_layout == ScaleLayout::DEEPGEMM_MN_MAJOR) {
                static_cast<float*>(scales_ptr)[g * scale_stride + row] = sc_f32;
            } else if (scale_layout == ScaleLayout::BLACKWELL_SWIZZLED_128x4) {
                static_cast<uint8_t*>(scales_ptr)[swizzle_128x4_offset(row, g, num_groups)] = sc_u8;
            }
        }
        if (scale_layout == ScaleLayout::DEEPGEMM_UE8M0_PACKED) {
            __syncthreads();
            const int64_t packed_groups = (num_groups + 3) / 4;
            for (int64_t pg = tid; pg < packed_groups; pg += nthreads) {
                uint32_t packed = 0u;
                for (int sub = 0; sub < 4; ++sub) {
                    const int64_t g = pg * 4 + sub;
                    if (g < num_groups) {
                        const int64_t base = g * group_size;
                        double peak = 0.0;
                        for (int i = 0; i < group_size; ++i) peak = fmax(peak, fabs(buf[base + i]));
                        const uint8_t sc_u8 = ue8m0_fp8_ceil_f64(peak);
                        packed |= (uint32_t(sc_u8) << (8 * sub));
                    }
                }
                static_cast<int32_t*>(scales_ptr)[pg * scale_stride + row] = int32_t(packed);
            }
        }
        return;
    }

    if (quant_mode == QuantMode::MXFP4) {
        auto* out_u8 = static_cast<uint8_t*>(out_ptr) + row * out_row_stride;
        auto* sc_u8_ptr = static_cast<uint8_t*>(scales_ptr);
        for (int64_t g = tid; g < num_groups; g += nthreads) {
            const int64_t base = g * 32;
            double peak = 0.0;
            for (int i = 0; i < 32; ++i) peak = fmax(peak, fabs(buf[base + i]));
            const uint8_t sc_u8 = (scale_mode == ScaleMode::UE8M0_POW2)
                                      ? ue8m0_mx_ocp_floor_f64(peak)
                                      : ue8m0_mx_cudnn_ceil_f64(peak);
            const double eff_s = ue8m0_to_f64(sc_u8);
            const double inv_s = (eff_s > 0.0) ? (1.0 / eff_s) : 0.0;
            for (int i = 0; i < 32; i += 2) {
                const int q0 = e2m1_sw(buf[base + i] * inv_s);
                const int q1 = e2m1_sw(buf[base + i + 1] * inv_s);
                out_u8[(base + i) >> 1] = uint8_t(q0 | (q1 << 4));
            }
            const int64_t s_off = (scale_layout == ScaleLayout::BLACKWELL_SWIZZLED_128x4)
                                      ? swizzle_128x4_offset(row, g, num_groups)
                                      : (row * scale_stride + g);
            sc_u8_ptr[s_off] = sc_u8;
        }
        return;
    }

    if (quant_mode == QuantMode::NVFP4) {
        auto* out_u8 = static_cast<uint8_t*>(out_ptr) + row * out_row_stride;
        auto* sc_fp8_ptr = static_cast<__nv_fp8_e4m3*>(scales_ptr);
        const double gs = fmax(double(global_scale), 1e-12);
        const bool four_over_six =
            (scale_mode == ScaleMode::NVFP4_FOUR_OVER_SIX_MAE) ||
            (scale_mode == ScaleMode::NVFP4_FOUR_OVER_SIX_MSE);
        const bool use_mse = (scale_mode == ScaleMode::NVFP4_FOUR_OVER_SIX_MSE);

        for (int64_t g = tid; g < num_groups; g += nthreads) {
            const int64_t base = g * 16;
            double peak = 0.0;
            for (int i = 0; i < 16; ++i) peak = fmax(peak, fabs(buf[base + i]));

            const __nv_fp8_e4m3 b6(float(fmax(peak / (6.0 * gs), 1e-6)));
            const double eff6 = fmax(double(float(b6)) * gs, 1e-12);
            __nv_fp8_e4m3 chosen_b = b6;
            double chosen_eff = eff6;

            if (four_over_six) {
                const __nv_fp8_e4m3 b4(float(fmax(peak / (4.0 * gs), 1e-6)));
                const double eff4 = fmax(double(float(b4)) * gs, 1e-12);
                double err6 = 0.0, err4 = 0.0;
                for (int i = 0; i < 16; ++i) {
                    const double x = buf[base + i];
                    const double d6 = x - eff6 * e2m1_decode_f64(e2m1_sw(x / eff6));
                    const double d4 = x - eff4 * e2m1_decode_f64(e2m1_sw(x / eff4));
                    if (use_mse) {
                        err6 += d6 * d6;
                        err4 += d4 * d4;
                    } else {
                        err6 += fabs(d6);
                        err4 += fabs(d4);
                    }
                }
                if (err4 < err6) {
                    chosen_b = b4;
                    chosen_eff = eff4;
                }
            }

            const double inv_s = 1.0 / chosen_eff;
            for (int i = 0; i < 16; i += 2) {
                const int q0 = e2m1_sw(buf[base + i] * inv_s);
                const int q1 = e2m1_sw(buf[base + i + 1] * inv_s);
                out_u8[(base + i) >> 1] = uint8_t(q0 | (q1 << 4));
            }
            const int64_t s_off = (scale_layout == ScaleLayout::BLACKWELL_SWIZZLED_128x4)
                                      ? swizzle_128x4_offset(row, g, num_groups)
                                      : (row * scale_stride + g);
            sc_fp8_ptr[s_off] = chosen_b;
        }
    }
}

// ============================================================================
// Operator 6 Fallback Kernel: RoPE + Block-Hadamard -> Optional Quantization
// ============================================================================
__global__ void rope_hadamard_fallback_kernel(RopeHadamardDesc d) {
    extern __shared__ double smem[];  // head_dim doubles
    const int tid = threadIdx.x;
    const int64_t total_heads = d.rows * int64_t(d.num_heads);
    const int D = d.head_dim;
    const int half_D = D >> 1;
    const double s_sign = d.inverse_rope ? -1.0 : 1.0;

    for (int64_t mh = blockIdx.x; mh < total_heads; mh += gridDim.x) {
        const int64_t row = mh / d.num_heads;
        const int32_t head = int32_t(mh % d.num_heads);
        const int64_t x_base = row * d.x_row_stride + int64_t(head) * D;
        const int64_t cs_base = row * d.cos_row_stride;

        for (int i = tid; i < D; i += blockDim.x) {
            smem[i] = load_elem_f64(d.x_ptr, x_base + i, d.dtype);
        }
        __syncthreads();

        auto apply_rope = [&]() {
            if (!d.interleaved) {
                for (int i = tid; i < half_D; i += blockDim.x) {
                    const double x0 = smem[i];
                    const double x1 = smem[i + half_D];
                    const double c = load_elem_f64(d.cos_ptr, cs_base + i, d.rope_dtype);
                    const double s = s_sign * load_elem_f64(d.sin_ptr, cs_base + i, d.rope_dtype);
                    smem[i] = x0 * c - x1 * s;
                    smem[i + half_D] = x1 * c + x0 * s;
                }
            } else {
                for (int i = tid; i < half_D; i += blockDim.x) {
                    const double x0 = smem[2 * i];
                    const double x1 = smem[2 * i + 1];
                    const double c = load_elem_f64(d.cos_ptr, cs_base + i, d.rope_dtype);
                    const double s = s_sign * load_elem_f64(d.sin_ptr, cs_base + i, d.rope_dtype);
                    smem[2 * i] = x0 * c - x1 * s;
                    smem[2 * i + 1] = x1 * c + x0 * s;
                }
            }
            __syncthreads();
        };

        if (!d.inverse_rope) {
            // Forward: scale * H_D @ (RoPE(cos, +sin) @ x)
            apply_rope();
            fwht_smem_f64(smem, D, tid, blockDim.x);
            for (int i = tid; i < D; i += blockDim.x) smem[i] *= double(d.scale);
            __syncthreads();
        } else {
            // Inverse / Adjoint: RoPE(cos, -sin) @ (scale * H_D @ x)
            fwht_smem_f64(smem, D, tid, blockDim.x);
            for (int i = tid; i < D; i += blockDim.x) smem[i] *= double(d.scale);
            __syncthreads();
            apply_rope();
        }

        // Output offset for (row, head):
        const int64_t elem_head_stride =
            (d.quant_mode == QuantMode::MXFP4 || d.quant_mode == QuantMode::NVFP4) ? (D >> 1) : D;
        const int64_t out_offset_elems = row * d.out_row_stride + int64_t(head) * elem_head_stride;
        char* head_out_ptr = static_cast<char*>(d.out_ptr);
        if (d.quant_mode == QuantMode::NONE) {
            const size_t elem_sz = (d.dtype == DType::FP32) ? 4u : 2u;
            head_out_ptr += out_offset_elems * int64_t(elem_sz);
        } else {
            head_out_ptr += out_offset_elems;
        }

        // Logical row index for scales is `mh` in [0, rows * num_heads), with out_row_stride=0 on head_out_ptr
        if (d.quant_mode == QuantMode::NONE) {
            for (int i = tid; i < D; i += blockDim.x) {
                store_elem_f64(head_out_ptr, i, smem[i], d.dtype);
            }
        } else {
            // quantize_row_from_buf_f64 indexes out as row * out_row_stride; pass adjusted base pointer
            // by using row=mh and shifting base back by mh * elem_head_stride, OR write directly:
            const int64_t num_groups = D / d.group_size;
            if (d.quant_mode == QuantMode::FP8_E4M3) {
                auto* out_fp8 = reinterpret_cast<__nv_fp8_e4m3*>(head_out_ptr);
                for (int64_t g = tid; g < num_groups; g += blockDim.x) {
                    const int64_t base = g * d.group_size;
                    double peak = 0.0;
                    for (int i = 0; i < d.group_size; ++i) peak = fmax(peak, fabs(smem[base + i]));
                    double eff_s = 1.0;
                    float sc_f32 = 0.0f;
                    uint8_t sc_u8 = 0u;
                    if (d.scale_mode == ScaleMode::UE8M0_POW2) {
                        sc_u8 = ue8m0_fp8_ceil_f64(peak);
                        eff_s = ue8m0_to_f64(sc_u8);
                        sc_f32 = float(eff_s);
                    } else {
                        eff_s = fmax(peak / 448.0, 1e-12);
                        sc_f32 = float(eff_s);
                    }
                    const double inv_s = (eff_s > 0.0) ? (1.0 / eff_s) : 0.0;
                    for (int i = 0; i < d.group_size; ++i) {
                        double qv = fmax(-448.0, fmin(448.0, smem[base + i] * inv_s));
                        out_fp8[base + i] = __nv_fp8_e4m3(float(qv));
                    }
                    if (d.scale_layout == ScaleLayout::BLACKWELL_SWIZZLED_128x4) {
                        static_cast<uint8_t*>(d.scales_ptr)[swizzle_128x4_offset(mh, g, num_groups)] = sc_u8;
                    } else {
                        static_cast<float*>(d.scales_ptr)[mh * d.scale_stride + g] = sc_f32;
                    }
                }
            } else if (d.quant_mode == QuantMode::MXFP4) {
                auto* out_u8 = reinterpret_cast<uint8_t*>(head_out_ptr);
                auto* sc_u8_ptr = static_cast<uint8_t*>(d.scales_ptr);
                for (int64_t g = tid; g < num_groups; g += blockDim.x) {
                    const int64_t base = g * 32;
                    double peak = 0.0;
                    for (int i = 0; i < 32; ++i) peak = fmax(peak, fabs(smem[base + i]));
                    const uint8_t sc_u8 = (d.scale_mode == ScaleMode::UE8M0_POW2)
                                              ? ue8m0_mx_ocp_floor_f64(peak)
                                              : ue8m0_mx_cudnn_ceil_f64(peak);
                    const double eff_s = ue8m0_to_f64(sc_u8);
                    const double inv_s = (eff_s > 0.0) ? (1.0 / eff_s) : 0.0;
                    for (int i = 0; i < 32; i += 2) {
                        const int q0 = e2m1_sw(smem[base + i] * inv_s);
                        const int q1 = e2m1_sw(smem[base + i + 1] * inv_s);
                        out_u8[(base + i) >> 1] = uint8_t(q0 | (q1 << 4));
                    }
                    const int64_t s_off = (d.scale_layout == ScaleLayout::BLACKWELL_SWIZZLED_128x4)
                                              ? swizzle_128x4_offset(mh, g, num_groups)
                                              : (mh * d.scale_stride + g);
                    sc_u8_ptr[s_off] = sc_u8;
                }
            } else if (d.quant_mode == QuantMode::NVFP4) {
                auto* out_u8 = reinterpret_cast<uint8_t*>(head_out_ptr);
                auto* sc_fp8_ptr = static_cast<__nv_fp8_e4m3*>(d.scales_ptr);
                const double gs = fmax(double(d.global_scale), 1e-12);
                const bool four_over_six =
                    (d.scale_mode == ScaleMode::NVFP4_FOUR_OVER_SIX_MAE) ||
                    (d.scale_mode == ScaleMode::NVFP4_FOUR_OVER_SIX_MSE);
                const bool use_mse = (d.scale_mode == ScaleMode::NVFP4_FOUR_OVER_SIX_MSE);
                for (int64_t g = tid; g < num_groups; g += blockDim.x) {
                    const int64_t base = g * 16;
                    double peak = 0.0;
                    for (int i = 0; i < 16; ++i) peak = fmax(peak, fabs(smem[base + i]));
                    const __nv_fp8_e4m3 b6(float(fmax(peak / (6.0 * gs), 1e-6)));
                    const double eff6 = fmax(double(float(b6)) * gs, 1e-12);
                    __nv_fp8_e4m3 chosen_b = b6;
                    double chosen_eff = eff6;
                    if (four_over_six) {
                        const __nv_fp8_e4m3 b4(float(fmax(peak / (4.0 * gs), 1e-6)));
                        const double eff4 = fmax(double(float(b4)) * gs, 1e-12);
                        double err6 = 0.0, err4 = 0.0;
                        for (int i = 0; i < 16; ++i) {
                            const double x = smem[base + i];
                            const double d6 = x - eff6 * e2m1_decode_f64(e2m1_sw(x / eff6));
                            const double d4 = x - eff4 * e2m1_decode_f64(e2m1_sw(x / eff4));
                            if (use_mse) { err6 += d6 * d6; err4 += d4 * d4; }
                            else { err6 += fabs(d6); err4 += fabs(d4); }
                        }
                        if (err4 < err6) { chosen_b = b4; chosen_eff = eff4; }
                    }
                    const double inv_s = 1.0 / chosen_eff;
                    for (int i = 0; i < 16; i += 2) {
                        const int q0 = e2m1_sw(smem[base + i] * inv_s);
                        const int q1 = e2m1_sw(smem[base + i + 1] * inv_s);
                        out_u8[(base + i) >> 1] = uint8_t(q0 | (q1 << 4));
                    }
                    const int64_t s_off = (d.scale_layout == ScaleLayout::BLACKWELL_SWIZZLED_128x4)
                                              ? swizzle_128x4_offset(mh, g, num_groups)
                                              : (mh * d.scale_stride + g);
                    sc_fp8_ptr[s_off] = chosen_b;
                }
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ double moe_prologue_f64(
    const MoeFusedHadamardDesc& d,
    int64_t g_base,
    int64_t u_base,
    double rw,
    int64_t col
) {
    double v = load_elem_f64(d.gate_ptr, g_base + col, d.dtype);
    if (d.up_ptr) {
        const double u = load_elem_f64(d.up_ptr, u_base + col, d.dtype);
        v = (v / (1.0 + exp(-v))) * u;
    }
    v *= rw;
    if (d.signs_ptr) v *= double(d.signs_ptr[col]);
    return v;
}

__device__ __forceinline__ double block_max_f64(double local_p, double* warp_red) {
    for (int s = 16; s > 0; s >>= 1) {
        local_p = fmax(local_p, __shfl_xor_sync(0xffffffffu, local_p, s));
    }
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) warp_red[warp] = local_p;
    __syncthreads();
    const double peak = fmax(fmax(warp_red[0], warp_red[1]), fmax(warp_red[2], warp_red[3]));
    __syncthreads();
    return peak;
}

__device__ __forceinline__ void write_fp8_scale_f64(
    const MoeFusedHadamardDesc& d,
    int64_t row,
    int64_t g,
    int64_t total_groups,
    float sc_f32,
    uint8_t sc_u8
) {
    if (d.scale_layout == ScaleLayout::ROW_MAJOR) {
        static_cast<float*>(d.scales_ptr)[row * d.scale_stride + g] = sc_f32;
    } else if (d.scale_layout == ScaleLayout::DEEPGEMM_MN_MAJOR) {
        static_cast<float*>(d.scales_ptr)[g * d.scale_stride + row] = sc_f32;
    } else if (d.scale_layout == ScaleLayout::BLACKWELL_SWIZZLED_128x4) {
        static_cast<uint8_t*>(d.scales_ptr)[swizzle_128x4_offset(row, g, total_groups)] = sc_u8;
    } else if (d.scale_layout == ScaleLayout::DEEPGEMM_UE8M0_PACKED) {
        const int64_t pg = g >> 2;
        const int sub = int(g & 3);
        auto* bytes = reinterpret_cast<uint8_t*>(
            static_cast<int32_t*>(d.scales_ptr) + pg * d.scale_stride + row);
        bytes[sub] = sc_u8;
    }
}

__device__ void quantize_moe_chunk_f64(
    const MoeFusedHadamardDesc& d,
    const double* smem,
    int64_t row,
    int64_t col0,
    int chunk_w,
    int tid
) {
    if (d.quant_mode == QuantMode::NONE) {
        for (int i = tid; i < chunk_w; i += blockDim.x) {
            store_elem_f64(d.out_ptr, row * d.out_row_stride + col0 + i, smem[i], d.dtype);
        }
        return;
    }
    const int64_t total_groups = d.dim / d.group_size;
    const int64_t g0 = col0 / d.group_size;
    const int64_t ng = chunk_w / d.group_size;
    if (d.quant_mode == QuantMode::FP8_E4M3) {
        auto* out_fp8 = static_cast<__nv_fp8_e4m3*>(d.out_ptr) + row * d.out_row_stride + col0;
        for (int64_t lg = tid; lg < ng; lg += blockDim.x) {
            const int64_t g = g0 + lg;
            const int64_t base = lg * d.group_size;
            double peak = 0.0;
            for (int i = 0; i < d.group_size; ++i) peak = fmax(peak, fabs(smem[base + i]));
            double eff_s = 1.0; float sc_f32 = 0.0f; uint8_t sc_u8 = 0u;
            if (d.scale_mode == ScaleMode::UE8M0_POW2) {
                sc_u8 = ue8m0_fp8_ceil_f64(peak);
                eff_s = ue8m0_to_f64(sc_u8);
                sc_f32 = float(eff_s);
            } else {
                eff_s = fmax(peak / 448.0, 1e-12);
                sc_f32 = float(eff_s);
            }
            const double inv_s = (eff_s > 0.0) ? (1.0 / eff_s) : 0.0;
            for (int i = 0; i < d.group_size; ++i) {
                out_fp8[base + i] = __nv_fp8_e4m3(float(fmax(-448.0, fmin(448.0, smem[base + i] * inv_s))));
            }
            write_fp8_scale_f64(d, row, g, total_groups, sc_f32, sc_u8);
        }
    } else if (d.quant_mode == QuantMode::MXFP4) {
        auto* out_u8 = static_cast<uint8_t*>(d.out_ptr) + row * d.out_row_stride + (col0 >> 1);
        auto* sc_u8_ptr = static_cast<uint8_t*>(d.scales_ptr);
        for (int64_t lg = tid; lg < ng; lg += blockDim.x) {
            const int64_t g = g0 + lg;
            const int64_t base = lg * 32;
            double peak = 0.0;
            for (int i = 0; i < 32; ++i) peak = fmax(peak, fabs(smem[base + i]));
            const uint8_t sc_u8 = (d.scale_mode == ScaleMode::UE8M0_POW2)
                                      ? ue8m0_mx_ocp_floor_f64(peak)
                                      : ue8m0_mx_cudnn_ceil_f64(peak);
            const double eff_s = ue8m0_to_f64(sc_u8);
            const double inv_s = (eff_s > 0.0) ? (1.0 / eff_s) : 0.0;
            for (int i = 0; i < 32; i += 2) {
                out_u8[(base + i) >> 1] = uint8_t(e2m1_sw(smem[base + i] * inv_s) | (e2m1_sw(smem[base + i + 1] * inv_s) << 4));
            }
            const int64_t s_off = (d.scale_layout == ScaleLayout::BLACKWELL_SWIZZLED_128x4)
                                      ? swizzle_128x4_offset(row, g, total_groups)
                                      : (row * d.scale_stride + g);
            sc_u8_ptr[s_off] = sc_u8;
        }
    } else if (d.quant_mode == QuantMode::NVFP4) {
        auto* out_u8 = static_cast<uint8_t*>(d.out_ptr) + row * d.out_row_stride + (col0 >> 1);
        auto* sc_fp8_ptr = static_cast<__nv_fp8_e4m3*>(d.scales_ptr);
        const double gs = fmax(double(d.global_scale), 1e-12);
        const bool four_over_six =
            (d.scale_mode == ScaleMode::NVFP4_FOUR_OVER_SIX_MAE) ||
            (d.scale_mode == ScaleMode::NVFP4_FOUR_OVER_SIX_MSE);
        const bool use_mse = (d.scale_mode == ScaleMode::NVFP4_FOUR_OVER_SIX_MSE);
        for (int64_t lg = tid; lg < ng; lg += blockDim.x) {
            const int64_t g = g0 + lg;
            const int64_t base = lg * 16;
            double peak = 0.0;
            for (int i = 0; i < 16; ++i) peak = fmax(peak, fabs(smem[base + i]));
            const __nv_fp8_e4m3 b6(float(fmax(peak / (6.0 * gs), 1e-6)));
            const double eff6 = fmax(double(float(b6)) * gs, 1e-12);
            __nv_fp8_e4m3 chosen_b = b6;
            double chosen_eff = eff6;
            if (four_over_six) {
                const __nv_fp8_e4m3 b4(float(fmax(peak / (4.0 * gs), 1e-6)));
                const double eff4 = fmax(double(float(b4)) * gs, 1e-12);
                double err6 = 0.0, err4 = 0.0;
                for (int i = 0; i < 16; ++i) {
                    const double x = smem[base + i];
                    const double d6 = x - eff6 * e2m1_decode_f64(e2m1_sw(x / eff6));
                    const double d4 = x - eff4 * e2m1_decode_f64(e2m1_sw(x / eff4));
                    if (use_mse) { err6 += d6 * d6; err4 += d4 * d4; }
                    else { err6 += fabs(d6); err4 += fabs(d4); }
                }
                if (err4 < err6) { chosen_b = b4; chosen_eff = eff4; }
            }
            const double inv_s = 1.0 / chosen_eff;
            for (int i = 0; i < 16; i += 2) {
                out_u8[(base + i) >> 1] = uint8_t(e2m1_sw(smem[base + i] * inv_s) | (e2m1_sw(smem[base + i + 1] * inv_s) << 4));
            }
            const int64_t s_off = (d.scale_layout == ScaleLayout::BLACKWELL_SWIZZLED_128x4)
                                      ? swizzle_128x4_offset(row, g, total_groups)
                                      : (row * d.scale_stride + g);
            sc_fp8_ptr[s_off] = chosen_b;
        }
    }
}

// ============================================================================
// Operator 7 Fallback Kernel: MoE Gather + SwiGLU + RouterWeight + Signs + Hadamard -> Quant
// ============================================================================
// Uses dynamic SMEM of <= 4096 doubles (<= 32 KiB) across ALL dims/block_sizes/group_sizes:
//   - Block mode with dim > 4096: streams <= 4096-elem chunks (or 2-pass blocks for FP8 gs > 4096)
//   - Full-row dim == 8192: factorizes H_8192 = H_2 (x) H_4096 in 2x 4096-double chunks (32 KiB)
//   - dim <= 4096: single full-row SMEM buffer
__global__ void moe_fused_fallback_kernel(MoeFusedHadamardDesc d) {
    extern __shared__ double smem[];  // <= 4096 doubles (<= 32 KiB)
    __shared__ double warp_red[4];
    const int tid = threadIdx.x;
    const int64_t dim = d.dim;

    for (int64_t row = blockIdx.x; row < d.num_routed; row += gridDim.x) {
        const int64_t src_row = d.token_indices ? int64_t(d.token_indices[row]) : row;
        const double rw = d.router_weights ? double(d.router_weights[row]) : 1.0;
        const int64_t g_base = src_row * d.gate_row_stride;
        const int64_t u_base = src_row * d.up_row_stride;

        if (d.hadamard_block_size > 0 && dim > 4096) {
            const int b = d.hadamard_block_size;
            if (d.quant_mode == QuantMode::FP8_E4M3 && d.group_size > 4096) {
                // Wide FP8 group (> 4096, e.g. per-row FP8 on dim=8192/16384): 2-pass over b-sized blocks (<= 2 KiB SMEM).
                const int64_t total_groups = dim / d.group_size;
                const int64_t blocks_per_group = d.group_size / b;
                auto* out_fp8 = static_cast<__nv_fp8_e4m3*>(d.out_ptr) + row * d.out_row_stride;
                for (int64_t g = 0; g < total_groups; ++g) {
                    const int64_t g_col0 = g * d.group_size;
                    double local_p = 0.0;
                    for (int64_t bi = 0; bi < blocks_per_group; ++bi) {
                        const int64_t col0 = g_col0 + bi * b;
                        for (int i = tid; i < b; i += blockDim.x) {
                            smem[i] = moe_prologue_f64(d, g_base, u_base, rw, col0 + i);
                        }
                        __syncthreads();
                        fwht_smem_f64(smem, b, tid, blockDim.x);
                        for (int i = tid; i < b; i += blockDim.x) {
                            local_p = fmax(local_p, fabs(smem[i] * double(d.scale)));
                        }
                        __syncthreads();
                    }
                    const double peak = block_max_f64(local_p, warp_red);
                    double eff_s = 1.0; float sc_f32 = 0.0f; uint8_t sc_u8 = 0u;
                    if (d.scale_mode == ScaleMode::UE8M0_POW2) {
                        sc_u8 = ue8m0_fp8_ceil_f64(peak);
                        eff_s = ue8m0_to_f64(sc_u8);
                        sc_f32 = float(eff_s);
                    } else {
                        eff_s = fmax(peak / 448.0, 1e-12);
                        sc_f32 = float(eff_s);
                    }
                    if (tid == 0) {
                        write_fp8_scale_f64(d, row, g, total_groups, sc_f32, sc_u8);
                    }
                    const double inv_s = (eff_s > 0.0) ? (1.0 / eff_s) : 0.0;
                    for (int64_t bi = 0; bi < blocks_per_group; ++bi) {
                        const int64_t col0 = g_col0 + bi * b;
                        for (int i = tid; i < b; i += blockDim.x) {
                            smem[i] = moe_prologue_f64(d, g_base, u_base, rw, col0 + i);
                        }
                        __syncthreads();
                        fwht_smem_f64(smem, b, tid, blockDim.x);
                        for (int i = tid; i < b; i += blockDim.x) {
                            const double qv = fmax(-448.0, fmin(448.0, smem[i] * double(d.scale) * inv_s));
                            out_fp8[col0 + i] = __nv_fp8_e4m3(float(qv));
                        }
                        __syncthreads();
                    }
                }
                continue;
            }
            const int chunk_w = (d.quant_mode != QuantMode::NONE && d.group_size > b)
                                    ? d.group_size
                                    : b;
            const int64_t num_chunks = dim / chunk_w;
            for (int64_t c = 0; c < num_chunks; ++c) {
                const int64_t col0 = c * chunk_w;
                for (int i = tid; i < chunk_w; i += blockDim.x) {
                    smem[i] = moe_prologue_f64(d, g_base, u_base, rw, col0 + i);
                }
                __syncthreads();
                for (int off = 0; off < chunk_w; off += b) {
                    fwht_smem_f64(smem + off, b, tid, blockDim.x);
                }
                for (int i = tid; i < chunk_w; i += blockDim.x) smem[i] *= double(d.scale);
                __syncthreads();
                quantize_moe_chunk_f64(d, smem, row, col0, chunk_w, tid);
                __syncthreads();
            }
            continue;
        }

        if (d.hadamard_block_size == 0 && dim == 8192) {
            // Factorized H_8192 = H_2 (x) H_4096 in 32 KiB FP64 SMEM.
            auto compute_half = [&](int c_out) {
                for (int j = tid; j < 4096; j += blockDim.x) {
                    const double v0 = moe_prologue_f64(d, g_base, u_base, rw, j);
                    const double v1 = moe_prologue_f64(d, g_base, u_base, rw, 4096 + j);
                    smem[j] = (c_out == 0) ? (v0 + v1) : (v0 - v1);
                }
                __syncthreads();
                fwht_smem_f64(smem, 4096, tid, blockDim.x);
                for (int j = tid; j < 4096; j += blockDim.x) smem[j] *= double(d.scale);
                __syncthreads();
            };

            if (d.quant_mode == QuantMode::FP8_E4M3 && d.group_size == 8192) {
                double local_p = 0.0;
                for (int c_out = 0; c_out < 2; ++c_out) {
                    compute_half(c_out);
                    for (int j = tid; j < 4096; j += blockDim.x) {
                        local_p = fmax(local_p, fabs(smem[j]));
                    }
                    __syncthreads();
                }
                const double peak = block_max_f64(local_p, warp_red);
                double eff_s = 1.0; float sc_f32 = 0.0f; uint8_t sc_u8 = 0u;
                if (d.scale_mode == ScaleMode::UE8M0_POW2) {
                    sc_u8 = ue8m0_fp8_ceil_f64(peak);
                    eff_s = ue8m0_to_f64(sc_u8);
                    sc_f32 = float(eff_s);
                } else {
                    eff_s = fmax(peak / 448.0, 1e-12);
                    sc_f32 = float(eff_s);
                }
                if (tid == 0) {
                    write_fp8_scale_f64(d, row, 0, 1, sc_f32, sc_u8);
                }
                const double inv_s = (eff_s > 0.0) ? (1.0 / eff_s) : 0.0;
                auto* out_fp8 = static_cast<__nv_fp8_e4m3*>(d.out_ptr) + row * d.out_row_stride;
                for (int c_out = 0; c_out < 2; ++c_out) {
                    compute_half(c_out);
                    const int64_t col0 = int64_t(c_out) * 4096;
                    for (int j = tid; j < 4096; j += blockDim.x) {
                        out_fp8[col0 + j] = __nv_fp8_e4m3(float(fmax(-448.0, fmin(448.0, smem[j] * inv_s))));
                    }
                    __syncthreads();
                }
            } else {
                for (int c_out = 0; c_out < 2; ++c_out) {
                    compute_half(c_out);
                    quantize_moe_chunk_f64(d, smem, row, int64_t(c_out) * 4096, 4096, tid);
                    __syncthreads();
                }
            }
            continue;
        }

        // Full row fits in SMEM (dim <= 4096 doubles = 32 KiB)
        for (int64_t i = tid; i < dim; i += blockDim.x) {
            smem[i] = moe_prologue_f64(d, g_base, u_base, rw, i);
        }
        __syncthreads();

        if (d.hadamard_block_size > 0) {
            const int b = d.hadamard_block_size;
            for (int64_t off = 0; off < dim; off += b) {
                fwht_smem_f64(smem + off, b, tid, blockDim.x);
            }
        } else {
            fwht_smem_f64(smem, int(dim), tid, blockDim.x);
        }
        for (int64_t i = tid; i < dim; i += blockDim.x) smem[i] *= double(d.scale);
        __syncthreads();

        quantize_row_from_buf_f64(
            smem, dim, row,
            d.out_ptr, d.out_row_stride,
            d.scales_ptr, d.scale_stride,
            d.dtype, d.quant_mode, d.scale_mode, d.scale_layout,
            d.group_size, d.global_scale,
            tid, blockDim.x
        );
        __syncthreads();
    }
}

// Helper to zero-initialize padded scale buffers (e.g. BLACKWELL_SWIZZLED_128x4 or DEEPGEMM_UE8M0_PACKED).
inline cudaError_t maybe_zero_scale_tail(
    void* scales_ptr,
    int64_t rows,
    int64_t num_groups,
    int64_t scale_stride,
    QuantMode qmode,
    ScaleLayout layout,
    cudaStream_t stream
) {
    if (!scales_ptr || qmode == QuantMode::NONE) return cudaSuccess;
    if (layout == ScaleLayout::BLACKWELL_SWIZZLED_128x4) {
        if ((rows % 128) != 0 || (num_groups % 4) != 0) {
            const int64_t total = swizzle_128x4_padded_rows(rows) * swizzle_128x4_padded_cols(num_groups);
            return cudaMemsetAsync(scales_ptr, 0, size_t(total), stream);
        }
    } else if (layout == ScaleLayout::DEEPGEMM_UE8M0_PACKED) {
        const int64_t packed_groups = (num_groups + 3) / 4;
        return cudaMemsetAsync(scales_ptr, 0, size_t(packed_groups * scale_stride) * sizeof(int32_t), stream);
    }
    return cudaSuccess;
}

}  // namespace

cudaError_t launch_rope_hadamard_common(const RopeHadamardDesc& d, cudaStream_t stream) {
    if (d.rows < 0 || d.num_heads < 1 || d.head_dim < 16 || d.head_dim > 256 || !is_pow2(d.head_dim))
        return cudaErrorInvalidValue;
    if (d.rows == 0) return cudaSuccess;
    if (!d.x_ptr || !d.cos_ptr || !d.sin_ptr || !d.out_ptr) return cudaErrorInvalidValue;

    if (d.quant_mode != QuantMode::NONE) {
        if (!d.scales_ptr || d.group_size < 16 || (d.head_dim % d.group_size) != 0)
            return cudaErrorInvalidValue;
        if (d.quant_mode == QuantMode::MXFP4 && d.group_size != 32) return cudaErrorInvalidValue;
        if (d.quant_mode == QuantMode::NVFP4 && d.group_size != 16) return cudaErrorInvalidValue;
        if (d.scale_layout == ScaleLayout::BLACKWELL_SWIZZLED_128x4 &&
            d.quant_mode == QuantMode::FP8_E4M3 && d.scale_mode != ScaleMode::UE8M0_POW2)
            return cudaErrorInvalidValue;
        if (d.scale_layout != ScaleLayout::ROW_MAJOR &&
            d.scale_layout != ScaleLayout::BLACKWELL_SWIZZLED_128x4)
            return cudaErrorInvalidValue;
        cudaError_t err = maybe_zero_scale_tail(
            d.scales_ptr, d.rows * int64_t(d.num_heads),
            d.head_dim / d.group_size, d.scale_stride,
            d.quant_mode, d.scale_layout, stream
        );
        if (err != cudaSuccess) return err;
    }

    const int64_t total_heads = d.rows * int64_t(d.num_heads);
    const size_t smem = size_t(d.head_dim) * sizeof(double);
    rope_hadamard_fallback_kernel<<<grid_for(total_heads), kThreads, smem, stream>>>(d);
    return cudaGetLastError();
}

cudaError_t launch_moe_fused_common(const MoeFusedHadamardDesc& d, cudaStream_t stream) {
    if (d.num_routed < 0 || d.dim < 16) return cudaErrorInvalidValue;
    if (d.num_routed == 0) return cudaSuccess;
    if (!d.gate_ptr || !d.out_ptr) return cudaErrorInvalidValue;

    if (d.hadamard_block_size > 0) {
        if (!is_pow2(d.hadamard_block_size) || d.hadamard_block_size < 16 ||
            d.hadamard_block_size > 256 || (d.dim % d.hadamard_block_size) != 0)
            return cudaErrorInvalidValue;
    } else {
        if (!is_pow2(d.dim) || d.dim > 8192) return cudaErrorInvalidValue;
    }

    if (d.quant_mode != QuantMode::NONE) {
        if (!d.scales_ptr || d.group_size < 16 || (d.dim % d.group_size) != 0)
            return cudaErrorInvalidValue;
        if (d.quant_mode == QuantMode::MXFP4 && d.group_size != 32) return cudaErrorInvalidValue;
        if (d.quant_mode == QuantMode::NVFP4 && d.group_size != 16) return cudaErrorInvalidValue;
        if (d.scale_layout == ScaleLayout::BLACKWELL_SWIZZLED_128x4 &&
            d.quant_mode == QuantMode::FP8_E4M3 && d.scale_mode != ScaleMode::UE8M0_POW2)
            return cudaErrorInvalidValue;
        if (d.scale_layout == ScaleLayout::DEEPGEMM_UE8M0_PACKED &&
            (d.quant_mode != QuantMode::FP8_E4M3 || d.scale_mode != ScaleMode::UE8M0_POW2))
            return cudaErrorInvalidValue;
        cudaError_t err = maybe_zero_scale_tail(
            d.scales_ptr, d.num_routed,
            d.dim / d.group_size, d.scale_stride,
            d.quant_mode, d.scale_layout, stream
        );
        if (err != cudaSuccess) return err;
    }

    int64_t smem_elems = d.dim;
    if (d.hadamard_block_size > 0 && d.dim > 4096) {
        if (d.quant_mode != QuantMode::NONE && d.group_size > d.hadamard_block_size && d.group_size <= 4096) {
            smem_elems = int64_t(d.group_size);
        } else {
            smem_elems = int64_t(d.hadamard_block_size);
        }
    } else if (d.dim > 4096) {
        smem_elems = 4096;
    }
    const size_t smem = size_t(smem_elems) * sizeof(double);
    moe_fused_fallback_kernel<<<grid_for(d.num_routed), kThreads, smem, stream>>>(d);
    return cudaGetLastError();
}

}  // namespace fhad::common
