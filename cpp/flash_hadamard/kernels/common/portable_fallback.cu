// Architecture-portable, cluster-free, <=32 KiB SMEM reference backend for flash-hadamard.
// Compiled for all enabled SM targets; serves as the portable fallback for
// generic shapes and layouts (including BLACKWELL_SWIZZLED_128x4) behind
// the specialized sm80 / sm86 / sm89 / sm90a / sm120a / sm121a / sm100a / sm103a backends.
#include "backend_registry.h"
#include "common/blackwell_ptx.cuh"
#include "common/swizzle_128x4.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace fhad::common {
namespace {

constexpr int kThreads = 256;
constexpr int kMaxChunkF32 = 8192;  // 32 KiB FP32 SMEM
constexpr int kMaxChunkF64 = 4096;  // 32 KiB FP64 SMEM

inline bool is_pow2(int64_t v) { return v > 0 && (v & (v - 1)) == 0; }

inline int grid_for(int64_t items) {
    if (items <= 0) return 0;
    return int(items < 65535 ? items : 65535);
}

__device__ __forceinline__ double load_f64(const void* ptr, DType dt, int64_t idx) {
    switch (dt) {
        case DType::FP32: return double(static_cast<const float*>(ptr)[idx]);
        case DType::FP16: return double(__half2float(static_cast<const __half*>(ptr)[idx]));
        case DType::BF16: return double(__bfloat162float(static_cast<const __nv_bfloat16*>(ptr)[idx]));
    }
    return 0.0;
}

__device__ __forceinline__ float load_f32(const void* ptr, DType dt, int64_t idx) {
    switch (dt) {
        case DType::FP32: return static_cast<const float*>(ptr)[idx];
        case DType::FP16: return __half2float(static_cast<const __half*>(ptr)[idx]);
        case DType::BF16: return __bfloat162float(static_cast<const __nv_bfloat16*>(ptr)[idx]);
    }
    return 0.0f;
}

__device__ __forceinline__ void store_elem(void* ptr, DType dt, int64_t idx, float v) {
    switch (dt) {
        case DType::FP32: static_cast<float*>(ptr)[idx] = v; break;
        case DType::FP16: static_cast<__half*>(ptr)[idx] = __float2half(v); break;
        case DType::BF16: static_cast<__nv_bfloat16*>(ptr)[idx] = __float2bfloat16(v); break;
    }
}

__device__ __forceinline__ double store_and_round_f64(void* ptr, DType dt, int64_t idx, double v) {
    switch (dt) {
        case DType::FP32: {
            float f = float(v);
            static_cast<float*>(ptr)[idx] = f;
            return double(f);
        }
        case DType::FP16: {
            __half h = __float2half(float(v));
            static_cast<__half*>(ptr)[idx] = h;
            return double(__half2float(h));
        }
        case DType::BF16: {
            __nv_bfloat16 b = __float2bfloat16(float(v));
            static_cast<__nv_bfloat16*>(ptr)[idx] = b;
            return double(__bfloat162float(b));
        }
    }
    return v;
}

template <typename Acc>
__device__ __forceinline__ void smem_fwht(Acc* tile, int n) {
    for (int step = 1; step < n; step <<= 1) {
        const int pairs = n >> 1;
        for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
            const int block = p / step;
            const int offset = p % step;
            const int i = block * (step << 1) + offset;
            const int j = i + step;
            const Acc a = tile[i];
            const Acc b = tile[j];
            tile[i] = a + b;
            tile[j] = a - b;
        }
        __syncthreads();
    }
}

__device__ __forceinline__ double warp_max(double v, int width) {
    for (int s = width >> 1; s > 0; s >>= 1) {
        v = fmax(v, __shfl_xor_sync(0xffffffffu, v, s));
    }
    return v;
}

__device__ __forceinline__ double warp_sum(double v, int width) {
    for (int s = width >> 1; s > 0; s >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, s);
    }
    return v;
}

// ============================================================================
// 1. Power-of-2 Sylvester (1..65536, <=32 KiB SMEM, cluster-free)
// ============================================================================
__global__ void pow2_fallback_kernel(const __grid_constant__ HadamardPow2Desc d) {
    extern __shared__ __align__(8) unsigned char smem_raw[];
    float* smem = reinterpret_cast<float*>(smem_raw);
    const int n = int(d.padded_dim);
    const int chunk = n <= kMaxChunkF32 ? n : kMaxChunkF32;
    const int chunks = n / chunk;

    for (int64_t row = blockIdx.x; row < d.rows; row += gridDim.x) {
        const int64_t x_base = row * d.x_row_stride;
        const int64_t o_base = row * d.out_row_stride;

        if (chunks == 1) {
            for (int j = threadIdx.x; j < n; j += blockDim.x) {
                smem[j] = (j < d.dim) ? load_f32(d.x_ptr, d.dtype, x_base + j) : 0.0f;
            }
            __syncthreads();
            smem_fwht(smem, n);
            for (int j = threadIdx.x; j < int(d.dim); j += blockDim.x) {
                store_elem(d.out_ptr, d.dtype, o_base + j, smem[j] * d.scale);
            }
            __syncthreads();
        } else {
            // Factorize H_{chunks * chunk} = H_chunks ⊗ H_chunk (out-of-place).
            for (int c_out = 0; c_out < chunks; ++c_out) {
                for (int j = threadIdx.x; j < chunk; j += blockDim.x) {
                    float acc = 0.0f;
                    for (int c_in = 0; c_in < chunks; ++c_in) {
                        const int col = c_in * chunk + j;
                        const float v = (col < d.dim) ? load_f32(d.x_ptr, d.dtype, x_base + col) : 0.0f;
                        const float sign = (__popc(c_out & c_in) & 1) ? -1.0f : 1.0f;
                        acc += sign * v;
                    }
                    smem[j] = acc;
                }
                __syncthreads();
                smem_fwht(smem, chunk);
                const int out_start = c_out * chunk;
                for (int j = threadIdx.x; j < chunk; j += blockDim.x) {
                    const int col = out_start + j;
                    if (col < d.dim) {
                        store_elem(d.out_ptr, d.dtype, o_base + col, smem[j] * d.scale);
                    }
                }
                __syncthreads();
            }
        }
    }
}

// ============================================================================
// 2. Kronecker H_q ⊗ H_{inner} (arbitrary q, honors transpose, <=32 KiB SMEM)
// ============================================================================
__global__ void kron_fallback_kernel(const __grid_constant__ HadamardKronDesc d) {
    extern __shared__ __align__(8) unsigned char smem_raw[];
    float* smem = reinterpret_cast<float*>(smem_raw);
    const int q = d.q;
    const int inner = d.inner_pow2;
    const int chunk = inner <= kMaxChunkF32 ? inner : kMaxChunkF32;
    const int sub_chunks = inner / chunk;

    for (int64_t row = blockIdx.x; row < d.rows; row += gridDim.x) {
        const int64_t x_base = row * d.x_row_stride;
        const int64_t o_base = row * d.out_row_stride;

        for (int c_out = 0; c_out < q; ++c_out) {
            for (int s_out = 0; s_out < sub_chunks; ++s_out) {
                for (int j = threadIdx.x; j < chunk; j += blockDim.x) {
                    double acc = 0.0;
                    for (int c_in = 0; c_in < q; ++c_in) {
                        const double h_val = double(
                            d.hq_f32_ptr[d.transpose ? (c_in * q + c_out) : (c_out * q + c_in)]
                        );
                        double sub_acc = 0.0;
                        for (int s_in = 0; s_in < sub_chunks; ++s_in) {
                            const int col = c_in * inner + s_in * chunk + j;
                            const double v = (col < d.dim) ? load_f64(d.x_ptr, d.dtype, x_base + col) : 0.0;
                            const double sign = (__popc(s_out & s_in) & 1) ? -1.0 : 1.0;
                            sub_acc += sign * v;
                        }
                        acc += h_val * sub_acc;
                    }
                    smem[j] = float(acc);
                }
                __syncthreads();
                smem_fwht(smem, chunk);
                const int out_base_col = c_out * inner + s_out * chunk;
                for (int j = threadIdx.x; j < chunk; j += blockDim.x) {
                    const int col = out_base_col + j;
                    if (col < d.dim) {
                        store_elem(d.out_ptr, d.dtype, o_base + col, smem[j] * d.scale);
                    }
                }
                __syncthreads();
            }
        }
    }
}

// ============================================================================
// 3. Block-Diagonal (Sylvester or Dense, honors transpose, <=32 KiB SMEM)
// ============================================================================
__global__ void block_fallback_kernel(const __grid_constant__ BlockHadamardDesc d) {
    extern __shared__ __align__(8) unsigned char smem_raw[];
    float* smem = reinterpret_cast<float*>(smem_raw);
    const int bs = d.block_size;
    const int64_t blocks_per_row = d.dim / bs;

    for (int64_t blk = blockIdx.x; blk < d.num_blocks; blk += gridDim.x) {
        const int64_t row = blk / blocks_per_row;
        const int64_t bcol = (blk % blocks_per_row) * bs;
        const int64_t x_off = row * d.x_row_stride + bcol;
        const int64_t o_off = row * d.out_row_stride + bcol;

        if (!d.mat_f32_ptr) {
            if (bs <= kMaxChunkF32) {
                for (int j = threadIdx.x; j < bs; j += blockDim.x) {
                    smem[j] = load_f32(d.x_ptr, d.dtype, x_off + j);
                }
                __syncthreads();
                smem_fwht(smem, bs);
                for (int j = threadIdx.x; j < bs; j += blockDim.x) {
                    store_elem(d.out_ptr, d.dtype, o_off + j, smem[j] * d.scale);
                }
                __syncthreads();
            }
        } else {
            for (int j = threadIdx.x; j < bs; j += blockDim.x) {
                smem[j] = load_f32(d.x_ptr, d.dtype, x_off + j);
            }
            __syncthreads();
            for (int r = threadIdx.x; r < bs; r += blockDim.x) {
                double acc = 0.0;
                for (int c = 0; c < bs; ++c) {
                    const double m = double(d.mat_f32_ptr[d.transpose ? (c * bs + r) : (r * bs + c)]);
                    acc += m * double(smem[c]);
                }
                store_elem(d.out_ptr, d.dtype, o_off + r, float(acc * double(d.scale)));
            }
            __syncthreads();
        }
    }
}

// ============================================================================
// 4. Fused Prologue -> Sylvester H_dim -> Quantization (supports 128x4 swizzle)
// ============================================================================
__device__ __forceinline__ double fused_prologue(const FusedHadamardDesc& d, int64_t row, int col) {
    const int64_t x_base = row * d.x_row_stride;
    const int src_col = d.perm_ptr ? d.perm_ptr[col] : col;
    double v = load_f64(d.x_ptr, d.dtype, x_base + src_col);
    if (d.gate_ptr) {
        const double g = load_f64(d.gate_ptr, d.dtype, row * d.gate_row_stride + col);
        v *= g / (1.0 + exp(-g));
    }
    if (d.signs_ptr) {
        v *= double(d.signs_ptr[col]);
    }
    return v;
}

__global__ void fused_fallback_kernel(const __grid_constant__ FusedHadamardDesc d) {
    extern __shared__ __align__(8) unsigned char smem_raw[];
    double* smem = reinterpret_cast<double*>(smem_raw);
    __shared__ double warp_red[8];

    const int dim = int(d.dim);
    const int chunk = dim <= kMaxChunkF64 ? dim : kMaxChunkF64;
    const int chunks = dim / chunk;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int64_t row = blockIdx.x; row < d.rows; row += gridDim.x) {
        const int64_t o_base = row * d.out_row_stride;

        const bool is_wide_fp8 =
            (d.quant_mode == QuantMode::FP8_E4M3 && d.group_size > chunk);
        if (is_wide_fp8) {
            const int gs = d.group_size;
            const int64_t num_groups = d.dim / gs;
            const int chunks_per_group = gs / chunk;
            for (int64_t g_idx = 0; g_idx < num_groups; ++g_idx) {
                double group_peak = 0.0;
                for (int cg = 0; cg < chunks_per_group; ++cg) {
                    const int c_out = int(g_idx) * chunks_per_group + cg;
                    for (int j = tid; j < chunk; j += blockDim.x) {
                        double acc = 0.0;
                        for (int c_in = 0; c_in < chunks; ++c_in) {
                            const double v = fused_prologue(d, row, c_in * chunk + j);
                            const double sign = (__popc(c_out & c_in) & 1) ? -1.0 : 1.0;
                            acc += sign * v;
                        }
                        smem[j] = acc;
                    }
                    __syncthreads();
                    smem_fwht(smem, chunk);
                    double local_p = 0.0;
                    for (int j = tid; j < chunk; j += blockDim.x) {
                        local_p = fmax(local_p, fabs(smem[j] * double(d.scale)));
                    }
                    local_p = warp_max(local_p, 32);
                    if (lane == 0) warp_red[warp] = local_p;
                    __syncthreads();
                    if (tid == 0) {
                        double p = 0.0;
                        for (int w = 0; w < 8; ++w) p = fmax(p, warp_red[w]);
                        warp_red[0] = fmax(group_peak, p);
                    }
                    __syncthreads();
                    group_peak = warp_red[0];
                    __syncthreads();
                }

                float sc_f32 = 0.0f;
                uint8_t sc_u8 = 0u;
                if (d.scale_mode == ScaleMode::UE8M0_POW2) {
                    sc_u8 = ue8m0_fp8_ceil_f64(group_peak);
                    sc_f32 = sc_u8 ? __uint_as_float(uint32_t(sc_u8) << 23) : 0.0f;
                } else {
                    sc_f32 = float(fmax(group_peak / 448.0, 1e-12));
                }
                if (tid == 0) {
                    if (d.scale_layout == ScaleLayout::BLACKWELL_SWIZZLED_128x4) {
                        const int64_t off = swizzle_128x4_offset(row, g_idx, num_groups);
                        static_cast<uint8_t*>(d.scales_ptr)[off] = sc_u8;
                    } else {
                        static_cast<float*>(d.scales_ptr)[row * num_groups + g_idx] = sc_f32;
                    }
                }

                for (int cg = 0; cg < chunks_per_group; ++cg) {
                    const int c_out = int(g_idx) * chunks_per_group + cg;
                    const int base_col = c_out * chunk;
                    for (int j = tid; j < chunk; j += blockDim.x) {
                        double acc = 0.0;
                        for (int c_in = 0; c_in < chunks; ++c_in) {
                            const double v = fused_prologue(d, row, c_in * chunk + j);
                            const double sign = (__popc(c_out & c_in) & 1) ? -1.0 : 1.0;
                            acc += sign * v;
                        }
                        smem[j] = acc;
                    }
                    __syncthreads();
                    smem_fwht(smem, chunk);
                    for (int j = tid; j < chunk; j += blockDim.x) {
                        const double h = smem[j] * double(d.scale);
                        const __nv_fp8_e4m3 qv = (d.scale_mode == ScaleMode::UE8M0_POW2 && sc_u8 == 0)
                                                     ? __nv_fp8_e4m3(0.0f)
                                                     : __nv_fp8_e4m3(float(h / double(sc_f32)));
                        static_cast<__nv_fp8_e4m3*>(d.out_ptr)[o_base + base_col + j] = qv;
                    }
                    __syncthreads();
                }
            }
            continue;
        }

        for (int c_out = 0; c_out < chunks; ++c_out) {
            for (int j = tid; j < chunk; j += blockDim.x) {
                double acc = 0.0;
                for (int c_in = 0; c_in < chunks; ++c_in) {
                    const double v = fused_prologue(d, row, c_in * chunk + j);
                    const double sign = (__popc(c_out & c_in) & 1) ? -1.0 : 1.0;
                    acc += sign * v;
                }
                smem[j] = acc;
            }
            __syncthreads();
            smem_fwht(smem, chunk);
            const int base_col = c_out * chunk;

            if (d.quant_mode == QuantMode::NONE) {
                for (int j = tid; j < chunk; j += blockDim.x) {
                    store_elem(d.out_ptr, d.dtype, o_base + base_col + j, float(smem[j] * double(d.scale)));
                }
            } else if (d.quant_mode == QuantMode::FP8_E4M3) {
                const int gs = d.group_size;
                const int64_t num_groups = d.dim / gs;
                {
                    const int ng_chunk = chunk / gs;
                    for (int g = 0; g < ng_chunk; ++g) {
                        const int g_off = g * gs;
                        double p = 0.0;
                        for (int j = tid; j < gs; j += blockDim.x) {
                            p = fmax(p, fabs(smem[g_off + j] * double(d.scale)));
                        }
                        p = warp_max(p, 32);
                        if (lane == 0) warp_red[warp] = p;
                        __syncthreads();
                        double peak = 0.0;
                        for (int w = 0; w < 8; ++w) peak = fmax(peak, warp_red[w]);
                        float sc_f32 = 0.0f;
                        uint8_t sc_u8 = 0u;
                        if (d.scale_mode == ScaleMode::UE8M0_POW2) {
                            sc_u8 = ue8m0_fp8_ceil_f64(peak);
                            sc_f32 = sc_u8 ? __uint_as_float(uint32_t(sc_u8) << 23) : 0.0f;
                        } else {
                            sc_f32 = float(fmax(peak / 448.0, 1e-12));
                        }
                        const int64_t g_idx = (base_col + g_off) / gs;
                        if (tid == 0) {
                            if (d.scale_layout == ScaleLayout::BLACKWELL_SWIZZLED_128x4) {
                                static_cast<uint8_t*>(d.scales_ptr)[swizzle_128x4_offset(row, g_idx, num_groups)] = sc_u8;
                            } else {
                                static_cast<float*>(d.scales_ptr)[row * num_groups + g_idx] = sc_f32;
                            }
                        }
                        for (int j = tid; j < gs; j += blockDim.x) {
                            const double h = smem[g_off + j] * double(d.scale);
                            const __nv_fp8_e4m3 qv = (d.scale_mode == ScaleMode::UE8M0_POW2 && sc_u8 == 0)
                                                         ? __nv_fp8_e4m3(0.0f)
                                                         : __nv_fp8_e4m3(float(h / double(sc_f32)));
                            static_cast<__nv_fp8_e4m3*>(d.out_ptr)[o_base + base_col + g_off + j] = qv;
                        }
                        __syncthreads();
                    }
                }
            } else if (d.quant_mode == QuantMode::MXFP4) {
                const int64_t num_groups = d.dim / 32;
                for (int j = tid; j < chunk; j += blockDim.x) {
                    const double h = smem[j] * double(d.scale);
                    const double peak = warp_max(fabs(h), 32);
                    const uint8_t sc_u8 = (d.scale_mode == ScaleMode::UE8M0_POW2)
                                              ? ue8m0_mx_ocp_floor_f64(peak)
                                              : ue8m0_mx_cudnn_ceil_f64(peak);
                    const double s_f64 = sc_u8 ? double(__uint_as_float(uint32_t(sc_u8) << 23)) : 0.0;
                    const int q = (sc_u8 == 0) ? 0 : e2m1_sw(h / s_f64);
                    const int other = __shfl_xor_sync(0xffffffffu, q, 1);
                    const int col = base_col + j;
                    if ((j & 1) == 0) {
                        static_cast<uint8_t*>(d.out_ptr)[o_base + (col >> 1)] = uint8_t(q | (other << 4));
                    }
                    if (lane == 0) {
                        const int64_t g_idx = col >> 5;
                        const int64_t s_off = (d.scale_layout == ScaleLayout::BLACKWELL_SWIZZLED_128x4)
                                                  ? swizzle_128x4_offset(row, g_idx, num_groups)
                                                  : (row * num_groups + g_idx);
                        static_cast<uint8_t*>(d.scales_ptr)[s_off] = sc_u8;
                    }
                }
            } else if (d.quant_mode == QuantMode::NVFP4) {
                const int64_t num_groups = d.dim / 16;
                const double gs = fmax(double(d.global_scale), 1e-12);
                // Keep all 32 warp lanes active even when chunk == 16 so __shfl_xor_sync(0xffffffffu) is synccheck-clean.
                const int loop_end = (chunk + 31) & ~31;
                for (int j = tid; j < loop_end; j += blockDim.x) {
                    const bool valid = (j < chunk);
                    const double h = valid ? (smem[j] * double(d.scale)) : 0.0;
                    const double peak = warp_max(fabs(h), 16);
                    const __nv_fp8_e4m3 b6(float(fmax(peak / (6.0 * gs), 1e-6)));
                    const double eff6 = fmax(double(float(b6)) * gs, 1e-12);
                    int q = e2m1_sw(h / eff6);
                    __nv_fp8_e4m3 chosen_b = b6;
                    if (d.scale_mode == ScaleMode::NVFP4_FOUR_OVER_SIX_MAE ||
                        d.scale_mode == ScaleMode::NVFP4_FOUR_OVER_SIX_MSE) {
                        const __nv_fp8_e4m3 b4(float(fmax(peak / (4.0 * gs), 1e-6)));
                        const double eff4 = fmax(double(float(b4)) * gs, 1e-12);
                        const int q4 = e2m1_sw(h / eff4);
                        const double d6 = h - eff6 * e2m1_decode_f64(q);
                        const double d4 = h - eff4 * e2m1_decode_f64(q4);
                        const bool mse = (d.scale_mode == ScaleMode::NVFP4_FOUR_OVER_SIX_MSE);
                        const double err6 = warp_sum(mse ? d6 * d6 : fabs(d6), 16);
                        const double err4 = warp_sum(mse ? d4 * d4 : fabs(d4), 16);
                        if (err4 < err6) {
                            q = q4;
                            chosen_b = b4;
                        }
                    }
                    const int other = __shfl_xor_sync(0xffffffffu, q, 1);
                    const int col = base_col + j;
                    if (valid && (j & 1) == 0) {
                        static_cast<uint8_t*>(d.out_ptr)[o_base + (col >> 1)] = uint8_t(q | (other << 4));
                    }
                    if (valid && (j & 15) == 0) {
                        const int64_t g_idx = col >> 4;
                        const int64_t s_off = (d.scale_layout == ScaleLayout::BLACKWELL_SWIZZLED_128x4)
                                                  ? swizzle_128x4_offset(row, g_idx, num_groups)
                                                  : (row * num_groups + g_idx);
                        static_cast<__nv_fp8_e4m3*>(d.scales_ptr)[s_off] = chosen_b;
                    }
                }
            }
            __syncthreads();
        }
    }
}

// ============================================================================
// 5. RMSNorm + Block-Hadamard -> FP8 / MXFP4 / NVFP4 (all ScaleLayouts incl. 128x4)
// ============================================================================
__global__ void rmsnorm_quant_fallback_kernel(const __grid_constant__ RmsNormHadamardQuantDesc d) {
    const int tid = threadIdx.x;  // 0..127
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ double smem[128];
    __shared__ double warp_red[4];

    for (int64_t row = blockIdx.x; row < d.rows; row += gridDim.x) {
        const int64_t x_base = row * d.x_row_stride;
        const int64_t res_base = row * d.residual_row_stride;
        const int64_t res_out_base = row * d.residual_out_row_stride;
        const int64_t out_base = row * d.out_row_stride;

        double inv_rms = 1.0;
        if (d.norm_weight_ptr != nullptr) {
            double sq_sum = 0.0;
            for (int64_t j = tid; j < d.dim; j += 128) {
                double v = load_f64(d.x_ptr, d.dtype, x_base + j);
                if (d.residual_ptr != nullptr) {
                    v += load_f64(d.residual_ptr, d.dtype, res_base + j);
                    v = store_and_round_f64(d.residual_out_ptr, d.dtype, res_out_base + j, v);
                }
                sq_sum += v * v;
            }
            sq_sum = warp_sum(sq_sum, 32);
            if (lane == 0) warp_red[warp] = sq_sum;
            __syncthreads();
            const double total_sq = warp_red[0] + warp_red[1] + warp_red[2] + warp_red[3];
            inv_rms = rsqrt(total_sq / double(d.dim) + double(d.eps));
            __syncthreads();
        }

        const int b = d.hadamard_block_size;
        const double b_scale = (b > 0) ? (1.0 / sqrt(double(b))) : 1.0;
        uint32_t ue8m0_pack = 0u;
        const int64_t num_tiles = d.dim / 128;

        for (int64_t tile = 0; tile < num_tiles; ++tile) {
            const int64_t col = tile * 128 + tid;
            double h = 0.0;
            if (d.residual_ptr != nullptr) {
                if (d.norm_weight_ptr != nullptr) {
                    h = load_f64(d.residual_out_ptr, d.dtype, res_out_base + col);
                } else {
                    h = load_f64(d.x_ptr, d.dtype, x_base + col) +
                        load_f64(d.residual_ptr, d.dtype, res_base + col);
                    h = store_and_round_f64(d.residual_out_ptr, d.dtype, res_out_base + col, h);
                }
            } else {
                h = load_f64(d.x_ptr, d.dtype, x_base + col);
            }
            if (d.norm_weight_ptr != nullptr) {
                h *= inv_rms * load_f64(d.norm_weight_ptr, d.norm_weight_dtype, col);
            }
            if (d.signs_ptr != nullptr) {
                h *= double(d.signs_ptr[col]);
            }

            smem[tid] = h;
            __syncthreads();

            if (b > 0) {
                for (int s = 1; s < b; s <<= 1) {
                    const double a = smem[tid];
                    const double peer = smem[tid ^ s];
                    const double res = (tid & s) ? (peer - a) : (a + peer);
                    __syncthreads();
                    smem[tid] = res;
                    __syncthreads();
                }
                h = smem[tid] * b_scale;
                smem[tid] = h;
                __syncthreads();
            }

            if (d.quant_mode == QuantMode::FP8_E4M3) {
                const int gsz = d.group_size;
                double peak = fabs(h);
                if (gsz == 128) {
                    peak = warp_max(peak, 32);
                    if (lane == 0) warp_red[warp] = peak;
                    __syncthreads();
                    peak = fmax(fmax(warp_red[0], warp_red[1]), fmax(warp_red[2], warp_red[3]));
                } else if (gsz == 64) {
                    peak = warp_max(peak, 32);
                    if (lane == 0) warp_red[warp] = peak;
                    __syncthreads();
                    const int half = warp >> 1;
                    peak = fmax(warp_red[half * 2], warp_red[half * 2 + 1]);
                } else {
                    peak = warp_max(peak, gsz);
                }

                const int64_t g_idx = col / gsz;
                const int64_t num_groups = d.dim / gsz;
                float sc_f32 = 0.0f;
                uint8_t sc_u8 = 0u;
                __nv_fp8_e4m3 q_val;
                if (d.scale_mode == ScaleMode::UE8M0_POW2) {
                    sc_u8 = ue8m0_fp8_ceil_f64(peak);
                    sc_f32 = sc_u8 ? __uint_as_float(uint32_t(sc_u8) << 23) : 0.0f;
                    q_val = (sc_u8 == 0) ? __nv_fp8_e4m3(0.0f) : __nv_fp8_e4m3(float(h / double(sc_f32)));
                } else {
                    sc_f32 = float(fmax(peak / 448.0, 1e-12));
                    q_val = __nv_fp8_e4m3(float(h / double(sc_f32)));
                }
                static_cast<__nv_fp8_e4m3*>(d.out_ptr)[out_base + col] = q_val;

                if (d.scale_layout == ScaleLayout::ROW_MAJOR) {
                    if ((col & (gsz - 1)) == 0) {
                        static_cast<float*>(d.scales_ptr)[row * d.scale_stride + g_idx] = sc_f32;
                    }
                } else if (d.scale_layout == ScaleLayout::DEEPGEMM_MN_MAJOR) {
                    if ((col & (gsz - 1)) == 0) {
                        static_cast<float*>(d.scales_ptr)[g_idx * d.scale_stride + row] = sc_f32;
                    }
                } else if (d.scale_layout == ScaleLayout::DEEPGEMM_UE8M0_PACKED) {
                    if (tid == 0) {
                        const int slot = int(tile & 3);
                        if (slot == 0) ue8m0_pack = 0u;
                        ue8m0_pack |= (uint32_t(sc_u8) << (8 * slot));
                        if (slot == 3 || tile + 1 == num_tiles) {
                            const int64_t pack_idx = tile >> 2;
                            static_cast<int32_t*>(d.scales_ptr)[pack_idx * d.scale_stride + row] =
                                int32_t(ue8m0_pack);
                        }
                    }
                } else if (d.scale_layout == ScaleLayout::BLACKWELL_SWIZZLED_128x4) {
                    if ((col & (gsz - 1)) == 0) {
                        static_cast<uint8_t*>(d.scales_ptr)[swizzle_128x4_offset(row, g_idx, num_groups)] = sc_u8;
                    }
                }
            } else if (d.quant_mode == QuantMode::MXFP4) {
                const double peak = warp_max(fabs(h), 32);
                const uint8_t sc_u8 = (d.scale_mode == ScaleMode::UE8M0_POW2)
                                          ? ue8m0_mx_ocp_floor_f64(peak)
                                          : ue8m0_mx_cudnn_ceil_f64(peak);
                const double s_f64 = sc_u8 ? double(__uint_as_float(uint32_t(sc_u8) << 23)) : 0.0;
                const int q = (sc_u8 == 0) ? 0 : e2m1_sw(h / s_f64);
                const int other = __shfl_xor_sync(0xffffffffu, q, 1);
                if ((tid & 1) == 0) {
                    static_cast<uint8_t*>(d.out_ptr)[out_base + (col >> 1)] = uint8_t(q | (other << 4));
                }
                if (lane == 0) {
                    const int64_t g_idx = col >> 5;
                    const int64_t num_groups = d.dim >> 5;
                    const int64_t s_off = (d.scale_layout == ScaleLayout::BLACKWELL_SWIZZLED_128x4)
                                              ? swizzle_128x4_offset(row, g_idx, num_groups)
                                              : (row * d.scale_stride + g_idx);
                    static_cast<uint8_t*>(d.scales_ptr)[s_off] = sc_u8;
                }
            } else if (d.quant_mode == QuantMode::NVFP4) {
                const double peak = warp_max(fabs(h), 16);
                const double gs = fmax(double(d.global_scale), 1e-12);
                const __nv_fp8_e4m3 b6(float(fmax(peak / (6.0 * gs), 1e-6)));
                const double eff6 = fmax(double(float(b6)) * gs, 1e-12);
                int q = e2m1_sw(h / eff6);
                __nv_fp8_e4m3 chosen_b = b6;

                if (d.scale_mode == ScaleMode::NVFP4_FOUR_OVER_SIX_MAE ||
                    d.scale_mode == ScaleMode::NVFP4_FOUR_OVER_SIX_MSE) {
                    const __nv_fp8_e4m3 b4(float(fmax(peak / (4.0 * gs), 1e-6)));
                    const double eff4 = fmax(double(float(b4)) * gs, 1e-12);
                    const int q4 = e2m1_sw(h / eff4);
                    const double d6 = h - eff6 * e2m1_decode_f64(q);
                    const double d4 = h - eff4 * e2m1_decode_f64(q4);
                    const bool mse = (d.scale_mode == ScaleMode::NVFP4_FOUR_OVER_SIX_MSE);
                    const double err6 = warp_sum(mse ? d6 * d6 : fabs(d6), 16);
                    const double err4 = warp_sum(mse ? d4 * d4 : fabs(d4), 16);
                    if (err4 < err6) {
                        q = q4;
                        chosen_b = b4;
                    }
                }
                const int other = __shfl_xor_sync(0xffffffffu, q, 1);
                if ((tid & 1) == 0) {
                    static_cast<uint8_t*>(d.out_ptr)[out_base + (col >> 1)] = uint8_t(q | (other << 4));
                }
                if ((tid & 15) == 0) {
                    const int64_t g_idx = col >> 4;
                    const int64_t num_groups = d.dim >> 4;
                    const int64_t s_off = (d.scale_layout == ScaleLayout::BLACKWELL_SWIZZLED_128x4)
                                              ? swizzle_128x4_offset(row, g_idx, num_groups)
                                              : (row * d.scale_stride + g_idx);
                    static_cast<__nv_fp8_e4m3*>(d.scales_ptr)[s_off] = chosen_b;
                }
            }
            __syncthreads();
        }
    }
}

// Factorized in-place Pass 1: apply H_chunk in-place on each contiguous chunk (scale = s1).
__global__ void pow2_inplace_pass1_kernel(const __grid_constant__ HadamardPow2Desc d, int chunk, float s1) {
    extern __shared__ __align__(8) unsigned char smem_raw[];
    float* smem = reinterpret_cast<float*>(smem_raw);
    const int chunks = int(d.padded_dim) / chunk;
    const int64_t total_chunks = d.rows * chunks;
    for (int64_t idx = blockIdx.x; idx < total_chunks; idx += gridDim.x) {
        const int64_t row = idx / chunks;
        const int c = int(idx % chunks);
        const int64_t base = row * d.out_row_stride + int64_t(c) * chunk;
        for (int j = threadIdx.x; j < chunk; j += blockDim.x) {
            smem[j] = load_f32(d.out_ptr, d.dtype, base + j);
        }
        __syncthreads();
        smem_fwht(smem, chunk);
        for (int j = threadIdx.x; j < chunk; j += blockDim.x) {
            store_elem(d.out_ptr, d.dtype, base + j, smem[j] * s1);
        }
        __syncthreads();
    }
}

// Factorized in-place Pass 2: apply H_chunks across chunks at each column j (chunks <= 16).
__global__ void pow2_inplace_pass2_kernel(const __grid_constant__ HadamardPow2Desc d, int chunk, float s2) {
    const int chunks = int(d.padded_dim) / chunk;
    const int64_t total_cols = d.rows * chunk;
    for (int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total_cols;
         idx += int64_t(gridDim.x) * blockDim.x) {
        const int64_t row = idx / chunk;
        const int col = int(idx % chunk);
        const int64_t row_base = row * d.out_row_stride + col;
        float v[16];
        for (int c = 0; c < chunks; ++c) {
            v[c] = load_f32(d.out_ptr, d.dtype, row_base + int64_t(c) * chunk);
        }
        for (int step = 1; step < chunks; step <<= 1) {
            for (int i = 0; i < chunks; i += (step << 1)) {
                for (int k = 0; k < step; ++k) {
                    const float a = v[i + k], b = v[i + k + step];
                    v[i + k] = a + b;
                    v[i + k + step] = a - b;
                }
            }
        }
        for (int c = 0; c < chunks; ++c) {
            store_elem(d.out_ptr, d.dtype, row_base + int64_t(c) * chunk, v[c] * s2);
        }
    }
}

// Kronecker in-place Pass 1: apply H_{inner} in-place per chunk (inner <= 8192).
__global__ void kron_inplace_pass1_kernel(const __grid_constant__ HadamardKronDesc d, float s1) {
    extern __shared__ __align__(8) unsigned char smem_raw[];
    float* smem = reinterpret_cast<float*>(smem_raw);
    const int inner = d.inner_pow2;
    const int64_t total_chunks = d.rows * d.q;
    for (int64_t idx = blockIdx.x; idx < total_chunks; idx += gridDim.x) {
        const int64_t row = idx / d.q;
        const int c = int(idx % d.q);
        const int64_t base = row * d.out_row_stride + int64_t(c) * inner;
        for (int j = threadIdx.x; j < inner; j += blockDim.x) {
            smem[j] = load_f32(d.out_ptr, d.dtype, base + j);
        }
        __syncthreads();
        smem_fwht(smem, inner);
        for (int j = threadIdx.x; j < inner; j += blockDim.x) {
            store_elem(d.out_ptr, d.dtype, base + j, smem[j] * s1);
        }
        __syncthreads();
    }
}

// Kronecker in-place Pass 2: apply H_q (or H_q^T) across q chunks per column j (q <= 256).
__global__ void kron_inplace_pass2_kernel(const __grid_constant__ HadamardKronDesc d, float s2) {
    extern __shared__ __align__(8) unsigned char smem_raw[];
    double* smem = reinterpret_cast<double*>(smem_raw);  // q doubles per block (1 column per block)
    const int q = d.q;
    const int inner = d.inner_pow2;
    const int64_t total_cols = d.rows * inner;
    for (int64_t idx = blockIdx.x; idx < total_cols; idx += gridDim.x) {
        const int64_t row = idx / inner;
        const int col = int(idx % inner);
        const int64_t row_base = row * d.out_row_stride + col;
        for (int c = threadIdx.x; c < q; c += blockDim.x) {
            smem[c] = load_f64(d.out_ptr, d.dtype, row_base + int64_t(c) * inner);
        }
        __syncthreads();
        for (int c_out = threadIdx.x; c_out < q; c_out += blockDim.x) {
            double acc = 0.0;
            for (int c_in = 0; c_in < q; ++c_in) {
                const double h = double(
                    d.hq_f32_ptr[d.transpose ? (c_in * q + c_out) : (c_out * q + c_in)]
                );
                acc += h * smem[c_in];
            }
            store_elem(d.out_ptr, d.dtype, row_base + int64_t(c_out) * inner, float(acc * double(s2)));
        }
        __syncthreads();
    }
}

cudaError_t launch_pow2(const HadamardPow2Desc& d, cudaStream_t stream) {
    if (!is_pow2(d.padded_dim) || d.padded_dim > 65536 || d.dim > d.padded_dim || d.dim < 1)
        return cudaErrorInvalidValue;
    if (d.rows <= 0) return cudaSuccess;
    if (d.in_place && d.padded_dim > kMaxChunkF32) {
        if (d.dim != d.padded_dim) return cudaErrorNotSupported;
        const int chunk = 4096;  // 16 KiB SMEM, chunks in {4, 8, 16}
        const float s1 = 1.0f / sqrtf(float(chunk));
        const float s2 = d.scale * sqrtf(float(chunk));
        const int chunks = int(d.padded_dim) / chunk;
        pow2_inplace_pass1_kernel<<<grid_for(d.rows * chunks), kThreads, size_t(chunk) * sizeof(float), stream>>>(
            d, chunk, s1);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        const int64_t cols = d.rows * chunk;
        const int g2 = int(std::min<int64_t>((cols + kThreads - 1) / kThreads, int64_t(65535)));
        pow2_inplace_pass2_kernel<<<g2, kThreads, 0, stream>>>(d, chunk, s2);
        return cudaGetLastError();
    }
    const size_t smem = size_t(d.padded_dim <= kMaxChunkF32 ? d.padded_dim : kMaxChunkF32) * sizeof(float);
    pow2_fallback_kernel<<<grid_for(d.rows), kThreads, smem, stream>>>(d);
    return cudaGetLastError();
}

cudaError_t launch_kron(const HadamardKronDesc& d, cudaStream_t stream) {
    if (!is_pow2(d.inner_pow2) || d.q < 1 || int64_t(d.q) * d.inner_pow2 != d.padded_dim ||
        d.dim < 1 || d.dim > d.padded_dim || !d.hq_f32_ptr)
        return cudaErrorInvalidValue;
    if (d.rows <= 0) return cudaSuccess;
    if (d.in_place) {
        if (d.dim != d.padded_dim || d.inner_pow2 > kMaxChunkF32 || d.q > 256) return cudaErrorNotSupported;
        const float s1 = 1.0f / sqrtf(float(d.inner_pow2));
        const float s2 = d.scale * sqrtf(float(d.inner_pow2));
        kron_inplace_pass1_kernel<<<grid_for(d.rows * d.q), kThreads, size_t(d.inner_pow2) * sizeof(float), stream>>>(
            d, s1);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        kron_inplace_pass2_kernel<<<grid_for(d.rows * d.inner_pow2), std::min<int>(d.q, kThreads), size_t(d.q) * sizeof(double), stream>>>(
            d, s2);
        return cudaGetLastError();
    }
    const size_t smem = size_t(d.inner_pow2 <= kMaxChunkF32 ? d.inner_pow2 : kMaxChunkF32) * sizeof(float);
    kron_fallback_kernel<<<grid_for(d.rows), kThreads, smem, stream>>>(d);
    return cudaGetLastError();
}

cudaError_t launch_block(const BlockHadamardDesc& d, cudaStream_t stream) {
    if (d.block_size < 1 || d.dim < 1 || d.dim % d.block_size != 0) return cudaErrorInvalidValue;
    if (!d.mat_f32_ptr && !is_pow2(d.block_size)) return cudaErrorInvalidValue;
    if (d.num_blocks <= 0) return cudaSuccess;
    if (d.block_size > kMaxChunkF32) return cudaErrorNotSupported;
    const size_t smem = size_t(d.block_size) * sizeof(float);
    block_fallback_kernel<<<grid_for(d.num_blocks), kThreads, smem, stream>>>(d);
    return cudaGetLastError();
}

cudaError_t launch_fused(const FusedHadamardDesc& d, cudaStream_t stream) {
    if (!is_pow2(d.dim) || d.rows < 0 || (d.rows && (!d.x_ptr || !d.out_ptr)) ||
        d.x_row_stride < 0 || (d.gate_ptr && d.gate_row_stride < 0) || d.dim > 65536)
        return cudaErrorInvalidValue;
    if (d.rows == 0) return cudaSuccess;
    if (d.quant_mode != QuantMode::NONE) {
        if (d.group_size < 1 || d.dim % d.group_size != 0 || !d.scales_ptr) return cudaErrorInvalidValue;
        if (d.quant_mode == QuantMode::MXFP4 && d.group_size != 32) return cudaErrorInvalidValue;
        if (d.quant_mode == QuantMode::NVFP4 && d.group_size != 16) return cudaErrorInvalidValue;
        if (d.scale_layout == ScaleLayout::BLACKWELL_SWIZZLED_128x4 &&
            d.quant_mode == QuantMode::FP8_E4M3 && d.scale_mode != ScaleMode::UE8M0_POW2)
            return cudaErrorInvalidValue;
    }
    const size_t smem = size_t(d.dim <= kMaxChunkF64 ? d.dim : kMaxChunkF64) * sizeof(double);
    fused_fallback_kernel<<<grid_for(d.rows), kThreads, smem, stream>>>(d);
    return cudaGetLastError();
}

cudaError_t launch_rmsnorm_quant(const RmsNormHadamardQuantDesc& d, cudaStream_t stream) {
    if (d.rows < 0 || d.dim < 128 || (d.dim % 128) != 0) return cudaErrorInvalidValue;
    if (d.rows == 0) return cudaSuccess;
    if (!d.x_ptr || !d.out_ptr || !d.scales_ptr) return cudaErrorInvalidValue;
    if (d.residual_ptr && !d.residual_out_ptr) return cudaErrorInvalidValue;
    if (d.hadamard_block_size != 0 && d.hadamard_block_size != 16 &&
        d.hadamard_block_size != 32 && d.hadamard_block_size != 64 &&
        d.hadamard_block_size != 128)
        return cudaErrorInvalidValue;

    if (d.quant_mode == QuantMode::FP8_E4M3) {
        if (d.group_size != 32 && d.group_size != 64 && d.group_size != 128)
            return cudaErrorInvalidValue;
        if (d.scale_layout == ScaleLayout::DEEPGEMM_UE8M0_PACKED &&
            (d.group_size != 128 || d.scale_mode != ScaleMode::UE8M0_POW2))
            return cudaErrorInvalidValue;
        if (d.scale_layout == ScaleLayout::BLACKWELL_SWIZZLED_128x4 &&
            d.scale_mode != ScaleMode::UE8M0_POW2)
            return cudaErrorInvalidValue;
    } else if (d.quant_mode == QuantMode::MXFP4) {
        if (d.group_size != 32 ||
            (d.scale_layout != ScaleLayout::ROW_MAJOR &&
             d.scale_layout != ScaleLayout::BLACKWELL_SWIZZLED_128x4))
            return cudaErrorInvalidValue;
    } else if (d.quant_mode == QuantMode::NVFP4) {
        if (d.group_size != 16 ||
            (d.scale_layout != ScaleLayout::ROW_MAJOR &&
             d.scale_layout != ScaleLayout::BLACKWELL_SWIZZLED_128x4))
            return cudaErrorInvalidValue;
    } else {
        return cudaErrorInvalidValue;
    }

    rmsnorm_quant_fallback_kernel<<<grid_for(d.rows), 128, 0, stream>>>(d);
    return cudaGetLastError();
}

}  // namespace

cudaError_t launch_rope_hadamard_common(const RopeHadamardDesc& d, cudaStream_t stream);
cudaError_t launch_moe_fused_common(const MoeFusedHadamardDesc& d, cudaStream_t stream);

}  // namespace fhad::common

namespace fhad::backends {

const ArchBackend& get_common_backend() {
    static const ArchBackend kBackend{
        "common",
        &fhad::common::launch_pow2,
        &fhad::common::launch_kron,
        &fhad::common::launch_block,
        &fhad::common::launch_fused,
        &fhad::common::launch_rmsnorm_quant,
        &fhad::common::launch_rope_hadamard_common,
        &fhad::common::launch_moe_fused_common,
    };
    return kBackend;
}

}  // namespace fhad::backends
