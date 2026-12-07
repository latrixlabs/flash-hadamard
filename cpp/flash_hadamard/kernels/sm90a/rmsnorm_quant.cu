// Reference Hopper baseline for Residual-Add + RMSNorm -> Optional Block Sylvester Hadamard
// -> Grouped FP8 E4M3FN (DeepGEMM SM90/SM100 layouts) / MXFP4 (cuDNN & OCP v1.1) / NVFP4 (global scale & 4/6).
#include "flash_hadamard/api.h"
#include "group_quant.cuh"
#include "deepgemm_packets.cuh"
#include "block_fp4.cuh"
#include "launch_utils.cuh"

#include <cmath>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace fhad {
namespace {
using namespace sm90a;

__device__ __forceinline__ double load_elem_f64(const void* ptr, DType dt, int64_t idx) {
    switch (dt) {
        case DType::FP32: return double(static_cast<const float*>(ptr)[idx]);
        case DType::FP16: return double(__half2float(static_cast<const __half*>(ptr)[idx]));
        case DType::BF16: return double(__bfloat162float(static_cast<const __nv_bfloat16*>(ptr)[idx]));
    }
    return 0.0;
}

__device__ __forceinline__ double store_and_round_elem_f64(void* ptr, DType dt, int64_t idx, double v) {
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

__device__ __forceinline__ double e2m1_decode(int nib) {
    // Two times each decoded magnitude fits in a nibble. Avoid a
    // dynamically indexed local-memory table in the generic fallback.
    double m = .5 * double((0xc8643210u >> (4*(nib&7))) & 15u);
    return (nib & 8) ? -m : m;
}

// Exact UE8M0 biased exponent for DeepSeek-V3 FP8: s = 2^ceil(log2(peak / 448)).
// 448 = 0.875 * 2^9, so peak = frac * 2^e (frac in [0.5, 1)) gives ceil(log2(peak/448)) = e - 9 + (frac > 0.875).
__device__ __forceinline__ uint8_t ue8m0_fp8_exp(double peak) {
    if (peak == 0.0) return 0;
    int e = 0;
    double frac = frexp(peak, &e);
    int exp_val = e - 9 + (frac > 0.875 ? 1 : 0);
    return uint8_t(127 + max(-126, min(127, exp_val)));
}

// Exact OCP MX v1.1 default (delta=0): s = 2^(floor(log2(peak)) - 2).
__device__ __forceinline__ uint8_t ue8m0_mx_ocp_floor_exp(double peak) {
    if (peak == 0.0) return 0;
    int e = 0;
    (void)frexp(peak, &e);
    int exp_val = (e - 1) - 2;
    return uint8_t(127 + max(-126, min(127, exp_val)));
}

__device__ __forceinline__ double subgroup_sum(double v, int width) {
    for (int step = width / 2; step > 0; step >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, step);
    }
    return v;
}

__global__ void rmsnorm_hadamard_quant_ref_kernel(const __grid_constant__ RmsNormHadamardQuantDesc d) {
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

        // Pass 1: compute row inv_rms if RMSNorm is enabled (and preserve unrotated residual_out).
        double inv_rms = 1.0;
        if (d.norm_weight_ptr != nullptr) {
            double sq_sum = 0.0;
            for (int64_t j = tid; j < d.dim; j += 128) {
                double v = load_elem_f64(d.x_ptr, d.dtype, x_base + j);
                if (d.residual_ptr != nullptr) {
                    v += load_elem_f64(d.residual_ptr, d.dtype, res_base + j);
                    v = store_and_round_elem_f64(d.residual_out_ptr, d.dtype, res_out_base + j, v);
                }
                sq_sum += v * v;
            }
            sq_sum = subgroup_sum(sq_sum, 32);
            if (lane == 0) warp_red[warp] = sq_sum;
            __syncthreads();
            double total_sq = warp_red[0] + warp_red[1] + warp_red[2] + warp_red[3];
            inv_rms = rsqrt(total_sq / double(d.dim) + double(d.eps));
            __syncthreads();
        }

        const int b = d.hadamard_block_size;
        const double b_scale = (b > 0) ? (1.0 / sqrt(double(b))) : 1.0;
        uint32_t ue8m0_pack = 0u;

        // Pass 2: process 128-element tiles along dim.
        const int64_t num_tiles = d.dim / 128;
        for (int64_t tile = 0; tile < num_tiles; ++tile) {
            const int64_t col = tile * 128 + tid;
            double h = 0.0;
            if (d.residual_ptr != nullptr) {
                if (d.norm_weight_ptr != nullptr) {
                    // Reload exact unrotated residual_out or re-add cleanly (residual_out may alias residual_ptr).
                    h = load_elem_f64(d.residual_out_ptr, d.dtype, res_out_base + col);
                } else {
                    h = load_elem_f64(d.x_ptr, d.dtype, x_base + col) +
                        load_elem_f64(d.residual_ptr, d.dtype, res_base + col);
                    h = store_and_round_elem_f64(d.residual_out_ptr, d.dtype, res_out_base + col, h);
                }
            } else {
                h = load_elem_f64(d.x_ptr, d.dtype, x_base + col);
            }
            if (d.norm_weight_ptr != nullptr) {
                h *= inv_rms * load_elem_f64(d.norm_weight_ptr, d.norm_weight_dtype, col);
            }
            if (d.signs_ptr != nullptr) {
                h *= double(d.signs_ptr[col]);
            }

            smem[tid] = h;
            __syncthreads();

            // Block Sylvester WHT (b in {16, 32, 64, 128}, divides 128).
            if (b > 0) {
                for (int s = 1; s < b; s <<= 1) {
                    double a = smem[tid];
                    double peer = smem[tid ^ s];
                    double res = (tid & s) ? (peer - a) : (a + peer);
                    __syncthreads();
                    smem[tid] = res;
                    __syncthreads();
                }
                h = smem[tid] * b_scale;
                smem[tid] = h;
                __syncthreads();
            } else {
                h = smem[tid];
            }

            if (d.quant_mode == QuantMode::FP8_E4M3) {
                // Supported grouped FP8 sizes dividing 128 (128, 64, 32).
                const int gsz = d.group_size;
                double peak = fabs(h);
                if (gsz == 128) {
                    peak = subgroup_max(peak, 32);
                    if (lane == 0) warp_red[warp] = peak;
                    __syncthreads();
                    peak = fmax(fmax(warp_red[0], warp_red[1]), fmax(warp_red[2], warp_red[3]));
                } else if (gsz == 64) {
                    peak = subgroup_max(peak, 32);
                    if (lane == 0) warp_red[warp] = peak;
                    __syncthreads();
                    int half = warp >> 1;
                    peak = fmax(warp_red[half * 2], warp_red[half * 2 + 1]);
                } else {
                    peak = subgroup_max(peak, gsz);
                }

                const int64_t g_idx = col / gsz;
                float sc_f32 = 0.0f;
                uint8_t sc_u8 = 0;
                __nv_fp8_e4m3 q_val;
                if (d.scale_mode == ScaleMode::UE8M0_POW2) {
                    sc_u8 = ue8m0_fp8_exp(peak);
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
                    // Pack 4 consecutive group_size=128 UE8M0 bytes per int32, low K in low byte.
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
                }
            } else if (d.quant_mode == QuantMode::MXFP4) {
                // group_size == 32: one warp per group.
                double peak = subgroup_max(fabs(h), 32);
                uint8_t sc_u8 = (d.scale_mode == ScaleMode::UE8M0_POW2)
                                    ? ue8m0_mx_ocp_floor_exp(peak)
                                    : GroupCodec<QuantMode::MXFP4>::scale(peak);
                int q = GroupCodec<QuantMode::MXFP4>::encode(h, sc_u8);
                int other = __shfl_xor_sync(0xffffffff, q, 1);
                if ((tid & 1) == 0) {
                    static_cast<uint8_t*>(d.out_ptr)[out_base + (col >> 1)] = uint8_t(q | (other << 4));
                }
                if (lane == 0) {
                    const int64_t g_idx = col >> 5;
                    static_cast<uint8_t*>(d.scales_ptr)[row * d.scale_stride + g_idx] = sc_u8;
                }
            } else if (d.quant_mode == QuantMode::NVFP4) {
                // group_size == 16: one half-warp per group.
                double peak = subgroup_max(fabs(h), 16);
                double gs = fmax(double(d.global_scale), 1e-12);
                __nv_fp8_e4m3 b6(float(fmax(peak / (6.0 * gs), 1e-6)));
                double eff6 = fmax(double(float(b6)) * gs, 1e-12);
                int q = e2m1(h / eff6);
                __nv_fp8_e4m3 chosen_b = b6;

                if (d.scale_mode == ScaleMode::NVFP4_FOUR_OVER_SIX_MAE ||
                    d.scale_mode == ScaleMode::NVFP4_FOUR_OVER_SIX_MSE) {
                    __nv_fp8_e4m3 b4(float(fmax(peak / (4.0 * gs), 1e-6)));
                    double eff4 = fmax(double(float(b4)) * gs, 1e-12);
                    int q4 = e2m1(h / eff4);
                    double d6 = h - eff6 * e2m1_decode(q);
                    double d4 = h - eff4 * e2m1_decode(q4);
                    bool use_mse = (d.scale_mode == ScaleMode::NVFP4_FOUR_OVER_SIX_MSE);
                    double err6 = subgroup_sum(use_mse ? (d6 * d6) : fabs(d6), 16);
                    double err4 = subgroup_sum(use_mse ? (d4 * d4) : fabs(d4), 16);
                    if (err4 < err6) {
                        q = q4;
                        chosen_b = b4;
                    }
                }
                int other = __shfl_xor_sync(0xffffffff, q, 1);
                if ((tid & 1) == 0) {
                    static_cast<uint8_t*>(d.out_ptr)[out_base + (col >> 1)] = uint8_t(q | (other << 4));
                }
                if ((tid & 15) == 0) {
                    const int64_t g_idx = col >> 4;
                    static_cast<__nv_fp8_e4m3*>(d.scales_ptr)[row * d.scale_stride + g_idx] = chosen_b;
                }
            }
            __syncthreads();
        }
    }
}

}  // namespace

namespace sm90a_backend {

cudaError_t launch_rmsnorm_hadamard_quant(const RmsNormHadamardQuantDesc& d, cudaStream_t stream) {
    if (d.scale_layout == ScaleLayout::BLACKWELL_SWIZZLED_128x4) {
        return cudaErrorNotSupported;
    }
    if (d.rows < 0 || d.dim < 128 || (d.dim % 128) != 0) return cudaErrorInvalidValue;
    if (d.rows == 0) return cudaSuccess;
    if (!d.x_ptr || !d.out_ptr || !d.scales_ptr) return cudaErrorInvalidValue;
    if (d.residual_ptr && !d.residual_out_ptr) return cudaErrorInvalidValue;
    if (d.hadamard_block_size != 0 && d.hadamard_block_size != 16 &&
        d.hadamard_block_size != 32 && d.hadamard_block_size != 64 &&
        d.hadamard_block_size != 128) {
        return cudaErrorInvalidValue;
    }
    if (d.quant_mode == QuantMode::FP8_E4M3) {
        if (d.group_size != 32 && d.group_size != 64 && d.group_size != 128) {
            return cudaErrorInvalidValue;
        }
        if (d.scale_layout == ScaleLayout::DEEPGEMM_UE8M0_PACKED &&
            (d.group_size != 128 || d.scale_mode != ScaleMode::UE8M0_POW2)) {
            return cudaErrorInvalidValue;
        }
    } else if (d.quant_mode == QuantMode::MXFP4) {
        if (d.group_size != 32 || d.scale_layout != ScaleLayout::ROW_MAJOR) {
            return cudaErrorInvalidValue;
        }
    } else if (d.quant_mode == QuantMode::NVFP4) {
        if (d.group_size != 16 || d.scale_layout != ScaleLayout::ROW_MAJOR) {
            return cudaErrorInvalidValue;
        }
    } else {
        return cudaErrorInvalidValue;
    }

    if ((d.dtype==DType::BF16 && sm90a::deepgemm::try_launch<__nv_bfloat16>(d,stream)) ||
        (d.dtype==DType::FP16 && sm90a::deepgemm::try_launch<__half>(d,stream)))
        return cudaGetLastError();
    if ((d.dtype==DType::BF16 && sm90a::block_fp4::try_launch<__nv_bfloat16>(d,stream)) ||
        (d.dtype==DType::FP16 && sm90a::block_fp4::try_launch<__half>(d,stream)))
        return cudaGetLastError();
    int grid = sm90a::grid_size(d.rows);
    rmsnorm_hadamard_quant_ref_kernel<<<grid, 128, 0, stream>>>(d);
    return cudaGetLastError();
}

}  // namespace sm90a_backend

}  // namespace fhad
