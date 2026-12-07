// Blackwell Consumer (sm_120a / RTX 5090) pow2 Sylvester & block-diagonal backend.
// Strictly cluster-free (cluster=1) and <=99 KiB SMEM/CTA.
#include "backend_registry.h"
#include "sm120a/mma_primitives.cuh"
#include "sm120a/pow2_sector.cuh"
#include "sm120a/pow2_rank8192.cuh"
#include "sm120a/pow2_float.cuh"
#include "sm120a/pow2_decode_grid.cuh"
#include "sm120a/pow2_carry64k.cuh"
#include "sm120a/block_dense.cuh"

namespace fhad::sm120a {
namespace {

// Zero-SMEM, zero-shuffle Tensor Core warp kernel for half/bf16 pow2 dim in {16, 32, 64, 128, 256}
// and block-diagonal Sylvester block_size in {16, 32, 64, 128, 256}.
// Processes 2x 256-element warp tiles per warp (ILP=2) to cut SIMT ALU power on sm_120a/sm_121a.
template <class T, int Dim>
__global__ __launch_bounds__(256) void sm120_warp_mma_small_kernel(
    const uint4* __restrict__ x,
    uint4* __restrict__ out,
    int64_t num_vecs,
    float scale
) {
    constexpr int kLanesPerVec = Dim / 8;            // 2..32
    constexpr int kVecsPerWarp = 32 / kLanesPerVec;  // 16..1
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint2 h0_ps = sylvester_mma_ps<T, Dim, true>(lane);
    const uint2 h1_ps = sylvester_mma_ps<T, Dim, false>(lane);
    const float mma_scale = scale * 4.0f;

    const int64_t base_tile = int64_t(blockIdx.x) * 16 + warp * 2;
    const int64_t total_tiles = (num_vecs + kVecsPerWarp - 1) / kVecsPerWarp;
    const int64_t full_tiles = num_vecs / kVecsPerWarp;

    if (base_tile + 1 < full_tiles) {
        const int64_t o0 = base_tile * 32 + lane;
        const int64_t o1 = o0 + 32;
        const uint4 r0 = x[o0];
        const uint4 r1 = x[o1];
        float4 a0, b0, a1, b1;
        mma_hN_from_raw<T>(r0, h0_ps, h1_ps, a0, b0);
        mma_hN_from_raw<T>(r1, h0_ps, h1_ps, a1, b1);
        out[o0] = pack_ab_scaled<T>(a0, b0, mma_scale);
        out[o1] = pack_ab_scaled<T>(a1, b1, mma_scale);
    } else {
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int64_t tile = base_tile + t;
            if (tile >= total_tiles) break;
            const int sub = lane / kLanesPerVec;
            const int64_t vec_idx = tile * kVecsPerWarp + sub;
            const bool valid = (vec_idx < num_vecs);
            const int64_t off = tile * 32 + lane;
            const uint4 raw = valid ? x[off] : make_uint4(0u, 0u, 0u, 0u);
            float4 a, b;
            mma_hN_from_raw<T>(raw, h0_ps, h1_ps, a, b);
            if (valid) out[off] = pack_ab_scaled<T>(a, b, mma_scale);
        }
    }
}

// Zero-SMEM, zero-barrier, 100% Tensor Core warp kernel for half/bf16 dim in {512, 1024, 2048}.
// Each warp owns 1 complete row (P = Dim/256 contiguous uint4s per lane -> 512B coalesced I/O).
template <class T, int Dim, int Warps = 8>
__global__ __launch_bounds__(32 * Warps) void sm120_warp_mma_row_kernel(
    const uint4* __restrict__ x,
    uint4* __restrict__ out,
    int64_t rows,
    float scale
) {
    static_assert(Dim == 512 || Dim == 1024 || Dim == 2048);
    constexpr int P = Dim / 256;   // 2, 4, or 8
    constexpr int kU4 = Dim / 8;   // 64, 128, or 256
    const int warp = (Warps == 1) ? 0 : (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int64_t row = int64_t(blockIdx.x) * Warps + warp;
    if (row >= rows) return;

    const uint2 h0_ps = sylvester_mma_ps<T, 256, true>(lane);
    const uint2 h1_ps = sylvester_mma_ps<T, 256, false>(lane);
    const float mma_scale = scale * 4.0f;

    const uint4* xr = x + row * kU4 + lane;
    uint4* yr = out + row * kU4 + lane;
    float4 a[P], b[P];
    #pragma unroll
    for (int j = 0; j < P; ++j) {
        mma_hN_from_raw<T>(xr[j * 32], h0_ps, h1_ps, a[j], b[j]);
    }
    packets::outer_butterfly(a);
    packets::outer_butterfly(b);
    #pragma unroll
    for (int j = 0; j < P; ++j) {
        yr[j * 32] = pack_ab_scaled<T>(a[j], b[j], mma_scale);
    }
}

template <class T, int Dim>
cudaError_t launch_cta_vec8(const HadamardPow2Desc& d, cudaStream_t stream) {
    if (d.rows <= 256) {
        sm120_warp_mma_row_kernel<T, Dim, 1><<<int(d.rows), 32, 0, stream>>>(
            static_cast<const uint4*>(d.x_ptr),
            static_cast<uint4*>(d.out_ptr),
            d.rows,
            d.scale
        );
        return cudaGetLastError();
    }
    const int64_t blocks = (d.rows + 7) >> 3;
    if (blocks > INT32_MAX) return cudaErrorNotSupported;
    sm120_warp_mma_row_kernel<T, Dim, 8><<<int(blocks), 256, 0, stream>>>(
        static_cast<const uint4*>(d.x_ptr),
        static_cast<uint4*>(d.out_ptr),
        d.rows,
        d.scale
    );
    return cudaGetLastError();
}

template <class T, int Dim>
cudaError_t launch_warp_vec8(const void* x, void* out, int64_t num_vecs, float scale, cudaStream_t stream) {
    constexpr int kVecsPerTile = 32 / (Dim / 8);
    constexpr int kVecsPerBlock = 16 * kVecsPerTile;
    const int64_t blocks = (num_vecs + kVecsPerBlock - 1) / kVecsPerBlock;
    if (blocks > INT32_MAX) return cudaErrorNotSupported;
    sm120_warp_mma_small_kernel<T, Dim><<<int(blocks), 256, 0, stream>>>(
        static_cast<const uint4*>(x),
        static_cast<uint4*>(out),
        num_vecs,
        scale
    );
    return cudaGetLastError();
}

}  // namespace

cudaError_t launch_hadamard_pow2(const HadamardPow2Desc& d, cudaStream_t stream) {
    if (!is_pow2(d.padded_dim) || d.padded_dim > 65536 || d.dim > d.padded_dim || d.dim < 1)
        return cudaErrorInvalidValue;
    if (d.rows <= 0) return cudaSuccess;

    const bool fast_aligned =
        (d.dim == d.padded_dim) &&
        (d.x_row_stride == d.dim) &&
        (d.out_row_stride == d.dim) &&
        (((uintptr_t(d.x_ptr) | uintptr_t(d.out_ptr)) & 15u) == 0u);

    if (fast_aligned && d.dtype == DType::FP32) {
        switch (d.dim) {
            case 128:   return fp_radix::launch_warp<128>(d,stream);
            case 256:   return fp_radix::launch_warp<256>(d,stream);
            case 512:   return fp_radix::launch_warp<512>(d,stream);
            case 1024:  return fp_radix::launch_warp<1024>(d,stream);
            case 2048:  return fp_radix::launch<4,512,4>(d,stream);
            case 4096:  return fp_radix::launch<8,512,8>(d,stream);
            case 8192:  return fp_radix::launch<16,512,16>(d,stream);
            case 16384: return fp_radix::launch<16,1024,8>(d,stream);
            case 32768: return fp_radix::launch<16,2048,8>(d,stream);
            case 65536: return fp_radix::full64k(d,stream);
            default: return cudaErrorNotSupported;
        }
    }
    if (fast_aligned) {
        auto dispatch_typed = [&]<class T>() -> cudaError_t {
            switch (d.dim) {
                case 16:    return launch_warp_vec8<T, 16>(d.x_ptr, d.out_ptr, d.rows, d.scale, stream);
                case 32:    return launch_warp_vec8<T, 32>(d.x_ptr, d.out_ptr, d.rows, d.scale, stream);
                case 64:    return launch_warp_vec8<T, 64>(d.x_ptr, d.out_ptr, d.rows, d.scale, stream);
                case 128:   return launch_warp_vec8<T, 128>(d.x_ptr, d.out_ptr, d.rows, d.scale, stream);
                case 256:   return launch_warp_vec8<T, 256>(d.x_ptr, d.out_ptr, d.rows, d.scale, stream);
                case 512:   return launch_cta_vec8<T, 512>(d, stream);
                case 1024:  return launch_cta_vec8<T, 1024>(d, stream);
                case 2048:  return launch_cta_vec8<T, 2048>(d, stream);
                case 4096:  return packets::sector<T, 4096>(d, stream);
                case 8192:
                    if constexpr(std::is_same_v<T,__nv_bfloat16>) return packets::ranks(d,stream);
                    else return packets::sector<T, 8192>(d, stream);
                case 16384:
                    if(d.rows<=32 && d.x_ptr!=d.out_ptr) return packets::launch<T,4096,16,4>(d,stream);
                    return packets::launch<T,16384,16>(d,stream);
                case 32768:
                    if constexpr(std::is_same_v<T,__nv_bfloat16>) {
                        if(d.rows<=32 && d.x_ptr!=d.out_ptr) return decode_grid::launch(d,stream);
                    }
                    if(d.rows<=32 && d.x_ptr!=d.out_ptr) return packets::launch<T,8192,32,4>(d,stream);
                    return packets::launch<T,32768,16>(d,stream);
                case 65536:
                    if constexpr(std::is_same_v<T,__nv_bfloat16>) return rank_carry::launch(d,stream);
                    else return packets::launch<T,65536,16>(d,stream);
                default:    return cudaErrorNotSupported;
            }
        };
        if (d.dtype == DType::BF16) return dispatch_typed.template operator()<__nv_bfloat16>();
        if (d.dtype == DType::FP16) return dispatch_typed.template operator()<__half>();
    }
    return cudaErrorNotSupported;
}

cudaError_t launch_block_hadamard(const BlockHadamardDesc& d, cudaStream_t stream) {
    if (d.block_size < 1 || d.dim < 1 || d.dim % d.block_size != 0) return cudaErrorInvalidValue;
    if (!d.mat_f32_ptr && !is_pow2(d.block_size)) return cudaErrorInvalidValue;
    if (d.num_blocks <= 0) return cudaSuccess;

    const bool fast_sylvester =
        (!d.mat_f32_ptr) &&
        (d.dtype != DType::FP32) &&
        (d.x_row_stride == d.dim) &&
        (d.out_row_stride == d.dim) &&
        (((uintptr_t(d.x_ptr) | uintptr_t(d.out_ptr)) & 15u) == 0u);

    if (fast_sylvester) {
        auto dispatch_typed = [&]<class T>() -> cudaError_t {
            switch (d.block_size) {
                case 16:  return launch_warp_vec8<T, 16>(d.x_ptr, d.out_ptr, d.num_blocks, d.scale, stream);
                case 32:  return launch_warp_vec8<T, 32>(d.x_ptr, d.out_ptr, d.num_blocks, d.scale, stream);
                case 64:  return launch_warp_vec8<T, 64>(d.x_ptr, d.out_ptr, d.num_blocks, d.scale, stream);
                case 128: return launch_warp_vec8<T, 128>(d.x_ptr, d.out_ptr, d.num_blocks, d.scale, stream);
                case 256: return launch_warp_vec8<T, 256>(d.x_ptr, d.out_ptr, d.num_blocks, d.scale, stream);
                default:  return cudaErrorNotSupported;
            }
        };
        if (d.dtype == DType::BF16) return dispatch_typed.template operator()<__nv_bfloat16>();
        if (d.dtype == DType::FP16) return dispatch_typed.template operator()<__half>();
    }
    if (d.mat_f32_ptr && d.block_size == 32) {
        return block_dense::launch_block_dense32(d, stream);
    }
    return cudaErrorNotSupported;
}

cudaError_t launch_hadamard_kron(const HadamardKronDesc& d, cudaStream_t stream);
cudaError_t launch_fused_hadamard(const FusedHadamardDesc& d, cudaStream_t stream);
cudaError_t launch_rmsnorm_hadamard_quant(const RmsNormHadamardQuantDesc& d, cudaStream_t stream);
cudaError_t launch_rope_hadamard(const RopeHadamardDesc& d, cudaStream_t stream);
cudaError_t launch_moe_fused_hadamard(const MoeFusedHadamardDesc& d, cudaStream_t stream);

}  // namespace fhad::sm120a

namespace fhad::backends {

const ArchBackend& get_sm120a_backend() {
    static const ArchBackend kBackend{
        "sm_120a",
        &fhad::sm120a::launch_hadamard_pow2,
        &fhad::sm120a::launch_hadamard_kron,
        &fhad::sm120a::launch_block_hadamard,
        &fhad::sm120a::launch_fused_hadamard,
        &fhad::sm120a::launch_rmsnorm_hadamard_quant,
        &fhad::sm120a::launch_rope_hadamard,
        &fhad::sm120a::launch_moe_fused_hadamard,
    };
    return kBackend;
}

}  // namespace fhad::backends
