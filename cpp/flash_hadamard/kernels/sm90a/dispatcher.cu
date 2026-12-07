// Core Hopper backend. All launches are asynchronous on the caller's stream.
#include "backend_registry.h"
#include "launch_utils.cuh"
#include "walsh_tiles.cuh"
#include "decode_slab.cuh"
#include "fp_carry.cuh"
#include "mma_cluster.cuh"
#include "tma_matrix.cuh"
#include "kron_launch.cuh"
#include "block_sylvester.cuh"
#include "block_dense.cuh"

namespace fhad {
namespace {
using namespace sm90a;

template <int Ranks, class T>
cudaError_t split_row(Tiles tiles, int n, cudaStream_t stream) {
    const int local_n = n / Ranks;
    cluster_tiles<T, Ranks><<<grid_size(tiles.count, Ranks), kThreads, local_n * sizeof(float), stream>>>(
        tiles, local_n);
    return cudaGetLastError();
}

template <typename T>
cudaError_t sylvester(Tiles tiles, int n, cudaStream_t stream) {
    if (!tiles.count) return cudaSuccess;
    if (n <= 256) {
        const int grid = grid_size(1 + (tiles.count - 1) / kWarps);
        if (n <= 32) warp_tiles<T, 1><<<grid, kThreads, 0, stream>>>(tiles, n);
        else if (n == 64) warp_tiles<T, 2><<<grid, kThreads, 0, stream>>>(tiles, n);
        else if (n == 128) warp_tiles<T, 4><<<grid, kThreads, 0, stream>>>(tiles, n);
        else warp_tiles<T, 8><<<grid, kThreads, 0, stream>>>(tiles, n);
    } else if (n <= kMaxRankWidth) {
        cta_tiles<T, false><<<grid_size(tiles.count), kThreads, n * sizeof(float), stream>>>(
            tiles, n, n, nullptr, false);
    } else if (n == 16384) return split_row<2, T>(tiles, n, stream);
    else if (n == 32768) return split_row<4, T>(tiles, n, stream);
    else if (n == 65536) return split_row<8, T>(tiles, n, stream);
    else return cudaErrorNotSupported;
    return cudaGetLastError();
}

template <typename T>
cudaError_t dense(Tiles tiles, int n, int inner, const float* h, bool transpose, cudaStream_t stream) {
    if (!tiles.count) return cudaSuccess;
    const size_t bytes = size_t(n) * sizeof(float);
    if (bytes > 48 * 1024) {
        // Opt in to Hopper's extended shared memory. Use the same ceiling
        // on every call, even when multiple host threads are dispatching.
        int device, limit;
        cudaError_t err = cudaGetDevice(&device);
        if (err != cudaSuccess) return err;
        err = cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
        if (err != cudaSuccess) return err;
        if (bytes > size_t(limit)) return cudaErrorNotSupported;
        err = cudaFuncSetAttribute(cta_tiles<T, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, limit);
        if (err != cudaSuccess) return err;
    }
    cta_tiles<T, true><<<grid_size(tiles.count), kThreads, bytes, stream>>>(tiles, n, inner, h, transpose);
    return cudaGetLastError();
}

} // namespace

namespace sm90a_backend {

cudaError_t launch_hadamard_pow2(const HadamardPow2Desc& d, cudaStream_t stream) {
    if (!pow2(d.padded_dim) || d.padded_dim > 65536 || d.dim > d.padded_dim || d.dim < 1)
        return cudaErrorInvalidValue;
    sm90a::Tiles tiles{d.x_ptr, d.out_ptr, d.rows, 1, d.dim, d.x_row_stride, d.out_row_stride, d.scale};
    return typed(d.dtype, [&]<typename T>() {
        if constexpr (!std::is_same_v<T,float>) {
            // Each warp owns whole physical rows. Misaligned slices and
            // row gaps/padding use the stride-aware generic kernels below.
            if (d.dim == d.padded_dim && d.x_row_stride == d.dim && d.out_row_stride == d.dim &&
                d.rows > 0 && d.rows <= int64_t(INT_MAX)*4 &&
                !((uintptr_t(d.x_ptr) | uintptr_t(d.out_ptr)) & 15)) {
                if (d.rows<=64 && d.x_ptr != d.out_ptr) {
                    switch (d.dim) {
                        case 4096: return decode_slabs<T,4096>(d,stream);
                        case 8192: return decode_slabs<T,8192>(d,stream);
                        case 16384: return decode_slabs<T,16384>(d,stream);
                        case 32768: return decode_slabs<T,32768>(d,stream);
                    }
                }
                auto launch_small_pow2 = [&]<int N>() -> cudaError_t {
                    BlockHadamardDesc bd{};
                    bd.x_ptr = d.x_ptr;
                    bd.out_ptr = d.out_ptr;
                    bd.num_blocks = d.rows;
                    bd.dim = d.dim;
                    bd.block_size = N;
                    bd.x_row_stride = d.x_row_stride;
                    bd.out_row_stride = d.out_row_stride;
                    bd.scale = d.scale;
                    bd.dtype = d.dtype;
                    return launch_sylvester_packets<T, N>(bd, stream);
                };
                switch (d.dim) {
                    case 16: if (!(d.rows & 15)) return launch_small_pow2.template operator()<16>(); break;
                    case 32: if (!(d.rows & 7)) return launch_small_pow2.template operator()<32>(); break;
                    case 64: if (!(d.rows & 3)) return launch_small_pow2.template operator()<64>(); break;
                    case 128: if (!(d.rows & 1)) return packets<T,128>(d,stream); break;
                    case 256: return packets<T,256>(d,stream);
                    case 512: return packets<T,512>(d,stream);
                    case 1024: return packets<T,1024>(d,stream);
                    case 2048: if (d.rows>64) return packets<T,2048>(d,stream); break;
                    case 4096: if (d.rows>64) return packets<T,4096>(d,stream); break;
                    case 8192: if (d.rows<=INT_MAX) return slabs<T,8,1024,4>(d,stream); break;
                    case 16384: if (d.rows<=INT_MAX) return slabs<T,8,2048,8>(d,stream); break;
                    case 32768: if (d.rows<=INT_MAX) return tma_tiles<T,2048,8>(d,stream); break;
                    case 65536: if (d.rows<=INT_MAX/2) return paired_slabs<T,8>(d,stream); break;
                }
            }
        } else if (d.dim == d.padded_dim && d.x_row_stride == d.dim && d.out_row_stride == d.dim &&
                   d.rows > 0 && d.rows <= INT_MAX && !((uintptr_t(d.x_ptr) | uintptr_t(d.out_ptr)) & 15)) {
            switch (d.dim) {
                case 128: return fp_groups<128,8>(d,stream);
                case 256: return fp_groups<256,16>(d,stream);
                case 512: return fp_groups<512,16>(d,stream);
                case 1024: return fp_groups<1024,32>(d,stream);
                case 2048: return fp_groups<2048,32>(d,stream);
                case 4096: return fp_slabs<8,512,16,128>(d,stream);
                case 8192: return fp_slabs<8,1024,32,256>(d,stream);
                case 16384: return fp_slabs<16,1024,16,256>(d,stream);
                case 32768: return fp_slabs<16,2048,32,512>(d,stream);
                case 65536: return fp_carry<12>(d,stream);
            }
        }
        return sylvester<T>(tiles, int(d.padded_dim), stream);
    });
}

cudaError_t launch_block_hadamard(const BlockHadamardDesc& d, cudaStream_t stream) {
    if (d.block_size < 1 || d.dim < 1 || d.dim % d.block_size) return cudaErrorInvalidValue;
    sm90a::Tiles tiles{d.x_ptr, d.out_ptr, d.num_blocks, d.dim / d.block_size,
                       d.block_size, d.x_row_stride, d.out_row_stride, d.scale};
    return typed(d.dtype, [&]<typename T>() {
        if constexpr (!std::is_same_v<T,float>) {
            if (d.x_row_stride==d.dim && d.out_row_stride==d.dim &&
                !((uintptr_t(d.x_ptr)|uintptr_t(d.out_ptr))&15) &&
                d.num_blocks>0 && d.num_blocks<=int64_t(INT_MAX)*16) {
                if (!d.mat_f32_ptr && d.block_size>=16 && d.block_size<=256 &&
                    pow2(d.block_size) && d.num_blocks%(256/d.block_size)==0) {
                    switch (d.block_size) {
                        case 16: return launch_sylvester_packets<T,16>(d,stream);
                        case 32: return launch_sylvester_packets<T,32>(d,stream);
                        case 64: return launch_sylvester_packets<T,64>(d,stream);
                        case 128: return launch_sylvester_packets<T,128>(d,stream);
                        case 256: return launch_sylvester_packets<T,256>(d,stream);
                    }
                } else if (d.mat_f32_ptr && d.mat_native_ptr && !(uintptr_t(d.mat_native_ptr)&15) &&
                           !(d.num_blocks%16)) {
                    if (d.block_size==32) return launch_dense_packets<T,32>(d,stream);
                    if (d.block_size==16) return launch_dense_packets<T,16>(d,stream);
                }
            }
        }
        if (d.mat_f32_ptr) return dense<T>(tiles, d.block_size, 1, d.mat_f32_ptr, d.transpose, stream);
        if (!pow2(d.block_size)) return cudaErrorInvalidValue;
        return sylvester<T>(tiles, d.block_size, stream);
    });
}

cudaError_t launch_hadamard_kron(const HadamardKronDesc& d, cudaStream_t stream) {
    if (!pow2(d.inner_pow2) || d.q < 1 || int64_t(d.q) * d.inner_pow2 != d.padded_dim ||
        d.padded_dim > INT_MAX || d.dim < 1 || d.dim > d.padded_dim || !d.hq_f32_ptr)
        return cudaErrorInvalidValue;
    cudaError_t tile_status = sm90a::try_kron_tile(d, stream);
    if (tile_status != cudaErrorNotSupported) return tile_status;
    sm90a::Tiles tiles{d.x_ptr, d.out_ptr, d.rows, 1, d.dim, d.x_row_stride, d.out_row_stride, d.scale};
    return typed(d.dtype, [&]<typename T>() {
        return dense<T>(tiles, int(d.padded_dim), d.inner_pow2, d.hq_f32_ptr, d.transpose, stream);
    });
}

cudaError_t launch_fused_hadamard(const FusedHadamardDesc& d, cudaStream_t stream);
cudaError_t launch_rmsnorm_hadamard_quant(const RmsNormHadamardQuantDesc& d, cudaStream_t stream);
cudaError_t launch_rope_hadamard(const RopeHadamardDesc& d, cudaStream_t stream);
cudaError_t launch_moe_fused_hadamard(const MoeFusedHadamardDesc& d, cudaStream_t stream);

}  // namespace sm90a_backend

namespace backends {

const ArchBackend& get_sm90a_backend() {
    static const ArchBackend kBackend{
        "sm_90a",
        &fhad::sm90a_backend::launch_hadamard_pow2,
        &fhad::sm90a_backend::launch_hadamard_kron,
        &fhad::sm90a_backend::launch_block_hadamard,
        &fhad::sm90a_backend::launch_fused_hadamard,
        &fhad::sm90a_backend::launch_rmsnorm_hadamard_quant,
        &fhad::sm90a_backend::launch_rope_hadamard,
        &fhad::sm90a_backend::launch_moe_fused_hadamard,
    };
    return kBackend;
}

}  // namespace backends

} // namespace fhad
