// Single-pass prologue -> Sylvester WHT -> (optionally quantized) store.
#include "group_quant.cuh"
#include "fused_packets.cuh"
#include "fused_quant.cuh"
#include "launch_utils.cuh"
#include "walsh_stages.cuh"
#include <type_traits>

namespace fhad {
namespace {
using namespace sm90a;

// For FP8 groups larger than a warp, assign a power-of-two team of warps
// to each rank-local segment. Every team has the same number of iterations.
// Only groups spanning CTAs require a second, cluster-wide max reduction.
template <int Ranks>
__device__ void store_wide_fp8(const FusedHadamardDesc& d, int64_t row, int rank,
                               const double* tile, int n) {
    using Codec = GroupCodec<QuantMode::FP8_E4M3>;
    const int group = d.group_size, span = min(group, n), segments = n / span;
    const int team_size = max(32, kThreads / segments);
    const int team = threadIdx.x / team_size, worker = threadIdx.x % team_size;
    const int lane = threadIdx.x % 32, start = rank * n;
    auto* scales = static_cast<float*>(d.scales_ptr) + row * (d.dim / group);
    auto* out = static_cast<__nv_fp8_e4m3*>(d.out_ptr) + row * d.out_row_stride + start;
    __shared__ double warp_peaks[kWarps];
    for (int s = team; s < segments; s += kThreads / team_size) {
        const int base = s * span;
        double peak = 0.0;
        for (int j = worker; j < span; j += team_size) peak = fmax(peak, fabs(tile[base + j]));
        peak = subgroup_max(peak, 32);
        if (team_size > 32) {
            if (!lane) warp_peaks[threadIdx.x / 32] = peak;
            __syncthreads();
            const int warps = team_size / 32;
            peak = subgroup_max(lane < warps ? warp_peaks[team * warps + lane] : 0.0, 32);
        }
        if constexpr (Ranks > 1) {
            if (group > n) {
                __shared__ double rank_peak;
                if (threadIdx.x == 0) rank_peak = peak;
                auto cluster = cooperative_groups::this_cluster();
                cluster.sync();
                const int ranks = group / n, first = rank & -ranks;
                double peer = lane < ranks ? *cluster.map_shared_rank(&rank_peak, first + lane) : 0.0;
                peak = subgroup_max(peer, 32);
                cluster.sync(); // all remote reads complete before scratch reuse/CTA exit
            }
        }
        float sc = Codec::scale(peak * fabs(double(d.scale)));
        if (!worker && ((start + base) & (group - 1)) == 0) scales[(start + base) / group] = sc;
        for (int j = worker; j < span; j += team_size)
            out[base + j] = Codec::encode(tile[base + j] * d.scale, sc);
    }
}

// Accumulate native-output rows in FP32. Quantization decisions are
// discontinuous: retain FP64 through the prologue, butterflies and absmax so
// intermediate rounding doesn't move values across scale or code midpoints.
template <QuantMode Mode>
using FusedAcc = std::conditional_t<Mode == QuantMode::NONE, float, double>;

template <typename T, QuantMode Mode, int Ranks>
__global__ void __cluster_dims__(Ranks, 1, 1) fused_rows(const __grid_constant__ FusedHadamardDesc d, int n) {
    using Acc = FusedAcc<Mode>;
    extern __shared__ __align__(8) unsigned char storage[];
    Acc* tile = reinterpret_cast<Acc*>(storage);
    const int rank = Ranks == 1 ? 0 : int(cooperative_groups::this_cluster().block_rank());
    const int start = rank * n;
    for (int64_t row = blockIdx.x / Ranks; row < d.rows; row += gridDim.x / Ranks) {
        const auto* x = static_cast<const T*>(d.x_ptr) + row * d.x_row_stride;
        const auto* gate = d.gate_ptr ? static_cast<const T*>(d.gate_ptr) + row * d.gate_row_stride : nullptr;
        stage_walsh(tile, n, n, [&](int i) {
            const int col = start + i;
            Acc v = float(x[d.perm_ptr ? d.perm_ptr[col] : col]);
            if (gate) {
                Acc g = float(gate[col]);
                v *= g / (Acc(1) + exp(-g));
            }
            if (d.signs_ptr) v *= Acc(d.signs_ptr[col]);
            return v;
        });
        cluster_walsh<Ranks>(tile, n, rank);

        if constexpr (Mode == QuantMode::NONE) {
            auto* out = static_cast<T*>(d.out_ptr) + row * d.out_row_stride + start;
            for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = T(tile[i] * d.scale);
        } else if constexpr (Mode == QuantMode::FP8_E4M3) {
            if (d.group_size > 32) store_wide_fp8<Ranks>(d, row, rank, tile, n);
            else store_narrow_groups<Mode>(d, row, start, tile, n);
        } else {
            store_narrow_groups<Mode>(d, row, start, tile, n);
        }
        __syncthreads(); // no rank-local data are overwritten before the last consumer
    }
}

template <typename T, QuantMode Mode, int Ranks>
cudaError_t launch_rows(const FusedHadamardDesc& d, cudaStream_t stream) {
    const int n = int(d.dim) / Ranks;
    const size_t bytes = n * sizeof(FusedAcc<Mode>);
    if (bytes > 48 * 1024) {
        // Up to 64 KiB for a rank of 8192 doubles. Use a consistent opt-in
        // value for this specialization across concurrent host dispatches.
        cudaError_t err = cudaFuncSetAttribute(fused_rows<T, Mode, Ranks>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, kMaxRankWidth * sizeof(FusedAcc<Mode>));
        if (err != cudaSuccess) return err;
    }
    fused_rows<T, Mode, Ranks><<<grid_size(d.rows, Ranks), kThreads, bytes, stream>>>(d, n);
    return cudaGetLastError();
}

template <typename T, QuantMode Mode>
cudaError_t launch_mode(const FusedHadamardDesc& d, cudaStream_t stream) {
    if constexpr (Mode != QuantMode::NONE) {
        if (d.group_size < 1 || d.dim % d.group_size != 0) return cudaErrorInvalidValue;
        if constexpr (Mode != QuantMode::FP8_E4M3)
            if (d.group_size != GroupCodec<Mode>::kGroup) return cudaErrorInvalidValue;
        if (d.rows && !d.scales_ptr) return cudaErrorInvalidValue;
    }
    constexpr bool packed = (Mode == QuantMode::MXFP4 || Mode == QuantMode::NVFP4);
    if (d.rows > 1 && d.out_row_stride < (packed ? d.dim / 2 : d.dim)) return cudaErrorInvalidValue;
    if (!d.rows) return cudaSuccess;
    if constexpr (Mode == QuantMode::NONE && !std::is_same_v<T,float>) {
        if ((d.dim==1024 || d.dim==4096) && fused_packet_aligned(d)) {
            if (!d.gate_ptr) return native_packets<T,false>(d,stream);
            // A fp16 SiLU product can exceed the fp16 range *before* a
            // perfectly finite scaled WHT. Keep its prologue in float.
            if constexpr (!std::is_same_v<T,__half>) return native_packets<T,true>(d,stream);
        }
    }
    if constexpr (Mode != QuantMode::NONE && !std::is_same_v<T,float>) {
        if (d.dim==4096 && fused_packet_aligned(d) &&
            (!packed || !(d.out_row_stride&15)) &&
            (Mode!=QuantMode::NVFP4 || !(uintptr_t(d.scales_ptr)&1)) &&
            (Mode!=QuantMode::FP8_E4M3 || d.group_size==d.dim || d.group_size==128))
            return quant_packets<T,Mode>(d,stream);
    }
    if (d.dim <= kMaxRankWidth) return launch_rows<T, Mode, 1>(d, stream);
    if (d.dim == 2 * kMaxRankWidth) return launch_rows<T, Mode, 2>(d, stream);
    if (d.dim == 4 * kMaxRankWidth) return launch_rows<T, Mode, 4>(d, stream);
    if (d.dim == 8 * kMaxRankWidth) return launch_rows<T, Mode, 8>(d, stream);
    return cudaErrorNotSupported;
}

} // namespace

namespace sm90a_backend {

cudaError_t launch_fused_hadamard(const FusedHadamardDesc& d, cudaStream_t stream) {
    if (d.scale_layout != ScaleLayout::ROW_MAJOR ||
        d.scale_mode != ScaleMode::FP32_EXACT ||
        d.global_scale != 1.0f) {
        return cudaErrorNotSupported;
    }
    if (!pow2(d.dim) || d.rows < 0 || (d.rows && (!d.x_ptr || !d.out_ptr)) ||
        d.x_row_stride < 0 || (d.gate_ptr && d.gate_row_stride < 0)) return cudaErrorInvalidValue;
    if (d.dim > 8 * kMaxRankWidth) return cudaErrorNotSupported;
    return typed(d.dtype, [&]<typename T>() {
        switch (d.quant_mode) {
            case QuantMode::NONE: return launch_mode<T, QuantMode::NONE>(d, stream);
            case QuantMode::FP8_E4M3: return launch_mode<T, QuantMode::FP8_E4M3>(d, stream);
            case QuantMode::MXFP4: return launch_mode<T, QuantMode::MXFP4>(d, stream);
            case QuantMode::NVFP4: return launch_mode<T, QuantMode::NVFP4>(d, stream);
            default: return cudaErrorInvalidValue;
        }
    });
}

}  // namespace sm90a_backend

} // namespace fhad
