#include "kron_launch.cuh"
#include "kron_tile.cuh"
#include "kron_regtile.cuh"
#include "kron_dvector.cuh"
#include "kron_wg.cuh"
#include "kron_tma_row.cuh"
#include "kron_tma_batch.cuh"

namespace fhad::sm90a {
cudaError_t try_kron_tile(const HadamardKronDesc& d,cudaStream_t stream) {
    if (d.dim!=d.padded_dim || d.x_row_stride!=d.dim || d.out_row_stride!=d.dim ||
        d.rows<=0 || d.rows>INT_MAX || ((uintptr_t(d.x_ptr)|uintptr_t(d.out_ptr))&15))
        return cudaErrorNotSupported;
    return typed(d.dtype,[&]<class T>() {
        int q=d.q, n=d.inner_pow2;
        if constexpr (std::is_same_v<T,float>) {
            if (q==12 && n==1024) return kron_vector_double<12,1024,8,16>(d,stream);
            if (q==20 && n==1024) return kron_vector_double<20,1024,8,32,2,false>(d,stream);
            if (q==40 && n==1024) return kron_vector_double<40,1024,12,32,3,false>(d,stream);
            if (q==28 && n==512) return kron_vector_double<28,512,4,16>(d,stream);
        } else if (d.hq_native_ptr && !(uintptr_t(d.hq_native_ptr)&3)) {
            if (q==12 && n==512) return kron_native_tile<T,12,512,4,2>(d,stream);
            if (q==12 && n==1024) return kron_native_tile<T,12,1024,4,2>(d,stream);
            if (q==20 && n==512) return kron_native_tile<T,20,512,8,2>(d,stream);
            if (q==20 && n==1024) return kron_native_tile<T,20,1024,8,2>(d,stream);
            if (q==28 && n==512) {
                // Latency-oriented: issue all input chunks and all output
                // strips without serial warp rounds in an underfull grid.
                if (d.rows<=64) return kron_native_tile<T,28,512,32,1>(d,stream);
                if (d.rows>256) return kron_register_tiles<T,28,512,8,2>(d,stream);
                return kron_native_tile<T,28,512,8,2>(d,stream);
            }
            if (q==28 && n==1024 && d.rows>256) return kron_register_tiles<T,28,1024,16,2>(d,stream);
            if (q==28 && n==1024) return kron_native_tile<T,28,1024,8,2>(d,stream);
            if (q==36 && n==512) {
                if (d.rows>256) return kron_register_tiles<T,36,512,12,1>(d,stream);
                return kron_native_tile<T,36,512,12,2>(d,stream);
            }
            if (q==40 && n==512) return kron_native_tile<T,40,512,8,2>(d,stream);
            if (q==40 && n==1024 && d.rows>256) return kron_register_tiles<T,40,1024,12,2>(d,stream);
            if (q==40 && n==1024) return kron_native_tile<T,40,1024,8,2>(d,stream);
            if (q==76 && n==128) return kron_panel_batch<T,76,2,2>(d,stream);
            if (q==116 && n==128) return kron_panel_batch<T,116,2,1>(d,stream);
            if (q==224 && n==64) {
                if (!(uintptr_t(d.hq_native_ptr)&15)) return kron_whole224<T,3,112>(d,stream);
                return kron_native_tile<T,224,64,8,1>(d,stream);
            }
        }
        return cudaErrorNotSupported;
    });
}
} // namespace fhad::sm90a
