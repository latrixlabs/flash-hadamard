#pragma once

#include <cooperative_groups.h>

namespace fhad::sm90a {

// Axes 0..4 are lane-local exchanges. All lanes participate, even for a
// zero-padded tail or multiple short transforms packed into a warp.
template <typename Acc>
__device__ __forceinline__ Acc warp_walsh(Acc v, int inner) {
    for (int s = 1; s < 32 && s < inner; s *= 2) {
        Acc other = __shfl_xor_sync(0xffffffff, v, s);
        v = (threadIdx.x & s) ? other - v : v + other;
    }
    return v;
}

// Stage n / inner contiguous inner-WHTs. load(i) supplies a valid local
// element (and implements any row offset, logical padding or prologue).
template <typename Acc, typename Load>
__device__ void stage_walsh(Acc* tile, int n, int inner, Load load) {
    for (int i = threadIdx.x; i < ((n + 31) & ~31); i += blockDim.x) {
        Acc v = i < n ? load(i) : Acc(0);
        v = warp_walsh(v, inner);
        if (i < n) tile[i] = v;
    }
    __syncthreads();
    for (int s = 32; s < inner; s *= 2) {
        for (int k = threadIdx.x; k < n / 2; k += blockDim.x) {
            // Insert a zero bit of weight s into the pair index.
            int i = k + (k & -s);
            Acc a = tile[i], b = tile[i + s];
            tile[i] = a + b;
            tile[i + s] = a - b;
        }
        __syncthreads();
    }
}

// A cluster splits a row into contiguous rank-local tiles. For each high
// axis the lower rank in each disjoint pair updates both halves via DSMEM.
template <int Ranks, typename Acc>
__device__ void cluster_walsh(Acc* tile, int n, int rank) {
    if constexpr (Ranks > 1) {
        auto cluster = cooperative_groups::this_cluster();
        cluster.sync(); // all target CTAs and their tiles must be ready
#pragma unroll
        for (int s = 1; s < Ranks; s *= 2) {
            if (!(rank & s)) {
                Acc* upper = cluster.map_shared_rank(tile, rank + s);
                for (int i = threadIdx.x; i < n; i += blockDim.x) {
                    Acc a = tile[i], b = upper[i];
                    tile[i] = a + b;
                    upper[i] = a - b;
                }
            }
            cluster.sync(); // publish remote writes and protect target lifetime
        }
    }
}

} // namespace fhad::sm90a
