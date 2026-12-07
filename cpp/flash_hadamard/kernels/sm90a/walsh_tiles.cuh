#pragma once

#include "flash_hadamard/api.h"
#include "walsh_stages.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace fhad::sm90a {

// Both full rows and sub-blocks within a row are independent transform tiles.
// Do not flatten the input tensor itself: there may be gaps between rows.
struct Tiles {
    const void* x;
    void* y;
    int64_t count, per_row, width, xs, ys;
    float scale;

    __device__ int64_t offset(int64_t tile, int64_t stride) const {
        return (tile / per_row) * stride + (tile % per_row) * width;
    }
};

// One complete small Sylvester transform in a warp. The five low axes live
// in the lane ID, the remaining (up to three) axes live in registers.
template <typename T, int Parts>
__global__ void warp_tiles(Tiles d, int n) {
    const int lane = threadIdx.x % 32;
    const int warps = blockDim.x / 32;
    for (int64_t tile = int64_t(blockIdx.x) * warps + threadIdx.x / 32;
         tile < d.count; tile += int64_t(gridDim.x) * warps) {
        const T* x = static_cast<const T*>(d.x) + d.offset(tile, d.xs);
        T* y = static_cast<T*>(d.y) + d.offset(tile, d.ys);
        float v[Parts];
#pragma unroll
        for (int p = 0; p < Parts; ++p) {
            int i = lane + 32 * p;
            v[p] = warp_walsh(i < d.width ? float(x[i]) : 0.f, n);
        }
#pragma unroll
        for (int s = 1; s < Parts; s *= 2) {
#pragma unroll
            for (int p = 0; p < Parts; ++p) {
                if (!(p & s)) {
                    float a = v[p], b = v[p + s];
                    v[p] = a + b;
                    v[p + s] = a - b;
                }
            }
        }
#pragma unroll
        for (int p = 0; p < Parts; ++p) {
            int i = lane + 32 * p;
            if (i < d.width) y[i] = T(v[p] * d.scale);
        }
    }
}

// Dense=true contracts the slow factor with the supplied row-major matrix.
// Block matrix-vector multiplication is just the special case inner=1.
template <typename T, bool Dense>
__global__ void cta_tiles(Tiles d, int n, int inner, const float* matrix, bool transpose) {
    extern __shared__ float tile[];
    for (int64_t t = blockIdx.x; t < d.count; t += gridDim.x) {
        const T* x = static_cast<const T*>(d.x) + d.offset(t, d.xs);
        T* y = static_cast<T*>(d.y) + d.offset(t, d.ys);
        stage_walsh(tile, n, inner, [&](int i) { return i < d.width ? float(x[i]) : 0.f; });
        for (int i = threadIdx.x; i < d.width; i += blockDim.x) {
            float v;
            if constexpr (Dense) {
                const int q = n / inner, c = i / inner, j = i % inner;
                const float* h = matrix + (transpose ? c : int64_t(c) * q);
                const int step = transpose ? q : 1;
                v = 0.f;
                for (int k = 0; k < q; ++k) {
                    v = fmaf(h[int64_t(k) * step], tile[k * inner + j], v);
                }
            } else {
                v = tile[i];
            }
            y[i] = T(v * d.scale);
        }
        __syncthreads(); // protect tile on grid-stride reuse
    }
}

// Split a large row across co-scheduled SMs. Low axes are local to a CTA;
// for each high axis the lower rank of each disjoint pair updates both
// halves via DSMEM. No intermediate global allocation or low-precision cast.
template <typename T, int Ranks>
__global__ void __cluster_dims__(Ranks, 1, 1) cluster_tiles(Tiles d, int local_n) {
    extern __shared__ float tile[];
    auto cluster = cooperative_groups::this_cluster();
    int rank = cluster.block_rank();
    int start = rank * local_n;
    for (int64_t t = blockIdx.x / Ranks; t < d.count; t += gridDim.x / Ranks) {
        const T* x = static_cast<const T*>(d.x) + d.offset(t, d.xs);
        T* y = static_cast<T*>(d.y) + d.offset(t, d.ys);
        stage_walsh(tile, local_n, local_n, [&](int i) {
            return start + i < d.width ? float(x[start + i]) : 0.f;
        });
        cluster_walsh<Ranks>(tile, local_n, rank);
        for (int i = threadIdx.x; i < local_n && start + i < d.width; i += blockDim.x) {
            y[start + i] = T(tile[i] * d.scale);
        }
        __syncthreads();
    }
}

} // namespace fhad::sm90a
