#pragma once

#include "flash_hadamard/api.h"
#include <algorithm>
#include <climits>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace fhad::sm90a {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kMaxRankWidth = 8192;

constexpr bool pow2(int64_t n) { return n > 0 && !(n & (n - 1)); }

// The grid must contain only whole clusters and fit a signed int. Device
// code uses a 64-bit grid-stride loop for larger logical tile counts.
inline int grid_size(int64_t n, int ranks = 1) {
    return int(std::min<int64_t>(n, INT_MAX / ranks)) * ranks;
}

template <typename F>
cudaError_t typed(DType dtype, F launch) {
    switch (dtype) {
        case DType::FP16: return launch.template operator()<__half>();
        case DType::BF16: return launch.template operator()<__nv_bfloat16>();
        case DType::FP32: return launch.template operator()<float>();
        default: return cudaErrorInvalidValue;
    }
}

} // namespace fhad::sm90a
