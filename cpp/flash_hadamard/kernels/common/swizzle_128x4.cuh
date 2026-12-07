// Exact Blackwell CUTLASS / TensorRT-LLM / vLLM / FlashInfer 128x4 SfAtom scale swizzle.
//
// Matches cutlass::detail::Sm1xxBlockScaledConfig::tile_atom_to_shape_SFA:
//   SfKMajorAtom = Layout<Shape<Shape<_32, _4>, Shape<SFVecSize, _4>>,
//                         Stride<Stride<_16, _4>, Stride<_0, _1>>>
//   tiled with Step<_2, _1> (K-tiles inner, M-tiles outer), 512 scales per 128x4 tile.
#pragma once

#include <cstdint>

namespace fhad::common {

__host__ __device__ __forceinline__ int64_t swizzle_128x4_padded_rows(int64_t rows) {
    return ((rows + 127) / 128) * 128;
}

__host__ __device__ __forceinline__ int64_t swizzle_128x4_padded_cols(int64_t num_scale_cols) {
    return ((num_scale_cols + 3) / 4) * 4;
}

__host__ __device__ __forceinline__ int64_t swizzle_128x4_k_tiles(int64_t num_scale_cols) {
    return (num_scale_cols + 3) >> 2;
}

__host__ __device__ __forceinline__ int64_t swizzle_128x4_offset(
    int64_t row,
    int64_t scale_col,
    int64_t num_scale_cols
) {
    const int64_t k_tiles = (num_scale_cols + 3) >> 2;
    const int64_t tile_m = row >> 7;
    const int64_t tile_k = scale_col >> 2;
    const int64_t m_rem = row & 127;
    const int64_t m_block = m_rem >> 5;   // 0..3 (4 groups of 32 rows)
    const int64_t m_lane = m_rem & 31;    // 0..31
    const int64_t k_inner = scale_col & 3;
    return ((tile_m * k_tiles + tile_k) << 9) | (m_lane << 4) | (m_block << 2) | k_inner;
}

}  // namespace fhad::common
