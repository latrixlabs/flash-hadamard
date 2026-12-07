// Blackwell Datacenter (sm_100a / B200 / GB200) dense block-diagonal 32x32 warp-MMA kernel.
// Zero SMEM bank conflicts, cluster=1, 0 register spills, full transpose support.
#pragma once

#include "sm100a/mma_primitives.cuh"

namespace fhad::sm100a {
namespace block_dense {

// 4 warps/CTA (128 threads). Each warp computes 16 contiguous blocks of size 32 via
// 8 warp-level mma.sync.aligned.m16n8k16 instructions (W loaded directly into registers).
template <class T, bool Transpose>
__global__ __launch_bounds__(128) void sm100_block_dense32_mma_kernel(
    const uint4* __restrict__ x,
    uint4* __restrict__ out,
    const float* __restrict__ mat_f32,
    int64_t num_blocks,
    float scale
) {
    // 16 blocks x 20 uint32_t stride (4 uint32_t padding -> zero SMEM bank conflicts on MMA loads).
    // 4 warps * 16 * 20 * 4B = 5,120 B SMEM total.
    __shared__ uint32_t smem[4][16][20];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;  // 0..7
    const int t = lane & 3;   // 0..3

    // Load 32x32 matrix W into registers once per thread:
    // Y[m, n] = sum_k X[m, k] * W[k, n], where W[k, n] = Transpose ? M[k, n] : M[n, k].
    uint32_t b_reg[2][4][2];
    #pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
        const int k_base = kh * 16;
        #pragma unroll
        for (int ns = 0; ns < 4; ++ns) {
            const int n = ns * 8 + g;
            const int k0 = k_base + 2 * t;
            const int k1 = k0 + 1;
            const int k2 = k0 + 8;
            const int k3 = k2 + 1;
            const float w0 = Transpose ? mat_f32[k0 * 32 + n] : mat_f32[n * 32 + k0];
            const float w1 = Transpose ? mat_f32[k1 * 32 + n] : mat_f32[n * 32 + k1];
            const float w2 = Transpose ? mat_f32[k2 * 32 + n] : mat_f32[n * 32 + k2];
            const float w3 = Transpose ? mat_f32[k3 * 32 + n] : mat_f32[n * 32 + k3];
            b_reg[kh][ns][0] = pack_pair<T>(w0, w1);
            b_reg[kh][ns][1] = pack_pair<T>(w2, w3);
        }
    }

    const int64_t total_tiles = (num_blocks + 15) >> 4;
    const int64_t tile_stride = int64_t(gridDim.x) * 4;
    const int r_ld = lane >> 1;      // 0..15
    const int h_ld = lane & 1;       // 0..1 (each covers 16 elements = 2 uint4)

    for (int64_t tile = int64_t(blockIdx.x) * 4 + warp; tile < total_tiles; tile += tile_stride) {
        const int64_t blk_base = tile << 4;
        const int64_t blk = blk_base + r_ld;

        // Coalesced 128-bit load of 16 blocks x 32 elems into padded warp SMEM.
        uint4 v0{0, 0, 0, 0}, v1{0, 0, 0, 0};
        if (blk < num_blocks) {
            const uint4* src = x + blk * 4 + h_ld * 2;
            v0 = src[0];
            v1 = src[1];
        }
        uint32_t* srow = &smem[warp][r_ld][h_ld * 8];
        srow[0] = v0.x; srow[1] = v0.y; srow[2] = v0.z; srow[3] = v0.w;
        srow[4] = v1.x; srow[5] = v1.y; srow[6] = v1.z; srow[7] = v1.w;
        __syncwarp();

        // Load A fragments for both K-halves (k=0..15 and k=16..31) — 0 bank conflicts
        const uint32_t a0_0 = smem[warp][g][t];
        const uint32_t a0_1 = smem[warp][g + 8][t];
        const uint32_t a0_2 = smem[warp][g][t + 4];
        const uint32_t a0_3 = smem[warp][g + 8][t + 4];

        const uint32_t a1_0 = smem[warp][g][t + 8];
        const uint32_t a1_1 = smem[warp][g + 8][t + 8];
        const uint32_t a1_2 = smem[warp][g][t + 12];
        const uint32_t a1_3 = smem[warp][g + 8][t + 12];

        float4 acc[4];
        #pragma unroll
        for (int ns = 0; ns < 4; ++ns) {
            acc[ns] = mma_m16n8k16<T>(
                a0_0, a0_1, a0_2, a0_3,
                b_reg[0][ns][0], b_reg[0][ns][1],
                make_float4(0.0f, 0.0f, 0.0f, 0.0f)
            );
            acc[ns] = mma_m16n8k16<T>(
                a1_0, a1_1, a1_2, a1_3,
                b_reg[1][ns][0], b_reg[1][ns][1],
                acc[ns]
            );
        }
        __syncwarp();

        // Pack scaled outputs back into warp SMEM (0 bank conflicts) and coalesced STG.128.
        #pragma unroll
        for (int ns = 0; ns < 4; ++ns) {
            smem[warp][g][ns * 4 + t] = pack_pair<T>(acc[ns].x * scale, acc[ns].y * scale);
            smem[warp][g + 8][ns * 4 + t] = pack_pair<T>(acc[ns].z * scale, acc[ns].w * scale);
        }
        __syncwarp();

        if (blk < num_blocks) {
            uint4 o0{srow[0], srow[1], srow[2], srow[3]};
            uint4 o1{srow[4], srow[5], srow[6], srow[7]};
            uint4* dst = out + blk * 4 + h_ld * 2;
            dst[0] = o0;
            dst[1] = o1;
        }
        __syncwarp();
    }
}

inline cudaError_t launch_block_dense32(const BlockHadamardDesc& d, cudaStream_t stream) {
    if (!d.mat_f32_ptr || d.block_size != 32 || d.dtype == DType::FP32)
        return cudaErrorNotSupported;
    if (d.x_row_stride != d.dim || d.out_row_stride != d.dim)
        return cudaErrorNotSupported;
    if (((uintptr_t(d.x_ptr) | uintptr_t(d.out_ptr)) & 15u) != 0u)
        return cudaErrorNotSupported;

    const int64_t total_tiles = (d.num_blocks + 15) >> 4;
    const int blocks = grid_size((total_tiles + 3) >> 2, 65535);
    auto launch_t = [&]<class T>() -> cudaError_t {
        if (d.transpose) {
            sm100_block_dense32_mma_kernel<T, true><<<blocks, 128, 0, stream>>>(
                static_cast<const uint4*>(d.x_ptr),
                static_cast<uint4*>(d.out_ptr),
                d.mat_f32_ptr,
                d.num_blocks,
                d.scale
            );
        } else {
            sm100_block_dense32_mma_kernel<T, false><<<blocks, 128, 0, stream>>>(
                static_cast<const uint4*>(d.x_ptr),
                static_cast<uint4*>(d.out_ptr),
                d.mat_f32_ptr,
                d.num_blocks,
                d.scale
            );
        }
        return cudaGetLastError();
    };
    if (d.dtype == DType::BF16) return launch_t.template operator()<__nv_bfloat16>();
    if (d.dtype == DType::FP16) return launch_t.template operator()<__half>();
    return cudaErrorNotSupported;
}

}  // namespace block_dense
}  // namespace fhad::sm100a
