// Ampere (sm_80 / sm_86) full-sector (64B per 4 lanes = 2 full 32B sectors) Tensor Core MMA
// pow2 kernels for N in {4096, 8192}. Eliminates half-sector ECC RMW amplification on A40 & A100
#pragma once
#include "pow2_packets.cuh"

namespace fhad::sm80::packets {

template<class T, int N>
__global__ __launch_bounds__(256) void sector_pow2(const uint4* x, uint4* y, float scale) {
    static_assert(N == 4096 || N == 8192);
    constexpr int P = N / 4096;          // 1 or 2
    constexpr int kRows = N / 256;       // 16 or 32
    constexpr int kSmemU4 = N / 8;       // 512 or 1024
    __shared__ uint4 mid[kSmemU4];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int a = lane >> 2, b = lane & 3;
    const uint4 h0 = matrix<T, true>(lane), h1 = matrix<T, false>(lane);
    x += int64_t(blockIdx.x) * kSmemU4;
    y += int64_t(blockIdx.x) * kSmemU4;

    #pragma unroll
    for (int i = 0; i < kRows / 8; ++i) {
        const int m = i * 8 + warp;
        const uint4 v = low_packet<T>(x[32 * m + lane], h0);
        const int packet = m * 32 + (a ^ (m & 7));
        unsigned* dst = reinterpret_cast<unsigned*>(mid) + 4 * packet + b;
        dst[0] = v.x; dst[32] = v.y; dst[64] = v.z; dst[96] = v.w;
    }
    __syncthreads();

    float4 c[4][P];
    #pragma unroll
    for (int j = 0; j < P; ++j) {
        const int m = j * 16 + (lane & 15);
        #pragma unroll
        for (int k = 0; k < 4; k += 2) {
            const int off = m * 32 + (warp ^ (m & 7)) + 8 * (k + (lane >> 4));
            const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(mid + off));
            uint4 q;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared::cta.b16 {%0,%1,%2,%3},[%4];"
                : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w) : "r"(addr));
            c[k][j] = dot<T>(h1, q.x, q.y);
            c[k + 1][j] = dot<T>(h1, q.z, q.w);
        }
    }
    if constexpr (P > 1) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) outer_butterfly(c[k]);
    }
    #pragma unroll
    for (int j = 0; j < P; ++j) {
        unsigned lo[4], up[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            lo[k] = pack_pair<T>(c[k][j].x * scale, c[k][j].y * scale);
            up[k] = pack_pair<T>(c[k][j].z * scale, c[k][j].w * scale);
        }
        const int off = (16 * j + (lane >> 2)) * 32 + 4 * warp + (lane & 3);
        y[off] = make_uint4(lo[0], lo[1], lo[2], lo[3]);
        y[off + 256] = make_uint4(up[0], up[1], up[2], up[3]);
    }
}

template<class T, int N = 8192>
cudaError_t sector(const HadamardPow2Desc& d, cudaStream_t stream) {
    if (d.rows > INT32_MAX) return cudaErrorNotSupported;
    sector_pow2<T, N><<<int(d.rows), 256, 0, stream>>>(
        static_cast<const uint4*>(d.x_ptr), static_cast<uint4*>(d.out_ptr), d.scale * 256.f);
    return cudaGetLastError();
}

}  // namespace fhad::sm80::packets
