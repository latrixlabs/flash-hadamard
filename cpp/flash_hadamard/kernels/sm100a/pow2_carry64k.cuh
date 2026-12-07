#pragma once
#include "pow2_packets.cuh"

namespace fhad::sm100a::rank_carry {
using namespace packets;

template<class T>
__device__ __forceinline__ uint32_t mul_t2(uint32_t x, uint32_t k_pair) {
    uint32_t y;
    if constexpr (std::is_same_v<T, __half>) {
        asm("mul.rn.f16x2 %0,%1,%2;" : "=r"(y) : "r"(x), "r"(k_pair));
    } else {
        asm("mul.rn.bf16x2 %0,%1,%2;" : "=r"(y) : "r"(x), "r"(k_pair));
    }
    return y;
}

template<class T>
__device__ __forceinline__ void bfly_t2(uint32_t& a, uint32_t& b) {
    uint32_t s, d;
    if constexpr (std::is_same_v<T, __half>) {
        asm("add.rn.f16x2 %0,%1,%2;" : "=r"(s) : "r"(a), "r"(b));
        asm("sub.rn.f16x2 %0,%1,%2;" : "=r"(d) : "r"(a), "r"(b));
    } else {
        asm("add.rn.bf16x2 %0,%1,%2;" : "=r"(s) : "r"(a), "r"(b));
        asm("sub.rn.bf16x2 %0,%1,%2;" : "=r"(d) : "r"(a), "r"(b));
    }
    a = s; b = d;
}

template<class T, int Div>
__device__ __forceinline__ constexpr uint32_t inv_pow2_pair() {
    if constexpr (std::is_same_v<T, __half>) {
        if constexpr (Div == 2) return 0x38003800u;       // 0.5
        else if constexpr (Div == 4) return 0x34003400u;  // 0.25
        else return 0x30003000u;                          // 0.125
    } else {
        if constexpr (Div == 2) return 0x3f003f00u;       // 0.5
        else if constexpr (Div == 4) return 0x3e803e80u;  // 0.25
        else return 0x3e003e00u;                          // 0.125
    }
}

// A warp owns a complete, contiguous H1024 using Tensor Core MMA (0 shuffles)
// and stores 4 full 512-byte unit-stride uint4 packets.
template<class T>
__device__ __forceinline__ void low_slab_reg(const uint4 (&in)[4], uint4* y, float scale, int l) {
    const uint4 h = matrix<T, true>(l), u = matrix<T, false>(l);
    float4 c[4], d[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint4 a = in[j];
        const float4 v = dot<T>(h, a.x, a.y), w = dot<T>(h, a.z, a.w);
        c[j] = dot<T>(u, pack_pair<T>(v.x, v.y), pack_pair<T>(w.x, w.y));
        d[j] = dot<T>(u, pack_pair<T>(v.z, v.w), pack_pair<T>(w.z, w.w));
    }
    outer_butterfly(c);
    outer_butterfly(d);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        y[j * 32 + l] = make_uint4(
            pack_pair<T>(c[j].x * scale, c[j].y * scale),
            pack_pair<T>(d[j].x * scale, d[j].y * scale),
            pack_pair<T>(c[j].z * scale, c[j].w * scale),
            pack_pair<T>(d[j].z * scale, d[j].w * scale)
        );
    }
}

template<class T>
__device__ __forceinline__ void low_slab_t(const uint4* s, uint4* y, float scale, int l) {
    uint4 in[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) in[j] = s[j * 32 + l];
    low_slab_reg<T>(in, y, scale, l);
}

// 16K: 256-thread (8-warp) uint2 (64-bit) loads, [16, 1024] -> 32 KiB SMEM (6 CTAs/SM),
// 1 barrier, 8 warps each running 2 Tensor Core H_1024 slabs (unit-stride 512B uint4 stores).
template<class T>
__global__ __launch_bounds__(256) void rank_pow2_16k_256(const uint2* x, uint4* y, float scale) {
    extern __shared__ uint4 mid[];  // 16 * 128 uint4 = 32 KiB
    const int t = threadIdx.x, w = t >> 5, l = t & 31;
    x += int64_t(blockIdx.x) * 4096 + t;
    y += int64_t(blockIdx.x) * 2048;
    auto sm = reinterpret_cast<uint2*>(mid);

    constexpr uint32_t kQ = inv_pow2_pair<T, 4>();
    uint2 v[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const uint2 a = x[j * 256];
        v[j] = make_uint2(mul_t2<T>(a.x, kQ), mul_t2<T>(a.y, kQ));
    }
    #pragma unroll
    for (int s = 1; s < 4; s <<= 1) {
        #pragma unroll
        for (int j = 0; j < 16; ++j) if (!(j & s)) {
            bfly_t2<T>(v[j].x, v[j + s].x);
            bfly_t2<T>(v[j].y, v[j + s].y);
        }
    }
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        v[j] = make_uint2(mul_t2<T>(v[j].x, kQ), mul_t2<T>(v[j].y, kQ));
    }
    #pragma unroll
    for (int s = 4; s < 16; s <<= 1) {
        #pragma unroll
        for (int j = 0; j < 16; ++j) if (!(j & s)) {
            bfly_t2<T>(v[j].x, v[j + s].x);
            bfly_t2<T>(v[j].y, v[j + s].y);
        }
    }
    #pragma unroll
    for (int j = 0; j < 16; ++j) sm[j * 256 + t] = v[j];
    __syncthreads();

    #pragma unroll
    for (int j = w; j < 16; j += 8) {
        low_slab_t<T>(mid + j * 128, y + j * 128, scale, l);
    }
}

// 32K: 512-thread (16-warp) [32, 1024] -> 64 KiB SMEM (3 CTAs/SM = 75% occupancy),
// verified 6,890 GB/s (103.2% D2D) on live B200
template<class T>
__global__ __launch_bounds__(512) void rank_pow2_32k_512(const uint32_t* x, uint4* y, float scale) {
    extern __shared__ uint4 mid[];  // 32 * 128 uint4 = 64 KiB
    const int t = threadIdx.x, w = t >> 5, l = t & 31;
    x += int64_t(blockIdx.x) * 16384 + t;
    y += int64_t(blockIdx.x) * 4096;
    auto sm = reinterpret_cast<uint32_t*>(mid);

    constexpr uint32_t kPre = inv_pow2_pair<T, 8>();
    constexpr uint32_t kMid = inv_pow2_pair<T, 4>();
    uint32_t v[32];
    #pragma unroll
    for (int j = 0; j < 32; ++j) v[j] = mul_t2<T>(x[j * 512], kPre);
    #pragma unroll
    for (int s = 1; s < 8; s <<= 1) {
        #pragma unroll
        for (int j = 0; j < 32; ++j) if (!(j & s)) bfly_t2<T>(v[j], v[j + s]);
    }
    #pragma unroll
    for (int j = 0; j < 32; ++j) v[j] = mul_t2<T>(v[j], kMid);
    #pragma unroll
    for (int s = 8; s < 32; s <<= 1) {
        #pragma unroll
        for (int j = 0; j < 32; ++j) if (!(j & s)) bfly_t2<T>(v[j], v[j + s]);
    }
    #pragma unroll
    for (int j = 0; j < 32; ++j) sm[j * 512 + t] = v[j];
    __syncthreads();

    #pragma unroll
    for (int j = w; j < 32; j += 16) {
        low_slab_t<T>(mid + j * 128, y + j * 128, scale, l);
    }
}

// 64K: 512-thread (16-warp) [32, 2048] with 64-bit uint2 coalesced loads -> 128 KiB SMEM, 0 spills
template<class T>
__global__ __launch_bounds__(512) void rank_pow2_64k_512(const uint2* x, uint4* y, float scale) {
    extern __shared__ uint4 mid[];  // 32 * 256 uint4 = 128 KiB
    const int t = threadIdx.x, w = t >> 5, l = t & 31;
    x += int64_t(blockIdx.x) * 16384 + t;
    y += int64_t(blockIdx.x) * 8192;
    auto sm = reinterpret_cast<uint2*>(mid);

    constexpr uint32_t kPre  = inv_pow2_pair<T, 8>();
    constexpr uint32_t kMid  = inv_pow2_pair<T, 4>();
    constexpr uint32_t kHalf = inv_pow2_pair<T, 2>();

    uint2 v[32];
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        const uint2 a = x[j * 512];
        v[j] = make_uint2(mul_t2<T>(a.x, kPre), mul_t2<T>(a.y, kPre));
    }
    #pragma unroll
    for (int s = 1; s < 8; s <<= 1) {
        #pragma unroll
        for (int j = 0; j < 32; ++j) if (!(j & s)) {
            bfly_t2<T>(v[j].x, v[j + s].x);
            bfly_t2<T>(v[j].y, v[j + s].y);
        }
    }
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        v[j] = make_uint2(mul_t2<T>(v[j].x, kMid), mul_t2<T>(v[j].y, kMid));
    }
    #pragma unroll
    for (int s = 8; s < 32; s <<= 1) {
        #pragma unroll
        for (int j = 0; j < 32; ++j) if (!(j & s)) {
            bfly_t2<T>(v[j].x, v[j + s].x);
            bfly_t2<T>(v[j].y, v[j + s].y);
        }
    }
    #pragma unroll
    for (int j = 0; j < 32; ++j) sm[j * 512 + t] = v[j];
    __syncthreads();

    const uint4 hm = matrix<T, true>(l), um = matrix<T, false>(l);
    const uint2 h_ps = make_uint2(hm.x, hm.w), u_ps = make_uint2(um.x, um.w);
    #pragma unroll
    for (int r = w; r < 32; r += 16) {
        const uint4* row_s = mid + r * 256;
        uint4* row_y = y + r * 256;
        #pragma unroll 1
        for (int half_idx = 0; half_idx < 2; ++half_idx) {
            float4 c[4], d[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint4 a = row_s[j * 32 + l];
                uint4 b = row_s[(j + 4) * 32 + l];
                a.x = mul_t2<T>(a.x, kHalf); b.x = mul_t2<T>(b.x, kHalf); bfly_t2<T>(a.x, b.x);
                a.y = mul_t2<T>(a.y, kHalf); b.y = mul_t2<T>(b.y, kHalf); bfly_t2<T>(a.y, b.y);
                a.z = mul_t2<T>(a.z, kHalf); b.z = mul_t2<T>(b.z, kHalf); bfly_t2<T>(a.z, b.z);
                a.w = mul_t2<T>(a.w, kHalf); b.w = mul_t2<T>(b.w, kHalf); bfly_t2<T>(a.w, b.w);
                const uint4 in = half_idx ? b : a;
                const float4 v0 = mma_m16n8k16_zero<T>(h_ps, in.x, in.y);
                const float4 w0 = mma_m16n8k16_zero<T>(h_ps, in.z, in.w);
                c[j] = mma_m16n8k16_zero<T>(u_ps, pack_pair<T>(v0.x, v0.y), pack_pair<T>(w0.x, w0.y));
                d[j] = mma_m16n8k16_zero<T>(u_ps, pack_pair<T>(v0.z, v0.w), pack_pair<T>(w0.z, w0.w));
            }
            outer_butterfly(c);
            outer_butterfly(d);
            uint4* dst_y = row_y + half_idx * 128;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                dst_y[j * 32 + l] = make_uint4(
                    pack_pair<T>(c[j].x * scale, c[j].y * scale),
                    pack_pair<T>(d[j].x * scale, d[j].y * scale),
                    pack_pair<T>(c[j].z * scale, c[j].w * scale),
                    pack_pair<T>(d[j].z * scale, d[j].w * scale)
                );
            }
        }
    }
}

template<class T, int N>
cudaError_t launch_rank(const HadamardPow2Desc& d, cudaStream_t stream) {
    if (d.rows > INT32_MAX) return cudaErrorNotSupported;
    constexpr int bytes = N * int(sizeof(T));  // 32 / 64 / 128 KiB <= 224 KiB B200 SMEM
    if constexpr (N == 16384) {
        rank_pow2_16k_256<T><<<int(d.rows), 256, bytes, stream>>>(
            static_cast<const uint2*>(d.x_ptr), static_cast<uint4*>(d.out_ptr), d.scale * 256.f);
        return cudaGetLastError();
    } else if constexpr (N == 32768) {
        auto err = cudaFuncSetAttribute(rank_pow2_32k_512<T>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
        if (err != cudaSuccess) return err;
        rank_pow2_32k_512<T><<<int(d.rows), 512, bytes, stream>>>(
            static_cast<const uint32_t*>(d.x_ptr), static_cast<uint4*>(d.out_ptr), d.scale * 512.f);
        return cudaGetLastError();
    } else {
        auto err = cudaFuncSetAttribute(rank_pow2_64k_512<T>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
        if (err != cudaSuccess) return err;
        rank_pow2_64k_512<T><<<int(d.rows), 512, bytes, stream>>>(
            static_cast<const uint2*>(d.x_ptr), static_cast<uint4*>(d.out_ptr), d.scale * 1024.f);
        return cudaGetLastError();
    }
}

} // namespace fhad::sm100a::rank_carry
