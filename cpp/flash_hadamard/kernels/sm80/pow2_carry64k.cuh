// Ampere (sm_80 A100 164 KiB SMEM & sm_86 GA102 99 KiB SMEM) full-sector coalesced uint4
// single-pass BF16 & FP16 rank-first kernels for 16K, 32K, and 64K.
// Zero f32x2 (SM100+) and zero bf16x2 ALU (SM90+); eliminates half-sector ECC RMW on A40 & A100
#pragma once
#include "pow2_packets.cuh"

namespace fhad::sm80::rank_carry {
using namespace packets;

__device__ __forceinline__ void store_u4_cs(uint4* dst, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 :
                 : "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

template <class T, bool Streaming = true>
__device__ __forceinline__ void low_slab_u4(const uint4* __restrict__ s, uint4* __restrict__ y, float scale, int l) {
    const uint4 h = matrix<T, true>(l);
    const uint4 u = matrix<T, false>(l);
    float4 c[4], d[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint4 a = s[j * 32 + l];
        const float4 v = dot<T>(h, a.x, a.y);
        const float4 w = dot<T>(h, a.z, a.w);
        c[j] = dot<T>(u, pack_pair<T>(v.x, v.y), pack_pair<T>(w.x, w.y));
        d[j] = dot<T>(u, pack_pair<T>(v.z, v.w), pack_pair<T>(w.z, w.w));
    }
    outer_butterfly(c);
    outer_butterfly(d);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint4 out_v = make_uint4(
            pack_pair<T>(c[j].x * scale, c[j].y * scale),
            pack_pair<T>(d[j].x * scale, d[j].y * scale),
            pack_pair<T>(c[j].z * scale, c[j].w * scale),
            pack_pair<T>(d[j].z * scale, d[j].w * scale)
        );
        if constexpr (Streaming) store_u4_cs(y + j * 32 + l, out_v);
        else y[j * 32 + l] = out_v;
    }
}

__device__ __forceinline__ uint32_t mul_f16x2(uint32_t x, uint32_t k_pair) {
    uint32_t y;
    asm("mul.rn.f16x2 %0,%1,%2;" : "=r"(y) : "r"(x), "r"(k_pair));
    return y;
}

__device__ __forceinline__ void bfly_f16x2(uint32_t& a, uint32_t& b) {
    uint32_t s, d;
    asm("add.rn.f16x2 %0,%1,%2;" : "=r"(s) : "r"(a), "r"(b));
    asm("sub.rn.f16x2 %0,%1,%2;" : "=r"(d) : "r"(a), "r"(b));
    a = s;
    b = d;
}

// ---------------------------------------------------------------------------
// 1. Full-sector uint4 16K: 256 threads, 32 KiB SMEM (1 barrier, 2 slabs/warp).
//    FP16 uses native Ampere f16x2; BF16 uses pure FP32 float2 (32 regs -> 0 spills).
// ---------------------------------------------------------------------------
template <class T>
__global__ __launch_bounds__(256) void rank_pow2_16k_256(
    const uint2* __restrict__ x,
    uint4* __restrict__ y,
    float scale
) {
    extern __shared__ uint4 mid[];  // 16 * 128 uint4 = 32 KiB
    const int t = threadIdx.x, w = t >> 5, l = t & 31;
    x += int64_t(blockIdx.x) * 4096 + t;
    y += int64_t(blockIdx.x) * 2048;
    auto sm = reinterpret_cast<uint2*>(mid);

    if constexpr (std::is_same_v<T, __half>) {
        constexpr uint32_t kQ = 0x34003400u;  // 0.25 in f16x2
        uint2 v[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint2 a = x[j * 256];
            v[j] = make_uint2(mul_f16x2(a.x, kQ), mul_f16x2(a.y, kQ));
        }
        #pragma unroll
        for (int s = 1; s < 4; s <<= 1) {
            #pragma unroll
            for (int j = 0; j < 16; ++j) if (!(j & s)) {
                bfly_f16x2(v[j].x, v[j + s].x);
                bfly_f16x2(v[j].y, v[j + s].y);
            }
        }
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            v[j] = make_uint2(mul_f16x2(v[j].x, kQ), mul_f16x2(v[j].y, kQ));
        }
        #pragma unroll
        for (int s = 4; s < 16; s <<= 1) {
            #pragma unroll
            for (int j = 0; j < 16; ++j) if (!(j & s)) {
                bfly_f16x2(v[j].x, v[j + s].x);
                bfly_f16x2(v[j].y, v[j + s].y);
            }
        }
        #pragma unroll
        for (int j = 0; j < 16; ++j) sm[j * 256 + t] = v[j];
    } else {
        float4 v[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint2 a = x[j * 256];
            const float2 p0 = unpack_pair<T>(a.x);
            const float2 p1 = unpack_pair<T>(a.y);
            v[j] = make_float4(p0.x * (1.f / 16.f), p0.y * (1.f / 16.f),
                               p1.x * (1.f / 16.f), p1.y * (1.f / 16.f));
        }
        outer_butterfly(v);
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            sm[j * 256 + t] = make_uint2(pack_pair<T>(v[j].x, v[j].y), pack_pair<T>(v[j].z, v[j].w));
        }
    }
    __syncthreads();

    #pragma unroll
    for (int j = w; j < 16; j += 8) {
        low_slab_u4<T, false>(mid + j * 128, y + j * 128, scale, l);
    }
}

// ---------------------------------------------------------------------------
// 2. Full-sector uint4 32K: 512 threads, 64 KiB SMEM (1 barrier, 2 slabs/warp).
//    FP16 uses native Ampere f16x2; BF16 uses pure FP32 float2 (64 regs -> 0 spills).
// ---------------------------------------------------------------------------
template <class T>
__global__ __launch_bounds__(512) void rank_pow2_32k_512(
    const uint32_t* __restrict__ x,
    uint4* __restrict__ y,
    float scale
) {
    extern __shared__ uint4 mid[];  // 32 * 128 uint4 = 64 KiB
    const int t = threadIdx.x, w = t >> 5, l = t & 31;
    x += int64_t(blockIdx.x) * 16384 + t;
    y += int64_t(blockIdx.x) * 4096;
    auto sm = reinterpret_cast<uint32_t*>(mid);

    if constexpr (std::is_same_v<T, __half>) {
        constexpr uint32_t kPre = 0x30003000u;  // 0.125 in f16x2
        constexpr uint32_t kMid = 0x34003400u;  // 0.25  in f16x2
        uint32_t v[32];
        #pragma unroll
        for (int j = 0; j < 32; ++j) v[j] = mul_f16x2(x[j * 512], kPre);
        #pragma unroll
        for (int s = 1; s < 8; s <<= 1) {
            #pragma unroll
            for (int j = 0; j < 32; ++j) if (!(j & s)) bfly_f16x2(v[j], v[j + s]);
        }
        #pragma unroll
        for (int j = 0; j < 32; ++j) v[j] = mul_f16x2(v[j], kMid);
        #pragma unroll
        for (int s = 8; s < 32; s <<= 1) {
            #pragma unroll
            for (int j = 0; j < 32; ++j) if (!(j & s)) bfly_f16x2(v[j], v[j + s]);
        }
        #pragma unroll
        for (int j = 0; j < 32; ++j) sm[j * 512 + t] = v[j];
    } else {
        float2 v[32];
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            const float2 a = unpack_pair<T>(x[j * 512]);
            v[j] = make_float2(a.x * (1.f / 32.f), a.y * (1.f / 32.f));
        }
        #pragma unroll
        for (int s = 1; s < 32; s <<= 1) {
            #pragma unroll
            for (int j = 0; j < 32; ++j) if (!(j & s)) {
                const float2 a = v[j], b = v[j + s];
                v[j]     = make_float2(a.x + b.x, a.y + b.y);
                v[j + s] = make_float2(a.x - b.x, a.y - b.y);
            }
        }
        #pragma unroll
        for (int j = 0; j < 32; ++j) sm[j * 512 + t] = pack_pair<T>(v[j].x, v[j].y);
    }
    __syncthreads();

    #pragma unroll
    for (int j = w; j < 32; j += 16) {
        low_slab_u4<T, false>(mid + j * 128, y + j * 128, scale, l);
    }
}

// ---------------------------------------------------------------------------
// 3. BF16 65536: 256 threads, pure FP32 float2 H_64 (zero bf16x2/f32x2 PTX).
//    S=64 -> 128 KiB SMEM (1 barrier, 0 carry regs) on A100 sm_80.
//    S=48 ->  96 KiB SMEM (2 passes, 32 carry regs) on GA102 sm_86.
// ---------------------------------------------------------------------------
template <int S>
__global__ __launch_bounds__(256) void bf_carry64(
    const uint32_t* __restrict__ x,
    uint4* __restrict__ y,
    float scale
) {
    using T = __nv_bfloat16;
    static_assert(S == 48 || S == 64);
    extern __shared__ uint4 mid[];
    auto sm = reinterpret_cast<uint32_t*>(mid);
    const int t = threadIdx.x;
    const int w = t >> 5;
    const int l = t & 31;
    x += int64_t(blockIdx.x) * 32768 + t;
    y += int64_t(blockIdx.x) * 8192;

    uint32_t carry[2][S == 64 ? 1 : (64 - S)];
    #pragma unroll 1
    for (int q = 0; q < 2; ++q) {
        float2 v[64];
        #pragma unroll
        for (int j = 0; j < 64; ++j) {
            const float2 a = unpack_pair<T>(x[j * 512 + q * 256]);
            v[j] = make_float2(a.x * (1.f / 64.f), a.y * (1.f / 64.f));
        }
        #pragma unroll
        for (int k = 1; k < 64; k <<= 1) {
            #pragma unroll
            for (int j = 0; j < 64; ++j) {
                if (!(j & k)) {
                    const float2 a = v[j], b = v[j + k];
                    v[j]     = make_float2(a.x + b.x, a.y + b.y);
                    v[j + k] = make_float2(a.x - b.x, a.y - b.y);
                }
            }
        }
        #pragma unroll
        for (int j = 0; j < S; ++j) {
            sm[j * 512 + q * 256 + t] = pack_pair<T>(v[j].x, v[j].y);
        }
        if constexpr (S < 64) {
            #pragma unroll
            for (int j = S; j < 64; ++j) {
                carry[q][j - S] = pack_pair<T>(v[j].x, v[j].y);
            }
        }
    }
    __syncthreads();

    #pragma unroll
    for (int j = w; j < S; j += 8) {
        low_slab_u4<T, true>(mid + j * 128, y + j * 128, scale, l);
    }

    if constexpr (S < 64) {
        __syncthreads();
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
            #pragma unroll
            for (int j = 0; j < 64 - S; ++j) {
                sm[j * 512 + q * 256 + t] = carry[q][j];
            }
        }
        __syncthreads();
        #pragma unroll
        for (int j = w; j < 64 - S; j += 8) {
            low_slab_u4<T, true>(mid + j * 128, y + (S + j) * 128, scale, l);
        }
    }
}

// ---------------------------------------------------------------------------
// 4. FP16 65536: 512 threads (16 warps/SM), native Ampere f16x2 H_64 + MMA H_1024.
// ---------------------------------------------------------------------------
template <int S>
__global__ __launch_bounds__(512) void fp16_rank_64k_512(
    const uint32_t* __restrict__ x,
    uint4* __restrict__ y,
    float scale
) {
    using T = __half;
    static_assert(S == 48 || S == 64);
    extern __shared__ uint4 mid[];
    auto sm = reinterpret_cast<uint32_t*>(mid);
    const int t = threadIdx.x;
    const int w = t >> 5;
    const int l = t & 31;
    x += int64_t(blockIdx.x) * 32768 + t;
    y += int64_t(blockIdx.x) * 8192;

    constexpr uint32_t kInv8 = 0x30003000u;
    uint32_t v[64];
    #pragma unroll
    for (int j = 0; j < 64; ++j) v[j] = mul_f16x2(x[j * 512], kInv8);
    #pragma unroll
    for (int s = 1; s < 8; s <<= 1) {
        #pragma unroll
        for (int j = 0; j < 64; ++j) if (!(j & s)) bfly_f16x2(v[j], v[j + s]);
    }
    #pragma unroll
    for (int j = 0; j < 64; ++j) v[j] = mul_f16x2(v[j], kInv8);
    #pragma unroll
    for (int s = 8; s < 64; s <<= 1) {
        #pragma unroll
        for (int j = 0; j < 64; ++j) if (!(j & s)) bfly_f16x2(v[j], v[j + s]);
    }

    uint32_t carry[S == 64 ? 1 : (64 - S)];
    #pragma unroll
    for (int j = 0; j < S; ++j) sm[j * 512 + t] = v[j];
    if constexpr (S < 64) {
        #pragma unroll
        for (int j = S; j < 64; ++j) carry[j - S] = v[j];
    }
    __syncthreads();

    #pragma unroll
    for (int r = w; r < S; r += 16) {
        low_slab_u4<T, true>(mid + r * 128, y + r * 128, scale, l);
    }

    if constexpr (S < 64) {
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < 64 - S; ++j) sm[j * 512 + t] = carry[j];
        __syncthreads();
        low_slab_u4<T, true>(mid + w * 128, y + (S + w) * 128, scale, l);
    }
}

template <class T>
inline cudaError_t launch_16k(const HadamardPow2Desc& d, cudaStream_t stream) {
    if (d.rows > INT32_MAX) return cudaErrorNotSupported;
    constexpr int bytes = 16384 * int(sizeof(T));  // 32 KiB
    cudaFuncSetAttribute(rank_pow2_16k_256<T>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    rank_pow2_16k_256<T><<<int(d.rows), 256, bytes, stream>>>(
        static_cast<const uint2*>(d.x_ptr), static_cast<uint4*>(d.out_ptr), d.scale * 256.f);
    return cudaGetLastError();
}

template <class T>
inline cudaError_t launch_32k(const HadamardPow2Desc& d, cudaStream_t stream) {
    if (d.rows > INT32_MAX) return cudaErrorNotSupported;
    constexpr int bytes = 32768 * int(sizeof(T));  // 64 KiB
    auto err = cudaFuncSetAttribute(rank_pow2_32k_512<T>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (err != cudaSuccess) return err;
    cudaFuncSetAttribute(rank_pow2_32k_512<T>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    rank_pow2_32k_512<T><<<int(d.rows), 512, bytes, stream>>>(
        static_cast<const uint32_t*>(d.x_ptr), static_cast<uint4*>(d.out_ptr), d.scale * 512.f);
    return cudaGetLastError();
}

template <class T>
inline cudaError_t launch(const HadamardPow2Desc& d, cudaStream_t stream) {
    if (d.rows > INT32_MAX) return cudaErrorNotSupported;
    const bool use_128k = sm80_has_128k_smem();
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        if (use_128k) {
            constexpr int bytes = 64 * 1024 * 2;
            auto err = cudaFuncSetAttribute(bf_carry64<64>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
            if (err != cudaSuccess) return err;
            bf_carry64<64><<<int(d.rows), 256, bytes, stream>>>(
                static_cast<const uint32_t*>(d.x_ptr), static_cast<uint4*>(d.out_ptr), d.scale * 1024.f);
            return cudaGetLastError();
        } else {
            constexpr int bytes = 48 * 1024 * 2;
            auto err = cudaFuncSetAttribute(bf_carry64<48>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
            if (err != cudaSuccess) return err;
            bf_carry64<48><<<int(d.rows), 256, bytes, stream>>>(
                static_cast<const uint32_t*>(d.x_ptr), static_cast<uint4*>(d.out_ptr), d.scale * 1024.f);
            return cudaGetLastError();
        }
    } else {
        if (use_128k) {
            constexpr int bytes = 64 * 1024 * 2;
            auto err = cudaFuncSetAttribute(fp16_rank_64k_512<64>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
            if (err != cudaSuccess) return err;
            fp16_rank_64k_512<64><<<int(d.rows), 512, bytes, stream>>>(
                static_cast<const uint32_t*>(d.x_ptr), static_cast<uint4*>(d.out_ptr), d.scale * 1024.f);
            return cudaGetLastError();
        } else {
            constexpr int bytes = 48 * 1024 * 2;
            auto err = cudaFuncSetAttribute(fp16_rank_64k_512<48>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
            if (err != cudaSuccess) return err;
            fp16_rank_64k_512<48><<<int(d.rows), 512, bytes, stream>>>(
                static_cast<const uint32_t*>(d.x_ptr), static_cast<uint4*>(d.out_ptr), d.scale * 1024.f);
            return cudaGetLastError();
        }
    }
}

}  // namespace fhad::sm80::rank_carry
