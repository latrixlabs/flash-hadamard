// Ampere (sm_80 / sm_86) single-CTA Tensor Core Kronecker transforms.
// Strictly cluster-free, zero TMA (cp.async.bulk), zero FP64 dependency, <= 96 KiB SMEM.
#pragma once
#include "mma_primitives.cuh"

namespace fhad::sm80::kron {

template<class T, int N, bool First>
__device__ __forceinline__ uint4 sylvester(int lane) {
    constexpr int keep = First ? 0 : (N == 64 ? 6 : (N == 128 ? 4 : 0));
    constexpr float mag = First ? (1.f / 16.f) : (16.f / N);
    unsigned m = lane / 4, k = (lane % 4) * 2;
    unsigned neg = (__popc(m & k & ~keep) & 1) * 0x80008000u;
    unsigned p = pack_pair<T>(mag, mag) ^ neg ^ ((m & 1u) << 31);
    unsigned s = p ^ 0x80008000u;
    if constexpr (keep != 0) if ((m ^ k) & keep) p = s = 0;
    return make_uint4(p, p, p, s);
}

template<class T>
__device__ __forceinline__ float4 mult(uint4 a, unsigned b0, unsigned b1, float4 c = {}) {
    return mma_m16n8k16<T>(a.x, a.y, a.z, a.w, b0, b1, c);
}

__device__ __forceinline__ void radix2(float& a, float& b) {
    float sum = a + b, dif = a - b;
    a = sum;
    b = dif;
}

template<int N>
__device__ __forceinline__ int address(int c, int packet) {
    return (c * (N / 8) + packet) ^ ((c & 7) * 4);
}

template<class T, int Q, int N, int Warps>
__device__ __forceinline__ void inner_packets(const uint4* x, unsigned* shared) {
    constexpr int P = N > 256 ? N / 256 : 1;
    constexpr int plane = Q * (N / 8);
    constexpr int tiles = plane / (32 * P);
    static_assert(plane % (32 * P) == 0 && N >= 64);
    int lane = threadIdx.x % 32;
    uint4 h0 = sylvester<T, N, true>(lane), h1 = sylvester<T, N, false>(lane);
    #pragma unroll 1
    for (int start = 0; start < tiles; start += Warps) {
        int tile = start + threadIdx.x / 32;
        if (tile >= tiles) break;
        int off = tile * (32 * P) + lane;
        float4 a[P], b[P];
        #pragma unroll
        for (int i = 0; i < P; i++) {
            uint4 p = x[off + i * 32];
            float4 u = mult<T>(h0, p.x, p.y), v = mult<T>(h0, p.z, p.w);
            a[i] = mult<T>(h1, pack_pair<T>(u.x, u.y), pack_pair<T>(v.x, v.y));
            b[i] = mult<T>(h1, pack_pair<T>(u.z, u.w), pack_pair<T>(v.z, v.w));
        }
        #pragma unroll
        for (int s = 1; s < P; s *= 2) {
            #pragma unroll
            for (int i = 0; i < P; i++) if (!(i & s)) {
                radix2(a[i].x, a[i + s].x); radix2(a[i].y, a[i + s].y);
                radix2(a[i].z, a[i + s].z); radix2(a[i].w, a[i + s].w);
                radix2(b[i].x, b[i + s].x); radix2(b[i].y, b[i + s].y);
                radix2(b[i].z, b[i + s].z); radix2(b[i].w, b[i + s].w);
            }
        }
        #pragma unroll
        for (int i = 0; i < P; i++) {
            int j = off + i * 32;
            int dst = address<N>(j / (N / 8), j % (N / 8));
            shared[dst]             = pack_pair<T>(a[i].x, a[i].y);
            shared[dst + plane]     = pack_pair<T>(b[i].x, b[i].y);
            shared[dst + plane * 2] = pack_pair<T>(a[i].z, a[i].w);
            shared[dst + plane * 3] = pack_pair<T>(b[i].z, b[i].w);
        }
    }
}

template<int Q>
__device__ __forceinline__ unsigned hpair(const uint16_t* h, int m, int k, bool tr) {
    static_assert(Q % 2 == 0);
    if (m >= Q || k >= Q) return 0;
    if (!tr) return *reinterpret_cast<const unsigned*>(h + m * Q + k);
    return unsigned(h[k * Q + m]) | (unsigned(h[(k + 1) * Q + m]) << 16);
}

__device__ __forceinline__ uint4 load_transposed(const unsigned* p) {
    uint4 b;
    unsigned addr = uint32_t(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared::cta.b16 {%0,%1,%2,%3},[%4];"
        : "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w) : "r"(addr) : "memory");
    return b;
}

template<class T, bool Hi>
__device__ __forceinline__ uint4 pack_result(const float4 (&c)[4], float scale) {
    unsigned v[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        v[i] = Hi ? pack_pair<T>(c[i].z * scale, c[i].w * scale)
                  : pack_pair<T>(c[i].x * scale, c[i].y * scale);
    }
    return make_uint4(v[0], v[1], v[2], v[3]);
}

template<class T, int Q, int N, int S, int J, bool Persist>
__global__ __launch_bounds__(32 * ((Q + 15) / 16) * S) void native_rows(
    const uint4* x, uint4* y, const uint16_t* h, bool tr, float scale,
    int64_t rows, int64_t xs, int64_t ys
) {
    constexpr int K = (Q + 15) / 16, W = K * S, pitch = N / 8, plane = Q * pitch;
    static_assert(Q % 4 == 0 && N % (32 * S * J) == 0 && W <= 32);
    extern __shared__ __align__(16) unsigned packet_s[];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int m = (warp / S) * 16 + lane / 4, t = lane % 4;

    uint4 weights[K];
    #pragma unroll
    for (int i = 0; i < K; i++) {
        int k = i * 16 + 2 * t;
        weights[i] = make_uint4(
            hpair<Q>(h, m, k, tr), hpair<Q>(h, m + 8, k, tr),
            hpair<Q>(h, m, k + 8, tr), hpair<Q>(h, m + 8, k + 8, tr)
        );
    }
    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        inner_packets<T, Q, N, W>(x + row * xs, packet_s);
        __syncthreads();  // complete row read -> in-place safe
        #pragma unroll 1
        for (int start = 0; start < N / (32 * J); start += S) {
            int strip = start + warp % S;
            float4 d[J][4] = {};
            #pragma unroll
            for (int i = 0; i < K; i++) {
                int k = min(i * 16 + (lane % 16), Q - 1);
                #pragma unroll
                for (int j = 0; j < J; j++) {
                    auto ptr = packet_s + address<N>(k, (strip * J + j) * 4) + (lane / 16) * plane;
                    uint4 u = load_transposed(ptr), v = load_transposed(ptr + 2 * plane);
                    d[j][0] = mult<T>(weights[i], u.x, u.y, d[j][0]);
                    d[j][1] = mult<T>(weights[i], u.z, u.w, d[j][1]);
                    d[j][2] = mult<T>(weights[i], v.x, v.y, d[j][2]);
                    d[j][3] = mult<T>(weights[i], v.z, v.w, d[j][3]);
                }
            }
            #pragma unroll
            for (int j = 0; j < J; j++) {
                auto dest = y + row * ys + (strip * J + j) * 4 + t;
                if (m < Q) dest[m * pitch] = pack_result<T, false>(d[j], scale);
                if (m + 8 < Q) dest[(m + 8) * pitch] = pack_result<T, true>(d[j], scale);
            }
        }
        if constexpr (!Persist) break;
        else __syncthreads();
    }
}

template<class T, int Q, int N, int S, int J = 1, bool Persist = false>
cudaError_t native(const HadamardKronDesc& d, cudaStream_t stream) {
    constexpr int bytes = Q * N * int(sizeof(T));
    constexpr int threads = 32 * ((Q + 15) / 16) * S;
    static_assert(bytes <= 96 * 1024);
    auto kernel = native_rows<T, Q, N, S, J, Persist>;
    if constexpr (bytes > 48 * 1024) {
        auto e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
        if (e != cudaSuccess) return e;
    }
    int grid = int(d.rows);
    if constexpr (Persist) {
        int dev, sms, occ;
        auto err = cudaGetDevice(&dev); if (err != cudaSuccess) return err;
        err = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev); if (err != cudaSuccess) return err;
        err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kernel, threads, bytes); if (err != cudaSuccess) return err;
        if (occ > 0 && grid > occ * sms) grid = occ * sms;
    }
    kernel<<<grid, threads, bytes, stream>>>(
        static_cast<const uint4*>(d.x_ptr), static_cast<uint4*>(d.out_ptr),
        static_cast<const uint16_t*>(d.hq_native_ptr), d.transpose, d.scale * N,
        d.rows, d.x_row_stride / 8, d.out_row_stride / 8
    );
    return cudaGetLastError();
}

}  // namespace fhad::sm80::kron
