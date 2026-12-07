// Standalone C++20/CUDA ncu-ready micro-benchmark for flash-hadamard (zero Python overhead).
#include "flash_hadamard/api.h"
#include "flash_hadamard/catalog_tables.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <vector>

#define CHECK_CUDA(expr)                                                                     \
    do {                                                                                     \
        cudaError_t _e = (expr);                                                             \
        if (_e != cudaSuccess) {                                                             \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,               \
                         cudaGetErrorString(_e));                                            \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

template <typename Fn>
static float measure_us(
    Fn&& fn,
    int warmup = 10,
    int trials = 7,
    int iters = 30,
    void* d_flush = nullptr,
    size_t flush_bytes = 0
) {
    for (int i = 0; i < warmup; ++i) fn();
    CHECK_CUDA(cudaDeviceSynchronize());
    cudaEvent_t s, e;
    CHECK_CUDA(cudaEventCreate(&s));
    CHECK_CUDA(cudaEventCreate(&e));
    std::vector<float> samples(trials);
    for (int t = 0; t < trials; ++t) {
        if (d_flush && flush_bytes > 0) {
            CHECK_CUDA(cudaMemsetAsync(d_flush, 0, flush_bytes, nullptr));
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaEventRecord(s));
        for (int i = 0; i < iters; ++i) fn();
        CHECK_CUDA(cudaEventRecord(e));
        CHECK_CUDA(cudaEventSynchronize(e));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, s, e));
        samples[t] = ms * 1e3f / float(iters);
    }
    CHECK_CUDA(cudaEventDestroy(s));
    CHECK_CUDA(cudaEventDestroy(e));
    std::sort(samples.begin(), samples.end());
    return samples[trials / 2];
}

int main() {
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    const size_t l2_bytes = size_t(prop.l2CacheSize);
    const size_t flush_bytes = std::max<size_t>(128ULL << 20, 2ULL * l2_bytes);
    const size_t kBytes = (l2_bytes >= (180ULL << 20))
                              ? (1024ULL << 20)
                              : ((l2_bytes >= (112ULL << 20)) ? (512ULL << 20) : (256ULL << 20));
    const unsigned prefill_mib = unsigned(kBytes >> 20);

    std::printf("=== flash-hadamard C++ Micro-Benchmark on %s (SM %d.%d, %d SMs, L2=%.1f MiB, active=%s, compiled=%s) ===\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                double(l2_bytes) / (1024.0 * 1024.0),
                fhad::active_arch_name(0), fhad::compiled_archs());

    void *d_x = nullptr, *d_y = nullptr, *d_flush = nullptr;
    CHECK_CUDA(cudaMalloc(&d_x, kBytes));
    CHECK_CUDA(cudaMalloc(&d_y, kBytes));
    CHECK_CUDA(cudaMalloc(&d_flush, flush_bytes));
    CHECK_CUDA(cudaMemset(d_x, 0x3c, kBytes));

    // Measure device-to-device memcpy roofline
    const float copy_us = measure_us(
        [&]() { CHECK_CUDA(cudaMemcpyAsync(d_y, d_x, kBytes, cudaMemcpyDeviceToDevice, nullptr)); },
        10, 7, 30, d_flush, flush_bytes
    );
    const double copy_gbps = (2.0 * double(kBytes)) / (double(copy_us) * 1e3);
    std::printf("cudaMemcpyAsync D2D roofline (%u MiB, L2-flushed %zu MiB): %7.1f GB/s (%.1f us)\n\n",
                prefill_mib, flush_bytes >> 20, copy_gbps, copy_us);

    std::printf("--- Power-of-2 BF16 Prefill (%u MiB) ---\n", prefill_mib);
    for (int dim : {128, 256, 1024, 4096, 8192, 16384, 32768, 65536}) {
        const int64_t rows = int64_t(kBytes / (size_t(dim) * 2));
        const float scale = 1.0f / std::sqrt(float(dim));
        fhad::HadamardPow2Desc desc{d_x, d_y, rows, dim, dim, dim, dim, scale, fhad::DType::BF16};
        const float us = measure_us(
            [&]() { CHECK_CUDA(fhad::launch_hadamard_pow2(desc, nullptr)); },
            10, 7, 30, d_flush, flush_bytes
        );
        const double gbps = (2.0 * double(rows) * double(dim) * 2.0) / (double(us) * 1e3);
        std::printf("  bf16 dim=%-5d rows=%-7lld : %7.1f GB/s (%6.1f us, %5.1f%% D2D)\n",
                    dim, (long long)rows, gbps, us, 100.0 * gbps / copy_gbps);
    }

    std::printf("\n--- Power-of-2 BF16 Small-Batch Decode (Zero Python Overhead) ---\n");
    for (int rows : {1, 16, 64}) {
        for (int dim : {4096, 16384, 32768}) {
            const float scale = 1.0f / std::sqrt(float(dim));
            fhad::HadamardPow2Desc desc{d_x, d_y, rows, dim, dim, dim, dim, scale, fhad::DType::BF16};
            const float us = measure_us([&]() { CHECK_CUDA(fhad::launch_hadamard_pow2(desc, nullptr)); }, 20, 7, 200);
            std::printf("  bf16 b=%-2d dim=%-5d : %6.2f us\n", rows, dim, us);
        }
    }

    std::printf("\n--- DeepGEMM / vLLM Single-Pass Producers (%u MiB BF16, Zero Python Overhead) ---\n", prefill_mib);
    void *d_res = nullptr, *d_res_out = nullptr, *d_w = nullptr, *d_sc = nullptr;
    CHECK_CUDA(cudaMalloc(&d_res, kBytes));
    CHECK_CUDA(cudaMalloc(&d_res_out, kBytes));
    CHECK_CUDA(cudaMalloc(&d_w, 18432 * 2));
    CHECK_CUDA(cudaMalloc(&d_sc, 16 * 1024 * 1024));
    CHECK_CUDA(cudaMemset(d_res, 0x3c, kBytes));
    CHECK_CUDA(cudaMemset(d_w, 0x3c, 18432 * 2));

    auto run_dg = [&](const char* name, int dim, bool use_res, bool use_w, int hb, fhad::QuantMode qm, fhad::ScaleMode sm, fhad::ScaleLayout sl, int gs) {
        const int64_t rows = int64_t(kBytes / (size_t(dim) * 2));
        const int64_t aligned_m = ((rows + 3) / 4) * 4;
        fhad::RmsNormHadamardQuantDesc dg{};
        dg.x_ptr = d_x;
        dg.residual_ptr = use_res ? d_res : nullptr;
        dg.residual_out_ptr = use_res ? d_res_out : nullptr;
        dg.norm_weight_ptr = use_w ? d_w : nullptr;
        dg.out_ptr = d_y;
        dg.scales_ptr = d_sc;
        dg.rows = rows;
        dg.dim = dim;
        dg.x_row_stride = dim;
        dg.residual_row_stride = dim;
        dg.residual_out_row_stride = dim;
        dg.out_row_stride = (qm == fhad::QuantMode::FP8_E4M3) ? dim : (dim / 2);
        dg.scale_stride = (sl == fhad::ScaleLayout::ROW_MAJOR) ? (dim / gs) : aligned_m;
        dg.hadamard_block_size = hb;
        dg.group_size = gs;
        dg.eps = 1e-6f;
        dg.global_scale = 0.25f;
        dg.dtype = fhad::DType::BF16;
        dg.norm_weight_dtype = fhad::DType::BF16;
        dg.quant_mode = qm;
        dg.scale_mode = sm;
        dg.scale_layout = sl;
        const float us = measure_us(
            [&]() { CHECK_CUDA(fhad::launch_rmsnorm_hadamard_quant(dg, nullptr)); },
            10, 7, 30, d_flush, flush_bytes
        );
        const double in_b = 2.0 * (use_res ? 2.0 : 1.0);
        const double out_b = (use_res ? 2.0 : 0.0) + (qm == fhad::QuantMode::FP8_E4M3 ? 1.0 : 0.5)
            + ((qm == fhad::QuantMode::FP8_E4M3 && sl != fhad::ScaleLayout::DEEPGEMM_UE8M0_PACKED) ? (4.0 / gs) : (1.0 / gs));
        const double gbps = (double(rows) * double(dim) * (in_b + out_b)) / (double(us) * 1e3);
        std::printf("  %-30s : %7.1f GB/s (%6.1f us, %5.1f%% D2D)\n", name, gbps, us, 100.0 * gbps / copy_gbps);
    };
    run_dg("ds_h128_fp8_mn (7168)", 7168, false, false, 128, fhad::QuantMode::FP8_E4M3, fhad::ScaleMode::FP32_EXACT, fhad::ScaleLayout::DEEPGEMM_MN_MAJOR, 128);
    run_dg("ds_rms_h128_fp8_mn (7168)", 7168, true, true, 128, fhad::QuantMode::FP8_E4M3, fhad::ScaleMode::FP32_EXACT, fhad::ScaleLayout::DEEPGEMM_MN_MAJOR, 128);
    run_dg("ds_rms_h128_fp8_ue8m0 (7168)", 7168, true, true, 128, fhad::QuantMode::FP8_E4M3, fhad::ScaleMode::UE8M0_POW2, fhad::ScaleLayout::DEEPGEMM_UE8M0_PACKED, 128);
    run_dg("ds_rms_h128_fp8_mn (18432)", 18432, false, true, 128, fhad::QuantMode::FP8_E4M3, fhad::ScaleMode::FP32_EXACT, fhad::ScaleLayout::DEEPGEMM_MN_MAJOR, 128);
    run_dg("vllm_h32_mxfp4_ocp (7168)", 7168, false, false, 32, fhad::QuantMode::MXFP4, fhad::ScaleMode::UE8M0_POW2, fhad::ScaleLayout::ROW_MAJOR, 32);
    run_dg("nvfp4_h128_gscale (7168)", 7168, false, false, 128, fhad::QuantMode::NVFP4, fhad::ScaleMode::FP32_EXACT, fhad::ScaleLayout::ROW_MAJOR, 16);

    CHECK_CUDA(cudaFree(d_res));
    CHECK_CUDA(cudaFree(d_res_out));
    CHECK_CUDA(cudaFree(d_w));
    CHECK_CUDA(cudaFree(d_sc));
    CHECK_CUDA(cudaFree(d_flush));
    CHECK_CUDA(cudaFree(d_x));
    CHECK_CUDA(cudaFree(d_y));
    return 0;
}
