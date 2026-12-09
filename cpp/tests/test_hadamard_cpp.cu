// Standalone C++20/CUDA verification suite for flash-hadamard (zero Python/PyTorch dependency).
#include "flash_hadamard/api.h"
#include "flash_hadamard/catalog_tables.h"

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

static void cpu_fwht_f64(std::vector<double>& v) {
    const size_t n = v.size();
    for (size_t h = 1; h < n; h <<= 1) {
        for (size_t i = 0; i < n; i += 2 * h) {
            for (size_t j = 0; j < h; ++j) {
                double a = v[i + j], b = v[i + j + h];
                v[i + j] = a + b;
                v[i + j + h] = a - b;
            }
        }
    }
}

static bool test_pow2_fp32(int dim) {
    const int rows = 4;
    const float scale = 1.0f / std::sqrt(float(dim));
    std::vector<float> h_in(rows * dim), h_out(rows * dim);
    for (size_t i = 0; i < h_in.size(); ++i) h_in[i] = std::sin(float(i) * 0.13f);

    float *d_in = nullptr, *d_out = nullptr;
    CHECK_CUDA(cudaMalloc(&d_in, h_in.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out, h_out.size() * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_in, h_in.data(), h_in.size() * sizeof(float), cudaMemcpyHostToDevice));

    fhad::HadamardPow2Desc desc{d_in, d_out, rows, dim, dim, dim, dim, scale, fhad::DType::FP32};
    CHECK_CUDA(fhad::launch_hadamard_pow2(desc, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaFree(d_in));
    CHECK_CUDA(cudaFree(d_out));

    double max_err = 0.0;
    for (int r = 0; r < rows; ++r) {
        std::vector<double> ref(dim);
        for (int j = 0; j < dim; ++j) ref[j] = h_in[r * dim + j];
        cpu_fwht_f64(ref);
        for (int j = 0; j < dim; ++j) {
            max_err = std::max(max_err, std::abs(double(h_out[r * dim + j]) - ref[j] * double(scale)));
        }
    }
    const bool ok = max_err < 1e-4;
    std::printf("[%s] pow2 fp32 dim=%-5d max_err=%.2e\n", ok ? "PASS" : "FAIL", dim, max_err);
    return ok;
}

static bool test_pow2_bf16_roundtrip(int dim) {
    const int rows = 4;
    const float scale = 1.0f / std::sqrt(float(dim));
    std::vector<__nv_bfloat16> h_in(rows * dim), h_rec(rows * dim);
    for (size_t i = 0; i < h_in.size(); ++i) h_in[i] = __float2bfloat16(std::cos(float(i) * 0.07f));

    __nv_bfloat16 *d_in = nullptr, *d_mid = nullptr, *d_out = nullptr;
    CHECK_CUDA(cudaMalloc(&d_in, h_in.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_mid, h_in.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_out, h_in.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemcpy(d_in, h_in.data(), h_in.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    fhad::HadamardPow2Desc d1{d_in, d_mid, rows, dim, dim, dim, dim, scale, fhad::DType::BF16};
    fhad::HadamardPow2Desc d2{d_mid, d_out, rows, dim, dim, dim, dim, scale, fhad::DType::BF16};
    CHECK_CUDA(fhad::launch_hadamard_pow2(d1, nullptr));
    CHECK_CUDA(fhad::launch_hadamard_pow2(d2, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(h_rec.data(), d_out, h_rec.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaFree(d_in));
    CHECK_CUDA(cudaFree(d_mid));
    CHECK_CUDA(cudaFree(d_out));

    double max_err = 0.0;
    for (size_t i = 0; i < h_in.size(); ++i) {
        max_err = std::max(max_err, double(std::abs(__bfloat162float(h_rec[i]) - __bfloat162float(h_in[i]))));
    }
    const bool ok = max_err < 3e-2;
    std::printf("[%s] pow2 bf16 roundtrip dim=%-5d max_err=%.2e\n", ok ? "PASS" : "FAIL", dim, max_err);
    return ok;
}

static bool test_kron_dao28_adjoint() {
    const int q = 28, inner = 512, dim = q * inner, rows = 4;
    const float scale = 1.0f / std::sqrt(float(dim));
    std::vector<float> hq(q * q);
    for (int r = 0; r < q; ++r) {
        for (int c = 0; c < q; ++c) {
            hq[r * q + c] = fhad::catalog::unpack_entry(fhad::catalog::kBits_DAO_28, q, r, c, false);
        }
    }
    std::vector<float> h_x(rows * dim), h_y(rows * dim), h_rec(rows * dim);
    for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = std::sin(float(i) * 0.11f);

    float *d_x = nullptr, *d_y = nullptr, *d_rec = nullptr, *d_hq = nullptr;
    CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y, h_y.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_rec, h_rec.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_hq, hq.size() * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_hq, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice));

    // Apply H_28 then H_28^T: exact identity even though H_28 is non-symmetric
    fhad::HadamardKronDesc fwd{d_x, d_y, d_hq, d_hq, rows, dim, dim, dim, dim, q, inner,
                               fhad::BuiltinCatalogId::DAO_28, scale, fhad::DType::FP32, false, false};
    fhad::HadamardKronDesc bwd{d_y, d_rec, d_hq, d_hq, rows, dim, dim, dim, dim, q, inner,
                               fhad::BuiltinCatalogId::DAO_28, scale, fhad::DType::FP32, true, false};
    CHECK_CUDA(fhad::launch_hadamard_kron(fwd, nullptr));
    CHECK_CUDA(fhad::launch_hadamard_kron(bwd, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(h_rec.data(), d_rec, h_rec.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaFree(d_x));
    CHECK_CUDA(cudaFree(d_y));
    CHECK_CUDA(cudaFree(d_rec));
    CHECK_CUDA(cudaFree(d_hq));

    double max_err = 0.0;
    for (size_t i = 0; i < h_x.size(); ++i) max_err = std::max(max_err, std::abs(double(h_rec[i]) - double(h_x[i])));
    const bool ok = max_err < 1e-4;
    std::printf("[%s] kron dao:28 fp32 (H^T @ H == I) dim=14336 max_err=%.2e\n", ok ? "PASS" : "FAIL", max_err);
    return ok;
}

static bool test_rmsnorm_deepgemm_and_mxfp4_policies() {
    // 1. OCP MX v1.1 (a=7 -> 127) vs cuDNN ceil (a=7 -> 128) exact byte parity
    std::vector<float> h_a7(128, 0.0f);
    h_a7[0] = 7.0f;
    float* d_a7 = nullptr;
    uint8_t *d_q = nullptr, *d_s_ocp = nullptr, *d_s_cudnn = nullptr;
    CHECK_CUDA(cudaMalloc(&d_a7, 128 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_q, 64));
    CHECK_CUDA(cudaMalloc(&d_s_ocp, 4));
    CHECK_CUDA(cudaMalloc(&d_s_cudnn, 4));
    CHECK_CUDA(cudaMemcpy(d_a7, h_a7.data(), 128 * sizeof(float), cudaMemcpyHostToDevice));

    fhad::RmsNormHadamardQuantDesc d_ocp{};
    d_ocp.x_ptr = d_a7;
    d_ocp.out_ptr = d_q;
    d_ocp.scales_ptr = d_s_ocp;
    d_ocp.rows = 1;
    d_ocp.dim = 128;
    d_ocp.x_row_stride = 128;
    d_ocp.out_row_stride = 64;
    d_ocp.scale_stride = 4;
    d_ocp.hadamard_block_size = 0;
    d_ocp.group_size = 32;
    d_ocp.eps = 1e-6f;
    d_ocp.global_scale = 1.0f;
    d_ocp.dtype = fhad::DType::FP32;
    d_ocp.norm_weight_dtype = fhad::DType::FP32;
    d_ocp.quant_mode = fhad::QuantMode::MXFP4;
    d_ocp.scale_mode = fhad::ScaleMode::UE8M0_POW2;
    d_ocp.scale_layout = fhad::ScaleLayout::ROW_MAJOR;
    CHECK_CUDA(fhad::launch_rmsnorm_hadamard_quant(d_ocp, nullptr));

    auto d_cudnn = d_ocp;
    d_cudnn.scales_ptr = d_s_cudnn;
    d_cudnn.scale_mode = fhad::ScaleMode::FP32_EXACT;
    CHECK_CUDA(fhad::launch_rmsnorm_hadamard_quant(d_cudnn, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());

    uint8_t s_ocp = 0, s_cudnn = 0;
    CHECK_CUDA(cudaMemcpy(&s_ocp, d_s_ocp, 1, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&s_cudnn, d_s_cudnn, 1, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaFree(d_a7));
    CHECK_CUDA(cudaFree(d_q));
    CHECK_CUDA(cudaFree(d_s_ocp));
    CHECK_CUDA(cudaFree(d_s_cudnn));

    const bool ok_mx = (s_ocp == 127 && s_cudnn == 128);
    std::printf("[%s] mxfp4 scale policy a=7 (OCP=%u, cuDNN=%u)\n", ok_mx ? "PASS" : "FAIL", s_ocp, s_cudnn);

    // 2. DeepGEMM SM90 MN-major FP8 + unrotated residual preservation (M=5, K=7168, aligned_M=8)
    const int rows = 5, dim = 7168, aligned_m = 8, ng = dim / 128;
    std::vector<__nv_bfloat16> hx(rows * dim), hr(rows * dim), hrout(rows * dim), hw(dim);
    for (int i = 0; i < rows * dim; ++i) {
        hx[i] = __float2bfloat16(std::sin(float(i) * 0.03f));
        hr[i] = __float2bfloat16(std::cos(float(i) * 0.05f));
    }
    for (int j = 0; j < dim; ++j) hw[j] = __float2bfloat16(1.0f);

    __nv_bfloat16 *dx = nullptr, *dr = nullptr, *drout = nullptr, *dw = nullptr;
    uint8_t* dq = nullptr;
    float* dsc = nullptr;
    CHECK_CUDA(cudaMalloc(&dx, hx.size() * 2));
    CHECK_CUDA(cudaMalloc(&dr, hr.size() * 2));
    CHECK_CUDA(cudaMalloc(&drout, hrout.size() * 2));
    CHECK_CUDA(cudaMalloc(&dw, hw.size() * 2));
    CHECK_CUDA(cudaMalloc(&dq, rows * dim));
    CHECK_CUDA(cudaMalloc(&dsc, ng * aligned_m * sizeof(float)));
    CHECK_CUDA(cudaMemset(dsc, 0, ng * aligned_m * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dr, hr.data(), hr.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));

    fhad::RmsNormHadamardQuantDesc dg{};
    dg.x_ptr = dx;
    dg.residual_ptr = dr;
    dg.residual_out_ptr = drout;
    dg.norm_weight_ptr = dw;
    dg.out_ptr = dq;
    dg.scales_ptr = dsc;
    dg.rows = rows;
    dg.dim = dim;
    dg.x_row_stride = dim;
    dg.residual_row_stride = dim;
    dg.residual_out_row_stride = dim;
    dg.out_row_stride = dim;
    dg.scale_stride = aligned_m;
    dg.hadamard_block_size = 128;
    dg.group_size = 128;
    dg.eps = 1e-6f;
    dg.global_scale = 1.0f;
    dg.dtype = fhad::DType::BF16;
    dg.norm_weight_dtype = fhad::DType::BF16;
    dg.quant_mode = fhad::QuantMode::FP8_E4M3;
    dg.scale_mode = fhad::ScaleMode::FP32_EXACT;
    dg.scale_layout = fhad::ScaleLayout::DEEPGEMM_MN_MAJOR;
    CHECK_CUDA(fhad::launch_rmsnorm_hadamard_quant(dg, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_CUDA(cudaMemcpy(hrout.data(), drout, hrout.size() * 2, cudaMemcpyDeviceToHost));
    std::vector<float> hsc(ng * aligned_m);
    CHECK_CUDA(cudaMemcpy(hsc.data(), dsc, hsc.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaFree(dx));
    CHECK_CUDA(cudaFree(dr));
    CHECK_CUDA(cudaFree(drout));
    CHECK_CUDA(cudaFree(dw));
    CHECK_CUDA(cudaFree(dq));
    CHECK_CUDA(cudaFree(dsc));

    bool ok_res = true;
    for (int i = 0; i < rows * dim; ++i) {
        __nv_bfloat16 exp = __float2bfloat16(__bfloat162float(hx[i]) + __bfloat162float(hr[i]));
        if (__bfloat16_as_ushort(hrout[i]) != __bfloat16_as_ushort(exp)) {
            ok_res = false;
            break;
        }
    }
    bool ok_sc = true;
    for (int g = 0; g < ng; ++g) {
        for (int r = 0; r < rows; ++r) {
            float v = hsc[g * aligned_m + r];
            if (!std::isfinite(v) || v <= 0.0f) ok_sc = false;
        }
    }
    const bool ok_dg = ok_res && ok_sc;
    std::printf("[%s] deepgemm sm90 rms+h128->fp8 M=5 K=7168 (res_exact=%d, scales_ok=%d)\n",
                ok_dg ? "PASS" : "FAIL", int(ok_res), int(ok_sc));
    return ok_mx && ok_dg;
}

static bool test_blackwell_swizzle_128x4() {
    const int rows = 13, dim = 256, ng = dim / 32;  // 8 scale cols (2 K-tiles)
    const int pad_m = 128, pad_k = 8;
    std::vector<__nv_bfloat16> hx(rows * dim);
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = __float2bfloat16(std::sin(float(i) * 0.21f) * 3.0f);

    __nv_bfloat16* dx = nullptr;
    uint8_t *dq_rm = nullptr, *dq_sw = nullptr, *dsc_rm = nullptr, *dsc_sw = nullptr;
    CHECK_CUDA(cudaMalloc(&dx, hx.size() * 2));
    CHECK_CUDA(cudaMalloc(&dq_rm, rows * (dim / 2)));
    CHECK_CUDA(cudaMalloc(&dq_sw, rows * (dim / 2)));
    CHECK_CUDA(cudaMalloc(&dsc_rm, rows * ng));
    CHECK_CUDA(cudaMalloc(&dsc_sw, pad_m * pad_k));
    CHECK_CUDA(cudaMemset(dsc_sw, 0, pad_m * pad_k));
    CHECK_CUDA(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));

    fhad::RmsNormHadamardQuantDesc d{};
    d.x_ptr = dx;
    d.out_ptr = dq_rm;
    d.scales_ptr = dsc_rm;
    d.rows = rows;
    d.dim = dim;
    d.x_row_stride = dim;
    d.out_row_stride = dim / 2;
    d.scale_stride = ng;
    d.hadamard_block_size = 32;
    d.group_size = 32;
    d.dtype = fhad::DType::BF16;
    d.norm_weight_dtype = fhad::DType::BF16;
    d.quant_mode = fhad::QuantMode::MXFP4;
    d.scale_mode = fhad::ScaleMode::UE8M0_POW2;
    d.scale_layout = fhad::ScaleLayout::ROW_MAJOR;
    CHECK_CUDA(fhad::launch_rmsnorm_hadamard_quant(d, nullptr));

    d.out_ptr = dq_sw;
    d.scales_ptr = dsc_sw;
    d.scale_stride = pad_k;
    d.scale_layout = fhad::ScaleLayout::BLACKWELL_SWIZZLED_128x4;
    CHECK_CUDA(fhad::launch_rmsnorm_hadamard_quant(d, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<uint8_t> hq_rm(rows * (dim / 2)), hq_sw(rows * (dim / 2));
    std::vector<uint8_t> hsc_rm(rows * ng), hsc_sw(pad_m * pad_k);
    CHECK_CUDA(cudaMemcpy(hq_rm.data(), dq_rm, hq_rm.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hq_sw.data(), dq_sw, hq_sw.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hsc_rm.data(), dsc_rm, hsc_rm.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hsc_sw.data(), dsc_sw, hsc_sw.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaFree(dx));
    CHECK_CUDA(cudaFree(dq_rm));
    CHECK_CUDA(cudaFree(dq_sw));
    CHECK_CUDA(cudaFree(dsc_rm));
    CHECK_CUDA(cudaFree(dsc_sw));

    bool ok = (hq_rm == hq_sw);
    const int k_tiles = (ng + 3) / 4;
    std::vector<uint8_t> expected(pad_m * pad_k, 0);
    for (int r = 0; r < rows; ++r) {
        const int tm = r >> 7, m_rem = r & 127, m_blk = m_rem >> 5, m_lane = m_rem & 31;
        for (int c = 0; c < ng; ++c) {
            const int tk = c >> 2, k_in = c & 3;
            const int off = ((tm * k_tiles + tk) << 9) | (m_lane << 4) | (m_blk << 2) | k_in;
            expected[off] = hsc_rm[r * ng + c];
        }
    }
    ok &= (hsc_sw == expected);
    std::printf("[%s] blackwell swizzled 128x4 mxfp4 M=13 K=256 (active=%s, compiled=%s)\n",
                ok ? "PASS" : "FAIL", fhad::active_arch_name(), fhad::compiled_archs());
    return ok;
}

bool test_rope_hadamard_roundtrip_and_quant() {
    const int64_t rows = 17;
    const int32_t num_heads = 4;
    const int32_t head_dim = 128;
    const int64_t n = rows * num_heads * head_dim;
    const int64_t cs_n = rows * (head_dim / 2);

    std::vector<__nv_bfloat16> hx(n), hy(n), hrt(n);
    std::vector<float> hcos(cs_n), hsin(cs_n);
    for (int64_t i = 0; i < n; ++i) hx[i] = __float2bfloat16(std::sin(0.07f * float(i)) * 1.5f);
    for (int64_t i = 0; i < cs_n; ++i) {
        float ang = 0.03f * float(i);
        hcos[i] = std::cos(ang);
        hsin[i] = std::sin(ang);
    }

    __nv_bfloat16 *dx = nullptr, *dy = nullptr, *drt = nullptr;
    float *dcos = nullptr, *dsin = nullptr;
    uint8_t *dq_mx = nullptr, *dsc_mx = nullptr;
    CHECK_CUDA(cudaMalloc(&dx, n * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&dy, n * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&drt, n * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&dcos, cs_n * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dsin, cs_n * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dq_mx, rows * num_heads * (head_dim / 2)));
    const int64_t total_heads = rows * num_heads;
    const int64_t pad_m = ((total_heads + 127) / 128) * 128;
    const int64_t pad_k = (((head_dim / 32) + 3) / 4) * 4;
    CHECK_CUDA(cudaMalloc(&dsc_mx, pad_m * pad_k));
    CHECK_CUDA(cudaMemcpy(dx, hx.data(), n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dcos, hcos.data(), cs_n * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dsin, hsin.data(), cs_n * sizeof(float), cudaMemcpyHostToDevice));

    bool ok = true;
    for (bool interleaved : {false, true}) {
        fhad::RopeHadamardDesc d{};
        d.x_ptr = dx; d.cos_ptr = dcos; d.sin_ptr = dsin; d.out_ptr = dy;
        d.rows = rows; d.num_heads = num_heads; d.head_dim = head_dim;
        d.x_row_stride = num_heads * head_dim; d.out_row_stride = num_heads * head_dim;
        d.cos_row_stride = head_dim / 2;
        d.scale = 1.0f / std::sqrt(float(head_dim));
        d.global_scale = 1.0f;
        d.dtype = fhad::DType::BF16; d.rope_dtype = fhad::DType::FP32;
        d.quant_mode = fhad::QuantMode::NONE;
        d.interleaved = interleaved; d.inverse_rope = false;
        CHECK_CUDA(fhad::launch_rope_hadamard(d, nullptr));

        // Exact orthogonal inverse: RoPE(-sin) @ (scale * H_D @ y) == x
        d.x_ptr = dy; d.out_ptr = drt; d.inverse_rope = true;
        CHECK_CUDA(fhad::launch_rope_hadamard(d, nullptr));
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(hrt.data(), drt, n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        float max_err = 0.0f;
        for (int64_t i = 0; i < n; ++i) {
            max_err = std::max(max_err, std::fabs(__bfloat162float(hx[i]) - __bfloat162float(hrt[i])));
        }
        ok &= (max_err < 3e-2f);

        // Also launch quantized MXFP4 + 128x4 swizzle path (sanitizer coverage)
        d.x_ptr = dx; d.out_ptr = dq_mx; d.scales_ptr = dsc_mx;
        d.out_row_stride = num_heads * (head_dim / 2); d.scale_stride = pad_k;
        d.quant_mode = fhad::QuantMode::MXFP4; d.group_size = 32;
        d.scale_mode = fhad::ScaleMode::UE8M0_POW2;
        d.scale_layout = fhad::ScaleLayout::BLACKWELL_SWIZZLED_128x4;
        d.inverse_rope = false;
        CHECK_CUDA(fhad::launch_rope_hadamard(d, nullptr));
        CHECK_CUDA(cudaDeviceSynchronize());
    }

    CHECK_CUDA(cudaFree(dx)); CHECK_CUDA(cudaFree(dy)); CHECK_CUDA(cudaFree(drt));
    CHECK_CUDA(cudaFree(dcos)); CHECK_CUDA(cudaFree(dsin));
    CHECK_CUDA(cudaFree(dq_mx)); CHECK_CUDA(cudaFree(dsc_mx));
    std::printf("[%s] rope_hadamard bf16 D=128 NeoX+Interleaved roundtrip + MXFP4 128x4\n",
                ok ? "PASS" : "FAIL");
    return ok;
}

bool test_moe_fused_hadamard_gather_swiglu() {
    const int64_t num_tokens = 19, num_routed = 13, dim = 512;
    std::vector<__nv_bfloat16> hg(num_tokens * dim), hu(num_tokens * dim), hout(num_routed * dim);
    std::vector<int32_t> hidx(num_routed);
    std::vector<float> hrw(num_routed);
    std::vector<int8_t> hsigns(dim);
    for (int64_t i = 0; i < num_tokens * dim; ++i) {
        hg[i] = __float2bfloat16(std::sin(0.05f * float(i)));
        hu[i] = __float2bfloat16(std::cos(0.03f * float(i)));
    }
    for (int64_t r = 0; r < num_routed; ++r) {
        hidx[r] = int32_t((r * 7 + 3) % num_tokens);
        hrw[r] = 0.25f + 0.05f * float(r);
    }
    for (int64_t c = 0; c < dim; ++c) hsigns[c] = (c & 1) ? -1 : 1;

    __nv_bfloat16 *dg = nullptr, *du = nullptr, *dout = nullptr;
    int32_t* didx = nullptr; float* drw = nullptr; int8_t* dsigns = nullptr;
    uint8_t *dfp8 = nullptr; float* dsc_mn = nullptr;
    const int64_t aligned_m = ((num_routed + 3) / 4) * 4;
    CHECK_CUDA(cudaMalloc(&dg, num_tokens * dim * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&du, num_tokens * dim * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&dout, num_routed * dim * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&didx, num_routed * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&drw, num_routed * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dsigns, dim * sizeof(int8_t)));
    CHECK_CUDA(cudaMalloc(&dfp8, num_routed * dim));
    CHECK_CUDA(cudaMalloc(&dsc_mn, (dim / 128) * aligned_m * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(dg, hg.data(), num_tokens * dim * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(du, hu.data(), num_tokens * dim * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(didx, hidx.data(), num_routed * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(drw, hrw.data(), num_routed * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dsigns, hsigns.data(), dim * sizeof(int8_t), cudaMemcpyHostToDevice));

    // Block H128 unquantized + verify against CPU reference
    fhad::MoeFusedHadamardDesc d{};
    d.gate_ptr = dg; d.up_ptr = du; d.token_indices = didx; d.router_weights = drw; d.signs_ptr = dsigns;
    d.out_ptr = dout; d.num_routed = num_routed; d.dim = dim;
    d.gate_row_stride = dim; d.up_row_stride = dim; d.out_row_stride = dim;
    d.hadamard_block_size = 128; d.scale = 1.0f / std::sqrt(128.0f); d.global_scale = 1.0f;
    d.dtype = fhad::DType::BF16; d.quant_mode = fhad::QuantMode::NONE;
    CHECK_CUDA(fhad::launch_moe_fused_hadamard(d, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(hout.data(), dout, num_routed * dim * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    // Verify energy preservation (Parseval: ||H128(v)||_2 == ||v||_2 per routed row)
    bool ok = true;
    for (int64_t r = 0; r < num_routed; ++r) {
        double e_in = 0.0, e_out = 0.0;
        const int64_t sr = hidx[r];
        for (int64_t c = 0; c < dim; ++c) {
            double g = __bfloat162float(hg[sr * dim + c]);
            double u = __bfloat162float(hu[sr * dim + c]);
            double v = (g / (1.0 + std::exp(-g))) * u * double(hrw[r]) * double(hsigns[c]);
            e_in += v * v;
            double o = __bfloat162float(hout[r * dim + c]);
            e_out += o * o;
        }
        double rel = std::fabs(e_out - e_in) / std::max(e_in, 1e-6);
        ok &= (rel < 2e-2);
    }

    // Also run full-row H512 -> DeepGEMM MN-major FP8 (sanitizer coverage)
    d.hadamard_block_size = 0; d.scale = 1.0f / std::sqrt(float(dim));
    d.out_ptr = dfp8; d.scales_ptr = dsc_mn; d.scale_stride = aligned_m;
    d.quant_mode = fhad::QuantMode::FP8_E4M3; d.group_size = 128;
    d.scale_mode = fhad::ScaleMode::FP32_EXACT; d.scale_layout = fhad::ScaleLayout::DEEPGEMM_MN_MAJOR;
    CHECK_CUDA(fhad::launch_moe_fused_hadamard(d, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_CUDA(cudaFree(dg)); CHECK_CUDA(cudaFree(du)); CHECK_CUDA(cudaFree(dout));
    CHECK_CUDA(cudaFree(didx)); CHECK_CUDA(cudaFree(drw)); CHECK_CUDA(cudaFree(dsigns));
    CHECK_CUDA(cudaFree(dfp8)); CHECK_CUDA(cudaFree(dsc_mn));
    std::printf("[%s] moe_fused_hadamard gather+SwiGLU+rw+signs H128 + full H512 FP8\n",
                ok ? "PASS" : "FAIL");
    return ok;
}

static bool test_fallback_edge_cases() {
    // 1. portable_fallback dim=16 NVFP4 swizzled 128x4 (must be synccheck-clean with 32-lane warp masks!)
    {
        const int rows = 2, dim = 16;
        std::vector<float> hx(rows * dim);
        for (int i = 0; i < rows * dim; ++i) hx[i] = std::sin(0.3f * float(i));
        float* dx = nullptr;
        uint8_t *dq = nullptr, *ds = nullptr;
        CHECK_CUDA(cudaMalloc(&dx, hx.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&dq, rows * (dim / 2)));
        CHECK_CUDA(cudaMalloc(&ds, 128 * 4));
        CHECK_CUDA(cudaMemset(ds, 0, 128 * 4));
        CHECK_CUDA(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));

        fhad::FusedHadamardDesc d{};
        d.x_ptr = dx; d.out_ptr = dq; d.scales_ptr = ds;
        d.rows = rows; d.dim = dim; d.x_row_stride = dim; d.out_row_stride = dim / 2;
        d.scale = 1.0f / std::sqrt(float(dim)); d.dtype = fhad::DType::FP32;
        d.quant_mode = fhad::QuantMode::NVFP4; d.group_size = 16;
        d.scale_mode = fhad::ScaleMode::NVFP4_FOUR_OVER_SIX_MSE;
        d.scale_layout = fhad::ScaleLayout::BLACKWELL_SWIZZLED_128x4; d.global_scale = 1.0f;
        CHECK_CUDA(fhad::launch_fused_hadamard(d, nullptr));
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<uint8_t> hsc(128 * 4);
        CHECK_CUDA(cudaMemcpy(hsc.data(), ds, hsc.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaFree(dx)); CHECK_CUDA(cudaFree(dq)); CHECK_CUDA(cudaFree(ds));
        int nz = 0;
        for (auto v : hsc) nz += (v != 0);
        if (nz != rows) {
            std::printf("[FAIL] portable_fallback dim=16 nvfp4 swizzled nz=%d expected=%d\n", nz, rows);
            return false;
        }
    }

    // 2. portable_fallback dim=16384 FP8 gs=8192 (2 groups > 4096 chunk)
    {
        const int rows = 2, dim = 16384, gs = 8192;
        std::vector<__nv_bfloat16> hx(rows * dim);
        for (int i = 0; i < rows * dim; ++i) hx[i] = __float2bfloat16(std::cos(0.01f * float(i)));
        __nv_bfloat16* dx = nullptr;
        uint8_t *dq = nullptr, *ds = nullptr;
        CHECK_CUDA(cudaMalloc(&dx, hx.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&dq, rows * dim));
        CHECK_CUDA(cudaMalloc(&ds, 128 * 4));
        CHECK_CUDA(cudaMemset(ds, 0, 128 * 4));
        CHECK_CUDA(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        fhad::FusedHadamardDesc d{};
        d.x_ptr = dx; d.out_ptr = dq; d.scales_ptr = ds;
        d.rows = rows; d.dim = dim; d.x_row_stride = dim; d.out_row_stride = dim;
        d.scale = 1.0f / std::sqrt(float(dim)); d.dtype = fhad::DType::BF16;
        d.quant_mode = fhad::QuantMode::FP8_E4M3; d.group_size = gs;
        d.scale_mode = fhad::ScaleMode::UE8M0_POW2;
        d.scale_layout = fhad::ScaleLayout::BLACKWELL_SWIZZLED_128x4; d.global_scale = 1.0f;
        CHECK_CUDA(fhad::launch_fused_hadamard(d, nullptr));
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<uint8_t> hsc(128 * 4);
        CHECK_CUDA(cudaMemcpy(hsc.data(), ds, hsc.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaFree(dx)); CHECK_CUDA(cudaFree(dq)); CHECK_CUDA(cudaFree(ds));
        int nz = 0;
        for (auto v : hsc) nz += (v != 0);
        if (nz != rows * (dim / gs)) {
            std::printf("[FAIL] portable_fallback dim=16384 fp8 gs=8192 nz=%d expected=%d\n", nz, rows * (dim / gs));
            return false;
        }
    }

    // 3. rope_moe_fallback full-row dim=8192 (FP8 gs=8192 & FP32) + block=128 gs=8192
    {
        const int rows = 2, dim = 8192;
        std::vector<__nv_bfloat16> hg(rows * dim);
        for (int i = 0; i < rows * dim; ++i) hg[i] = __float2bfloat16(std::sin(0.02f * float(i)));
        __nv_bfloat16* dg = nullptr;
        uint8_t* dq = nullptr;
        float* dsc = nullptr;
        CHECK_CUDA(cudaMalloc(&dg, hg.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&dq, rows * dim));
        CHECK_CUDA(cudaMalloc(&dsc, rows * sizeof(float)));
        CHECK_CUDA(cudaMemset(dsc, 0, rows * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(dg, hg.data(), hg.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        fhad::MoeFusedHadamardDesc d{};
        d.gate_ptr = dg; d.out_ptr = dq; d.scales_ptr = dsc;
        d.num_routed = rows; d.dim = dim; d.gate_row_stride = dim; d.out_row_stride = dim; d.scale_stride = 1;
        d.hadamard_block_size = 0; d.group_size = dim; d.scale = 1.0f / std::sqrt(float(dim));
        d.global_scale = 1.0f; d.dtype = fhad::DType::BF16;
        d.quant_mode = fhad::QuantMode::FP8_E4M3; d.scale_mode = fhad::ScaleMode::FP32_EXACT;
        d.scale_layout = fhad::ScaleLayout::ROW_MAJOR;
        CHECK_CUDA(fhad::launch_moe_fused_hadamard(d, nullptr));
        // Also test block=128 with wide group_size=8192 (> 4096)
        d.hadamard_block_size = 128; d.scale = 1.0f / std::sqrt(128.0f);
        CHECK_CUDA(fhad::launch_moe_fused_hadamard(d, nullptr));
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<float> hsc(rows);
        CHECK_CUDA(cudaMemcpy(hsc.data(), dsc, rows * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaFree(dg)); CHECK_CUDA(cudaFree(dq)); CHECK_CUDA(cudaFree(dsc));
        if (!(hsc[0] > 0.0f && hsc[1] > 0.0f)) {
            std::printf("[FAIL] rope_moe_fallback dim=8192 scales=(%f, %f)\n", hsc[0], hsc[1]);
            return false;
        }
    }

    std::printf("[PASS] fallback edge cases (NVFP4 dim=16 synccheck, FP8 16K gs=8K, MoE dim=8K)\n");
    return true;
}

int main() {
    bool ok = true;
    for (int d : {128, 1024, 4096, 16384, 32768, 65536}) ok &= test_pow2_fp32(d);
    for (int d : {128, 1024, 4096, 16384, 32768, 65536}) ok &= test_pow2_bf16_roundtrip(d);
    ok &= test_kron_dao28_adjoint();
    ok &= test_rmsnorm_deepgemm_and_mxfp4_policies();
    ok &= test_blackwell_swizzle_128x4();
    ok &= test_rope_hadamard_roundtrip_and_quant();
    ok &= test_moe_fused_hadamard_gather_swiglu();
    ok &= test_fallback_edge_cases();
    std::printf("\nC++ standalone suite: %s\n", ok ? "ALL PASSED" : "FAILED");
    return ok ? 0 : 1;
}
