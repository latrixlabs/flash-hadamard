// flash-hadamard: PyTorch bindings. TORCH_LIBRARY operators for torch.compile(fullgraph=True),
// autograd and CUDA Graphs, and eager pybind11 entry points. Both call fhad::launch_*.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/EmptyTensor.h>
#include <torch/csrc/Exceptions.h>
#include <torch/csrc/autograd/python_variable.h>
#include <c10/cuda/CUDAGuard.h>

#include <cmath>
#include <cstdint>
#include <optional>
#include <tuple>

#include "flash_hadamard/api.h"

namespace {

inline fhad::DType to_fhad_dtype(at::ScalarType st) {
    switch (st) {
        case at::ScalarType::Float:
            return fhad::DType::FP32;
        case at::ScalarType::Half:
            return fhad::DType::FP16;
        case at::ScalarType::BFloat16:
            return fhad::DType::BF16;
        default:
            TORCH_CHECK(false, "flash_hadamard: unsupported dtype (expected float32, float16, or bfloat16)");
    }
}

inline int64_t next_pow2(int64_t v) {
    if (v <= 1) return 1;
    int64_t p = 1;
    while (p < v) p <<= 1;
    return p;
}

inline bool is_pow2(int64_t v) {
    return v > 0 && (v & (v - 1)) == 0;
}

inline void check_cuda_error(cudaError_t err, const char* op_name) {
    if (err != cudaSuccess) {
        TORCH_CHECK(false, "flash_hadamard::", op_name, " CUDA error: ", cudaGetErrorString(err));
    }
}

// Ensure tensor is 2D [rows, dim] with contiguous last dimension (stride(-1) == 1).
// Preserves non-contiguous row stride when possible to avoid unnecessary copies
inline std::tuple<at::Tensor, int64_t, int64_t, int64_t> prepare_2d_input(const at::Tensor& x_in) {
    TORCH_CHECK(x_in.is_cuda(), "flash_hadamard: input must be a CUDA tensor");
    TORCH_CHECK(x_in.dim() >= 1, "flash_hadamard: input must have at least 1 dimension");
    const int64_t dim = x_in.size(-1);
    const int64_t rows = x_in.numel() / (dim > 0 ? dim : 1);
    at::Tensor x2d;
    if (x_in.dim() == 2 && x_in.stride(1) == 1 && x_in.stride(0) >= dim) {
        x2d = x_in;
    } else if (x_in.is_contiguous()) {
        x2d = x_in.view({rows, dim});
    } else {
        x2d = x_in.contiguous().view({rows, dim});
    }
    return {x2d, rows, dim, x2d.stride(0)};
}

at::Tensor hadamard_pow2_impl(
    const at::Tensor& x_in,
    double scale,
    bool in_place,
    bool allow_pad
) {
    TORCH_CHECK(x_in.is_cuda() && x_in.dim() >= 1, "flash_hadamard: expected CUDA tensor with rank >= 1");
    const int64_t dim = x_in.size(-1);
    const int64_t padded_dim = allow_pad ? next_pow2(dim) : dim;
    if (!allow_pad) {
        TORCH_CHECK(
            is_pow2(dim),
            "flash_hadamard::hadamard_pow2: dim=", dim,
            " is not a power of 2 (pass allow_pad=True to opt in to zero-padding)"
        );
    }
    if (x_in.numel() == 0) {
        return in_place ? x_in : at::empty_like(x_in);
    }

    // Flatten contiguous inputs logically, without creating Python-visible view
    // tensors. A 2D row-strided input also needs no copy.
    const bool row_strided = x_in.dim() == 2 && x_in.stride(1) == 1 && x_in.stride(0) >= dim;
    const bool usable = row_strided || x_in.is_contiguous();
    TORCH_CHECK(!in_place || (usable && x_in.stride(-1) == 1),
                "flash_hadamard::hadamard_pow2: in_place=True requires contiguous or 2D row-strided input");
    const at::Tensor x = usable ? x_in : x_in.contiguous();
    at::cuda::CUDAGuard device_guard(x.device());
    at::Tensor out = in_place ? x_in : at::empty(x_in.sizes(), x.options());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    fhad::HadamardPow2Desc desc{};
    desc.x_ptr = x.data_ptr();
    desc.out_ptr = out.data_ptr();
    desc.rows = x.numel() / dim;
    desc.dim = dim;
    desc.padded_dim = padded_dim;
    desc.x_row_stride = row_strided ? x.stride(0) : dim;
    desc.out_row_stride = in_place ? desc.x_row_stride : dim;
    desc.scale = static_cast<float>(scale);
    desc.dtype = to_fhad_dtype(x.scalar_type());
    desc.in_place = in_place;

    check_cuda_error(fhad::launch_hadamard_pow2(desc, stream), "hadamard_pow2");
    return out;
}

at::Tensor hadamard_pow2_cuda(
    const at::Tensor& x_in,
    double scale,
    bool in_place,
    bool allow_pad
) {
    TORCH_CHECK(!in_place,
                "flash_hadamard::hadamard_pow2 is functional; call flash_hadamard::hadamard_pow2_ for in-place mutation");
    return hadamard_pow2_impl(x_in, scale, /*in_place=*/false, allow_pad);
}

void hadamard_pow2_inplace_cuda(
    at::Tensor& x_in,
    double scale,
    bool allow_pad
) {
    (void)hadamard_pow2_impl(x_in, scale, /*in_place=*/true, allow_pad);
}

// In the common Sylvester case we can also resolve the Python default scale
// here. Keep the public allow_pad=False ValueError, even for zero-row batches.
at::Tensor eager_pow2(const at::Tensor& x, std::optional<double> scale, bool in_place, bool allow_pad) {
    const int64_t dim = x.size(-1);
    if (dim <= 0) throw pybind11::value_error("dim must be positive");
    if (!allow_pad && !is_pow2(dim)) {
        throw pybind11::value_error("dim=" + std::to_string(dim) +
            " is not a power of 2 for catalog='sylvester' (pass allow_pad=True to zero-pad)");
    }
    const double sc = scale ? *scale : 1.0 / std::sqrt(double(allow_pad ? next_pow2(dim) : dim));
    return hadamard_pow2_impl(x, sc, in_place, allow_pad);
}

at::Tensor hadamard_kron_impl(
    const at::Tensor& x_in,
    const at::Tensor& hq_f32,
    const at::Tensor& hq_native,
    int64_t builtin_id,
    double scale,
    bool transpose,
    bool in_place,
    bool allow_pad
) {
    TORCH_CHECK(x_in.is_cuda() && x_in.dim() >= 1,
                "flash_hadamard::hadamard_kron: expected CUDA tensor with rank >= 1");
    TORCH_CHECK(hq_f32.is_cuda() && hq_f32.is_contiguous() && hq_f32.dim() == 2,
                "flash_hadamard::hadamard_kron: hq_f32 must be contiguous 2D CUDA float32");
    TORCH_CHECK(hq_f32.scalar_type() == at::ScalarType::Float,
                "flash_hadamard::hadamard_kron: hq_f32 must have dtype float32");
    TORCH_CHECK(hq_f32.size(0) == hq_f32.size(1) && hq_f32.size(0) >= 1,
                "flash_hadamard::hadamard_kron: hq_f32 must be non-empty square");
    TORCH_CHECK(hq_native.is_cuda() && hq_native.is_contiguous() && hq_native.sizes() == hq_f32.sizes(),
                "flash_hadamard::hadamard_kron: hq_native must match hq_f32 shape on CUDA");
    TORCH_CHECK(hq_native.scalar_type() == x_in.scalar_type(),
                "flash_hadamard::hadamard_kron: hq_native dtype must match input dtype");

    const auto orig_sizes = x_in.sizes().vec();
    const int64_t q = hq_f32.size(0);
    const int64_t dim = x_in.size(-1);
    TORCH_CHECK(dim >= 1, "flash_hadamard::hadamard_kron: dim must be positive");
    const int64_t min_chunks = (dim + q - 1) / q;
    const int64_t inner_pow2 = next_pow2(min_chunks);
    const int64_t padded_dim = q * inner_pow2;
    if (!allow_pad) {
        TORCH_CHECK(
            dim == padded_dim,
            "flash_hadamard::hadamard_kron: dim=", dim, " is not q*2^r for q=", q,
            " (expected ", padded_dim, "; pass allow_pad=True to opt in to zero-padding)"
        );
    }
    if (in_place) {
        const bool row_strided_ok = (x_in.dim() == 2 && x_in.stride(1) == 1 && x_in.stride(0) >= dim);
        TORCH_CHECK(
            row_strided_ok || x_in.is_contiguous(),
            "flash_hadamard::hadamard_kron: in_place=True requires contiguous input or non-overlapping 2D row-strided input"
        );
    }
    if (x_in.numel() == 0) {
        return in_place ? x_in : at::empty_like(x_in);
    }

    auto [x2d, rows, d, x_stride] = prepare_2d_input(x_in);
    at::Tensor out2d = in_place ? x2d : at::empty({rows, d}, x2d.options());

    at::cuda::CUDAGuard device_guard(x2d.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    fhad::HadamardKronDesc desc{};
    desc.x_ptr = x2d.data_ptr();
    desc.out_ptr = out2d.data_ptr();
    desc.hq_f32_ptr = hq_f32.data_ptr<float>();
    desc.hq_native_ptr = hq_native.data_ptr();
    desc.rows = rows;
    desc.dim = d;
    desc.padded_dim = padded_dim;
    desc.x_row_stride = x_stride;
    desc.out_row_stride = out2d.stride(0);
    desc.q = static_cast<int32_t>(q);
    desc.inner_pow2 = static_cast<int32_t>(inner_pow2);
    desc.builtin_id = static_cast<fhad::BuiltinCatalogId>(builtin_id);
    desc.scale = static_cast<float>(scale);
    desc.dtype = to_fhad_dtype(x2d.scalar_type());
    desc.transpose = transpose;
    desc.in_place = in_place;

    check_cuda_error(fhad::launch_hadamard_kron(desc, stream), "hadamard_kron");
    return in_place ? x_in : out2d.view(orig_sizes);
}

at::Tensor hadamard_kron_cuda(
    const at::Tensor& x_in,
    const at::Tensor& hq_f32,
    const at::Tensor& hq_native,
    int64_t builtin_id,
    double scale,
    bool transpose,
    bool in_place,
    bool allow_pad
) {
    TORCH_CHECK(!in_place,
                "flash_hadamard::hadamard_kron is functional; call flash_hadamard::hadamard_kron_ for in-place mutation");
    return hadamard_kron_impl(x_in, hq_f32, hq_native, builtin_id, scale, transpose, /*in_place=*/false, allow_pad);
}

void hadamard_kron_inplace_cuda(
    at::Tensor& x_in,
    const at::Tensor& hq_f32,
    const at::Tensor& hq_native,
    int64_t builtin_id,
    double scale,
    bool transpose,
    bool allow_pad
) {
    (void)hadamard_kron_impl(x_in, hq_f32, hq_native, builtin_id, scale, transpose, /*in_place=*/true, allow_pad);
}

at::Tensor block_hadamard_impl(
    const at::Tensor& x_in,
    int64_t block_size,
    c10::optional<at::Tensor> mat_f32_opt,
    c10::optional<at::Tensor> mat_native_opt,
    double scale,
    bool transpose,
    bool in_place
) {
    TORCH_CHECK(x_in.is_cuda() && x_in.dim() >= 1,
                "flash_hadamard::block_hadamard: expected CUDA tensor with rank >= 1");
    const auto orig_sizes = x_in.sizes().vec();
    const int64_t dim = x_in.size(-1);
    TORCH_CHECK(dim >= 1 && block_size >= 2 && dim % block_size == 0,
                "flash_hadamard::block_hadamard: dim=", dim, " must be divisible by block_size=", block_size);

    const float* mat_f32_ptr = nullptr;
    const void* mat_native_ptr = nullptr;
    if (mat_f32_opt.has_value()) {
        const at::Tensor& mf = mat_f32_opt.value();
        TORCH_CHECK(mf.is_cuda() && mf.is_contiguous() && mf.dim() == 2 &&
                    mf.size(0) == block_size && mf.size(1) == block_size &&
                    mf.scalar_type() == at::ScalarType::Float,
                    "flash_hadamard::block_hadamard: mat_f32 must be contiguous CUDA float32 [block_size, block_size]");
        TORCH_CHECK(mat_native_opt.has_value(),
                    "flash_hadamard::block_hadamard: mat_native must be provided alongside mat_f32");
        const at::Tensor& mn = mat_native_opt.value();
        TORCH_CHECK(mn.is_cuda() && mn.is_contiguous() && mn.sizes() == mf.sizes() &&
                    mn.scalar_type() == x_in.scalar_type(),
                    "flash_hadamard::block_hadamard: mat_native must match mat_f32 shape and input dtype");
        mat_f32_ptr = mf.data_ptr<float>();
        mat_native_ptr = mn.data_ptr();
    } else {
        TORCH_CHECK(is_pow2(block_size),
                    "flash_hadamard::block_hadamard: Sylvester mode requires power-of-2 block_size, got ", block_size);
    }

    if (in_place) {
        const bool row_strided_ok = (x_in.dim() == 2 && x_in.stride(1) == 1 && x_in.stride(0) >= dim);
        TORCH_CHECK(
            row_strided_ok || x_in.is_contiguous(),
            "flash_hadamard::block_hadamard: in_place=True requires contiguous input or non-overlapping 2D row-strided input"
        );
    }
    if (x_in.numel() == 0) {
        return in_place ? x_in : at::empty_like(x_in);
    }

    auto [x2d, rows, d, x_stride] = prepare_2d_input(x_in);
    at::Tensor out2d = in_place ? x2d : at::empty({rows, d}, x2d.options());

    at::cuda::CUDAGuard device_guard(x2d.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    fhad::BlockHadamardDesc desc{};
    desc.x_ptr = x2d.data_ptr();
    desc.out_ptr = out2d.data_ptr();
    desc.mat_f32_ptr = mat_f32_ptr;
    desc.mat_native_ptr = mat_native_ptr;
    desc.rows = rows;
    desc.dim = d;
    desc.num_blocks = rows * (d / block_size);
    desc.x_row_stride = x_stride;
    desc.out_row_stride = out2d.stride(0);
    desc.block_size = static_cast<int32_t>(block_size);
    desc.scale = static_cast<float>(scale);
    desc.dtype = to_fhad_dtype(x2d.scalar_type());
    desc.transpose = transpose;
    desc.in_place = in_place;

    check_cuda_error(fhad::launch_block_hadamard(desc, stream), "block_hadamard");
    return in_place ? x_in : out2d.view(orig_sizes);
}

at::Tensor block_hadamard_cuda(
    const at::Tensor& x_in,
    int64_t block_size,
    c10::optional<at::Tensor> mat_f32_opt,
    c10::optional<at::Tensor> mat_native_opt,
    double scale,
    bool transpose,
    bool in_place
) {
    TORCH_CHECK(!in_place,
                "flash_hadamard::block_hadamard is functional; call flash_hadamard::block_hadamard_ for in-place mutation");
    return block_hadamard_impl(x_in, block_size, std::move(mat_f32_opt), std::move(mat_native_opt), scale, transpose, /*in_place=*/false);
}

void block_hadamard_inplace_cuda(
    at::Tensor& x_in,
    int64_t block_size,
    c10::optional<at::Tensor> mat_f32_opt,
    c10::optional<at::Tensor> mat_native_opt,
    double scale,
    bool transpose
) {
    (void)block_hadamard_impl(x_in, block_size, std::move(mat_f32_opt), std::move(mat_native_opt), scale, transpose, /*in_place=*/true);
}

std::tuple<at::Tensor, at::Tensor> fused_hadamard_cuda(
    const at::Tensor& x_in,
    c10::optional<at::Tensor> gate_opt,
    c10::optional<at::Tensor> signs_opt,
    c10::optional<at::Tensor> perm_opt,
    double scale,
    int64_t quant_mode_int,
    int64_t group_size,
    int64_t scale_mode_int = 0,
    int64_t scale_layout_int = 0,
    double global_scale = 1.0
) {
    const auto orig_sizes = x_in.sizes().vec();
    auto [x2d, rows, dim, x_stride] = prepare_2d_input(x_in);
    TORCH_CHECK(is_pow2(dim), "flash_hadamard::fused_hadamard: dim must be a power of 2, got ", dim);

    const void* gate_ptr = nullptr;
    int64_t gate_stride = 0;
    at::Tensor gate2d;
    if (gate_opt.has_value()) {
        TORCH_CHECK(gate_opt->sizes() == x_in.sizes() && gate_opt->scalar_type() == x_in.scalar_type(),
                    "flash_hadamard::fused_hadamard: gate must match x shape and dtype");
        std::tie(gate2d, std::ignore, std::ignore, gate_stride) = prepare_2d_input(gate_opt.value());
        gate_ptr = gate2d.data_ptr();
    }

    const int8_t* signs_ptr = nullptr;
    at::Tensor signs_c;
    if (signs_opt.has_value()) {
        signs_c = signs_opt->contiguous();
        TORCH_CHECK(signs_c.is_cuda() && signs_c.scalar_type() == at::ScalarType::Char &&
                    signs_c.numel() == dim,
                    "flash_hadamard::fused_hadamard: signs must be CUDA int8 of length dim");
        signs_ptr = signs_c.data_ptr<int8_t>();
    }

    const int32_t* perm_ptr = nullptr;
    at::Tensor perm_c;
    if (perm_opt.has_value()) {
        perm_c = perm_opt->contiguous();
        TORCH_CHECK(perm_c.is_cuda() && perm_c.scalar_type() == at::ScalarType::Int &&
                    perm_c.numel() == dim,
                    "flash_hadamard::fused_hadamard: perm must be CUDA int32 of length dim");
        perm_ptr = perm_c.data_ptr<int32_t>();
    }

    const auto qmode = static_cast<fhad::QuantMode>(quant_mode_int);
    const auto smode = static_cast<fhad::ScaleMode>(scale_mode_int);
    const auto slayout = static_cast<fhad::ScaleLayout>(scale_layout_int);
    TORCH_CHECK(slayout == fhad::ScaleLayout::ROW_MAJOR ||
                slayout == fhad::ScaleLayout::BLACKWELL_SWIZZLED_128x4,
                "flash_hadamard::fused_hadamard: scale_layout must be ROW_MAJOR or BLACKWELL_SWIZZLED_128x4");

    at::cuda::CUDAGuard device_guard(x2d.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    at::Tensor out2d;
    at::Tensor scales;
    auto out_sizes = orig_sizes;
    auto scale_sizes = orig_sizes;
    const bool swz = (slayout == fhad::ScaleLayout::BLACKWELL_SWIZZLED_128x4);
    const int64_t pad_m = ((rows + 127) / 128) * 128;

    auto alloc_swz = [&](int64_t num_groups, at::ScalarType st) {
        const int64_t pad_k = ((num_groups + 3) / 4) * 4;
        at::Tensor t = at::empty({pad_m, pad_k}, x2d.options().dtype(st));
        if (rows > 0 && (pad_m != rows || pad_k != num_groups)) {
            check_cuda_error(cudaMemsetAsync(t.data_ptr(), 0, t.nbytes(), stream), "fused_hadamard_memset");
        }
        return t;
    };

    if (qmode == fhad::QuantMode::NONE) {
        out2d = at::empty({rows, dim}, x2d.options());
        scales = at::empty({0}, x2d.options().dtype(at::ScalarType::Float));
    } else if (qmode == fhad::QuantMode::FP8_E4M3) {
        const int64_t gs = (group_size > 0) ? group_size : dim;
        TORCH_CHECK(dim % gs == 0, "FP8_E4M3: dim must be divisible by group_size");
        out2d = at::empty({rows, dim}, x2d.options().dtype(at::ScalarType::Float8_e4m3fn));
        if (swz) {
            TORCH_CHECK(smode == fhad::ScaleMode::UE8M0_POW2,
                        "BLACKWELL_SWIZZLED_128x4 with FP8_E4M3 requires scale_mode=UE8M0_POW2");
            scales = alloc_swz(dim / gs, at::ScalarType::Byte);
        } else {
            scales = at::empty({rows, dim / gs}, x2d.options().dtype(at::ScalarType::Float));
            scale_sizes.back() = dim / gs;
        }
        group_size = gs;
    } else if (qmode == fhad::QuantMode::MXFP4) {
        TORCH_CHECK(group_size == 32 && dim % 32 == 0, "MXFP4 requires group_size == 32 and dim % 32 == 0");
        out2d = at::empty({rows, dim / 2}, x2d.options().dtype(at::ScalarType::Byte));
        out_sizes.back() = dim / 2;
        if (swz) {
            scales = alloc_swz(dim / 32, at::ScalarType::Byte);
        } else {
            scales = at::empty({rows, dim / 32}, x2d.options().dtype(at::ScalarType::Byte));
            scale_sizes.back() = dim / 32;
        }
    } else if (qmode == fhad::QuantMode::NVFP4) {
        TORCH_CHECK(group_size == 16 && dim % 16 == 0, "NVFP4 requires group_size == 16 and dim % 16 == 0");
        out2d = at::empty({rows, dim / 2}, x2d.options().dtype(at::ScalarType::Byte));
        out_sizes.back() = dim / 2;
        if (swz) {
            scales = alloc_swz(dim / 16, at::ScalarType::Float8_e4m3fn);
        } else {
            scales = at::empty({rows, dim / 16}, x2d.options().dtype(at::ScalarType::Float8_e4m3fn));
            scale_sizes.back() = dim / 16;
        }
    } else {
        TORCH_CHECK(false, "flash_hadamard::fused_hadamard: unknown quant_mode ", quant_mode_int);
    }

    if (rows > 0) {
        fhad::FusedHadamardDesc desc{};
        desc.x_ptr = x2d.data_ptr();
        desc.gate_ptr = gate_ptr;
        desc.signs_ptr = signs_ptr;
        desc.perm_ptr = perm_ptr;
        desc.out_ptr = out2d.data_ptr();
        desc.scales_ptr = (qmode == fhad::QuantMode::NONE) ? nullptr : scales.data_ptr();
        desc.rows = rows;
        desc.dim = dim;
        desc.x_row_stride = x_stride;
        desc.gate_row_stride = gate_stride;
        desc.out_row_stride = out2d.stride(0);
        desc.scale = static_cast<float>(scale);
        desc.dtype = to_fhad_dtype(x2d.scalar_type());
        desc.quant_mode = qmode;
        desc.group_size = static_cast<int32_t>(group_size);
        desc.scale_mode = smode;
        desc.scale_layout = slayout;
        desc.global_scale = static_cast<float>(global_scale);

        check_cuda_error(fhad::launch_fused_hadamard(desc, stream), "fused_hadamard");
    }

    if (qmode == fhad::QuantMode::NONE || swz) {
        return {out2d.view(out_sizes), scales};
    }
    return {out2d.view(out_sizes), scales.view(scale_sizes)};
}

// Flatten by descriptor rather than making ATen views. Only the copy case
// needs a new owner; common 2D and contiguous inputs are borrowed until launch.
inline const at::Tensor& row_source(const at::Tensor& src, at::Tensor& tmp, int64_t& stride) {
    const int64_t dim = src.size(-1);
    if (src.dim() == 2 && src.stride(1) == 1 && src.stride(0) >= dim) {
        stride = src.stride(0);
        return src;
    }
    stride = dim;
    if (src.is_contiguous()) return src;
    tmp = src.contiguous();
    return tmp;
}

template<bool MaterializeAbsentResidual>
std::tuple<at::Tensor, at::Tensor, at::Tensor> rms_quant_impl(
    const at::Tensor& x_in,
    const at::Tensor* residual_opt,
    const at::Tensor* norm_weight_opt,
    const at::Tensor* signs_opt,
    int64_t hadamard_block_size,
    int64_t quant_mode_int,
    int64_t group_size,
    int64_t scale_mode_int,
    int64_t scale_layout_int,
    double eps,
    double global_scale,
    bool residual_in_place
) {
    TORCH_CHECK(x_in.is_cuda() && x_in.dim() >= 1,
                "flash_hadamard::rmsnorm_hadamard_quant: expected CUDA tensor with rank >= 1");
    at::cuda::CUDAGuard device_guard(x_in.device());
    // All outputs are new contiguous CUDA tensors (the scale backing may
    // subsequently be viewed as MN-major). Resolve device and allocator
    // once, rather than dispatching a separate factory op for every one.
    auto* allocator = at::cuda::getCUDADeviceAllocator();
    auto alloc = [&](at::IntArrayRef shape, at::ScalarType dtype) {
        return at::Tensor(at::detail::empty_generic(shape, allocator,
            c10::DispatchKeySet(c10::DispatchKey::CUDA), dtype, std::nullopt));
    };
    const int64_t dim = x_in.size(-1);
    TORCH_CHECK(dim >= 128 && (dim % 128) == 0,
                "flash_hadamard::rmsnorm_hadamard_quant: dim=", dim, " must be a positive multiple of 128");

    const int64_t rows = x_in.numel() / dim;
    int64_t x_stride;
    at::Tensor x_tmp;
    const auto& src = row_source(x_in, x_tmp, x_stride);
    const auto dtype = src.scalar_type();
    const auto qmode = static_cast<fhad::QuantMode>(quant_mode_int);
    const auto smode = static_cast<fhad::ScaleMode>(scale_mode_int);
    const auto slayout = static_cast<fhad::ScaleLayout>(scale_layout_int);

    at::Tensor res_tmp, res_out2d;
    const void* res_ptr = nullptr;
    void* res_out_ptr = nullptr;
    int64_t res_stride = 0, res_out_stride = 0;
    if (residual_opt) {
        TORCH_CHECK(residual_opt->device() == x_in.device() && residual_opt->sizes() == x_in.sizes() &&
                        residual_opt->scalar_type() == x_in.scalar_type(),
                    "flash_hadamard::rmsnorm_hadamard_quant: residual must match x shape, device and dtype");
        if (residual_in_place) {
            TORCH_CHECK(residual_opt->stride(-1) == 1 && (residual_opt->dim() <= 2 || residual_opt->is_contiguous()),
                        "flash_hadamard::rmsnorm_hadamard_quant: residual_in_place=True requires contiguous or 2D row-strided residual");
        }
        const auto& res = row_source(*residual_opt, res_tmp, res_stride);
        res_ptr = res.data_ptr();
        if (residual_in_place) {
            TORCH_CHECK(!res_tmp.defined(), "residual_in_place requires non-overlapping contiguous rows");
            res_out2d = *residual_opt;
            res_out_stride = res_stride;
        } else {
            res_out2d = alloc({rows, dim}, dtype);
            res_out_stride = dim;
        }
        res_out_ptr = res_out2d.data_ptr();
    } else if constexpr (MaterializeAbsentResidual) {
        res_out2d = alloc({0}, dtype);
    }

    at::Tensor weight_c;
    const void* weight_ptr = nullptr;
    fhad::DType weight_dtype = to_fhad_dtype(dtype);
    if (norm_weight_opt) {
        TORCH_CHECK(norm_weight_opt->device() == x_in.device() && norm_weight_opt->numel() == dim,
                    "flash_hadamard::rmsnorm_hadamard_quant: norm_weight must be CUDA tensor of length dim");
        const auto& w = norm_weight_opt->is_contiguous() ? *norm_weight_opt : (weight_c = norm_weight_opt->contiguous());
        weight_ptr = w.data_ptr();
        weight_dtype = to_fhad_dtype(w.scalar_type());
    }

    at::Tensor signs_c;
    const int8_t* signs_ptr = nullptr;
    if (signs_opt) {
        TORCH_CHECK(signs_opt->device() == x_in.device() && signs_opt->scalar_type() == at::ScalarType::Char && signs_opt->numel() == dim,
                    "flash_hadamard::rmsnorm_hadamard_quant: signs must be CUDA int8 of length dim");
        const at::Tensor& s = signs_opt->is_contiguous() ? *signs_opt : (signs_c = signs_opt->contiguous());
        signs_ptr = s.data_ptr<int8_t>();
    }

    at::Tensor out2d, scales;
    int64_t scale_stride = 0;
    const int64_t aligned_m = ((rows + 3) / 4) * 4;

    auto alloc_mn = [&](int64_t cols, at::ScalarType ty) {
        // Reserve the entire aligned backing, including the very last
        // column's padding. Install the public transposed row strides on
        // this new, uniquely owned TensorImpl before exposing it to ATen.
        auto t = alloc({cols, aligned_m}, ty);
        t.unsafeGetTensorImpl()->set_sizes_and_strides(at::IntArrayRef{rows, cols}, at::IntArrayRef{1, aligned_m});
        return t;
    };

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x_in.get_device()).stream();
    const int64_t pad_m_128 = ((rows + 127) / 128) * 128;
    auto alloc_swz = [&](int64_t num_groups, at::ScalarType ty) {
        const int64_t pad_k = ((num_groups + 3) / 4) * 4;
        auto t = alloc({pad_m_128, pad_k}, ty);
        if (rows > 0 && (pad_m_128 != rows || pad_k != num_groups)) {
            check_cuda_error(cudaMemsetAsync(t.data_ptr(), 0, t.nbytes(), stream), "rmsnorm_swizzle_memset");
        }
        return t;
    };

    if (qmode == fhad::QuantMode::FP8_E4M3) {
        TORCH_CHECK(group_size == 32 || group_size == 64 || group_size == 128,
                    "FP8_E4M3 rmsnorm_hadamard_quant requires group_size in {32, 64, 128}");
        out2d = alloc({rows, dim}, at::ScalarType::Float8_e4m3fn);
        if (slayout == fhad::ScaleLayout::ROW_MAJOR) {
            const int64_t ng = dim / group_size;
            scales = alloc({rows, ng}, at::ScalarType::Float);
            scale_stride = ng;
        } else if (slayout == fhad::ScaleLayout::DEEPGEMM_MN_MAJOR) {
            const int64_t ng = dim / group_size;
            scales = alloc_mn(ng, at::ScalarType::Float);
            scale_stride = aligned_m;
        } else if (slayout == fhad::ScaleLayout::DEEPGEMM_UE8M0_PACKED) {
            TORCH_CHECK(group_size == 128 && smode == fhad::ScaleMode::UE8M0_POW2,
                        "DEEPGEMM_UE8M0_PACKED requires group_size==128 and scale_mode==UE8M0_POW2");
            const int64_t npacks = (dim + 511) / 512;
            scales = alloc_mn(npacks, at::ScalarType::Int);
            scale_stride = aligned_m;
        } else if (slayout == fhad::ScaleLayout::BLACKWELL_SWIZZLED_128x4) {
            TORCH_CHECK(smode == fhad::ScaleMode::UE8M0_POW2,
                        "BLACKWELL_SWIZZLED_128x4 with FP8_E4M3 requires scale_mode==UE8M0_POW2");
            const int64_t ng = dim / group_size;
            scales = alloc_swz(ng, at::ScalarType::Byte);
            scale_stride = ((ng + 3) / 4) * 4;
        } else {
            TORCH_CHECK(false, "Unknown scale_layout ", scale_layout_int);
        }
    } else if (qmode == fhad::QuantMode::MXFP4) {
        TORCH_CHECK(group_size == 32 &&
                        (slayout == fhad::ScaleLayout::ROW_MAJOR ||
                         slayout == fhad::ScaleLayout::BLACKWELL_SWIZZLED_128x4),
                    "MXFP4 requires group_size==32 and ROW_MAJOR or BLACKWELL_SWIZZLED_128x4 scale_layout");
        out2d = alloc({rows, dim / 2}, at::ScalarType::Byte);
        if (slayout == fhad::ScaleLayout::BLACKWELL_SWIZZLED_128x4) {
            scales = alloc_swz(dim / 32, at::ScalarType::Byte);
            scale_stride = ((dim / 32 + 3) / 4) * 4;
        } else {
            scales = alloc({rows, dim / 32}, at::ScalarType::Byte);
            scale_stride = dim / 32;
        }
    } else if (qmode == fhad::QuantMode::NVFP4) {
        TORCH_CHECK(group_size == 16 &&
                        (slayout == fhad::ScaleLayout::ROW_MAJOR ||
                         slayout == fhad::ScaleLayout::BLACKWELL_SWIZZLED_128x4),
                    "NVFP4 requires group_size==16 and ROW_MAJOR or BLACKWELL_SWIZZLED_128x4 scale_layout");
        out2d = alloc({rows, dim / 2}, at::ScalarType::Byte);
        if (slayout == fhad::ScaleLayout::BLACKWELL_SWIZZLED_128x4) {
            scales = alloc_swz(dim / 16, at::ScalarType::Float8_e4m3fn);
            scale_stride = ((dim / 16 + 3) / 4) * 4;
        } else {
            scales = alloc({rows, dim / 16}, at::ScalarType::Float8_e4m3fn);
            scale_stride = dim / 16;
        }
    } else {
        TORCH_CHECK(false, "Unsupported quant_mode ", quant_mode_int);
    }

    if (rows > 0) {

        fhad::RmsNormHadamardQuantDesc desc{};
        desc.x_ptr = src.data_ptr();
        desc.residual_ptr = res_ptr;
        desc.residual_out_ptr = res_out_ptr;
        desc.norm_weight_ptr = weight_ptr;
        desc.signs_ptr = signs_ptr;
        desc.out_ptr = out2d.data_ptr();
        desc.scales_ptr = scales.data_ptr();
        desc.rows = rows;
        desc.dim = dim;
        desc.x_row_stride = x_stride;
        desc.residual_row_stride = res_stride;
        desc.residual_out_row_stride = res_out_stride;
        desc.out_row_stride = out2d.stride(0);
        desc.scale_stride = scale_stride;
        desc.hadamard_block_size = static_cast<int32_t>(hadamard_block_size);
        desc.group_size = static_cast<int32_t>(group_size);
        desc.eps = static_cast<float>(eps);
        desc.global_scale = static_cast<float>(global_scale);
        desc.dtype = to_fhad_dtype(dtype);
        desc.norm_weight_dtype = weight_dtype;
        desc.quant_mode = qmode;
        desc.scale_mode = smode;
        desc.scale_layout = slayout;

        check_cuda_error(fhad::launch_rmsnorm_hadamard_quant(desc, stream), "rmsnorm_hadamard_quant");
    }

    // For the usual [M,K] producer all allocations already have the
    // final public shapes. Don't dispatch three no-op view operators.
    if (x_in.dim() == 2) {
        return {std::move(out2d), std::move(scales), std::move(res_out2d)};
    }
    auto orig_sizes = x_in.sizes().vec();
    auto out_sizes = orig_sizes, scale_sizes = orig_sizes;
    out_sizes.back() = out2d.size(1);
    scale_sizes.back() = scales.size(1);
    at::Tensor out_ret = out2d.view(out_sizes);
    at::Tensor scales_ret = (slayout == fhad::ScaleLayout::ROW_MAJOR) ? scales.view(scale_sizes) : scales;
    at::Tensor res_ret = (residual_opt && !residual_in_place) ? res_out2d.view(orig_sizes) : std::move(res_out2d);
    return {out_ret, scales_ret, res_ret};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> rmsnorm_hadamard_quant_eager(
    const at::Tensor& x, const c10::optional<at::Tensor>& residual,
    const c10::optional<at::Tensor>& weight, const c10::optional<at::Tensor>& signs,
    int64_t block, int64_t mode, int64_t group, int64_t smode, int64_t layout,
    double eps, double gs, bool in_place) {
    auto ptr = [](const c10::optional<at::Tensor>& t) -> const at::Tensor* {
        return t && t->defined() ? &*t : nullptr;
    };
    return rms_quant_impl<true>(x, ptr(residual), ptr(weight), ptr(signs),
        block, mode, group, smode, layout, eps, gs, in_place);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> rmsnorm_hadamard_quant_cuda(
    const at::Tensor& x, const c10::optional<at::Tensor>& residual,
    const c10::optional<at::Tensor>& weight, const c10::optional<at::Tensor>& signs,
    int64_t block, int64_t mode, int64_t group, int64_t smode, int64_t layout,
    double eps, double gs, bool in_place) {
    TORCH_CHECK(!in_place,
                "flash_hadamard::rmsnorm_hadamard_quant is functional; "
                "call flash_hadamard::rmsnorm_hadamard_quant_residual_ for in-place residual mutation");
    auto ptr = [](const c10::optional<at::Tensor>& t) -> const at::Tensor* {
        return t && t->defined() ? &*t : nullptr;
    };
    return rms_quant_impl<true>(x, ptr(residual), ptr(weight), ptr(signs),
        block, mode, group, smode, layout, eps, gs, /*residual_in_place=*/false);
}

std::tuple<at::Tensor, at::Tensor> rmsnorm_hadamard_quant_residual_inplace_cuda(
    const at::Tensor& x, at::Tensor& residual,
    const c10::optional<at::Tensor>& weight, const c10::optional<at::Tensor>& signs,
    int64_t block, int64_t mode, int64_t group, int64_t smode, int64_t layout,
    double eps, double gs) {
    auto ptr = [](const c10::optional<at::Tensor>& t) -> const at::Tensor* {
        return t && t->defined() ? &*t : nullptr;
    };
    auto [q, s, _] = rms_quant_impl<false>(x, &residual, ptr(weight), ptr(signs),
        block, mode, group, smode, layout, eps, gs, /*residual_in_place=*/true);
    return {std::move(q), std::move(s)};
}

// Private positional call for plain eager inference. METH_FASTCALL lets
// the interpreter pass its argument array directly; the registered op
// retains the fixed three-tensor schema used by tracing and subclasses.
PyObject* rms_quant_fastcall(PyObject*, PyObject* const* a, Py_ssize_t n) {
    HANDLE_TH_ERRORS
    if (n != 12) {
        PyErr_SetString(PyExc_TypeError, "_rms_quant expects an input tensor and eleven positional arguments");
        return nullptr;
    }
    auto plain = [](PyObject* p) { return Py_TYPE(p) == reinterpret_cast<PyTypeObject*>(THPVariableClass); };
    if (!plain(a[0])) Py_RETURN_NOTIMPLEMENTED;
    const auto& x = THPVariable_Unpack(a[0]);
    if (!x.is_cuda() || x.requires_grad()) Py_RETURN_NOTIMPLEMENTED;
    const at::Tensor* opt[3]{};
    for (int i = 0; i < 3; ++i) {
        if (a[i+1] == Py_None) continue;
        if (!plain(a[i+1])) Py_RETURN_NOTIMPLEMENTED;
        const auto& t = THPVariable_Unpack(a[i+1]);
        if (t.requires_grad()) Py_RETURN_NOTIMPLEMENTED;
        opt[i] = &t;
    }
    // Public Python accepts int()/float()-convertible objects. Exact builtin
    // scalars need no interpreter round-trip; defer other conversions to the
    // regular wrapper (including its usual exceptions).
    if (!PyLong_CheckExact(a[4]) || !PyLong_CheckExact(a[6]) ||
        (!PyFloat_CheckExact(a[9]) && !PyLong_CheckExact(a[9])) ||
        (!PyFloat_CheckExact(a[10]) && !PyLong_CheckExact(a[10]))) Py_RETURN_NOTIMPLEMENTED;
    int64_t block = PyLong_AsLongLong(a[4]), mode = PyLong_AsLongLong(a[5]), group = PyLong_AsLongLong(a[6]);
    int64_t scale_mode = PyLong_AsLongLong(a[7]), layout = PyLong_AsLongLong(a[8]);
    double eps = PyFloat_AsDouble(a[9]), gs = PyFloat_AsDouble(a[10]);
    int ip = PyObject_IsTrue(a[11]);
    if (PyErr_Occurred()) return nullptr;
    auto [q, s, r] = rms_quant_impl<false>(x, opt[0], opt[1], opt[2],
        block, mode, group, scale_mode, layout, eps, gs, bool(ip));
    pybind11::tuple result(opt[0] ? 3 : 2);
    auto put = [&](int i, at::Tensor&& t) {
        PyObject* obj = THPVariable_Wrap(std::move(t));
        if (!obj) throw pybind11::error_already_set();
        PyTuple_SET_ITEM(result.ptr(), i, obj); // fresh unpublished tuple; steals obj
    };
    put(0, std::move(q));
    put(1, std::move(s));
    if (opt[0]) put(2, std::move(r));
    return result.release().ptr();
    END_HANDLE_TH_ERRORS
}

std::tuple<at::Tensor, at::Tensor> rope_hadamard_cuda(
    const at::Tensor& x_in,
    const at::Tensor& cos_in,
    const at::Tensor& sin_in,
    double scale,
    int64_t quant_mode_int,
    int64_t group_size,
    int64_t scale_mode_int,
    int64_t scale_layout_int,
    double global_scale,
    bool interleaved,
    bool inverse_rope
) {
    TORCH_CHECK(x_in.is_cuda() && x_in.dim() >= 2,
                "flash_hadamard::rope_hadamard: x must be a CUDA tensor with rank >= 2 ([..., num_heads, head_dim])");
    TORCH_CHECK(cos_in.is_cuda() && sin_in.is_cuda(),
                "flash_hadamard::rope_hadamard: cos and sin must be CUDA tensors");
    TORCH_CHECK(cos_in.device() == x_in.device() && sin_in.device() == x_in.device(),
                "flash_hadamard::rope_hadamard: cos and sin must be on the same device as x");
    TORCH_CHECK(cos_in.scalar_type() == sin_in.scalar_type(),
                "flash_hadamard::rope_hadamard: cos and sin must share the same dtype");

    c10::cuda::CUDAGuard device_guard(x_in.device());
    const int64_t head_dim = x_in.size(-1);
    const int64_t num_heads = (x_in.dim() == 2) ? 1 : x_in.size(-2);
    const int64_t rows = (head_dim > 0 && num_heads > 0) ? (x_in.numel() / (num_heads * head_dim)) : 0;
    const int64_t half_dim = head_dim / 2;

    TORCH_CHECK(is_pow2(head_dim) && head_dim >= 16 && head_dim <= 256,
                "flash_hadamard::rope_hadamard: head_dim must be a power of 2 in [16, 256], got ", head_dim);
    TORCH_CHECK(cos_in.size(-1) == half_dim && sin_in.size(-1) == half_dim,
                "flash_hadamard::rope_hadamard: cos/sin last dim must equal head_dim/2 (", half_dim, ")");

    at::Tensor x_c = x_in.is_contiguous() ? x_in : x_in.contiguous();
    at::Tensor cos_c = cos_in.is_contiguous() ? cos_in : cos_in.contiguous();
    at::Tensor sin_c = sin_in.is_contiguous() ? sin_in : sin_in.contiguous();

    int64_t cos_row_stride = 0;
    if (cos_c.numel() == half_dim && sin_c.numel() == half_dim) {
        cos_row_stride = 0;
    } else {
        TORCH_CHECK(cos_c.numel() == rows * half_dim && sin_c.numel() == rows * half_dim,
                    "flash_hadamard::rope_hadamard: cos and sin must both have shape [head_dim/2], [1, head_dim/2], or [rows, head_dim/2]");
        cos_row_stride = half_dim;
    }

    const auto dtype = x_c.scalar_type();
    const auto qmode = static_cast<fhad::QuantMode>(quant_mode_int);
    const auto smode = static_cast<fhad::ScaleMode>(scale_mode_int);
    const auto slayout = static_cast<fhad::ScaleLayout>(scale_layout_int);
    auto* allocator = at::cuda::getCUDADeviceAllocator();
    auto alloc = [&](at::IntArrayRef sizes, at::ScalarType ty) {
        return at::Tensor(at::detail::empty_generic(
            sizes, allocator, c10::DispatchKeySet(c10::DispatchKey::CUDA), ty, std::nullopt));
    };

    auto out_sizes = x_in.sizes().vec();
    auto scale_sizes = x_in.sizes().vec();
    const int64_t total_heads = rows * num_heads;
    const int64_t pad_m_128 = ((total_heads + 127) / 128) * 128;

    at::Tensor out, scales;
    int64_t eff_gs = group_size;
    int64_t scale_stride = 0;
    int64_t out_row_stride = num_heads * head_dim;

    if (qmode == fhad::QuantMode::NONE) {
        out = alloc(out_sizes, dtype);
        scales = alloc({0}, at::ScalarType::Float);
    } else if (qmode == fhad::QuantMode::FP8_E4M3) {
        eff_gs = (group_size > 0) ? group_size : head_dim;
        TORCH_CHECK(eff_gs >= 16 && (head_dim % eff_gs) == 0,
                    "flash_hadamard::rope_hadamard: FP8 group_size must divide head_dim");
        const int64_t ng = head_dim / eff_gs;
        out = alloc(out_sizes, at::ScalarType::Float8_e4m3fn);
        if (slayout == fhad::ScaleLayout::BLACKWELL_SWIZZLED_128x4) {
            TORCH_CHECK(smode == fhad::ScaleMode::UE8M0_POW2,
                        "BLACKWELL_SWIZZLED_128x4 with FP8 requires scale_mode==UE8M0_POW2");
            const int64_t pad_k = ((ng + 3) / 4) * 4;
            scales = alloc({pad_m_128, pad_k}, at::ScalarType::Byte);
            scale_stride = pad_k;
        } else {
            TORCH_CHECK(slayout == fhad::ScaleLayout::ROW_MAJOR,
                        "flash_hadamard::rope_hadamard supports ROW_MAJOR or BLACKWELL_SWIZZLED_128x4");
            scale_sizes.back() = ng;
            scales = alloc(scale_sizes, at::ScalarType::Float);
            scale_stride = ng;
        }
    } else if (qmode == fhad::QuantMode::MXFP4) {
        eff_gs = 32;
        TORCH_CHECK((head_dim % 32) == 0, "MXFP4 requires head_dim divisible by 32");
        out_sizes.back() = head_dim / 2;
        out_row_stride = num_heads * (head_dim / 2);
        const int64_t ng = head_dim / 32;
        out = alloc(out_sizes, at::ScalarType::Byte);
        if (slayout == fhad::ScaleLayout::BLACKWELL_SWIZZLED_128x4) {
            const int64_t pad_k = ((ng + 3) / 4) * 4;
            scales = alloc({pad_m_128, pad_k}, at::ScalarType::Byte);
            scale_stride = pad_k;
        } else {
            TORCH_CHECK(slayout == fhad::ScaleLayout::ROW_MAJOR,
                        "MXFP4 supports ROW_MAJOR or BLACKWELL_SWIZZLED_128x4");
            scale_sizes.back() = ng;
            scales = alloc(scale_sizes, at::ScalarType::Byte);
            scale_stride = ng;
        }
    } else if (qmode == fhad::QuantMode::NVFP4) {
        eff_gs = 16;
        TORCH_CHECK((head_dim % 16) == 0, "NVFP4 requires head_dim divisible by 16");
        out_sizes.back() = head_dim / 2;
        out_row_stride = num_heads * (head_dim / 2);
        const int64_t ng = head_dim / 16;
        out = alloc(out_sizes, at::ScalarType::Byte);
        if (slayout == fhad::ScaleLayout::BLACKWELL_SWIZZLED_128x4) {
            const int64_t pad_k = ((ng + 3) / 4) * 4;
            scales = alloc({pad_m_128, pad_k}, at::ScalarType::Float8_e4m3fn);
            scale_stride = pad_k;
        } else {
            TORCH_CHECK(slayout == fhad::ScaleLayout::ROW_MAJOR,
                        "NVFP4 supports ROW_MAJOR or BLACKWELL_SWIZZLED_128x4");
            scale_sizes.back() = ng;
            scales = alloc(scale_sizes, at::ScalarType::Float8_e4m3fn);
            scale_stride = ng;
        }
    } else {
        TORCH_CHECK(false, "flash_hadamard::rope_hadamard: unknown quant_mode ", quant_mode_int);
    }

    if (rows > 0) {
        cudaStream_t stream = at::cuda::getCurrentCUDAStream(x_in.get_device()).stream();
        fhad::RopeHadamardDesc desc{};
        desc.x_ptr = x_c.data_ptr();
        desc.cos_ptr = cos_c.data_ptr();
        desc.sin_ptr = sin_c.data_ptr();
        desc.out_ptr = out.data_ptr();
        desc.scales_ptr = (qmode == fhad::QuantMode::NONE) ? nullptr : scales.data_ptr();
        desc.rows = rows;
        desc.num_heads = static_cast<int32_t>(num_heads);
        desc.head_dim = static_cast<int32_t>(head_dim);
        desc.x_row_stride = num_heads * head_dim;
        desc.out_row_stride = out_row_stride;
        desc.cos_row_stride = cos_row_stride;
        desc.scale_stride = scale_stride;
        desc.scale = static_cast<float>(scale);
        desc.global_scale = static_cast<float>(global_scale);
        desc.dtype = to_fhad_dtype(dtype);
        desc.rope_dtype = to_fhad_dtype(cos_c.scalar_type());
        desc.quant_mode = qmode;
        desc.scale_mode = smode;
        desc.scale_layout = slayout;
        desc.group_size = static_cast<int32_t>(eff_gs);
        desc.interleaved = interleaved;
        desc.inverse_rope = inverse_rope;
        check_cuda_error(fhad::launch_rope_hadamard(desc, stream), "rope_hadamard");
    }

    return {std::move(out), std::move(scales)};
}

std::tuple<at::Tensor, at::Tensor> moe_fused_hadamard_cuda(
    const at::Tensor& gate_in,
    const c10::optional<at::Tensor>& up_opt,
    const c10::optional<at::Tensor>& token_indices_opt,
    const c10::optional<at::Tensor>& router_weights_opt,
    const c10::optional<at::Tensor>& signs_opt,
    int64_t hadamard_block_size,
    double scale,
    int64_t quant_mode_int,
    int64_t group_size,
    int64_t scale_mode_int,
    int64_t scale_layout_int,
    double global_scale
) {
    TORCH_CHECK(gate_in.is_cuda() && gate_in.dim() >= 2,
                "flash_hadamard::moe_fused_hadamard: gate must be a CUDA tensor with rank >= 2");
    c10::cuda::CUDAGuard device_guard(gate_in.device());

    const int64_t dim = gate_in.size(-1);
    const int64_t num_src_rows = (dim > 0) ? (gate_in.numel() / dim) : 0;
    at::Tensor gate_c = gate_in.is_contiguous() ? gate_in : gate_in.contiguous();

    at::Tensor up_c;
    const void* up_ptr = nullptr;
    if (up_opt && up_opt->defined()) {
        TORCH_CHECK(up_opt->device() == gate_in.device() && up_opt->sizes() == gate_in.sizes() &&
                        up_opt->scalar_type() == gate_in.scalar_type(),
                    "flash_hadamard::moe_fused_hadamard: up must match gate shape, device, and dtype");
        up_c = up_opt->is_contiguous() ? *up_opt : up_opt->contiguous();
        up_ptr = up_c.data_ptr();
    }

    at::Tensor idx_c;
    const int32_t* idx_ptr = nullptr;
    int64_t num_routed = num_src_rows;
    bool has_indices = false;
    if (token_indices_opt && token_indices_opt->defined()) {
        TORCH_CHECK(token_indices_opt->device() == gate_in.device() &&
                        token_indices_opt->scalar_type() == at::ScalarType::Int &&
                        token_indices_opt->dim() == 1,
                    "flash_hadamard::moe_fused_hadamard: token_indices must be 1D CUDA int32");
        idx_c = token_indices_opt->is_contiguous() ? *token_indices_opt : token_indices_opt->contiguous();
        idx_ptr = idx_c.data_ptr<int32_t>();
        num_routed = idx_c.size(0);
        has_indices = true;
        TORCH_CHECK(num_routed == 0 || num_src_rows > 0,
                    "flash_hadamard::moe_fused_hadamard: cannot gather non-empty token_indices from empty gate tensor");
    }

    at::Tensor rw_c;
    const float* rw_ptr = nullptr;
    if (router_weights_opt && router_weights_opt->defined()) {
        TORCH_CHECK(router_weights_opt->device() == gate_in.device() &&
                        router_weights_opt->scalar_type() == at::ScalarType::Float &&
                        router_weights_opt->numel() == num_routed,
                    "flash_hadamard::moe_fused_hadamard: router_weights must be CUDA float32 of length num_routed");
        rw_c = router_weights_opt->is_contiguous() ? *router_weights_opt : router_weights_opt->contiguous();
        rw_ptr = rw_c.data_ptr<float>();
    }

    at::Tensor signs_c;
    const int8_t* signs_ptr = nullptr;
    if (signs_opt && signs_opt->defined()) {
        TORCH_CHECK(signs_opt->device() == gate_in.device() &&
                        signs_opt->scalar_type() == at::ScalarType::Char &&
                        signs_opt->numel() == dim,
                    "flash_hadamard::moe_fused_hadamard: signs must be CUDA int8 of length dim");
        signs_c = signs_opt->is_contiguous() ? *signs_opt : signs_opt->contiguous();
        signs_ptr = signs_c.data_ptr<int8_t>();
    }

    if (hadamard_block_size > 0) {
        TORCH_CHECK(is_pow2(hadamard_block_size) && hadamard_block_size >= 16 &&
                        hadamard_block_size <= 256 && (dim % hadamard_block_size) == 0,
                    "flash_hadamard::moe_fused_hadamard: hadamard_block_size must be a power of 2 in [16, 256] dividing dim");
    } else {
        TORCH_CHECK(is_pow2(dim) && dim >= 16 && dim <= 8192,
                    "flash_hadamard::moe_fused_hadamard: full-row dim must be a power of 2 in [16, 8192]");
    }

    const auto dtype = gate_c.scalar_type();
    const auto qmode = static_cast<fhad::QuantMode>(quant_mode_int);
    const auto smode = static_cast<fhad::ScaleMode>(scale_mode_int);
    const auto slayout = static_cast<fhad::ScaleLayout>(scale_layout_int);
    auto* allocator = at::cuda::getCUDADeviceAllocator();
    auto alloc = [&](at::IntArrayRef sizes, at::ScalarType ty) {
        return at::Tensor(at::detail::empty_generic(
            sizes, allocator, c10::DispatchKeySet(c10::DispatchKey::CUDA), ty, std::nullopt));
    };

    const int64_t aligned_m = ((num_routed + 3) / 4) * 4;
    const int64_t pad_m_128 = ((num_routed + 127) / 128) * 128;
    auto alloc_mn = [&](int64_t cols, at::ScalarType ty) {
        auto t = alloc({cols, aligned_m}, ty);
        t.unsafeGetTensorImpl()->set_sizes_and_strides(
            at::IntArrayRef{num_routed, cols}, at::IntArrayRef{1, aligned_m});
        return t;
    };

    at::Tensor out2d, scales;
    int64_t eff_gs = group_size;
    int64_t scale_stride = 0;

    if (qmode == fhad::QuantMode::NONE) {
        out2d = alloc({num_routed, dim}, dtype);
        scales = alloc({0}, at::ScalarType::Float);
    } else if (qmode == fhad::QuantMode::FP8_E4M3) {
        eff_gs = (group_size > 0) ? group_size : ((hadamard_block_size > 0) ? hadamard_block_size : dim);
        TORCH_CHECK(eff_gs >= 16 && (dim % eff_gs) == 0,
                    "flash_hadamard::moe_fused_hadamard: FP8 group_size must divide dim");
        const int64_t ng = dim / eff_gs;
        out2d = alloc({num_routed, dim}, at::ScalarType::Float8_e4m3fn);
        if (slayout == fhad::ScaleLayout::ROW_MAJOR) {
            scales = alloc({num_routed, ng}, at::ScalarType::Float);
            scale_stride = ng;
        } else if (slayout == fhad::ScaleLayout::DEEPGEMM_MN_MAJOR) {
            scales = alloc_mn(ng, at::ScalarType::Float);
            scale_stride = aligned_m;
        } else if (slayout == fhad::ScaleLayout::DEEPGEMM_UE8M0_PACKED) {
            TORCH_CHECK(smode == fhad::ScaleMode::UE8M0_POW2,
                        "DEEPGEMM_UE8M0_PACKED requires scale_mode==UE8M0_POW2");
            const int64_t npacks = (ng + 3) / 4;
            scales = alloc_mn(npacks, at::ScalarType::Int);
            scale_stride = aligned_m;
        } else if (slayout == fhad::ScaleLayout::BLACKWELL_SWIZZLED_128x4) {
            TORCH_CHECK(smode == fhad::ScaleMode::UE8M0_POW2,
                        "BLACKWELL_SWIZZLED_128x4 with FP8 requires scale_mode==UE8M0_POW2");
            const int64_t pad_k = ((ng + 3) / 4) * 4;
            scales = alloc({pad_m_128, pad_k}, at::ScalarType::Byte);
            scale_stride = pad_k;
        } else {
            TORCH_CHECK(false, "Unknown scale_layout ", scale_layout_int);
        }
    } else if (qmode == fhad::QuantMode::MXFP4) {
        eff_gs = 32;
        TORCH_CHECK((dim % 32) == 0, "MXFP4 requires dim divisible by 32");
        const int64_t ng = dim / 32;
        out2d = alloc({num_routed, dim / 2}, at::ScalarType::Byte);
        if (slayout == fhad::ScaleLayout::BLACKWELL_SWIZZLED_128x4) {
            const int64_t pad_k = ((ng + 3) / 4) * 4;
            scales = alloc({pad_m_128, pad_k}, at::ScalarType::Byte);
            scale_stride = pad_k;
        } else {
            TORCH_CHECK(slayout == fhad::ScaleLayout::ROW_MAJOR,
                        "MXFP4 requires ROW_MAJOR or BLACKWELL_SWIZZLED_128x4");
            scales = alloc({num_routed, ng}, at::ScalarType::Byte);
            scale_stride = ng;
        }
    } else if (qmode == fhad::QuantMode::NVFP4) {
        eff_gs = 16;
        TORCH_CHECK((dim % 16) == 0, "NVFP4 requires dim divisible by 16");
        const int64_t ng = dim / 16;
        out2d = alloc({num_routed, dim / 2}, at::ScalarType::Byte);
        if (slayout == fhad::ScaleLayout::BLACKWELL_SWIZZLED_128x4) {
            const int64_t pad_k = ((ng + 3) / 4) * 4;
            scales = alloc({pad_m_128, pad_k}, at::ScalarType::Float8_e4m3fn);
            scale_stride = pad_k;
        } else {
            TORCH_CHECK(slayout == fhad::ScaleLayout::ROW_MAJOR,
                        "NVFP4 requires ROW_MAJOR or BLACKWELL_SWIZZLED_128x4");
            scales = alloc({num_routed, ng}, at::ScalarType::Float8_e4m3fn);
            scale_stride = ng;
        }
    } else {
        TORCH_CHECK(false, "flash_hadamard::moe_fused_hadamard: unknown quant_mode ", quant_mode_int);
    }

    if (num_routed > 0) {
        cudaStream_t stream = at::cuda::getCurrentCUDAStream(gate_in.get_device()).stream();
        fhad::MoeFusedHadamardDesc desc{};
        desc.gate_ptr = gate_c.data_ptr();
        desc.up_ptr = up_ptr;
        desc.token_indices = idx_ptr;
        desc.router_weights = rw_ptr;
        desc.signs_ptr = signs_ptr;
        desc.out_ptr = out2d.data_ptr();
        desc.scales_ptr = (qmode == fhad::QuantMode::NONE) ? nullptr : scales.data_ptr();
        desc.num_routed = num_routed;
        desc.dim = dim;
        desc.gate_row_stride = dim;
        desc.up_row_stride = up_ptr ? dim : 0;
        desc.out_row_stride = out2d.stride(0);
        desc.scale_stride = scale_stride;
        desc.hadamard_block_size = static_cast<int32_t>(hadamard_block_size);
        desc.group_size = static_cast<int32_t>(eff_gs);
        desc.scale = static_cast<float>(scale);
        desc.global_scale = static_cast<float>(global_scale);
        desc.dtype = to_fhad_dtype(dtype);
        desc.quant_mode = qmode;
        desc.scale_mode = smode;
        desc.scale_layout = slayout;
        check_cuda_error(fhad::launch_moe_fused_hadamard(desc, stream), "moe_fused_hadamard");
    }

    if (has_indices || gate_in.dim() == 2) {
        return {std::move(out2d), std::move(scales)};
    }
    auto out_sizes = gate_in.sizes().vec();
    out_sizes.back() = out2d.size(1);
    at::Tensor out_ret = out2d.view(out_sizes);
    at::Tensor sc_ret = scales;
    if (qmode != fhad::QuantMode::NONE && slayout == fhad::ScaleLayout::ROW_MAJOR) {
        auto sc_sizes = gate_in.sizes().vec();
        sc_sizes.back() = scales.size(1);
        sc_ret = scales.view(sc_sizes);
    }
    return {std::move(out_ret), std::move(sc_ret)};
}

}  // namespace

TORCH_LIBRARY(flash_hadamard, m) {
    m.def("hadamard_pow2(Tensor x, float scale, bool in_place, bool allow_pad) -> Tensor");
    m.def("hadamard_pow2_(Tensor(a!) x, float scale, bool allow_pad) -> ()");
    m.def("hadamard_kron(Tensor x, Tensor hq_f32, Tensor hq_native, int builtin_id, float scale, bool transpose, bool in_place, bool allow_pad) -> Tensor");
    m.def("hadamard_kron_(Tensor(a!) x, Tensor hq_f32, Tensor hq_native, int builtin_id, float scale, bool transpose, bool allow_pad) -> ()");
    m.def("block_hadamard(Tensor x, int block_size, Tensor? mat_f32, Tensor? mat_native, float scale, bool transpose, bool in_place) -> Tensor");
    m.def("block_hadamard_(Tensor(a!) x, int block_size, Tensor? mat_f32, Tensor? mat_native, float scale, bool transpose) -> ()");
    m.def("fused_hadamard(Tensor x, Tensor? gate, Tensor? signs, Tensor? perm, float scale, int quant_mode, int group_size, int scale_mode=0, int scale_layout=0, float global_scale=1.0) -> (Tensor, Tensor)");
    m.def("rmsnorm_hadamard_quant(Tensor x, Tensor? residual, Tensor? norm_weight, Tensor? signs, int hadamard_block_size, int quant_mode, int group_size, int scale_mode, int scale_layout, float eps, float global_scale, bool residual_in_place) -> (Tensor, Tensor, Tensor)");
    m.def("rmsnorm_hadamard_quant_residual_(Tensor x, Tensor(a!) residual, Tensor? norm_weight, Tensor? signs, int hadamard_block_size, int quant_mode, int group_size, int scale_mode, int scale_layout, float eps, float global_scale) -> (Tensor, Tensor)");
    m.def("rope_hadamard(Tensor x, Tensor cos, Tensor sin, float scale, int quant_mode, int group_size, int scale_mode, int scale_layout, float global_scale, bool interleaved, bool inverse_rope) -> (Tensor, Tensor)");
    m.def("moe_fused_hadamard(Tensor gate, Tensor? up, Tensor? token_indices, Tensor? router_weights, Tensor? signs, int hadamard_block_size, float scale, int quant_mode, int group_size, int scale_mode, int scale_layout, float global_scale) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(flash_hadamard, CUDA, m) {
    m.impl("hadamard_pow2", &hadamard_pow2_cuda);
    m.impl("hadamard_pow2_", &hadamard_pow2_inplace_cuda);
    m.impl("hadamard_kron", &hadamard_kron_cuda);
    m.impl("hadamard_kron_", &hadamard_kron_inplace_cuda);
    m.impl("block_hadamard", &block_hadamard_cuda);
    m.impl("block_hadamard_", &block_hadamard_inplace_cuda);
    m.impl("fused_hadamard", &fused_hadamard_cuda);
    m.impl("rmsnorm_hadamard_quant", &rmsnorm_hadamard_quant_cuda);
    m.impl("rmsnorm_hadamard_quant_residual_", &rmsnorm_hadamard_quant_residual_inplace_cuda);
    m.impl("rope_hadamard", &rope_hadamard_cuda);
    m.impl("moe_fused_hadamard", &moe_fused_hadamard_cuda);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "flash-hadamard multi-arch CUDA extension (sm_90a / sm_120a / sm_100a / sm_103a)";
    m.def("abi_version", []() { return 2; });
    m.def("active_arch_name", [](int device) { return std::string(fhad::active_arch_name(device)); },
          pybind11::arg("device") = -1);
    m.def("compiled_archs", []() { return std::string(fhad::compiled_archs()); });
    static PyMethodDef rms_def = {"_rms_quant", reinterpret_cast<PyCFunction>(rms_quant_fastcall), METH_FASTCALL, nullptr};
    auto* rms_call = PyCFunction_New(&rms_def, nullptr);
    if (!rms_call) throw pybind11::error_already_set();
    m.add_object("_rms_quant", pybind11::reinterpret_steal<pybind11::object>(rms_call));
    m.def("hadamard_pow2", &eager_pow2);
    m.def("hadamard_kron", &hadamard_kron_impl);
    m.def("block_hadamard", &block_hadamard_impl);
    m.def("fused_hadamard", &fused_hadamard_cuda,
          pybind11::arg("x"), pybind11::arg("gate"), pybind11::arg("signs"), pybind11::arg("perm"),
          pybind11::arg("scale"), pybind11::arg("quant_mode"), pybind11::arg("group_size"),
          pybind11::arg("scale_mode") = 0, pybind11::arg("scale_layout") = 0, pybind11::arg("global_scale") = 1.0);
    m.def("rmsnorm_hadamard_quant", &rmsnorm_hadamard_quant_eager);
    m.def("rope_hadamard", &rope_hadamard_cuda);
    m.def("moe_fused_hadamard", &moe_fused_hadamard_cuda);
}
