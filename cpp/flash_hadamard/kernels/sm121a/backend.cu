// Blackwell Grace-Blackwell GB10 / DGX Spark (sm_121a, CC 12.1, ARM64 + Unified LPDDR5X) backend.
// Delegates shared sm_120-family kernels (compiled natively AOT for sm_121a) while providing
// isolated per-operator override hooks for GB10's 48 SMs, 24 MiB L2, and unified LPDDR5X memory.
#include "backend_registry.h"
#include "sm121a/pow2_gb10.cuh"

namespace fhad::sm121a {

cudaError_t launch_hadamard_pow2(const HadamardPow2Desc& d, cudaStream_t s) {
    if (d.rows > 0 &&
        d.dim == 65536 &&
        d.padded_dim == 65536 &&
        d.x_row_stride == 65536 &&
        d.out_row_stride == 65536 &&
        (((uintptr_t(d.x_ptr) | uintptr_t(d.out_ptr)) & 15u) == 0u)) {
        if (d.dtype == DType::FP32) return pow2_gb10::launch_fp32_64k(d, s);
        if (d.dtype == DType::BF16) return pow2_gb10::launch_lowp_64k<__nv_bfloat16>(d, s);
        if (d.dtype == DType::FP16) return pow2_gb10::launch_lowp_64k<__half>(d, s);
    }
#ifdef FHAD_ENABLE_SM120A
    return backends::get_sm120a_backend().launch_pow2(d, s);
#else
    (void)d; (void)s;
    return cudaErrorNotSupported;
#endif
}

cudaError_t launch_hadamard_kron(const HadamardKronDesc& d, cudaStream_t s) {
#ifdef FHAD_ENABLE_SM120A
    return backends::get_sm120a_backend().launch_kron(d, s);
#else
    (void)d; (void)s;
    return cudaErrorNotSupported;
#endif
}

cudaError_t launch_block_hadamard(const BlockHadamardDesc& d, cudaStream_t s) {
#ifdef FHAD_ENABLE_SM120A
    return backends::get_sm120a_backend().launch_block(d, s);
#else
    (void)d; (void)s;
    return cudaErrorNotSupported;
#endif
}

cudaError_t launch_fused_hadamard(const FusedHadamardDesc& d, cudaStream_t s) {
#ifdef FHAD_ENABLE_SM120A
    return backends::get_sm120a_backend().launch_fused(d, s);
#else
    (void)d; (void)s;
    return cudaErrorNotSupported;
#endif
}

cudaError_t launch_rmsnorm_hadamard_quant(const RmsNormHadamardQuantDesc& d, cudaStream_t s) {
#ifdef FHAD_ENABLE_SM120A
    return backends::get_sm120a_backend().launch_rmsnorm_quant(d, s);
#else
    (void)d; (void)s;
    return cudaErrorNotSupported;
#endif
}

cudaError_t launch_rope_hadamard(const RopeHadamardDesc& d, cudaStream_t s) {
#ifdef FHAD_ENABLE_SM120A
    return backends::get_sm120a_backend().launch_rope_hadamard(d, s);
#else
    (void)d; (void)s;
    return cudaErrorNotSupported;
#endif
}

cudaError_t launch_moe_fused_hadamard(const MoeFusedHadamardDesc& d, cudaStream_t s) {
#ifdef FHAD_ENABLE_SM120A
    return backends::get_sm120a_backend().launch_moe_fused(d, s);
#else
    (void)d; (void)s;
    return cudaErrorNotSupported;
#endif
}

}  // namespace fhad::sm121a

namespace fhad::backends {

const ArchBackend& get_sm121a_backend() {
    static const ArchBackend kBackend{
        "sm_121a",
        &fhad::sm121a::launch_hadamard_pow2,
        &fhad::sm121a::launch_hadamard_kron,
        &fhad::sm121a::launch_block_hadamard,
        &fhad::sm121a::launch_fused_hadamard,
        &fhad::sm121a::launch_rmsnorm_hadamard_quant,
        &fhad::sm121a::launch_rope_hadamard,
        &fhad::sm121a::launch_moe_fused_hadamard,
    };
    return kBackend;
}

}  // namespace fhad::backends
