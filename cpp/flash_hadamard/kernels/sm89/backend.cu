// Ada Lovelace (sm_89: RTX 4090, L40S, L40, L4, RTX 6000/4000 Ada) native AOT backend.
// Delegates shared sm_80-family kernels compiled natively AOT for sm_89 (activating Ada's
// hardware FP8 PTX via FHAD_HAS_HW_FP8_PTX=1, <= 96 KiB SMEM, 48 warps/SM, ECC-safe STG.128)
// while registering active_backend() == "sm_89" and keeping per-operator override hooks.
#include "backend_registry.h"

namespace fhad::sm89 {

cudaError_t launch_hadamard_pow2(const HadamardPow2Desc& d, cudaStream_t s) {
#ifdef FHAD_ENABLE_SM80
    return backends::get_sm80_backend().launch_pow2(d, s);
#else
    (void)d; (void)s;
    return cudaErrorNotSupported;
#endif
}

cudaError_t launch_hadamard_kron(const HadamardKronDesc& d, cudaStream_t s) {
#ifdef FHAD_ENABLE_SM80
    return backends::get_sm80_backend().launch_kron(d, s);
#else
    (void)d; (void)s;
    return cudaErrorNotSupported;
#endif
}

cudaError_t launch_block_hadamard(const BlockHadamardDesc& d, cudaStream_t s) {
#ifdef FHAD_ENABLE_SM80
    return backends::get_sm80_backend().launch_block(d, s);
#else
    (void)d; (void)s;
    return cudaErrorNotSupported;
#endif
}

cudaError_t launch_fused_hadamard(const FusedHadamardDesc& d, cudaStream_t s) {
#ifdef FHAD_ENABLE_SM80
    return backends::get_sm80_backend().launch_fused(d, s);
#else
    (void)d; (void)s;
    return cudaErrorNotSupported;
#endif
}

cudaError_t launch_rmsnorm_hadamard_quant(const RmsNormHadamardQuantDesc& d, cudaStream_t s) {
#ifdef FHAD_ENABLE_SM80
    return backends::get_sm80_backend().launch_rmsnorm_quant(d, s);
#else
    (void)d; (void)s;
    return cudaErrorNotSupported;
#endif
}

cudaError_t launch_rope_hadamard(const RopeHadamardDesc& d, cudaStream_t s) {
#ifdef FHAD_ENABLE_SM80
    return backends::get_sm80_backend().launch_rope_hadamard(d, s);
#else
    (void)d; (void)s;
    return cudaErrorNotSupported;
#endif
}

cudaError_t launch_moe_fused_hadamard(const MoeFusedHadamardDesc& d, cudaStream_t s) {
#ifdef FHAD_ENABLE_SM80
    return backends::get_sm80_backend().launch_moe_fused(d, s);
#else
    (void)d; (void)s;
    return cudaErrorNotSupported;
#endif
}

}  // namespace fhad::sm89

namespace fhad::backends {

const ArchBackend& get_sm89_backend() {
    static const ArchBackend kBackend{
        "sm_89",
        &fhad::sm89::launch_hadamard_pow2,
        &fhad::sm89::launch_hadamard_kron,
        &fhad::sm89::launch_block_hadamard,
        &fhad::sm89::launch_fused_hadamard,
        &fhad::sm89::launch_rmsnorm_hadamard_quant,
        &fhad::sm89::launch_rope_hadamard,
        &fhad::sm89::launch_moe_fused_hadamard,
    };
    return kBackend;
}

}  // namespace fhad::backends
