// Ampere GA102/GA104 Workstation & Consumer (sm_86: RTX 3090/3080, RTX A6000, A40, A10/A10G) backend.
// Delegates shared sm_80-family kernels (compiled natively AOT for sm_86 with <= 96 KiB SMEM & <= 48 warps/SM)
// while registering active_backend() == "sm_86" and providing clean per-operator override hooks if needed.
#include "backend_registry.h"

namespace fhad::sm86 {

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

}  // namespace fhad::sm86

namespace fhad::backends {

const ArchBackend& get_sm86_backend() {
    static const ArchBackend kBackend{
        "sm_86",
        &fhad::sm86::launch_hadamard_pow2,
        &fhad::sm86::launch_hadamard_kron,
        &fhad::sm86::launch_block_hadamard,
        &fhad::sm86::launch_fused_hadamard,
        &fhad::sm86::launch_rmsnorm_hadamard_quant,
        &fhad::sm86::launch_rope_hadamard,
        &fhad::sm86::launch_moe_fused_hadamard,
    };
    return kBackend;
}

}  // namespace fhad::backends
