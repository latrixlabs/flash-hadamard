// Blackwell Ultra (sm_103a / B300 / GB300) backend registration.
// Delegates directly to sm_100a (when enabled) and common/, providing isolated hooks for
// B300's 1.5x NVFP4 Tensor Core throughput and 288 GB HBM3e persistent wave scheduling.
#include "backend_registry.h"

namespace fhad::sm103a {

cudaError_t launch_hadamard_pow2(const HadamardPow2Desc& d, cudaStream_t s) {
#ifdef FHAD_ENABLE_SM100A
    return backends::get_sm100a_backend().launch_pow2(d, s);
#else
    (void)d; (void)s;
    return cudaErrorNotSupported;
#endif
}

cudaError_t launch_hadamard_kron(const HadamardKronDesc& d, cudaStream_t s) {
#ifdef FHAD_ENABLE_SM100A
    return backends::get_sm100a_backend().launch_kron(d, s);
#else
    (void)d; (void)s;
    return cudaErrorNotSupported;
#endif
}

cudaError_t launch_block_hadamard(const BlockHadamardDesc& d, cudaStream_t s) {
#ifdef FHAD_ENABLE_SM100A
    return backends::get_sm100a_backend().launch_block(d, s);
#else
    (void)d; (void)s;
    return cudaErrorNotSupported;
#endif
}

cudaError_t launch_fused_hadamard(const FusedHadamardDesc& d, cudaStream_t s) {
#ifdef FHAD_ENABLE_SM100A
    return backends::get_sm100a_backend().launch_fused(d, s);
#else
    (void)d; (void)s;
    return cudaErrorNotSupported;
#endif
}

cudaError_t launch_rmsnorm_hadamard_quant(const RmsNormHadamardQuantDesc& d, cudaStream_t s) {
#ifdef FHAD_ENABLE_SM100A
    return backends::get_sm100a_backend().launch_rmsnorm_quant(d, s);
#else
    (void)d; (void)s;
    return cudaErrorNotSupported;
#endif
}

cudaError_t launch_rope_hadamard(const RopeHadamardDesc& d, cudaStream_t s) {
#ifdef FHAD_ENABLE_SM100A
    return backends::get_sm100a_backend().launch_rope_hadamard(d, s);
#else
    (void)d; (void)s;
    return cudaErrorNotSupported;
#endif
}

cudaError_t launch_moe_fused_hadamard(const MoeFusedHadamardDesc& d, cudaStream_t s) {
#ifdef FHAD_ENABLE_SM100A
    return backends::get_sm100a_backend().launch_moe_fused(d, s);
#else
    (void)d; (void)s;
    return cudaErrorNotSupported;
#endif
}

}  // namespace fhad::sm103a

namespace fhad::backends {

const ArchBackend& get_sm103a_backend() {
    static const ArchBackend kBackend{
        "sm_103a",
        &fhad::sm103a::launch_hadamard_pow2,
        &fhad::sm103a::launch_hadamard_kron,
        &fhad::sm103a::launch_block_hadamard,
        &fhad::sm103a::launch_fused_hadamard,
        &fhad::sm103a::launch_rmsnorm_hadamard_quant,
        &fhad::sm103a::launch_rope_hadamard,
        &fhad::sm103a::launch_moe_fused_hadamard,
    };
    return kBackend;
}

}  // namespace fhad::backends
