// Multi-architecture backend vtable and compile-time registration declarations.
#pragma once

#include "flash_hadamard/api.h"

namespace fhad::backends {

struct ArchBackend {
    const char* name;
    cudaError_t (*launch_pow2)(const HadamardPow2Desc&, cudaStream_t);
    cudaError_t (*launch_kron)(const HadamardKronDesc&, cudaStream_t);
    cudaError_t (*launch_block)(const BlockHadamardDesc&, cudaStream_t);
    cudaError_t (*launch_fused)(const FusedHadamardDesc&, cudaStream_t);
    cudaError_t (*launch_rmsnorm_quant)(const RmsNormHadamardQuantDesc&, cudaStream_t);
    cudaError_t (*launch_rope_hadamard)(const RopeHadamardDesc&, cudaStream_t);
    cudaError_t (*launch_moe_fused)(const MoeFusedHadamardDesc&, cudaStream_t);
};

// Always compiled across all enabled architectures (cluster-free, <=48 KiB SMEM).
const ArchBackend& get_common_backend();

#ifdef FHAD_ENABLE_SM80
const ArchBackend& get_sm80_backend();
#endif

#ifdef FHAD_ENABLE_SM86
const ArchBackend& get_sm86_backend();
#endif

#ifdef FHAD_ENABLE_SM89
const ArchBackend& get_sm89_backend();
#endif

#ifdef FHAD_ENABLE_SM90A
const ArchBackend& get_sm90a_backend();
#endif

#ifdef FHAD_ENABLE_SM120A
const ArchBackend& get_sm120a_backend();
#endif

#ifdef FHAD_ENABLE_SM121A
const ArchBackend& get_sm121a_backend();
#endif

#ifdef FHAD_ENABLE_SM100A
const ArchBackend& get_sm100a_backend();
#endif

#ifdef FHAD_ENABLE_SM103A
const ArchBackend& get_sm103a_backend();
#endif

}  // namespace fhad::backends
