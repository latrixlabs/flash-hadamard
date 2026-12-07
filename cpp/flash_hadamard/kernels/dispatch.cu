// Multi-architecture runtime SM dispatch table (zero hot-path CUDA property queries).
#include "backend_registry.h"

#include <atomic>
#include <cuda_runtime.h>

namespace fhad {
namespace {

constexpr int kMaxDevices = 64;
std::atomic<int> g_cached_sm[kMaxDevices];

inline int query_device_sm(int device) {
    if (device < 0) {
        if (cudaGetDevice(&device) != cudaSuccess) return 0;
    }
    if (device >= 0 && device < kMaxDevices) {
        const int cached = g_cached_sm[device].load(std::memory_order_relaxed);
        if (cached > 0) return cached;
    }
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess) {
        return 0;
    }
    const int sm = major * 10 + minor;
    if (device >= 0 && device < kMaxDevices) {
        g_cached_sm[device].store(sm, std::memory_order_relaxed);
    }
    return sm;
}

inline const backends::ArchBackend& select_backend(int device = -1) {
    const int sm = query_device_sm(device);
    switch (sm) {
#ifdef FHAD_ENABLE_SM103A
        case 103:
            return backends::get_sm103a_backend();
#endif
#ifdef FHAD_ENABLE_SM100A
        case 100:
#ifndef FHAD_ENABLE_SM103A
        case 103:
#endif
            return backends::get_sm100a_backend();
#endif
#ifdef FHAD_ENABLE_SM121A
        case 121:
            return backends::get_sm121a_backend();
#endif
#ifdef FHAD_ENABLE_SM120A
        case 120:
#ifndef FHAD_ENABLE_SM121A
        case 121:
#endif
            return backends::get_sm120a_backend();
#endif
#ifdef FHAD_ENABLE_SM90A
        case 90:
            return backends::get_sm90a_backend();
#endif
#ifdef FHAD_ENABLE_SM89
        case 89:
            return backends::get_sm89_backend();
#endif
#ifdef FHAD_ENABLE_SM86
        case 86:
            return backends::get_sm86_backend();
#endif
#ifdef FHAD_ENABLE_SM80
        case 80:
#ifndef FHAD_ENABLE_SM86
        case 86:
#endif
#ifndef FHAD_ENABLE_SM89
        case 89:
#endif
            return backends::get_sm80_backend();
#endif
        default:
            return backends::get_common_backend();
    }
}

}  // namespace

const char* active_arch_name(int device) {
    return select_backend(device).name;
}

const char* compiled_archs() {
    return ""
#ifdef FHAD_ENABLE_SM80
           "sm_80;"
#endif
#ifdef FHAD_ENABLE_SM86
           "sm_86;"
#endif
#ifdef FHAD_ENABLE_SM89
           "sm_89;"
#endif
#ifdef FHAD_ENABLE_SM90A
           "sm_90a;"
#endif
#ifdef FHAD_ENABLE_SM120A
           "sm_120a;"
#endif
#ifdef FHAD_ENABLE_SM121A
           "sm_121a;"
#endif
#ifdef FHAD_ENABLE_SM100A
           "sm_100a;"
#endif
#ifdef FHAD_ENABLE_SM103A
           "sm_103a;"
#endif
           "common";
}

cudaError_t launch_hadamard_pow2(const HadamardPow2Desc& desc, cudaStream_t stream) {
    const auto& be = select_backend();
    cudaError_t err = be.launch_pow2(desc, stream);
    if (err == cudaErrorNotSupported && &be != &backends::get_common_backend()) {
        return backends::get_common_backend().launch_pow2(desc, stream);
    }
    return err;
}

cudaError_t launch_hadamard_kron(const HadamardKronDesc& desc, cudaStream_t stream) {
    const auto& be = select_backend();
    cudaError_t err = be.launch_kron(desc, stream);
    if (err == cudaErrorNotSupported && &be != &backends::get_common_backend()) {
        return backends::get_common_backend().launch_kron(desc, stream);
    }
    return err;
}

cudaError_t launch_block_hadamard(const BlockHadamardDesc& desc, cudaStream_t stream) {
    const auto& be = select_backend();
    cudaError_t err = be.launch_block(desc, stream);
    if (err == cudaErrorNotSupported && &be != &backends::get_common_backend()) {
        return backends::get_common_backend().launch_block(desc, stream);
    }
    return err;
}

cudaError_t launch_fused_hadamard(const FusedHadamardDesc& desc, cudaStream_t stream) {
    const auto& be = select_backend();
    cudaError_t err = be.launch_fused(desc, stream);
    if (err == cudaErrorNotSupported && &be != &backends::get_common_backend()) {
        return backends::get_common_backend().launch_fused(desc, stream);
    }
    return err;
}

cudaError_t launch_rmsnorm_hadamard_quant(const RmsNormHadamardQuantDesc& desc, cudaStream_t stream) {
    const auto& be = select_backend();
    cudaError_t err = be.launch_rmsnorm_quant(desc, stream);
    if (err == cudaErrorNotSupported && &be != &backends::get_common_backend()) {
        return backends::get_common_backend().launch_rmsnorm_quant(desc, stream);
    }
    return err;
}

cudaError_t launch_rope_hadamard(const RopeHadamardDesc& desc, cudaStream_t stream) {
    const auto& be = select_backend();
    cudaError_t err = be.launch_rope_hadamard(desc, stream);
    if (err == cudaErrorNotSupported && &be != &backends::get_common_backend()) {
        return backends::get_common_backend().launch_rope_hadamard(desc, stream);
    }
    return err;
}

cudaError_t launch_moe_fused_hadamard(const MoeFusedHadamardDesc& desc, cudaStream_t stream) {
    const auto& be = select_backend();
    cudaError_t err = be.launch_moe_fused(desc, stream);
    if (err == cudaErrorNotSupported && &be != &backends::get_common_backend()) {
        return backends::get_common_backend().launch_moe_fused(desc, stream);
    }
    return err;
}

}  // namespace fhad
