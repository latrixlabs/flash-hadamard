# System and ABI Overview

flash-hadamard has two parts. The kernels are a C++20 / CUDA library with no Python dependency, behind a descriptor ABI. The PyTorch extension binds that library twice: as registered custom ops, for `torch.compile` and autograd, and as direct entry points, for plain inference calls where dispatcher overhead matters.

## Layers

```mermaid
flowchart TD
    PY["Python API (flash_hadamard, quantization, compat)"]
    PY -->|"Plain CUDA tensor, no grad"| FAST["Eager entry points (pybind11, METH_FASTCALL)"]
    PY -->|"torch.compile, autograd, Tensor subclass"| DISP["Custom ops (TORCH_LIBRARY, register_fake, register_autograd)"]
    FAST --> ABI["Descriptor ABI (cpp/include/flash_hadamard/api.h)"]
    DISP --> ABI
    CPP["C++ applications (libflash_hadamard_kernels.a)"] --> ABI
    ABI --> DISP_SM["Runtime dispatch (dispatch.cu, cached per device)"]
    DISP_SM --> B80["sm80/, sm86/, sm89/ (Ampere, Ada Lovelace)"]
    DISP_SM --> B90["sm90a/ (Hopper)"]
    DISP_SM --> B100["sm100a/, sm103a/ (Blackwell datacenter)"]
    DISP_SM --> B120["sm120a/, sm121a/ (Blackwell RTX, DGX Spark)"]
    DISP_SM --> BCOM["common/ (portable fallback)"]
```

## Repository structure

| Path | Responsibility |
|---|---|
| `cpp/CMakeLists.txt` | Standalone CMake build: `libflash_hadamard_kernels.a`, `flash_hadamard_cpp_tests` and `flash_hadamard_microbench` |
| `cpp/include/flash_hadamard/api.h` | Descriptor ABI in `namespace fhad`: one struct and one launcher per operator |
| `cpp/include/flash_hadamard/catalog_tables.h` | Precomputed bit-packed catalog matrices embedded for the kernels |
| `cpp/flash_hadamard/kernels/dispatch.cu` | Selects the backend at run time; `active_arch_name` and `compiled_archs` |
| `cpp/flash_hadamard/kernels/common/` | Portable fallback, RoPE and MoE kernels, and the quantization and scale-layout headers shared by all backends |
| `cpp/flash_hadamard/kernels/sm80/`, `sm86/`, `sm89/` | Ampere and Ada Lovelace kernels |
| `cpp/flash_hadamard/kernels/sm90a/` | Hopper kernels |
| `cpp/flash_hadamard/kernels/sm100a/`, `sm103a/` | Datacenter Blackwell kernels (B200, B300) |
| `cpp/flash_hadamard/kernels/sm120a/`, `sm121a/` | Blackwell RTX and DGX Spark kernels |
| `cpp/flash_hadamard/thop/hadamardOp.cpp` | PyTorch bindings: the `TORCH_LIBRARY(flash_hadamard)` registrations and the eager entry points |
| `flash_hadamard/_torch/custom_ops.py` | Extension loader, `register_fake` shape inference and the `register_autograd` formulas |
| `flash_hadamard/catalog.py` | Catalog registry: `sylvester`, `dao`, `quarot`, `quip` and `compressed_tensors`, 93 stored matrices |
| `flash_hadamard/quantization/modules.py` | `nn.Module` layers: `HadamardRotation`, `BlockHadamardRotation`, `FusedSwiGLUHadamard`, `HadamardQuantLinear`, `DeepSeekRMSNormHadamardFP8`, `BlockQuantHadamard` |
| `flash_hadamard/compat.py` | The interface of Dao-AILab `fast-hadamard-transform` |
| `flash_hadamard/bench/` | Roofline, producer, library comparison and Nsight Compute harnesses |

## Eager and compiled paths

A registered PyTorch custom op costs about 8–15 µs of dispatcher overhead per eager call. For small-batch decode (`M = 1..16`) that is several times the kernel itself, which runs in 1.6–2.6 µs on Hopper. The Python functions therefore choose between two paths:

1. **Eager entry points.** When the call is not being compiled, the inputs are plain `torch.Tensor`s on CUDA and none requires grad, Python calls the C++ entry points directly.
   - `hadamard_transform`, `block_hadamard_transform` and `fused_hadamard_transform` use `pybind11` bindings: 3.6 µs for a single-row call, against 9.1–10.3 µs for `fast-hadamard-transform`.
   - `rmsnorm_hadamard_quant` and `rmsnorm_hadamard_fp8` use a `METH_FASTCALL` binding (`_rms_quant`) that unpacks the tensors without boxing: 4.21 µs for `M=1, K=7168` with residual add, RMSNorm, H128 and FP8.
2. **Custom ops.** Under `torch.compile`, with `requires_grad=True`, or for a `Tensor` subclass, the call goes through `torch.ops.flash_hadamard.*`. This path has the `register_fake` shape inference that keeps `fullgraph=True` graphs unbroken, and the `register_autograd` backward that applies `H_q^T`.

## Memory and CUDA Graph contract

Every launcher in `namespace fhad`:

- takes device pointers owned by the caller and a `cudaStream_t`;
- does not allocate memory and does not synchronize the device or the host during launch (TMA descriptors are cached and passed by value as `__grid_constant__` arguments);
- uses 64-bit (`int64_t`) stride arithmetic, so tensors past `2^31` elements do not overflow.

Next: [Multi-Architecture Dispatch](multi-arch-dispatch.md), [Hopper Kernels](hopper-kernels.md) or [Blackwell Kernels](blackwell-kernels.md).
