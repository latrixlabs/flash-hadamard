# Multi-Architecture Dispatch

One build of flash-hadamard can contain kernels for every supported architecture: Ampere (`sm_80`, `sm_86`), Ada Lovelace (`sm_89`), Hopper (`sm_90a`) and Blackwell (`sm_100a`, `sm_103a`, `sm_120a`, `sm_121a`). A portable fallback in `common/` runs on any other CUDA GPU. The GPUs behind each target are listed under [Supported GPUs](../index.md#supported-gpus).

## One architecture per translation unit

Some PTX instructions exist on one generation only: `wgmma.mma_async` on `sm_90a`, the FP4 conversions `cvt.rn.satfinite.e2m1x2.f32` and `cvt.rp.satfinite.ue8m0x2.f32` on Blackwell, `tcgen05` on `sm_100a` and `sm_103a`. A translation unit that uses them cannot be compiled with several `-gencode` flags at once.

Each generation therefore has its own directory, and every translation unit is compiled only with the `-gencode` flags of its directory. `setup.py` does this in `MultiArchBuildExtension`, and `cpp/CMakeLists.txt` with one `OBJECT` library per directory.

```mermaid
flowchart LR
    D["dispatch.cu"] --> R["ArchBackend table\n(cached per device)"]
    R -->|"CC 10.3"| B103["sm103a/ -> sm100a/"]
    R -->|"CC 10.0"| B100["sm100a/"]
    R -->|"CC 12.1"| B121["sm121a/ -> sm120a/"]
    R -->|"CC 12.0"| B120["sm120a/"]
    R -->|"CC 9.0"| B90["sm90a/"]
    R -->|"CC 8.9"| B89["sm89/ -> sm80/"]
    R -->|"CC 8.6"| B86["sm86/ -> sm80/"]
    R -->|"CC 8.0"| B80["sm80/"]
    R -->|"Other GPU, or declined call"| C["common/"]
```

| Directory | Compile flags (`nvcc`) | Role |
|---|---|---|
| `cpp/flash_hadamard/kernels/sm80/` | `-gencode arch=compute_80,code=sm_80` (+ `sm_86`, `sm_89` when enabled) | Tensor Core kernels shared by Ampere and Ada Lovelace: A100 and A30 natively, and the same sources compiled again for `sm_86` and `sm_89` |
| `cpp/flash_hadamard/kernels/sm86/` | `-gencode arch=compute_86,code=sm_86` | Registers the `sm80/` kernels for RTX 3090, A40, A6000 and A10 (`active_backend() == "sm_86"`) |
| `cpp/flash_hadamard/kernels/sm89/` | `-gencode arch=compute_89,code=sm_89` | Registers the `sm80/` kernels for RTX 4090, L40S, L40 and L4 (`active_backend() == "sm_89"`), with hardware FP8 conversion |
| `cpp/flash_hadamard/kernels/sm90a/` | `-gencode arch=compute_90a,code=sm_90a` | Hopper kernels: H100, H200 and GH200 |
| `cpp/flash_hadamard/kernels/sm120a/` | `-gencode arch=compute_120a,code=sm_120a` (+ 121a/120f) | Blackwell RTX kernels: RTX 5090 and RTX PRO 4000–6000. No clusters, at most 99 KiB of shared memory |
| `cpp/flash_hadamard/kernels/sm121a/` | `-gencode arch=compute_121a,code=sm_121a` + `compute_121f` | DGX Spark GB10: its own 64K transform (`pow2_gb10.cuh`), otherwise the `sm120a/` kernels |
| `cpp/flash_hadamard/kernels/sm100a/` | `-gencode arch=compute_100a,code=sm_100a` (+ 103a/100f) | Datacenter Blackwell kernels: B200 and GB200. Up to 228 KiB of shared memory, TMA, hardware FP4 conversion |
| `cpp/flash_hadamard/kernels/sm103a/` | `-gencode arch=compute_103a,code=sm_103a` + `compute_103f` | Registers the `sm100a/` kernels for B300 and GB300 |
| `cpp/flash_hadamard/kernels/common/` | Base `-gencode` for every enabled SM | `portable_fallback.cu`, the RoPE and MoE kernels, and the headers for FP8 and FP4 conversion (`blackwell_ptx.cuh`) and the 128x4 scale layout (`swizzle_128x4.cuh`) |

## Runtime dispatch

`dispatch.cu` reads the compute capability of a device once, with `cudaDeviceGetAttribute`, and caches it in an atomic array. No call synchronizes the device, so dispatch is safe during CUDA Graph capture.

Every launcher goes through the `ArchBackend` table of the device. When a backend is not compiled in, the next one in its chain is used:

| Compute capability | GPUs | Backends tried |
|---|---|---|
| 10.3 | B300, GB300 | `sm_103a` → `sm_100a` → `common` |
| 10.0 | B200, GB200 | `sm_100a` → `common` |
| 12.1 | DGX Spark GB10 | `sm_121a` → `sm_120a` → `common` |
| 12.0 | RTX 5090, RTX PRO 4000–6000 | `sm_120a` → `common` |
| 9.0 | H100, H200, GH200 | `sm_90a` → `common` |
| 8.9 | RTX 4090, L40S, L40, L4 | `sm_89` → `sm_80` → `common` |
| 8.6 | RTX 3090, A40, A6000, A10 | `sm_86` → `sm_80` → `common` |
| 8.0 | A100, A30 | `sm_80` → `common` |
| Other | Any CUDA GPU | `common` |

A backend can also decline a single call by returning `cudaErrorNotSupported`, for example for the `BLACKWELL_SWIZZLED_128x4` scale layout on Hopper or for unaligned strides. `dispatch.cu` then runs that call on the portable implementation in `common/`.

## Runtime introspection

Python and C++ both report the selection without synchronizing the device:

```python
import flash_hadamard as fh

print(fh.active_backend())   # e.g. "sm_120a" on RTX 5090, "sm_90a" on GH200
print(fh.compiled_archs())   # e.g. ["sm_90a", "sm_120a", "sm_100a", "sm_103a", "common"]
```

```cpp
#include "flash_hadamard/api.h"

const char* active   = fhad::active_arch_name();  // current CUDA device
const char* compiled = fhad::compiled_archs();    // e.g. "sm_90a;sm_120a;sm_100a;sm_103a;common"
```

## Universal and native builds

- **Local build (default).** `FLASH_HADAMARD_ARCHS=auto` detects the GPUs in the machine and compiles only their architectures, which keeps builds short.
- **All architectures.** `FLASH_HADAMARD_ARCHS="80;86;89;90a;120a;121a;100a;103a"` for the PyTorch extension, or `-DFLASH_HADAMARD_CUDA_ARCHS="80;86;89;90a;120a;121a;100a;103a"` for CMake, produces one `.so` or `.a` with kernels for all eight targets.

Next: [Blackwell Kernels](blackwell-kernels.md), [Ada Lovelace Benchmarks](../performance/ada-benchmarks.md) and [Ampere Benchmarks](../performance/ampere-benchmarks.md).
