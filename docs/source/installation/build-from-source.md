# Build and Installation

flash-hadamard builds in two ways: as a PyTorch extension, and as a standalone C++20 / CUDA library with CMake that does not need Python. Both builds cover Ampere, Ada Lovelace, Hopper and Blackwell, and include a portable fallback for other CUDA GPUs.

## Requirements

| Component | Minimum | Tested |
|---|---|---|
| GPU | Ampere, Ada Lovelace, Hopper or Blackwell (see [Supported GPUs](../index.md#supported-gpus)) | 24 GPUs: A100, A40, RTX 3090; RTX 4090, L40S, L4; H200 SXM and NVL, GH200, H100 SXM, NVL and PCIe; GB300, B300, GB200, B200, GB10, RTX 5090, RTX PRO 4000–6000 |
| CUDA Toolkit | 12.2 (Ampere), 12.4 (Hopper), 12.8 (Blackwell) | 13.4 on `aarch64`, 13.5 on `x86_64` |
| Compiler | GCC 11 (C++20) | GCC 13.3 |
| PyTorch, for the extension | 2.4 | 2.15 |
| CMake, for the C++ build | 3.24 | 3.31 |

## PyTorch install

Prebuilt wheels for common Python, PyTorch, and CUDA 12 / 13 combinations (`x86_64` and `aarch64`) are published on GitHub Releases and fetched automatically during install:

```bash
pip install --no-build-isolation flash-hadamard
```

To install from a local checkout (or force a source build with `FLASH_HADAMARD_FORCE_BUILD=1`):

```bash
git clone https://github.com/latrixlabs/flash-hadamard.git
cd flash-hadamard
FLASH_HADAMARD_FORCE_BUILD=1 pip install --no-build-isolation --no-deps -e .
```

To check that no kernel spills registers, keep the verbose build log:

```bash
FLASH_HADAMARD_FORCE_BUILD=1 pip install --no-build-isolation --no-deps -e . -v 2>&1 | tee build.log
grep -E "([1-9][0-9]* bytes spill)" build.log || echo "no register spills"
```

### Build environment variables

| Variable | Default | Purpose |
|---|---|---|
| `FLASH_HADAMARD_ARCHS` | `auto` | Architectures to compile, separated by semicolons: `"80;86;89;90a;120a;121a;100a;103a"` for all of them, or `"auto"` to detect the GPUs in the machine. Architectures unsupported by the installed `nvcc` version (`sm_100a`/`sm_120a` need CUDA 12.8+, `sm_121a` needs 12.9+, `sm_103a` needs 13.0+) are skipped automatically with a warning. |
| `FLASH_HADAMARD_ARCH` | (unset) | Older name for a single architecture, such as `90a` |
| `FLASH_HADAMARD_FORCE_BUILD` | `0` | Set to `1` to bypass prebuilt wheel downloads and compile from source |
| `FLASH_HADAMARD_NVCC_THREADS` | `16` | Threads per `nvcc` invocation |
| `MAX_JOBS` | `min(nproc, 8)` | Maximum parallel translation units compiled concurrently |
| `CUTLASS_INCLUDE_DIR` | (detected) | Path to CUTLASS / CuTe headers (required when building `sm_90a`) |
| `FLASH_HADAMARD_EXT_DIR` | (unset) | Directory with a prebuilt `_C.so` to load instead of the installed one |

To build one wheel with all architectures supported by the installed CUDA toolkit:

```bash
FLASH_HADAMARD_FORCE_BUILD=1 FLASH_HADAMARD_ARCHS="80;86;89;90a;120a;121a;100a;103a" pip wheel --no-build-isolation --no-deps . -w dist/
```

## Wheel packaging

```bash
pip wheel --no-build-isolation --no-deps . -w dist/
pip install dist/flash_hadamard-*.whl
```

## Standalone C++ build

Use the CMake build to link flash-hadamard into a C++ inference engine, or to profile kernels without Python:

```bash
cmake -S cpp -B build-cpp -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpp -j
./build-cpp/flash_hadamard_cpp_tests
./build-cpp/flash_hadamard_microbench
```

To use `libflash_hadamard_kernels.a` from another CMake project:

```cmake
add_subdirectory(third_party/flash-hadamard/cpp)
target_link_libraries(my_engine PRIVATE flash_hadamard_kernels)
```

### CMake options

| Variable | Default | Purpose |
|---|---|---|
| `FLASH_HADAMARD_CUDA_ARCHS` | `auto` | Architectures to compile: `"auto"`, or a list such as `"80;86;89;90a;120a;121a;100a;103a"` |
| `FLASH_HADAMARD_CUDA_ARCH` | (unset) | Older name for a single architecture |
| `CUTLASS_INCLUDE_DIR` | (detected) | Path to the CUTLASS / CuTe headers |
| `FLASH_HADAMARD_BUILD_TESTS` | `ON` | Build `flash_hadamard_cpp_tests` |
| `FLASH_HADAMARD_BUILD_BENCHMARKS` | `ON` | Build `flash_hadamard_microbench` |

## Verify the build

```bash
pytest -v tests/
python3 examples/01_quickstart_and_compile.py
python3 examples/04_deepseek_v3_deepgemm_and_fp4.py
```

Next: [Quick Start](../quick-start-guide.md) or [System and ABI Overview](../architecture/overview.md).
