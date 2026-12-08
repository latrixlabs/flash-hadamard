# Changelog

All notable changes to flash-hadamard are documented in this file.

## [0.5.0.post3] - 2026-12-08

### Fixed

- Fixed offline block weight rotation in `flash_hadamard/quantization/rotate.py` (`_apply_hadamard_rows`) dropping string `catalog` and `transpose` arguments when `block_size` is set (e.g., `rotate_weight(W, block_size=32, catalog="compressed_tensors")` now applies the `compressed_tensors` Paley-32 matrix instead of silently falling back to Sylvester, and raises `ValueError` on unsupported `(catalog, block_size)` pairs).
- Fixed a Python loop-variable closure bug in `examples/06_qwen4_35b_a3b_hadamard_quant.py` (`_measure_activation_outliers`) where all 40 per-layer SwiGLU hooks read layer 39's `gate_up_proj` weights instead of `_mod.gate_up_proj` / `_mod.act_fn`.
- Added an independent FP64 Kronecker oracle check and hard tolerance gate (`--allow-parity-fail` opt-out) to `flash_hadamard/bench/fair_3way.py` Track 5b, plus `12N` (`dim=12288`) FP16/BF16 regression tests.

### Packaging

- Deferred `CUDAExtension` construction in `setup.py` until source compilation actually runs inside `build_ext`, so `pip install --no-build-isolation flash-hadamard` downloads a matching prebuilt wheel from GitHub Releases without requiring `CUDA_HOME` or a local CUDA Toolkit.
- Fixed metadata-only command detection in `setup.py` so PEP 517 `dist_info --egg-base ...` invocations do not trigger extension setup.
- Layered pure-Python package sources from `.postN` sdists onto the reused `v0.5.0` prebuilt binary wheel inside `repackage_wheel_version()` (recomputing SHA-256 `RECORD` entries while preserving the compiled `_C` CUDA extension), so `pip install --no-build-isolation flash-hadamard` delivers Python fixes without recompiling CUDA kernels.

### Documentation

- Added direct prebuilt wheel installation links and examples for GitHub Releases (`v0.5.0`) to `README.md`, Quick Start, and Build & Installation.
- Re-measured the 40-layer `Qwen/Qwen4-35B-A3B` SwiGLU outlier profile on GH200 BF16 with the fixed hook (`outliers_gh200.json`: median `35.05× -> 6.93×`, worst Layer 15 `133.91× -> 13.62×`) and updated the Qwen4-35B-A3B page and charts.
- Corrected the Blackwell benchmark tables and notes: clarified that NVIDIA TE 2.21 applies RHT only to columnwise outputs (so rowwise-only `NVFP4Quantizer(..., columnwise=False, with_rht=True)` measures unrotated rowwise RTN), headlined the work-matched MoE fusion comparison (`1.50×` RTX 5090 / `1.23×` GB200 with router weights, H16, and 4/6), and stated the RTX 5090 memory measurement precisely (`23.56 GiB` PyTorch peak tensor memory during `use_cache=False` evaluation out of `31.36 GiB` visible VRAM).
- Fixed the Kronecker BF16 table geometric means on `performance/comparison/accuracy.md` (separating the 5-case BF16 geometric mean — `3.99×` on B200, `2.54×` on GH200, `2.23×` on H100 — from the 12-case FP16/BF16/FP32 mean) and flagged the Ampere/Ada `12N` (`dim=12288`) parity discrepancy pending direct `sm_80`/`sm_86`/`sm_89` FP64-oracle verification.
- The ecosystem comparison on the Qwen4-35B-A3B page lists the rotation sizes QuTLASS supports for MXFP4 and NVFP4 since v0.1 (16, 32, 64 and 128) instead of 16 and 32.

## [0.5.0] - 2026-12-07

First public release.

### Operators

- `hadamard_transform`: full-row Sylvester transform for power-of-two sizes up to 65536 in `float16`, `bfloat16` and `float32`, and Kronecker transforms for other sizes using a catalog matrix as the non-power-of-two factor.
- `block_hadamard_transform`: block-diagonal transform with a Sylvester or custom matrix.
- `fused_hadamard_transform`: permute, SwiGLU, random signs, full-row transform and quantization in one kernel. `swiglu_hadamard_transform` is a preset.
- `rmsnorm_hadamard_quant`: residual add, RMSNorm, random signs, block transform and quantization in one kernel. `rmsnorm_hadamard_fp8` is a preset.
- `rope_hadamard_transform`: RoPE (NeoX or interleaved), head-wise transform and quantization in one kernel, with an exact inverse.
- `moe_swiglu_hadamard_quant`: token gather, SwiGLU, router weights, random signs, transform and quantization in one kernel.
- Catalogs with 93 verified matrices from Dao-AILab fast-hadamard-transform, QuaRot, QuIP# and compressed-tensors. A custom matrix can be passed as a tensor.
- The operators work under `torch.compile(fullgraph=True)` and CUDA Graphs. With autograd, the backward pass applies the exact transpose for non-symmetric matrices.

### Quantization

- Output formats: FP8 (E4M3), MXFP4 with OCP MX or cuDNN scale rounding, and NVFP4 with a global scale and optional Four Over Six block-scale selection.
- Scale layouts: row-major, the two DeepGEMM layouts, and the swizzled 128×4 layout that Blackwell GEMMs read directly.

### GPU support

- Native kernels for Ampere, Ada Lovelace, Hopper and Blackwell, including Grace-based systems on `aarch64`, and a portable fallback for other CUDA GPUs.
- One build can contain every architecture. The kernels for the GPU in use are selected at run time; `active_backend()` and `compiled_archs()` report the selection. `FLASH_HADAMARD_ARCHS` sets which architectures are compiled.
- Ampere has no hardware FP8 conversion, so it uses a software conversion that matches the hardware result for every `float32` input.

### Integrations

- `flash_hadamard.integrations`: `F.scaled_mm` bridges for FP8 on Hopper and for MXFP4 and NVFP4 on Blackwell, a rotated DeepSeek-V3 MLP block, and wrappers for vLLM and SGLang.
- `flash_hadamard.quantization`: `nn.Module` layers, and offline rotation of weights and safetensors checkpoints.
- `flash_hadamard.compat`: the interface of fast-hadamard-transform, for use as a drop-in replacement.

### C++ library

- Standalone C++20 / CUDA library with a CMake build, a test suite and micro-benchmarks. It has no Python dependency and shares its descriptor ABI with the PyTorch extension.

### Benchmarks

- `flash_hadamard/bench/fair_3way.py` compares flash-hadamard with Meta HadaCore and Dao-AILab fast-hadamard-transform. The raw results for eight GPUs are in `benchmarks/fair_3way/`.
- Throughput and decode latency were measured on 24 GPUs across the four generations. The results are on the documentation's performance pages.

### Documentation

- Documentation site at [docs.latrixlabs.com/flash-hadamard](https://docs.latrixlabs.com/flash-hadamard/), built with VitePress from `docs/source/`. Each release line keeps its own copy, and every page can be copied as Markdown.
- Five runnable scripts in `examples/`.
