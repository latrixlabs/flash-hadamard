# Changelog

All notable changes to flash-hadamard are documented in this file.

## [Unreleased]

### Documentation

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
