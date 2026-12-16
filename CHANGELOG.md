# Changelog

All notable changes to flash-hadamard are documented in this file.

## [Unreleased]

### Documentation

- The README and documentation banner now illustrate the Hadamard matrix and its butterfly stages.
- Benchmark figures use the documentation theme, with distinct series markers in the README comparison.

## [0.5.1] - 2026-12-09

Full binary wheel release (rebuilding all prebuilt multi-architecture wheels with C++/CUDA, PyTorch custom-op, Python integration, packaging, and documentation fixes since `0.5.0`).

### Fixed — C++/CUDA Kernels

- **NVFP4 `dim=16` warp-shuffle deadlock (`portable_fallback.cu`)**: Padded the `fused_fallback_kernel` warp-shuffle loop bound to a full 32-lane warp (`(chunk + 31) & ~31`) with `valid = (j < chunk)`, eliminating a deterministic deadlock under `compute-sanitizer --tool synccheck` when `dim == 16 < 32`.
- **Wide FP8 groups in `portable_fallback.cu` (`group_size > 4096`)**: Fixed `fused_fallback_kernel` for `dim > 4096` and `group_size > 4096` (e.g., `dim=16384, group_size=8192`) so all groups `>= 1` are reduced, scaled, and quantized with exact `blackwell_swizzled_128x4` and `row_major` scale offsets.
- **MoE `dim=8192` full-row & wide-group SMEM limits (`rope_moe_fallback.cu`)**: Added exact FP64 2-chunk factorization $H_{8192} = H_2 \otimes H_{4096}$ in 32 KiB SMEM for `moe_swiglu_hadamard_quant(..., hadamard_block_size=0)` at `dim=8192`, added a 2-pass `<=2 KiB` SMEM path for blocked wide-group FP8 (`group_size > 4096`), and capped dynamic SMEM to `<=32 KiB` across all GPUs.
- **Negative `scale` in `rank4096` NVFP4 (`sm80/fused.cu`, `sm100a/fused.cu`, `sm120a/fused.cu`)**: Applied `fabsf(eff_scale)` when computing `inv_6gs`, preventing negative/zero FP8 E4M3 block scales when `scale < 0`.

### Fixed — PyTorch Bindings & Custom Ops

- **Sound `in_place` / `residual_in_place` schemas (`hadamardOp.cpp`, `custom_ops.py`)**: Registered four dedicated mutating `Tensor(a!)` custom ops (`hadamard_pow2_`, `hadamard_kron_`, `block_hadamard_`, `rmsnorm_hadamard_quant_residual_`) with matching FakeTensor kernels and rejected `in_place=True` on functional op variants, eliminating `torch.compile` dead-code-elimination and aliasing hazards (verified via `torch.library.opcheck` across all 11 custom ops).
- **Empty-batch `[0, D]` quantized outputs & validation (`hadamardOp.cpp`)**: Fixed `fused_hadamard_cuda` on `rows == 0` to emit exact quantized output/scale shapes and dtypes matching FakeTensor metadata, and moved CUDA/dimension/matrix validation ahead of `numel() == 0` early returns in `hadamard_pow2`, `hadamard_kron`, and `block_hadamard`.
- **Stricter C++ input validation (`hadamardOp.cpp`)**: Tightened `in_place=True` checks on `hadamard_kron` and `block_hadamard` to reject `.expand(...)` and overlapping `as_strided` views (while preserving non-overlapping 2D row-strided slices); tightened `rope_hadamard` to require exact `cos`/`sin` length parity; rejected non-empty `token_indices` on 0-row `gate`/`up` in `moe_fused_hadamard`.
- **Cold-start `torch.compile(fullgraph=True)` tracing**: Eagerly register `_C` custom ops and load `_MANIFEST` at import time so Dynamo never traces lazy `importlib` or JSON I/O inside compiled graphs.

### Fixed — Python API, Quantization & Integrations

- **SGLang & vLLM drop-in adapters (`flash_hadamard/integrations/vllm_compat.py`)**: Matched SGLang's exact positional signature for `sglang_per_token_group_quant_fp8(x, group_size=128, ...)` and changed default `hadamard_block_size` to `0` (opt-in rotation only) on both `sglang_per_token_group_quant_fp8` and `vllm_fused_add_rms_norm_fp8` so unrotated models are never silently altered.
- **Hopper `F.scaled_mm` `scale_b` TMA alignment (`scaled_mm.py`, `transformer_block.py`)**: Added `_align_scale_b_for_scaled_mm()` to pad col-major `BlockWise128x128` weight scales to 4-row alignment (`K % 512 != 0`, e.g., `K = 256, 384, 768`), zero-copy when `K % 512 == 0`, fixing PyTorch 2.15 `deepgemm_fp8_linear` and `RotatedDeepSeekBlock` crashes on non-512-multiple widths.
- **`HadamardRotation` padding & `fused_hadamard` autograd (`modules.py`, `custom_ops.py`)**: Fixed `HadamardRotation(dim, rademacher=True, allow_pad=True)` for non-power-of-2 widths (e.g., `dim=100`) and registered exact autograd backward for `fused_hadamard_transform(..., quant=None)` supporting `x`, `gate`, `signs`, and `perm`.
- **Offline block weight rotation (`flash_hadamard/quantization/rotate.py`)**: Fixed `_apply_hadamard_rows` dropping string `catalog` and `transpose` arguments when `block_size` is set (e.g., `rotate_weight(W, block_size=32, catalog="compressed_tensors")` now applies the `compressed_tensors` Paley-32 matrix instead of silently falling back to Sylvester, and raises `ValueError` on unsupported `(catalog, block_size)` pairs).
- **Qwen4 outlier measurement hook (`examples/06_qwen4_35b_a3b_hadamard_quant.py`)**: Fixed a loop-variable closure bug in `_measure_activation_outliers` where all 40 per-layer SwiGLU hooks read layer 39's weights instead of `_mod.gate_up_proj` / `_mod.act_fn`.
- **Kronecker FP64 oracle gate (`flash_hadamard/bench/fair_3way.py`)**: Added an independent FP64 Kronecker oracle check and hard tolerance gate (`--allow-parity-fail` opt-out) to Track 5b, plus `12N` (`dim=12288`) FP16/BF16 regression tests.

### Packaging

- Deferred `CUDAExtension` construction in `setup.py` until source compilation actually runs inside `build_ext`, so `pip install --no-build-isolation flash-hadamard` downloads a matching prebuilt wheel from GitHub Releases without requiring `CUDA_HOME` or a local CUDA Toolkit.
- Fixed metadata-only command detection in `setup.py` so PEP 517 `dist_info --egg-base ...` invocations do not trigger extension setup.
- Added pure-Python wheel overlay support in `repackage_wheel_version()` (preserving compiled `_C*.so` and recomputing SHA-256 `RECORD` entries) for future `.postN` releases.

### Documentation

- Documented the exact RoPE inverse scale condition ($s_{\text{fwd}} \cdot s_{\text{inv}} = 1 / D$) and updated vLLM/SGLang integration docs for `hadamard_block_size=0` defaults.
- Added direct prebuilt wheel installation links and examples for GitHub Releases (`v0.5.1`) to `README.md`, Quick Start, and Build & Installation.
- Re-measured the 40-layer `Qwen/Qwen4-35B-A3B` SwiGLU outlier profile on GH200 BF16 with the fixed hook (`outliers_gh200.json`: median `35.05× -> 6.93×`, worst Layer 15 `133.91× -> 13.62×`) and updated the Qwen4-35B-A3B page and charts.
- Corrected the Blackwell benchmark tables and notes: clarified that NVIDIA TE 2.21 applies RHT only to columnwise outputs (so rowwise-only `NVFP4Quantizer(..., columnwise=False, with_rht=True)` measures unrotated rowwise RTN), headlined the work-matched MoE fusion comparison (`1.50×` RTX 5090 / `1.23×` GB200 with router weights, H16, and 4/6), and stated the RTX 5090 memory measurement precisely (`23.56 GiB` PyTorch peak tensor memory during `use_cache=False` evaluation out of `31.36 GiB` visible VRAM).
- Fixed the Kronecker BF16 table geometric means on `performance/comparison/accuracy.md` (`3.99×` on B200, `2.53×` on GH200, `2.23×` on H100), updated the decode FHT speedup range on `performance/comparison/results.md` (`1.76×–1.96×`), updated the README example count (`seven runnable scripts`), and flagged the Ampere/Ada `12N` (`dim=12288`) parity discrepancy pending direct `sm_80`/`sm_86`/`sm_89` FP64-oracle verification.
- Updated QuTLASS supported rotation sizes on the Qwen4-35B-A3B page (`16, 32, 64, 128`).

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
