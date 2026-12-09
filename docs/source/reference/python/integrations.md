# Integrations

| Symbol | Role |
|---|---|
| `quantize_weight_fp8_block128` | Rotates a weight offline and quantizes it to FP8 in 128×128 blocks; returns column-major `(w_fp8_t, scales_b_t)` |
| `deepgemm_fp8_linear` | Passes the output of `rmsnorm_hadamard_fp8` to `F.scaled_mm(BlockWise1x128, BlockWise128x128)` in PyTorch 2.15 without copying |
| `quantize_weight_mxfp4_swizzled` / `blackwell_mxfp4_linear` | `H32` and MXFP4 with 128x4 scales in one pass, passed to `F.scaled_mm(BlockWise1x32, SWIZZLE_32_4_4)` on Blackwell without copying |
| `quantize_weight_nvfp4_swizzled` / `blackwell_nvfp4_linear` | `H16` and NVFP4 with Four Over Six and 128x4 scales in one pass, passed to `F.scaled_mm([BlockWise1x16, TensorWise], SWIZZLE_32_4_4)` on Blackwell without copying |
| `RotatedDeepSeekBlock` | Pre-norm residual MLP block: FP8 `gate` and `up` projections, and a fused SwiGLU and Hadamard step before `down` |
| `verify_blackwell_swizzle_32_4_4` | Checks the 128x4 scale layout against `F.SwizzleType.SWIZZLE_32_4_4` and CUTLASS `SfKMajorAtom` |
| `vllm_mxfp4_hadamard32` / `vllm_fused_add_rms_norm_fp8` / `sglang_per_token_group_quant_fp8` | Wrappers for vLLM and SGLang with no dependency on either project (`vllm_fused_add_rms_norm_fp8` and `sglang_per_token_group_quant_fp8` default to `hadamard_block_size=0` so unrotated models keep exact numerics; pass `hadamard_block_size=128` for pre-rotated weights) |
| `rotate_weight` / `rotate_glu_mlp_pair` / `rotate_safetensors_checkpoint` | Offline rotation of weights and `.safetensors` checkpoints on the GPU, for symmetric and non-symmetric catalogs |
