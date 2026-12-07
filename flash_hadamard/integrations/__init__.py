"""Downstream consumer integrations for flash-hadamard (PyTorch F.scaled_mm, DeepGEMM, vLLM, SGLang)."""

from .scaled_mm import (
    blackwell_mxfp4_linear,
    blackwell_nvfp4_linear,
    deepgemm_fp8_linear,
    quantize_weight_fp8_block128,
    quantize_weight_mxfp4_swizzled,
    quantize_weight_nvfp4_swizzled,
    verify_blackwell_swizzle_32_4_4,
)
from .transformer_block import RotatedDeepSeekBlock
from .vllm_compat import (
    sglang_per_token_group_quant_fp8,
    vllm_fused_add_rms_norm_fp8,
    vllm_mxfp4_hadamard32,
)

__all__ = [
    "blackwell_mxfp4_linear",
    "blackwell_nvfp4_linear",
    "deepgemm_fp8_linear",
    "quantize_weight_fp8_block128",
    "quantize_weight_mxfp4_swizzled",
    "quantize_weight_nvfp4_swizzled",
    "verify_blackwell_swizzle_32_4_4",
    "RotatedDeepSeekBlock",
    "vllm_mxfp4_hadamard32",
    "vllm_fused_add_rms_norm_fp8",
    "sglang_per_token_group_quant_fp8",
]
