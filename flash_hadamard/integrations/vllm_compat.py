"""Drop-in serving adapters matching vLLM and SGLang quantization producer conventions."""

from __future__ import annotations

import torch
import flash_hadamard as fh


def vllm_mxfp4_hadamard32(
    x: torch.Tensor,
    *,
    ocp_mx_v1_1: bool = True,
    swizzle_128x4: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Drop-in replacement for vLLM's online Block-H32 -> MXFP4 activation producer.
    Returns (packed_fp4_uint8 [..., K//2], scales_ue8m0_uint8).
    """
    return fh.rmsnorm_hadamard_quant(
        x,
        hadamard_block_size=32,
        quant="mxfp4",
        group_size=32,
        scale_mode="ocp_mx_v1_1" if ocp_mx_v1_1 else "cudnn_ceil",
        scale_layout="blackwell_swizzled_128x4" if swizzle_128x4 else "row_major",
    )


def vllm_fused_add_rms_norm_fp8(
    x: torch.Tensor,
    residual: torch.Tensor | None,
    weight: torch.Tensor,
    *,
    eps: float = 1e-6,
    hadamard_block_size: int = 0,
    group_size: int = 128,
    ue8m0_packed: bool = False,
    swizzle_128x4: bool = False,
    residual_in_place: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Drop-in replacement for vLLM's fused_add_rms_norm + group FP8 quantization.

    Rotation is opt-in (`hadamard_block_size=0` by default) so calling this
    wrapper without pre-rotated downstream weights matches standard unrotated
    FP8 quantization. Pass `hadamard_block_size=128` (or 16/32/64) when
    downstream weights have been rotated offline to match.
    """
    if swizzle_128x4:
        scale_mode = "ue8m0_pow2"
        scale_layout = "blackwell_swizzled_128x4"
    elif ue8m0_packed:
        scale_mode = "ue8m0_pow2"
        scale_layout = "deepgemm_ue8m0_packed"
    else:
        scale_mode = "fp32_exact"
        scale_layout = "deepgemm_mn_major"

    return fh.rmsnorm_hadamard_fp8(
        x,
        residual=residual,
        norm_weight=weight,
        hadamard_block_size=hadamard_block_size,
        group_size=group_size,
        scale_mode=scale_mode,
        scale_layout=scale_layout,
        eps=eps,
        residual_in_place=residual_in_place,
    )


def sglang_per_token_group_quant_fp8(
    x: torch.Tensor,
    group_size: int = 128,
    eps: float = 1e-10,
    column_major_scales: bool = False,
    scale_tma_aligned: bool = False,
    scale_ue8m0: bool = False,
    *,
    hadamard_block_size: int = 0,
    ue8m0: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Drop-in replacement for SGLang / DeepGEMM `per_token_group_quant_fp8`.

    Matches SGLang's positional signature `(x, group_size=128, eps=1e-10,
    column_major_scales=False, scale_tma_aligned=False, scale_ue8m0=False)` and
    defaults to unrotated FP8 quantization (`hadamard_block_size=0`) so model
    numerics are unchanged unless online rotation is explicitly opted into
    (e.g. `hadamard_block_size=128` paired with offline-rotated weights).
    """
    use_ue8m0 = bool(scale_ue8m0) if ue8m0 is None else bool(ue8m0)
    if use_ue8m0 and column_major_scales and group_size == 128:
        scale_mode = "ue8m0_pow2"
        scale_layout = "deepgemm_ue8m0_packed"
    elif column_major_scales:
        scale_mode = "ue8m0_pow2" if use_ue8m0 else "fp32_exact"
        scale_layout = "deepgemm_mn_major"
    else:
        scale_mode = "ue8m0_pow2" if use_ue8m0 else "fp32_exact"
        scale_layout = "row_major"

    return fh.rmsnorm_hadamard_fp8(
        x,
        hadamard_block_size=hadamard_block_size,
        group_size=group_size,
        scale_mode=scale_mode,
        scale_layout=scale_layout,
        eps=eps,
    )
