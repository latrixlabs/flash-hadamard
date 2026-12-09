"""
High-level PyTorch nn.Module quantization & rotation layers powered by flash-hadamard.

Designed for LLM training and inference pipelines (QuaRot, SpinQuant, QuIP#,
compressed-tensors, MR-GPTQ/QuTLASS, PeRQ, FP8/MXFP4/NVFP4):
  - HadamardRotation:      Online full-row Sylvester or Kronecker (H_q ⊗ H_{2^r}) rotation
  - BlockHadamardRotation: Online block-diagonal (Sylvester, ct:32, or custom orthogonal/WUSH)
  - FusedSwiGLUHadamard:   Single-pass QuaRot/SpinQuant R4 FFN down_proj fused SwiGLU + Hadamard
                           (+ optional Rademacher signs and FP8/MXFP4/NVFP4 activation quantization)
  - HadamardQuantLinear:        Drop-in linear layer applying online Hadamard rotation + optional
                                quantization before matmul (supports offline weight pre-rotation)
  - DeepSeekRMSNormHadamardFP8: Single-pass Residual-Add + RMSNorm + H128 -> DeepGEMM SM90/SM100 FP8
  - BlockQuantHadamard:         Single-pass block Sylvester Hadamard -> vLLM MXFP4 / NVFP4 (4/6)
"""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from flash_hadamard import (
    block_hadamard_transform,
    fused_hadamard_transform,
    hadamard_transform,
    rmsnorm_hadamard_fp8,
    rmsnorm_hadamard_quant,
    swiglu_hadamard_transform,
)
from flash_hadamard.catalog import is_power_of_two, resolve_factor


class HadamardRotation(nn.Module):
    """Online orthonormal (or scaled) Hadamard rotation along the last dimension."""

    def __init__(
        self,
        dim: int,
        *,
        catalog: str = "sylvester",
        factor: int | None = None,
        scale: float | None = None,
        transpose: bool = False,
        allow_pad: bool = False,
        rademacher: bool = False,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.catalog = catalog
        self.factor = factor
        self.transpose = bool(transpose)
        self.allow_pad = bool(allow_pad)
        if scale is None:
            if isinstance(catalog, str):
                q, inner = resolve_factor(self.dim, catalog, factor=factor, allow_pad=self.allow_pad)
                padded_dim = q * inner
            else:
                padded_dim = self.dim
            self.scale = 1.0 / math.sqrt(padded_dim)
        else:
            self.scale = float(scale)
        if rademacher:
            gen = torch.Generator()
            if seed is not None:
                gen.manual_seed(int(seed))
            signs = (torch.randint(0, 2, (self.dim,), generator=gen, dtype=torch.int8) * 2 - 1)
            self.register_buffer("signs", signs)
        else:
            self.register_buffer("signs", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            self.signs is not None
            and self.catalog == "sylvester"
            and (self.factor is None or self.factor == 1)
            and not self.transpose
            and is_power_of_two(x.shape[-1])
        ):
            return fused_hadamard_transform(x, signs=self.signs, scale=self.scale)
        inp = x * self.signs.to(x.dtype) if self.signs is not None else x
        return hadamard_transform(
            inp,
            scale=self.scale,
            catalog=self.catalog,
            factor=self.factor,
            transpose=self.transpose,
            allow_pad=self.allow_pad,
        )


class BlockHadamardRotation(nn.Module):
    """Online block-diagonal Hadamard or dense orthogonal/WUSH rotation."""

    def __init__(
        self,
        block_size: int = 32,
        *,
        matrix: str | torch.Tensor = "sylvester",
        scale: float | None = None,
        transpose: bool = False,
        in_place: bool = False,
    ) -> None:
        super().__init__()
        self.block_size = int(block_size)
        self.scale = (1.0 / math.sqrt(self.block_size)) if scale is None else float(scale)
        self.transpose = bool(transpose)
        self.in_place = bool(in_place)
        if isinstance(matrix, torch.Tensor):
            self.matrix_name: str | None = None
            self.register_buffer("custom_matrix", matrix.detach().clone())
        else:
            self.matrix_name = matrix
            self.register_buffer("custom_matrix", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mat: str | torch.Tensor = (
            self.custom_matrix if self.custom_matrix is not None else (self.matrix_name or "sylvester")
        )
        return block_hadamard_transform(
            x,
            self.block_size,
            scale=self.scale,
            matrix=mat,
            transpose=self.transpose,
            in_place=self.in_place and not x.requires_grad,
        )


class FusedSwiGLUHadamard(nn.Module):
    """
    Single-pass QuaRot / SpinQuant / PeRQ R4 FFN activation module:
        y = scale * H_dim @ (signs * (silu(gate) * up))
    Optionally emits quantized (FP8 E4M3 / MXFP4 / NVFP4) activations + group scales
    directly from registers with zero intermediate HBM materialization.
    """

    def __init__(
        self,
        dim: int,
        *,
        rademacher: bool = False,
        seed: int | None = None,
        quant: Literal["none", "fp8_e4m3", "mxfp4", "nvfp4"] | None = None,
        group_size: int | None = None,
        scale: float | None = None,
        scale_mode: Literal[
            "fp32_exact",
            "cudnn_ceil",
            "ue8m0_pow2",
            "ocp_mx_v1_1",
            "four_over_six_mae",
            "four_over_six_mse",
        ] = "fp32_exact",
        scale_layout: Literal["row_major", "blackwell_swizzled_128x4"] = "row_major",
        global_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.quant = quant
        self.group_size = group_size
        self.scale = (1.0 / math.sqrt(self.dim)) if scale is None else float(scale)
        self.scale_mode = scale_mode
        self.scale_layout = scale_layout
        self.global_scale = float(global_scale)
        if rademacher:
            gen = torch.Generator()
            if seed is not None:
                gen.manual_seed(int(seed))
            signs = (torch.randint(0, 2, (self.dim,), generator=gen, dtype=torch.int8) * 2 - 1)
            self.register_buffer("signs", signs)
        else:
            self.register_buffer("signs", None)

    def forward(
        self, gate: torch.Tensor, up: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        return swiglu_hadamard_transform(
            gate,
            up,
            signs=self.signs,
            scale=self.scale,
            quant=self.quant,
            group_size=self.group_size,
            scale_mode=self.scale_mode,
            scale_layout=self.scale_layout,
            global_scale=self.global_scale,
        )


class HadamardQuantLinear(nn.Module):
    """
    Online-rotated Linear layer (QuaRot / QuIP# / compressed-tensors style).

    Can rotate weights offline (`rotate_weight_()`) so forward only runs one online
    Hadamard transform on activations:
        (x H) (H^T W^T) = x (H H^T) W^T = x W^T
    preserving exact mathematical equivalence while suppressing activation outliers.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = True,
        catalog: str = "sylvester",
        factor: int | None = None,
        block_size: int | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.catalog = catalog
        self.factor = factor
        self.block_size = block_size
        self.weight = nn.Parameter(torch.empty((out_features, in_features), device=device, dtype=dtype))
        if bias:
            self.bias = nn.Parameter(torch.empty((out_features,), device=device, dtype=dtype))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            bound = 1.0 / math.sqrt(self.in_features)
            nn.init.uniform_(self.bias, -bound, bound)

    def _rotate(self, t: torch.Tensor) -> torch.Tensor:
        if self.block_size is not None:
            mat = "sylvester" if self.catalog == "sylvester" else self.catalog
            return block_hadamard_transform(t, self.block_size, matrix=mat)
        return hadamard_transform(t, catalog=self.catalog, factor=self.factor)

    @torch.no_grad()
    def rotate_weight_(self) -> None:
        """Apply orthogonal Hadamard rotation to weight rows in-place (offline prep)."""
        self.weight.copy_(self._rotate(self.weight.data))

    @classmethod
    @torch.no_grad()
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        catalog: str = "sylvester",
        factor: int | None = None,
        block_size: int | None = None,
        rotate_weights: bool = True,
    ) -> "HadamardQuantLinear":
        """Wrap an existing nn.Linear and optionally pre-rotate its weights offline."""
        mod = cls(
            linear.in_features,
            linear.out_features,
            bias=linear.bias is not None,
            catalog=catalog,
            factor=factor,
            block_size=block_size,
            device=linear.weight.device,
            dtype=linear.weight.dtype,
        )
        mod.weight.copy_(linear.weight)
        if linear.bias is not None and mod.bias is not None:
            mod.bias.copy_(linear.bias)
        if rotate_weights:
            mod.rotate_weight_()
        return mod

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(self._rotate(x), self.weight, self.bias)


class DeepSeekRMSNormHadamardFP8(nn.Module):
    """
    DeepSeek-V3 / DeepGEMM-compatible pre-GEMM activation producer module:
        residual_out = cast(x + residual) [unrotated]
        y_fp8, scales = quant_fp8_1x128(H_b(signs * RMSNorm(residual_out, weight, eps)))

    Emits SM90 MN-major FP32 scales (`scale_layout="deepgemm_mn_major"`) or SM100
    prepacked UE8M0 int32 scales (`scale_layout="deepgemm_ue8m0_packed"`) directly.
    """

    def __init__(
        self,
        hidden_size: int,
        *,
        hadamard_block_size: int = 128,
        group_size: int = 128,
        scale_mode: Literal["fp32_exact", "ue8m0_pow2"] = "fp32_exact",
        scale_layout: Literal[
            "row_major", "deepgemm_mn_major", "deepgemm_ue8m0_packed", "blackwell_swizzled_128x4"
        ] = "deepgemm_mn_major",
        eps: float = 1e-6,
        rademacher: bool = False,
        seed: int | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.hadamard_block_size = int(hadamard_block_size)
        self.group_size = int(group_size)
        self.scale_mode = scale_mode
        self.scale_layout = scale_layout
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones((self.hidden_size,), device=device, dtype=dtype))
        if rademacher:
            gen = torch.Generator()
            if seed is not None:
                gen.manual_seed(int(seed))
            signs = (torch.randint(0, 2, (self.hidden_size,), generator=gen, dtype=torch.int8) * 2 - 1)
            self.register_buffer("signs", signs.to(device=device))
        else:
            self.register_buffer("signs", None)

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
        *,
        residual_in_place: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return rmsnorm_hadamard_fp8(
            x,
            residual=residual,
            norm_weight=self.weight,
            signs=self.signs,
            hadamard_block_size=self.hadamard_block_size,
            group_size=self.group_size,
            scale_mode=self.scale_mode,
            scale_layout=self.scale_layout,
            eps=self.eps,
            residual_in_place=residual_in_place,
        )


class BlockQuantHadamard(nn.Module):
    """
    Single-pass block Sylvester Hadamard + microscaling FP4/FP8 quantizer.

    Covers vLLM `mxfp4_hadamard32` (OCP MX v1.1 or cuDNN scale policy) and NVFP4
    with supplied `global_scale` and optional Four Over Six (MAE/MSE) selection.
    """

    def __init__(
        self,
        hadamard_block_size: int = 32,
        *,
        quant: Literal["fp8_e4m3", "mxfp4", "nvfp4"] = "mxfp4",
        group_size: int | None = None,
        scale_mode: Literal[
            "fp32_exact",
            "cudnn_ceil",
            "ue8m0_pow2",
            "ocp_mx_v1_1",
            "four_over_six_mae",
            "four_over_six_mse",
        ] = "ocp_mx_v1_1",
        scale_layout: Literal[
            "row_major", "deepgemm_mn_major", "deepgemm_ue8m0_packed", "blackwell_swizzled_128x4"
        ] = "row_major",
        global_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.hadamard_block_size = int(hadamard_block_size)
        self.quant = quant
        self.group_size = group_size
        self.scale_mode = scale_mode
        self.scale_layout = scale_layout
        self.global_scale = float(global_scale)

    def forward(
        self,
        x: torch.Tensor,
        *,
        global_scale: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        gs = self.global_scale if global_scale is None else float(global_scale)
        q_out, scales = rmsnorm_hadamard_quant(
            x,
            hadamard_block_size=self.hadamard_block_size,
            quant=self.quant,
            group_size=self.group_size,
            scale_mode=self.scale_mode,
            scale_layout=self.scale_layout,
            global_scale=gs,
        )
        return q_out, scales
