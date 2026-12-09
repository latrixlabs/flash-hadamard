"""
End-to-end Rotated DeepSeek-V3 / Llama-style Transformer MLP+Attention Block powered by
flash-hadamard + PyTorch 2.15 native BlockWise1x128/128x128 F.scaled_mm.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

import flash_hadamard as fh
from .scaled_mm import (
    _align_scale_b_for_scaled_mm,
    _has_blockwise_scaled_mm,
    deepgemm_fp8_linear,
    quantize_weight_fp8_block128,
)


class RotatedDeepSeekBlock(nn.Module):
    """
    Production-representative pre-norm residual MLP block demonstrating end-to-end
    Hadamard invariance + single-pass FP8 quantization:

        1. Single-pass Residual-Add + RMSNorm + H128 -> DeepGEMM MN-major 1x128 FP8
        2. Zero-copy F.scaled_mm(BlockWise1x128, BlockWise128x128) for gate_proj & up_proj
        3. Single-pass SwiGLU + Rademacher + H_inter -> FP8 (or BF16) + rotated down_proj
    """

    def __init__(
        self,
        hidden_size: int = 4096,
        intermediate_size: int = 4096,
        *,
        hadamard_block_size: int = 128,
        eps: float = 1e-6,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        if (hidden_size % 128) != 0 or (intermediate_size % 128) != 0:
            raise ValueError("hidden_size and intermediate_size must be multiples of 128")
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.hadamard_block_size = int(hadamard_block_size)
        self.eps = float(eps)

        self.norm_weight = nn.Parameter(torch.ones(hidden_size, device=device, dtype=dtype))
        # Reference BF16 weights (for calibration / exact parity testing)
        self.gate_proj_bf16 = nn.Parameter(
            torch.randn(intermediate_size, hidden_size, device=device, dtype=dtype) * (hidden_size ** -0.5)
        )
        self.up_proj_bf16 = nn.Parameter(
            torch.randn(intermediate_size, hidden_size, device=device, dtype=dtype) * (hidden_size ** -0.5)
        )
        self.down_proj_bf16 = nn.Parameter(
            torch.randn(hidden_size, intermediate_size, device=device, dtype=dtype) * (intermediate_size ** -0.5)
        )

        self.register_buffer("w_gate_fp8_t", None)
        self.register_buffer("s_gate_t", None)
        self.register_buffer("w_up_fp8_t", None)
        self.register_buffer("s_up_t", None)
        self.register_buffer("w_down_rot", None)
        self.prepare_quantized_weights()

    @torch.no_grad()
    def prepare_quantized_weights(self) -> None:
        """Offline rotate & quantize gate/up/down weights to match online Hadamard rotations."""
        wg, sg = quantize_weight_fp8_block128(
            self.gate_proj_bf16.data, hadamard_block_size=self.hadamard_block_size
        )
        wu, su = quantize_weight_fp8_block128(
            self.up_proj_bf16.data, hadamard_block_size=self.hadamard_block_size
        )
        self.w_gate_fp8_t = wg
        self.s_gate_t = sg
        self.w_up_fp8_t = wu
        self.s_up_t = su
        # Rotate down_proj along its input axis (intermediate_size) to cancel online SwiGLU Hadamard
        if (self.intermediate_size & (self.intermediate_size - 1)) == 0:
            self.w_down_rot = fh.hadamard_transform(self.down_proj_bf16.data)
        else:
            self.w_down_rot = fh.block_hadamard_transform(self.down_proj_bf16.data, self.hadamard_block_size)

    def forward_bf16_reference(
        self, x: torch.Tensor, residual: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Unfused BF16 reference (exact mathematical target)."""
        res_out = (x + residual).to(x.dtype)
        h_f = res_out.float()
        inv_rms = torch.rsqrt(h_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        normed = (h_f * inv_rms * self.norm_weight.float()).to(x.dtype)
        gate = F.linear(normed, self.gate_proj_bf16)
        up = F.linear(normed, self.up_proj_bf16)
        act = F.silu(gate.float()).to(x.dtype) * up
        out = F.linear(act, self.down_proj_bf16)
        return out, res_out

    def forward(
        self, x: torch.Tensor, residual: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-pass fused Hadamard + BlockWise1x128 FP8 forward pass."""
        orig_shape = x.shape[:-1]
        K = x.shape[-1]
        x_2d = x.reshape(-1, K)
        res_2d = residual.reshape(-1, K)
        M = x_2d.shape[0]

        # 1. Single-pass Residual + RMSNorm + H128 -> DeepGEMM MN-major FP8 (shared by gate & up)
        q_a, sa_mn, res_out_2d = fh.rmsnorm_hadamard_fp8(
            x_2d,
            residual=res_2d,
            norm_weight=self.norm_weight,
            hadamard_block_size=self.hadamard_block_size,
            group_size=128,
            scale_mode="fp32_exact",
            scale_layout="deepgemm_mn_major",
            eps=self.eps,
        )
        # 2. Zero-copy BlockWise1x128/128x128 FP8 GEMMs (Hopper SM90) or exact dequant fallback (SM100+)
        if _has_blockwise_scaled_mm(x_2d.device):
            if (M % 4) == 0 and sa_mn.stride(1) == M:
                q_mm, sa_mm = q_a, sa_mn
                slice_m = False
            else:
                m_pad = ((M + 3) // 4) * 4
                q_mm = torch.zeros((m_pad, K), device=q_a.device, dtype=q_a.dtype)
                q_mm[:M].copy_(q_a)
                if sa_mn.stride(1) == m_pad:
                    sa_mm = sa_mn.as_strided((m_pad, K // 128), (1, m_pad))
                    sa_mm[M:].fill_(1.0)
                else:
                    sa_mm = torch.ones((K // 128, m_pad), device=sa_mn.device, dtype=sa_mn.dtype).t()
                    sa_mm[:M].copy_(sa_mn)
                slice_m = True

            s_gate_mm = _align_scale_b_for_scaled_mm(self.s_gate_t)
            s_up_mm = _align_scale_b_for_scaled_mm(self.s_up_t)
            gate = F.scaled_mm(
                q_mm, self.w_gate_fp8_t,
                scale_a=sa_mm, scale_recipe_a=F.ScalingType.BlockWise1x128,
                scale_b=s_gate_mm, scale_recipe_b=F.ScalingType.BlockWise128x128,
                output_dtype=x.dtype,
            )
            up = F.scaled_mm(
                q_mm, self.w_up_fp8_t,
                scale_a=sa_mm, scale_recipe_a=F.ScalingType.BlockWise1x128,
                scale_b=s_up_mm, scale_recipe_b=F.ScalingType.BlockWise128x128,
                output_dtype=x.dtype,
            )
            if slice_m:
                gate = gate[:M].contiguous()
                up = up[:M].contiguous()
        else:
            a_f = (q_a.float().view(M, K // 128, 128) * sa_mn.float().unsqueeze(-1)).reshape(M, K).to(x.dtype)
            I = self.intermediate_size
            wg_f = (
                self.w_gate_fp8_t.t().float().view(I // 128, 128, K // 128, 128)
                * self.s_gate_t.t().float()[:, None, :, None]
            ).reshape(I, K).to(x.dtype)
            wu_f = (
                self.w_up_fp8_t.t().float().view(I // 128, 128, K // 128, 128)
                * self.s_up_t.t().float()[:, None, :, None]
            ).reshape(I, K).to(x.dtype)
            gate = F.linear(a_f, wg_f)
            up = F.linear(a_f, wu_f)

        # 3. Single-pass SwiGLU + Hadamard -> rotated down_proj
        if (self.intermediate_size & (self.intermediate_size - 1)) == 0:
            act_rot = fh.swiglu_hadamard_transform(gate, up)
        else:
            act_rot = fh.block_hadamard_transform(
                F.silu(gate.float()).to(x.dtype) * up, self.hadamard_block_size
            )
        out_2d = F.linear(act_rot, self.w_down_rot)
        return out_2d.reshape(*orig_shape, self.hidden_size), res_out_2d.reshape(*orig_shape, K)
