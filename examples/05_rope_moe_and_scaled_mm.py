"""End-to-end showcase:
  1. RoPE (NeoX & Interleaved) + Block-Hadamard -> BF16 / MXFP4 128x4
  2. MoE Gather + SwiGLU + RouterWeight + Block-H128 -> DeepGEMM FP8
  3. Downstream Integration: Zero-copy PyTorch F.scaled_mm(BlockWise1x128) & RotatedDeepSeekBlock
  4. Offline Weight Rotation: Asymmetric Kronecker (dao:20) invariance + safetensors roundtrip
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file

import flash_hadamard as fh
from flash_hadamard.integrations import (
    RotatedDeepSeekBlock,
    deepgemm_fp8_linear,
    quantize_weight_fp8_block128,
    verify_blackwell_swizzle_32_4_4,
)
from flash_hadamard.quantization import rotate_safetensors_checkpoint, rotate_weight


def main() -> None:
    torch.manual_seed(0)
    device = "cuda"

    # 1. Operator 6: RoPE + Block-Hadamard -> BF16 exact roundtrip & MXFP4 128x4 KV-Cache
    x_q = torch.randn(2, 64, 8, 128, device=device, dtype=torch.bfloat16)
    ang = torch.randn(2, 64, 64, device=device, dtype=torch.float32)
    cos, sin = torch.cos(ang), torch.sin(ang)
    q_rot = fh.rope_hadamard_transform(x_q, cos, sin, interleaved=False)
    q_rt = fh.rope_hadamard_transform(q_rot, cos, sin, interleaved=False, inverse_rope=True)
    k_fp4, k_sc_rm = fh.rope_hadamard_transform(
        x_q, cos, sin, interleaved=True, quant="mxfp4", scale_mode="ocp_mx_v1_1", scale_layout="row_major"
    )
    k_fp4_sw, k_sc_sw = fh.rope_hadamard_transform(
        x_q, cos, sin, interleaved=True, quant="mxfp4", scale_mode="ocp_mx_v1_1", scale_layout="blackwell_swizzled_128x4"
    )
    ok_swz, _ = verify_blackwell_swizzle_32_4_4(k_sc_rm.reshape(-1, 4), k_sc_sw)
    print(f"Op6 RoPE+H128 roundtrip max_err={(x_q - q_rt).abs().max().item():.4f}, MXFP4={tuple(k_fp4_sw.shape)}, swizzle_exact={ok_swz}")

    # 2. Operator 7: MoE Gather + SwiGLU + RouterWeight + Block-H128 -> DeepGEMM MN-major FP8
    gate = torch.randn(64, 2048, device=device, dtype=torch.bfloat16)
    up = torch.randn(64, 2048, device=device, dtype=torch.bfloat16)
    idx = torch.randint(0, 64, (137,), device=device, dtype=torch.int32)
    rw = torch.rand(137, device=device, dtype=torch.float32)
    q_moe, s_moe = fh.moe_swiglu_hadamard_quant(
        gate, up, token_indices=idx, router_weights=rw,
        hadamard_block_size=128, quant="fp8_e4m3", group_size=128, scale_layout="deepgemm_mn_major"
    )
    print(f"Op7 MoE SwiGLU+H128->FP8: q={tuple(q_moe.shape)} ({q_moe.dtype}), scales={tuple(s_moe.shape)} stride={s_moe.stride()}")

    # 3. Zero-copy PyTorch 2.15 F.scaled_mm(BlockWise1x128) & RotatedDeepSeekBlock
    w = torch.randn(512, 512, device=device, dtype=torch.bfloat16)
    w_fp8_t, sb_t = quantize_weight_fp8_block128(w, hadamard_block_size=128)
    x_lin = torch.randn(16, 512, device=device, dtype=torch.bfloat16)
    y_lin = deepgemm_fp8_linear(x_lin, w_fp8_t, sb_t, hadamard_block_size=128)
    blk = RotatedDeepSeekBlock(hidden_size=512, intermediate_size=512, device=device)
    y_blk, _ = blk(x_lin, torch.zeros_like(x_lin))
    y_ref, _ = blk.forward_bf16_reference(x_lin, torch.zeros_like(x_lin))
    cos_blk = torch.nn.functional.cosine_similarity(y_blk.float().flatten(), y_ref.float().flatten(), dim=0).item()
    print(f"Integrations deepgemm_fp8_linear={tuple(y_lin.shape)}, RotatedDeepSeekBlock cos={cos_blk:.5f}")

    # 4. Offline asymmetric Kronecker weight rotation + safetensors roundtrip
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "in.safetensors"
        dst = Path(td) / "out.safetensors"
        w_asym = torch.randn(128, 320, dtype=torch.float32)
        save_file({"layer0.proj.weight": w_asym}, str(src))
        rep = rotate_safetensors_checkpoint(
            src, dst, {"*proj.weight": {"axis": "in", "catalog": "dao", "factor": 20}}, verify=True
        )
        print(f"Offline rotate_safetensors_checkpoint: rotated={rep['num_rotated_tensors']}, max_norm_rel_err={rep['max_norm_rel_err']:.2e}")


if __name__ == "__main__":
    main()
