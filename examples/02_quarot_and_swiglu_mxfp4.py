#!/usr/bin/env python3
"""
Example 02: QuaRot / SpinQuant FFN R4 online rotation + single-pass fused SwiGLU -> Hadamard -> FP8/MXFP4/NVFP4.
"""

import torch
import flash_hadamard as fh
from flash_hadamard.quantization import FusedSwiGLUHadamard, HadamardQuantLinear


def main() -> None:
    torch.manual_seed(42)
    batch, dim = 64, 4096

    # 1. Online-rotated Linear layer (mathematically invariant: (x H)(H^T W^T) == x W^T)
    x = torch.randn(batch, dim, device="cuda", dtype=torch.bfloat16)
    layer = HadamardQuantLinear(dim, dim, catalog="sylvester", device="cuda", dtype=torch.bfloat16)
    ref_out = torch.nn.functional.linear(x, layer.weight, layer.bias)
    layer.rotate_weight_()  # offline weight rotation
    rot_out = layer(x)      # online activation rotation
    print(f"QuaRot invariance max_err: {(rot_out - ref_out).abs().max().item():.4f}")

    # 2. Single-pass fused SwiGLU + Rademacher ±1 + Hadamard -> MXFP4 (G=32, E8M0 scales)
    gate = torch.randn(batch, dim, device="cuda", dtype=torch.bfloat16)
    up = torch.randn(batch, dim, device="cuda", dtype=torch.bfloat16)
    r4_mxfp4 = FusedSwiGLUHadamard(dim, rademacher=True, seed=7, quant="mxfp4").cuda()
    q_packed, e8m0_scales = r4_mxfp4(gate, up)
    print(f"Fused SwiGLU+Rad+MXFP4 -> packed={tuple(q_packed.shape)} ({q_packed.dtype}), scales={tuple(e8m0_scales.shape)} ({e8m0_scales.dtype})")

    # 3. Single-pass fused Hadamard -> FP8 E4M3 and NVFP4 (G=16, FP8 E4M3 scales)
    q_fp8, s_fp8 = fh.fused_hadamard_transform(x, quant="fp8_e4m3", group_size=128)
    q_nv4, s_nv4 = fh.fused_hadamard_transform(x.half(), quant="nvfp4")
    print(f"Fused FP8(g=128)       -> out={tuple(q_fp8.shape)} ({q_fp8.dtype}), scales={tuple(s_fp8.shape)}")
    print(f"Fused NVFP4(g=16)      -> packed={tuple(q_nv4.shape)} ({q_nv4.dtype}), scales={tuple(s_nv4.shape)} ({s_nv4.dtype})")


if __name__ == "__main__":
    main()
