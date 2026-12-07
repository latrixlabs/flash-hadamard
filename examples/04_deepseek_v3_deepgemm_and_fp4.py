"""DeepSeek-V3 / DeepGEMM SM90 & SM100 FP8, vLLM MXFP4 (OCP v1.1), NVFP4 Four Over Six & H36."""
from __future__ import annotations

import torch
import flash_hadamard as fh
from flash_hadamard.quantization import BlockQuantHadamard, DeepSeekRMSNormHadamardFP8


def main() -> None:
    # 1. DeepSeek-V3 Residual + RMSNorm + Block-H128 -> 1x128 FP8 (SM90 DeepGEMM MN-major)
    m, k = 13, 7168  # non-multiple-of-4 M tests 16-byte-aligned MN-major stride (1, 16)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    residual = torch.randn_like(x)
    norm_fp8 = DeepSeekRMSNormHadamardFP8(k, hadamard_block_size=128, scale_layout="deepgemm_mn_major").cuda().to(torch.bfloat16)

    q_fp8, scales_mn, res_out = norm_fp8(x, residual)
    assert scales_mn.stride() == (1, 16), f"Expected DeepGEMM aligned stride (1, 16), got {scales_mn.stride()}"
    assert torch.equal(res_out, (x.float() + residual.float()).to(torch.bfloat16))
    print(f"DeepGEMM SM90 FP8: out={tuple(q_fp8.shape)} ({q_fp8.dtype}), scales={tuple(scales_mn.shape)} stride={scales_mn.stride()}")

    # 2. DeepGEMM SM100 Prepacked UE8M0 int32 (4x UE8M0 bytes/int32, low K in low byte)
    q_ue8, scales_ue8, _ = fh.rmsnorm_hadamard_fp8(
        x, residual=residual, norm_weight=norm_fp8.weight,
        hadamard_block_size=128, scale_mode="ue8m0_pow2", scale_layout="deepgemm_ue8m0_packed",
    )
    print(f"DeepGEMM SM100 UE8M0: out={tuple(q_ue8.shape)}, packed_scales={tuple(scales_ue8.shape)} ({scales_ue8.dtype}) stride={scales_ue8.stride()}")

    # 3. vLLM mxfp4_hadamard32: OCP MX v1.1 vs cuDNN ceil scale policy
    vllm_mx = BlockQuantHadamard(hadamard_block_size=32, quant="mxfp4", scale_mode="ocp_mx_v1_1")
    q_mx, sc_mx = vllm_mx(x)
    print(f"vLLM H32+MXFP4 (OCP v1.1): packed={tuple(q_mx.shape)} ({q_mx.dtype}), scales={tuple(sc_mx.shape)} ({sc_mx.dtype})")

    # 4. NVFP4 with supplied global_scale + Four Over Six (MAE selection)
    nv46 = BlockQuantHadamard(hadamard_block_size=16, quant="nvfp4", scale_mode="four_over_six_mae", global_scale=0.25)
    q_nv, sc_nv = nv46(x)
    print(f"NVFP4 H16 Four-Over-Six (MAE): packed={tuple(q_nv.shape)}, local_scales={tuple(sc_nv.shape)} ({sc_nv.dtype})")

    # 5. DeepSeek-V3/R1 dense MLP width 18432 = 36 * 512 (exact H36 Kronecker)
    x_mlp = torch.randn(4, 18432, device="cuda", dtype=torch.bfloat16)
    y_mlp = fh.hadamard_transform(x_mlp, catalog="quarot", factor=36)
    print(f"DeepSeek-V3 H36 (18432): out={tuple(y_mlp.shape)}, finite={bool(torch.isfinite(y_mlp).all())}")


if __name__ == "__main__":
    main()
