"""
Zero-copy PyTorch 2.15 F.scaled_mm (BlockWise1x128 / BlockWise128x128) & Blackwell
SWIZZLE_32_4_4 (CUTLASS SfKMajorAtom 128x4) downstream consumer bridge.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

import flash_hadamard as fh


def _has_blockwise_scaled_mm(device: torch.device | None = None) -> bool:
    if not (
        hasattr(F, "scaled_mm")
        and hasattr(F, "ScalingType")
        and hasattr(F.ScalingType, "BlockWise1x128")
        and hasattr(F.ScalingType, "BlockWise128x128")
    ):
        return False
    # PyTorch 2.15 cuBLASLt DeepSeek (1x128, 128x128) scaling is SM90-only (Hopper).
    # On Blackwell (SM100/SM103/SM120) use MXFP4/NVFP4 SWIZZLE_32_4_4 or exact dequant fallback.
    if device is not None and device.type == "cuda":
        return torch.cuda.get_device_capability(device)[0] == 9
    return True


def _has_blackwell_fp4_scaled_mm(device: torch.device, *, mxfp4: bool) -> bool:
    if not (
        hasattr(F, "scaled_mm")
        and hasattr(torch, "float4_e2m1fn_x2")
        and hasattr(F, "ScalingType")
        and hasattr(F, "SwizzleType")
        and hasattr(F.SwizzleType, "SWIZZLE_32_4_4")
    ):
        return False
    if device.type != "cuda":
        return False
    maj, mn = torch.cuda.get_device_capability(device)
    if mxfp4:
        # PyTorch 2.15 cuBLASLt MXFP4 requires datacenter Blackwell (sm_100 / sm_103).
        return maj == 10 and hasattr(torch, "float8_e8m0fnu") and hasattr(F.ScalingType, "BlockWise1x32")
    # NVFP4 cuBLASLt runs on all Blackwell (sm_100 / sm_103 / sm_120).
    return maj >= 10 and hasattr(F.ScalingType, "BlockWise1x16")


def _unswizzle_128x4(scales_swz: torch.Tensor, rows: int, num_groups: int) -> torch.Tensor:
    """Invert CUTLASS 128x4 (SWIZZLE_32_4_4) layout back to logical [rows, num_groups]."""
    m_pad = ((rows + 127) // 128) * 128
    kg_pad = ((num_groups + 3) // 4) * 4
    unswz = (
        scales_swz.view(m_pad // 128, kg_pad // 4, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .view(m_pad, kg_pad)
    )
    return unswz[:rows, :num_groups]


def _dequant_e2m1_packed(packed_u8: torch.Tensor) -> torch.Tensor:
    """Decode packed uint8 [..., K//2] (2x E2M1 nibbles/byte) to float32 [..., K]."""
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        device=packed_u8.device,
        dtype=torch.float32,
    )
    lo = lut[(packed_u8 & 0x0F).to(torch.long)]
    hi = lut[((packed_u8 >> 4) & 0x0F).to(torch.long)]
    return torch.stack([lo, hi], dim=-1).reshape(*packed_u8.shape[:-1], packed_u8.shape[-1] * 2)


@torch.no_grad()
def quantize_weight_fp8_block128(
    weight: torch.Tensor,
    *,
    hadamard_block_size: int = 128,
    signs: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Offline prepare a Linear weight [N, K] for Hadamard-invariant 1x128 / 128x128 FP8 GEMM:
        1. Optional Rademacher sign multiply along K
        2. Optional orthonormal block-Sylvester H_b rotation along K (matching online activation H_b)
        3. 128x128 block absmax FP8 E4M3FN quantization

    Returns:
        (w_fp8_t, scales_b_t) with exact col-major strides ready for zero-copy F.scaled_mm:
          - w_fp8_t:    [K, N] float8_e4m3fn, stride (1, K)
          - scales_b_t: [K // 128, N // 128] float32, stride (1, K // 128)
    """
    if weight.ndim != 2:
        raise ValueError(f"weight must be 2D [N, K], got {tuple(weight.shape)}")
    N, K = weight.shape
    if (N % 128) != 0 or (K % 128) != 0:
        raise ValueError(f"BlockWise128x128 requires N and K divisible by 128, got ({N}, {K})")

    w = weight.contiguous()
    if signs is not None:
        w = w * signs.to(device=w.device, dtype=w.dtype)
    if hadamard_block_size > 0:
        w = fh.block_hadamard_transform(w, hadamard_block_size)

    w_blk = w.float().view(N // 128, 128, K // 128, 128)
    scales_nk = (w_blk.abs().amax(dim=(1, 3)) / 448.0).clamp(min=1e-12)  # [N//128, K//128]
    w_fp8_nk = (
        (w_blk / scales_nk[:, None, :, None])
        .reshape(N, K)
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
        .contiguous()
    )
    # Transpose views give exact col-major strides (1, K) and (1, K//128) required by F.scaled_mm.
    return w_fp8_nk.t(), scales_nk.contiguous().t()


def _align_scale_b_for_scaled_mm(scales_b_t: torch.Tensor) -> torch.Tensor:
    """Pad col-major BlockWise128x128 scale_b [K//128, N//128] to 4-row alignment when needed.

    PyTorch 2.15 cuBLASLt BlockWise128x128 requires scale_b.shape[0] % 4 == 0
    (16-byte TMA alignment along K//128). Zero-copy no-op when K % 512 == 0.
    """
    kb, nb = scales_b_t.shape
    if (kb % 4) == 0:
        return scales_b_t
    kb_pad = ((kb + 3) // 4) * 4
    sb_pad = torch.ones((nb, kb_pad), device=scales_b_t.device, dtype=scales_b_t.dtype).t()
    sb_pad[:kb].copy_(scales_b_t)
    return sb_pad


def deepgemm_fp8_linear(
    x: torch.Tensor,
    w_fp8_t: torch.Tensor,
    scales_b_t: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    signs: torch.Tensor | None = None,
    hadamard_block_size: int = 128,
    eps: float = 1e-6,
    output_dtype: torch.dtype = torch.bfloat16,
    residual_in_place: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """
    Single-pass Residual-Add + RMSNorm + H_b -> DeepGEMM MN-major 1x128 FP8 producer
    wired directly into PyTorch 2.15 native F.scaled_mm(BlockWise1x128, BlockWise128x128).

    When M % 4 == 0, activation scales flow zero-copy with stride (1, M) directly into F.scaled_mm.
    Returns `y` (when residual is None) or `(y, residual_out)`.
    """
    orig_shape = x.shape[:-1]
    K = x.shape[-1]
    x_2d = x.reshape(-1, K)
    res_2d = residual.reshape(-1, K) if residual is not None else None
    M = x_2d.shape[0]

    prod = fh.rmsnorm_hadamard_fp8(
        x_2d,
        residual=res_2d,
        norm_weight=norm_weight,
        signs=signs,
        hadamard_block_size=hadamard_block_size,
        group_size=128,
        scale_mode="fp32_exact",
        scale_layout="deepgemm_mn_major",
        eps=eps,
        residual_in_place=residual_in_place,
    )
    if res_2d is not None:
        q_a, sa_mn, res_out_2d = prod
    else:
        q_a, sa_mn = prod
        res_out_2d = None

    if _has_blockwise_scaled_mm(x_2d.device):
        scales_b_mm = _align_scale_b_for_scaled_mm(scales_b_t)
        # cuBLASLt BlockWise1x128 requires M % 4 == 0 and scale_a stride (1, M_eff),
        # matching DeepGEMM MN-major's 16-byte TMA row alignment (aligned_M = ceil(M/4)*4).
        if (M % 4) == 0 and sa_mn.stride(1) == M:
            y_2d = F.scaled_mm(
                q_a,
                w_fp8_t,
                scale_a=sa_mn,
                scale_recipe_a=F.ScalingType.BlockWise1x128,
                scale_b=scales_b_mm,
                scale_recipe_b=F.ScalingType.BlockWise128x128,
                bias=bias,
                output_dtype=output_dtype,
            )
        else:
            m_pad = ((M + 3) // 4) * 4
            pad = m_pad - M
            q_pad = torch.zeros((m_pad, K), device=q_a.device, dtype=q_a.dtype)
            q_pad[:M].copy_(q_a)
            # Reuse sa_mn's existing [K//128, aligned_M] backing storage zero-copy when aligned_M == m_pad.
            if sa_mn.stride(1) == m_pad:
                sa_pad = sa_mn.as_strided((m_pad, K // 128), (1, m_pad))
                sa_pad[M:].fill_(1.0)
            else:
                sa_pad = torch.ones((K // 128, m_pad), device=sa_mn.device, dtype=sa_mn.dtype).t()
                sa_pad[:M].copy_(sa_mn)
            y_2d = F.scaled_mm(
                q_pad,
                w_fp8_t,
                scale_a=sa_pad,
                scale_recipe_a=F.ScalingType.BlockWise1x128,
                scale_b=scales_b_mm,
                scale_recipe_b=F.ScalingType.BlockWise128x128,
                bias=bias,
                output_dtype=output_dtype,
            )[:M]
    else:
        # Exact reference fallback when running on older PyTorch without BlockWise1x128 scaled_mm.
        a_f = (q_a.float().view(M, K // 128, 128) * sa_mn.float().unsqueeze(-1)).reshape(M, K)
        N = w_fp8_t.shape[1]
        w_f = (
            w_fp8_t.t().float().view(N // 128, 128, K // 128, 128)
            * scales_b_t.t().float()[:, None, :, None]
        ).reshape(N, K)
        y_2d = F.linear(a_f.to(output_dtype), w_f.to(output_dtype), bias)

    y = y_2d.reshape(*orig_shape, y_2d.shape[-1])
    if res_out_2d is not None:
        return y, res_out_2d.reshape(*orig_shape, K)
    return y


def verify_blackwell_swizzle_32_4_4(
    scales_row_major: torch.Tensor,
    scales_swizzled_128x4: torch.Tensor,
) -> tuple[bool, int]:
    """
    Verify bit-exact equivalence between logical row-major block scales [M, K_g]
    and Blackwell CUTLASS SfKMajorAtom / PyTorch SwizzleType.SWIZZLE_32_4_4
    swizzled buffer [round_up(M, 128), round_up(K_g, 4)] (with zero-padded tail).

    Returns (all_exact, num_mismatches).
    """
    M, Kg = scales_row_major.shape
    M_pad = ((M + 127) // 128) * 128
    Kg_pad = ((Kg + 3) // 4) * 4
    if tuple(scales_swizzled_128x4.shape) != (M_pad, Kg_pad):
        return False, M_pad * Kg_pad

    # Convert float32 power-of-two scales to UE8M0 uint8 when comparing against UE8M0 128x4 buffer.
    src_rm = scales_row_major.contiguous()
    if src_rm.dtype == torch.float32 and scales_swizzled_128x4.dtype == torch.uint8:
        bits = src_rm.view(torch.int32)
        src_rm = ((bits >> 23) & 0xFF).to(torch.uint8)
    if src_rm.dtype != scales_swizzled_128x4.dtype:
        return False, M_pad * Kg_pad

    # Build reference CUTLASS 128x4 (32x4x4) swizzled layout in pure PyTorch
    padded = torch.zeros((M_pad, Kg_pad), dtype=src_rm.dtype, device=src_rm.device)
    padded[:M, :Kg] = src_rm
    # [M_pad/128, 4 (m_blk), 32 (m_lane), Kg_pad/4, 4 (k_in)]
    # -> permute to [M_pad/128, Kg_pad/4, 32 (m_lane), 4 (m_blk), 4 (k_in)]
    ref_swz = (
        padded.view(M_pad // 128, 4, 32, Kg_pad // 4, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .view(M_pad, Kg_pad)
    )
    mismatches = int((ref_swz.view(torch.uint8) != scales_swizzled_128x4.contiguous().view(torch.uint8)).sum().item())
    return mismatches == 0, mismatches


@torch.no_grad()
def quantize_weight_mxfp4_swizzled(
    weight: torch.Tensor,
    *,
    hadamard_block_size: int = 32,
    ocp_mx_v1_1: bool = True,
    signs: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Offline rotate & quantize Linear weight `[N, K]` to Blackwell MXFP4 (`G=32`) with
    `SWIZZLE_32_4_4` (`128x4` SfKMajorAtom) UE8M0 scales in a single GPU pass.

    Returns:
      - `w_fp4_t`:      `[K // 2, N]` `uint8` transposed view (zero-copy `.view(torch.float4_e2m1fn_x2)`)
      - `scales_b_swz`: `[round_up(N, 128), round_up(K // 32, 4)]` `uint8` UE8M0 swizzled scales
    """
    if weight.ndim != 2:
        raise ValueError(f"weight must be 2D [N, K], got {tuple(weight.shape)}")
    N, K = weight.shape
    if (K % 128) != 0:
        raise ValueError(f"K must be divisible by 128 for MXFP4 swizzled linear, got K={K}")
    w_q, w_sc = fh.rmsnorm_hadamard_quant(
        weight.contiguous(),
        signs=signs,
        hadamard_block_size=hadamard_block_size,
        quant="mxfp4",
        group_size=32,
        scale_mode="ocp_mx_v1_1" if ocp_mx_v1_1 else "cudnn_ceil",
        scale_layout="blackwell_swizzled_128x4",
    )
    return w_q.t(), w_sc


def blackwell_mxfp4_linear(
    x: torch.Tensor,
    w_fp4_t: torch.Tensor,
    scales_b_swz: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    signs: torch.Tensor | None = None,
    hadamard_block_size: int = 32,
    ocp_mx_v1_1: bool = True,
    eps: float = 1e-6,
    output_dtype: torch.dtype = torch.bfloat16,
    residual_in_place: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """
    Single-pass Hadamard-32 + MXFP4 (`128x4` swizzle) producer wired zero-copy into
    PyTorch 2.15 native Blackwell `F.scaled_mm(BlockWise1x32, SWIZZLE_32_4_4)` on B200/B300
    (with an exact software dequant-matmul fallback on Hopper / non-Blackwell GPUs).
    """
    orig_shape = x.shape[:-1]
    K = x.shape[-1]
    x_2d = x.reshape(-1, K)
    res_2d = residual.reshape(-1, K) if residual is not None else None
    M = x_2d.shape[0]
    N = w_fp4_t.shape[1]

    prod = fh.rmsnorm_hadamard_quant(
        x_2d,
        residual=res_2d,
        norm_weight=norm_weight,
        signs=signs,
        hadamard_block_size=hadamard_block_size,
        quant="mxfp4",
        group_size=32,
        scale_mode="ocp_mx_v1_1" if ocp_mx_v1_1 else "cudnn_ceil",
        scale_layout="blackwell_swizzled_128x4",
        eps=eps,
        residual_in_place=residual_in_place,
    )
    if res_2d is not None:
        q_a, sa_swz, res_out_2d = prod
    else:
        q_a, sa_swz = prod
        res_out_2d = None

    if _has_blackwell_fp4_scaled_mm(x_2d.device, mxfp4=True):
        # Zero-copy views into PyTorch 2.15 native B200/B300 MXFP4 Tensor Cores
        a_fp4 = q_a.view(torch.float4_e2m1fn_x2)
        b_fp4_t = w_fp4_t.t().contiguous().view(torch.float4_e2m1fn_x2).t()
        y_2d = F.scaled_mm(
            a_fp4,
            b_fp4_t,
            scale_a=sa_swz.view(torch.float8_e8m0fnu),
            scale_recipe_a=F.ScalingType.BlockWise1x32,
            scale_b=scales_b_swz.view(torch.float8_e8m0fnu),
            scale_recipe_b=F.ScalingType.BlockWise1x32,
            swizzle_a=F.SwizzleType.SWIZZLE_32_4_4,
            swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
            bias=bias,
            output_dtype=output_dtype,
        )
    else:
        # Exact reference fallback for non-Blackwell GPUs (unswizzle + UE8M0 + E2M1 dequant)
        sa_rm = _unswizzle_128x4(sa_swz, M, K // 32)
        sb_rm = _unswizzle_128x4(scales_b_swz, N, K // 32)
        sa_f = torch.where(sa_rm == 0, torch.zeros_like(sa_rm, dtype=torch.float32), torch.pow(2.0, sa_rm.to(torch.int32) - 127))
        sb_f = torch.where(sb_rm == 0, torch.zeros_like(sb_rm, dtype=torch.float32), torch.pow(2.0, sb_rm.to(torch.int32) - 127))
        a_f = (_dequant_e2m1_packed(q_a).view(M, K // 32, 32) * sa_f.unsqueeze(-1)).reshape(M, K)
        b_f = (_dequant_e2m1_packed(w_fp4_t.t().contiguous()).view(N, K // 32, 32) * sb_f.unsqueeze(-1)).reshape(N, K)
        y_2d = F.linear(a_f, b_f, bias.float() if bias is not None else None).to(output_dtype)

    y = y_2d.reshape(*orig_shape, N)
    if res_out_2d is not None:
        return y, res_out_2d.reshape(*orig_shape, K)
    return y


@torch.no_grad()
def quantize_weight_nvfp4_swizzled(
    weight: torch.Tensor,
    *,
    hadamard_block_size: int = 16,
    scale_mode: str = "four_over_six_mse",
    global_scale: float = 1.0,
    signs: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """
    Offline rotate & quantize Linear weight `[N, K]` to Blackwell NVFP4 (`G=16`) with
    `SWIZZLE_32_4_4` (`128x4`) `float8_e4m3fn` scales and supplied `global_scale`.

    Returns `(w_fp4_t, scales_b_swz, global_scale)`.
    """
    if weight.ndim != 2:
        raise ValueError(f"weight must be 2D [N, K], got {tuple(weight.shape)}")
    N, K = weight.shape
    if (K % 128) != 0:
        raise ValueError(f"K must be divisible by 128 for NVFP4 swizzled linear, got K={K}")
    w_q, w_sc = fh.rmsnorm_hadamard_quant(
        weight.contiguous(),
        signs=signs,
        hadamard_block_size=hadamard_block_size,
        quant="nvfp4",
        group_size=16,
        scale_mode=scale_mode,
        scale_layout="blackwell_swizzled_128x4",
        global_scale=float(global_scale),
    )
    return w_q.t(), w_sc, float(global_scale)


def blackwell_nvfp4_linear(
    x: torch.Tensor,
    w_fp4_t: torch.Tensor,
    scales_b_swz: torch.Tensor,
    *,
    global_scale_a: float = 1.0,
    global_scale_b: float = 1.0,
    bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    signs: torch.Tensor | None = None,
    hadamard_block_size: int = 16,
    scale_mode: str = "four_over_six_mse",
    eps: float = 1e-6,
    output_dtype: torch.dtype = torch.bfloat16,
    residual_in_place: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """
    Single-pass Hadamard + NVFP4 (`G=16`, Four-Over-Six or standard, `128x4` swizzle)
    producer wired zero-copy into PyTorch 2.15 native Blackwell
    `F.scaled_mm([BlockWise1x16, TensorWise], [SWIZZLE_32_4_4, NO_SWIZZLE])`
    (with an exact software dequant-matmul fallback on Hopper / non-Blackwell GPUs).
    """
    orig_shape = x.shape[:-1]
    K = x.shape[-1]
    x_2d = x.reshape(-1, K)
    res_2d = residual.reshape(-1, K) if residual is not None else None
    M = x_2d.shape[0]
    N = w_fp4_t.shape[1]

    prod = fh.rmsnorm_hadamard_quant(
        x_2d,
        residual=res_2d,
        norm_weight=norm_weight,
        signs=signs,
        hadamard_block_size=hadamard_block_size,
        quant="nvfp4",
        group_size=16,
        scale_mode=scale_mode,
        scale_layout="blackwell_swizzled_128x4",
        eps=eps,
        global_scale=float(global_scale_a),
        residual_in_place=residual_in_place,
    )
    if res_2d is not None:
        q_a, sa_swz, res_out_2d = prod
    else:
        q_a, sa_swz = prod
        res_out_2d = None

    if _has_blackwell_fp4_scaled_mm(x_2d.device, mxfp4=False):
        a_fp4 = q_a.view(torch.float4_e2m1fn_x2)
        b_fp4_t = w_fp4_t.t().contiguous().view(torch.float4_e2m1fn_x2).t()
        # Use torch.full (pure GPU fill, zero CPU->CUDA copy) so CUDA Graph capture succeeds cleanly.
        ga_t = torch.full((1,), float(global_scale_a), device=x_2d.device, dtype=torch.float32)
        gb_t = torch.full((1,), float(global_scale_b), device=x_2d.device, dtype=torch.float32)
        y_2d = F.scaled_mm(
            a_fp4,
            b_fp4_t,
            scale_a=[sa_swz, ga_t],
            scale_recipe_a=[F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
            scale_b=[scales_b_swz, gb_t],
            scale_recipe_b=[F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
            swizzle_a=[F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
            swizzle_b=[F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
            bias=bias,
            output_dtype=output_dtype,
        )
    else:
        sa_rm = _unswizzle_128x4(sa_swz, M, K // 16).float() * float(global_scale_a)
        sb_rm = _unswizzle_128x4(scales_b_swz, N, K // 16).float() * float(global_scale_b)
        a_f = (_dequant_e2m1_packed(q_a).view(M, K // 16, 16) * sa_rm.unsqueeze(-1)).reshape(M, K)
        b_f = (_dequant_e2m1_packed(w_fp4_t.t().contiguous()).view(N, K // 16, 16) * sb_rm.unsqueeze(-1)).reshape(N, K)
        y_2d = F.linear(a_f, b_f, bias.float() if bias is not None else None).to(output_dtype)

    y = y_2d.reshape(*orig_shape, N)
    if res_out_2d is not None:
        return y, res_out_2d.reshape(*orig_shape, K)
    return y
