#!/usr/bin/env python3
"""
Example 06: Qwen/Qwen4-35B-A3B (256-expert MoE + Hybrid Attention) with flash-hadamard.

Two runnable modes:
  1. --mode shapes  (runs in ~15s on any CUDA GPU, zero model download):
     Benchmarks flash-hadamard single-pass producers vs unfused baselines on the exact
     Qwen/Qwen4-35B-A3B dimensions (H=2048, 256 experts top-8 K=512, head_dim=256 & 128),
     plus end-to-end Producer + Native Hardware F.scaled_mm GEMM (Hopper FP8 on GH200/H100,
     Blackwell MXFP4+NVFP4 on B200, Blackwell NVFP4 on RTX 5090/PRO 6000).

  2. --mode full    (loads real Qwen/Qwen4-35B-A3B weights from Hugging Face):
     Measures real activation outlier reduction across all 40 layers, controlled WikiText-2
     perplexity & logit KL-divergence ablation across all 10,240 routed MoE experts
     (BF16 vs Unrotated vs Hadamard-rotated FP8 / MXFP4 / NVFP4 RTN / NVFP4 Four Over Six),
     plus peak VRAM and sample generation verification. Automatically adapts memory placement
     for B200 192GB, GH200/H100/PRO-6000 80-96GB (PLE in CPU RAM), and RTX 5090 32GB
     (direct 4-bit NVFP4 loading onto GPU).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

import flash_hadamard as fh
from flash_hadamard.integrations.scaled_mm import (
    _dequant_e2m1_packed,
    _has_blackwell_fp4_scaled_mm,
    _has_blockwise_scaled_mm,
    _unswizzle_128x4,
    blackwell_mxfp4_linear,
    blackwell_nvfp4_linear,
    deepgemm_fp8_linear,
    quantize_weight_fp8_block128,
    quantize_weight_mxfp4_swizzled,
    quantize_weight_nvfp4_swizzled,
)

try:
    from fast_hadamard_transform import hadamard_transform as dao_hadamard_transform

    HAS_DAO = True
except Exception:
    dao_hadamard_transform = None
    HAS_DAO = False


# ==============================================================================
# Timing helpers (interleaved CUDA events + CUDA Graph decode)
# ==============================================================================


def _bench_cuda_events(fn, *, warmup: int = 20, iters: int = 100) -> float:
    """Return median latency in microseconds using CUDA events."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times_ms: list[float] = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times_ms.append(start.elapsed_time(end))
    times_ms.sort()
    return times_ms[len(times_ms) // 2] * 1000.0


def _bench_cuda_graph(fn, *, replay_steps: int = 20, warmup: int = 10, trials: int = 30) -> float:
    """Return median per-call latency in microseconds inside a captured CUDA Graph."""
    # Warmup outside capture
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warmup):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(replay_steps):
            fn()
    torch.cuda.synchronize()

    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()

    times_ms: list[float] = []
    for _ in range(trials):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        g.replay()
        end.record()
        torch.cuda.synchronize()
        times_ms.append(start.elapsed_time(end) / replay_steps)
    times_ms.sort()
    return times_ms[len(times_ms) // 2] * 1000.0


# ==============================================================================
# Unfused PyTorch + Dao-AILab FHT baselines (for fair speed comparison)
# ==============================================================================


def _block_hadamard_unfused(x: torch.Tensor, block_size: int) -> torch.Tensor:
    orig_shape = x.shape
    x_blk = x.reshape(-1, block_size)
    scale = 1.0 / math.sqrt(block_size)
    if HAS_DAO:
        y = dao_hadamard_transform(x_blk, scale=scale)
    else:
        # Pure PyTorch Sylvester fallback if fast_hadamard_transform is not installed
        y = x_blk.float()
        h = 1
        while h < block_size:
            y = y.view(-1, block_size // (2 * h), 2, h)
            a, b = y[:, :, 0, :], y[:, :, 1, :]
            y = torch.stack((a + b, a - b), dim=2)
            h *= 2
        y = (y.reshape(-1, block_size) * scale).to(x.dtype)
    return y.reshape(orig_shape)


def _swizzle_128x4_pytorch(scales_rm: torch.Tensor) -> torch.Tensor:
    m, kg = scales_rm.shape
    m_pad = ((m + 127) // 128) * 128
    kg_pad = ((kg + 3) // 4) * 4
    padded = torch.zeros((m_pad, kg_pad), dtype=scales_rm.dtype, device=scales_rm.device)
    padded[:m, :kg] = scales_rm
    return (
        padded.view(m_pad // 128, 4, 32, kg_pad // 4, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .view(m_pad, kg_pad)
    )


def _quantize_fp8_1x128_unfused(x: torch.Tensor, mn_major: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.shape
    xb = x.float().view(m, k // 128, 128)
    sc = (xb.abs().amax(dim=-1) / 448.0).clamp(min=1e-12)
    q = (xb / sc.unsqueeze(-1)).reshape(m, k).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    if mn_major:
        m_align = ((m + 3) // 4) * 4
        sc_t = torch.empty((k // 128, m_align), device=x.device, dtype=torch.float32)
        sc_t[:, :m] = sc.t()
        sc = sc_t.t()[:m]
    return q, sc


def _quantize_mxfp4_swizzled_unfused(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.shape
    xb = x.float().view(m, k // 32, 32)
    amax = xb.abs().amax(dim=-1)
    # OCP MX v1.1 UE8M0: floor(log2(amax)) - 2
    bits = amax.view(torch.int32)
    exp = ((bits >> 23) & 0xFF) - 2
    ue8m0 = torch.where(amax > 0, exp.clamp(1, 254), torch.zeros_like(exp)).to(torch.uint8)
    scale = torch.where(ue8m0 == 0, torch.ones_like(amax), torch.pow(2.0, ue8m0.to(torch.int32) - 127))
    scaled = (xb / scale.unsqueeze(-1)).clamp(-6.0, 6.0)
    # Minimal E2M1 rounding + packing (kept concise for unfused PyTorch baseline)
    q_idx = _float_to_e2m1_nibbles(scaled).reshape(m, k // 2, 2)
    packed = (q_idx[..., 0] | (q_idx[..., 1] << 4)).to(torch.uint8)
    sc_swz = _swizzle_128x4_pytorch(ue8m0)
    return packed, sc_swz


def _quantize_nvfp4_swizzled_unfused(x: torch.Tensor, global_scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.shape
    xb = x.float().view(m, k // 16, 16)
    amax = xb.abs().amax(dim=-1)
    sc_e4m3 = (amax / (6.0 * global_scale)).clamp(0.0, 448.0).to(torch.float8_e4m3fn)
    denom = (sc_e4m3.float() * global_scale).clamp(min=1e-12)
    scaled = (xb / denom.unsqueeze(-1)).clamp(-6.0, 6.0)
    q_idx = _float_to_e2m1_nibbles(scaled).reshape(m, k // 2, 2)
    packed = (q_idx[..., 0] | (q_idx[..., 1] << 4)).to(torch.uint8)
    sc_swz = _swizzle_128x4_pytorch(sc_e4m3)
    return packed, sc_swz


def _float_to_e2m1_nibbles(v: torch.Tensor) -> torch.Tensor:
    sign_bit = (v < 0).to(torch.uint8) << 3
    a = v.abs()
    # Thresholds midpoints between {0, 0.5, 1, 1.5, 2, 3, 4, 6}
    mag = (
        (a >= 0.25).to(torch.uint8)
        + (a >= 0.75).to(torch.uint8)
        + (a >= 1.25).to(torch.uint8)
        + (a >= 1.75).to(torch.uint8)
        + (a >= 2.50).to(torch.uint8)
        + (a >= 3.50).to(torch.uint8)
        + (a >= 5.00).to(torch.uint8)
    )
    return sign_bit | mag


def _rope_neox_pytorch(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, S, H, D], cos/sin: [B, S, D//2]
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half].float(), x[..., half:].float()
    c = cos.unsqueeze(2)
    s = sin.unsqueeze(2)
    return torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1).to(x.dtype)


# ==============================================================================
# Mode 1: Qwen4-35B-A3B exact-shape operator & native scaled_mm benchmark
# ==============================================================================


def run_shapes_benchmark() -> dict[str, Any]:
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    has_fp8_mm = _has_blockwise_scaled_mm(device)
    has_mx_mm = _has_blackwell_fp4_scaled_mm(device, mxfp4=True)
    has_nv_mm = _has_blackwell_fp4_scaled_mm(device, mxfp4=False)

    print(f"GPU: {gpu_name} (sm_{cap[0]}{cap[1]}) | Dao FHT installed: {HAS_DAO}")
    print(
        f"Native F.scaled_mm hardware: Hopper FP8={has_fp8_mm}, "
        f"Blackwell MXFP4={has_mx_mm}, Blackwell NVFP4={has_nv_mm}"
    )

    results: dict[str, Any] = {
        "gpu": gpu_name,
        "compute_capability": f"sm_{cap[0]}{cap[1]}",
        "torch_version": torch.__version__,
        "flash_hadamard_version": getattr(fh, "__version__", "unknown"),
        "has_dao_fht": HAS_DAO,
        "native_scaled_mm": {
            "hopper_fp8_1x128": has_fp8_mm,
            "blackwell_mxfp4": has_mx_mm,
            "blackwell_nvfp4": has_nv_mm,
        },
        "producers": [],
        "end_to_end_linear": [],
    }

    torch.manual_seed(0)

    def _record(name: str, regime: str, tokens: int, unfused_us: float, fused_us: float) -> None:
        sp = unfused_us / max(fused_us, 1e-6)
        print(f"  {name:<46} {regime:<12} M={tokens:<5} unfused={unfused_us:8.2f} us  fused={fused_us:7.2f} us  speedup={sp:5.2f}x")
        results["producers"].append(
            {
                "operator": name,
                "regime": regime,
                "tokens": tokens,
                "unfused_us": round(unfused_us, 3),
                "fused_us": round(fused_us, 3),
                "speedup": round(sp, 3),
            }
        )

    print("\n=== 1. Qwen4-35B-A3B Hidden Stream (H=2048): Residual + RMSNorm + Signs + Hadamard + Quant ===")
    for regime, M, use_graph in [("prefill", 4096, False), ("decode_cg", 1, True), ("decode_cg", 8, True), ("decode_cg", 32, True)]:
        x = torch.randn(M, 2048, device=device, dtype=torch.bfloat16)
        res = torch.randn_like(x)
        nw = torch.ones(2048, device=device, dtype=torch.bfloat16)
        signs = (torch.randint(0, 2, (2048,), device=device, dtype=torch.int8) * 2 - 1)
        signs_bf16 = signs.to(torch.bfloat16)
        nw_signed = (nw * signs_bf16).contiguous()
        gs = 0.01
        bench = _bench_cuda_graph if use_graph else _bench_cuda_events

        def unfused_fp8():
            r = x + res
            rn = F.rms_norm(r, (2048,), nw_signed, 1e-6)
            h = _block_hadamard_unfused(rn, 128)
            q, sc = _quantize_fp8_1x128_unfused(h, mn_major=True)
            return q, sc, r

        def fused_fp8():
            # Folding Rademacher signs into norm_weight offline gives exact RHT at zero extra runtime cost
            return fh.rmsnorm_hadamard_fp8(
                x, residual=res, norm_weight=nw_signed, hadamard_block_size=128, scale_layout="deepgemm_mn_major"
            )

        _record("Res+RMSNorm+H128 -> DeepGEMM FP8", regime, M, bench(unfused_fp8), bench(fused_fp8))

        def unfused_mx():
            h = _block_hadamard_unfused(x, 32)
            return _quantize_mxfp4_swizzled_unfused(h)

        def fused_mx():
            # Post-norm MoE/Linear activation fast-path (matches Qwen4 post-hyper-connection input)
            return fh.rmsnorm_hadamard_quant(
                x,
                hadamard_block_size=32,
                quant="mxfp4",
                group_size=32,
                scale_mode="ocp_mx_v1_1",
                scale_layout="blackwell_swizzled_128x4",
            )

        _record("Hidden H32 -> MXFP4 (128x4)", regime, M, bench(unfused_mx), bench(fused_mx))

        def unfused_nv():
            h = _block_hadamard_unfused(x, 16)
            return _quantize_nvfp4_swizzled_unfused(h, gs)

        def fused_nv():
            return fh.rmsnorm_hadamard_quant(
                x,
                hadamard_block_size=16,
                quant="nvfp4",
                group_size=16,
                scale_mode="four_over_six_mse",
                scale_layout="blackwell_swizzled_128x4",
                global_scale=gs,
            )

        _record("Hidden H16 -> NVFP4 4/6 (128x4)", regime, M, bench(unfused_nv), bench(fused_nv))

    print("\n=== 2. Qwen4-35B-A3B MoE (256 experts, top-8, K=512): Gather + SwiGLU + Router + Hadamard + Quant ===")
    for regime, T, use_graph in [("prefill", 512, False), ("decode_cg", 1, True), ("decode_cg", 8, True), ("decode_cg", 32, True)]:
        M_routed = T * 8
        gate = torch.randn(T, 512, device=device, dtype=torch.bfloat16)
        up = torch.randn(T, 512, device=device, dtype=torch.bfloat16)
        idx = torch.randint(0, T, (M_routed,), device=device, dtype=torch.int32)
        rw = torch.rand(M_routed, device=device, dtype=torch.float32)
        signs = (torch.randint(0, 2, (512,), device=device, dtype=torch.int8) * 2 - 1)
        signs_bf16 = signs.to(torch.bfloat16)
        gs = 0.01
        bench = _bench_cuda_graph if use_graph else _bench_cuda_events

        def unfused_moe_fp8():
            g_sel = gate.index_select(0, idx)
            u_sel = up.index_select(0, idx)
            act = (F.silu(g_sel.float()) * u_sel.float() * rw.unsqueeze(-1)).to(torch.bfloat16)
            h = _block_hadamard_unfused(act * signs_bf16, 128)
            return _quantize_fp8_1x128_unfused(h, mn_major=True)

        def fused_moe_fp8():
            return fh.moe_swiglu_hadamard_quant(
                gate,
                up,
                token_indices=idx,
                router_weights=rw,
                signs=signs,
                hadamard_block_size=128,
                quant="fp8_e4m3",
                group_size=128,
                scale_layout="deepgemm_mn_major",
            )

        _record("MoE Gather+SwiGLU+H128 -> DeepGEMM FP8", regime, M_routed, bench(unfused_moe_fp8), bench(fused_moe_fp8))

        def unfused_moe_mx():
            g_sel = gate.index_select(0, idx)
            u_sel = up.index_select(0, idx)
            act = (F.silu(g_sel.float()) * u_sel.float() * rw.unsqueeze(-1)).to(torch.bfloat16)
            h = _block_hadamard_unfused(act * signs_bf16, 32)
            return _quantize_mxfp4_swizzled_unfused(h)

        def fused_moe_mx():
            return fh.moe_swiglu_hadamard_quant(
                gate,
                up,
                token_indices=idx,
                router_weights=rw,
                signs=signs,
                hadamard_block_size=32,
                quant="mxfp4",
                group_size=32,
                scale_mode="ocp_mx_v1_1",
                scale_layout="blackwell_swizzled_128x4",
            )

        _record("MoE Gather+SwiGLU+H32 -> MXFP4 (128x4)", regime, M_routed, bench(unfused_moe_mx), bench(fused_moe_mx))

        def unfused_moe_nv():
            g_sel = gate.index_select(0, idx)
            u_sel = up.index_select(0, idx)
            act = (F.silu(g_sel.float()) * u_sel.float() * rw.unsqueeze(-1)).to(torch.bfloat16)
            h = _block_hadamard_unfused(act * signs_bf16, 16)
            return _quantize_nvfp4_swizzled_unfused(h, gs)

        def fused_moe_nv():
            return fh.moe_swiglu_hadamard_quant(
                gate,
                up,
                token_indices=idx,
                router_weights=rw,
                signs=signs,
                hadamard_block_size=16,
                quant="nvfp4",
                group_size=16,
                scale_mode="four_over_six_mae",
                scale_layout="blackwell_swizzled_128x4",
                global_scale=gs,
            )

        _record("MoE Gather+SwiGLU+H16 -> NVFP4 4/6 (128x4)", regime, M_routed, bench(unfused_moe_nv), bench(fused_moe_nv))

    print("\n=== 3. Qwen4-35B-A3B Full Attention KV-Cache (2 KV heads, head_dim=256): RoPE + Hadamard + FP4 ===")
    for regime, S, use_graph in [("prefill", 4096, False), ("decode_cg", 1, True), ("decode_cg", 8, True), ("decode_cg", 32, True)]:
        k_t = torch.randn(1, S, 2, 256, device=device, dtype=torch.bfloat16)
        ang = torch.randn(1, S, 128, device=device, dtype=torch.float32)
        cos, sin = torch.cos(ang), torch.sin(ang)
        gs = 0.01
        bench = _bench_cuda_graph if use_graph else _bench_cuda_events

        def unfused_rope_mx():
            kr = _rope_neox_pytorch(k_t, cos, sin)
            kh = _block_hadamard_unfused(kr, 256)
            return _quantize_mxfp4_swizzled_unfused(kh.reshape(-1, 256))

        def fused_rope_mx():
            return fh.rope_hadamard_transform(
                k_t, cos, sin, interleaved=False, quant="mxfp4", scale_mode="ocp_mx_v1_1", scale_layout="blackwell_swizzled_128x4"
            )

        _record("RoPE+H256 -> MXFP4 KV-Cache (128x4)", regime, S, bench(unfused_rope_mx), bench(fused_rope_mx))

        def unfused_rope_nv():
            kr = _rope_neox_pytorch(k_t, cos, sin)
            kh = _block_hadamard_unfused(kr, 256)
            return _quantize_nvfp4_swizzled_unfused(kh.reshape(-1, 256), gs)

        def fused_rope_nv():
            return fh.rope_hadamard_transform(
                k_t,
                cos,
                sin,
                interleaved=False,
                quant="nvfp4",
                scale_mode="four_over_six_mae",
                scale_layout="blackwell_swizzled_128x4",
                global_scale=gs,
            )

        _record("RoPE+H256 -> NVFP4 4/6 KV-Cache (128x4)", regime, S, bench(unfused_rope_nv), bench(fused_rope_nv))

    print("\n=== 4. End-to-End Producer + Native Hardware F.scaled_mm GEMM (Qwen4 & Dense Shapes) ===")
    for label, M, K, N in [
        ("Prefill Attn/Hidden [4096, 2048 -> 2048]", 4096, 2048, 2048),
        ("Prefill MoE gate_up [4096, 2048 -> 1024]", 4096, 2048, 1024),
        ("Prefill MoE down    [4096,  512 -> 2048]", 4096, 512, 2048),
        ("Prefill Dense 4K    [4096, 4096 -> 4096]", 4096, 4096, 4096),
        ("Decode  Attn/Hidden [  32, 2048 -> 2048]", 32, 2048, 2048),
    ]:
        x = torch.randn(M, K, device=device, dtype=torch.bfloat16)
        res = torch.randn_like(x)
        nw = torch.ones(K, device=device, dtype=torch.bfloat16)
        w = torch.randn(N, K, device=device, dtype=torch.bfloat16)
        signs = (torch.randint(0, 2, (K,), device=device, dtype=torch.int8) * 2 - 1)
        signs_bf16 = signs.to(torch.bfloat16)
        nw_signed = (nw * signs_bf16).contiguous()
        use_cg = M <= 64
        bench = _bench_cuda_graph if use_cg else _bench_cuda_events

        def bf16_path():
            r = x + res
            rn = F.rms_norm(r, (K,), nw, 1e-6)
            return F.linear(rn, w), r

        bf16_norm_us = bench(bf16_path)
        bf16_pure_us = bench(lambda: F.linear(x, w))
        entry: dict[str, Any] = {
            "shape": label,
            "M": M,
            "K": K,
            "N": N,
            "bf16_us": round(bf16_norm_us, 3),
            "bf16_pure_linear_us": round(bf16_pure_us, 3),
        }

        if has_fp8_mm:
            w_fp8_t, sb_fp8 = quantize_weight_fp8_block128(w, hadamard_block_size=128, signs=signs)

            def unfused_fp8_mm():
                r = x + res
                rn = F.rms_norm(r, (K,), nw_signed, 1e-6)
                h = _block_hadamard_unfused(rn, 128)
                q, sa = _quantize_fp8_1x128_unfused(h, mn_major=True)
                y = F.scaled_mm(
                    q, w_fp8_t, scale_a=sa, scale_recipe_a=F.ScalingType.BlockWise1x128,
                    scale_b=sb_fp8, scale_recipe_b=F.ScalingType.BlockWise128x128, output_dtype=torch.bfloat16,
                )
                return y, r

            def fused_fp8_mm():
                return deepgemm_fp8_linear(x, w_fp8_t, sb_fp8, residual=res, norm_weight=nw_signed, hadamard_block_size=128)

            u_us = bench(unfused_fp8_mm)
            f_us = bench(fused_fp8_mm)
            entry["hopper_fp8"] = {
                "unfused_us": round(u_us, 3),
                "fused_us": round(f_us, 3),
                "vs_unfused": round(u_us / f_us, 3),
                "vs_bf16": round(bf16_norm_us / f_us, 3),
            }
            print(
                f"  {label}: BF16={bf16_norm_us:7.1f} us | Hopper FP8 unfused={u_us:7.1f} us | "
                f"fused={f_us:7.1f} us ({u_us/f_us:.2f}x vs unfused, {bf16_norm_us/f_us:.2f}x vs BF16)"
            )

        if has_mx_mm:
            for b_mx, tag_mx in [(32, "blackwell_mxfp4_h32"), (128, "blackwell_mxfp4_h128")]:
                w_mx_t, sb_mx = quantize_weight_mxfp4_swizzled(w, hadamard_block_size=b_mx)
                b_mx_view = w_mx_t.t().contiguous().view(torch.float4_e2m1fn_x2).t()
                sb_mx_view = sb_mx.view(torch.float8_e8m0fnu)

                def unfused_mx_mm(b_val=b_mx, bm=b_mx_view, sm=sb_mx_view):
                    h = _block_hadamard_unfused(x, b_val)
                    q, sa = _quantize_mxfp4_swizzled_unfused(h)
                    return F.scaled_mm(
                        q.view(torch.float4_e2m1fn_x2), bm,
                        scale_a=sa.view(torch.float8_e8m0fnu), scale_recipe_a=F.ScalingType.BlockWise1x32,
                        scale_b=sm, scale_recipe_b=F.ScalingType.BlockWise1x32,
                        swizzle_a=F.SwizzleType.SWIZZLE_32_4_4, swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                        output_dtype=torch.bfloat16,
                    )

                def fused_mx_mm(b_val=b_mx, wt=w_mx_t, sb=sb_mx):
                    return blackwell_mxfp4_linear(x, wt, sb, hadamard_block_size=b_val)

                u_us = bench(unfused_mx_mm)
                f_us = bench(fused_mx_mm)
                entry[tag_mx] = {
                    "unfused_us": round(u_us, 3),
                    "fused_us": round(f_us, 3),
                    "vs_unfused": round(u_us / f_us, 3),
                    "vs_bf16": round(bf16_pure_us / f_us, 3),
                }
                print(
                    f"  {label}: BF16_lin={bf16_pure_us:6.1f} us | Blackwell MXFP4 H{b_mx:<3} unfused={u_us:7.1f} us | "
                    f"fused={f_us:6.1f} us ({u_us/f_us:.2f}x vs unfused, {bf16_pure_us/f_us:.2f}x vs BF16)"
                )

        if has_nv_mm:
            ga = max(float(x.abs().max().item()) * 1.5 / (4.0 * 448.0), 1e-6)
            gb = max(float(w.abs().max().item()) * 1.5 / (4.0 * 448.0), 1e-6)
            w_nv_t, sb_nv, _ = quantize_weight_nvfp4_swizzled(
                w, hadamard_block_size=16, scale_mode="four_over_six_mse", global_scale=gb
            )
            b_nv_view = w_nv_t.t().contiguous().view(torch.float4_e2m1fn_x2).t()
            ga_t = torch.full((1,), ga, device=device, dtype=torch.float32)
            gb_t = torch.full((1,), gb, device=device, dtype=torch.float32)

            def unfused_nv_mm():
                h = _block_hadamard_unfused(x, 16)
                q, sa = _quantize_nvfp4_swizzled_unfused(h, ga)
                return F.scaled_mm(
                    q.view(torch.float4_e2m1fn_x2), b_nv_view,
                    scale_a=[sa, ga_t], scale_recipe_a=[F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
                    scale_b=[sb_nv, gb_t], scale_recipe_b=[F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
                    swizzle_a=[F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
                    swizzle_b=[F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
                    output_dtype=torch.bfloat16,
                )

            def fused_nv_mm():
                return blackwell_nvfp4_linear(
                    x, w_nv_t, sb_nv, global_scale_a=ga, global_scale_b=gb,
                    hadamard_block_size=16, scale_mode="four_over_six_mse",
                )

            u_us = bench(unfused_nv_mm)
            f_us = bench(fused_nv_mm)
            entry["blackwell_nvfp4_4o6"] = {
                "unfused_us": round(u_us, 3),
                "fused_us": round(f_us, 3),
                "vs_unfused": round(u_us / f_us, 3),
                "vs_bf16": round(bf16_pure_us / f_us, 3),
            }
            print(
                f"  {label}: BF16_lin={bf16_pure_us:6.1f} us | Blackwell NVFP4 4/6 unfused={u_us:7.1f} us | "
                f"fused={f_us:6.1f} us ({u_us/f_us:.2f}x vs unfused, {bf16_pure_us/f_us:.2f}x vs BF16)"
            )

        results["end_to_end_linear"].append(entry)

    # Optional Section 5: Fair head-to-head against mit-han-lab/fouroversix if installed (Blackwell)
    try:
        import inspect
        import fouroversix as f46  # type: ignore

        print("\n=== 5. Optional Head-to-Head vs mit-han-lab/fouroversix (NVFP4 4/6 + RHT) ===")
        f46_rows = []
        sig = inspect.signature(f46.QuantizationConfig)
        kw_4o6 = {}
        for k_cand, val in [("scale_rule", "mse"), ("round_style", "nearest"), ("rht", True), ("use_rht", True), ("hadamard", True)]:
            if k_cand in sig.parameters:
                kw_4o6[k_cand] = val
        cfg_4o6 = f46.QuantizationConfig(**kw_4o6)
        print(f"  fouroversix QuantizationConfig({kw_4o6})")
        for M, K, use_cg in [(4096, 2048, False), (4096, 512, False), (32, 2048, True)]:
            x = torch.randn(M, K, device=device, dtype=torch.bfloat16)
            gs = max(float(x.abs().max().item()) * 1.5 / (4.0 * 448.0), 1e-6)
            bench = _bench_cuda_graph if use_cg else _bench_cuda_events
            # Smoke-check both paths before timing
            _ = f46.quantize(x, cfg_4o6)
            _ = fh.rmsnorm_hadamard_quant(
                x, hadamard_block_size=16, quant="nvfp4", group_size=16,
                scale_mode="four_over_six_mse", scale_layout="blackwell_swizzled_128x4", global_scale=gs,
            )
            t_f46 = bench(lambda: f46.quantize(x, cfg_4o6))
            t_fh = bench(
                lambda: fh.rmsnorm_hadamard_quant(
                    x, hadamard_block_size=16, quant="nvfp4", group_size=16,
                    scale_mode="four_over_six_mse", scale_layout="blackwell_swizzled_128x4", global_scale=gs,
                )
            )
            sp = t_f46 / max(t_fh, 1e-6)
            print(f"  [{M:4d}x{K:4d}] fouroversix={t_f46:7.2f} us | flash-hadamard={t_fh:7.2f} us | ratio={sp:5.2f}x")
            f46_rows.append({"M": M, "K": K, "fouroversix_us": round(t_f46, 3), "flash_hadamard_us": round(t_fh, 3), "ratio": round(sp, 3)})
        results["vs_fouroversix"] = {"config": str(kw_4o6), "rows": f46_rows}
    except Exception as e:
        results["vs_fouroversix"] = {"skipped": str(e)}

    return results


# ==============================================================================
# Mode 2: Full Qwen/Qwen4-35B-A3B 40-Layer, 256-Expert Evaluation
# ==============================================================================


@dataclass(frozen=True)
class QuantSpec:
    name: str
    quant: str  # "bf16", "fp8_e4m3", "mxfp4", "nvfp4"
    hadamard_block_size: int  # 0 = unrotated, else 16/32/64/128
    scale_mode: str  # "fp32_exact", "ocp_mx_v1_1", "four_over_six_mae"
    use_signs: bool


ABLATION_SPECS: dict[str, QuantSpec] = {
    "bf16": QuantSpec("bf16", "bf16", 0, "none", False),
    "fp8_b0": QuantSpec("fp8_b0", "fp8_e4m3", 0, "fp32_exact", False),
    "fp8_h128": QuantSpec("fp8_h128", "fp8_e4m3", 128, "fp32_exact", True),
    "mxfp4_b0": QuantSpec("mxfp4_b0", "mxfp4", 0, "ocp_mx_v1_1", False),
    "mxfp4_h32": QuantSpec("mxfp4_h32", "mxfp4", 32, "ocp_mx_v1_1", True),
    "mxfp4_h128": QuantSpec("mxfp4_h128", "mxfp4", 128, "ocp_mx_v1_1", True),
    "nvfp4_b0_rtn": QuantSpec("nvfp4_b0_rtn", "nvfp4", 0, "fp32_exact", False),
    "nvfp4_b0_4o6": QuantSpec("nvfp4_b0_4o6", "nvfp4", 0, "four_over_six_mse", False),
    "nvfp4_h16_rtn": QuantSpec("nvfp4_h16_rtn", "nvfp4", 16, "fp32_exact", True),
    "nvfp4_h16_4o6": QuantSpec("nvfp4_h16_4o6", "nvfp4", 16, "four_over_six_mse", True),
    "nvfp4_h128_4o6": QuantSpec("nvfp4_h128_4o6", "nvfp4", 128, "four_over_six_mse", True),
}


_E2M1_LUT_CACHE: dict[torch.device, torch.Tensor] = {}


def _fast_dequant_e2m1(packed_u8: torch.Tensor) -> torch.Tensor:
    dev = packed_u8.device
    lut = _E2M1_LUT_CACHE.get(dev)
    if lut is None:
        lut = torch.tensor(
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
            device=dev,
            dtype=torch.float32,
        )
        _E2M1_LUT_CACHE[dev] = lut
    lo = lut[(packed_u8 & 0x0F).to(torch.long)]
    hi = lut[((packed_u8 >> 4) & 0x0F).to(torch.long)]
    return torch.stack([lo, hi], dim=-1).reshape(*packed_u8.shape[:-1], packed_u8.shape[-1] * 2)


def _dequant_fp8_1x128(q_fp8: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    m, k = q_fp8.shape
    return (q_fp8.float().view(m, k // 128, 128) * scales.float().unsqueeze(-1)).reshape(m, k)


def _dequant_mxfp4_rowmajor(packed_u8: torch.Tensor, ue8m0_rm: torch.Tensor) -> torch.Tensor:
    m = packed_u8.shape[0]
    k = packed_u8.shape[1] * 2
    sf = torch.where(ue8m0_rm == 0, torch.zeros_like(ue8m0_rm, dtype=torch.float32), torch.pow(2.0, ue8m0_rm.to(torch.int32) - 127))
    return (_fast_dequant_e2m1(packed_u8).view(m, k // 32, 32) * sf.unsqueeze(-1)).reshape(m, k)


def _dequant_nvfp4_rowmajor(packed_u8: torch.Tensor, e4m3_rm: torch.Tensor, global_scale: float) -> torch.Tensor:
    m = packed_u8.shape[0]
    k = packed_u8.shape[1] * 2
    sf = e4m3_rm.float() * float(global_scale)
    return (_fast_dequant_e2m1(packed_u8).view(m, k // 16, 16) * sf.unsqueeze(-1)).reshape(m, k)


def _nvfp4_global_scale(tensor_amax: float, scale_mode: str, *, headroom: float = 1.0) -> float:
    div = 4.0 if "four_over_six" in scale_mode else 6.0
    return max(float(tensor_amax) * headroom / (div * 448.0), 1e-6)


class FlashHadamardQwen4Experts(nn.Module):
    """
    Drop-in replacement for Qwen4MoeTextExperts quantizing all 256 routed experts
    (gate_up_proj [256, 1024, 2048] and down_proj [256, 2048, 512]) with flash-hadamard.

    Uses native hardware F.scaled_mm when available (Hopper FP8 on GH200/H100; Blackwell
    MXFP4 on B200; Blackwell NVFP4 on B200/RTX 5090/PRO 6000), and bit-exact CUDA
    quantizer outputs + exact dequant fallback otherwise.
    """

    def __init__(
        self,
        gate_up_bf16: torch.Tensor,
        down_bf16: torch.Tensor,
        act_fn,
        spec: QuantSpec,
        *,
        layer_idx: int,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.spec = spec
        self.act_fn = act_fn
        self.num_experts, self.two_inter, self.hidden_dim = gate_up_bf16.shape
        self.intermediate_dim = self.two_inter // 2

        self.use_hw_fp8 = spec.quant == "fp8_e4m3" and _has_blockwise_scaled_mm(device)
        self.use_hw_mx = spec.quant == "mxfp4" and _has_blackwell_fp4_scaled_mm(device, mxfp4=True)
        self.use_hw_nv = spec.quant == "nvfp4" and _has_blackwell_fp4_scaled_mm(device, mxfp4=False)
        self.use_swizzle = self.use_hw_mx or self.use_hw_nv

        # Deterministic per-layer Rademacher signs
        if spec.use_signs and spec.hadamard_block_size > 0:
            gen = torch.Generator(device="cpu").manual_seed(10000 + layer_idx)
            s_in = (torch.randint(0, 2, (self.hidden_dim,), generator=gen, dtype=torch.int8) * 2 - 1).to(device)
            s_mid = (torch.randint(0, 2, (self.intermediate_dim,), generator=gen, dtype=torch.int8) * 2 - 1).to(device)
        else:
            s_in = None
            s_mid = None
        self.register_buffer("signs_in", s_in, persistent=False)
        self.register_buffer("signs_mid", s_mid, persistent=False)

        self._quantize_weights_offline(gate_up_bf16, down_bf16, device)

    @torch.no_grad()
    def _quantize_one_3d(
        self,
        w_3d: torch.Tensor,
        signs: torch.Tensor | None,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, list[float]]:
        """Quantize [E, N, K] BF16 weights into compact GPU storage."""
        E, N, K = w_3d.shape
        spec = self.spec
        q_list: list[torch.Tensor] = []
        s_list: list[torch.Tensor] = []
        gs_list: list[float] = []

        # Process in chunks of 32 experts to keep temporary peak memory tiny (safe on 32GB RTX 5090!)
        chunk = 32
        for start in range(0, E, chunk):
            end = min(start + chunk, E)
            w_gpu = w_3d[start:end].to(device=device, dtype=torch.bfloat16, non_blocking=True)
            for e_local in range(end - start):
                we = w_gpu[e_local].contiguous()  # [N, K]
                if spec.quant == "fp8_e4m3":
                    wq_t, sb_t = quantize_weight_fp8_block128(
                        we, hadamard_block_size=spec.hadamard_block_size, signs=signs
                    )
                    # Store transposed contiguous [N, K] FP8 and [N//128, K//128] float32 (zero-copy .t() gives col-major!)
                    q_list.append(wq_t.t().contiguous())
                    s_list.append(sb_t.t().contiguous())
                    gs_list.append(1.0)
                elif spec.quant == "mxfp4":
                    sl = "blackwell_swizzled_128x4" if self.use_swizzle else "row_major"
                    wq, wsc = fh.rmsnorm_hadamard_quant(
                        we,
                        signs=signs,
                        hadamard_block_size=spec.hadamard_block_size,
                        quant="mxfp4",
                        group_size=32,
                        scale_mode=spec.scale_mode,
                        scale_layout=sl,
                    )
                    q_list.append(wq)
                    s_list.append(wsc)
                    gs_list.append(1.0)
                elif spec.quant == "nvfp4":
                    # Calibrate per-expert global_scale on rotated weight amax to maximize E4M3 mantissa precision
                    we_rot = we * signs.to(we.dtype) if signs is not None else we
                    if spec.hadamard_block_size > 0:
                        we_rot = fh.block_hadamard_transform(we_rot, spec.hadamard_block_size)
                    gb = _nvfp4_global_scale(float(we_rot.abs().max().item()), spec.scale_mode, headroom=1.05)
                    sl = "blackwell_swizzled_128x4" if self.use_swizzle else "row_major"
                    wq, wsc = fh.rmsnorm_hadamard_quant(
                        we,
                        signs=signs,
                        hadamard_block_size=spec.hadamard_block_size,
                        quant="nvfp4",
                        group_size=16,
                        scale_mode=spec.scale_mode,
                        scale_layout=sl,
                        global_scale=gb,
                    )
                    q_list.append(wq)
                    s_list.append(wsc)
                    gs_list.append(gb)
            del w_gpu

        return torch.stack(q_list, dim=0), torch.stack(s_list, dim=0), gs_list

    def _quantize_weights_offline(
        self, gate_up_bf16: torch.Tensor, down_bf16: torch.Tensor, device: torch.device
    ) -> None:
        gu_q, gu_s, gu_gs = self._quantize_one_3d(gate_up_bf16, self.signs_in, device)
        dn_q, dn_s, dn_gs = self._quantize_one_3d(down_bf16, self.signs_mid, device)
        self.register_buffer("gu_q", gu_q, persistent=False)
        self.register_buffer("gu_s", gu_s, persistent=False)
        self.register_buffer("dn_q", dn_q, persistent=False)
        self.register_buffer("dn_s", dn_s, persistent=False)
        self.gu_gs = gu_gs
        self.dn_gs = dn_gs

    def _matmul_expert(
        self,
        q_a: torch.Tensor,
        sa: torch.Tensor,
        ga: float,
        w_q: torch.Tensor,
        w_s: torch.Tensor,
        gb: float,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        M = q_a.shape[0]
        N = w_q.shape[0]
        if self.spec.quant == "fp8_e4m3":
            K = q_a.shape[1]
            if self.use_hw_fp8:
                w_t = w_q.t()
                sb_t = w_s.t()
                if (M % 4) == 0 and sa.stride(1) == M:
                    return F.scaled_mm(
                        q_a, w_t,
                        scale_a=sa, scale_recipe_a=F.ScalingType.BlockWise1x128,
                        scale_b=sb_t, scale_recipe_b=F.ScalingType.BlockWise128x128,
                        output_dtype=out_dtype,
                    )
                m_pad = ((M + 3) // 4) * 4
                q_pad = torch.zeros((m_pad, K), device=q_a.device, dtype=q_a.dtype)
                q_pad[:M].copy_(q_a)
                sa_pad = torch.ones((K // 128, m_pad), device=sa.device, dtype=torch.float32).t()
                sa_pad[:M].copy_(sa)
                return F.scaled_mm(
                    q_pad, w_t,
                    scale_a=sa_pad, scale_recipe_a=F.ScalingType.BlockWise1x128,
                    scale_b=sb_t, scale_recipe_b=F.ScalingType.BlockWise128x128,
                    output_dtype=out_dtype,
                )[:M]
            a_f = _dequant_fp8_1x128(q_a, sa)
            w_f = (w_q.float().view(N // 128, 128, K // 128, 128) * w_s.float()[:, None, :, None]).reshape(N, K)
            return F.linear(a_f, w_f).to(out_dtype)

        if self.spec.quant == "mxfp4":
            if self.use_hw_mx:
                return F.scaled_mm(
                    q_a.view(torch.float4_e2m1fn_x2),
                    w_q.view(torch.float4_e2m1fn_x2).t(),
                    scale_a=sa.view(torch.float8_e8m0fnu),
                    scale_recipe_a=F.ScalingType.BlockWise1x32,
                    scale_b=w_s.view(torch.float8_e8m0fnu),
                    scale_recipe_b=F.ScalingType.BlockWise1x32,
                    swizzle_a=F.SwizzleType.SWIZZLE_32_4_4,
                    swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                    output_dtype=out_dtype,
                )
            a_f = _dequant_mxfp4_rowmajor(q_a, sa)
            w_f = _dequant_mxfp4_rowmajor(w_q, w_s)
            return F.linear(a_f, w_f).to(out_dtype)

        if self.spec.quant == "nvfp4":
            if self.use_hw_nv:
                ga_t = torch.tensor([ga], device=q_a.device, dtype=torch.float32)
                gb_t = torch.tensor([gb], device=q_a.device, dtype=torch.float32)
                return F.scaled_mm(
                    q_a.view(torch.float4_e2m1fn_x2),
                    w_q.view(torch.float4_e2m1fn_x2).t(),
                    scale_a=[sa, ga_t],
                    scale_recipe_a=[F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
                    scale_b=[w_s, gb_t],
                    scale_recipe_b=[F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
                    swizzle_a=[F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
                    swizzle_b=[F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
                    output_dtype=out_dtype,
                )
            a_f = _dequant_nvfp4_rowmajor(q_a, sa, ga)
            w_f = _dequant_nvfp4_rowmajor(w_q, w_s, gb)
            return F.linear(a_f, w_f).to(out_dtype)

        raise ValueError(f"Unsupported quant {self.spec.quant}")

    def _quantize_act(self, x: torch.Tensor, signs: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor, float]:
        spec = self.spec
        x = x.contiguous()
        if spec.quant == "fp8_e4m3":
            sl = "deepgemm_mn_major" if self.use_hw_fp8 else "row_major"
            q, sc = fh.rmsnorm_hadamard_fp8(
                x, signs=signs, hadamard_block_size=spec.hadamard_block_size, group_size=128, scale_layout=sl
            )
            return q, sc, 1.0
        if spec.quant == "mxfp4":
            sl = "blackwell_swizzled_128x4" if self.use_swizzle else "row_major"
            q, sc = fh.rmsnorm_hadamard_quant(
                x,
                signs=signs,
                hadamard_block_size=spec.hadamard_block_size,
                quant="mxfp4",
                group_size=32,
                scale_mode=spec.scale_mode,
                scale_layout=sl,
            )
            return q, sc, 1.0
        if spec.quant == "nvfp4":
            # Uniform headroom=2.0 keeps E4M3 block scales cleanly below 448 (zero clipping) with full mantissa precision
            ga = _nvfp4_global_scale(max(float(x.abs().max().item()), 1e-4), spec.scale_mode, headroom=2.0)
            sl = "blackwell_swizzled_128x4" if self.use_swizzle else "row_major"
            q, sc = fh.rmsnorm_hadamard_quant(
                x,
                signs=signs,
                hadamard_block_size=spec.hadamard_block_size,
                quant="nvfp4",
                group_size=16,
                scale_mode=spec.scale_mode,
                scale_layout=sl,
                global_scale=ga,
            )
            return q, sc, ga
        raise ValueError(spec.quant)

    def _quantize_swiglu(self, gate: torch.Tensor, up: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
        spec = self.spec
        gate = gate.contiguous()
        up = up.contiguous()
        if spec.hadamard_block_size >= 16:
            # Single-pass fused SwiGLU + Signs + Block-Hadamard + Quantize (+ 128x4 Swizzle)!
            if spec.quant == "fp8_e4m3":
                sl = "deepgemm_mn_major" if self.use_hw_fp8 else "row_major"
                q, sc = fh.moe_swiglu_hadamard_quant(
                    gate, up, signs=self.signs_mid, hadamard_block_size=spec.hadamard_block_size,
                    quant="fp8_e4m3", group_size=128, scale_layout=sl,
                )
                return q, sc, 1.0
            if spec.quant == "mxfp4":
                sl = "blackwell_swizzled_128x4" if self.use_swizzle else "row_major"
                q, sc = fh.moe_swiglu_hadamard_quant(
                    gate, up, signs=self.signs_mid, hadamard_block_size=spec.hadamard_block_size,
                    quant="mxfp4", group_size=32, scale_mode=spec.scale_mode, scale_layout=sl,
                )
                return q, sc, 1.0
            if spec.quant == "nvfp4":
                act_amax = float((F.silu(gate.float()) * up.float()).abs().max().item()) if gate.numel() <= 131072 else float(gate.abs().max().item() * up.abs().max().item() * 0.25)
                ga = _nvfp4_global_scale(max(act_amax, 1e-4), spec.scale_mode, headroom=2.0)
                sl = "blackwell_swizzled_128x4" if self.use_swizzle else "row_major"
                q, sc = fh.moe_swiglu_hadamard_quant(
                    gate, up, signs=self.signs_mid, hadamard_block_size=spec.hadamard_block_size,
                    quant="nvfp4", group_size=16, scale_mode=spec.scale_mode, scale_layout=sl, global_scale=ga,
                )
                return q, sc, ga
        # Unrotated baseline (hadamard_block_size == 0): exact same quantizer without Hadamard
        act = (self.act_fn(gate) * up).contiguous()
        return self._quantize_act(act, None)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        # When row-major scales are used (software dequant), we can quantize hidden_states ONCE for all 256 experts!
        prequant_in = None
        if not self.use_swizzle and not self.use_hw_fp8:
            prequant_in = self._quantize_act(hidden_states, self.signs_in)

        for expert_idx_t in expert_hit:
            e = int(expert_idx_t[0].item())
            if e == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[e])
            if prequant_in is not None:
                q_all, s_all, ga_in = prequant_in
                q_in = q_all[token_idx]
                s_in = s_all[token_idx]
            else:
                q_in, s_in, ga_in = self._quantize_act(hidden_states[token_idx], self.signs_in)

            gate_up = self._matmul_expert(
                q_in, s_in, ga_in, self.gu_q[e], self.gu_s[e], self.gu_gs[e], hidden_states.dtype
            )
            gate, up = gate_up.chunk(2, dim=-1)

            q_mid, s_mid, ga_mid = self._quantize_swiglu(gate, up)
            out = self._matmul_expert(
                q_mid, s_mid, ga_mid, self.dn_q[e], self.dn_s[e], self.dn_gs[e], hidden_states.dtype
            )
            out = out * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, out.to(final_hidden_states.dtype))

        return final_hidden_states


@torch.no_grad()
def _measure_activation_outliers(model, sample_input_ids: torch.Tensor) -> dict[str, Any]:
    """Capture real MoE input (H=2048) and SwiGLU (K=512) outlier crest factors across all 40 layers."""
    layers = model.model.language_model.layers
    per_layer_stats: list[dict[str, Any]] = []
    hooks = []

    def _crest_stats(x: torch.Tensor, blocks: list[int]) -> dict[str, float]:
        x_bf16 = x.detach().reshape(-1, x.shape[-1]).to(torch.bfloat16).contiguous()
        xf = x_bf16.float()
        rms = xf.pow(2).mean().sqrt().clamp(min=1e-8).item()
        res: dict[str, float] = {
            "raw_max_over_rms": round(float(xf.abs().max().item() / rms), 3),
            "raw_p999_over_med": round(
                float(torch.quantile(xf.abs().flatten(), 0.999).item() / max(torch.quantile(xf.abs().flatten(), 0.5).item(), 1e-8)),
                3,
            ),
        }
        signs = (torch.randint(0, 2, (x_bf16.shape[-1],), device=x_bf16.device, dtype=torch.int8) * 2 - 1)
        x_s = (x_bf16 * signs.to(x_bf16.dtype)).contiguous()
        for b in blocks:
            y = fh.block_hadamard_transform(x_s, b).float()
            y_rms = y.pow(2).mean().sqrt().clamp(min=1e-8).item()
            res[f"h{b}_max_over_rms"] = round(float(y.abs().max().item() / y_rms), 3)
        return res

    layer_bucket: dict[int, dict[str, Any]] = {}

    for idx, layer in enumerate(layers):
        def _make_hook(li: int):
            def _hook(_mod, args, _out):
                if li in layer_bucket:
                    return
                hidden_states = args[0]  # [M, 2048]
                st_in = _crest_stats(hidden_states, [16, 32, 128])
                # Sample post-SwiGLU activation on active tokens for expert 0..7
                top_k_idx = args[1]
                # Take up to 256 tokens through their first selected expert to measure real SwiGLU outliers
                m_sub = min(256, hidden_states.shape[0])
                e_first = top_k_idx[:m_sub, 0]
                acts = []
                for e in e_first.unique()[:16]:
                    sel = (e_first == e).nonzero(as_tuple=True)[0]
                    gu = F.linear(hidden_states[:m_sub][sel], layer.mlp.experts.gate_up_proj[int(e)])
                    g, u = gu.chunk(2, dim=-1)
                    acts.append(layer.mlp.experts.act_fn(g) * u)
                swiglu_cat = torch.cat(acts, dim=0)
                st_mid = _crest_stats(swiglu_cat, [16, 32, 128])
                layer_bucket[li] = {"layer": li, "moe_input_2048": st_in, "moe_swiglu_512": st_mid}
            return _hook

        hooks.append(layer.mlp.experts.register_forward_hook(_make_hook(idx)))

    try:
        _ = model(input_ids=sample_input_ids, use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    torch.cuda.empty_cache()

    for li in sorted(layer_bucket):
        per_layer_stats.append(layer_bucket[li])

    # Aggregate medians and maxes across all 40 layers
    def _agg(field: str, key: str) -> dict[str, float]:
        vals = sorted(x[field][key] for x in per_layer_stats)
        return {"median": round(vals[len(vals) // 2], 3), "max": round(vals[-1], 3)}

    summary = {
        "num_layers": len(per_layer_stats),
        "moe_input_2048": {
            "raw_max_over_rms": _agg("moe_input_2048", "raw_max_over_rms"),
            "h16_max_over_rms": _agg("moe_input_2048", "h16_max_over_rms"),
            "h32_max_over_rms": _agg("moe_input_2048", "h32_max_over_rms"),
            "h128_max_over_rms": _agg("moe_input_2048", "h128_max_over_rms"),
        },
        "moe_swiglu_512": {
            "raw_max_over_rms": _agg("moe_swiglu_512", "raw_max_over_rms"),
            "h16_max_over_rms": _agg("moe_swiglu_512", "h16_max_over_rms"),
            "h32_max_over_rms": _agg("moe_swiglu_512", "h32_max_over_rms"),
            "h128_max_over_rms": _agg("moe_swiglu_512", "h128_max_over_rms"),
        },
        "per_layer": per_layer_stats,
    }
    return summary


@torch.no_grad()
def _eval_wikitext2(
    model,
    chunks: list[torch.Tensor],
    *,
    ref_logits_list: list[torch.Tensor] | None = None,
    capture_ref_logits: bool = False,
) -> tuple[float, float | None, float, list[torch.Tensor] | None]:
    """Return (perplexity, mean_kl_vs_ref, elapsed_sec, captured_logits_cpu)."""
    total_nll = 0.0
    total_tokens = 0
    kl_sum = 0.0
    kl_tokens = 0
    captured: list[torch.Tensor] | None = [] if capture_ref_logits else None

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i, chunk in enumerate(chunks):
        inp = chunk.to("cuda", non_blocking=True)
        out = model(input_ids=inp, use_cache=False)
        logits_bf16 = out.logits[:, :-1, :]
        targets = inp[:, 1:]
        seq_m1 = targets.shape[1]
        # Slice cross-entropy in 256-token tiles so 248k-vocab FP32 softmax never spikes VRAM
        for s0 in range(0, seq_m1, 256):
            s1 = min(s0 + 256, seq_m1)
            nll = F.cross_entropy(
                logits_bf16[:, s0:s1, :].float().reshape(-1, logits_bf16.shape[-1]),
                targets[:, s0:s1].reshape(-1),
                reduction="sum",
            )
            total_nll += float(nll.item())
        total_tokens += int(targets.numel())

        # Capture/compare top-slice per-token KL on first 4 chunks to keep host memory tiny
        if capture_ref_logits and i < 4:
            captured.append(F.log_softmax(logits_bf16[:, -256:, :].float(), dim=-1).to(torch.float16).cpu())
        elif ref_logits_list is not None and i < len(ref_logits_list):
            ref_lp = ref_logits_list[i].to("cuda", dtype=torch.float32).reshape(-1, logits_bf16.shape[-1])
            cur_lp = F.log_softmax(logits_bf16[:, -256:, :].float(), dim=-1).reshape(-1, logits_bf16.shape[-1])
            kl = F.kl_div(cur_lp, ref_lp, log_target=True, reduction="batchmean")
            kl_sum += float(kl.item()) * ref_lp.shape[0]
            kl_tokens += int(ref_lp.shape[0])
        del out, logits_bf16

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    ppl = math.exp(total_nll / max(total_tokens, 1))
    mean_kl = (kl_sum / kl_tokens) if kl_tokens > 0 else None
    return ppl, mean_kl, elapsed, captured


def run_full_qwen4_eval(
    model_id: str,
    configs: list[str],
    *,
    seq_len: int = 2048,
    num_chunks: int = 32,
    low_vram: bool = False,
    with_gen: bool = False,
) -> dict[str, Any]:
    from datasets import load_dataset
    from transformers import AutoTokenizer, Qwen4MoeForConditionalGeneration

    gpu_name = torch.cuda.get_device_name(0)
    total_vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    cap = torch.cuda.get_device_capability(0)
    auto_low_vram = low_vram or (total_vram_gib < 70.0)

    print(f"\n=== Loading {model_id} on {gpu_name} ({total_vram_gib:.1f} GiB VRAM, low_vram={auto_low_vram}) ===")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, subfolder="tokenizer-compat")
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

    # Prepare WikiText-2 test chunks
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(x for x in ds["text"] if x.strip())
    enc = tokenizer(text, return_tensors="pt").input_ids[0]
    n_avail = enc.numel() // seq_len
    n_use = min(num_chunks, n_avail)
    chunks = [enc[i * seq_len : (i + 1) * seq_len].unsqueeze(0) for i in range(n_use)]
    print(f"WikiText-2 test: {n_use} chunks x {seq_len} tokens = {n_use * seq_len:,} tokens")

    t_load = time.perf_counter()
    # Load cleanly onto CPU without accelerate dispatch hooks (zero meta tensors, deterministic placement across
    # B200 192GB, GH200/PRO-6000/H100 80-96GB, and RTX 5090 32GB).
    model = Qwen4MoeForConditionalGeneration.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map=None, low_cpu_mem_usage=True
    )
    model.eval()
    if hasattr(model.model, "visual"):
        model.model.visual = None
        gc.collect()

    keep_ple_on_cpu = total_vram_gib < 140.0
    for child_name, child in model.model.language_model.named_children():
        if child_name != "layers":
            child.to("cuda")
    model.lm_head.to("cuda")

    for layer in model.model.language_model.layers:
        for child_name, child in layer.named_children():
            if child_name == "ple" and keep_ple_on_cpu:
                for p_name, p_mod in child.named_children():
                    if p_name != "ple_embedding":
                        p_mod.to("cuda")
                    else:
                        # Keep 38.15 GiB ngram_embedding table in CPU RAM; move tiny index buffers to CUDA
                        for b_name, buf in p_mod.named_buffers(recurse=False):
                            setattr(p_mod, b_name, buf.to("cuda"))
            elif child_name == "mlp" and auto_low_vram:
                # 32GB RTX 5090 path: keep BF16 experts in CPU RAM; quantized 4-bit copies go to GPU per config (~21 GiB)
                child.gate.to("cuda")
                child.shared_expert.to("cuda")
                child.shared_expert_gate.to("cuda")
            else:
                child.to("cuda")
    gc.collect()
    torch.cuda.empty_cache()

    print(f"Model loaded in {time.perf_counter() - t_load:.1f}s | GPU allocated: {torch.cuda.memory_allocated()/1024**3:.2f} GiB")

    layers = model.model.language_model.layers
    # Stash original BF16 expert weights on CPU RAM so we can cleanly run every ablation config in-place
    bf16_experts_cpu: list[tuple[torch.Tensor, torch.Tensor, Any]] = []
    for layer in layers:
        ex = layer.mlp.experts
        bf16_experts_cpu.append(
            (ex.gate_up_proj.detach().cpu(), ex.down_proj.detach().cpu(), ex.act_fn)
        )

    results: dict[str, Any] = {
        "model_id": model_id,
        "gpu": gpu_name,
        "compute_capability": f"sm_{cap[0]}{cap[1]}",
        "total_vram_gib": round(total_vram_gib, 2),
        "dataset": "Salesforce/wikitext (wikitext-2-raw-v1, test)",
        "seq_len": seq_len,
        "num_chunks": n_use,
        "total_tokens": n_use * seq_len,
        "quantized_scope": "All 40 layers x 256 routed MoE experts (gate_up_proj [1024, 2048] & down_proj [2048, 512])",
        "outlier_analysis": None,
        "ablation": [],
        "generation_samples": {},
    }

    ref_logits: list[torch.Tensor] | None = None
    bf16_ppl: float | None = None

    # If BF16 is requested and fits in GPU, run BF16 baseline + real outlier profiling first
    if "bf16" in configs and not auto_low_vram:
        print("\n--- Profiling real activation outliers across all 40 layers (BF16) ---")
        outlier_summary = _measure_activation_outliers(model, chunks[0].to("cuda"))
        results["outlier_analysis"] = outlier_summary
        print(
            f"  MoE Input (2048) max/rms median across 40 layers: "
            f"raw={outlier_summary['moe_input_2048']['raw_max_over_rms']['median']:.2f} -> "
            f"H16={outlier_summary['moe_input_2048']['h16_max_over_rms']['median']:.2f}, "
            f"H32={outlier_summary['moe_input_2048']['h32_max_over_rms']['median']:.2f}, "
            f"H128={outlier_summary['moe_input_2048']['h128_max_over_rms']['median']:.2f}"
        )
        print(
            f"  MoE SwiGLU (512) max/rms median across 40 layers: "
            f"raw={outlier_summary['moe_swiglu_512']['raw_max_over_rms']['median']:.2f} -> "
            f"H16={outlier_summary['moe_swiglu_512']['h16_max_over_rms']['median']:.2f}, "
            f"H32={outlier_summary['moe_swiglu_512']['h32_max_over_rms']['median']:.2f}, "
            f"H128={outlier_summary['moe_swiglu_512']['h128_max_over_rms']['median']:.2f}"
        )

        print("\n--- Evaluating [bf16] baseline ---")
        torch.cuda.reset_peak_memory_stats()
        bf16_ppl, _, elapsed, ref_logits = _eval_wikitext2(model, chunks, capture_ref_logits=True)
        peak_gib = torch.cuda.max_memory_allocated() / (1024**3)
        print(f"  [bf16] PPL={bf16_ppl:.4f} | time={elapsed:.1f}s ({n_use*seq_len/elapsed:.0f} tok/s) | peak_vram={peak_gib:.2f} GiB")
        results["ablation"].append(
            {
                "config": "bf16",
                "quant": "bf16",
                "hadamard_block_size": 0,
                "scale_mode": "none",
                "use_signs": False,
                "ppl": round(bf16_ppl, 4),
                "delta_ppl": 0.0,
                "kl_vs_bf16": 0.0,
                "eval_sec": round(elapsed, 2),
                "tokens_per_sec": round(n_use * seq_len / elapsed, 1),
                "peak_vram_gib": round(peak_gib, 2),
                "native_hw_gemm": True,
            }
        )
        if with_gen:
            # Capture sample generation for BF16
            prompt = "Write a concise Python function implementing iterative Fast Walsh-Hadamard Transform in-place:\n\n```python\n"
            gen_in = tokenizer(prompt, return_tensors="pt").to("cuda")
            t_g = time.perf_counter()
            gen_out = model.generate(**gen_in, max_new_tokens=64, do_sample=False)
            gen_dt = time.perf_counter() - t_g
            results["generation_samples"]["bf16"] = {
                "tokens_generated": int(gen_out.shape[1] - gen_in.input_ids.shape[1]),
                "tok_per_sec": round((gen_out.shape[1] - gen_in.input_ids.shape[1]) / gen_dt, 2),
                "text": tokenizer.decode(gen_out[0][gen_in.input_ids.shape[1] :], skip_special_tokens=True),
            }

    # Drop BF16 expert weights from GPU before running quantized configs (keeps GPU memory super clean!)
    for layer in layers:
        layer.mlp.experts = nn.Identity()
    gc.collect()
    torch.cuda.empty_cache()

    for cfg_name in configs:
        if cfg_name == "bf16":
            continue
        spec = ABLATION_SPECS[cfg_name]
        print(f"\n--- Quantizing 40 layers x 256 experts for [{cfg_name}] ---")
        t_q = time.perf_counter()
        device = torch.device("cuda")
        for idx, layer in enumerate(layers):
            gu_cpu, dn_cpu, act_fn = bf16_experts_cpu[idx]
            layer.mlp.experts = FlashHadamardQwen4Experts(
                gu_cpu, dn_cpu, act_fn, spec, layer_idx=idx, device=device
            )
        torch.cuda.synchronize()
        q_sec = time.perf_counter() - t_q
        cur_gib = torch.cuda.memory_allocated() / (1024**3)
        use_hw = (
            (spec.quant == "fp8_e4m3" and _has_blockwise_scaled_mm(device))
            or (spec.quant == "mxfp4" and _has_blackwell_fp4_scaled_mm(device, mxfp4=True))
            or (spec.quant == "nvfp4" and _has_blackwell_fp4_scaled_mm(device, mxfp4=False))
        )
        print(f"  Quantized 10,240 experts in {q_sec:.2f}s | GPU allocated: {cur_gib:.2f} GiB | native_hw_gemm={use_hw}")

        torch.cuda.reset_peak_memory_stats()
        ppl, kl, elapsed, _ = _eval_wikitext2(model, chunks, ref_logits_list=ref_logits)
        peak_gib = torch.cuda.max_memory_allocated() / (1024**3)
        delta_ppl = (ppl - bf16_ppl) if bf16_ppl is not None else None
        kl_str = f"{kl:.5f}" if kl is not None else "n/a"
        dp_str = f"{delta_ppl:+.4f}" if delta_ppl is not None else "n/a"
        print(
            f"  [{cfg_name:<15}] PPL={ppl:.4f} (delta={dp_str}) | KL={kl_str} | "
            f"time={elapsed:.1f}s ({n_use*seq_len/elapsed:.0f} tok/s) | peak_vram={peak_gib:.2f} GiB"
        )
        results["ablation"].append(
            {
                "config": cfg_name,
                "quant": spec.quant,
                "hadamard_block_size": spec.hadamard_block_size,
                "scale_mode": spec.scale_mode,
                "use_signs": spec.use_signs,
                "quantize_sec": round(q_sec, 2),
                "ppl": round(ppl, 4),
                "delta_ppl": round(delta_ppl, 4) if delta_ppl is not None else None,
                "kl_vs_bf16": round(kl, 6) if kl is not None else None,
                "eval_sec": round(elapsed, 2),
                "tokens_per_sec": round(n_use * seq_len / elapsed, 1),
                "peak_vram_gib": round(peak_gib, 2),
                "native_hw_gemm": use_hw,
            }
        )

        # Capture generation sample on key 4-bit configs when requested
        if with_gen and cfg_name in ("mxfp4_b0", "mxfp4_h32", "nvfp4_b0_rtn", "nvfp4_h16_4o6", "nvfp4_h128_4o6"):
            prompt = "Write a concise Python function implementing iterative Fast Walsh-Hadamard Transform in-place:\n\n```python\n"
            gen_in = tokenizer(prompt, return_tensors="pt").to("cuda")
            t_g = time.perf_counter()
            gen_out = model.generate(**gen_in, max_new_tokens=64, do_sample=False)
            gen_dt = time.perf_counter() - t_g
            results["generation_samples"][cfg_name] = {
                "tokens_generated": int(gen_out.shape[1] - gen_in.input_ids.shape[1]),
                "tok_per_sec": round((gen_out.shape[1] - gen_in.input_ids.shape[1]) / gen_dt, 2),
                "text": tokenizer.decode(gen_out[0][gen_in.input_ids.shape[1] :], skip_special_tokens=True),
            }

        # Free current quantized experts before next config
        for layer in layers:
            layer.mlp.experts = nn.Identity()
        gc.collect()
        torch.cuda.empty_cache()

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Qwen/Qwen4-35B-A3B flash-hadamard benchmark & evaluation")
    parser.add_argument("--mode", choices=["shapes", "full", "both"], default="shapes")
    parser.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    parser.add_argument(
        "--configs",
        default="bf16,fp8_b0,fp8_h128,mxfp4_b0,mxfp4_h32,mxfp4_h128,nvfp4_b0_rtn,nvfp4_b0_4o6,nvfp4_h16_rtn,nvfp4_h16_4o6,nvfp4_h128_4o6",
        help="Comma-separated ablation configs for --mode full.",
    )
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--num-chunks", type=int, default=32)
    parser.add_argument("--low-vram", action="store_true", help="Force CPU->4-bit GPU loading (for 32GB RTX 5090).")
    parser.add_argument("--with-gen", action="store_true", help="Also capture sample text generations per config.")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    payload: dict[str, Any] = {}
    if args.mode in ("shapes", "both"):
        payload["shapes"] = run_shapes_benchmark()
    if args.mode in ("full", "both"):
        cfg_list = [c.strip() for c in args.configs.split(",") if c.strip()]
        payload["full_model"] = run_full_qwen4_eval(
            args.model,
            cfg_list,
            seq_len=args.seq_len,
            num_chunks=args.num_chunks,
            low_vram=args.low_vram,
            with_gen=args.with_gen,
        )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"\nSaved full JSON results to {args.json_out}")


if __name__ == "__main__":
    main()
