#!/usr/bin/env python3
"""
Zero-Python-overhead CUDA-Graph benchmark for Track C fused LLM producers
(MoE Gather+SwiGLU+Router, RoPE+H256 KV-Cache, Residual+RMSNorm+H128 FP8)
against torch.compile (Inductor/Triton) + NVIDIA TransformerEngine 2.21 & FlashInfer 0.7.6.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path
from typing import Any, Callable

import flash_hadamard as fh
import flashinfer
import torch
import torch.nn.functional as F
import transformer_engine  # noqa: F401 - registers transformer_engine_torch
import transformer_engine_torch as tex
from transformer_engine.pytorch.tensor.float8_blockwise_tensor import Float8BlockQuantizer
from transformer_engine.pytorch.tensor.nvfp4_tensor import NVFP4Quantizer


def _cg_us(fn: Callable[[], Any], *, steps: int = 20, warmup: int = 10, trials: int = 30) -> float:
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(steps):
            fn()
    torch.cuda.synchronize()

    for _ in range(5):
        graph.replay()
    torch.cuda.synchronize()

    times: list[float] = []
    for _ in range(trials):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) * 1000.0 / steps)
    return round(statistics.median(times), 3)


def main() -> None:
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("rivals_cg_trackc.json")
    dev = torch.device("cuda")
    gs = 0.01
    gs_t = torch.full((1,), 1.0 / gs, device=dev, dtype=torch.float32)

    # Note: In NVIDIA TransformerEngine 2.21, RHT is applied only to the columnwise
    # (transposed) output when columnwise=True. With rowwise=True, columnwise=False,
    # te_rht measures unrotated rowwise RTN (matching with_rht=False).
    te_rht = NVFP4Quantizer(
        rowwise=True, columnwise=False, with_rht=True, with_post_rht_amax=True, nvfp4_use_4over6=False
    )
    te_4o6 = NVFP4Quantizer(
        rowwise=True, columnwise=False, with_rht=False, nvfp4_use_4over6=True, nvfp4_4over6_err_mode="MSE"
    )
    te_fp8 = Float8BlockQuantizer(
        fp8_dtype=tex.DType.kFloat8E4M3, rowwise=True, columnwise=False, block_scaling_dim=1
    )
    fi_4o6 = flashinfer.NVFP44Over6Config(err_mode="MSE")

    t_tokens, m_routed = 512, 4096
    gate = torch.randn(t_tokens, 512, device=dev, dtype=torch.bfloat16)
    up = torch.randn(t_tokens, 512, device=dev, dtype=torch.bfloat16)
    idx = torch.randint(0, t_tokens, (m_routed,), device=dev, dtype=torch.int32)
    rw = torch.rand(m_routed, device=dev, dtype=torch.float32)

    @torch.compile
    def c_moe(g: torch.Tensor, u: torch.Tensor, i: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        return (F.silu(g.index_select(0, i).float()) * u.index_select(0, i).float() * r.unsqueeze(-1)).to(
            torch.bfloat16
        )

    # Note: FlashInfer's silu_and_mul_nvfp4_quantize takes pre-concatenated [gate, up]
    # and does not apply router weights or Hadamard rotation; use compiled_moe_plus_fh
    # for the exact apples-to-apples fusion baseline (gather + SwiGLU + router + H16 + 4/6).
    @torch.compile
    def c_gcat(g: torch.Tensor, u: torch.Tensor, i: torch.Tensor) -> torch.Tensor:
        return torch.cat((g.index_select(0, i), u.index_select(0, i)), dim=-1)

    gu_pre = c_gcat(gate, up, idx)

    k_t = torch.randn(1, 4096, 2, 256, device=dev, dtype=torch.bfloat16)
    ang = torch.randn(1, 4096, 128, device=dev, dtype=torch.float32)
    cos, sin = torch.cos(ang), torch.sin(ang)

    @torch.compile
    def c_rope(x: torch.Tensor, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        h = x.shape[-1] // 2
        x1, x2 = x[..., :h].float(), x[..., h:].float()
        c2, s2 = c.unsqueeze(2), s.unsqueeze(2)
        return torch.cat((x1 * c2 - x2 * s2, x2 * c2 + x1 * s2), dim=-1).to(x.dtype).reshape(-1, 256)

    x_rn = torch.randn(4096, 2048, device=dev, dtype=torch.bfloat16)
    res_rn = torch.randn(4096, 2048, device=dev, dtype=torch.bfloat16)
    nw_rn = torch.ones(2048, device=dev, dtype=torch.bfloat16)

    @torch.compile
    def c_rn(x: torch.Tensor, r: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        h = x + r
        return F.rms_norm(h, (w.shape[0],), w, 1e-6)

    with torch.no_grad():
        for _ in range(3):
            c_moe(gate, up, idx, rw)
            c_gcat(gate, up, idx)
            c_rope(k_t, cos, sin)
            c_rn(x_rn, res_rn, nw_rn)

    res: dict[str, Any] = {"gpu": torch.cuda.get_device_name(0)}
    with torch.no_grad():
        res["c1_moe_nvfp4_cg"] = {
            "fh_single_pass": _cg_us(
                lambda: fh.moe_swiglu_hadamard_quant(
                    gate, up, token_indices=idx, router_weights=rw, hadamard_block_size=16,
                    quant="nvfp4", group_size=16, scale_mode="four_over_six_mse",
                    scale_layout="blackwell_swizzled_128x4", global_scale=gs,
                )
            ),
            "compiled_moe_plus_fh": _cg_us(
                lambda: fh.rmsnorm_hadamard_quant(
                    c_moe(gate, up, idx, rw), hadamard_block_size=16, quant="nvfp4", group_size=16,
                    scale_mode="four_over_six_mse", scale_layout="blackwell_swizzled_128x4", global_scale=gs,
                )
            ),
            "compiled_moe_plus_te_rht_rtn": _cg_us(lambda: te_rht(c_moe(gate, up, idx, rw))),
            "compiled_moe_plus_te_4o6_no_rht": _cg_us(lambda: te_4o6(c_moe(gate, up, idx, rw))),
            "flashinfer_silu_mul_4o6_no_gather_no_had": _cg_us(
                lambda: flashinfer.silu_and_mul_nvfp4_quantize(
                    gu_pre, gs_t, sf_vec_size=16, is_sf_swizzled_layout=True, nvfp4_4over6=fi_4o6
                )
            ),
            "compiled_gather_plus_flashinfer_silu_mul_4o6": _cg_us(
                lambda: flashinfer.silu_and_mul_nvfp4_quantize(
                    c_gcat(gate, up, idx), gs_t, sf_vec_size=16, is_sf_swizzled_layout=True, nvfp4_4over6=fi_4o6
                )
            ),
        }
        res["c1b_moe_mxfp4_cg"] = {
            "fh_single_pass": _cg_us(
                lambda: fh.moe_swiglu_hadamard_quant(
                    gate, up, token_indices=idx, router_weights=rw, hadamard_block_size=32,
                    quant="mxfp4", group_size=32, scale_mode="ocp_mx_v1_1", scale_layout="blackwell_swizzled_128x4",
                )
            ),
            "compiled_moe_plus_fh": _cg_us(
                lambda: fh.rmsnorm_hadamard_quant(
                    c_moe(gate, up, idx, rw), hadamard_block_size=32, quant="mxfp4", group_size=32,
                    scale_mode="ocp_mx_v1_1", scale_layout="blackwell_swizzled_128x4",
                )
            ),
            "compiled_moe_plus_flashinfer_mxfp4_no_had": _cg_us(
                lambda: flashinfer.mxfp4_quantize(c_moe(gate, up, idx, rw))
            ),
        }
        res["c2_rope_nvfp4_cg"] = {
            "fh_single_pass_h256": _cg_us(
                lambda: fh.rope_hadamard_transform(
                    k_t, cos, sin, interleaved=False, quant="nvfp4", scale_mode="four_over_six_mse",
                    scale_layout="blackwell_swizzled_128x4", global_scale=gs,
                )
            ),
            "compiled_rope_plus_fh_h16": _cg_us(
                lambda: fh.rmsnorm_hadamard_quant(
                    c_rope(k_t, cos, sin), hadamard_block_size=16, quant="nvfp4", group_size=16,
                    scale_mode="four_over_six_mse", scale_layout="blackwell_swizzled_128x4", global_scale=gs,
                )
            ),
            "compiled_rope_plus_te_rht_rtn": _cg_us(lambda: te_rht(c_rope(k_t, cos, sin))),
            "compiled_rope_plus_te_4o6_no_rht": _cg_us(lambda: te_4o6(c_rope(k_t, cos, sin))),
            "compiled_rope_plus_flashinfer_4o6_no_had": _cg_us(
                lambda: flashinfer.fp4_quantize(
                    c_rope(k_t, cos, sin), gs_t, sf_vec_size=16, is_sf_swizzled_layout=True, nvfp4_4over6=fi_4o6
                )
            ),
        }
        res["c3_rmsnorm_fp8_cg"] = {
            "fh_single_pass_h128": _cg_us(
                lambda: fh.rmsnorm_hadamard_fp8(
                    x_rn, residual=res_rn, norm_weight=nw_rn, hadamard_block_size=128, group_size=128, eps=1e-6
                )
            ),
            "compiled_rn_plus_fh_h128": _cg_us(
                lambda: fh.rmsnorm_hadamard_fp8(c_rn(x_rn, res_rn, nw_rn), hadamard_block_size=128, group_size=128)
            ),
            "compiled_rn_plus_te_fp8_no_had": _cg_us(lambda: te_fp8(c_rn(x_rn, res_rn, nw_rn))),
            "compiled_rn_plus_h128_plus_te_fp8": _cg_us(
                lambda: te_fp8(fh.block_hadamard_transform(c_rn(x_rn, res_rn, nw_rn), 128))
            ),
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
