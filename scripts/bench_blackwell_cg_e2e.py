#!/usr/bin/env python3
"""
CUDA-Graph-captured end-to-end pre-quantized FP4 Linear + Producer comparison
(eliminates ALL Python / te.autocast / PyTorch dispatch overhead!).
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F

import flash_hadamard as fh
from flash_hadamard.integrations.scaled_mm import (
    _has_blackwell_fp4_scaled_mm,
    blackwell_mxfp4_linear,
    blackwell_nvfp4_linear,
    quantize_weight_mxfp4_swizzled,
    quantize_weight_nvfp4_swizzled,
)


def _cg_us(fn: Callable[[], Any], *, steps: int = 20, warmup: int = 10, trials: int = 30) -> float:
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warmup):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(steps):
            fn()
    torch.cuda.synchronize()
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(trials):
        a = torch.cuda.Event(enable_timing=True)
        b = torch.cuda.Event(enable_timing=True)
        a.record()
        g.replay()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) * 1000.0 / steps)
    return round(statistics.median(ts), 3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json-out", type=Path, required=True)
    args = ap.parse_args()

    device = torch.device("cuda")
    gpu = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    out: dict[str, Any] = {"gpu": gpu, "sm": f"sm_{cap[0]}{cap[1]}", "producers_cg": [], "e2e_linear_cg": []}

    import flashinfer
    import transformer_engine.pytorch as te
    from transformer_engine.common.recipe import NVFP4BlockScaling
    from transformer_engine.pytorch.tensor.nvfp4_tensor import NVFP4Quantizer

    # Note: In TE 2.21, RHT applies only to columnwise (transposed) outputs; with
    # rowwise=True, columnwise=False, te_rht measures unrotated rowwise RTN.
    te_rht = NVFP4Quantizer(rowwise=True, columnwise=False, with_rht=True, with_post_rht_amax=True, nvfp4_use_4over6=False)
    te_4o6 = NVFP4Quantizer(rowwise=True, columnwise=False, with_rht=False, nvfp4_use_4over6=True, nvfp4_4over6_err_mode="MSE")
    te_rtn = NVFP4Quantizer(rowwise=True, columnwise=False, with_rht=False, nvfp4_use_4over6=False)
    fi_4o6_cfg = flashinfer.NVFP44Over6Config(err_mode="MSE")

    # 1. Zero-Python-Overhead CUDA-Graph Prefill Producers
    print(f"=== CUDA-Graph Zero-Python-Overhead Benchmark on {gpu} (sm_{cap[0]}{cap[1]}) ===")
    for label, M, K in [
        ("Qwen4 Hidden [4096 x 2048]", 4096, 2048),
        ("Dense 4K     [4096 x 4096]", 4096, 4096),
    ]:
        x = torch.randn(M, K, device=device, dtype=torch.bfloat16)
        gs = max(float(x.abs().max().item()) * 1.5 / (4.0 * 448.0), 1e-6)
        gs_t = torch.full((1,), 1.0 / gs, device=device, dtype=torch.float32)
        row: dict[str, Any] = {"shape": label, "M": M, "K": K, "timings_us": {}}
        with torch.no_grad():
            for name, fn in [
                ("fh_h32_mxfp4_128x4", lambda: fh.rmsnorm_hadamard_quant(x, hadamard_block_size=32, quant="mxfp4", group_size=32, scale_mode="ocp_mx_v1_1", scale_layout="blackwell_swizzled_128x4")),
                ("fh_h16_nvfp4_4o6_mse", lambda: fh.rmsnorm_hadamard_quant(x, hadamard_block_size=16, quant="nvfp4", group_size=16, scale_mode="four_over_six_mse", scale_layout="blackwell_swizzled_128x4", global_scale=gs)),
                ("flashinfer_mxfp4_no_had", lambda: flashinfer.mxfp4_quantize(x)),
                ("unfused_h32_plus_flashinfer_mxfp4", lambda: flashinfer.mxfp4_quantize(fh.block_hadamard_transform(x, 32))),
                ("flashinfer_nvfp4_4o6_no_had", lambda: flashinfer.fp4_quantize(x, gs_t, sf_vec_size=16, is_sf_swizzled_layout=True, nvfp4_4over6=fi_4o6_cfg)),
                ("unfused_h16_plus_flashinfer_4o6", lambda: flashinfer.fp4_quantize(fh.block_hadamard_transform(x, 16), gs_t, sf_vec_size=16, is_sf_swizzled_layout=True, nvfp4_4over6=fi_4o6_cfg)),
                ("flashinfer_nvfp4_rtn_no_had", lambda: flashinfer.fp4_quantize(x, gs_t, sf_vec_size=16, is_sf_swizzled_layout=True)),
                ("te_nvfp4_rht_rtn", lambda: te_rht(x)),
                ("te_nvfp4_no_rht_4o6_mse", lambda: te_4o6(x)),
                ("te_nvfp4_no_rht_rtn", lambda: te_rtn(x)),
            ]:
                try:
                    row["timings_us"][name] = _cg_us(fn)
                except Exception as e:
                    row["timings_us"][name + "_err"] = str(e)[:120]
        print(f"  Producer CG {label}:", row["timings_us"])
        out["producers_cg"].append(row)

    # 2. Zero-Python-Overhead CUDA-Graph End-to-End Linear (Pre-quantized weights!)
    has_nv = _has_blackwell_fp4_scaled_mm(device, mxfp4=False)
    has_mx = _has_blackwell_fp4_scaled_mm(device, mxfp4=True)
    for label, M, K, N in [
        ("Qwen4 Hidden [4096, 2048 -> 2048]", 4096, 2048, 2048),
        ("Dense 4K     [4096, 4096 -> 4096]", 4096, 4096, 4096),
        ("Dense 8K     [8192, 4096 -> 4096]", 8192, 4096, 4096),
    ]:
        x = torch.randn(M, K, device=device, dtype=torch.bfloat16)
        w = torch.randn(N, K, device=device, dtype=torch.bfloat16)
        ga = max(float(x.abs().max().item()) * 1.5 / (4.0 * 448.0), 1e-6)
        gb = max(float(w.abs().max().item()) * 1.5 / (4.0 * 448.0), 1e-6)
        row_d: dict[str, Any] = {"shape": label, "M": M, "K": K, "N": N, "timings_us": {}}
        with torch.no_grad():
            row_d["timings_us"]["bf16_linear"] = _cg_us(lambda: F.linear(x, w))
            if has_mx:
                w_mx_t, sb_mx = quantize_weight_mxfp4_swizzled(w, hadamard_block_size=32)
                row_d["timings_us"]["fh_mxfp4_h32_linear"] = _cg_us(lambda: blackwell_mxfp4_linear(x, w_mx_t, sb_mx, hadamard_block_size=32))
            if has_nv:
                w_nv_t, sb_nv, _ = quantize_weight_nvfp4_swizzled(w, hadamard_block_size=16, scale_mode="four_over_six_mse", global_scale=gb)
                row_d["timings_us"]["fh_nvfp4_h16_4o6_linear"] = _cg_us(
                    lambda: blackwell_nvfp4_linear(x, w_nv_t, sb_nv, global_scale_a=ga, global_scale_b=gb, hadamard_block_size=16, scale_mode="four_over_six_mse")
                )
            for rname, rec in [
                ("te_linear_nvfp4_rht_prequant", NVFP4BlockScaling(disable_rht=False)),
                ("te_linear_nvfp4_4o6_prequant", NVFP4BlockScaling(disable_rht=True, nvfp4_4over6="all", nvfp4_4over6_err_mode="MSE")),
                ("te_linear_nvfp4_rtn_prequant", NVFP4BlockScaling(disable_rht=True)),
            ]:
                try:
                    with te.quantized_model_init(enabled=True, recipe=rec):
                        te_lin = te.Linear(K, N, bias=False, params_dtype=torch.bfloat16).to(device).eval()
                    def _run(m=te_lin, r=rec):
                        with te.autocast(enabled=True, recipe=r):
                            return m(x)
                    row_d["timings_us"][rname] = _cg_us(_run)
                except Exception as e:
                    row_d["timings_us"][rname + "_err"] = str(e)[:120]
        print(f"  Linear CG   {label}:", row_d["timings_us"])
        out["e2e_linear_cg"].append(row_d)

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved CG JSON to {args.json_out}")


if __name__ == "__main__":
    main()
