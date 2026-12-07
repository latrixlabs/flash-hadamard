#!/usr/bin/env python3
"""
GH200 producer benchmark: flash-hadamard single-pass DeepGEMM / vLLM FP8 & FP4
producers vs. unfused PyTorch reference baselines (L2-flushed prefill & eager decode).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import flash_hadamard as fh


def bench_cuda_us(fn, *, flush_buf: torch.Tensor | None = None, warmup: int = 10, iters: int = 50) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        if flush_buf is not None:
            flush_buf.zero_()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        times.append(s.elapsed_time(e) * 1e3)
    times.sort()
    return float(times[len(times) // 2])


def bench_eager_us(fn, *, warmup: int = 100, iters: int = 1000) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e6 / iters


def unfused_rmsnorm_h128_fp8(x: torch.Tensor, res: torch.Tensor, w: torch.Tensor, eps: float = 1e-6):
    res_out = (x.float() + res.float()).to(x.dtype)
    h = res_out.float()
    h = (h * torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + eps) * w.float()).to(x.dtype)
    h = fh.block_hadamard_transform(h, 128)
    m, k = h.shape
    hg = h.float().view(m, k // 128, 128)
    sc = (hg.abs().amax(dim=-1) / 448.0).clamp_min(1e-12)
    q = (hg / sc.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(m, k)
    return q, sc, res_out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-out", type=str, default=None)
    args = parser.parse_args()

    l2_bytes = torch.cuda.get_device_properties(0).L2_cache_size
    flush_bytes = max(128 * 1024 * 1024, 2 * l2_bytes)
    flush_buf = torch.empty(flush_bytes // 4, dtype=torch.float32, device="cuda")
    results: dict[str, object] = {
        "device": torch.cuda.get_device_name(0),
        "active_backend": fh.active_backend(),
        "l2_mib": round(l2_bytes / (1024 * 1024), 1),
        "flush_mib": round(flush_bytes / (1024 * 1024), 1),
        "cases": [],
    }
    cases_out = []

    print(f"=== DeepGEMM / vLLM Producer Benchmark on {results['device']} ===")
    target_bytes = 256 * 1024 * 1024

    # 1. Prefill DeepGEMM SM90 & SM100 FP8 producers
    for label, dim, use_res, use_w, hb, smode, slayout in [
        ("ds_rms_h128_fp8_mn_7168", 7168, True, True, 128, "fp32_exact", "deepgemm_mn_major"),
        ("ds_rms_h128_fp8_ue8m0_7168", 7168, True, True, 128, "ue8m0_pow2", "deepgemm_ue8m0_packed"),
        ("ds_rms_h128_fp8_mn_18432", 18432, False, True, 128, "fp32_exact", "deepgemm_mn_major"),
        ("ds_rms_h128_fp8_mn_5120", 5120, True, True, 128, "fp32_exact", "deepgemm_mn_major"),
        ("ds_h128_fp8_mn_7168", 7168, False, False, 128, "fp32_exact", "deepgemm_mn_major"),
        ("ds_rms_fp8_mn_7168", 7168, True, True, 0, "fp32_exact", "deepgemm_mn_major"),
    ]:
        rows = max(64, target_bytes // (dim * 2))
        x = torch.randn(rows, dim, device="cuda", dtype=torch.bfloat16)
        res = torch.randn_like(x) if use_res else None
        w = torch.ones(dim, device="cuda", dtype=torch.bfloat16) if use_w else None
        us = bench_cuda_us(
            lambda: fh.rmsnorm_hadamard_fp8(
                x, residual=res, norm_weight=w, hadamard_block_size=hb,
                scale_mode=smode, scale_layout=slayout
            ),
            flush_buf=flush_buf,
        )
        in_b = 2 * (2 if use_res else 1)
        out_b = (2 if use_res else 0) + 1.0 + ((1.0 / 128.0) if slayout == "deepgemm_ue8m0_packed" else (4.0 / 128.0))
        gbps = rows * dim * (in_b + out_b) / (us * 1e-6) / 1e9

        unfused_us = None
        if use_res and use_w and hb == 128 and slayout == "deepgemm_mn_major":
            unfused_us = bench_cuda_us(lambda: unfused_rmsnorm_h128_fp8(x, res, w), flush_buf=flush_buf)

        entry = {
            "case": label, "rows": rows, "dim": dim,
            "us": round(us, 2), "gbps": round(gbps, 1),
            "unfused_us": round(unfused_us, 2) if unfused_us else None,
            "speedup_vs_unfused": round(unfused_us / us, 2) if unfused_us else None,
        }
        cases_out.append(entry)
        uf_s = f" | unfused={unfused_us:6.1f} us ({unfused_us/us:.2f}x faster)" if unfused_us else ""
        print(f"  {label:30s}: {gbps:7.1f} GB/s ({us:6.1f} us){uf_s}")

    # 2. Single-token & small-batch eager decode (M=1, M=16, K=7168)
    for rows in (1, 16):
        x = torch.randn(rows, 7168, device="cuda", dtype=torch.bfloat16)
        res = torch.randn_like(x)
        w = torch.ones(7168, device="cuda", dtype=torch.bfloat16)
        fused_us = bench_eager_us(
            lambda: fh.rmsnorm_hadamard_fp8(x, residual=res, norm_weight=w, hadamard_block_size=128)
        )
        unfused_us = bench_eager_us(lambda: unfused_rmsnorm_h128_fp8(x, res, w))
        cases_out.append({
            "case": f"ds_rms_h128_fp8_eager_dec{rows}_7168",
            "rows": rows, "dim": 7168,
            "us": round(fused_us, 2),
            "unfused_us": round(unfused_us, 2),
            "speedup_vs_unfused": round(unfused_us / fused_us, 2),
        })
        print(f"  eager decode M={rows:2d} K=7168        : {fused_us:6.2f} us vs unfused {unfused_us:6.2f} us ({unfused_us/fused_us:.2f}x faster)")

    # 3. vLLM MXFP4 (OCP v1.1), NVFP4 Four Over Six, Full-Row Fused FP8 g=128 & H36 (18432)
    for label, dim, fn, io_b_per_elem in [
        ("vllm_h32_mxfp4_ocp_7168", 7168, lambda t: fh.rmsnorm_hadamard_quant(t, hadamard_block_size=32, quant="mxfp4", scale_mode="ocp_mx_v1_1"), 2.0 + 0.5 + 1.0/32.0),
        ("nvfp4_h16_4o6_mae_4096", 4096, lambda t: fh.rmsnorm_hadamard_quant(t, hadamard_block_size=16, quant="nvfp4", scale_mode="four_over_six_mae", global_scale=0.25), 2.0 + 0.5 + 1.0/16.0),
        ("nvfp4_h128_gscale_7168", 7168, lambda t: fh.rmsnorm_hadamard_quant(t, hadamard_block_size=128, quant="nvfp4", scale_mode="fp32_exact", global_scale=0.25), 2.0 + 0.5 + 1.0/16.0),
        ("fused_fp8_g128_bf16_4096", 4096, lambda t: fh.fused_hadamard_transform(t, quant="fp8_e4m3", group_size=128), 2.0 + 1.0 + 4.0/128.0),
        ("fused_mxfp4_bf16_4096", 4096, lambda t: fh.fused_hadamard_transform(t, quant="mxfp4"), 2.0 + 0.5 + 1.0/32.0),
        ("fused_nvfp4_bf16_4096", 4096, lambda t: fh.fused_hadamard_transform(t, quant="nvfp4"), 2.0 + 0.5 + 1.0/16.0),
        ("quarot36_bf16_18432", 18432, lambda t: fh.hadamard_transform(t, catalog="quarot", factor=36), 4.0),
    ]:
        rows = max(64, target_bytes // (dim * 2))
        x = torch.randn(rows, dim, device="cuda", dtype=torch.bfloat16)
        us = bench_cuda_us(lambda: fn(x), flush_buf=flush_buf)
        gbps = rows * dim * io_b_per_elem / (us * 1e-6) / 1e9
        cases_out.append({"case": label, "rows": rows, "dim": dim, "us": round(us, 2), "gbps": round(gbps, 1)})
        print(f"  {label:30s}: {gbps:7.1f} GB/s ({us:6.1f} us)")

    results["cases"] = cases_out
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Saved JSON to {args.json_out}")


if __name__ == "__main__":
    main()
