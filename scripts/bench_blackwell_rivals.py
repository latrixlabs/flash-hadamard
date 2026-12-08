#!/usr/bin/env python3
"""
Fair, zero-strawman head-to-head Blackwell (GB200 sm_100a & RTX 5090 sm_120a) benchmark
comparing flash-hadamard against real production CUDA/Triton quantization libraries:

  1. NVIDIA TransformerEngine 2.21 (NVFP4Quantizer with_rht=True/False, nvfp4_use_4over6=True/False,
     Float8BlockQuantizer 1x128, and te.Linear with te.quantized_model_init pre-quantized FP4 weights!)
  2. PyTorch TorchAO 0.19 (NVFP4Tensor.to_nvfp4 Triton/CUDA & MXTensor.to_mx with swizzled scales)
  3. FlashInfer (fp4_quantize / mxfp4_quantize, if installed)
  4. torch.compile (Inductor + Triton 3.9) fused LLM ops + production quantizers (zero eager PyTorch strawmen!)

All comparisons use interleaved CUDA event trials (rotating order per iteration, including L2-cold 256 MiB)
and CUDA Graphs for small-batch decode. Reports every win, tie, loss, and capability gap transparently.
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


def _interleaved_cuda_events(
    fns: dict[str, Callable[[], Any]],
    *,
    warmup: int = 15,
    iters: int = 60,
    flush_l2: bool = False,
) -> dict[str, float]:
    """Time multiple callables interleaved on the same GPU; return median microseconds per callable."""
    flush_buf = torch.empty(256 * 1024 * 1024 // 4, device="cuda", dtype=torch.float32) if flush_l2 else None
    names = list(fns.keys())
    for name in names:
        for _ in range(warmup):
            fns[name]()
    torch.cuda.synchronize()

    samples: dict[str, list[float]] = {n: [] for n in names}
    for it in range(iters):
        rot = names[it % len(names) :] + names[: it % len(names)]
        for name in rot:
            if flush_buf is not None:
                flush_buf.zero_()
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            fns[name]()
            e.record()
            torch.cuda.synchronize()
            samples[name].append(s.elapsed_time(e) * 1000.0)
    return {n: round(statistics.median(v), 3) for n, v in samples.items()}


def _bench_cuda_graph(fn: Callable[[], Any], *, replay_steps: int = 25, warmup: int = 10, trials: int = 30) -> float:
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(replay_steps):
            fn()
    torch.cuda.synchronize()

    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()

    times = []
    for _ in range(trials):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        g.replay()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e) * 1000.0 / replay_steps)
    return round(statistics.median(times), 3)


def _try_make_te_quantizers() -> dict[str, Any]:
    out: dict[str, Any] = {}
    try:
        import transformer_engine
        import transformer_engine_torch as tex
        from transformer_engine.pytorch.tensor.float8_blockwise_tensor import Float8BlockQuantizer
        from transformer_engine.pytorch.tensor.nvfp4_tensor import NVFP4Quantizer

        out["_version"] = getattr(transformer_engine, "__version__", "installed")
        # Inference-only rowwise quantization. Note: TE 2.21 applies RHT only to columnwise
        # outputs (columnwise=True), so with_rht=True with columnwise=False measures rowwise RTN.
        out["te_nvfp4_rht_rtn"] = NVFP4Quantizer(
            rowwise=True,
            columnwise=False,
            with_rht=True,
            with_post_rht_amax=True,
            with_random_sign_mask=True,
            nvfp4_use_4over6=False,
        )
        out["te_nvfp4_no_rht_4o6_mse"] = NVFP4Quantizer(
            rowwise=True,
            columnwise=False,
            with_rht=False,
            nvfp4_use_4over6=True,
            nvfp4_4over6_err_mode="MSE",
        )
        out["te_nvfp4_no_rht_rtn"] = NVFP4Quantizer(
            rowwise=True,
            columnwise=False,
            with_rht=False,
            nvfp4_use_4over6=False,
        )
        out["te_fp8_1x128"] = Float8BlockQuantizer(
            fp8_dtype=tex.DType.kFloat8E4M3,
            rowwise=True,
            columnwise=False,
            block_scaling_dim=1,
        )
        # Explicitly verify whether TE supports RHT + 4/6 combined
        try:
            q_combo = NVFP4Quantizer(
                rowwise=True,
                columnwise=False,
                with_rht=True,
                with_post_rht_amax=True,
                with_random_sign_mask=True,
                nvfp4_use_4over6=True,
                nvfp4_4over6_err_mode="MSE",
            )
            _ = q_combo(torch.randn(64, 64, device="cuda", dtype=torch.bfloat16))
            out["te_nvfp4_rht_4o6_mse"] = q_combo
            out["_te_rht_plus_4o6_supported"] = True
        except Exception as e:
            out["_te_rht_plus_4o6_supported"] = False
            out["_te_rht_plus_4o6_error"] = str(e)
    except Exception as e:
        out["_error"] = str(e)
    return out


def _try_import_torchao() -> dict[str, Any]:
    out: dict[str, Any] = {}
    try:
        import torchao
        from torchao.prototype.mx_formats import mx_tensor, nvfp4_tensor

        out["version"] = getattr(torchao, "__version__", "installed")
        out["NVFP4Tensor"] = nvfp4_tensor.NVFP4Tensor
        out["per_tensor_amax_to_scale"] = nvfp4_tensor.per_tensor_amax_to_scale
        out["MXTensor"] = mx_tensor.MXTensor
    except Exception as e:
        out["_error"] = str(e)
    return out


def _try_import_flashinfer() -> dict[str, Any]:
    out: dict[str, Any] = {}
    try:
        import flashinfer

        out["version"] = getattr(flashinfer, "__version__", "installed")
        out["mod"] = flashinfer
    except Exception as e:
        out["_error"] = str(e)
    return out


def _fh_nvfp4_dyn(x: torch.Tensor, *, scale_mode: str, gs_divisor: float = 4.0 * 448.0):
    """Dynamic global amax + flash-hadamard H16 -> NVFP4 (apples-to-apples with TE dynamic amax)."""
    # Keep amax on GPU or scalar: note fh expects float global_scale; compute via GPU amax -> item or clamp
    gs = max(float(x.abs().max().item()) * 1.5 / gs_divisor, 1e-6)
    return fh.rmsnorm_hadamard_quant(
        x,
        hadamard_block_size=16,
        quant="nvfp4",
        group_size=16,
        scale_mode=scale_mode,
        scale_layout="blackwell_swizzled_128x4",
        global_scale=gs,
    )


def _run_te_linear(mod, x, recipe):
    import transformer_engine.pytorch as te

    with te.autocast(enabled=True, recipe=recipe):
        return mod(x)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-out", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device("cuda")
    gpu = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    te_q = _try_make_te_quantizers()
    tao = _try_import_torchao()
    fi = _try_import_flashinfer()

    print(f"=== Fair Zero-Strawman Blackwell Rival Benchmark on {gpu} (sm_{cap[0]}{cap[1]}) ===")
    print(f"  TransformerEngine: {te_q.get('_version', te_q.get('_error'))} | RHT+4/6 supported={te_q.get('_te_rht_plus_4o6_supported')}")
    if te_q.get("_te_rht_plus_4o6_error"):
        print(f"    -> TE RHT+4/6 err: {te_q['_te_rht_plus_4o6_error']}")
    print(f"  TorchAO          : {tao.get('version', tao.get('_error'))}")
    print(f"  FlashInfer       : {fi.get('version', fi.get('_error'))}")

    results: dict[str, Any] = {
        "gpu": gpu,
        "compute_capability": f"sm_{cap[0]}{cap[1]}",
        "torch_version": torch.__version__,
        "flash_hadamard_version": getattr(fh, "__version__", "unknown"),
        "rivals_detected": {
            "transformer_engine": te_q.get("_version"),
            "te_rht_plus_4o6_supported": te_q.get("_te_rht_plus_4o6_supported"),
            "te_rht_plus_4o6_error": te_q.get("_te_rht_plus_4o6_error"),
            "torchao": tao.get("version"),
            "flashinfer": fi.get("version"),
        },
        "track_a_nvfp4_prefill": [],
        "track_a_nvfp4_decode_cg": [],
        "track_b_mxfp4_prefill": [],
        "track_c_fused_vs_compiled_triton": [],
        "track_d_end_to_end_scaled_mm": [],
    }

    torch.manual_seed(0)

    # ------------------------------------------------------------------
    # Track A: NVFP4 (H16 + Four-Over-Six MSE / RTN + 128x4 Swizzle) Prefill
    # ------------------------------------------------------------------
    print("\n=== Track A: NVFP4 Quantizer Prefill (Interleaved CUDA Events) ===")
    for label, M, K, cold in [
        ("Qwen4 Hidden [4096 x 2048]", 4096, 2048, False),
        ("Qwen4 MoE K  [4096 x 512]", 4096, 512, False),
        ("Dense 4K     [4096 x 4096]", 4096, 4096, False),
        ("Cold-L2 128M [16384 x 4096]", 16384, 4096, True),
    ]:
        x = torch.randn(M, K, device=device, dtype=torch.bfloat16)
        gs = max(float(x.abs().max().item()) * 1.5 / (4.0 * 448.0), 1e-6)
        fns: dict[str, Callable[[], Any]] = {
            "fh_h16_nvfp4_4o6_mse_static": lambda x=x, gs=gs: fh.rmsnorm_hadamard_quant(
                x, hadamard_block_size=16, quant="nvfp4", group_size=16,
                scale_mode="four_over_six_mse", scale_layout="blackwell_swizzled_128x4", global_scale=gs,
            ),
            "fh_h16_nvfp4_4o6_mse_dyn_amax": lambda x=x: _fh_nvfp4_dyn(x, scale_mode="four_over_six_mse"),
            "fh_h16_nvfp4_rtn_static": lambda x=x, gs=gs: fh.rmsnorm_hadamard_quant(
                x, hadamard_block_size=16, quant="nvfp4", group_size=16,
                scale_mode="fp32_exact", scale_layout="blackwell_swizzled_128x4", global_scale=gs,
            ),
            "fh_h16_nvfp4_rtn_dyn_amax": lambda x=x: _fh_nvfp4_dyn(x, scale_mode="fp32_exact"),
        }

        for te_name in ("te_nvfp4_rht_rtn", "te_nvfp4_no_rht_4o6_mse", "te_nvfp4_no_rht_rtn", "te_nvfp4_rht_4o6_mse"):
            if te_name in te_q:
                qobj = te_q[te_name]
                try:
                    with torch.no_grad():
                        _ = qobj(x)
                    fns[te_name] = (lambda q=qobj, x=x: q(x))
                except Exception as e:
                    print(f"  [skip {te_name} on {label}]: {e}")

        if "_error" not in tao:
            NVFP4Tensor = tao["NVFP4Tensor"]
            pts = tao["per_tensor_amax_to_scale"](x.abs().max())
            for use_triton, suffix in [(True, "triton"), (False, "cuda")]:
                try:
                    _ = NVFP4Tensor.to_nvfp4(x, block_size=16, per_tensor_scale=pts, is_swizzled_scales=True, use_triton_kernel=use_triton)
                    fns[f"torchao_nvfp4_no_had_{suffix}"] = (
                        lambda ut=use_triton, x=x, pts=pts: NVFP4Tensor.to_nvfp4(
                            x, block_size=16, per_tensor_scale=pts, is_swizzled_scales=True, use_triton_kernel=ut
                        )
                    )
                    fns[f"unfused_h16_plus_torchao_{suffix}"] = (
                        lambda ut=use_triton, x=x, pts=pts: NVFP4Tensor.to_nvfp4(
                            fh.block_hadamard_transform(x, 16),
                            block_size=16, per_tensor_scale=pts, is_swizzled_scales=True, use_triton_kernel=ut,
                        )
                    )
                except Exception as e:
                    print(f"  [skip torchao_nvfp4_{suffix}]: {e}")

        if "_error" not in fi:
            fim = fi["mod"]
            gs_t = torch.full((1,), 1.0 / gs, device=device, dtype=torch.float32)
            # FlashInfer NVFP4 RTN (NO Hadamard) + Four-Over-Six MSE (NO Hadamard) + Unfused H16 + FlashInfer
            try:
                _ = fim.fp4_quantize(x, gs_t, sf_vec_size=16, is_sf_swizzled_layout=True)
                fns["flashinfer_nvfp4_rtn_no_had"] = (
                    lambda f=fim, x=x, g=gs_t: f.fp4_quantize(x, g, sf_vec_size=16, is_sf_swizzled_layout=True)
                )
                fns["unfused_h16_plus_flashinfer_rtn"] = (
                    lambda f=fim, x=x, g=gs_t: f.fp4_quantize(
                        fh.block_hadamard_transform(x, 16), g, sf_vec_size=16, is_sf_swizzled_layout=True
                    )
                )
            except Exception as e:
                print(f"  [skip flashinfer.fp4_quantize rtn]: {e}")
            if hasattr(fim, "NVFP44Over6Config"):
                try:
                    cfg46 = fim.NVFP44Over6Config(err_mode="MSE")
                    _ = fim.fp4_quantize(x, gs_t, sf_vec_size=16, is_sf_swizzled_layout=True, nvfp4_4over6=cfg46)
                    fns["flashinfer_nvfp4_4o6_mse_no_had"] = (
                        lambda f=fim, x=x, g=gs_t, c=cfg46: f.fp4_quantize(
                            x, g, sf_vec_size=16, is_sf_swizzled_layout=True, nvfp4_4over6=c
                        )
                    )
                    fns["unfused_h16_plus_flashinfer_4o6_mse"] = (
                        lambda f=fim, x=x, g=gs_t, c=cfg46: f.fp4_quantize(
                            fh.block_hadamard_transform(x, 16), g, sf_vec_size=16, is_sf_swizzled_layout=True, nvfp4_4over6=c
                        )
                    )
                except Exception as e:
                    print(f"  [skip flashinfer.fp4_quantize 4o6]: {e}")

        with torch.no_grad():
            timings = _interleaved_cuda_events(fns, warmup=15, iters=60 if not cold else 25, flush_l2=cold)

        fh_4o6 = timings["fh_h16_nvfp4_4o6_mse_static"]
        print(f"\n  {label} (cold_l2={cold}):")
        for k, v in timings.items():
            print(f"    {k:<38}: {v:8.2f} us  ({v/fh_4o6:5.2f}x vs fh_h16_4o6_static)")
        results["track_a_nvfp4_prefill"].append({"shape": label, "M": M, "K": K, "cold_l2": cold, "timings_us": timings})

    # ------------------------------------------------------------------
    # Track A-Decode: CUDA Graph Small-Batch Decode (M=1, 8, 32, K=2048)
    # ------------------------------------------------------------------
    print("\n=== Track A-Decode: NVFP4 + MXFP4 (CUDA Graph Decode, K=2048) ===")
    for M in (1, 8, 32):
        x = torch.randn(M, 2048, device=device, dtype=torch.bfloat16)
        gs = max(float(x.abs().max().item()) * 1.5 / (4.0 * 448.0), 1e-6)
        row: dict[str, Any] = {"M": M, "K": 2048, "timings_us": {}}
        with torch.no_grad():
            row["timings_us"]["fh_h16_nvfp4_4o6_mse"] = _bench_cuda_graph(
                lambda x=x, gs=gs: fh.rmsnorm_hadamard_quant(
                    x, hadamard_block_size=16, quant="nvfp4", group_size=16,
                    scale_mode="four_over_six_mse", scale_layout="blackwell_swizzled_128x4", global_scale=gs,
                )
            )
            row["timings_us"]["fh_h16_nvfp4_rtn"] = _bench_cuda_graph(
                lambda x=x, gs=gs: fh.rmsnorm_hadamard_quant(
                    x, hadamard_block_size=16, quant="nvfp4", group_size=16,
                    scale_mode="fp32_exact", scale_layout="blackwell_swizzled_128x4", global_scale=gs,
                )
            )
            row["timings_us"]["fh_h32_mxfp4"] = _bench_cuda_graph(
                lambda x=x: fh.rmsnorm_hadamard_quant(
                    x, hadamard_block_size=32, quant="mxfp4", group_size=32,
                    scale_mode="ocp_mx_v1_1", scale_layout="blackwell_swizzled_128x4",
                )
            )
            for te_name in ("te_nvfp4_rht_rtn", "te_nvfp4_no_rht_4o6_mse", "te_nvfp4_no_rht_rtn"):
                if te_name in te_q:
                    try:
                        row["timings_us"][te_name] = _bench_cuda_graph(lambda q=te_q[te_name], x=x: q(x))
                    except Exception as e:
                        row["timings_us"][te_name + "_err"] = str(e)[:120]
            if "_error" not in tao:
                try:
                    NVFP4Tensor = tao["NVFP4Tensor"]
                    pts = tao["per_tensor_amax_to_scale"](x.abs().max())
                    row["timings_us"]["torchao_nvfp4_no_had_triton"] = _bench_cuda_graph(
                        lambda x=x, pts=pts: NVFP4Tensor.to_nvfp4(
                            x, block_size=16, per_tensor_scale=pts, is_swizzled_scales=True, use_triton_kernel=True
                        )
                    )
                except Exception as e:
                    row["timings_us"]["torchao_err"] = str(e)[:120]
            if "_error" not in fi:
                fim = fi["mod"]
                gs_t = torch.full((1,), 1.0 / gs, device=device, dtype=torch.float32)
                try:
                    row["timings_us"]["flashinfer_nvfp4_rtn_no_had"] = _bench_cuda_graph(
                        lambda f=fim, x=x, g=gs_t: f.fp4_quantize(x, g, sf_vec_size=16, is_sf_swizzled_layout=True)
                    )
                except Exception as e:
                    row["timings_us"]["flashinfer_rtn_err"] = str(e)[:120]
                if hasattr(fim, "NVFP44Over6Config"):
                    try:
                        cfg46 = fim.NVFP44Over6Config(err_mode="MSE")
                        row["timings_us"]["flashinfer_nvfp4_4o6_mse_no_had"] = _bench_cuda_graph(
                            lambda f=fim, x=x, g=gs_t, c=cfg46: f.fp4_quantize(
                                x, g, sf_vec_size=16, is_sf_swizzled_layout=True, nvfp4_4over6=c
                            )
                        )
                    except Exception as e:
                        row["timings_us"]["flashinfer_4o6_err"] = str(e)[:120]
                if hasattr(fim, "mxfp4_quantize"):
                    try:
                        row["timings_us"]["flashinfer_mxfp4_no_had"] = _bench_cuda_graph(
                            lambda f=fim, x=x: f.mxfp4_quantize(x)
                        )
                    except Exception as e:
                        row["timings_us"]["flashinfer_mxfp4_err"] = str(e)[:120]
        fh_v = row["timings_us"]["fh_h16_nvfp4_4o6_mse"]
        print(f"  Decode CG M={M:2d} K=2048:", {k: f"{v}us ({v/fh_v:.2f}x)" if isinstance(v, (int, float)) else "ERR" for k, v in row["timings_us"].items()})
        results["track_a_nvfp4_decode_cg"].append(row)

    # ------------------------------------------------------------------
    # Track B: MXFP4 (H32 + 128x4 Swizzle) vs TorchAO MXTensor & FlashInfer
    # ------------------------------------------------------------------
    print("\n=== Track B: MXFP4 + Hadamard (Prefill, Interleaved CUDA Events) ===")
    for label, M, K, cold in [
        ("Qwen4 Hidden [4096 x 2048]", 4096, 2048, False),
        ("Dense 4K     [4096 x 4096]", 4096, 4096, False),
        ("Cold-L2 128M [16384 x 4096]", 16384, 4096, True),
    ]:
        x = torch.randn(M, K, device=device, dtype=torch.bfloat16)
        fns_mx: dict[str, Callable[[], Any]] = {
            "fh_h32_mxfp4_128x4": lambda x=x: fh.rmsnorm_hadamard_quant(
                x, hadamard_block_size=32, quant="mxfp4", group_size=32,
                scale_mode="ocp_mx_v1_1", scale_layout="blackwell_swizzled_128x4",
            ),
        }
        if "_error" not in tao:
            MXTensor = tao["MXTensor"]
            try:
                _ = MXTensor.to_mx(x, torch.float4_e2m1fn_x2, block_size=32, is_swizzled_scales=True)
                fns_mx["torchao_mxfp4_no_had"] = lambda x=x: MXTensor.to_mx(x, torch.float4_e2m1fn_x2, block_size=32, is_swizzled_scales=True)
                fns_mx["unfused_h32_plus_torchao_mxfp4"] = lambda x=x: MXTensor.to_mx(
                    fh.block_hadamard_transform(x, 32), torch.float4_e2m1fn_x2, block_size=32, is_swizzled_scales=True
                )
            except Exception as e:
                print(f"  [skip torchao mxfp4]: {e}")
        if "_error" not in fi and hasattr(fi["mod"], "mxfp4_quantize"):
            try:
                _ = fi["mod"].mxfp4_quantize(x)
                fns_mx["flashinfer_mxfp4_no_had"] = lambda x=x: fi["mod"].mxfp4_quantize(x)
                fns_mx["unfused_h32_plus_flashinfer_mxfp4"] = lambda x=x: fi["mod"].mxfp4_quantize(fh.block_hadamard_transform(x, 32))
            except Exception as e:
                print(f"  [skip flashinfer mxfp4]: {e}")

        with torch.no_grad():
            timings_mx = _interleaved_cuda_events(fns_mx, warmup=15, iters=60 if not cold else 25, flush_l2=cold)
        fh_mx = timings_mx["fh_h32_mxfp4_128x4"]
        print(f"  {label}:")
        for k, v in timings_mx.items():
            print(f"    {k:<38}: {v:8.2f} us  ({v/fh_mx:5.2f}x vs fh_h32_mxfp4)")
        results["track_b_mxfp4_prefill"].append({"shape": label, "M": M, "K": K, "cold_l2": cold, "timings_us": timings_mx})

    # ------------------------------------------------------------------
    # Track C: Fused LLM Producers vs torch.compile (Inductor/Triton 3.9) + Production Quantizers
    # ------------------------------------------------------------------
    print("\n=== Track C: Fused LLM Producers vs torch.compile(Triton 3.9) + Production Quantizers ===")
    # C1. MoE Gather + SwiGLU + Router + H16 -> NVFP4 4/6 (128x4)
    T = 512
    M_r = T * 8
    gate = torch.randn(T, 512, device=device, dtype=torch.bfloat16)
    up = torch.randn(T, 512, device=device, dtype=torch.bfloat16)
    idx = torch.randint(0, T, (M_r,), device=device, dtype=torch.int32)
    rw = torch.rand(M_r, device=device, dtype=torch.float32)
    gs = 0.01

    @torch.compile
    def compiled_moe_swiglu(g, u, i, r):
        gs_t = g.index_select(0, i)
        us_t = u.index_select(0, i)
        return (F.silu(gs_t.float()) * us_t.float() * r.unsqueeze(-1)).to(torch.bfloat16)

    fns_c1: dict[str, Callable[[], Any]] = {
        "fh_single_pass_moe_nvfp4_4o6": lambda: fh.moe_swiglu_hadamard_quant(
            gate, up, token_indices=idx, router_weights=rw,
            hadamard_block_size=16, quant="nvfp4", group_size=16,
            scale_mode="four_over_six_mse", scale_layout="blackwell_swizzled_128x4", global_scale=gs,
        ),
        "compiled_moe_plus_fh_nvfp4_4o6": lambda: fh.rmsnorm_hadamard_quant(
            compiled_moe_swiglu(gate, up, idx, rw), hadamard_block_size=16, quant="nvfp4", group_size=16,
            scale_mode="four_over_six_mse", scale_layout="blackwell_swizzled_128x4", global_scale=gs,
        ),
    }
    for te_name in ("te_nvfp4_rht_rtn", "te_nvfp4_no_rht_4o6_mse"):
        if te_name in te_q:
            try:
                with torch.no_grad():
                    _ = te_q[te_name](compiled_moe_swiglu(gate, up, idx, rw))
                fns_c1[f"compiled_moe_plus_{te_name}"] = lambda q=te_q[te_name]: q(compiled_moe_swiglu(gate, up, idx, rw))
            except Exception as e:
                print(f"  [skip C1 {te_name}]: {e}")
    if "_error" not in fi and hasattr(fi["mod"], "silu_and_mul_nvfp4_quantize"):
        try:
            fim = fi["mod"]
            gs_c1 = torch.full((1,), 1.0 / gs, device=device, dtype=torch.float32)
            cfg46 = fim.NVFP44Over6Config(err_mode="MSE")
            @torch.compile
            def compiled_gather_cat(g, u, i):
                return torch.cat((g.index_select(0, i), u.index_select(0, i)), dim=-1)
            gu_pre = compiled_gather_cat(gate, up, idx)
            _ = fim.silu_and_mul_nvfp4_quantize(gu_pre, gs_c1, sf_vec_size=16, is_sf_swizzled_layout=True, nvfp4_4over6=cfg46)
            fns_c1["flashinfer_silu_mul_4o6_no_gather_no_had"] = lambda f=fim, gu=gu_pre, g=gs_c1, c=cfg46: f.silu_and_mul_nvfp4_quantize(
                gu, g, sf_vec_size=16, is_sf_swizzled_layout=True, nvfp4_4over6=c
            )
            fns_c1["compiled_gather_plus_flashinfer_silu_mul_4o6_no_had"] = lambda f=fim, g=gs_c1, c=cfg46: f.silu_and_mul_nvfp4_quantize(
                compiled_gather_cat(gate, up, idx), g, sf_vec_size=16, is_sf_swizzled_layout=True, nvfp4_4over6=c
            )
        except Exception as e:
            print(f"  [skip C1 flashinfer silu_and_mul]: {e}")
    with torch.no_grad():
        t_c1 = _interleaved_cuda_events(fns_c1, warmup=15, iters=60)
    print("  C1 MoE Gather+SwiGLU+Router+H16->NVFP4 4/6 [512->4096 x 512]:", t_c1)
    results["track_c_fused_vs_compiled_triton"].append({"op": "MoE Gather+SwiGLU+Router+H16->NVFP4 4/6", "timings_us": t_c1})

    # C1b. MoE Gather + SwiGLU + Router + H32 -> MXFP4 (128x4)
    fns_c1b: dict[str, Callable[[], Any]] = {
        "fh_single_pass_moe_mxfp4": lambda: fh.moe_swiglu_hadamard_quant(
            gate, up, token_indices=idx, router_weights=rw,
            hadamard_block_size=32, quant="mxfp4", group_size=32,
            scale_mode="ocp_mx_v1_1", scale_layout="blackwell_swizzled_128x4",
        ),
        "compiled_moe_plus_fh_mxfp4": lambda: fh.rmsnorm_hadamard_quant(
            compiled_moe_swiglu(gate, up, idx, rw), hadamard_block_size=32, quant="mxfp4", group_size=32,
            scale_mode="ocp_mx_v1_1", scale_layout="blackwell_swizzled_128x4",
        ),
    }
    if "_error" not in tao:
        try:
            MXTensor = tao["MXTensor"]
            _ = MXTensor.to_mx(compiled_moe_swiglu(gate, up, idx, rw), torch.float4_e2m1fn_x2, block_size=32, is_swizzled_scales=True)
            fns_c1b["compiled_moe_plus_torchao_mxfp4_no_had"] = lambda: MXTensor.to_mx(
                compiled_moe_swiglu(gate, up, idx, rw), torch.float4_e2m1fn_x2, block_size=32, is_swizzled_scales=True
            )
        except Exception:
            pass
    with torch.no_grad():
        t_c1b = _interleaved_cuda_events(fns_c1b, warmup=15, iters=60)
    print("  C1b MoE Gather+SwiGLU+Router+H32->MXFP4 [512->4096 x 512]:", t_c1b)
    results["track_c_fused_vs_compiled_triton"].append({"op": "MoE Gather+SwiGLU+Router+H32->MXFP4", "timings_us": t_c1b})

    # C2. RoPE + H256 -> NVFP4 4/6 KV-Cache (128x4)
    k_t = torch.randn(1, 4096, 2, 256, device=device, dtype=torch.bfloat16)
    ang = torch.randn(1, 4096, 128, device=device, dtype=torch.float32)
    cos, sin = torch.cos(ang), torch.sin(ang)

    @torch.compile
    def compiled_rope(x, c, s):
        h = x.shape[-1] // 2
        x1, x2 = x[..., :h].float(), x[..., h:].float()
        c2, s2 = c.unsqueeze(2), s.unsqueeze(2)
        return torch.cat((x1 * c2 - x2 * s2, x2 * c2 + x1 * s2), dim=-1).to(x.dtype).reshape(-1, 256)

    fns_c2: dict[str, Callable[[], Any]] = {
        "fh_single_pass_rope_h256_nvfp4_4o6": lambda: fh.rope_hadamard_transform(
            k_t, cos, sin, interleaved=False, quant="nvfp4",
            scale_mode="four_over_six_mse", scale_layout="blackwell_swizzled_128x4", global_scale=gs,
        ),
        "compiled_rope_plus_fh_h16_nvfp4_4o6": lambda: fh.rmsnorm_hadamard_quant(
            compiled_rope(k_t, cos, sin), hadamard_block_size=16, quant="nvfp4", group_size=16,
            scale_mode="four_over_six_mse", scale_layout="blackwell_swizzled_128x4", global_scale=gs,
        ),
    }
    for te_name in ("te_nvfp4_rht_rtn", "te_nvfp4_no_rht_4o6_mse"):
        if te_name in te_q:
            try:
                with torch.no_grad():
                    _ = te_q[te_name](compiled_rope(k_t, cos, sin))
                fns_c2[f"compiled_rope_plus_{te_name}"] = lambda q=te_q[te_name]: q(compiled_rope(k_t, cos, sin))
            except Exception as e:
                print(f"  [skip C2 {te_name}]: {e}")
    with torch.no_grad():
        t_c2 = _interleaved_cuda_events(fns_c2, warmup=15, iters=60)
    print("  C2 RoPE+H256->NVFP4 4/6 KV-Cache [1,4096,2,256]:", t_c2)
    results["track_c_fused_vs_compiled_triton"].append({"op": "RoPE+H256->NVFP4 4/6 KV-Cache", "timings_us": t_c2})

    # C3. Residual + RMSNorm + H128 -> DeepGEMM FP8 (1x128) vs compiled Res+RMSNorm + TE Float8BlockQuantizer
    x_rn = torch.randn(4096, 2048, device=device, dtype=torch.bfloat16)
    res_rn = torch.randn(4096, 2048, device=device, dtype=torch.bfloat16)
    nw_rn = torch.ones(2048, device=device, dtype=torch.bfloat16)

    @torch.compile
    def compiled_res_rmsnorm(x, r, w):
        h = x + r
        return F.rms_norm(h, (w.shape[0],), w, 1e-6), h

    fns_c3: dict[str, Callable[[], Any]] = {
        "fh_single_pass_res_rmsnorm_h128_fp8": lambda: fh.rmsnorm_hadamard_fp8(
            x_rn, residual=res_rn, norm_weight=nw_rn, hadamard_block_size=128, group_size=128, eps=1e-6
        ),
        "compiled_res_rmsnorm_plus_fh_h128_fp8": lambda: (
            lambda out: fh.rmsnorm_hadamard_fp8(out[0], hadamard_block_size=128, group_size=128)
        )(compiled_res_rmsnorm(x_rn, res_rn, nw_rn)),
    }
    if "te_fp8_1x128" in te_q:
        try:
            q8 = te_q["te_fp8_1x128"]
            with torch.no_grad():
                _ = q8(compiled_res_rmsnorm(x_rn, res_rn, nw_rn)[0])
            fns_c3["compiled_res_rmsnorm_plus_te_fp8_no_had"] = lambda q=q8: q(compiled_res_rmsnorm(x_rn, res_rn, nw_rn)[0])
            fns_c3["compiled_res_rmsnorm_plus_h128_plus_te_fp8"] = lambda q=q8: q(
                fh.block_hadamard_transform(compiled_res_rmsnorm(x_rn, res_rn, nw_rn)[0], 128)
            )
        except Exception as e:
            print(f"  [skip C3 TE FP8]: {e}")
    with torch.no_grad():
        t_c3 = _interleaved_cuda_events(fns_c3, warmup=15, iters=60)
    print("  C3 Res+RMSNorm+H128->FP8 1x128 [4096 x 2048]:", t_c3)
    results["track_c_fused_vs_compiled_triton"].append({"op": "Res+RMSNorm+H128->FP8 1x128", "timings_us": t_c3})

    # ------------------------------------------------------------------
    # Track D: End-to-End Pre-Quantized Inference Linear (ALL weights pre-quantized!)
    # ------------------------------------------------------------------
    print("\n=== Track D: End-to-End Pre-Quantized Inference Linear (100% Fair: All Weights Pre-Quantized!) ===")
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

        fns_d: dict[str, Callable[[], Any]] = {"bf16_linear": lambda x=x, w=w: F.linear(x, w)}

        if has_mx:
            w_mx_t, sb_mx = quantize_weight_mxfp4_swizzled(w, hadamard_block_size=32)
            fns_d["fh_mxfp4_h32_linear"] = lambda x=x, wt=w_mx_t, sb=sb_mx: blackwell_mxfp4_linear(
                x, wt, sb, hadamard_block_size=32
            )

        if has_nv:
            w_nv_t, sb_nv, _ = quantize_weight_nvfp4_swizzled(
                w, hadamard_block_size=16, scale_mode="four_over_six_mse", global_scale=gb
            )
            fns_d["fh_nvfp4_h16_4o6_linear"] = lambda x=x, wt=w_nv_t, sb=sb_nv, ga=ga, gb=gb: blackwell_nvfp4_linear(
                x, wt, sb, global_scale_a=ga, global_scale_b=gb, hadamard_block_size=16, scale_mode="four_over_six_mse"
            )
            fns_d["fh_nvfp4_h16_rtn_linear"] = lambda x=x, wt=w_nv_t, sb=sb_nv, ga=ga, gb=gb: blackwell_nvfp4_linear(
                x, wt, sb, global_scale_a=ga, global_scale_b=gb, hadamard_block_size=16, scale_mode="fp32_exact"
            )
            fns_d["fh_nvfp4_h16_4o6_dyn_linear"] = lambda x=x, wt=w_nv_t, sb=sb_nv, gb=gb: blackwell_nvfp4_linear(
                x, wt, sb,
                global_scale_a=max(float(x.abs().max().item()) * 1.5 / (4.0 * 448.0), 1e-6),
                global_scale_b=gb, hadamard_block_size=16, scale_mode="four_over_six_mse",
            )
            if "_error" not in tao:
                try:
                    NVFP4Tensor = tao["NVFP4Tensor"]
                    pts_w = tao["per_tensor_amax_to_scale"](w.abs().max())
                    w_tao = NVFP4Tensor.to_nvfp4(w, block_size=16, per_tensor_scale=pts_w, is_swizzled_scales=True, use_triton_kernel=True)
                    pts_x = tao["per_tensor_amax_to_scale"](x.abs().max())
                    _ = F.linear(
                        NVFP4Tensor.to_nvfp4(x, block_size=16, per_tensor_scale=pts_x, is_swizzled_scales=True, use_triton_kernel=True),
                        w_tao,
                    )
                    fns_d["torchao_nvfp4_no_had_linear"] = lambda x=x, wt=w_tao, px=pts_x: F.linear(
                        NVFP4Tensor.to_nvfp4(x, block_size=16, per_tensor_scale=px, is_swizzled_scales=True, use_triton_kernel=True), wt
                    )
                except Exception as e:
                    print(f"  [skip torchao linear on {label}]: {e}")

        # NVIDIA TransformerEngine te.Linear with PRE-QUANTIZED NVFP4 weights (te.quantized_model_init)
        try:
            import transformer_engine.pytorch as te
            from transformer_engine.common.recipe import NVFP4BlockScaling

            te_recipes = [
                ("te_linear_nvfp4_rht_prequant", NVFP4BlockScaling(disable_rht=False)),
                ("te_linear_nvfp4_4o6_prequant", NVFP4BlockScaling(disable_rht=True, nvfp4_4over6="all", nvfp4_4over6_err_mode="MSE")),
                ("te_linear_nvfp4_rtn_prequant", NVFP4BlockScaling(disable_rht=True)),
            ]
            for rname, rec in te_recipes:
                try:
                    with te.quantized_model_init(enabled=True, recipe=rec):
                        te_lin = te.Linear(K, N, bias=False, params_dtype=torch.bfloat16).to(device).eval()
                    with torch.no_grad(), te.autocast(enabled=True, recipe=rec):
                        _ = te_lin(x)
                    fns_d[rname] = lambda m=te_lin, x=x, r=rec: _run_te_linear(m, x, r)
                except Exception as e:
                    print(f"  [skip {rname} on {label}]: {e}")
        except Exception as e:
            print(f"  [skip TE Linear suite on {label}]: {e}")

        with torch.no_grad():
            t_d = _interleaved_cuda_events(fns_d, warmup=15, iters=60)
        print(f"  {label}:")
        base_bf16 = t_d["bf16_linear"]
        for k, v in t_d.items():
            print(f"    {k:<32}: {v:8.2f} us  ({base_bf16/v:5.2f}x vs BF16)")
        results["track_d_end_to_end_scaled_mm"].append({"shape": label, "M": M, "K": K, "N": N, "timings_us": t_d})

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved rival benchmark JSON to {args.json_out}")


if __name__ == "__main__":
    main()
