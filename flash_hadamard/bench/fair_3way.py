#!/usr/bin/env python3
"""
Benchmark and accuracy check of three GPU Hadamard transform libraries:
  1. flash-hadamard
  2. Meta HadaCore (faster_hadamard_transform)
  3. Dao-AILab fast-hadamard-transform

What the harness controls for:
  1. Native code: cuobjdump confirms that every loaded .so has code for the GPU.
  2. Out-of-place results compare all three libraries; in-place results compare
     flash-hadamard and HadaCore, the two that support it.
  3. Small-batch decode is measured in three modes:
       (a) public Python API under torch.no_grad(),
       (b) raw C++ binding,
       (c) CUDA Graph replay, which leaves only GPU kernel time.
  4. The cold tracks flush L2 (max(256 MiB, 3 * L2)) before every timed kernel call;
     the hot-L2 sweep is a separate, labelled track.
  5. Trials are interleaved across the libraries; p10, p50, p90 and IQR are reported,
     with clock, temperature and power from nvidia-smi.
  6. Accuracy against an FP64 reference (max_abs_err, RMSE, rel_l2) is checked before timing.
  7. Geometric means cover only the shapes that all compared libraries support.
  8. Every case where another library ties or wins is listed in the output.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

import torch
import flash_hadamard as fhad
from flash_hadamard._torch.custom_ops import _eager_extension


# ---------------------------------------------------------------------------
# Environment, Binary CUBIN Audit & Thermal Telemetry
# ---------------------------------------------------------------------------

def _run_cmd(cmd: list[str], timeout: int = 10) -> str:
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, timeout=timeout, text=True)
        return out.strip()
    except Exception:
        return ""


def inspect_binary_cubins(so_path: str | None, target_sm: str) -> dict[str, Any]:
    """Use cuobjdump to prove whether the loaded .so contains native SASS for target_sm."""
    if not so_path or not os.path.exists(so_path):
        return {"path": so_path, "elf_sms": [], "ptx_sms": [], "has_native_sm": False}
    elf_out = _run_cmd(["cuobjdump", "--list-elf", so_path], timeout=30)
    ptx_out = _run_cmd(["cuobjdump", "--list-ptx", so_path], timeout=30)
    elf_sms = sorted(set(re.findall(r"sm_\d+[a-z]?", elf_out)))
    ptx_sms = sorted(set(re.findall(r"sm_\d+[a-z]?", ptx_out)))
    # e.g. target_sm = "sm_90" matches "sm_90" or "sm_90a"
    base_sm = target_sm.rstrip("a")
    has_native = any(s == base_sm or s == f"{base_sm}a" for s in elf_sms)
    return {
        "path": so_path,
        "elf_sms": elf_sms,
        "ptx_sms": ptx_sms,
        "has_native_sm": has_native,
    }


def sample_gpu_telemetry(device_idx: int = 0) -> dict[str, Any]:
    raw = _run_cmd([
        "nvidia-smi",
        f"-i={device_idx}",
        "--query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw,clocks_throttle_reasons.active",
        "--format=csv,noheader,nounits",
    ])
    if not raw:
        return {}
    parts = [p.strip() for p in raw.splitlines()[0].split(",")]
    if len(parts) < 5:
        return {"raw": raw}

    def _f(v: str) -> float | str:
        try:
            return float(v)
        except ValueError:
            return v

    return {
        "sm_clock_mhz": _f(parts[0]),
        "mem_clock_mhz": _f(parts[1]),
        "temp_c": _f(parts[2]),
        "power_w": _f(parts[3]),
        "throttle_mask": parts[4],
    }


def try_import_competitors() -> tuple[Any, Any, Any]:
    hc = None
    dao = None
    dao_cuda = None
    try:
        import faster_hadamard_transform as _hc
        hc = _hc
    except Exception:
        pass
    try:
        import fast_hadamard_transform as _dao
        import fast_hadamard_transform.fast_hadamard_transform_interface as _dao_iface
        import fast_hadamard_transform_cuda as _dao_cuda
        dao = _dao
        dao_cuda = _dao_cuda
        # Expose Kronecker 12N/20N/28N/40N functions from upstream interface module
        for _fn_name in (
            "hadamard_transform_12N",
            "hadamard_transform_20N",
            "hadamard_transform_28N",
            "hadamard_transform_40N",
        ):
            if hasattr(_dao_iface, _fn_name) and not hasattr(dao, _fn_name):
                setattr(dao, _fn_name, getattr(_dao_iface, _fn_name))
    except Exception:
        pass
    return hc, dao, dao_cuda


# ---------------------------------------------------------------------------
# Statistical Helpers
# ---------------------------------------------------------------------------

def summarize_samples(samples_us: list[float]) -> dict[str, float]:
    s = sorted(samples_us)
    n = len(s)
    if n == 0:
        return {}

    def pct(p: float) -> float:
        idx = p * (n - 1)
        lo = int(math.floor(idx))
        hi = int(math.ceil(idx))
        if lo == hi:
            return s[lo]
        return s[lo] + (idx - lo) * (s[hi] - s[lo])

    p10 = pct(0.10)
    p25 = pct(0.25)
    p50 = pct(0.50)
    p75 = pct(0.75)
    p90 = pct(0.90)
    iqr = p75 - p25
    return {
        "p10_us": round(p10, 3),
        "p50_us": round(p50, 3),
        "p90_us": round(p90, 3),
        "min_us": round(s[0], 3),
        "max_us": round(s[-1], 3),
        "mean_us": round(sum(s) / n, 3),
        "iqr_us": round(iqr, 3),
        "iqr_pct": round(100.0 * iqr / p50, 2) if p50 > 0 else 0.0,
    }


def geomean(vals: list[float]) -> float | None:
    clean = [v for v in vals if v is not None and v > 0.0 and math.isfinite(v)]
    if not clean:
        return None
    return math.exp(sum(math.log(v) for v in clean) / len(clean))


# ---------------------------------------------------------------------------
# Exact FP64 Oracle (Sylvester FWHT)
# ---------------------------------------------------------------------------

def fwht_fp64_oracle(x: torch.Tensor) -> torch.Tensor:
    """Exact orthonormal float64 Sylvester Fast Walsh-Hadamard Transform."""
    y = x.to(torch.float64).contiguous()
    orig_shape = y.shape
    dim = orig_shape[-1]
    y = y.reshape(-1, dim)
    h = 1
    while h < dim:
        y = y.reshape(-1, dim // (2 * h), 2, h)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2)
        h *= 2
    return (y.reshape(orig_shape) * (1.0 / math.sqrt(dim)))


def kron_fp64_oracle(x: torch.Tensor, hq: torch.Tensor, scale: float) -> torch.Tensor:
    """Exact float64 Kronecker Hadamard transform (H_q ⊗ H_{2^r}) * scale."""
    q = int(hq.shape[0])
    inner = x.shape[-1] // q
    y = x.to(torch.float64).contiguous().reshape(-1, q, inner)
    h = 1
    while h < inner:
        y = y.reshape(-1, q, inner // (2 * h), 2, h)
        a = y[:, :, :, 0, :]
        b = y[:, :, :, 1, :]
        y = torch.stack((a + b, a - b), dim=3)
        h *= 2
    y = y.reshape(-1, q, inner)
    hq_f64 = hq.to(device=y.device, dtype=torch.float64)
    out = torch.einsum("mq,bqj->bmj", hq_f64, y) * float(scale)
    return out.reshape(x.shape)


def error_metrics(out: torch.Tensor, ref_f64: torch.Tensor) -> dict[str, float]:
    diff = out.to(torch.float64) - ref_f64
    max_abs = float(diff.abs().max().item())
    rmse = float(torch.sqrt(torch.mean(diff * diff)).item())
    ref_norm = float(torch.linalg.vector_norm(ref_f64).item())
    rel_l2 = float(torch.linalg.vector_norm(diff).item() / max(ref_norm, 1e-30))
    return {
        "max_abs_err": round(max_abs, 7),
        "rmse": round(rmse, 7),
        "rel_l2_err": round(rel_l2, 7),
    }


# ---------------------------------------------------------------------------
# Timing engines
# ---------------------------------------------------------------------------

def make_l2_flush_buffer() -> tuple[torch.Tensor, int]:
    props = torch.cuda.get_device_properties(0)
    l2_bytes = int(getattr(props, "L2_cache_size", 64 * 1024 * 1024))
    flush_bytes = max(256 * 1024 * 1024, 3 * l2_bytes)
    return torch.empty(flush_bytes // 4, device="cuda", dtype=torch.int32), l2_bytes


@torch.no_grad()
def bench_cold_l2_interleaved(
    fns: dict[str, Callable[[], Any]],
    flush_buf: torch.Tensor,
    warmup: int = 8,
    trials: int = 15,
) -> dict[str, dict[str, float]]:
    """
    Cold-L2 per-iteration timing:
      - Flushes L2 (>= 3x L2 size) BEFORE EVERY SINGLE timed kernel launch.
      - Brackets ONLY the single kernel launch with cudaEvents.
      - Round-robin interleaves library execution order across trials.
    """
    names = list(fns.keys())
    for k in names:
        fn = fns[k]
        for _ in range(warmup):
            fn()
    torch.cuda.synchronize()

    samples: dict[str, list[float]] = {k: [] for k in names}
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    for t in range(trials):
        shift = t % len(names)
        order = names[shift:] + names[:shift]
        for k in order:
            flush_buf.zero_()
            torch.cuda.synchronize()
            start.record()
            fns[k]()
            end.record()
            torch.cuda.synchronize()
            samples[k].append(start.elapsed_time(end) * 1e3)

    return {k: summarize_samples(samples[k]) for k in names}


@torch.no_grad()
def bench_hot_interleaved(
    fns: dict[str, Callable[[], Any]],
    warmup: int = 15,
    trials: int = 15,
    iters: int = 40,
) -> dict[str, dict[str, float]]:
    """Hot-L2 / eager dispatch interleaved timing."""
    names = list(fns.keys())
    for k in names:
        fn = fns[k]
        for _ in range(warmup):
            fn()
    torch.cuda.synchronize()

    samples: dict[str, list[float]] = {k: [] for k in names}
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    for t in range(trials):
        shift = t % len(names)
        order = names[shift:] + names[:shift]
        for k in order:
            fn = fns[k]
            # Prime L2 for this library right before timing window
            fn()
            fn()
            torch.cuda.synchronize()
            start.record()
            for _ in range(iters):
                fn()
            end.record()
            torch.cuda.synchronize()
            samples[k].append(start.elapsed_time(end) * 1e3 / iters)

    return {k: summarize_samples(samples[k]) for k in names}


@torch.no_grad()
def bench_cuda_graph_interleaved(
    fns: dict[str, Callable[[], Any]],
    replays_per_graph: int = 100,
    warmup_replays: int = 5,
    trials: int = 15,
) -> tuple[dict[str, dict[str, float]], dict[str, str]]:
    """
    Pure GPU kernel execution time via CUDA Graph replay (zero Python/C++ dispatch tax).
    Captures `replays_per_graph` consecutive launches per graph; returns (stats, errors).
    """
    graphs: dict[str, torch.cuda.CUDAGraph] = {}
    errors: dict[str, str] = {}

    for k, fn in fns.items():
        try:
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(5):
                    _ = fn()
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for _ in range(replays_per_graph):
                    _ = fn()
            torch.cuda.synchronize()
            for _ in range(warmup_replays):
                g.replay()
            torch.cuda.synchronize()
            graphs[k] = g
        except Exception as exc:
            torch.cuda.synchronize()
            errors[k] = str(exc).splitlines()[0][:200]

    names = list(graphs.keys())
    if not names:
        return {}, errors

    samples: dict[str, list[float]] = {k: [] for k in names}
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    for t in range(trials):
        shift = t % len(names)
        order = names[shift:] + names[:shift]
        for k in order:
            g = graphs[k]
            torch.cuda.synchronize()
            start.record()
            g.replay()
            end.record()
            torch.cuda.synchronize()
            samples[k].append(start.elapsed_time(end) * 1e3 / replays_per_graph)

    del graphs
    torch.cuda.empty_cache()
    return {k: summarize_samples(samples[k]) for k in names}, errors


# ---------------------------------------------------------------------------
# Track Implementations
# ---------------------------------------------------------------------------

POW2_DIMS = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768)
DECODE_BATCHES = (1, 4, 16, 64)
DECODE_DIMS = (1024, 4096, 8192, 16384, 32768)
HOT_L2_MIBS = (4, 8, 16, 32, 64)
FP32_DIMS = (128, 256, 512, 1024, 4096, 8192, 16384, 32768)


def _gbps(traffic_bytes: float, us: float | None) -> float | None:
    if us is None or us <= 0:
        return None
    return round(traffic_bytes / (us * 1e-6) / 1e9, 1)


def _ratio(other_us: float | None, fh_us: float | None) -> float | None:
    if other_us is None or fh_us is None or fh_us <= 0:
        return None
    return round(other_us / fh_us, 4)


def run_track6_accuracy(hc: Any, dao: Any) -> list[dict[str, Any]]:
    """Track 6: Pre-timing exact FP64 oracle numerical accuracy audit across all 3 libs."""
    rows_out = []
    torch.manual_seed(42)
    for dt_name, dt in (("fp16", torch.float16), ("bf16", torch.bfloat16)):
        for dim in POW2_DIMS:
            rows = max(16, min(64, 262144 // dim))
            x = torch.randn(rows, dim, device="cuda", dtype=dt)
            scale = 1.0 / math.sqrt(dim)
            ref = fwht_fp64_oracle(x)

            fh_out = fhad.hadamard_transform(x, scale=scale, in_place=False)
            x_ip = x.clone()
            fhad.hadamard_transform(x_ip, scale=scale, in_place=True)
            fh_ip_diff = float((fh_out - x_ip).abs().max().item())

            entry: dict[str, Any] = {
                "id": f"acc_{dt_name}_{dim}",
                "dtype": dt_name,
                "dim": dim,
                "rows": rows,
                "flash_hadamard": error_metrics(fh_out, ref),
                "flash_hadamard_oop_vs_ip_max_diff": round(fh_ip_diff, 8),
            }
            if hc is not None:
                hc_out = hc.hadamard_transform(x, False)
                x_hc_ip = x.clone()
                hc.hadamard_transform(x_hc_ip, True)
                entry["hadacore"] = error_metrics(hc_out, ref)
                entry["hadacore_oop_vs_ip_max_diff"] = round(float((hc_out - x_hc_ip).abs().max().item()), 8)
            if dao is not None:
                dao_out = dao.hadamard_transform(x, scale=scale)
                entry["dao"] = error_metrics(dao_out, ref)
            rows_out.append(entry)
            del x, ref, fh_out, x_ip
    torch.cuda.empty_cache()
    return rows_out


def run_track1_cold_oop(
    case_bytes: int,
    flush_buf: torch.Tensor,
    hc: Any,
    dao: Any,
    trials: int,
) -> list[dict[str, Any]]:
    """Track 1: Cold-L2 Prefill Out-of-Place (3-Way: FH vs HadaCore vs Dao + clone)."""
    out = []
    for dt_name, dt in (("fp16", torch.float16), ("bf16", torch.bfloat16)):
        itemsize = 2
        for dim in POW2_DIMS:
            rows = max(case_bytes // (dim * itemsize), 1)
            x = torch.randn(rows, dim, device="cuda", dtype=dt)
            scale = 1.0 / math.sqrt(dim)
            traffic = 2.0 * rows * dim * itemsize

            fns: dict[str, Callable[[], Any]] = {
                "clone": lambda: torch.clone(x),
                "flash_hadamard": lambda: fhad.hadamard_transform(x, scale=scale, in_place=False),
            }
            if hc is not None:
                fns["hadacore"] = lambda: hc.hadamard_transform(x, False)
            if dao is not None:
                fns["dao"] = lambda: dao.hadamard_transform(x, scale=scale)

            stats = bench_cold_l2_interleaved(fns, flush_buf, trials=trials)
            fh_p50 = stats["flash_hadamard"]["p50_us"]
            cl_p50 = stats["clone"]["p50_us"]
            hc_p50 = stats["hadacore"]["p50_us"] if "hadacore" in stats else None
            dao_p50 = stats["dao"]["p50_us"] if "dao" in stats else None

            out.append({
                "id": f"oop_{dt_name}_{dim}",
                "dtype": dt_name,
                "dim": dim,
                "rows": rows,
                "tensor_mib": round(rows * dim * itemsize / (1024 * 1024), 1),
                "stats": stats,
                "fh_gbps": _gbps(traffic, fh_p50),
                "hc_gbps": _gbps(traffic, hc_p50),
                "dao_gbps": _gbps(traffic, dao_p50),
                "clone_gbps": _gbps(traffic, cl_p50),
                "pct_clone": round(100.0 * cl_p50 / fh_p50, 1),
                "vs_hadacore": _ratio(hc_p50, fh_p50),
                "vs_dao": _ratio(dao_p50, fh_p50),
            })
            del x
            torch.cuda.empty_cache()
    return out


def run_track2_cold_inplace(
    case_bytes: int,
    flush_buf: torch.Tensor,
    hc: Any,
    trials: int,
) -> list[dict[str, Any]]:
    """Track 2: Cold-L2 Prefill In-Place (2-Way: FH(in_place=True) vs HadaCore(inplace=True))."""
    out = []
    for dt_name, dt in (("fp16", torch.float16), ("bf16", torch.bfloat16)):
        itemsize = 2
        for dim in POW2_DIMS:
            rows = max(case_bytes // (dim * itemsize), 1)
            # Separate buffers per library so in-place mutations are completely independent
            x_fh = torch.randn(rows, dim, device="cuda", dtype=dt)
            x_hc = x_fh.clone() if hc is not None else None
            scale = 1.0 / math.sqrt(dim)
            traffic = 2.0 * rows * dim * itemsize

            fns: dict[str, Callable[[], Any]] = {
                "flash_hadamard": lambda: fhad.hadamard_transform(x_fh, scale=scale, in_place=True),
            }
            if hc is not None and x_hc is not None:
                fns["hadacore"] = lambda: hc.hadamard_transform(x_hc, True)

            stats = bench_cold_l2_interleaved(fns, flush_buf, trials=trials)
            # Verify no NaN/Inf accumulated during repeated orthonormal in-place passes
            fh_finite = bool(torch.isfinite(x_fh).all().item())
            hc_finite = bool(torch.isfinite(x_hc).all().item()) if x_hc is not None else None

            fh_p50 = stats["flash_hadamard"]["p50_us"]
            hc_p50 = stats["hadacore"]["p50_us"] if "hadacore" in stats else None

            out.append({
                "id": f"ip_{dt_name}_{dim}",
                "dtype": dt_name,
                "dim": dim,
                "rows": rows,
                "tensor_mib": round(rows * dim * itemsize / (1024 * 1024), 1),
                "stats": stats,
                "fh_gbps": _gbps(traffic, fh_p50),
                "hc_gbps": _gbps(traffic, hc_p50),
                "vs_hadacore": _ratio(hc_p50, fh_p50),
                "fh_finite": fh_finite,
                "hc_finite": hc_finite,
            })
            del x_fh
            if x_hc is not None:
                del x_hc
            torch.cuda.empty_cache()
    return out


def run_track3_decode(
    hc: Any,
    dao: Any,
    dao_cuda: Any,
    trials: int,
) -> list[dict[str, Any]]:
    """
    Track 3: Small-batch LLM Decode (b=1, 4, 16, 64; dim=1024..32768) in 3 modes:
      (a) public_api_eager  (torch.no_grad())
      (b) raw_cpp_eager     (direct pybind11 C++ binding)
      (c) cuda_graph_pure   (100-op CUDA Graph replay -> pure GPU kernel time)
    """
    out = []
    fh_ext = _eager_extension()
    for dt_name, dt in (("bf16", torch.bfloat16), ("fp16", torch.float16)):
        for rows in DECODE_BATCHES:
            for dim in DECODE_DIMS:
                x = torch.randn(rows, dim, device="cuda", dtype=dt)
                scale = 1.0 / math.sqrt(dim)

                # (a) Public Python API
                fns_pub: dict[str, Callable[[], Any]] = {
                    "flash_hadamard": lambda: fhad.hadamard_transform(x, scale=scale, in_place=False),
                }
                if hc is not None:
                    fns_pub["hadacore"] = lambda: hc.hadamard_transform(x, False)
                if dao is not None:
                    fns_pub["dao"] = lambda: dao.hadamard_transform(x, scale=scale)
                st_pub = bench_hot_interleaved(fns_pub, trials=trials, iters=80)

                # (b) Raw C++ pybind11 binding
                fns_cpp: dict[str, Callable[[], Any]] = {
                    "flash_hadamard": lambda: fh_ext.hadamard_pow2(x, scale, False, False),
                }
                if hc is not None:
                    fns_cpp["hadacore"] = lambda: hc.hadamard_transform(x, False)
                if dao_cuda is not None:
                    fns_cpp["dao"] = lambda: dao_cuda.fast_hadamard_transform(x, scale)
                st_cpp = bench_hot_interleaved(fns_cpp, trials=trials, iters=80)

                # (c) CUDA Graph replay (100% pure GPU kernel time)
                st_graph, graph_errs = bench_cuda_graph_interleaved(
                    fns_cpp, replays_per_graph=100, trials=trials
                )

                def _pack(st: dict[str, dict[str, float]]) -> dict[str, Any]:
                    fh_p = st["flash_hadamard"]["p50_us"] if "flash_hadamard" in st else None
                    hc_p = st["hadacore"]["p50_us"] if "hadacore" in st else None
                    dao_p = st["dao"]["p50_us"] if "dao" in st else None
                    return {
                        "stats": st,
                        "vs_hadacore": _ratio(hc_p, fh_p),
                        "vs_dao": _ratio(dao_p, fh_p),
                    }

                out.append({
                    "id": f"decode_{dt_name}_b{rows}_d{dim}",
                    "dtype": dt_name,
                    "rows": rows,
                    "dim": dim,
                    "public_api_eager": _pack(st_pub),
                    "raw_cpp_eager": _pack(st_cpp),
                    "cuda_graph_pure": {**_pack(st_graph), "errors": graph_errs},
                })
                del x
    torch.cuda.empty_cache()
    return out


def run_track4_hot_l2(
    hc: Any,
    dao: Any,
    trials: int,
) -> list[dict[str, Any]]:
    """Track 4: Hot-L2 Working-Set Cliff Sweep (4..64 MiB), OOP (3-Way) & IP (2-Way)."""
    out = []
    for dt_name, dt in (("bf16", torch.bfloat16), ("fp16", torch.float16)):
        itemsize = 2
        for dim in (4096, 8192):
            for mib in HOT_L2_MIBS:
                rows = (mib * 1024 * 1024) // (dim * itemsize)
                x = torch.randn(rows, dim, device="cuda", dtype=dt)
                scale = 1.0 / math.sqrt(dim)
                traffic = 2.0 * rows * dim * itemsize

                # Out-of-Place (3-Way)
                fns_oop: dict[str, Callable[[], Any]] = {
                    "clone": lambda: torch.clone(x),
                    "flash_hadamard": lambda: fhad.hadamard_transform(x, scale=scale, in_place=False),
                }
                if hc is not None:
                    fns_oop["hadacore"] = lambda: hc.hadamard_transform(x, False)
                if dao is not None:
                    fns_oop["dao"] = lambda: dao.hadamard_transform(x, scale=scale)
                st_oop = bench_hot_interleaved(fns_oop, trials=trials, iters=30)

                # In-Place (2-Way)
                x_fh_ip = x.clone()
                x_hc_ip = x.clone() if hc is not None else None
                fns_ip: dict[str, Callable[[], Any]] = {
                    "flash_hadamard": lambda: fhad.hadamard_transform(x_fh_ip, scale=scale, in_place=True),
                }
                if hc is not None and x_hc_ip is not None:
                    fns_ip["hadacore"] = lambda: hc.hadamard_transform(x_hc_ip, True)
                st_ip = bench_hot_interleaved(fns_ip, trials=trials, iters=30)

                fh_oop = st_oop["flash_hadamard"]["p50_us"]
                hc_oop = st_oop["hadacore"]["p50_us"] if "hadacore" in st_oop else None
                dao_oop = st_oop["dao"]["p50_us"] if "dao" in st_oop else None
                cl_oop = st_oop["clone"]["p50_us"]

                fh_ip = st_ip["flash_hadamard"]["p50_us"]
                hc_ip = st_ip["hadacore"]["p50_us"] if "hadacore" in st_ip else None

                out.append({
                    "id": f"hotl2_{dt_name}_d{dim}_{mib}m",
                    "dtype": dt_name,
                    "dim": dim,
                    "rows": rows,
                    "tensor_mib": mib,
                    "oop": {
                        "stats": st_oop,
                        "fh_gbps": _gbps(traffic, fh_oop),
                        "hc_gbps": _gbps(traffic, hc_oop),
                        "dao_gbps": _gbps(traffic, dao_oop),
                        "clone_gbps": _gbps(traffic, cl_oop),
                        "vs_hadacore": _ratio(hc_oop, fh_oop),
                        "vs_dao": _ratio(dao_oop, fh_oop),
                    },
                    "in_place": {
                        "stats": st_ip,
                        "fh_gbps": _gbps(traffic, fh_ip),
                        "hc_gbps": _gbps(traffic, hc_ip),
                        "vs_hadacore": _ratio(hc_ip, fh_ip),
                    },
                })
                del x, x_fh_ip
                if x_hc_ip is not None:
                    del x_hc_ip
                torch.cuda.empty_cache()
    return out


def run_track5_fp32_and_kron(
    case_bytes: int,
    flush_buf: torch.Tensor,
    dao: Any,
    trials: int,
    allow_parity_fail: bool = False,
) -> dict[str, Any]:
    """
    Track 5: 2-Way (flash-hadamard vs Dao; HadaCore does not support FP32 or non-pow2):
      5a. FP32 Cold-L2 Prefill (128..32768)
      5b. Non-Pow2 Kronecker 12N/20N/28N/40N Cold-L2 Prefill + exact forward parity check
      5c. Objective autograd adjoint check: |<H x, dy> - <x, grad_x>| / |<H x, dy>|
    """
    fp32_rows = []
    for dim in FP32_DIMS:
        itemsize = 4
        rows = max(case_bytes // (dim * itemsize), 1)
        x = torch.randn(rows, dim, device="cuda", dtype=torch.float32)
        scale = 1.0 / math.sqrt(dim)
        traffic = 2.0 * rows * dim * itemsize

        # Parity check on first 16 rows vs FP64 oracle
        ref = fwht_fp64_oracle(x[:16])
        fh_err = error_metrics(fhad.hadamard_transform(x[:16], scale=scale), ref)
        dao_err = error_metrics(dao.hadamard_transform(x[:16], scale=scale), ref) if dao is not None else None

        fns: dict[str, Callable[[], Any]] = {
            "clone": lambda: torch.clone(x),
            "flash_hadamard": lambda: fhad.hadamard_transform(x, scale=scale, in_place=False),
        }
        if dao is not None:
            fns["dao"] = lambda: dao.hadamard_transform(x, scale=scale)
        stats = bench_cold_l2_interleaved(fns, flush_buf, trials=trials)

        fh_p50 = stats["flash_hadamard"]["p50_us"]
        cl_p50 = stats["clone"]["p50_us"]
        dao_p50 = stats["dao"]["p50_us"] if "dao" in stats else None

        fp32_rows.append({
            "id": f"fp32_{dim}",
            "dim": dim,
            "rows": rows,
            "stats": stats,
            "fh_gbps": _gbps(traffic, fh_p50),
            "dao_gbps": _gbps(traffic, dao_p50),
            "clone_gbps": _gbps(traffic, cl_p50),
            "pct_clone": round(100.0 * cl_p50 / fh_p50, 1),
            "vs_dao": _ratio(dao_p50, fh_p50),
            "fh_err": fh_err,
            "dao_err": dao_err,
        })
        del x, ref
        torch.cuda.empty_cache()

    kron_specs = [
        (12, 12288, "fp16", torch.float16, "hadamard_transform_12N"),
        (12, 12288, "bf16", torch.bfloat16, "hadamard_transform_12N"),
        (12, 12288, "fp32", torch.float32, "hadamard_transform_12N"),
        (20, 20480, "fp16", torch.float16, "hadamard_transform_20N"),
        (20, 20480, "bf16", torch.bfloat16, "hadamard_transform_20N"),
        (20, 20480, "fp32", torch.float32, "hadamard_transform_20N"),
        (28, 14336, "fp16", torch.float16, "hadamard_transform_28N"),
        (28, 14336, "bf16", torch.bfloat16, "hadamard_transform_28N"),
        (28, 28672, "fp16", torch.float16, "hadamard_transform_28N"),
        (28, 28672, "bf16", torch.bfloat16, "hadamard_transform_28N"),
        (40, 40960, "fp16", torch.float16, "hadamard_transform_40N"),
        (40, 40960, "bf16", torch.bfloat16, "hadamard_transform_40N"),
    ]
    kron_rows = []
    for q, dim, dt_name, dt, dao_fn_name in kron_specs:
        itemsize = torch.tensor([], dtype=dt).element_size()
        rows = max(case_bytes // (dim * itemsize), 1)
        x = torch.randn(rows, dim, device="cuda", dtype=dt)
        scale = 1.0 / math.sqrt(dim)
        traffic = 2.0 * rows * dim * itemsize
        dao_fn = getattr(dao, dao_fn_name, None) if dao is not None else None

        # Independent FP64 oracle check for both flash-hadamard(catalog="dao", factor=q) and Dao
        hq_ref = fhad.get_hadamard_matrix("dao", q, device=x.device, dtype=torch.float32)
        ref_f64 = kron_fp64_oracle(x[:16], hq_ref, scale)
        y_fh = fhad.hadamard_transform(x[:16], scale=scale, catalog="dao", factor=q)
        fh_err = error_metrics(y_fh, ref_f64)
        dao_err = None
        fwd_max_diff = None
        if dao_fn is not None:
            y_dao = dao_fn(x[:16], scale=scale)
            dao_err = error_metrics(y_dao, ref_f64)
            fwd_max_diff = round(float((y_fh.float() - y_dao.float()).abs().max().item()), 6)
            del y_dao
        del y_fh, ref_f64

        max_tol = {"fp32": 1e-3, "fp16": 5e-2, "bf16": 2.5e-1}[dt_name]
        fh_ok = fh_err["max_abs_err"] <= max_tol
        dao_ok = True if dao_err is None else (dao_err["max_abs_err"] <= max_tol)
        parity_ok = fh_ok and dao_ok and (fwd_max_diff is None or fwd_max_diff <= 2.0 * max_tol)
        if not parity_ok and not allow_parity_fail:
            raise RuntimeError(
                f"Kronecker correctness check failed for kron_{q}N_{dt_name}_{dim}: "
                f"fh_err={fh_err['max_abs_err']}, dao_err={dao_err['max_abs_err'] if dao_err else None}, "
                f"fh_vs_dao={fwd_max_diff} (tol={max_tol}). Re-run with --allow-parity-fail to log anyway."
            )

        fns = {
            "clone": lambda: torch.clone(x),
            "flash_hadamard": lambda: fhad.hadamard_transform(x, scale=scale, catalog="dao", factor=q),
        }
        if dao_fn is not None:
            fns["dao"] = lambda: dao_fn(x, scale=scale)
        stats = bench_cold_l2_interleaved(fns, flush_buf, trials=trials)

        fh_p50 = stats["flash_hadamard"]["p50_us"]
        cl_p50 = stats["clone"]["p50_us"]
        dao_p50 = stats["dao"]["p50_us"] if "dao" in stats else None

        kron_rows.append({
            "id": f"kron_{q}N_{dt_name}_{dim}",
            "factor": q,
            "dim": dim,
            "dtype": dt_name,
            "rows": rows,
            "stats": stats,
            "fh_gbps": _gbps(traffic, fh_p50),
            "dao_gbps": _gbps(traffic, dao_p50),
            "clone_gbps": _gbps(traffic, cl_p50),
            "pct_clone": round(100.0 * cl_p50 / fh_p50, 1),
            "vs_dao": _ratio(dao_p50, fh_p50),
            "fh_err": fh_err,
            "dao_err": dao_err,
            "fwd_max_diff_fh_vs_dao": fwd_max_diff,
            "parity_ok": parity_ok,
        })
        del x
        torch.cuda.empty_cache()

    # 5c. Objective Autograd Adjoint Audit: |<H(x), dy> - <x, grad_x>| / |<H(x), dy>|
    adjoint_rows = []
    torch.manual_seed(123)
    for q, dao_fn_name in (
        (12, "hadamard_transform_12N"),
        (20, "hadamard_transform_20N"),
        (28, "hadamard_transform_28N"),
        (40, "hadamard_transform_40N"),
    ):
        dim = q * 64
        scale = 1.0 / math.sqrt(dim)
        x0 = torch.randn(16, dim, device="cuda", dtype=torch.float32)
        dy = torch.randn(16, dim, device="cuda", dtype=torch.float32)

        def _adjoint_err(call_fn: Callable[[torch.Tensor], torch.Tensor]) -> float:
            x_req = x0.clone().detach().requires_grad_(True)
            y = call_fn(x_req)
            lhs = float((y.double() * dy.double()).sum().item())
            (y * dy).sum().backward()
            rhs = float((x_req.grad.double() * x0.double()).sum().item())
            return abs(lhs - rhs) / max(abs(lhs), 1e-12)

        fh_adj = _adjoint_err(lambda t: fhad.hadamard_transform(t, scale=scale, catalog="dao", factor=q))
        dao_fn = getattr(dao, dao_fn_name, None) if dao is not None else None
        dao_adj = _adjoint_err(lambda t: dao_fn(t, scale=scale)) if dao_fn is not None else None

        adjoint_rows.append({
            "factor": q,
            "dim": dim,
            "matrix_is_symmetric": bool(fhad.is_symmetric("dao", q)),
            "fh_rel_adjoint_err": round(fh_adj, 8),
            "dao_rel_adjoint_err": round(dao_adj, 8) if dao_adj is not None else None,
        })

    return {
        "fp32": fp32_rows,
        "kronecker": kron_rows,
        "adjoint_audit": adjoint_rows,
    }


# ---------------------------------------------------------------------------
# Strict Overlap Summary & Competitor-Wins/Ties Disclosure
# ---------------------------------------------------------------------------

def build_summary(results: dict[str, Any]) -> dict[str, Any]:
    t1 = results["track1_cold_oop"]
    t2 = results["track2_cold_inplace"]
    t3 = results["track3_decode"]
    t4 = results["track4_hot_l2"]
    t5 = results["track5_fp32_kron"]

    def _agg(ratios: list[float | None]) -> dict[str, Any]:
        clean = [r for r in ratios if r is not None]
        if not clean:
            return {"count": 0}
        clean_s = sorted(clean)
        return {
            "count": len(clean),
            "geomean": round(geomean(clean), 4),
            "min": round(clean_s[0], 4),
            "median": round(clean_s[len(clean_s) // 2], 4),
            "max": round(clean_s[-1], 4),
        }

    competitor_wins_or_ties: list[dict[str, Any]] = []

    def _check_honest(track: str, case_id: str, vs_hc: float | None, vs_dao: float | None) -> None:
        if vs_hc is not None and vs_hc <= 1.02:
            competitor_wins_or_ties.append({
                "track": track,
                "id": case_id,
                "competitor": "hadacore",
                "fh_speedup": vs_hc,
                "verdict": "hadacore_faster" if vs_hc < 0.98 else "tie_within_2pct",
            })
        if vs_dao is not None and vs_dao <= 1.02:
            competitor_wins_or_ties.append({
                "track": track,
                "id": case_id,
                "competitor": "dao",
                "fh_speedup": vs_dao,
                "verdict": "dao_faster" if vs_dao < 0.98 else "tie_within_2pct",
            })

    for r in t1:
        _check_honest("track1_cold_oop", r["id"], r.get("vs_hadacore"), r.get("vs_dao"))
    for r in t2:
        _check_honest("track2_cold_inplace", r["id"], r.get("vs_hadacore"), None)
    for r in t3:
        for mode in ("public_api_eager", "raw_cpp_eager", "cuda_graph_pure"):
            _check_honest(
                f"track3_decode/{mode}",
                r["id"],
                r[mode].get("vs_hadacore"),
                r[mode].get("vs_dao"),
            )
    for r in t4:
        _check_honest("track4_hot_l2/oop", r["id"], r["oop"].get("vs_hadacore"), r["oop"].get("vs_dao"))
        _check_honest("track4_hot_l2/in_place", r["id"], r["in_place"].get("vs_hadacore"), None)
    for r in t5["fp32"]:
        _check_honest("track5_fp32", r["id"], None, r.get("vs_dao"))
    for r in t5["kronecker"]:
        _check_honest("track5_kronecker", r["id"], None, r.get("vs_dao"))

    return {
        "track1_cold_oop_all": {
            "vs_hadacore": _agg([r.get("vs_hadacore") for r in t1]),
            "vs_dao": _agg([r.get("vs_dao") for r in t1]),
        },
        "track1_cold_oop_dim_ge_512": {
            "vs_hadacore": _agg([r.get("vs_hadacore") for r in t1 if r["dim"] >= 512]),
            "vs_dao": _agg([r.get("vs_dao") for r in t1 if r["dim"] >= 512]),
        },
        "track1_cold_oop_dim_le_256": {
            "vs_hadacore": _agg([r.get("vs_hadacore") for r in t1 if r["dim"] <= 256]),
            "vs_dao": _agg([r.get("vs_dao") for r in t1 if r["dim"] <= 256]),
        },
        "track2_cold_inplace_all": {
            "vs_hadacore": _agg([r.get("vs_hadacore") for r in t2]),
        },
        "track2_cold_inplace_dim_ge_512": {
            "vs_hadacore": _agg([r.get("vs_hadacore") for r in t2 if r["dim"] >= 512]),
        },
        "track3_decode": {
            mode: {
                "vs_hadacore": _agg([r[mode].get("vs_hadacore") for r in t3]),
                "vs_dao": _agg([r[mode].get("vs_dao") for r in t3]),
            }
            for mode in ("public_api_eager", "raw_cpp_eager", "cuda_graph_pure")
        },
        "track4_hot_l2": {
            "oop_vs_hadacore": _agg([r["oop"].get("vs_hadacore") for r in t4]),
            "oop_vs_dao": _agg([r["oop"].get("vs_dao") for r in t4]),
            "ip_vs_hadacore": _agg([r["in_place"].get("vs_hadacore") for r in t4]),
        },
        "track5_fp32_vs_dao": _agg([r.get("vs_dao") for r in t5["fp32"]]),
        "track5_kronecker_vs_dao": _agg([r.get("vs_dao") for r in t5["kronecker"]]),
        "track5_kronecker_bf16_vs_dao": _agg([r.get("vs_dao") for r in t5["kronecker"] if r.get("dtype") == "bf16"]),
        "track5_kronecker_fp16_vs_dao": _agg([r.get("vs_dao") for r in t5["kronecker"] if r.get("dtype") == "fp16"]),
        "track5_kronecker_fp32_vs_dao": _agg([r.get("vs_dao") for r in t5["kronecker"] if r.get("dtype") == "fp32"]),
        "competitor_wins_or_ties_count": len(competitor_wins_or_ties),
        "competitor_wins_or_ties": competitor_wins_or_ties,
    }


def print_human_report(results: dict[str, Any]) -> None:
    meta = results["meta"]
    summ = results["summary"]
    print("=" * 92)
    print(
        f"FAIR 3-WAY HADAMARD BENCHMARK | {meta['gpu_name']} (sm_{meta['cc_str']}, "
        f"{meta['sm_count']} SMs, L2={meta['l2_mib']} MiB, {meta['cpu_arch']})"
    )
    print(
        f"PyTorch {meta['torch_version']} | CUDA {meta['cuda_version']} | "
        f"Prefill={meta['case_bytes_mib']} MiB | L2-Flush={meta['flush_bytes_mib']} MiB/iter"
    )
    print("Native CUBIN Audit (cuobjdump):")
    for lib_name, info in meta["binary_audit"].items():
        print(
            f"  - {lib_name:16s}: has_native_sm={info['has_native_sm']} | "
            f"ELFs={info['elf_sms']}"
        )
    print("=" * 92)

    print("\n--- Track 1: Cold-L2 Prefill Out-of-Place (3-Way, GB/s & speedup) ---")
    print(f"{'Case':14s} {'Clone':>8s} {'FH':>8s} {'HC':>8s} {'Dao':>8s} {'FH/HC':>8s} {'FH/Dao':>8s} {'IQR%':>6s}")
    for r in results["track1_cold_oop"]:
        hc_g = f"{r['hc_gbps']:.1f}" if r["hc_gbps"] is not None else "n/a"
        dao_g = f"{r['dao_gbps']:.1f}" if r["dao_gbps"] is not None else "n/a"
        vhc = f"{r['vs_hadacore']:.3f}x" if r["vs_hadacore"] is not None else "n/a"
        vdao = f"{r['vs_dao']:.3f}x" if r["vs_dao"] is not None else "n/a"
        iqr = r["stats"]["flash_hadamard"]["iqr_pct"]
        print(
            f"{r['id']:14s} {r['clone_gbps']:8.1f} {r['fh_gbps']:8.1f} {hc_g:>8s} {dao_g:>8s} "
            f"{vhc:>8s} {vdao:>8s} {iqr:5.2f}%"
        )

    print("\n--- Track 2: Cold-L2 Prefill In-Place (2-Way: FH vs HadaCore) ---")
    print(f"{'Case':14s} {'FH GB/s':>9s} {'HC GB/s':>9s} {'FH/HC':>8s} {'FH IQR%':>8s}")
    for r in results["track2_cold_inplace"]:
        hc_g = f"{r['hc_gbps']:.1f}" if r["hc_gbps"] is not None else "n/a"
        vhc = f"{r['vs_hadacore']:.3f}x" if r["vs_hadacore"] is not None else "n/a"
        iqr = r["stats"]["flash_hadamard"]["iqr_pct"]
        print(f"{r['id']:14s} {r['fh_gbps']:9.1f} {hc_g:>9s} {vhc:>8s} {iqr:7.2f}%")

    print("\n--- Track 3: Decode Summary (Geomean across b=1,4,16,64 x dim=1K..32K) ---")
    for mode, m_agg in summ["track3_decode"].items():
        print(f"  {mode:18s}: vs_HC={m_agg['vs_hadacore']} | vs_Dao={m_agg['vs_dao']}")

    print("\n--- Track 5: FP32 & Kronecker Summary (2-Way: FH vs Dao) ---")
    print(f"  FP32 (128..32K) : {summ['track5_fp32_vs_dao']}")
    print(f"  Kronecker 12-40N: {summ['track5_kronecker_vs_dao']}")
    print("  Adjoint Autograd Audit (|<H x, dy> - <x, grad_x>| / |<H x, dy>|):")
    for a in results["track5_fp32_kron"]["adjoint_audit"]:
        print(
            f"    {a['factor']}N (sym={str(a['matrix_is_symmetric']):5s}): "
            f"FH={a['fh_rel_adjoint_err']:.2e} | Dao={a['dao_rel_adjoint_err']}"
        )

    print("\n--- Track 6: FP64 Accuracy Audit (Max Abs Error at dim=4096 & dim=32768) ---")
    for r in results["track6_accuracy"]:
        if r["dim"] in (256, 4096, 32768):
            fh_m = r["flash_hadamard"]["max_abs_err"]
            hc_m = r.get("hadacore", {}).get("max_abs_err", "n/a")
            dao_m = r.get("dao", {}).get("max_abs_err", "n/a")
            print(f"  {r['id']:16s}: FH={fh_m:.6f} | HC={hc_m} | Dao={dao_m}")

    print("\n--- Strict Overlap-Only Geomean Headline ---")
    print(f"  Track 1 OOP (all 16..32K)   : vs_HC={summ['track1_cold_oop_all']['vs_hadacore']} | vs_Dao={summ['track1_cold_oop_all']['vs_dao']}")
    print(f"  Track 1 OOP (dim 512..32K)  : vs_HC={summ['track1_cold_oop_dim_ge_512']['vs_hadacore']} | vs_Dao={summ['track1_cold_oop_dim_ge_512']['vs_dao']}")
    print(f"  Track 2 In-Place (16..32K)  : vs_HC={summ['track2_cold_inplace_all']['vs_hadacore']}")
    print(f"  Track 4 Hot-L2 (4..64 MiB)  : OOP vs_HC={summ['track4_hot_l2']['oop_vs_hadacore']} | OOP vs_Dao={summ['track4_hot_l2']['oop_vs_dao']} | IP vs_HC={summ['track4_hot_l2']['ip_vs_hadacore']}")

    print(f"\n--- Full Honesty Disclosure: Competitor Wins or Ties (<= 1.02x): {summ['competitor_wins_or_ties_count']} cases ---")
    for item in summ["competitor_wins_or_ties"]:
        print(f"  [{item['verdict']:16s}] {item['track']:32s} {item['id']:22s} vs {item['competitor']:8s} = {item['fh_speedup']:.4f}x")


def main() -> int:
    parser = argparse.ArgumentParser(description="Three-way Hadamard transform benchmark")
    parser.add_argument("--json-out", type=str, default=None, help="Path to save full JSON results")
    parser.add_argument("--trials", type=int, default=15, help="Interleaved trials per shape (default: 15)")
    parser.add_argument("--case-bytes", type=int, default=None, help="Prefill tensor bytes (auto: 256 MiB, or 512 MiB if L2>=112 MiB)")
    parser.add_argument("--require-all-libs", action="store_true", help="Fail if HadaCore or Dao is not installed")
    parser.add_argument(
        "--allow-parity-fail",
        action="store_true",
        help="Record parity_ok=False instead of raising when Kronecker FP64 oracle check fails",
    )
    args = parser.parse_args()

    hc, dao, dao_cuda = try_import_competitors()
    if args.require_all_libs and (hc is None or dao is None or dao_cuda is None):
        raise SystemExit(
            f"Missing competitor library: hadacore={hc is not None}, dao={dao is not None}, dao_cuda={dao_cuda is not None}"
        )

    props = torch.cuda.get_device_properties(0)
    cc_major, cc_minor = torch.cuda.get_device_capability(0)
    cc_str = f"{cc_major}{cc_minor}"
    target_sm = f"sm_{cc_str}"

    flush_buf, l2_bytes = make_l2_flush_buffer()
    case_bytes = args.case_bytes if args.case_bytes is not None else (
        512 * 1024 * 1024 if l2_bytes >= 112 * 1024 * 1024 else 256 * 1024 * 1024
    )

    fh_ext = _eager_extension()
    binary_audit = {
        "flash_hadamard": inspect_binary_cubins(getattr(fh_ext, "__file__", None), target_sm),
        "hadacore": inspect_binary_cubins(getattr(hc, "__file__", None), target_sm) if hc else {"installed": False},
        "dao": inspect_binary_cubins(getattr(dao_cuda, "__file__", None), target_sm) if dao_cuda else {"installed": False},
    }

    t0 = time.time()
    telemetry: dict[str, Any] = {"start": sample_gpu_telemetry()}

    print("[1/6] Running Track 6: FP64 Numerical Accuracy Audit...", flush=True)
    t6 = run_track6_accuracy(hc, dao)
    telemetry["after_track6"] = sample_gpu_telemetry()

    print("[2/6] Running Track 1: Cold-L2 Prefill Out-of-Place (3-Way)...", flush=True)
    t1 = run_track1_cold_oop(case_bytes, flush_buf, hc, dao, trials=args.trials)
    telemetry["after_track1"] = sample_gpu_telemetry()

    print("[3/6] Running Track 2: Cold-L2 Prefill In-Place (2-Way: FH vs HC)...", flush=True)
    t2 = run_track2_cold_inplace(case_bytes, flush_buf, hc, trials=args.trials)
    telemetry["after_track2"] = sample_gpu_telemetry()

    print("[4/6] Running Track 3: Small-Batch Decode (Public / Raw C++ / CUDA Graph)...", flush=True)
    t3 = run_track3_decode(hc, dao, dao_cuda, trials=args.trials)
    telemetry["after_track3"] = sample_gpu_telemetry()

    print("[5/6] Running Track 4: Hot-L2 Cliff Sweep (4..64 MiB, OOP & In-Place)...", flush=True)
    t4 = run_track4_hot_l2(hc, dao, trials=args.trials)
    telemetry["after_track4"] = sample_gpu_telemetry()

    print("[6/6] Running Track 5: FP32 & Non-Pow2 Kronecker + Adjoint Audit (2-Way: FH vs Dao)...", flush=True)
    t5 = run_track5_fp32_and_kron(
        case_bytes, flush_buf, dao, trials=args.trials, allow_parity_fail=args.allow_parity_fail
    )
    telemetry["end"] = sample_gpu_telemetry()

    results: dict[str, Any] = {
        "meta": {
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "elapsed_sec": round(time.time() - t0, 1),
            "gpu_name": props.name,
            "cc_str": cc_str,
            "sm_count": int(props.multi_processor_count),
            "l2_mib": round(l2_bytes / (1024 * 1024), 1),
            "total_mem_gib": round(props.total_memory / (1024 ** 3), 1),
            "cpu_arch": platform.machine(),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "nvcc_version": _run_cmd(["nvcc", "--version"]).splitlines()[-1] if _run_cmd(["nvcc", "--version"]) else "",
            "driver_version": _run_cmd(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]),
            "flash_hadamard_version": fhad.__version__,
            "flash_hadamard_backend": fhad.active_backend(),
            "dao_version": getattr(dao, "__version__", None) if dao else None,
            "case_bytes_mib": case_bytes // (1024 * 1024),
            "flush_bytes_mib": (flush_buf.numel() * 4) // (1024 * 1024),
            "trials": args.trials,
            "binary_audit": binary_audit,
            "telemetry": telemetry,
        },
        "track6_accuracy": t6,
        "track1_cold_oop": t1,
        "track2_cold_inplace": t2,
        "track3_decode": t3,
        "track4_hot_l2": t4,
        "track5_fp32_kron": t5,
    }
    results["summary"] = build_summary(results)

    print_human_report(results)

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report -> {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
