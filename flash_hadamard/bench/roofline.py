#!/usr/bin/env python3
"""
Roofline and baseline benchmark for flash-hadamard.

Measures across four real workload regimes:
  1. Prefill / HBM-saturated (256 MiB): dims 128..65536 (fp16, bf16, fp32)
  2. L2-cliff deployment (2048 x N, in-place vs out-of-place)
  3. Small-batch LLM decode (rows = 1, 16, 64)
  4. Real LLM non-power-of-2 Kronecker (12288, 14336 [dao/quarot/ct224], 9728, 20480, 28672)
  5. Block-diagonal (16, 32, 64, 128) & Fused quantization (FP8, MXFP4, NVFP4, SwiGLU)

Reports effective GB/s, median latency (us), ratio to torch.clone roofline, and
optional speedup over Dao-AILab fast-hadamard-transform when installed.
"""

from __future__ import annotations

import argparse
import json
import math
from typing import Callable

import torch
import flash_hadamard as fhad


def make_l2_flush_buffer() -> tuple[torch.Tensor, int]:
    props = torch.cuda.get_device_properties(0)
    l2_bytes = int(getattr(props, "L2_cache_size", 64 * 1024 * 1024))
    flush_bytes = max(128 * 1024 * 1024, 2 * l2_bytes)
    return torch.empty(flush_bytes // 4, device="cuda", dtype=torch.int32), l2_bytes


def time_cuda_us(
    fn: Callable[[], object],
    warmup: int = 10,
    trials: int = 7,
    iters: int = 30,
    flush_buf: torch.Tensor | None = None,
) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(trials):
        if flush_buf is not None:
            flush_buf.zero_()
        torch.cuda.synchronize()
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end) * 1e3 / iters)
    samples.sort()
    return samples[len(samples) // 2]


def try_import_dao():
    try:
        import fast_hadamard_transform as dao
        return dao
    except Exception:
        return None


def bench_pow2(case_bytes: int = 256 * 1024 * 1024, flush_buf: torch.Tensor | None = None) -> list[dict]:
    dao = try_import_dao()
    rows_out = []
    dtypes = [("fp16", torch.float16), ("bf16", torch.bfloat16), ("fp32", torch.float32)]
    for dt_name, dt in dtypes:
        itemsize = torch.tensor([], dtype=dt).element_size()
        for dim in (128, 256, 512, 1024, 4096, 8192, 16384, 32768, 65536):
            rows = max(case_bytes // (dim * itemsize), 1)
            x = torch.randn(rows, dim, device="cuda", dtype=dt)
            scale = 1.0 / math.sqrt(dim)
            traffic = 2.0 * rows * dim * itemsize
            clone_us = time_cuda_us(lambda: torch.clone(x), flush_buf=flush_buf)
            try:
                fhad_us = time_cuda_us(lambda: fhad.hadamard_transform(x, scale=scale), flush_buf=flush_buf)
            except Exception as exc:
                rows_out.append({"id": f"{dt_name}_{dim}", "error": str(exc)[:120]})
                continue
            dao_us = None
            if dao is not None and dim <= 32768:
                dao_us = time_cuda_us(lambda: dao.hadamard_transform(x, scale=scale), flush_buf=flush_buf)
            entry = {
                "id": f"{dt_name}_{dim}",
                "regime": f"prefill_{case_bytes // (1024 * 1024)}m",
                "dtype": dt_name,
                "dim": dim,
                "rows": rows,
                "fhad_us": round(fhad_us, 2),
                "fhad_gbps": round(traffic / (fhad_us * 1e-6) / 1e9, 1),
                "clone_gbps": round(traffic / (clone_us * 1e-6) / 1e9, 1),
                "pct_roofline": round(100.0 * clone_us / fhad_us, 1),
                "dao_us": round(dao_us, 2) if dao_us else None,
                "vs_dao": round(dao_us / fhad_us, 3) if dao_us else None,
            }
            rows_out.append(entry)
            del x
            torch.cuda.empty_cache()
    return rows_out


def bench_decode_and_l2() -> list[dict]:
    dao = try_import_dao()
    out = []
    # L2-cliff in-place vs out-of-place (2048 x 8192 = 32 MiB in FP16/BF16, fits in 60 MB L2)
    for dt_name, dt in (("fp16", torch.float16), ("bf16", torch.bfloat16)):
        for in_place in (False, True):
            rows, dim = 2048, 8192
            x = torch.randn(rows, dim, device="cuda", dtype=dt)
            scale = 1.0 / math.sqrt(dim)
            traffic = 2.0 * rows * dim * 2
            us = time_cuda_us(lambda: fhad.hadamard_transform(x, scale=scale, in_place=in_place))
            dao_us = time_cuda_us(lambda: dao.hadamard_transform(x, scale=scale)) if dao else None
            out.append({
                "id": f"l2_{dt_name}_2048x8192_{'ip' if in_place else 'oop'}",
                "regime": "l2_cliff",
                "fhad_us": round(us, 2),
                "fhad_gbps": round(traffic / (us * 1e-6) / 1e9, 1),
                "vs_dao": round(dao_us / us, 3) if dao_us else None,
            })

    # Small-batch decode (rows = 1, 16, 64)
    for rows in (1, 16, 64):
        for dim in (4096, 16384, 32768):
            x = torch.randn(rows, dim, device="cuda", dtype=torch.bfloat16)
            scale = 1.0 / math.sqrt(dim)
            us = time_cuda_us(lambda: fhad.hadamard_transform(x, scale=scale), iters=80)
            dao_us = (
                time_cuda_us(lambda: dao.hadamard_transform(x, scale=scale), iters=80)
                if dao
                else None
            )
            out.append({
                "id": f"decode_bf16_b{rows}_d{dim}",
                "regime": "decode",
                "fhad_us": round(us, 2),
                "dao_us": round(dao_us, 2) if dao_us else None,
                "vs_dao": round(dao_us / us, 3) if dao_us else None,
            })
    return out


def bench_kron(case_bytes: int = 256 * 1024 * 1024, flush_buf: torch.Tensor | None = None) -> list[dict]:
    dao = try_import_dao()
    specs = [
        ("dao", 12, 12288, "fp16", "hadamard_transform_12N"),
        ("dao", 20, 20480, "fp16", "hadamard_transform_20N"),
        ("dao", 28, 14336, "fp16", "hadamard_transform_28N"),
        ("dao", 28, 14336, "bf16", "hadamard_transform_28N"),
        ("dao", 28, 28672, "bf16", "hadamard_transform_28N"),
        ("dao", 40, 40960, "fp16", "hadamard_transform_40N"),
        ("quarot", 28, 14336, "bf16", None),
        ("quarot", 36, 18432, "bf16", None),
        ("compressed_tensors", 76, 9728, "bf16", None),
        ("compressed_tensors", 224, 14336, "bf16", None),
    ]
    dt_map = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
    out = []
    for cat, q, dim, dt_name, dao_fn_name in specs:
        dt = dt_map[dt_name]
        rows = max(case_bytes // (dim * 2), 1)
        x = torch.randn(rows, dim, device="cuda", dtype=dt)
        scale = 1.0 / math.sqrt(dim)
        traffic = 2.0 * rows * dim * 2
        clone_us = time_cuda_us(lambda: torch.clone(x), flush_buf=flush_buf)
        try:
            fhad_us = time_cuda_us(
                lambda: fhad.hadamard_transform(x, scale=scale, catalog=cat, factor=q),
                flush_buf=flush_buf,
            )
        except Exception as exc:
            out.append({"id": f"{cat}_{q}_{dt_name}_{dim}", "error": str(exc)[:120]})
            continue
        dao_us = None
        if dao is not None and dao_fn_name is not None and hasattr(dao, dao_fn_name):
            dfn = getattr(dao, dao_fn_name)
            dao_us = time_cuda_us(lambda: dfn(x, scale=scale), flush_buf=flush_buf)
        out.append({
            "id": f"{cat}_{q}_{dt_name}_{dim}",
            "regime": "kron",
            "fhad_us": round(fhad_us, 2),
            "fhad_gbps": round(traffic / (fhad_us * 1e-6) / 1e9, 1),
            "pct_roofline": round(100.0 * clone_us / fhad_us, 1),
            "dao_us": round(dao_us, 2) if dao_us else None,
            "vs_dao": round(dao_us / fhad_us, 3) if dao_us else None,
        })
        del x
        torch.cuda.empty_cache()
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", dest="as_json", action="store_true")
    parser.add_argument("--ext-dir", default=None)
    parser.add_argument("--case-bytes", type=int, default=None, help="Prefill tensor size in bytes (auto: 512 MiB if L2>=112 MiB else 256 MiB)")
    args = parser.parse_args()
    if args.ext_dir:
        fhad.load_extension(args.ext_dir)

    flush_buf, l2_bytes = make_l2_flush_buffer()
    case_bytes = args.case_bytes if args.case_bytes is not None else (
        1024 * 1024 * 1024 if l2_bytes >= 180 * 1024 * 1024
        else (512 * 1024 * 1024 if l2_bytes >= 112 * 1024 * 1024 else 256 * 1024 * 1024)
    )

    results = {
        "device": torch.cuda.get_device_name(0),
        "active_backend": fhad.active_backend(),
        "compiled_archs": fhad.compiled_archs(),
        "l2_mib": round(l2_bytes / (1024 * 1024), 1),
        "case_bytes_mib": case_bytes // (1024 * 1024),
        "pow2": bench_pow2(case_bytes=case_bytes, flush_buf=flush_buf),
        "decode_l2": bench_decode_and_l2(),
        "kron": bench_kron(case_bytes=case_bytes, flush_buf=flush_buf),
    }
    if args.as_json:
        print(json.dumps(results, indent=2))
        return 0

    print(
        f"=== flash-hadamard Roofline Benchmark on {results['device']} "
        f"(backend={results['active_backend']}, L2={results['l2_mib']} MiB, "
        f"prefill={results['case_bytes_mib']} MiB) ==="
    )
    for section in ("pow2", "decode_l2", "kron"):
        print(f"\n--- {section} ---")
        for row in results[section]:
            print(" ", row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
