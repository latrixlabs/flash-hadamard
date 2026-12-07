#!/usr/bin/env python3
"""
Automated Nsight Compute (ncu) microarchitecture audit for flash-hadamard kernels.

Collects DRAM SOL%, SM SOL%, warp occupancy, register/SMEM usage, and top warp
stall metrics for any of the 7 flash-hadamard operators.
"""

from __future__ import annotations

import argparse
import csv
import io
import subprocess
import sys

METRICS = [
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "launch__registers_per_thread",
    "launch__shared_mem_per_block_dynamic",
    "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_barrier_per_warp_active.pct",
    "smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum",
]

OP_CHOICES = [
    "hadamard",
    "pow2_64k",
    "rmsnorm_fp8",
    "mxfp4",
    "nvfp4_4o6",
    "fused_fp8",
    "rope_bf16",
    "rope_fp8",
    "rope_mxfp4",
    "moe_fp8",
    "moe_mxfp4",
]


def _build_snippet(args: argparse.Namespace) -> str:
    if args.op == "hadamard":
        setup = f"x = torch.randn({args.rows}, {args.dim}, device='cuda', dtype=dt); scale = 1.0 / math.sqrt({args.dim})"
        expr = f"fhad.hadamard_transform(x, scale=scale, catalog={args.catalog!r}, factor={args.factor!r})"
    elif args.op == "pow2_64k":
        setup = f"x = torch.randn({args.rows}, 65536, device='cuda', dtype=dt); scale = 1.0 / math.sqrt(65536)"
        expr = "fhad.hadamard_transform(x, scale=scale)"
    elif args.op == "rmsnorm_fp8":
        setup = f"x = torch.randn({args.rows}, {args.dim}, device='cuda', dtype=dt); res = torch.randn_like(x); w = torch.ones({args.dim}, device='cuda', dtype=dt)"
        expr = "fhad.rmsnorm_hadamard_fp8(x, residual=res, norm_weight=w, hadamard_block_size=128, scale_mode='fp32_exact', scale_layout='deepgemm_mn_major')"
    elif args.op == "mxfp4":
        setup = f"x = torch.randn({args.rows}, {args.dim}, device='cuda', dtype=dt)"
        expr = "fhad.rmsnorm_hadamard_quant(x, hadamard_block_size=32, quant='mxfp4', scale_mode='ocp_mx_v1_1', scale_layout='blackwell_swizzled_128x4')"
    elif args.op == "nvfp4_4o6":
        setup = f"x = torch.randn({args.rows}, {args.dim}, device='cuda', dtype=dt)"
        expr = "fhad.rmsnorm_hadamard_quant(x, hadamard_block_size=16, quant='nvfp4', scale_mode='four_over_six_mae', scale_layout='blackwell_swizzled_128x4', global_scale=0.25)"
    elif args.op == "fused_fp8":
        setup = f"x = torch.randn({args.rows}, {args.dim}, device='cuda', dtype=dt)"
        expr = "fhad.fused_hadamard_transform(x, quant='fp8_e4m3', group_size=128)"
    elif args.op in ("rope_bf16", "rope_fp8", "rope_mxfp4"):
        setup = f"x = torch.randn({args.rows}, 32, 128, device='cuda', dtype=dt); ang = torch.randn({args.rows}, 64, device='cuda', dtype=torch.float32); c, s = torch.cos(ang), torch.sin(ang)"
        if args.op == "rope_bf16":
            expr = "fhad.rope_hadamard_transform(x, c, s, interleaved=False)"
        elif args.op == "rope_fp8":
            expr = "fhad.rope_hadamard_transform(x, c, s, interleaved=False, quant='fp8_e4m3', group_size=128)"
        else:
            expr = "fhad.rope_hadamard_transform(x, c, s, interleaved=False, quant='mxfp4', scale_mode='ocp_mx_v1_1', scale_layout='blackwell_swizzled_128x4')"
    elif args.op in ("moe_fp8", "moe_mxfp4"):
        setup = f"g = torch.randn(4096, {args.dim}, device='cuda', dtype=dt); u = torch.randn_like(g); idx = torch.randint(0, 4096, ({args.rows},), device='cuda', dtype=torch.int32); rw = torch.rand({args.rows}, device='cuda', dtype=torch.float32)"
        if args.op == "moe_fp8":
            expr = "fhad.moe_swiglu_hadamard_quant(g, u, token_indices=idx, router_weights=rw, hadamard_block_size=128, quant='fp8_e4m3', group_size=128, scale_layout='deepgemm_mn_major')"
        else:
            expr = "fhad.moe_swiglu_hadamard_quant(g, u, token_indices=idx, router_weights=rw, hadamard_block_size=32, quant='mxfp4', scale_mode='ocp_mx_v1_1', scale_layout='blackwell_swizzled_128x4')"
    else:
        raise ValueError(args.op)

    return f"""
import math, torch, flash_hadamard as fhad
if {args.ext_dir!r}: fhad.load_extension({args.ext_dir!r})
dt = {{'fp16': torch.float16, 'bf16': torch.bfloat16, 'fp32': torch.float32}}[{args.dtype!r}]
{setup}
{expr}
torch.cuda.synchronize()
torch.cuda.nvtx.range_push('fhad_profile')
{expr}
torch.cuda.nvtx.range_pop()
torch.cuda.synchronize()
"""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--op", choices=OP_CHOICES, default="hadamard")
    parser.add_argument("--dim", type=int, default=4096)
    parser.add_argument("--rows", type=int, default=32768)
    parser.add_argument("--dtype", choices=["fp16", "bf16", "fp32"], default="bf16")
    parser.add_argument("--catalog", default="sylvester")
    parser.add_argument("--factor", type=int, default=None)
    parser.add_argument("--ext-dir", default=None)
    parser.add_argument("--summary", action="store_true", help="Print compact 1-line CSV summary")
    args = parser.parse_args()

    snippet = _build_snippet(args)
    cmd = [
        "ncu",
        "--nvtx",
        "--nvtx-include",
        "fhad_profile/",
        "--metrics",
        ",".join(METRICS),
    ]
    if args.summary:
        cmd.append("--csv")
    cmd.extend([sys.executable, "-c", snippet])

    if not args.summary:
        print("Running:", " ".join(cmd[:6]), "...")
        return subprocess.call(cmd)

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr or proc.stdout)
        return proc.returncode

    vals: dict[str, str] = {}
    kernel_name = args.op
    reader = csv.DictReader(io.StringIO("\n".join(ln for ln in proc.stdout.splitlines() if ln.startswith('"'))))
    for row in reader:
        m = row.get("Metric Name", "")
        v = row.get("Metric Value", "")
        if row.get("Kernel Name"):
            kernel_name = row["Kernel Name"][:60]
        if m:
            vals[m] = v
    print(
        f"[NCU {args.op}] DRAM_SOL={vals.get('dram__throughput.avg.pct_of_peak_sustained_elapsed', '?')}% | "
        f"SM_SOL={vals.get('sm__throughput.avg.pct_of_peak_sustained_elapsed', '?')}% | "
        f"OCC={vals.get('sm__warps_active.avg.pct_of_peak_sustained_active', '?')}% | "
        f"REGS={vals.get('launch__registers_per_thread', '?')} | "
        f"BAR_STALL={vals.get('smsp__warp_issue_stalled_barrier_per_warp_active.pct', '?')}% | "
        f"kernel={kernel_name}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
