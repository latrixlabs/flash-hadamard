#!/usr/bin/env python3
"""Audit register spills, shared memory and occupancy of the compiled kernels.

Parses either:
  1. An nvcc/ptxas verbose build log (`--log /path/to/build.log`, produced with `--ptxas-options=-v`), and/or
  2. A compiled shared library or binary (`--so /path/to/_C.so`) via `cuobjdump --dump-resource-usage`.

Checks:
  - 0 bytes spill stores & 0 bytes spill loads across EVERY compiled entry & architecture
  - Static SMEM <= 228 KiB (B200/B300 SM 10.0 / 10.3 hardware ceiling)
  - Computes exact 4-subpartition SM register-limited theoretical occupancy (65,536 regs/SM, 256-reg warp granule)
  - Lists highest-register / lowest-occupancy sm_100a kernels for proactive pre-rental tuning.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional


B200_MAX_SMEM_BYTES = 228 * 1024
SM_REGS_PER_SMSP = 16384  # 65,536 regs/SM across 4 warp schedulers (SM 9.0 / 10.0 / 10.3 / 12.0)
WARP_SIZE = 32
MAX_WARPS_PER_SMSP = 16   # 64 warps/SM = 2,048 threads/SM (SM 9.0 / 10.0 / 10.3)


@dataclass
class KernelResource:
    arch: str
    symbol: str
    demangled: str
    regs: int = 0
    smem_static: int = 0
    cmem0: int = 0
    stack_frame: int = 0
    spill_stores: int = 0
    spill_loads: int = 0
    barriers: int = 0

    @property
    def reg_occ_pct(self) -> float:
        if self.regs <= 0:
            return 100.0
        # NVIDIA SM 9.0 / 10.0 allocates registers per warp in 256-register granules (8 regs/thread)
        regs_rounded = int(math.ceil(self.regs / 8.0)) * 8
        regs_per_warp = regs_rounded * WARP_SIZE
        warps_per_smsp = min(MAX_WARPS_PER_SMSP, SM_REGS_PER_SMSP // regs_per_warp)
        return (warps_per_smsp / float(MAX_WARPS_PER_SMSP)) * 100.0

    @property
    def smem_ctas_per_sm(self) -> int:
        if self.smem_static <= 0:
            return 32
        return B200_MAX_SMEM_BYTES // self.smem_static


def demangle_symbols(symbols: List[str]) -> Dict[str, str]:
    unique = sorted(set(symbols))
    if not unique or shutil.which("c++filt") is None:
        return {s: s for s in unique}
    proc = subprocess.run(
        ["c++filt"],
        input="\n".join(unique) + "\n",
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        return {s: s for s in unique}
    out_lines = proc.stdout.splitlines()
    if len(out_lines) != len(unique):
        return {s: s for s in unique}
    return dict(zip(unique, out_lines))


def shorten_kernel_name(name: str, max_len: int = 86) -> str:
    s = re.sub(r"\s+", " ", name).strip()
    s = s.replace("fhad::", "").replace("__nv_bfloat16", "bf16").replace("__half", "fp16")
    # Strip parameter list after final matching ')' if long
    if "(" in s:
        s = s[: s.index("(")]
    if len(s) > max_len:
        return s[: max_len - 3] + "..."
    return s


def parse_ptxas_log(path: Path) -> List[KernelResource]:
    text = path.read_text(encoding="utf-8", errors="replace")
    entries: List[KernelResource] = []
    cur: Optional[KernelResource] = None

    re_entry = re.compile(r"Compiling entry function '([^']+)' for '([^']+)'")
    re_stack = re.compile(
        r"(\d+)\s+bytes stack frame,\s+(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads"
    )
    re_used = re.compile(r"Used\s+(\d+)\s+registers")
    re_smem = re.compile(r"(\d+)\s+bytes smem")
    re_cmem0 = re.compile(r"(\d+)\s+bytes cmem\[0\]")
    re_bar = re.compile(r"used\s+(\d+)\s+barriers", re.IGNORECASE)

    for raw_line in text.splitlines():
        line = raw_line.strip()
        m_entry = re_entry.search(line)
        if m_entry:
            if cur is not None:
                entries.append(cur)
            sym, arch = m_entry.group(1), m_entry.group(2)
            cur = KernelResource(arch=arch, symbol=sym, demangled=sym)
            continue
        if cur is None:
            continue
        m_stack = re_stack.search(line)
        if m_stack:
            cur.stack_frame = int(m_stack.group(1))
            cur.spill_stores = int(m_stack.group(2))
            cur.spill_loads = int(m_stack.group(3))
            continue
        m_used = re_used.search(line)
        if m_used:
            cur.regs = int(m_used.group(1))
            m_sm = re_smem.search(line)
            if m_sm:
                cur.smem_static = int(m_sm.group(1))
            m_cm = re_cmem0.search(line)
            if m_cm:
                cur.cmem0 = int(m_cm.group(1))
            m_b = re_bar.search(line)
            if m_b:
                cur.barriers = int(m_b.group(1))
            continue

    if cur is not None:
        entries.append(cur)

    demap = demangle_symbols([e.symbol for e in entries])
    for e in entries:
        e.demangled = demap.get(e.symbol, e.symbol)
    return entries


def parse_cuobjdump_so(so_path: Path) -> List[KernelResource]:
    if shutil.which("cuobjdump") is None:
        raise RuntimeError("cuobjdump not found in PATH")
    proc = subprocess.run(
        ["cuobjdump", "--dump-resource-usage", str(so_path)],
        text=True,
        capture_output=True,
        check=True,
    )
    entries: List[KernelResource] = []
    cur_arch = "unknown"
    re_elf = re.compile(r"arch\s*=\s*(sm_\w+)")
    re_func = re.compile(r"Function\s+([^\s:]+):")
    re_reg = re.compile(r"REG:(\d+)")
    re_stack = re.compile(r"STACK:(\d+)")
    re_shared = re.compile(r"SHARED:(\d+)")
    re_local = re.compile(r"LOCAL:(\d+)")
    re_bar = re.compile(r"BAR:(\d+)")

    cur_sym: Optional[str] = None
    for raw_line in proc.stdout.splitlines():
        line = raw_line.strip()
        m_elf = re_elf.search(line)
        if m_elf:
            cur_arch = m_elf.group(1)
            continue
        m_func = re_func.search(line)
        if m_func:
            cur_sym = m_func.group(1)
            continue
        if cur_sym and "REG:" in line:
            kr = KernelResource(arch=cur_arch, symbol=cur_sym, demangled=cur_sym)
            m = re_reg.search(line)
            if m:
                kr.regs = int(m.group(1))
            m = re_stack.search(line)
            if m:
                kr.stack_frame = int(m.group(1))
            m = re_shared.search(line)
            if m:
                kr.smem_static = int(m.group(1))
            m = re_local.search(line)
            if m:
                # LOCAL memory in CUBIN includes spills/local arrays
                local_b = int(m.group(1))
                if local_b > 0:
                    kr.spill_stores = local_b
            m = re_bar.search(line)
            if m:
                kr.barriers = int(m.group(1))
            entries.append(kr)
            cur_sym = None

    demap = demangle_symbols([e.symbol for e in entries])
    for e in entries:
        e.demangled = demap.get(e.symbol, e.symbol)
    return entries


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit sm_100a/sm_103a (and multi-arch) CUBIN resources & occupancy.")
    ap.add_argument("--log", type=Path, default=None, help="Path to verbose nvcc/ptxas build log")
    ap.add_argument("--so", type=Path, default=None, help="Path to the compiled _C.so or binary to inspect with cuobjdump")
    ap.add_argument("--focus-arch", type=str, default="sm_100a", help="Arch to rank top register/SMEM consumers")
    ap.add_argument("--top", type=int, default=15, help="Number of highest-register kernels to display")
    ap.add_argument("--json-out", type=Path, default=None, help="Optional JSON report path")
    args = ap.parse_args()

    if args.log is None and args.so is None:
        ap.error("Provide --log <build.log> and/or --so <binary_or_so>")

    entries: List[KernelResource] = []
    source_desc = []
    if args.log is not None:
        entries.extend(parse_ptxas_log(args.log))
        source_desc.append(f"ptxas_log={args.log}")
    if args.so is not None:
        entries.extend(parse_cuobjdump_so(args.so))
        source_desc.append(f"cuobjdump={args.so}")

    if not entries:
        print("ERROR: no kernel entries parsed. Build with --ptxas-options=-v.", file=sys.stderr)
        return 2

    by_arch: Dict[str, List[KernelResource]] = defaultdict(list)
    for e in entries:
        by_arch[e.arch].append(e)

    print("=" * 94)
    print(f" flash-hadamard Static CUBIN Resource & B200/B300 Occupancy Audit ({', '.join(source_desc)})")
    print("=" * 94)
    print(
        f"{'Arch':<10} {'Entries':>8} {'Spills':>8} {'Stack>0':>8} "
        f"{'MaxRegs':>8} {'MaxSMEM':>10} {'MinRegOcc':>10} {'Occ<50%':>9}"
    )
    print("-" * 94)

    total_spills = 0
    total_smem_violations = 0
    summary_by_arch = {}

    for arch in sorted(by_arch.keys()):
        lst = by_arch[arch]
        spills = [e for e in lst if e.spill_stores > 0 or e.spill_loads > 0]
        stacks = [e for e in lst if e.stack_frame > 0]
        arch_smem_cap = (
            99 * 1024 if arch in ("sm_86", "sm_89", "sm_120", "sm_120a", "sm_121", "sm_121a")
            else 164 * 1024 if arch in ("sm_80",)
            else B200_MAX_SMEM_BYTES
        )
        smem_bad = [e for e in lst if e.smem_static > arch_smem_cap]
        low_occ = [e for e in lst if e.reg_occ_pct < 50.0]
        max_regs = max(e.regs for e in lst)
        max_smem = max(e.smem_static for e in lst)
        min_occ = min(e.reg_occ_pct for e in lst)

        total_spills += len(spills)
        total_smem_violations += len(smem_bad)
        summary_by_arch[arch] = {
            "entries": len(lst),
            "nonzero_spills": len(spills),
            "nonzero_stack": len(stacks),
            "smem_over_228k": len(smem_bad),
            "max_regs": max_regs,
            "max_static_smem_bytes": max_smem,
            "min_reg_occ_pct": round(min_occ, 2),
            "kernels_under_50pct_reg_occ": len(low_occ),
        }
        print(
            f"{arch:<10} {len(lst):>8} {len(spills):>8} {len(stacks):>8} "
            f"{max_regs:>8} {max_smem/1024.0:>8.1f}KB {min_occ:>9.1f}% {len(low_occ):>9}"
        )

    focus_arch = args.focus_arch
    if focus_arch not in by_arch:
        for cand in ("sm_103a", "sm_100a", "sm_121a", "sm_120a", "sm_90a", "sm_89", "sm_80", "sm_86"):
            if cand in by_arch:
                focus_arch = cand
                break
    focus_list = by_arch.get(focus_arch) or entries
    focus_label = focus_arch if focus_arch in by_arch else "ALL"
    ranked = sorted(focus_list, key=lambda e: (-e.regs, -e.smem_static, e.demangled))

    print("-" * 94)
    print(f" Top {min(args.top, len(ranked))} Highest-Register Kernels ({focus_label}, B200/B300 65536 regs/SM):")
    print(f" {'Regs':>5} {'RegOcc':>7} {'StSMEM':>8} {'SpillB':>7}  Kernel")
    for e in ranked[: args.top]:
        spill_b = e.spill_stores + e.spill_loads
        print(
            f" {e.regs:>5} {e.reg_occ_pct:>6.1f}% {e.smem_static/1024.0:>6.1f}KB {spill_b:>7}  "
            f"{shorten_kernel_name(e.demangled)}"
        )

    if total_spills > 0:
        print("\nFAIL: register spills detected.", file=sys.stderr)
        for e in entries:
            if e.spill_stores > 0 or e.spill_loads > 0:
                print(
                    f"  [{e.arch}] spill_stores={e.spill_stores}B spill_loads={e.spill_loads}B "
                    f"regs={e.regs} :: {shorten_kernel_name(e.demangled, 120)}",
                    file=sys.stderr,
                )
    if total_smem_violations > 0:
        print(f"\nFAIL: Static SMEM exceeds {B200_MAX_SMEM_BYTES} bytes.", file=sys.stderr)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "total_entries": len(entries),
            "total_spills": total_spills,
            "total_smem_violations": total_smem_violations,
            "by_arch": summary_by_arch,
            "top_focus_kernels": [
                {**asdict(e), "reg_occ_pct": round(e.reg_occ_pct, 2)}
                for e in ranked[: max(args.top, 25)]
            ],
        }
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print("=" * 94)
    if total_spills == 0 and total_smem_violations == 0:
        print(f" PASS: {len(entries)} compiled entries across {len(by_arch)} arch(s) — 0 spills, 0 SMEM violations.")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
