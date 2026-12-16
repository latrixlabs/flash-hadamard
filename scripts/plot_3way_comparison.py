#!/usr/bin/env python3
"""
Generate the SVG and PNG comparison charts from fair_3way.py result files
(benchmarks/fair_3way/*.json), for any number of GPUs.

Outputs under --out-dir (default: docs/source/_static/charts):
  1. 3way_prefill_roofline.{svg,png}  — Cold-L2 Prefill (Out-of-Place 3-Way + In-Place 2-Way)
                                        for HBM Datacenter GPUs (or all GPUs if <=4)
  2. 3way_prefill_gddr.{svg,png}      — Cold-L2 Prefill for GDDR6X/GDDR7 Consumer & Workstation
                                        GPUs (generated when >4 GPUs include GDDR cards)
  3. 3way_decode_and_kron.{svg,png}   — Pure CUDA Graph Decode & Non-Pow2 Kronecker 12N..40N
  4. 3way_fp64_accuracy.{svg,png}     — FP64 Oracle max_abs_err & RMSE across dim 16..32K
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from brand import LIGHT, ROOT, themed_chart
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont
from matplotlib import font_manager

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.0,
    "axes.titlesize": 11.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.0,
    "axes.edgecolor": LIGHT.border,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "text.color": LIGHT.fg,
    "axes.labelcolor": LIGHT.dim,
    "xtick.color": LIGHT.dim,
    "ytick.color": LIGHT.dim,
    "axes.facecolor": LIGHT.bg,
    "svg.hashsalt": "flash-hadamard",
    "axes.linewidth": 0.9,
    "axes.grid": True,
    "grid.color": LIGHT.border,
    "grid.linestyle": "--",
    "grid.alpha": 0.55,
    "legend.frameon": False,
    "legend.facecolor": "#ffffff",
    "legend.edgecolor": LIGHT.border,
    "legend.fancybox": False,
    "legend.fontsize": 8.4,
    "figure.facecolor": "#ffffff",
    "savefig.facecolor": "#ffffff",
    "savefig.bbox": "tight",
})

C_FH = LIGHT.ink
C_HC = LIGHT.teal
C_DAO = LIGHT.rose
C_CLONE = LIGHT.dim
C_TEAL = LIGHT.violet
C_PURPLE = LIGHT.amber


def load_fonts(folder: Path) -> None:
    """Use the docs fonts when installed; Matplotlib needs uncompressed TTF instances."""
    source = ROOT / 'docs/node_modules/@fontsource-variable/geist/files/geist-latin-wght-normal.woff2'
    if not source.is_file():
        return
    for weight in (400, 700):
        font = instantiateVariableFont(TTFont(source), {'wght': weight})
        font.flavor = None
        path = folder / f'Geist-{weight}.ttf'
        font.save(path)
        font_manager.fontManager.addfont(path)
    plt.rcParams['font.family'] = [font_manager.FontProperties(fname=path).get_name(), 'DejaVu Sans']


def save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{stem}.svg"
    fig.savefig(path, metadata={'Date': None})
    source = path.read_text(encoding='utf-8')
    chart = '\n'.join(line.rstrip() for line in source.splitlines()) + '\n'
    path.write_text(themed_chart(chart, LIGHT), encoding='utf-8')
    fig.savefig(out_dir / f"{stem}.png", dpi=220)
    plt.close(fig)


def short_gpu_label(meta: dict[str, Any]) -> str:
    name = meta.get("gpu_name", "GPU")
    cc = meta.get("cc_str", "")
    arch = meta.get("cpu_arch", "x86_64")
    if "GH200" in name:
        return f"GH200 480GB (sm_{cc}, aarch64)"
    if "A100" in name:
        return f"A100 SXM4 80GB (sm_{cc}, {arch})"
    if "H100" in name and ("HBM3" in name or "SXM" in name):
        return f"H100 SXM5 80GB (sm_{cc}, {arch})"
    if "B200" in name:
        return f"B200 SXM6 192GB (sm_{cc}, {arch})"
    if "PRO 6000" in name:
        return f"RTX PRO 6000 WS (sm_{cc})"
    if "5090" in name:
        return f"RTX 5090 (sm_{cc})"
    if "4090" in name:
        return f"RTX 4090 (sm_{cc})"
    if "3090" in name:
        return f"RTX 3090 (sm_{cc})"
    return f"{name} (sm_{cc})"


def compact_gpu_name(meta: dict[str, Any]) -> str:
    name = meta.get("gpu_name", "GPU")
    if "A100" in name:
        return "A100\nSXM4"
    if "H100" in name:
        return "H100\nSXM5"
    if "GH200" in name:
        return "GH200\n480GB"
    if "B200" in name:
        return "B200\n192GB"
    if "PRO 6000" in name:
        return "PRO 6000\nWS"
    if "5090" in name:
        return "RTX\n5090"
    if "4090" in name:
        return "RTX\n4090"
    if "3090" in name:
        return "RTX\n3090"
    return short_gpu_label(meta).split(" (")[0]


def is_gddr_gpu(meta: dict[str, Any]) -> bool:
    name = meta.get("gpu_name", "")
    return any(tok in name for tok in ("RTX", "GeForce", "L40", "L4", "A40"))


def dim_tick(d: int) -> str:
    return f"{d // 1024}K" if d >= 1024 else str(d)


def plot_prefill_grid(datasets: list[dict[str, Any]], out_dir: Path, stem: str, title_suffix: str) -> None:
    n_gpus = len(datasets)
    if n_gpus == 0:
        return
    fig, axes = plt.subplots(2, n_gpus, figsize=(5.3 * n_gpus, 8.6), squeeze=False)

    for col, data in enumerate(datasets):
        meta = data["meta"]
        label = short_gpu_label(meta)

        # Top row: Cold-L2 Out-of-Place BF16 (3-Way)
        ax_top = axes[0, col]
        oop_bf16 = [r for r in data["track1_cold_oop"] if r["dtype"] == "bf16"]
        dims = [r["dim"] for r in oop_bf16]
        x = np.arange(len(dims))
        fh = [r["fh_gbps"] for r in oop_bf16]
        hc = [r["hc_gbps"] if r["hc_gbps"] is not None else np.nan for r in oop_bf16]
        dao = [r["dao_gbps"] if r["dao_gbps"] is not None else np.nan for r in oop_bf16]
        cl = [r["clone_gbps"] for r in oop_bf16]

        ax_top.plot(x, cl, color=C_CLONE, linestyle="--", linewidth=1.4, label=f"torch.clone ({np.median(cl):,.0f} GB/s)")
        ax_top.plot(x, fh, marker="o", linewidth=2.4, markersize=5.2, color=C_FH, label="flash-hadamard (OOP)")
        ax_top.plot(x, hc, marker="s", linewidth=1.8, markersize=4.8, color=C_HC, label="Meta HadaCore (OOP)")
        ax_top.plot(x, dao, marker="^", linewidth=1.8, markersize=4.8, color=C_DAO, label="Dao-AILab fast-hadamard-transform (OOP)")
        ax_top.fill_between(x, fh, cl, color=C_FH, alpha=0.06)

        ax_top.set_title(f"{label}\nCold-L2 Out-of-Place (BF16, {meta['case_bytes_mib']} MiB)")
        ax_top.set_xticks(x)
        ax_top.set_xticklabels([dim_tick(d) for d in dims], rotation=35, ha="right", fontsize=8.3)
        ax_top.set_ylabel("Effective Bandwidth (GB/s)" if col == 0 else "")
        ymax = max(max(cl), max(fh), np.nanmax(hc)) * 1.20
        ax_top.set_ylim(0, ymax)
        ax_top.legend(loc="upper center", bbox_to_anchor=(.5, -.16), fontsize=8)

        r32 = oop_bf16[-1]
        if r32.get("vs_hadacore") and r32.get("vs_dao"):
            ax_top.annotate(
                f"{r32['fh_gbps']:,.0f} GB/s\n({r32['vs_hadacore']:.2f}× HC / {r32['vs_dao']:.2f}× FHT)",
                xy=(len(dims) - 1, r32["fh_gbps"]),
                xytext=(max(0.2, len(dims) - 6.8), ymax * 0.87),
                fontsize=7.6,
                fontweight="bold",
                color=C_FH,
                arrowprops={"arrowstyle": "->", "color": C_FH, "lw": 1.1},
            )

        # Bottom row: Cold-L2 In-Place BF16 & FP16 (2-Way: FH vs HadaCore)
        ax_bot = axes[1, col]
        ip_bf16 = [r for r in data["track2_cold_inplace"] if r["dtype"] == "bf16"]
        ip_fp16 = [r for r in data["track2_cold_inplace"] if r["dtype"] == "fp16"]
        fh_ip_bf = [r["fh_gbps"] for r in ip_bf16]
        hc_ip_bf = [r["hc_gbps"] if r["hc_gbps"] is not None else np.nan for r in ip_bf16]
        fh_ip_fp = [r["fh_gbps"] for r in ip_fp16]
        hc_ip_fp = [r["hc_gbps"] if r["hc_gbps"] is not None else np.nan for r in ip_fp16]

        ax_bot.plot(x, fh_ip_bf, marker="o", linewidth=2.4, markersize=5.2, color=C_FH, label="flash-hadamard BF16 (IP)")
        ax_bot.plot(x, fh_ip_fp, marker="o", linewidth=1.4, linestyle=":", markersize=4.0, color=C_TEAL, label="flash-hadamard FP16 (IP)")
        ax_bot.plot(x, hc_ip_bf, marker="s", linewidth=1.8, markersize=4.8, color=C_HC, label="Meta HadaCore BF16 (IP)")
        ax_bot.plot(x, hc_ip_fp, marker="s", linewidth=1.3, linestyle=":", markersize=3.8, color=LIGHT.amber, label="Meta HadaCore FP16 (IP)")

        ax_bot.set_title(f"Cold-L2 In-Place (BF16 & FP16, {meta['case_bytes_mib']} MiB)")
        ax_bot.set_xticks(x)
        ax_bot.set_xticklabels([dim_tick(d) for d in dims], rotation=35, ha="right", fontsize=8.3)
        ax_bot.set_xlabel("Hadamard Dimension (N)")
        ax_bot.set_ylabel("Effective Bandwidth (GB/s)" if col == 0 else "")
        ymax_ip = max(max(fh_ip_bf), max(fh_ip_fp), np.nanmax(hc_ip_bf)) * 1.20
        ax_bot.set_ylim(0, ymax_ip)
        ax_bot.legend(loc="upper center", bbox_to_anchor=(.5, -.24), fontsize=8, ncol=2)

        ip32 = ip_bf16[-1]
        if ip32.get("vs_hadacore") and ip32["vs_hadacore"] >= 1.05:
            ax_bot.annotate(
                f"{ip32['fh_gbps']:,.0f} GB/s ({ip32['vs_hadacore']:.2f}× HC)",
                xy=(len(dims) - 1, ip32["fh_gbps"]),
                xytext=(max(0.2, len(dims) - 6.6), ymax_ip * 0.89),
                fontsize=7.6,
                fontweight="bold",
                color=C_FH,
                arrowprops={"arrowstyle": "->", "color": C_FH, "lw": 1.1},
            )

    title = (
        f"Cold-L2 Prefill ({title_suffix}) — Per-Iter 3×L2 Flush, Interleaved Trials, Native -gencode CUBINs"
        if title_suffix
        else "Cold-L2 Prefill — Per-Iter 3×L2 Flush, Interleaved Trials, Native -gencode CUBINs"
    )
    fig.suptitle(
        title,
        fontsize=12.6,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    save_fig(fig, out_dir, stem)


def plot_decode_and_kron(datasets: list[dict[str, Any]], out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17.0, 5.8), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left panel: Pure CUDA Graph Decode Geomean Speedup across ALL tested GPUs
    gpu_labels = [compact_gpu_name(d["meta"]) for d in datasets]
    x = np.arange(len(datasets))
    w = 0.20

    cg_hc = [d["summary"]["track3_decode"]["cuda_graph_pure"]["vs_hadacore"]["geomean"] for d in datasets]
    cg_dao = [d["summary"]["track3_decode"]["cuda_graph_pure"]["vs_dao"]["geomean"] for d in datasets]
    cpp_hc = [d["summary"]["track3_decode"]["raw_cpp_eager"]["vs_hadacore"]["geomean"] for d in datasets]
    cpp_dao = [d["summary"]["track3_decode"]["raw_cpp_eager"]["vs_dao"]["geomean"] for d in datasets]

    b1 = ax1.bar(x - 1.5 * w, cg_hc, width=w, color=C_FH, label="Pure CUDA Graph vs HadaCore")
    b2 = ax1.bar(x - 0.5 * w, cg_dao, width=w, color=C_TEAL, label="Pure CUDA Graph vs fast-hadamard-transform")
    b3 = ax1.bar(x + 0.5 * w, cpp_hc, width=w, color=C_HC, label="Raw C++ Eager vs HadaCore")
    b4 = ax1.bar(x + 1.5 * w, cpp_dao, width=w, color=C_DAO, label="Raw C++ Eager vs fast-hadamard-transform")
    ax1.axhline(1.0, color=C_CLONE, linestyle="--", linewidth=1.2)
    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2.0, h + 0.03, f"{h:.2f}×", ha="center", va="bottom", fontsize=7.0, fontweight="bold", rotation=90 if len(datasets) >= 7 else 0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(gpu_labels, fontsize=8.8, fontweight="bold")
    ax1.set_ylabel("Geometric Mean Speedup (40 Decode Shapes, b=1..64)")
    ax1.set_title("Small-Batch LLM Decode (b=1,4,16,64 × dim=1K..32K)\nPure GPU Kernel Time (CUDA Graph) & Raw C++ Binding")
    ax1.set_ylim(0, max(max(cg_hc), max(cg_dao), max(cpp_hc), max(cpp_dao)) * 1.32)
    ax1.legend(loc="upper right", fontsize=8.0, ncol=2)

    # Right panel: Non-Pow2 Kronecker 12N/20N/28N/40N BF16 Speedup vs Dao-AILab fast-hadamard-transform across HBM GPUs (+ RTX 3090 if present)
    hbm_sets = [d for d in datasets if not is_gddr_gpu(d["meta"])]
    kron_sets = hbm_sets if hbm_sets else datasets[:4]
    kron_ids = [
        ("kron_12N_bf16_12288", "12N\n12288"),
        ("kron_20N_bf16_20480", "20N\n20480"),
        ("kron_28N_bf16_14336", "28N\n14336"),
        ("kron_28N_bf16_28672", "28N\n28672"),
        ("kron_40N_bf16_40960", "40N\n40960"),
    ]
    xk = np.arange(len(kron_ids))
    wk = 0.76 / max(len(kron_sets), 1)
    gpu_colors = [C_PURPLE, C_TEAL, C_HC, C_FH, C_DAO, C_CLONE]

    for idx, d in enumerate(kron_sets):
        lookup = {r["id"]: r for r in d["track5_fp32_kron"]["kronecker"]}
        vals = [lookup[kid]["vs_dao"] if kid in lookup and lookup[kid].get("vs_dao") else 0.0 for kid, _ in kron_ids]
        offset = (idx - (len(kron_sets) - 1) / 2.0) * wk
        lbl = compact_gpu_name(d["meta"]).replace("\n", " ")
        bars = ax2.bar(xk + offset, vals, width=wk * 0.90, color=gpu_colors[idx % len(gpu_colors)], label=lbl)
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax2.text(bar.get_x() + bar.get_width() / 2.0, h + 0.08, f"{h:.2f}×", ha="center", va="bottom", fontsize=7.3, fontweight="bold")

    ax2.axhline(1.0, color=C_CLONE, linestyle="--", linewidth=1.2)
    ax2.set_xticks(xk)
    ax2.set_xticklabels([lbl for _, lbl in kron_ids], fontsize=8.8, fontweight="bold")
    ax2.set_ylabel("Speedup over Dao-AILab fast-hadamard-transform (BF16)")
    ax2.set_title("Non-Power-of-2 LLM Kronecker (12N / 20N / 28N / 40N)\nHBM Datacenter Speedup vs Dao-AILab fast-hadamard-transform (Exact H^T Autograd)")
    ax2.legend(loc="upper left", fontsize=8.2)
    ymax_k = max(
        (r.get("vs_dao") or 0.0)
        for d in kron_sets
        for r in d["track5_fp32_kron"]["kronecker"]
        if r["dtype"] == "bf16"
    )
    ax2.set_ylim(0, max(ymax_k * 1.24, 1.5))

    fig.tight_layout()
    save_fig(fig, out_dir, "3way_decode_and_kron")


def plot_fp64_accuracy(dataset: dict[str, Any], out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 4.8))
    for ax, dt_name, title in (
        (ax1, "fp16", "FP16 Numerical Accuracy vs. Exact FP64 FWHT Oracle"),
        (ax2, "bf16", "BF16 Numerical Accuracy vs. Exact FP64 FWHT Oracle"),
    ):
        rows = [r for r in dataset["track6_accuracy"] if r["dtype"] == dt_name]
        dims = [r["dim"] for r in rows]
        x = np.arange(len(dims))

        fh_max = [r["flash_hadamard"]["max_abs_err"] for r in rows]
        hc_max = [r["hadacore"]["max_abs_err"] for r in rows]
        dao_max = [r["dao"]["max_abs_err"] for r in rows]

        fh_rmse = [r["flash_hadamard"]["rmse"] for r in rows]
        hc_rmse = [r["hadacore"]["rmse"] for r in rows]
        dao_rmse = [r["dao"]["rmse"] for r in rows]

        ax.plot(x, fh_max, marker="o", linewidth=2.2, color=C_FH, label="flash-hadamard (max abs err)")
        ax.plot(x, hc_max, marker="s", linewidth=1.8, color=C_HC, label="Meta HadaCore (max abs err)")
        ax.plot(x, dao_max, marker="^", linewidth=1.8, color=C_DAO, label="Dao-AILab fast-hadamard-transform (max abs err)")
        ax.plot(x, fh_rmse, marker="o", linewidth=1.3, linestyle="--", markersize=3.8, color=C_FH, alpha=0.65, label="flash-hadamard (RMSE)")
        ax.plot(x, hc_rmse, marker="s", linewidth=1.3, linestyle="--", markersize=3.8, color=C_HC, alpha=0.65, label="Meta HadaCore (RMSE)")
        ax.plot(x, dao_rmse, marker="^", linewidth=1.3, linestyle="--", markersize=3.8, color=C_DAO, alpha=0.65, label="Dao-AILab fast-hadamard-transform (RMSE)")

        ax.set_yscale("log")
        ymin = min(min(fh_rmse), min(hc_rmse), min(dao_rmse))
        ymax = max(max(fh_max), max(hc_max), max(dao_max))
        ax.set_ylim(ymin * 0.42, ymax * 1.45)
        ax.set_xticks(x)
        ax.set_xticklabels([dim_tick(d) for d in dims], rotation=35, ha="right", fontsize=8.5)
        ax.set_xlabel("Hadamard Dimension (N)")
        ax.set_ylabel("Error vs. FP64 Oracle (log scale)")
        ax.set_title(title)
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.18), fontsize=8, ncol=2)

    fig.suptitle(
        f"Numerical Accuracy Audit ({short_gpu_label(dataset['meta'])}) — Identical Orthonormal Scale 1/√N",
        fontsize=12.2,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    save_fig(fig, out_dir, "3way_fp64_accuracy")


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot 3-way fair Hadamard comparison charts")
    parser.add_argument("--inputs", nargs="+", required=True, help="Input JSON files from fair_3way.py")
    parser.add_argument("--out-dir", type=str, default="docs/source/_static/charts", help="Output chart directory")
    args = parser.parse_args()

    datasets = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.inputs]
    out_dir = Path(args.out_dir)

    if len(datasets) > 4:
        hbm = [d for d in datasets if not is_gddr_gpu(d["meta"])]
        gddr = [d for d in datasets if is_gddr_gpu(d["meta"])]
        plot_prefill_grid(hbm, out_dir, "3way_prefill_roofline", "")
        if gddr:
            plot_prefill_grid(gddr, out_dir, "3way_prefill_gddr", "GDDR6X / GDDR7")
    else:
        plot_prefill_grid(datasets, out_dir, "3way_prefill_roofline", "Multi-GPU")

    plot_decode_and_kron(datasets, out_dir)
    # Use H100 SXM5 or first HBM dataset for FP64 accuracy plot
    acc_ds = next((d for d in datasets if "H100" in d["meta"].get("gpu_name", "")), datasets[0])
    plot_fp64_accuracy(acc_ds, out_dir)
    print(f"Generated 3-way comparison charts in {out_dir}")
    return 0


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as font_dir:
        load_fonts(Path(font_dir))
        raise SystemExit(main())
