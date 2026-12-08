#!/usr/bin/env python3
"""
Render LatrixLabs-native vector SVG charts and the 1280x630 OpenGraph / GitHub Social
Preview card directly from verified benchmark JSON files using Geist Variable and
Geist Mono Variable glyph outlines (fontTools) — zero matplotlib bloat, zero AI-slop
pill cards, 100% consistent with docs/source/_static/brand/banner-dark.svg and
docs/source/_static/readme/comparison-dark.svg.

Outputs:
  - docs/source/public/og-card.png                     (exact 1280x630 PNG)
  - docs/source/_static/charts/blackwell_vs_rivals.svg
  - docs/source/_static/charts/qwen4_ppl_outliers.svg
  - docs/source/_static/charts/autograd_28n_proof.svg
  - Optional --launch-dir (2x retina PNGs for X / HN / Reddit):
      01_b200_h100_a100_3way.png
      02_blackwell_vs_rivals.png
      03_qwen4_ppl_and_outliers.png
      04_dao_autograd_bug.png
"""

from __future__ import annotations

import argparse
import json
import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont


# Official LatrixLabs dark palette (from docs/.vitepress/theme/style.css & brand SVGs)
BG = "#000000"
BORDER = "#3d444d"
GRID_LATTICE = "#ffffff"
TEXT_PRIMARY = "#f6f5f3"
C_BLUE = "#4f86e8"       # flash-hadamard / Sylvester +1 stitch
C_MINUS = "#222c3c"      # Sylvester -1 stitch (matches banner-dark.svg)
C_AMBER = "#f6b54a"      # FlashInfer / HadaCore / scatter
C_CORAL = "#ec7a62"      # NVIDIA TE 4/6 / Dao FHT / unrotated / outlier
C_PURPLE = "#9a80f0"     # MXFP4 H32 / H128 secondary
C_TEAL = "#35b8b1"       # RTX 5090 / H128 highlight
C_GREEN = "#4cab5a"      # pass threshold


class GeistOutliner:
    """Convert text strings into exact SVG <path> outlines using local Geist Variable WOFF2."""

    def __init__(self, repo_root: Path) -> None:
        self.sans_path = (
            repo_root
            / "docs/node_modules/@fontsource-variable/geist/files/geist-latin-wght-normal.woff2"
        )
        self.mono_path = (
            repo_root
            / "docs/node_modules/@fontsource-variable/geist-mono/files/geist-mono-latin-wght-normal.woff2"
        )
        self._fonts: dict[tuple[str, int], tuple[Any, dict[int, str], Any, int]] = {}

    def _get(self, family: str, weight: int):
        key = (family, weight)
        if key not in self._fonts:
            path = self.mono_path if family == "mono" else self.sans_path
            tt = TTFont(str(path))
            inst = instantiateVariableFont(tt, {"wght": weight})
            gs = inst.getGlyphSet()
            cmap = inst.getBestCmap()
            hmtx = inst["hmtx"]
            upm = inst["head"].unitsPerEm
            self._fonts[key] = (gs, cmap, hmtx, upm)
        return self._fonts[key]

    def measure(self, text: str, size: float, *, family: str = "sans", weight: int = 400, tracking: float = 0.0) -> float:
        gs, cmap, hmtx, upm = self._get(family, weight)
        scale = size / upm
        w = 0.0
        for idx, ch in enumerate(text):
            gname = cmap.get(ord(ch)) or cmap.get(ord(" "))
            if gname:
                w += hmtx[gname][0] * scale
            if idx + 1 < len(text):
                w += tracking * size
        return w

    def path(
        self,
        text: str,
        x: float,
        y: float,
        size: float,
        *,
        family: str = "sans",
        weight: int = 400,
        tracking: float = 0.0,
        fill: str = TEXT_PRIMARY,
        opacity: float = 1.0,
        anchor: str = "start",
    ) -> str:
        """Render outlined SVG <g> for `text` with baseline at (x, y)."""
        gs, cmap, hmtx, upm = self._get(family, weight)
        scale = size / upm
        total_w = self.measure(text, size, family=family, weight=weight, tracking=tracking)
        if anchor == "end":
            x -= total_w
        elif anchor == "middle":
            x -= total_w / 2.0

        parts: list[str] = []
        cursor = x
        for idx, ch in enumerate(text):
            gname = cmap.get(ord(ch)) or cmap.get(ord(" "))
            if gname:
                pen = SVGPathPen(gs)
                gs[gname].draw(pen)
                cmds = pen.getCommands()
                if cmds:
                    parts.append(
                        f'<path d="{cmds}" transform="translate({cursor:.2f} {y:.2f}) scale({scale:.5f} {-scale:.5f})"/>'
                    )
                cursor += hmtx[gname][0] * scale
            if idx + 1 < len(text):
                cursor += tracking * size

        op_attr = f' fill-opacity="{opacity:.2f}"' if opacity < 0.999 else ""
        return f'<g fill="{fill}"{op_attr}>{"".join(parts)}</g>'


def _extract_wordmark_paths(repo_root: Path) -> str:
    """Extract the official LatrixLabs vector wordmark paths (viewBox 1044x200)."""
    svg = (repo_root / "docs/source/public/latrixlabs-wordmark-dark.svg").read_text()
    paths = re.findall(r"<path[^>]+/>", svg)
    cleaned = [re.sub(r'\s*fill="[^"]*"', "", p) for p in paths]
    return "\n".join(cleaned)


def _mulberry32(seed: int):
    state = seed & 0xFFFFFFFF

    def _next() -> float:
        nonlocal state
        state = (state + 0x6D2B79F5) & 0xFFFFFFFF
        t = ((state ^ (state >> 15)) * (1 | state)) & 0xFFFFFFFF
        t = (t + (((t ^ (t >> 7)) * (61 | t)) & 0xFFFFFFFF)) ^ t
        t &= 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0

    return _next


def _sylvester_is_plus(i: int, j: int) -> bool:
    return (i & j).bit_count() % 2 == 0


def _cross_stitch_path(cx: float, cy: float, half: float) -> str:
    return (
        f"M{cx - half:.2f} {cy - half:.2f}L{cx + half:.2f} {cy + half:.2f}"
        f"M{cx + half:.2f} {cy - half:.2f}L{cx - half:.2f} {cy + half:.2f}"
    )


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text())


def _rasterize_svg(svg: str, out_png: Path, *, width: int | None = None, zoom: float = 1.0) -> None:
    import resvg_py

    kwargs: dict[str, Any] = {"svg_string": svg}
    if width is not None:
        kwargs["width"] = width
    elif zoom != 1.0:
        kwargs["zoom"] = zoom
    png_bytes = resvg_py.svg_to_bytes(**kwargs)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_png.write_bytes(png_bytes)


# ---------------------------------------------------------------------------
# 1. Official 1280x630 OpenGraph & GitHub Social Preview Card (LatrixLabs DNA)
# ---------------------------------------------------------------------------
def render_og_card(repo_root: Path, out_png: Path, out_svg: Path | None = None) -> None:
    """
    1280x630 OpenGraph / GitHub Social Preview card built directly from the
    official LatrixLabs visual identity (banner-dark.svg + HadamardArt.vue):
      - Pure #000000 background with 20px lattice grid + left-to-right fade mask
      - Official LatrixLabs vector wordmark
      - Geist Variable typography (no pills, no neon borders, no matplotlib)
      - Pixel-locked Sylvester H_16 cross-stitch matrix + scatter & outliers
    """
    g = GeistOutliner(repo_root)
    W, H, CELL = 1280, 630, 20

    # Grid lines aligned to exact 20px lattice
    vlines = "".join(f"M{x} 0V{H}" for x in range(CELL, W, CELL))
    hlines = "".join(f"M0 {y}H{W}" for y in range(CELL, H, CELL))

    # Sylvester H_16 cross-stitch art aligned to the exact 20px lattice on the right half
    # Place 16x16 matrix (16*24=384? Keep exact 20px cell OR 22px? Using exact 20px cell:
    # 16*20 = 320px matrix -> wait: 16*24 = 384px fills 630px height with generous breathing room!
    # So use CELL = 24? Let's check: 1280 / 20 = 64 cols; 630 / 20 = 31.5. Better: 22? No, 20px matches banner!
    # Wait: on 630px height, a 20x20 grid with H_16 at 1 cell = 20px is 320px tall (y=160..480, centered!)
    # OR even cleaner: 24px lattice -> 16*24 = 384px tall (y=120..504, top margin=120, bottom=126),
    # 1280/24 -> anchor right edge to x=1224 (51*24), leaving 56px right margin!
    G = 24
    vlines = "".join(f"M{x} 0V{H}" for x in range(G, W, G))
    hlines = "".join(f"M0 {y}H{W}" for y in range(G, H, G))

    N = 16
    mat_right_col = 50  # right edge of H_16 at 50 * 24 = 1200 (80px right margin matching 80px left!)
    mat_left_col = mat_right_col - N  # col 34 -> x = 816
    mat_top_row = 5     # y = 120 .. 504 (384px tall, visually centered inside 630px!)
    half_full = 0.28 * G

    plus_d, minus_d = [], []
    for r in range(N):
        for c in range(N):
            cx = (mat_left_col + c) * G + G / 2.0
            cy = (mat_top_row + r) * G + G / 2.0
            p = _cross_stitch_path(cx, cy, half_full)
            if _sylvester_is_plus(r, c):
                plus_d.append(p)
            else:
                minus_d.append(p)

    # Scatter & 3 outliers dissolving into H_16 from the left (spread=5 leaves generous clean space for large legible copy)
    spread = 5
    rnd = _mulberry32(7)
    candidates: list[tuple[int, int, float]] = []
    for r in range(N):
        for d in range(2, spread + 2):
            f = 1.0 - (d - 2) / spread
            if rnd() < 0.55 * (f ** 1.8):
                candidates.append((mat_left_col - d, mat_top_row + r, f))
    outlier_idx: set[int] = set()
    while len(outlier_idx) < min(3, len(candidates)):
        outlier_idx.add(int(rnd() * len(candidates)))

    scatter_d, outlier_d = [], []
    for idx, (col, row, f) in enumerate(candidates):
        cx = col * G + G / 2.0
        cy = row * G + G / 2.0
        if idx in outlier_idx:
            outlier_d.append(_cross_stitch_path(cx, cy, half_full))
        else:
            scatter_d.append(_cross_stitch_path(cx, cy, half_full * (0.45 + 0.55 * f)))

    wordmark = _extract_wordmark_paths(repo_root)

    # Left-side Swiss editorial composition — large, high-contrast typography legible even at 480px mobile card width!
    X0 = 72
    elements: list[str] = [
        f'<rect width="{W}" height="{H}" fill="{BG}"/>',
        f'<path d="{vlines}{hlines}" stroke="{GRID_LATTICE}" stroke-opacity="0.065" mask="url(#gridmask)"/>',
        # Official LatrixLabs wordmark at top-left
        f'<g transform="translate({X0} 64) scale(0.24)" fill="{TEXT_PRIMARY}">\n{wordmark}\n</g>',
        # Sylvester H_16 cross-stitch matrix + scatter/outliers on the right
        f'<g fill="none" stroke-width="{0.23 * G:.2f}" stroke-linecap="round">',
        f'  <path d="{"".join(scatter_d)}" stroke="{C_AMBER}"/>',
        f'  <path d="{"".join(outlier_d)}" stroke="{C_CORAL}"/>',
        f'  <path d="{"".join(minus_d)}" stroke="{C_MINUS}"/>',
        f'  <path d="{"".join(plus_d)}" stroke="{C_BLUE}"/>',
        "</g>",
        # Hero title — Geist Variable 74px wght 540
        g.path("flash-hadamard", X0, 238, 74, family="sans", weight=540, tracking=-0.038, fill=TEXT_PRIMARY),
        # Clean, large 1-line subtitle (27px, high contrast)
        g.path("Fast CUDA Hadamard & 4-bit quantization", X0, 294, 27, family="sans", weight=400, tracking=-0.015, fill=TEXT_PRIMARY, opacity=0.80),
        # Subtle editorial hairline rule
        f'<path d="M{X0} 336H624" stroke="{TEXT_PRIMARY}" stroke-opacity="0.22" stroke-width="1"/>',
        # 2 spacious, high-contrast columns: LatrixLabs amber numbers (complementary to blue H_16!) + white unit
        g.path("4-BIT QUANTIZATION", X0, 376, 12.5, family="mono", weight=500, tracking=0.08, fill=TEXT_PRIMARY, opacity=0.58),
        g.path("4.6×", X0, 426, 48, family="sans", weight=600, tracking=-0.032, fill=C_AMBER),
        g.path("faster", X0 + g.measure("4.6×", 48, family="sans", weight=600, tracking=-0.032) + 9, 426, 30, family="sans", weight=450, tracking=-0.020, fill=TEXT_PRIMARY, opacity=0.88),
        g.path("vs NVIDIA TE 2.21", X0, 462, 19.5, family="sans", weight=500, tracking=-0.010, fill=TEXT_PRIMARY, opacity=0.92),
        g.path("2.3× vs FlashInfer 0.7.6", X0, 490, 17.5, family="sans", weight=400, tracking=-0.008, fill=TEXT_PRIMARY, opacity=0.72),
        g.path("HADAMARD TRANSFORM", X0 + 296, 376, 12.5, family="mono", weight=500, tracking=0.08, fill=TEXT_PRIMARY, opacity=0.58),
        g.path("5.1×", X0 + 296, 426, 48, family="sans", weight=600, tracking=-0.032, fill=C_AMBER),
        g.path("faster", X0 + 296 + g.measure("5.1×", 48, family="sans", weight=600, tracking=-0.032) + 9, 426, 30, family="sans", weight=450, tracking=-0.020, fill=TEXT_PRIMARY, opacity=0.88),
        g.path("vs Dao-AILab FHT", X0 + 296, 462, 19.5, family="sans", weight=500, tracking=-0.010, fill=TEXT_PRIMARY, opacity=0.92),
        g.path("1.8× vs Meta HadaCore", X0 + 296, 490, 17.5, family="sans", weight=400, tracking=-0.008, fill=TEXT_PRIMARY, opacity=0.72),
        # Crisp, legible footer (16px, high contrast — readable even in small previews)
        g.path(
            "RTX 3090–5090  ·  H100 · B200 · GB200  ·  Apache-2.0",
            X0,
            560,
            16,
            family="mono",
            weight=400,
            tracking=0.02,
            fill=TEXT_PRIMARY,
            opacity=0.70,
        ),
    ]

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" fill="none" role="img" aria-label="flash-hadamard by LatrixLabs">
<defs>
<linearGradient id="fade" x2="1" y2="0"><stop offset="0" stop-color="#fff" stop-opacity=".28"/><stop offset=".45" stop-color="#fff" stop-opacity=".55"/><stop offset=".72" stop-color="#fff"/></linearGradient>
<mask id="gridmask"><rect width="{W}" height="{H}" fill="url(#fade)"/></mask>
</defs>
{"".join(elements)}
</svg>
"""
    if out_svg is not None:
        out_svg.parent.mkdir(parents=True, exist_ok=True)
        out_svg.write_text(svg)
    _rasterize_svg(svg, out_png, width=1280)
    print(f"Wrote LatrixLabs OG card: {out_png} (1280x630)")


# ---------------------------------------------------------------------------
# 2. Zero-Strawman Blackwell Rivals Chart (LatrixLabs comparison-dark.svg DNA)
# ---------------------------------------------------------------------------
def render_blackwell_vs_rivals_svg(repo_root: Path, docs_svg: Path, launch_png: Path | None) -> None:
    cg_gb = _load_json(repo_root / "benchmarks/qwen4_35b_a3b/rivals_cg_gb200.json")
    cg_5090 = _load_json(repo_root / "benchmarks/qwen4_35b_a3b/rivals_cg_rtx5090.json")
    tc_gb = _load_json(repo_root / "benchmarks/qwen4_35b_a3b/rivals_cg_trackc_gb200.json")
    tc_5090 = _load_json(repo_root / "benchmarks/qwen4_35b_a3b/rivals_cg_trackc_rtx5090.json")
    if not (cg_gb and cg_5090 and tc_gb and tc_5090):
        return

    g = GeistOutliner(repo_root)
    W, H = 1040, 526
    parts: list[str] = [f'<rect width="{W}" height="{H}" fill="{BG}"/>']

    # Header (punchy, high contrast, readable in 1 second)
    parts.append(g.path("Up to 4.6× faster than NVIDIA TE & 2.3× faster than FlashInfer", 32, 42, 20, weight=540, tracking=-0.02))
    parts.append(
        g.path(
            "GB200 & RTX 5090 · pure GPU time in CUDA Graphs · pre-quantized 4-bit weights",
            32, 66, 13.5, weight=400, opacity=0.76,
        )
    )

    # Inline top legend (clean dots/bars, zero boxes)
    lx = 32
    ly = 94
    legend_items = [
        (C_BLUE, "flash-hadamard (Hadamard + 4/6)"),
        (C_PURPLE, "flash-hadamard MXFP4"),
        (C_AMBER, "Unfused Triton / FlashInfer (+ H16)"),
        (C_CORAL, "NVIDIA TE 2.21 4/6 (no RHT)"),
    ]
    for col, lbl in legend_items:
        parts.append(f'<rect x="{lx:.1f}" y="{ly - 8.5:.1f}" width="11" height="9" rx="2" fill="{col}"/>')
        parts.append(g.path(lbl, lx + 16, ly, 12.2, weight=400, opacity=0.90))
        lx += 16 + g.measure(lbl, 12.2, weight=400) + 20

    # --- LEFT PANEL: Fused FP4 4/6 Producers (us, lower is better) ---
    p5090 = next(r["timings_us"] for r in cg_5090["producers_cg"] if r["K"] == 4096)
    pgb = next(r["timings_us"] for r in cg_gb["producers_cg"] if r["K"] == 4096)
    ops = [
        ("Dense 4K NVFP4 4/6", "RTX 5090", p5090["fh_h16_nvfp4_4o6_mse"], p5090["unfused_h16_plus_flashinfer_4o6"], p5090["te_nvfp4_no_rht_4o6_mse"]),
        ("Dense 4K NVFP4 4/6", "GB200", pgb["fh_h16_nvfp4_4o6_mse"], pgb["unfused_h16_plus_flashinfer_4o6"], pgb["te_nvfp4_no_rht_4o6_mse"]),
        ("MoE Gather+SwiGLU", "RTX 5090", tc_5090["c1_moe_nvfp4_cg"]["fh_single_pass"], tc_5090["c1_moe_nvfp4_cg"]["compiled_moe_plus_fh"], tc_5090["c1_moe_nvfp4_cg"]["compiled_moe_plus_te_4o6_no_rht"]),
        ("MoE Gather+SwiGLU", "GB200", tc_gb["c1_moe_nvfp4_cg"]["fh_single_pass"], tc_gb["c1_moe_nvfp4_cg"]["compiled_moe_plus_fh"], tc_gb["c1_moe_nvfp4_cg"]["compiled_moe_plus_te_4o6_no_rht"]),
        ("RoPE+H256 KV-Cache", "RTX 5090", tc_5090["c2_rope_nvfp4_cg"]["fh_single_pass_h256"], tc_5090["c2_rope_nvfp4_cg"]["compiled_rope_plus_flashinfer_4o6_no_had"], tc_5090["c2_rope_nvfp4_cg"]["compiled_rope_plus_te_4o6_no_rht"]),
        ("RoPE+H256 KV-Cache", "GB200", tc_gb["c2_rope_nvfp4_cg"]["fh_single_pass_h256"], tc_gb["c2_rope_nvfp4_cg"]["compiled_rope_plus_flashinfer_4o6_no_had"], tc_gb["c2_rope_nvfp4_cg"]["compiled_rope_plus_te_4o6_no_rht"]),
    ]

    t_left = "Fused FP4 4/6 producers"
    parts.append(g.path(t_left, 32, 130, 13.5, weight=500))
    parts.append(g.path("µs, lower is better", 32 + g.measure(t_left, 13.5, weight=500) + 10, 130, 12, weight=400, opacity=0.50))

    x0_l, x1_l = 178.0, 492.0
    xmax_l = 90.0
    y_top_l, y_bot_l = 148.0, 444.0

    # Vertical hairline grid
    for tick in (0, 20, 40, 60, 80):
        tx = x0_l + (tick / xmax_l) * (x1_l - x0_l)
        parts.append(f'<path d="M{tx:.1f} {y_top_l:.1f}V{y_bot_l:.1f}" stroke="#ffffff" stroke-opacity="{0.18 if tick == 0 else 0.08}" stroke-width="1"/>')
        parts.append(g.path(f"{tick}", tx, y_bot_l + 18, 10.5, family="mono", opacity=0.50, anchor="middle"))
    parts.append(g.path("Latency (µs)", (x0_l + x1_l) / 2, y_bot_l + 36, 11, opacity=0.55, anchor="middle"))

    row_step = (y_bot_l - y_top_l) / len(ops)
    bar_h = 9.5
    for idx, (op_name, gpu_name, v_fh, v_fi, v_te) in enumerate(ops):
        yc = y_top_l + (idx + 0.5) * row_step
        parts.append(g.path(op_name, x0_l - 12, yc - 2, 12.0, weight=500, opacity=0.94, anchor="end"))
        parts.append(g.path(gpu_name, x0_l - 12, yc + 13, 11.0, family="mono", opacity=0.68, anchor="end"))

        for dy, val, col, show_mult in [
            (-bar_h - 1.5, v_fh, C_BLUE, False),
            (0.0, v_fi, C_AMBER, True),
            (bar_h + 1.5, v_te, C_CORAL, True),
        ]:
            bw = max(2.0, (val / xmax_l) * (x1_l - x0_l))
            by = yc + dy - bar_h / 2.0
            parts.append(f'<rect x="{x0_l:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" rx="2" fill="{col}"/>')
            lbl = f"{val:.1f} µs" if not show_mult else f"{val:.1f} ({val / v_fh:.1f}×)"
            parts.append(
                g.path(
                    lbl, x0_l + bw + 6, by + bar_h - 0.8, 10.6, family="mono",
                    weight=500 if not show_mult else 400, fill=col if not show_mult else TEXT_PRIMARY,
                    opacity=0.98 if not show_mult else 0.78,
                )
            )

    # Subtle vertical divider between left and right panels
    parts.append('<path d="M560 116V484" stroke="#ffffff" stroke-opacity="0.08" stroke-width="1"/>')

    # --- RIGHT PANEL: Pre-Quantized End-to-End FP4 Linear (Speedup vs BF16, higher is better) ---
    t_right = "End-to-end pre-quantized linear"
    parts.append(g.path(t_right, 590, 130, 13.5, weight=500))
    parts.append(g.path("speedup vs BF16 (higher is better)", 590 + g.measure(t_right, 13.5, weight=500) + 10, 130, 11.8, weight=400, opacity=0.50))

    gb_q4 = cg_gb["e2e_linear_cg"][0]["timings_us"]
    gb_8k = cg_gb["e2e_linear_cg"][2]["timings_us"]
    r5_q4 = cg_5090["e2e_linear_cg"][0]["timings_us"]
    r5_8k = cg_5090["e2e_linear_cg"][2]["timings_us"]

    groups = [
        ("GB200", "Qwen4 2K", [
            (gb_q4["bf16_linear"] / gb_q4["te_linear_nvfp4_4o6_prequant"], C_CORAL),
            (gb_q4["bf16_linear"] / gb_q4["te_linear_nvfp4_rht_prequant"], "#94a3b8"),
            (gb_q4["bf16_linear"] / gb_q4["fh_nvfp4_h16_4o6_linear"], C_BLUE),
            (gb_q4["bf16_linear"] / gb_q4["fh_mxfp4_h32_linear"], C_PURPLE),
        ]),
        ("GB200", "Dense 8K", [
            (gb_8k["bf16_linear"] / gb_8k["te_linear_nvfp4_4o6_prequant"], C_CORAL),
            (gb_8k["bf16_linear"] / gb_8k["te_linear_nvfp4_rht_prequant"], "#94a3b8"),
            (gb_8k["bf16_linear"] / gb_8k["fh_nvfp4_h16_4o6_linear"], C_BLUE),
            (gb_8k["bf16_linear"] / gb_8k["fh_mxfp4_h32_linear"], C_PURPLE),
        ]),
        ("RTX 5090", "Qwen4 2K", [
            (r5_q4["bf16_linear"] / r5_q4["te_linear_nvfp4_4o6_prequant"], C_CORAL),
            (r5_q4["bf16_linear"] / r5_q4["te_linear_nvfp4_rht_prequant"], "#94a3b8"),
            (r5_q4["bf16_linear"] / r5_q4["fh_nvfp4_h16_4o6_linear"], C_BLUE),
        ]),
        ("RTX 5090", "Dense 8K", [
            (r5_8k["bf16_linear"] / r5_8k["te_linear_nvfp4_4o6_prequant"], C_CORAL),
            (r5_8k["bf16_linear"] / r5_8k["te_linear_nvfp4_rht_prequant"], "#94a3b8"),
            (r5_8k["bf16_linear"] / r5_8k["fh_nvfp4_h16_4o6_linear"], C_BLUE),
        ]),
    ]

    x0_r, x1_r = 620.0, 1008.0
    y_top_r, y_bot_r = 166.0, 424.0
    ymax_r = 4.5

    # Horizontal hairline grid + 1.0x BF16 reference dashed line
    for tick in (0, 1, 2, 3, 4):
        ty = y_bot_r - (tick / ymax_r) * (y_bot_r - y_top_r)
        if tick == 1:
            parts.append(f'<path d="M{x0_r:.1f} {ty:.1f}H{x1_r:.1f}" stroke="{TEXT_PRIMARY}" stroke-opacity="0.35" stroke-width="1" stroke-dasharray="4 3"/>')
        else:
            parts.append(f'<path d="M{x0_r:.1f} {ty:.1f}H{x1_r:.1f}" stroke="#ffffff" stroke-opacity="{0.18 if tick == 0 else 0.08}" stroke-width="1"/>')
        parts.append(g.path(f"{tick}×", x0_r - 10, ty + 3.5, 10.5, family="mono", opacity=0.52, anchor="end"))

    # Small inline note for grey bar (TE rowwise RTN, no RHT/4/6)
    parts.append(f'<rect x="620" y="150" width="9" height="7" rx="1.5" fill="#94a3b8"/>')
    parts.append(g.path("TE 2.21 RTN (no 4/6)", 634, 157, 10.5, opacity=0.65))
    parts.append(f'<path d="M775 153.5H795" stroke="{TEXT_PRIMARY}" stroke-opacity="0.45" stroke-width="1.2" stroke-dasharray="4 3"/>')
    parts.append(g.path("BF16 F.linear (1.0×)", 801, 157, 10.5, opacity=0.55))

    grp_w = (x1_r - x0_r) / len(groups)
    bw_r = 17.5
    gap_r = 3.5
    for gi, (g_top, g_bot, bars) in enumerate(groups):
        xc = x0_r + (gi + 0.5) * grp_w
        total_bw = len(bars) * bw_r + (len(bars) - 1) * gap_r
        bx0 = xc - total_bw / 2.0
        for bi, (val, col) in enumerate(bars):
            bx = bx0 + bi * (bw_r + gap_r)
            bh = (val / ymax_r) * (y_bot_r - y_top_r)
            by = y_bot_r - bh
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw_r:.1f}" height="{bh:.1f}" rx="2.5" fill="{col}"/>')
            is_ours = col in (C_BLUE, C_PURPLE)
            # Subtle black pill behind label if near the 1.0x dashed line so digits stay razor-sharp
            if 0.72 <= val <= 1.08:
                parts.append(f'<rect x="{bx - 2.5:.1f}" y="{by - 15.0:.1f}" width="{bw_r + 5.0:.1f}" height="12.0" rx="2" fill="{BG}"/>')
            parts.append(
                g.path(
                    f"{val:.2f}", bx + bw_r / 2.0, by - 5, 9.6, family="mono",
                    weight=500 if is_ours else 400, fill=col if is_ours else TEXT_PRIMARY,
                    opacity=0.98 if is_ours else 0.76, anchor="middle",
                )
            )
        parts.append(g.path(g_top, xc, y_bot_r + 19, 12.0, weight=500, opacity=0.94, anchor="middle"))
        parts.append(g.path(g_bot, xc, y_bot_r + 35, 11.0, family="mono", opacity=0.68, anchor="middle"))

    # Footer note (legible contrast)
    parts.append(
        g.path(
            "NVIDIA TE 2.21 cannot combine RHT + 4/6 and fails on M<16 decode · FlashInfer 0.7.6 has no Hadamard fusion.",
            32, H - 14, 11.2, family="mono", opacity=0.64,
        )
    )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" fill="none" role="img" aria-label="Zero-strawman Blackwell benchmark comparing flash-hadamard against NVIDIA TransformerEngine 2.21 and FlashInfer 0.7.6">
<defs><clipPath id="card"><rect width="{W}" height="{H}" rx="12"/></clipPath></defs>
<g clip-path="url(#card)">
{"".join(parts)}
<rect width="{W}" height="{H}" rx="12" stroke="{BORDER}" stroke-width="1.5"/>
</g>
</svg>
"""
    docs_svg.parent.mkdir(parents=True, exist_ok=True)
    docs_svg.write_text(svg)
    if launch_png is not None:
        _rasterize_svg(svg, launch_png, zoom=2.0)
    print(f"Wrote LatrixLabs Blackwell rivals chart: {docs_svg}" + (f" & {launch_png}" if launch_png else ""))


# ---------------------------------------------------------------------------
# 3. Native Blackwell Qwen4-35B-A3B PPL & 40-Layer Outlier Chart
# ---------------------------------------------------------------------------
def render_qwen4_ppl_svg(repo_root: Path, docs_svg: Path, launch_png: Path | None) -> None:
    full_gb = _load_json(repo_root / "benchmarks/qwen4_35b_a3b/full_gb200.json")
    full_5090 = _load_json(repo_root / "benchmarks/qwen4_35b_a3b/full_rtx5090.json")
    outliers_gh = _load_json(repo_root / "benchmarks/qwen4_35b_a3b/outliers_gh200.json")
    if not full_gb:
        return

    fm = full_gb["full_model"]
    ablation = list(fm["ablation"])
    if full_5090:
        best5090 = next((r for r in full_5090["full_model"]["ablation"] if r["config"] == "nvfp4_h16_4o6"), None)
        if best5090:
            c = dict(best5090)
            c["config"] = "rtx5090_nvfp4_h16_4o6"
            ablation.append(c)

    g = GeistOutliner(repo_root)
    W, H = 1040, 490
    parts: list[str] = [f'<rect width="{W}" height="{H}" fill="{BG}"/>']

    parts.append(g.path("Qwen4-35B-A3B in 4-bit: 66% less error, 23.6 GiB peak on 1× RTX 5090", 32, 42, 20, weight=540, tracking=-0.02))
    parts.append(
        g.path(
            "All 40 layers (10,240 experts) · 32K WikiText-2 tokens · native GB200 & RTX 5090 4-bit hardware",
            32, 66, 13.5, weight=400, opacity=0.76,
        )
    )

    # --- LEFT PANEL: WikiText-2 PPL Ablation ---
    t_ppl = "WikiText-2 perplexity"
    parts.append(g.path(t_ppl, 32, 102, 13.5, weight=500))
    parts.append(g.path("lower is better", 32 + g.measure(t_ppl, 13.5, weight=500) + 10, 102, 12, opacity=0.50))

    labels_map = {
        "bf16": ("BF16 reference", "104.8 GiB", "#64748b"),
        "mxfp4_b0": ("MXFP4 unrotated", "tcgen05", C_CORAL),
        "mxfp4_h32": ("MXFP4 + Block-H32", "-58% loss", C_PURPLE),
        "mxfp4_h128": ("MXFP4 + Block-H128", "-66% loss", C_BLUE),
        "nvfp4_b0_rtn": ("NVFP4 RTN unrotated", "tcgen05", C_CORAL),
        "nvfp4_b0_4o6": ("NVFP4 4/6 unrotated", "KL -17%", C_AMBER),
        "nvfp4_h16_rtn": ("NVFP4 RTN + H16", "tcgen05", "#475569"),
        "nvfp4_h16_4o6": ("NVFP4 4/6 + H16", "tcgen05", "#475569"),
        "rtx5090_nvfp4_h16_4o6": ("RTX 5090 NVFP4 H16+4/6", "23.6 GiB", C_TEAL),
    }

    bf16_ppl = next(r["ppl"] for r in ablation if r["config"] == "bf16")
    x0_l, x1_l = 196.0, 456.0
    x_min_p, x_max_p = 7.10, 7.36
    y_top_l, y_bot_l = 122.0, 434.0

    for tick in (7.10, 7.15, 7.20, 7.25, 7.30, 7.35):
        tx = x0_l + (tick - x_min_p) / (x_max_p - x_min_p) * (x1_l - x0_l)
        parts.append(f'<path d="M{tx:.1f} {y_top_l:.1f}V{y_bot_l:.1f}" stroke="#ffffff" stroke-opacity="0.08" stroke-width="1"/>')
        parts.append(g.path(f"{tick:.2f}", tx, y_bot_l + 18, 10.2, family="mono", opacity=0.48, anchor="middle"))

    # BF16 vertical dashed reference
    x_bf = x0_l + (bf16_ppl - x_min_p) / (x_max_p - x_min_p) * (x1_l - x0_l)
    parts.append(f'<path d="M{x_bf:.1f} {y_top_l:.1f}V{y_bot_l:.1f}" stroke="{TEXT_PRIMARY}" stroke-opacity="0.38" stroke-width="1" stroke-dasharray="4 3"/>')

    step_l = (y_bot_l - y_top_l) / len(ablation)
    bh_l = 16.0
    for idx, r in enumerate(ablation):
        cfg = r["config"]
        name, tag, col = labels_map.get(cfg, (cfg, "", C_BLUE))
        yc = y_top_l + (idx + 0.5) * step_l
        p = r["ppl"]
        bw = max(4.0, (p - x_min_p) / (x_max_p - x_min_p) * (x1_l - x0_l))
        is_hi = cfg in ("mxfp4_h128", "rtx5090_nvfp4_h16_4o6")
        parts.append(g.path(name, x0_l - 12, yc + 3.8, 11.8, weight=500 if is_hi else 400, opacity=0.98 if is_hi else 0.86, anchor="end"))
        parts.append(f'<rect x="{x0_l:.1f}" y="{yc - bh_l / 2:.1f}" width="{bw:.1f}" height="{bh_l:.1f}" rx="2.5" fill="{col}"/>')
        dp = p - bf16_ppl
        val_txt = f"{p:.3f}" if cfg == "bf16" else f"{p:.3f} ({dp:+.3f})"
        parts.append(
            g.path(
                val_txt, x0_l + bw + 7, yc + 3.8, 10.6, family="mono",
                weight=500 if is_hi else 400, fill=col if is_hi else TEXT_PRIMARY,
                opacity=0.98 if is_hi else 0.80,
            )
        )
    parts.append(g.path("WikiText-2 Perplexity", (x0_l + x1_l) / 2, y_bot_l + 36, 11, opacity=0.55, anchor="middle"))

    # Divider
    parts.append('<path d="M566 94V462" stroke="#ffffff" stroke-opacity="0.08" stroke-width="1"/>')

    # --- RIGHT PANEL: 40-Layer SwiGLU Outlier Suppression (fixed per-layer GH200 BF16 profile) ---
    oa = outliers_gh["outlier_analysis"] if outliers_gh else fm["outlier_analysis"]
    pl = oa["per_layer"]
    raw_max = oa["moe_swiglu_512"]["raw_max_over_rms"]["max"]
    h128_max = oa["moe_swiglu_512"]["h128_max_over_rms"]["max"]

    parts.append(g.path("MoE SwiGLU outlier crest factor", 596, 102, 13.5, weight=500))
    parts.append(g.path("peak / RMS across 40 layers", 812, 102, 12, opacity=0.50))

    # Inline legend
    lx_r, ly_r = 596.0, 126.0
    for col, lbl in [(C_CORAL, f"Raw (max {raw_max:.1f}×)"), (C_AMBER, "H16"), (C_PURPLE, "H32"), (C_TEAL, f"H128 (max {h128_max:.1f}×)")]:
        parts.append(f'<path d="M{lx_r:.1f} {ly_r - 3.5:.1f}H{lx_r + 14:.1f}" stroke="{col}" stroke-width="2"/>')
        parts.append(f'<circle cx="{lx_r + 7:.1f}" cy="{ly_r - 3.5:.1f}" r="2.6" fill="{col}"/>')
        parts.append(g.path(lbl, lx_r + 19, ly_r, 10.8, opacity=0.80))
        lx_r += 19 + g.measure(lbl, 10.8) + 16

    x0_r, x1_r = 630.0, 1008.0
    y_top_r, y_bot_r = 148.0, 434.0
    ymax_r = 140.0

    for tick in (0, 20, 40, 60, 80, 100, 120, 140):
        ty = y_bot_r - (tick / ymax_r) * (y_bot_r - y_top_r)
        parts.append(f'<path d="M{x0_r:.1f} {ty:.1f}H{x1_r:.1f}" stroke="#ffffff" stroke-opacity="{0.18 if tick == 0 else 0.08}" stroke-width="1"/>')
        parts.append(g.path(f"{tick}×", x0_r - 8, ty + 3.5, 10.2, family="mono", opacity=0.48, anchor="end"))

    for lt in (0, 5, 10, 15, 20, 25, 30, 35, 39):
        tx = x0_r + (lt / 39.0) * (x1_r - x0_r)
        parts.append(g.path(f"{lt}", tx, y_bot_r + 18, 10.2, family="mono", opacity=0.48, anchor="middle"))
    parts.append(g.path("Transformer layer index (0..39)", (x0_r + x1_r) / 2, y_bot_r + 36, 11, opacity=0.55, anchor="middle"))

    series = [
        ("raw_max_over_rms", C_CORAL, 1.9),
        ("h16_max_over_rms", C_AMBER, 1.4),
        ("h32_max_over_rms", C_PURPLE, 1.4),
        ("h128_max_over_rms", C_TEAL, 1.8),
    ]
    for key, col, sw in series:
        pts = []
        circles = []
        for row in pl:
            px = x0_r + (row["layer"] / 39.0) * (x1_r - x0_r)
            py = y_bot_r - (row["moe_swiglu_512"][key] / ymax_r) * (y_bot_r - y_top_r)
            pts.append(f"{px:.1f},{py:.1f}")
            if key in ("raw_max_over_rms", "h128_max_over_rms"):
                circles.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="2.2" fill="{col}" stroke="{BG}" stroke-width="0.8"/>')
        parts.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{col}" stroke-width="{sw}"/>')
        parts.extend(circles)

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" fill="none" role="img" aria-label="Native Blackwell Qwen4-35B-A3B WikiText-2 perplexity ablation and 40-layer SwiGLU outlier suppression">
<defs><clipPath id="card"><rect width="{W}" height="{H}" rx="12"/></clipPath></defs>
<g clip-path="url(#card)">
{"".join(parts)}
<rect width="{W}" height="{H}" rx="12" stroke="{BORDER}" stroke-width="1.5"/>
</g>
</svg>
"""
    docs_svg.parent.mkdir(parents=True, exist_ok=True)
    docs_svg.write_text(svg)
    if launch_png is not None:
        _rasterize_svg(svg, launch_png, zoom=2.0)
    print(f"Wrote LatrixLabs Qwen4 PPL chart: {docs_svg}" + (f" & {launch_png}" if launch_png else ""))


# ---------------------------------------------------------------------------
# 4. Non-Power-of-Two (12N..40N) Silent Autograd Bug Proof (LatrixLabs DNA)
# ---------------------------------------------------------------------------
def render_autograd_svg(repo_root: Path, docs_svg: Path, launch_png: Path | None) -> None:
    data = _load_json(repo_root / "benchmarks/qwen4_35b_a3b/autograd_verify.json")
    if not data:
        return

    g = GeistOutliner(repo_root)
    W, H = 1040, 440
    parts: list[str] = [f'<rect width="{W}" height="{H}" fill="{BG}"/>']

    parts.append(g.path("Silent gradient bug in fast-hadamard-transform (Llama-3 width 14336)", 32, 42, 20, weight=540, tracking=-0.02))
    parts.append(
        g.path(
            "Dao FHT diverges to 5.3e+11 on asymmetric 20N/28N/40N · flash-hadamard converges to 9.1e-15",
            32, 66, 13.5, opacity=0.76,
        )
    )

    # Inline legend
    lx, ly = 32.0, 90.0
    for col, lbl in [(C_BLUE, "flash-hadamard (exact H^T · grad cos +1.000)"), (C_CORAL, "Dao-AILab FHT (applies H · grad cos -0.496)")]:
        parts.append(f'<rect x="{lx:.1f}" y="{ly - 7.5:.1f}" width="10" height="8" rx="2" fill="{col}"/>')
        parts.append(g.path(lbl, lx + 15, ly, 11.5, opacity=0.84))
        lx += 15 + g.measure(lbl, 11.5) + 26

    # --- LEFT PANEL: Adjoint check (log scale 1e-10 .. 1e2) ---
    parts.append(g.path("Relative adjoint error (FP32, log)", 32, 128, 13.2, weight=500))

    rows = data["adjoint_checks"]
    x0_l, x1_l = 160.0, 490.0
    y_top_l, y_bot_l = 148.0, 384.0
    lo_exp, hi_exp = -10.0, 2.0

    def _lx(val: float) -> float:
        e = max(lo_exp, min(hi_exp, math.log10(max(val, 1e-10))))
        return x0_l + (e - lo_exp) / (hi_exp - lo_exp) * (x1_l - x0_l)

    for exp in (-10, -8, -6, -4, -2, 0, 2):
        tx = _lx(10.0 ** exp)
        if exp == -4:
            parts.append(f'<path d="M{tx:.1f} {y_top_l:.1f}V{y_bot_l:.1f}" stroke="{C_TEAL}" stroke-opacity="0.55" stroke-width="1" stroke-dasharray="4 3"/>')
            parts.append(g.path("PASS", tx - 4, y_top_l + 10, 9.2, family="mono", fill=C_TEAL, anchor="end"))
        else:
            parts.append(f'<path d="M{tx:.1f} {y_top_l:.1f}V{y_bot_l:.1f}" stroke="#ffffff" stroke-opacity="0.08" stroke-width="1"/>')
        parts.append(g.path(f"1e{exp}", tx, y_bot_l + 18, 9.8, family="mono", opacity=0.48, anchor="middle"))

    step_l = (y_bot_l - y_top_l) / len(rows)
    bh = 12.0
    for idx, r in enumerate(rows):
        yc = y_top_l + (idx + 0.5) * step_l
        base_lbl = r["label"].replace(" (Llama-3 8B)", "")
        lbl = f"{base_lbl} ({r['dim']})"
        parts.append(g.path(lbl, x0_l - 12, yc + 3.5, 10.6, family="mono", opacity=0.84, anchor="end"))
        fe = max(r["flash_hadamard_adjoint_err"], 1e-10)
        de = max(r["dao_fht_adjoint_err"] or 1e-10, 1e-10)
        for dy, val, col in [(-bh / 2 - 1.5, fe, C_BLUE), (bh / 2 + 1.5, de, C_CORAL)]:
            x_end = _lx(val)
            bw = max(3.0, x_end - x0_l)
            parts.append(f'<rect x="{x0_l:.1f}" y="{yc + dy - bh / 2:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="2" fill="{col}"/>')
            txt = f"{val:.1e}" if val < 0.01 else f"{val:.2f}"
            parts.append(g.path(txt, x0_l + bw + 6, yc + dy + 3.2, 9.2, family="mono", fill=col, opacity=0.92))

    # Divider
    parts.append('<path d="M556 112V412" stroke="#ffffff" stroke-opacity="0.08" stroke-width="1"/>')

    # --- RIGHT PANEL: SGD Loss Curve on Llama-3 28N = 14336 ---
    parts.append(g.path("SGD optimization on 28N = 14336 (Llama-3 MLP)", 586, 128, 13.2, weight=500))
    opt = data["optimization_28N_14336"]
    fh_curve = opt["flash_hadamard"]["loss_curve"]
    dao_curve = opt["dao_fht"]["loss_curve"]

    x0_r, x1_r = 636.0, 1008.0
    y_top_r, y_bot_r = 148.0, 384.0
    y_lo, y_hi = -16.0, 14.0

    def _ry(v: float) -> float:
        e = max(y_lo, min(y_hi, math.log10(max(v, 1e-16))))
        return y_bot_r - (e - y_lo) / (y_hi - y_lo) * (y_bot_r - y_top_r)

    for exp in (-15, -10, -5, 0, 5, 10):
        ty = _ry(10.0 ** exp)
        parts.append(f'<path d="M{x0_r:.1f} {ty:.1f}H{x1_r:.1f}" stroke="#ffffff" stroke-opacity="{0.20 if exp == 0 else 0.08}" stroke-width="1"/>')
        parts.append(g.path(f"1e{exp}", x0_r - 8, ty + 3.2, 9.8, family="mono", opacity=0.48, anchor="end"))

    n_steps = len(fh_curve) - 1
    for st in (0, 10, 20, 30, 40):
        tx = x0_r + (st / n_steps) * (x1_r - x0_r)
        parts.append(g.path(f"{st}", tx, y_bot_r + 18, 9.8, family="mono", opacity=0.48, anchor="middle"))
    parts.append(g.path("SGD step", (x0_r + x1_r) / 2, y_bot_r + 36, 11, opacity=0.55, anchor="middle"))

    fh_pts = " ".join(f"{x0_r + (i / n_steps) * (x1_r - x0_r):.1f},{_ry(v):.1f}" for i, v in enumerate(fh_curve))
    dao_pts = " ".join(f"{x0_r + (i / n_steps) * (x1_r - x0_r):.1f},{_ry(v):.1f}" for i, v in enumerate(dao_curve))
    parts.append(f'<polyline points="{dao_pts}" fill="none" stroke="{C_CORAL}" stroke-width="2.2" stroke-dasharray="6 4"/>')
    parts.append(f'<polyline points="{fh_pts}" fill="none" stroke="{C_BLUE}" stroke-width="2.4"/>')

    # Clean endpoint dots + labels (zero cluttered arrows!)
    parts.append(f'<circle cx="{x1_r:.1f}" cy="{_ry(fh_curve[-1]):.1f}" r="3.5" fill="{C_BLUE}"/>')
    parts.append(g.path(f"{fh_curve[-1]:.1e}", x1_r - 6, _ry(fh_curve[-1]) - 10, 10.2, family="mono", weight=500, fill=C_BLUE, anchor="end"))
    parts.append(f'<circle cx="{x1_r:.1f}" cy="{_ry(dao_curve[-1]):.1f}" r="3.5" fill="{C_CORAL}"/>')
    parts.append(g.path(f"{dao_curve[-1]:.1e}", x1_r - 8, _ry(dao_curve[-1]) - 10, 10.2, family="mono", weight=500, fill=C_CORAL, anchor="end"))

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" fill="none" role="img" aria-label="Non-power-of-two 12N to 40N autograd adjoint check and Llama-3 28N optimization convergence">
<defs><clipPath id="card"><rect width="{W}" height="{H}" rx="12"/></clipPath></defs>
<g clip-path="url(#card)">
{"".join(parts)}
<rect width="{W}" height="{H}" rx="12" stroke="{BORDER}" stroke-width="1.5"/>
</g>
</svg>
"""
    docs_svg.parent.mkdir(parents=True, exist_ok=True)
    docs_svg.write_text(svg)
    if launch_png is not None:
        _rasterize_svg(svg, launch_png, zoom=2.0)
    print(f"Wrote LatrixLabs autograd chart: {docs_svg}" + (f" & {launch_png}" if launch_png else ""))


def main() -> None:
    parser = argparse.ArgumentParser(description="Render LatrixLabs-native OG card and benchmark SVG/PNG charts.")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument(
        "--launch-dir",
        type=Path,
        default=None,
        help="Optional directory to also emit 2x retina PNGs for X / HN / Reddit posts.",
    )
    args = parser.parse_args()

    root = args.repo_root
    charts = root / "docs/source/_static/charts"
    ld = args.launch_dir

    render_og_card(root, root / "docs/source/public/og-card.png")
    if ld is not None:
        comp_svg = (root / "docs/source/_static/readme/comparison-dark.svg").read_text()
        _rasterize_svg(comp_svg, ld / "01_b200_h100_a100_3way.png", zoom=2.0)
        print(f"Wrote official 3-way PNG: {ld / '01_b200_h100_a100_3way.png'}")

    render_blackwell_vs_rivals_svg(
        root,
        charts / "blackwell_vs_rivals.svg",
        (ld / "02_blackwell_vs_rivals.png") if ld is not None else None,
    )
    render_qwen4_ppl_svg(
        root,
        charts / "qwen4_ppl_outliers.svg",
        (ld / "03_qwen4_ppl_and_outliers.png") if ld is not None else None,
    )
    render_autograd_svg(
        root,
        charts / "autograd_28n_proof.svg",
        (ld / "04_dao_autograd_bug.png") if ld is not None else None,
    )


if __name__ == "__main__":
    main()
