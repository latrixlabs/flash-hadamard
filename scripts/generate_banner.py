#!/usr/bin/env python3
"""Draw the README banner and the matching illustration for the documentation hero."""

from __future__ import annotations

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

from brand import ROOT, STATIC, THEMES, GeistOutliner, Palette, shades, svg


def transform_art(t: Palette) -> str:
    """A Sylvester H16 matrix between the four butterfly stages of its fast transform."""
    art = [
        shades(t.ink, 4, "matrix"),
        '<defs><linearGradient id="wires" gradientUnits="userSpaceOnUse" x1="42" x2="638">'
        + "".join(
            f'<stop offset="{x}" stop-color="{t.ink}" stop-opacity="{a}"/>'
            for x, a in [(0, 0.18), (0.29, 0.78), (0.71, 0.78), (1, 0.18)]
        )
        + "</linearGradient></defs>",
    ]
    dots = "".join(f"M{x} {y}h2v2h-2Z" for x in range(20, 680, 20) for y in range(10, 420, 20))
    art.append(f'<path fill="{t.ink}" opacity=".12" d="{dots}"/>')
    wires, nodes = [], []
    for x1, x2, pitch, stride in [(44, 122, 22, 1), (212, 122, 16, 4), (468, 558, 16, 8), (636, 558, 22, 2)]:
        handle = (x2 - x1) * 0.46
        for i in range(16):
            y = 210 + (i - 7.5) * pitch
            for j in (i, i ^ stride):
                target = 210 + (j - 7.5) * 12
                wires.append(f"M{x1} {y:g}C{x1 + handle:g} {y:g} {x2 - handle:g} {target:g} {x2} {target:g}")
            if pitch == 22:
                nodes.append(f"M{x1 - 6} {y - 6:g}h12v12h-12Z")
                nodes.append(f"M{x2 - 5} {205 + (i - 7.5) * 12:g}h10v10h-10Z")
    # A solid square means +1; a one-quarter Bayer fill means -1.
    cells = "".join(
        f"M{x * 16} {y * 16}h16v16h-16Z" for y in range(16) for x in range(16) if (x & y).bit_count() % 2 == 0
    )
    art += [
        f'<path d="{"".join(wires)}" stroke="url(#wires)" stroke-width="1.6"/>',
        f'<path d="{"".join(nodes)}" fill="url(#wires)" stroke="{t.bg}" stroke-width="1.5"/>',
        '<g transform="translate(212 82)" shape-rendering="crispEdges">',
        f'<rect width="256" height="256" fill="{t.bg}"/>',
        '<rect width="256" height="256" fill="url(#matrix1)"/>',
        f'<path d="{cells}" fill="{t.ink}"/></g>',
    ]
    return "\n".join(art)


def banner(g: GeistOutliner, t: Palette, wordmark: Path, height: int = 420) -> str:
    paths = "".join(f'<path d="{p.attrib["d"]}"/>' for p in ET.parse(wordmark).iterfind(".//{*}path"))
    if not paths:
        raise ValueError("Expected a vector wordmark with path elements")
    parts = [
        f'<g transform="translate(0 {(height - 420) // 2})">',
        f'<g transform="translate(600 0)">{transform_art(t)}</g>',
        f'<g transform="translate(64 52) scale(.17)" fill="{t.fg}" fill-rule="evenodd">{paths}</g>',
        g.path("flash-hadamard", 61, 210, 76, weight=540, tracking=-0.058, fill=t.fg),
        g.path("CUDA Hadamard transforms with fused FP8,", 64, 274, 25, tracking=-0.023, fill=t.dim),
        g.path("MXFP4 and NVFP4 quantization.", 64, 308, 25, tracking=-0.023, fill=t.dim),
        shades(t.ink),
        *[
            f'<rect x="{64 + i * 21}" y="354" width="16" height="16" fill="{fill}"/>'
            for i, fill in enumerate(["url(#shade1)", "url(#shade2)", "url(#shade3)", t.ink])
        ],
        g.path("Computation", 160, 369, 20, weight=500, fill=t.ink),
        "</g>",
    ]
    return svg(1280, height, "flash-hadamard by LatrixLabs", "\n".join(parts), t)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fonts", type=Path, help="@fontsource-variable directory")
    parser.add_argument(
        "--wordmark", type=Path, default=ROOT / "docs/source/public/latrixlabs-wordmark-dark.svg"
    )
    args = parser.parse_args()
    fonts = GeistOutliner(ROOT, args.fonts)
    for name, t in THEMES.items():
        (STATIC / f"brand/banner-{name}.svg").write_text(banner(fonts, t, args.wordmark), encoding="utf-8")
        art = svg(680, 420, "Hadamard matrix and butterfly network", transform_art(t))
        (STATIC / f"brand/transform-{name}.svg").write_text(art, encoding="utf-8")


if __name__ == "__main__":
    main()
