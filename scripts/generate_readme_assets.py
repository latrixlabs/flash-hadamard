#!/usr/bin/env python3
"""Generate both themes of the README controls and measured BF16 throughput chart."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from brand import ROOT, STATIC, THEMES, GeistOutliner, Palette, shades, svg

# Lucide icons from the project's README buttons, in a 24-unit viewBox.
BUTTONS = {
    "documentation": (
        "Documentation",
        "M12 7v14M3 18a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1h5a4 4 0 0 1 4 4 4 4 0 0 1 4-4h5a1 1 0 0 1 1 1v13a1 1 0 0 1-1 1h-6a3 3 0 0 0-3 3 3 3 0 0 0-3-3z",
    ),
    "quick-start": ("Quick Start", "M4 17l6-6-6-6M12 19h8"),
    "benchmarks": ("Benchmarks", "M12 14l4-4M3.34 19a10 10 0 1 1 17.32 0"),
    "changelog": ("Changelog", "M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8M3 3v5h5M12 7v5l4 2"),
}


def button(g: GeistOutliner, t: Palette, key: str) -> str:
    title, icon = BUTTONS[key]
    width = round(g.measure(title, 14, weight=500) + 56)
    primary = key == "documentation"
    fg = t.bg if primary else t.fg
    fill = t.fg if primary else "none"
    stroke = t.fg if primary else t.border
    return svg(
        width,
        44,
        title,
        f'<rect x="4.5" y="4.5" width="{width - 9}" height="35" rx="5.5" fill="{fill}" stroke="{stroke}"/>'
        f'<path d="{icon}" transform="translate(16 14) scale(.6667)" stroke="{fg}" '
        'stroke-width="2.25" stroke-linecap="round" stroke-linejoin="round"/>'
        + g.path(title, 40, 27, 14, fill=fg, weight=500),
    )


def marker(x: float, y: float, series: str, ink: str, bg: str) -> str:
    if series == "clone":
        return ""
    if series == "hc":
        shape = '<circle r="3.4"/>'
    elif series == "dao":
        shape = '<path d="M0 -4L4 0L0 4L-4 0Z"/>'
    else:
        shape = '<rect x="-4" y="-4" width="8" height="8"/>'
    return (
        f'<g transform="translate({x:.2f} {y:.2f})" stroke="{bg if series == "fh" else ink}" '
        f'fill="{ink if series == "fh" else bg}" stroke-width="1.6">{shape}</g>'
    )


def comparison(g: GeistOutliner, t: Palette) -> str:
    title = "Full-row transform throughput"
    chart = [
        shades(t.ink),
        g.path(title, 32, 46, 28, weight=550, tracking=-0.045, fill=t.fg),
        g.path(
            "BF16 · out of place · L2 cache flushed before each call · GB/s, higher is better",
            32,
            73,
            15,
            fill=t.dim,
        ),
    ]
    series = {
        "fh": ("flash-hadamard", t.ink),
        "hc": ("Meta HadaCore", t.teal),
        "dao": ("Dao-AILab fast-hadamard-transform", t.rose),
        "clone": ("Memory copy", t.dim),
    }
    x = 32.0
    for key, (label, color) in series.items():
        dash = 'stroke-dasharray="4 3"' if key == "clone" else ""
        chart += [
            f'<path d="M{x:g} 109h24" stroke="{color}" stroke-width="2" {dash}/>',
            marker(x + 12, 109, key, color, t.bg),
            g.path(label, x + 32, 114, 14, weight=500, fill=t.fg),
        ]
        x += g.measure(label, 14, weight=500) + 64

    panels = [
        ("a100_sxm4", "A100 SXM4 80GB", "Ampere", 2000),
        ("h100_sxm5", "H100 SXM5 80GB", "Hopper", 3200),
        ("b200", "B200 192GB", "Blackwell", 8000),
    ]
    for i, (file, name, arch, maximum) in enumerate(panels):
        data = json.loads((ROOT / f"benchmarks/fair_3way/{file}.json").read_text())
        rows = [r for r in data["track1_cold_oop"] if r["dtype"] == "bf16"]
        left = 75 + 282 * i
        chart += [
            g.path(name, left - 43, 163, 18, weight=560, tracking=-0.035, fill=t.fg),
            g.path(f"{arch} · {data['meta']['case_bytes_mib']} MiB", left - 43, 185, 14, fill=t.dim),
        ]
        for j in range(5):
            y = 414 - j * 50
            chart += [
                f'<path d="M{left} {y}h206" stroke="{t.border}" stroke-dasharray="3 4"/>',
                g.path(f"{j * maximum // 4:,}", left - 9, y + 4, 12.5, fill=t.dim, anchor="end"),
            ]
        for j, row in enumerate(rows):
            if j % 2:
                n = row["dim"]
                chart.append(
                    g.path(
                        f"{n // 1024}K" if n >= 1024 else str(n),
                        left + j * 18,
                        436,
                        13,
                        fill=t.dim,
                        anchor="middle",
                    )
                )
        for key in reversed(series):
            color = series[key][1]
            points = [(left + j * 18, 414 - 200 * row[f"{key}_gbps"] / maximum) for j, row in enumerate(rows)]
            points_str = " ".join(f"{x},{y:.2f}" for x, y in points)
            if key == "fh":
                chart.append(
                    f'<polygon points="{left},414 {points_str} {points[-1][0]},414" fill="url(#shade1)" opacity=".18"/>'
                )
            dash = 'stroke-dasharray="5 4"' if key == "clone" else ""
            chart.append(
                f'<polyline points="{points_str}" stroke="{color}" stroke-width="{2.8 if key == "fh" else 2}" {dash}/>'
            )
            chart.extend(marker(x, y, key, color, t.bg) for x, y in points)
    chart.append(g.path("Transform dimension", 440, 478, 15, fill=t.dim, anchor="middle"))
    return svg(880, 508, title, "\n".join(chart), t)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fonts", type=Path, help="@fontsource-variable directory")
    g = GeistOutliner(ROOT, parser.parse_args().fonts)
    for mode, t in THEMES.items():
        for key in BUTTONS:
            (STATIC / f"readme/button-{key}-{mode}.svg").write_text(button(g, t, key), encoding="utf-8")
        (STATIC / f"readme/comparison-{mode}.svg").write_text(comparison(g, t), encoding="utf-8")


if __name__ == "__main__":
    main()
