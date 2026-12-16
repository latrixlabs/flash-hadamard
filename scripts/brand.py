"""Drawing primitives for the flash-hadamard documentation and README."""

from __future__ import annotations

from dataclasses import astuple, dataclass
from pathlib import Path
from typing import Any

from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "docs/source/_static"


@dataclass(frozen=True)
class Palette:
    bg: str
    fg: str
    ink: str
    dim: str
    border: str
    teal: str
    rose: str
    violet: str
    amber: str


LIGHT = Palette(
    "#ffffff", "#101113", "#303238", "#505864", "#d1d9e0", "#087579", "#b33348", "#7050b8", "#995a0a"
)
DARK = Palette(
    "#000000", "#f7f8fa", "#d4d8df", "#b3bbc6", "#3d444d", "#51c8c7", "#f38c9b", "#bba2ff", "#ebb455"
)
THEMES = {"light": LIGHT, "dark": DARK}


def themed_chart(svg: str, default: Palette) -> str:
    """Let embedded charts inherit the docs theme, including the manual switch.

    Matplotlib writes inline styles, while the comparison figures use SVG attributes.
    Keep a native color fallback for PDF and raster exports.
    """
    mode, other = ("dark", DARK) if default == LIGHT else ("light", LIGHT)
    rules = []
    for src, dst in zip(astuple(default), astuple(other), strict=True):
        for key in ("fill", "stroke"):
            if f'{key}="{src}"' in svg or f"{key}: {src}" in svg:
                rules.append(f'[{key}="{src}"],[style*="{key}: {src}"]{{{key}:{dst}!important}}')
    style = f"<style>@media (prefers-color-scheme: {mode}){{{''.join(rules)}}}</style>"
    return svg.replace("</svg>", style + "\n</svg>")


def svg(width: int, height: int, title: str, body: str, theme: Palette | None = None) -> str:
    # The README scales artwork but the GitHub border should stay 1px with 6px outer corners.
    frame = ""
    if theme:
        frame = (
            "<style>@supports (width:calc(1px * (1px / 1px))){.frame{"
            f"--px:calc({width}px / (100vw / 1px));"
            "x:calc(.5 * var(--px));y:calc(.5 * var(--px));"
            "width:calc(100% - var(--px));height:calc(100% - var(--px));"
            "rx:calc(5.5 * var(--px));ry:calc(5.5 * var(--px))}}</style>"
            f'<rect class="frame" x=".5" y=".5" width="{width - 1}" height="{height - 1}" rx="5.5" '
            f'fill="{theme.bg}" stroke="{theme.border}" stroke-width="1" vector-effect="non-scaling-stroke"/>'
        )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" fill="none" role="img" aria-label="{title}">\n'
        f"<title>{title}</title>\n{frame}\n{body}\n</svg>\n"
    )


def shades(ink: str, pixel: int = 2, prefix: str = "shade") -> str:
    bayer = (0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5)
    patterns = []
    for level in (1, 2, 3):
        tiles = "".join(f"M{i % 4} {i // 4}h1v1h-1Z" for i, n in enumerate(bayer) if n < 4 * level)
        patterns.append(
            f'<pattern id="{prefix}{level}" width="{pixel * 4}" height="{pixel * 4}" patternUnits="userSpaceOnUse">'
            f'<path d="{tiles}" fill="{ink}" transform="scale({pixel})"/></pattern>'
        )
    return "<defs>" + "".join(patterns) + "</defs>"


class GeistOutliner:
    """Convert text strings into exact SVG <path> outlines using local Geist Variable WOFF2."""

    def __init__(self, repo_root: Path, fonts: Path | None = None) -> None:
        base = fonts or repo_root / "docs/node_modules/@fontsource-variable"
        self.sans_path = base / "geist/files/geist-latin-wght-normal.woff2"
        self.mono_path = base / "geist-mono/files/geist-mono-latin-wght-normal.woff2"
        self._fonts: dict[tuple[str, int], tuple[Any, dict[int, str], Any, int]] = {}

    def _get(self, family: str, weight: int) -> tuple[Any, dict[int, str], Any, int]:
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

    def measure(
        self, text: str, size: float, *, family: str = "sans", weight: int = 400, tracking: float = 0.0
    ) -> float:
        _, cmap, hmtx, upm = self._get(family, weight)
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
        fill: str = DARK.fg,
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
