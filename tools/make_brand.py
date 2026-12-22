"""Draw the Combusta logo in all its versions, and ``assets/social_preview.png``.

    python tools/make_brand.py

The mark is a C built from two circles. The outer one is the crank circle. The inner one
is offset, so the letter is thickest where the charge burns. Crank angle runs clockwise,
with top dead centre on the left and the gas exchange in the opening on the right; the
gold part is the burn. ``assets/brand/README.md`` describes how to use the files.

In the preview image every ray is one crank angle of a manufactured cycle, and its length
grows with the cylinder pressure at that angle. The cycle is synthetic, not measured.

Text is drawn as outlines of Instrument Sans (SIL Open Font License, ``tools/fonts``), so
the files need no installed font.
"""

from __future__ import annotations

from collections.abc import Iterable
import math
from pathlib import Path

from fontTools.pens.basePen import BasePen
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.svgLib.path import parse_path
from fontTools.ttLib import TTFont
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath
import numpy as np
from PIL import Image

from combusta import HYDROGEN, SliderCrankGeometry, manufactured_cycle

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
BRAND = ASSETS / "brand"

NAVY, GOLD, INK, WHITE, MIST = "#004488", "#DDAA33", "#00264D", "#FFFFFF", "#B9CCE0"

Shape = tuple[str, str]  # SVG path data, fill colour
Circle = tuple[float, float, float]

# The mark in a field of 100 x 100 with the crank centre at (50, 50).
CENTRE = 50.0
OUTER: Circle = (50.0, 50.0, 46.0)
INNER: Circle = (56.3, 50.0, 30.3)
OPENING_DEG = 140.0  # the C ends at this crank angle before and after TDC
BURN_DEG = (-12.0, 42.0)
GAP = 4.2


def _cut(circle: Circle, crank_deg: float, offset: float, scale: float, x: float, y: float) -> str:
    """Point where a line parallel to the ray at ``crank_deg`` meets a circle."""
    angle = math.radians(180.0 - crank_deg)
    dx, dy = math.cos(angle), -math.sin(angle)
    sx, sy = CENTRE - dy * offset, CENTRE + dx * offset
    ox, oy = sx - circle[0], sy - circle[1]
    b = ox * dx + oy * dy
    k = -b + math.sqrt(b * b - (ox * ox + oy * oy - circle[2] ** 2))
    return f"{x + (sx + k * dx) * scale:.3f} {y + (sy + k * dy) * scale:.3f}"


def _sector(start: float, end: float, gap0: float, gap1: float, scale: float, x: float, y: float,
            inner: Circle) -> str:
    big = int(end - start > 180.0)
    ro, ri = OUTER[2] * scale, inner[2] * scale
    a, b = (_cut(OUTER, c, g, scale, x, y) for c, g in ((start, gap0), (end, -gap1)))
    c, d = (_cut(inner, c, g, scale, x, y) for c, g in ((end, -gap1), (start, gap0)))
    return f"M{a}A{ro:.3f} {ro:.3f} 0 {big} 1 {b}L{c}A{ri:.3f} {ri:.3f} 0 {big} 0 {d}Z"


def mark(letter: str, burn: str, *, size: float = 100.0, x: float = 0.0, y: float = 0.0,
         gap: float = GAP, inner: Circle = INNER) -> list[Shape]:
    """The three parts of the C in a field of ``size`` at (``x``, ``y``)."""
    s, half = size / 100.0, gap / 2.0
    return [
        (_sector(-OPENING_DEG, BURN_DEG[0], 0.0, half, s, x, y, inner), letter),
        (_sector(BURN_DEG[1], OPENING_DEG, half, 0.0, s, x, y, inner), letter),
        (_sector(*BURN_DEG, half, half, s, x, y, inner), burn),
    ]


def text(content: str, size: float, x: float, baseline: float, *, bold: bool = False,
         tracking: float = 0.0) -> tuple[str, float]:
    """Outlines of a line of text and the x coordinate of its end."""
    font = TTFont(ROOT / "tools" / "fonts" / f"InstrumentSans-{'Bold' if bold else 'Regular'}.ttf")
    glyphs, names = font.getGlyphSet(), font.getBestCmap()
    scale = size / font["head"].unitsPerEm
    pen = SVGPathPen(glyphs, ntos=lambda v: f"{v:.3f}".rstrip("0").rstrip("."))
    for character in content:
        glyph = glyphs[names[ord(character)]]
        glyph.draw(TransformPen(pen, (scale, 0, 0, -scale, x, baseline)))
        x += glyph.width * scale + tracking * size
    return pen.getCommands(), x - tracking * size


def svg(width: float, height: float, shapes: Iterable[Shape], *, title: str = "Combusta") -> str:
    paths = "".join(f'  <path fill="{colour}" d="{data}"/>\n' for data, colour in shapes)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width:g} {height:g}" role="img" '
            f'aria-label="{title}">\n{paths}</svg>\n')


class _MatplotlibPen(BasePen):
    def __init__(self) -> None:
        super().__init__(None)
        self.points: list[tuple[float, float]] = []
        self.codes: list[int] = []

    def _add(self, code: int, *points: tuple[float, float]) -> None:
        self.points += points
        self.codes += [code] * len(points)

    def _moveTo(self, pt):  # noqa: N802
        self._add(int(MplPath.MOVETO), pt)

    def _lineTo(self, pt):  # noqa: N802
        self._add(int(MplPath.LINETO), pt)

    def _curveToOne(self, pt1, pt2, pt3):  # noqa: N802
        self._add(int(MplPath.CURVE4), pt1, pt2, pt3)

    def _closePath(self):  # noqa: N802
        self._add(int(MplPath.CLOSEPOLY), (0.0, 0.0))


def png(path: Path, width: int, height: int, shapes: Iterable[Shape], background: str | None = None) -> None:
    """Rasterize the shapes at four times the size and reduce the image."""
    fig = Figure(figsize=(width / 100, height / 100), dpi=400)
    canvas = FigureCanvasAgg(fig)
    fig.patch.set_facecolor(background or "none")
    axes = fig.add_axes((0, 0, 1, 1))
    axes.set_xlim(0, width)
    axes.set_ylim(height, 0)
    axes.axis("off")
    for data, colour in shapes:
        pen = _MatplotlibPen()
        parse_path(data, pen)
        axes.add_patch(PathPatch(MplPath(pen.points, pen.codes), facecolor=colour, edgecolor="none", linewidth=0))
    canvas.draw()
    image = Image.fromarray(np.asarray(canvas.buffer_rgba()))
    # Premultiplied alpha ("RGBa") keeps the white of transparent pixels out of the edges.
    image = image.convert("RGBa").resize((width, height), Image.Resampling.LANCZOS).convert("RGBA")
    (image.convert("RGB") if background else image).save(path, optimize=True)


def lockup(letter: str, word: str) -> str:
    """Mark and name side by side; the mark is as high as the name with its margins."""
    data, end = text("Combusta", 76.0, 110.0, 77.2, bold=True, tracking=-0.018)
    return svg(end + 4.0, 100.0, [*mark(letter, GOLD), (data, word)])


def tile(size: float, *, small: bool = False) -> list[Shape]:
    """The mark on a rounded square; the small version has wider gaps and a heavier letter."""
    r = 0.22 * size
    field = (f"M{r} 0H{size - r}A{r} {r} 0 0 1 {size} {r}V{size - r}A{r} {r} 0 0 1 {size - r} {size}"
             f"H{r}A{r} {r} 0 0 1 0 {size - r}V{r}A{r} {r} 0 0 1 {r} 0Z")
    inside = (0.82 if small else 0.68) * size
    offset = (size - inside) / 2.0
    options = {"gap": 6.0, "inner": (57.0, 50.0, 29.5)} if small else {}
    return [(field, NAVY), *mark(WHITE, GOLD, size=inside, x=offset, y=offset, **options)]


def rays(cx: float, cy: float, start: float, length: float, step_deg: float, width: float) -> list[Shape]:
    """One ray per crank angle, with a length that follows the cylinder pressure."""
    geometry = SliderCrankGeometry(bore_m=0.086, stroke_m=0.086, conrod_m=0.145, compression_ratio=12.0)
    trace = manufactured_cycle(
        "preview", geometry, HYDROGEN, lambda_air=2.0, rpm=2000.0,
        combustion_start_deg=-8.0, combustion_duration_deg=38.0, wall_heat_loss_j=60.0,
    ).case.trace
    angles = np.arange(-OPENING_DEG, OPENING_DEG + 0.5 * step_deg, step_deg)
    pressure = np.interp(angles, trace.crank_angle_deg, trace.pressure_pa)
    share = pressure / trace.pressure_pa.max()
    shapes = []
    for angle, s in zip(angles, share, strict=True):
        a = math.radians(180.0 - angle)
        dx, dy, h = math.cos(a), -math.sin(a), width / 2.0
        r0, r1 = start, start + length * s
        corners = [(r0, -h), (r1, -h), (r1, h), (r0, h)]
        data = "M" + "L".join(f"{cx + r * dx - o * dy:.2f} {cy + r * dy + o * dx:.2f}" for r, o in corners) + "Z"
        shapes.append((data, GOLD if BURN_DEG[0] <= angle <= BURN_DEG[1] else "#5F8FC0"))
    return shapes


def social_preview() -> list[Shape]:
    cx, cy, size = 330.0, 320.0, 330.0
    shapes = rays(cx, cy, 0.46 * size + 20.0, 118.0, 2.0, 2.6)
    shapes += mark(WHITE, GOLD, size=size, x=cx - size / 2, y=cy - size / 2)
    # The first line of the description is set to the width of the name.
    left, right = 600.0, 1232.0
    name, _ = text("Combusta", 132.0, left - 7.0, 322.0, bold=True, tracking=-0.02)
    first, second = "Engine cycle analysis for CFD and test-bench", "data, with the uncertainty stated."
    size = 10.0 * (right - left) / (text(first, 10.0, 0.0, 0.0)[1])
    shapes.append((name, WHITE))
    shapes.append((text(first, size, left - 2.0, 388.0)[0], MIST))
    shapes.append((text(second, size, left - 2.0, 429.0)[0], MIST))
    return shapes


def vector_files() -> dict[Path, str]:
    return {
        ASSETS / "logo.svg": svg(100, 100, tile(100)),
        BRAND / "favicon.svg": svg(32, 32, tile(32, small=True)),
        BRAND / "mark.svg": svg(100, 100, mark(NAVY, GOLD)),
        BRAND / "mark-on-dark.svg": svg(100, 100, mark(WHITE, GOLD)),
        BRAND / "mark-black.svg": svg(100, 100, mark("#000000", "#000000")),
        BRAND / "mark-white.svg": svg(100, 100, mark(WHITE, WHITE)),
        BRAND / "lockup.svg": lockup(NAVY, INK),
        BRAND / "lockup-on-dark.svg": lockup(WHITE, WHITE),
    }


def main() -> None:
    BRAND.mkdir(exist_ok=True)
    for path, content in vector_files().items():
        path.write_text(content, encoding="utf-8", newline="\n")
    png(BRAND / "icon-512.png", 512, 512, tile(512))
    png(ASSETS / "social_preview.png", 1280, 640, social_preview(), INK)


if __name__ == "__main__":
    main()
