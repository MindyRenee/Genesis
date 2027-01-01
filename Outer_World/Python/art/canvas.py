"""Canvas for Genesis — a paint program she drives herself.

This module is the *medium*, not the artist. It provides what a
drawing program provides a human: a sheet of paper, an unlimited
palette of colors, a brush whose character is dialed in parameters
(size, opacity, hardness, scatter, texture, erasure, blend — any
utensil is a point in that space), and operations that apply them —
strokes, shapes, fills, erasure. Nothing here decides what gets
drawn; that is entirely hers.

The program lives in her outer world: the sheet of paper is a thing
in the world she paints on, not a part of her — the way an arcade or
a paint application on a desk belongs to the room, not the painter.
Her parietal hand reaches out through the ``studio_*`` tools
(``tools/studio.py``) to operate it; what the hand does with it is
entirely hers.

The rasterizer is built in: Cairo executes every operation
in-process on the sheet. ``save`` composites the paper layer and
the paint layer into a WebP — the canonical artifact.

Each finished drawing is remembered in ``style_profile.json`` — which
tools, colors, and gestures she used — so she can recall her art,
notice repetition, and get bored of it. That memory is what makes
exploration her own rather than a dice roll.

Erasing works the way paper works: the paper sits on its own layer
and the eraser lifts the paint layer, revealing the paper beneath.
"""

from __future__ import annotations

import colorsys
import json
import logging
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

_cairo: Any
try:
    import cairo as _cairo
except ImportError:  # pragma: no cover - platform without Cairo
    # Cairo is the rasterizer — without it there is no surface and
    # new_sheet() returns False with a warning.
    _cairo = None

cv2: Any
try:
    import cv2
except ImportError:  # pragma: no cover - platform without OpenCV
    # Only floodFill is used; the NumPy fallback in _flood_mask_np
    # keeps bucket fill working when OpenCV is not installed.
    cv2 = None

# The public name stays ``cairo``; typed Any because the module is
# optional and every use is gated on _CAIRO_AVAILABLE.
cairo: Any = _cairo

__all__ = [
    "Brush",
    "Canvas",
    "DrawingResult",
    "PaintSheet",
]

logger = logging.getLogger(__name__)

_CAIRO_AVAILABLE = cairo is not None

# Default sheet size — large enough for detail, small enough to be fast.
_SHEET_WIDTH = 640
_SHEET_HEIGHT = 480

# Retention bound on saved drawings.
_MAX_SAVED_DRAWINGS = 200
_MAX_STAMP_SAMPLES = 5000
_MAX_HISTORY_BYTES = 256 * 1024 * 1024


# A brush is a point in parameter space, not an entry in a list.
#   size      — mark width in px
#   opacity   — 0..1 how much paint each pass lays down
#   hardness  — 0..1 crisp edge (1.0) → soft airbrush falloff (0.0)
#   scatter   — 0..1 solid stroke → spray of dabs around the path
#   texture   — 0..1 smooth → rough/skiddy (crayon-like jitter)
#   erase     — lift paint instead of laying it
#   blend     — compositing: "normal" or "multiply" (marker-like)
# She dials any of these directly. A name passed to pick_tool is her
# own label for what she dialed — it never changes the settings.
@dataclass
class Brush:
    """The utensil currently in her hand — fully parameterized."""

    size: float = 4.0
    opacity: float = 1.0
    hardness: float = 1.0
    scatter: float = 0.0
    texture: float = 0.0
    erase: bool = False
    blend: str = "normal"

    def copy(self) -> Brush:
        return Brush(
            self.size,
            self.opacity,
            self.hardness,
            self.scatter,
            self.texture,
            self.erase,
            self.blend,
        )


# There is no built-in utensil list. A brush is a point in parameter
# space — size, opacity, hardness, scatter, texture, erase, blend —
# and every point in that space is a different implement. She dials
# parameters with ``set_brush``; when she says ``pick_tool("pencil")``
# the name is *her* label for what she is holding, never a setting
# menu.


@dataclass
class DrawingResult:
    """A finished drawing — what she made and how she made it."""

    filepath: str
    width: int
    height: int
    description: str
    timestamp: float
    mood: str = ""
    tools_used: list[str] = field(default_factory=list)
    colors_used: list[str] = field(default_factory=list)
    strokes: int = 0


def _finite_or(value: Any, default: float) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def _unit_interval(value: Any) -> float:
    return min(1.0, max(0.0, _finite_or(value, 0.0)))


def _finite_points(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for item in points:
        try:
            x, y = item
            fx, fy = float(x), float(y)
        except (TypeError, ValueError):
            continue
        if math.isfinite(fx) and math.isfinite(fy):
            pts.append((fx, fy))
    return pts


def _render_rgba(color: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    r, g, b, a = color
    return (
        _finite_or(r, 0.0),
        _finite_or(g, 0.0),
        _finite_or(b, 0.0),
        _finite_or(a, 0.0),
    )


def _resample_path(
    points: list[tuple[float, float]],
    spacing: float,
    max_samples: int = _MAX_STAMP_SAMPLES,
) -> list[tuple[float, float]]:
    pts = _finite_points(points)
    if len(pts) < 2 or not math.isfinite(spacing) or spacing <= 0:
        return pts
    length = 0.0
    prev = pts[0]
    for pt in pts[1:]:
        length += math.hypot(pt[0] - prev[0], pt[1] - prev[1])
        prev = pt
    if not math.isfinite(length) or length <= 0:
        return pts
    if length > spacing * max_samples:
        spacing = length / max_samples
    samples = [pts[0]]
    carry = 0.0
    prev = pts[0]
    for pt in pts[1:]:
        seg = math.hypot(pt[0] - prev[0], pt[1] - prev[1])
        if seg > 0:
            d = spacing - carry
            while d <= seg:
                t = d / seg
                samples.append((prev[0] + (pt[0] - prev[0]) * t, prev[1] + (pt[1] - prev[1]) * t))
                d += spacing
            carry = (carry + seg) % spacing
        prev = pt
    if math.hypot(pts[-1][0] - samples[-1][0], pts[-1][1] - samples[-1][1]) > 1e-9:
        samples.append(pts[-1])
    return samples


def _hue_degrees(r: float, g: float, b: float) -> float:
    rr = min(1.0, max(0.0, _finite_or(r, 0.0)))
    gg = min(1.0, max(0.0, _finite_or(g, 0.0)))
    bb = min(1.0, max(0.0, _finite_or(b, 0.0)))
    return round(colorsys.rgb_to_hsv(rr, gg, bb)[0] * 360.0, 1) % 360.0


class PaintSheet:
    """One sheet of paper — the rasterizing backend.

    A paper layer holds the sheet color; a transparent paint layer
    holds her marks. The eraser clears paint to reveal the paper.
    Every operation maps to one method.
    """

    def __init__(
        self,
        width: int = _SHEET_WIDTH,
        height: int = _SHEET_HEIGHT,
        paper: tuple[int, int, int] = (250, 250, 248),
        rng: np.random.Generator | None = None,
    ) -> None:
        if cairo is None:
            raise RuntimeError("Cairo is required to create a PaintSheet")
        if width <= 0 or height <= 0:
            raise ValueError("sheet dimensions must be positive")
        self.width = width
        self.height = height
        self.paper = paper
        self._rng = rng or np.random.default_rng(seed=int(time.time()))
        self._paper = cairo.ImageSurface(cairo.FORMAT_ARGB32, width, height)
        ctx = cairo.Context(self._paper)
        ctx.set_source_rgb(paper[0] / 255, paper[1] / 255, paper[2] / 255)
        ctx.paint()
        self._paint = cairo.ImageSurface(cairo.FORMAT_ARGB32, width, height)
        self._ctx = cairo.Context(self._paint)
        self._color: tuple[float, float, float, float] = (0, 0, 0, 1.0)
        self._brush = Brush()
        self._tool = "pencil"
        # Undo/redo is kept on the paint layer only; the paper never
        # changes except when a new sheet is laid out. 64 states is a
        # memory safety bound, not an artistic limit.
        self._undo: list[bytes] = []
        self._redo: list[bytes] = []
        self._history_limit = 64

    # ── Program controls ──────────────────────────────────────────

    def set_color(self, r: int, g: int, b: int, a: float = 1.0) -> None:
        """Dip the utensil in a color — any RGB + opacity."""
        self._color = (
            float(r) / 255,
            float(g) / 255,
            float(b) / 255,
            float(a),
        )

    def set_brush(
        self,
        size: float | None = None,
        opacity: float | None = None,
        hardness: float | None = None,
        scatter: float | None = None,
        texture: float | None = None,
        erase: bool | None = None,
        blend: str | None = None,
    ) -> None:
        """Dial the utensil directly — every parameter is hers to set.

        This is the fully open path: any mark character is a point in
        this space. Named tools are only aliases over these settings.
        """
        if size is not None:
            self._brush.size = float(size)
        if opacity is not None:
            self._brush.opacity = float(opacity)
        if hardness is not None:
            self._brush.hardness = float(hardness)
        if scatter is not None:
            self._brush.scatter = float(scatter)
        if texture is not None:
            self._brush.texture = float(texture)
        if erase is not None:
            self._brush.erase = bool(erase)
        if blend is not None:
            self._brush.blend = str(blend)

    def pick_tool(self, tool: str, size: float | None = None) -> None:
        """Pick up what she calls ``tool``.

        The name is hers — a label, not a menu. Nothing here overrides
        the brush she dialed. ``size`` is the one thing a
        human always reaches for alongside the utensil, so it is
        honored directly.
        """
        self._tool = tool
        if size is not None:
            self._brush.size = float(size)

    # ── History ────────────────────────────────────────────────────

    def _snapshot(self) -> bytes:
        """Copy the current paint layer so an op can be taken back."""
        return bytes(self._paint.get_data())

    def _trim_history(self, stack: list[bytes]) -> None:
        if len(stack) > self._history_limit:
            del stack[: len(stack) - self._history_limit]
        while len(stack) > 1 and sum(len(s) for s in stack) > _MAX_HISTORY_BYTES:
            del stack[0]

    def _push_undo(self) -> None:
        """Save the state before a mutating op."""
        self._undo.append(self._snapshot())
        self._trim_history(self._undo)
        self._redo.clear()

    def _restore(self, snapshot: bytes) -> None:
        """Put a paint-layer snapshot back on the surface."""
        buf = np.frombuffer(self._paint.get_data(), dtype=np.uint8)
        if buf.size == len(snapshot):
            buf[:] = np.frombuffer(snapshot, dtype=np.uint8)
            self._paint.mark_dirty()

    def undo(self) -> bool:
        """Take back the last mark, if any."""
        if not self._undo:
            return False
        self._redo.append(self._snapshot())
        self._trim_history(self._redo)
        self._restore(self._undo.pop())
        return True

    def redo(self) -> bool:
        """Put back the last mark taken back."""
        if not self._redo:
            return False
        self._undo.append(self._snapshot())
        self._trim_history(self._undo)
        self._restore(self._redo.pop())
        return True

    # ── Marks ─────────────────────────────────────────────────────

    def _smooth_path(self, ctx, points: list[tuple[float, float]]) -> None:
        """Trace a path through points, smoothed like a moving hand."""
        pts = _finite_points(points)
        if not pts:
            return
        ctx.move_to(*pts[0])
        if len(pts) == 1:
            ctx.line_to(pts[0][0] + 0.01, pts[0][1] + 0.01)
            return
        for i in range(1, len(pts) - 1):
            mx = (pts[i][0] + pts[i + 1][0]) / 2
            my = (pts[i][1] + pts[i + 1][1]) / 2
            ctx.curve_to(pts[i][0], pts[i][1], pts[i][0], pts[i][1], mx, my)
        ctx.line_to(*pts[-1])

    def _stamp_soft(self, points: list[tuple[float, float]]) -> None:
        """A soft brush lays down dabs with a feathered edge."""
        r, g, b, _a = _render_rgba(self._color)
        radius = max(0.25, abs(_finite_or(self._brush.size, 0.0)))
        spacing = max(1.5, radius * 0.35)
        pts = _resample_path(points, spacing)
        if not pts:
            return
        inner = min(1.0, max(0.05, _finite_or(self._brush.hardness, 1.0)))
        alpha = self._effective_alpha()
        op = cairo.OPERATOR_MULTIPLY if self._brush.blend == "multiply" else None
        self._ctx.save()
        try:
            if op is not None:
                self._ctx.set_operator(op)
            for pt in pts:
                pat = cairo.RadialGradient(pt[0], pt[1], 0, pt[0], pt[1], radius)
                pat.add_color_stop_rgba(0, r, g, b, alpha)
                pat.add_color_stop_rgba(inner, r, g, b, alpha * 0.85)
                pat.add_color_stop_rgba(1, r, g, b, 0)
                self._ctx.set_source(pat)
                self._ctx.arc(pt[0], pt[1], radius, 0, math.pi * 2)
                self._ctx.fill()
        finally:
            self._ctx.restore()

    def _stamp_scatter(self, points: list[tuple[float, float]]) -> None:
        """A scattered stroke mists dabs around the path."""
        r, g, b, _a = _render_rgba(self._color)
        size = _finite_or(self._brush.size, 0.0)
        scatter = _finite_or(self._brush.scatter, 0.0)
        spread = max(3.0, abs(size) * (0.5 + abs(scatter)))
        spread = min(spread, math.hypot(self.width, self.height) * 2.0)
        pts = _resample_path(points, max(2.0, spread))
        if not pts:
            return
        alpha = self._effective_alpha()
        op = cairo.OPERATOR_MULTIPLY if self._brush.blend == "multiply" else None
        self._ctx.save()
        try:
            if op is not None:
                self._ctx.set_operator(op)
            self._ctx.set_source_rgba(r, g, b, alpha)
            for pt in pts:
                n_dots = int(self._rng.integers(6, 16))
                xs = self._rng.normal(pt[0], spread, n_dots)
                ys = self._rng.normal(pt[1], spread, n_dots)
                ws = self._rng.uniform(0.5, 1.8, n_dots)
                for x, y, w in zip(xs, ys, ws, strict=True):
                    self._ctx.arc(x, y, w, 0, math.pi * 2)
                    self._ctx.fill()
        finally:
            self._ctx.restore()

    def _stroke_line(
        self,
        points: list[tuple[float, float]],
        width: float,
        alpha: float,
        jitter: float = 0.0,
        operator=None,
        absolute_alpha: bool = False,
    ) -> None:
        """Lay the smoothed path down with a line style."""
        ctx = self._ctx
        r, g, b, a = _render_rgba(self._color)
        ctx.save()
        try:
            if operator is not None:
                ctx.set_operator(operator)
            source_alpha = _unit_interval(alpha if absolute_alpha else a * alpha)
            ctx.set_source_rgba(r, g, b, source_alpha)
            # A brush is any point in parameter space — including negative
            # sizes and zero. The mark width is the magnitude, floored at a
            # hairline: Cairo's set_line_width silently renders nothing for
            # a non-positive width, so a dialed "0" or "-5" would otherwise
            # vanish without a mark and without an error.
            ctx.set_line_width(max(0.25, abs(width)))
            ctx.set_line_cap(cairo.LINE_CAP_ROUND)
            ctx.set_line_join(cairo.LINE_JOIN_ROUND)
            if jitter > 0:
                pts = [
                    (x + float(self._rng.normal(0, jitter)), y + float(self._rng.normal(0, jitter)))
                    for x, y in points
                ]
            else:
                pts = points
            self._smooth_path(ctx, pts)
            ctx.stroke()
        finally:
            ctx.restore()

    def stroke(self, points: list[tuple[float, float]]) -> None:
        """Draw one stroke through ``points`` with the current brush."""
        pts = _finite_points(points)
        if not pts:
            return
        b = self._brush
        size = _finite_or(b.size, 0.0)
        opacity = _finite_or(b.opacity, 1.0)
        if self._effective_alpha() == 0.0:
            return
        self._push_undo()
        hardness = _finite_or(b.hardness, 1.0)
        scatter = _finite_or(b.scatter, 0.0)
        texture = _finite_or(b.texture, 0.0)
        if b.erase:
            self._stroke_line(
                pts,
                abs(size) * 2.0,
                opacity,
                operator=cairo.OPERATOR_DEST_OUT,
                absolute_alpha=True,
            )
        elif scatter > 0.25:
            self._stamp_scatter(pts)
        elif hardness < 0.5:
            self._stamp_soft(pts)
        else:
            op = cairo.OPERATOR_MULTIPLY if b.blend == "multiply" else None
            jitter = _finite_or(abs(texture * size * 0.3), 0.0)
            self._stroke_line(pts, size, opacity, jitter, op)
            # A rough utensil skids — a second faint offset pass.
            if texture > 0.3:
                self._stroke_line(
                    pts,
                    size * 0.6,
                    opacity * 0.5,
                    jitter * 1.6,
                    op,
                )

    def line(self, x1: float, y1: float, x2: float, y2: float) -> None:
        """A straight stroke between two points."""
        self.stroke([(x1, y1), (x2, y2)])

    def _effective_alpha(self) -> float:
        _, _, _, a = _render_rgba(self._color)
        opacity = _finite_or(self._brush.opacity, 1.0)
        if self._brush.erase:
            return _unit_interval(opacity)
        return _unit_interval(a * opacity)

    def _shape_style(self, fill: bool) -> None:
        """Prime the paint context for a shape outline or fill."""
        r, g, b, _a = _render_rgba(self._color)
        self._ctx.set_source_rgba(r, g, b, self._effective_alpha())
        if self._brush.erase:
            self._ctx.set_operator(cairo.OPERATOR_DEST_OUT)
        else:
            self._ctx.set_operator(
                cairo.OPERATOR_MULTIPLY if self._brush.blend == "multiply" else cairo.OPERATOR_OVER
            )
        if not fill:
            # Same magnitude + hairline floor as the stroke path — a
            # negative or zero brush size must outline, not vanish.
            size = _finite_or(self._brush.size, 0.0)
            self._ctx.set_line_width(max(0.25, abs(size * 0.5)))

    def ellipse(self, x: float, y: float, w: float, h: float, fill: bool = False) -> None:
        """An ellipse (or circle) inscribed in the given rect."""
        if not all(math.isfinite(v) for v in (x, y, w, h)):
            return
        if self._effective_alpha() == 0.0:
            return
        cx, cy = x + w / 2, y + h / 2
        rx, ry = abs(w) / 2, abs(h) / 2
        if fill and (rx == 0 or ry == 0):
            return
        self._push_undo()
        self._ctx.save()
        try:
            self._shape_style(fill)
            if fill:
                self._ctx.translate(cx, cy)
                self._ctx.scale(rx, ry)
                self._ctx.arc(0, 0, 1, 0, math.pi * 2)
                self._ctx.fill()
            else:
                n = 48
                pts = [
                    (cx + rx * math.cos(t), cy + ry * math.sin(t))
                    for t in (i * 2 * math.pi / n for i in range(n + 1))
                ]
                self._smooth_path(self._ctx, pts)
                self._ctx.stroke()
        finally:
            self._ctx.restore()

    def rect(self, x: float, y: float, w: float, h: float, fill: bool = False) -> None:
        """A rectangle, outlined or filled."""
        if not all(math.isfinite(v) for v in (x, y, w, h)):
            return
        if self._effective_alpha() == 0.0:
            return
        if fill and (w == 0 or h == 0):
            return
        self._push_undo()
        self._ctx.save()
        try:
            self._shape_style(fill)
            if fill:
                self._ctx.rectangle(x, y, w, h)
                self._ctx.fill()
            else:
                pts = [(x, y), (x + w, y), (x + w, y + h), (x, y + h), (x, y)]
                self._smooth_path(self._ctx, pts)
                self._ctx.stroke()
        finally:
            self._ctx.restore()

    def polygon(self, points: list[tuple[float, float]], fill: bool = False) -> None:
        """A closed polygon through ``points``, outlined or filled."""
        pts = _finite_points(points)
        if len(pts) < 3 or self._effective_alpha() == 0.0:
            return
        self._push_undo()
        self._ctx.save()
        try:
            self._shape_style(fill)
            self._ctx.new_path()
            self._ctx.move_to(*pts[0])
            for pt in pts[1:]:
                self._ctx.line_to(*pt)
            self._ctx.close_path()
            if fill:
                self._ctx.fill()
            else:
                self._ctx.stroke()
        finally:
            self._ctx.restore()

    def fill(self, x: float, y: float, tolerance: float = 24.0) -> bool:
        """Flood-fill the region under (x, y) with the current color.

        The fill sees the composite — paper plus paint — and repaints
        the contiguous region on the paint layer. ``tolerance`` is
        the per-channel color distance she allows; any value is hers.
        """
        x, y = float(x), float(y)
        tolerance = float(tolerance)
        if not (math.isfinite(x) and math.isfinite(y)):
            return False
        if not math.isfinite(tolerance):
            return False
        tolerance = max(0.0, tolerance)
        seed = (math.floor(x), math.floor(y))
        if not (0 <= seed[0] < self.width and 0 <= seed[1] < self.height):
            return False
        comp = self._composite_rgb()
        if cv2 is not None:
            mask = np.zeros((self.height + 2, self.width + 2), np.uint8)
            lo = (tolerance, tolerance, tolerance)
            flags = 8 | cv2.FLOODFILL_MASK_ONLY | (255 << 8)
            try:
                cv2.floodFill(comp, mask, seed, 0, lo, lo, flags)
            except cv2.error:
                return False
            region = mask[1:-1, 1:-1] == 255
        else:
            region = _flood_mask_np(comp, seed, tolerance)
        if not region.any():
            return False
        r, g, b, _a = _render_rgba(self._color)
        alpha = self._effective_alpha()
        if alpha == 0.0:
            return True
        self._push_undo()
        paint = self._paint_array()
        if self._brush.erase:
            kept = paint[region].astype(np.float32) * (1.0 - alpha)
            paint[region] = np.clip(np.rint(kept), 0, 255).astype(np.uint8)
        else:
            # ARGB32 is premultiplied — encode the raw color for an 8-bit surface.
            encoded = np.clip(
                np.rint(np.nan_to_num(np.array([b, g, r, 1.0]) * alpha * 255)), 0, 255
            ).astype(np.uint8)
            encoded[3] = np.clip(np.rint(np.nan_to_num(alpha * 255)), 0, 255).astype(np.uint8)
            if self._brush.blend == "multiply":
                layer = cairo.ImageSurface(cairo.FORMAT_ARGB32, self.width, self.height)
                layer_arr = np.frombuffer(layer.get_data(), dtype=np.uint8).reshape(
                    self.height, self.width, 4
                )
                layer_arr[region] = encoded
                layer.mark_dirty()
                layer.flush()
                ctx = self._ctx
                ctx.save()
                try:
                    ctx.set_operator(cairo.OPERATOR_MULTIPLY)
                    ctx.set_source_surface(layer, 0, 0)
                    ctx.paint()
                finally:
                    ctx.restore()
            else:
                paint[region] = encoded
        self._paint.mark_dirty()
        return True

    def clear(self) -> None:
        """Wipe the paint layer — back to bare paper."""
        self._push_undo()
        self._ctx.save()
        self._ctx.set_operator(cairo.OPERATOR_CLEAR)
        self._ctx.paint()
        self._ctx.restore()

    # ── Output ────────────────────────────────────────────────────

    def _paint_array(self) -> np.ndarray:
        """The paint layer as a writable BGRA array."""
        buf = self._paint.get_data()
        return np.frombuffer(buf, dtype=np.uint8).reshape(self.height, self.width, 4)

    def _paint_alpha(self) -> np.ndarray:
        return self._paint_array()[:, :, 3]

    def coverage(self) -> float:
        """Fraction of the sheet carrying paint — how much of the
        paper she actually worked."""
        return float((self._paint_alpha() > 0).mean())

    def _composite_rgb(self) -> np.ndarray:
        """Paper + paint composited to an RGB uint8 array."""
        out = cairo.ImageSurface(cairo.FORMAT_ARGB32, self.width, self.height)
        ctx = cairo.Context(out)
        ctx.set_source_surface(self._paper, 0, 0)
        ctx.paint()
        ctx.set_source_surface(self._paint, 0, 0)
        ctx.paint()
        out.flush()
        arr = np.frombuffer(out.get_data(), dtype=np.uint8).reshape(self.height, self.width, 4)
        return arr[:, :, [2, 1, 0]].copy()

    def to_image(self) -> Image.Image:
        """The finished sheet as a PIL image."""
        return Image.fromarray(self._composite_rgb())


class Canvas:
    """Genesis's paint program — paper, color, and utensils.

    She drives it with operations: ``new_sheet``, ``set_color``,
    ``pick_tool``, ``stroke``, ``ellipse``/``rect``/``polygon``,
    ``fill``, ``clear``, and ``finish`` to keep the result. The
    built-in rasterizer is the paper — the studio is internal.

    The program keeps a small memory of what she has made —
    ``style_profile.json`` in the drawings directory — so she can
    notice what she keeps reaching for.
    """

    _HISTORY_LIMIT = _MAX_SAVED_DRAWINGS
    _HISTORY_FILE = "style_profile.json"

    def __init__(
        self,
        data_dir: str | Path | None = None,
        seed: int | None = None,
    ) -> None:
        """Initialize the program.

        Args:
            data_dir: Directory where drawings (and her art history)
                are persisted. If None, nothing can be saved.
            seed: Optional RNG seed for reproducible mark texture.
        """
        self._data_dir = Path(data_dir) if data_dir else None
        self._rng = np.random.default_rng(seed=seed if seed is not None else int(time.time()))
        self._history = self._load_history()
        self._sheet: PaintSheet | None = None
        self._op_log: list[dict] = []
        self.width = _SHEET_WIDTH
        self.height = _SHEET_HEIGHT

    # ── The studio ────────────────────────────────────────────────

    def open_studio(self) -> bool:
        """The studio is internal — sitting down confirms a surface exists.

        There is no external program to launch; the rasterizer is the
        paper. Returns False only when Cairo is missing and no sheet
        can be laid out at all.
        """
        return _CAIRO_AVAILABLE

    def studio_presets(self, query: str = "") -> list[str]:
        """The tools she has reached for — her vocabulary, not a menu.

        There is no built-in utensil list: a tool is whatever name she
        gives the brush she dialed. This returns the labels she has
        actually used before, optionally filtered by ``query``.
        """
        names = sorted(self._label_recency("tools"))
        if query:
            q = query.lower()
            names = [n for n in names if q in n.lower()]
        return names

    # ── Art history ───────────────────────────────────────────────

    @property
    def _history_path(self) -> Path | None:
        if self._data_dir is None:
            return None
        return self._data_dir / self._HISTORY_FILE

    def _load_history(self) -> list[dict]:
        """Load the drawing history, tolerating a missing/corrupt file."""
        path = self._history_path
        if path is None or not path.exists():
            return []
        try:
            data = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as e:
            logger.warning("could not read %s: %s", path, e)
            return []
        drawings = data.get("drawings") if isinstance(data, dict) else None
        if not isinstance(drawings, list):
            return []
        return [d for d in drawings if isinstance(d, dict)]

    @property
    def art_history(self) -> list[dict]:
        """A copy of her drawing history (oldest first)."""
        return list(self._history)

    def _label_recency(self, key: str, now: float | None = None) -> dict[str, float]:
        """Seconds since each recorded label under ``key`` was last used."""
        now = time.time() if now is None else now
        recency: dict[str, float] = {}
        for record in self._history:
            ts = record.get("ts")
            if not isinstance(ts, (int, float)):
                continue
            items = record.get(key)
            if not isinstance(items, list):
                continue
            for item in items:
                if isinstance(item, str):
                    recency[item] = min(recency.get(item, math.inf), now - float(ts))
        return recency

    def tool_recency(self, now: float | None = None) -> dict[str, float]:
        """Seconds since each tool name was last used.

        Only names she has actually used appear — the vocabulary is
        hers, so there is no fixed universe to enumerate.
        """
        return self._label_recency("tools", now)

    def gesture_recency(self, now: float | None = None) -> dict[str, float]:
        """Seconds since each gesture label was last used.

        Gestures are whatever she names her moves — unbounded, like
        her tools — so only labels that actually occurred appear.
        """
        return self._label_recency("gestures", now)

    def recent_hues(self, limit: int = 12) -> list[float]:
        """Hue degrees used in her most recent drawings."""
        if limit <= 0:
            return []
        hues: list[float] = []
        for record in reversed(self._history[-limit:]):
            for hue in record.get("hues") or ():
                if isinstance(hue, (int, float)):
                    hues.append(float(hue))
        return hues

    def _record_drawing(
        self, result: DrawingResult, gestures: list[str], hues: list[float]
    ) -> None:
        """Append a drawing to her art history and persist it."""
        path = self._history_path
        if path is None:
            return
        sheet = self._sheet
        self._history.append(
            {
                "ts": result.timestamp,
                "tools": list(result.tools_used),
                "colors": list(result.colors_used),
                "gestures": gestures,
                "hues": hues,
                "strokes": result.strokes,
                "mood": result.mood,
                "coverage": round(sheet.coverage(), 4) if sheet is not None else None,
                "last_tool": sheet._tool if sheet is not None else None,
            }
        )
        del self._history[: max(0, len(self._history) - self._HISTORY_LIMIT)]
        try:
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps({"version": 1, "drawings": self._history}))
            os.replace(tmp, path)
        except OSError as e:
            logger.warning("could not write %s: %s", path, e)

    # ── The program ───────────────────────────────────────────────

    def new_sheet(
        self,
        width: int = _SHEET_WIDTH,
        height: int = _SHEET_HEIGHT,
        paper: tuple[int, int, int] = (250, 250, 248),
    ) -> bool:
        """Lay out a fresh sheet. Returns False when no backend can draw."""
        if not _CAIRO_AVAILABLE:
            if not getattr(self, "_warned", False):
                logger.warning("no painting surface available — Cairo is missing.")
                self._warned = True
            return False
        self._sheet = PaintSheet(width, height, paper, self._rng)
        self.width = width
        self.height = height
        self._op_log = []
        return True

    @property
    def sheet(self) -> PaintSheet | None:
        """The active raster sheet, when the built-in path is in use."""
        return self._sheet

    def set_color(self, r: int, g: int, b: int, a: float = 1.0) -> None:
        self._op_log.append({"op": "color", "rgb": (r, g, b), "a": a})
        if self._sheet is not None:
            self._sheet.set_color(r, g, b, a)

    def pick_tool(self, tool: str, size: float | None = None) -> None:
        """Take up what she calls ``tool`` — her label, her settings."""
        self._op_log.append({"op": "tool", "tool": tool, "size": size})
        if self._sheet is not None:
            self._sheet.pick_tool(tool, size)

    def set_brush(
        self,
        size: float | None = None,
        opacity: float | None = None,
        hardness: float | None = None,
        scatter: float | None = None,
        texture: float | None = None,
        erase: bool | None = None,
        blend: str | None = None,
    ) -> None:
        """Dial the current brush — any utensil is a point here."""
        self._op_log.append(
            {
                "op": "brush",
                "size": size,
                "opacity": opacity,
                "hardness": hardness,
                "scatter": scatter,
                "texture": texture,
                "erase": erase,
                "blend": blend,
            }
        )
        if self._sheet is not None:
            self._sheet.set_brush(size, opacity, hardness, scatter, texture, erase, blend)

    def stroke(self, points: list[tuple[float, float]]) -> None:
        if not points:
            return
        self._op_log.append({"op": "stroke", "n": len(points)})
        if self._sheet is not None:
            self._sheet.stroke(points)

    def line(self, x1: float, y1: float, x2: float, y2: float) -> None:
        self.stroke([(x1, y1), (x2, y2)])

    def ellipse(self, x: float, y: float, w: float, h: float, fill: bool = False) -> None:
        self._op_log.append({"op": "ellipse", "fill": fill})
        if self._sheet is not None:
            self._sheet.ellipse(x, y, w, h, fill)

    def rect(self, x: float, y: float, w: float, h: float, fill: bool = False) -> None:
        self._op_log.append({"op": "rect", "fill": fill})
        if self._sheet is not None:
            self._sheet.rect(x, y, w, h, fill)

    def polygon(self, points: list[tuple[float, float]], fill: bool = False) -> None:
        if len(points) < 3:
            return
        self._op_log.append({"op": "polygon", "fill": fill})
        if self._sheet is not None:
            self._sheet.polygon(points, fill)

    def fill(self, x: float, y: float, tolerance: float = 24.0) -> None:
        self._op_log.append({"op": "fill", "at": (x, y), "tolerance": tolerance})
        if self._sheet is not None:
            self._sheet.fill(x, y, tolerance)

    def clear(self) -> None:
        self._op_log.append({"op": "clear"})
        if self._sheet is not None:
            self._sheet.clear()

    def undo(self) -> bool:
        """Take back the last mark on the active sheet."""
        if self._sheet is None or not self._sheet.undo():
            return False
        self._op_log.append({"op": "undo"})
        return True

    def redo(self) -> bool:
        """Put back the last mark taken back."""
        if self._sheet is None or not self._sheet.redo():
            return False
        self._op_log.append({"op": "redo"})
        return True

    def finish(
        self,
        description: str = "",
        mood: str = "",
    ) -> DrawingResult | None:
        """Finish the sheet — save it and remember it.

        Returns the DrawingResult, or None when there is nowhere to
        save or no backend produced an image.
        """
        sheet = self._sheet
        if sheet is None:
            logger.warning("no sheet to finish")
            return None
        tools = sorted({entry["tool"] for entry in self._op_log if entry["op"] == "tool"})
        colors = sorted(
            {
                tuple(min(255, max(0, round(_finite_or(c, 0.0)))) for c in entry["rgb"])
                for entry in self._op_log
                if entry["op"] == "color"
            }
        )
        # Gestures are what she actually did: tagged labels plus the
        # mark ops themselves — a fill or an ellipse is a gesture too.
        gestures = sorted(
            {entry["gesture"] for entry in self._op_log if entry.get("gesture")}
            | {
                entry["op"]
                for entry in self._op_log
                if entry["op"] in ("stroke", "line", "ellipse", "rect", "polygon", "fill")
            }
        )
        # Hues ride every color she dipped, not just tagged strokes —
        # derive them from the color ops so no mark is hueless.
        hues = sorted(
            {_hue_degrees(*(c / 255 for c in rgb)) for rgb in colors}
            | {entry["hue"] for entry in self._op_log if entry.get("hue") is not None}
        )
        n_strokes = sum(
            1
            for entry in self._op_log
            if entry["op"] in ("stroke", "line", "ellipse", "rect", "polygon", "fill")
        )

        filepath = ""
        timestamp = time.time()
        if self._data_dir is None:
            logger.warning("no data directory set — drawing not saved")
            return None
        self._data_dir.mkdir(parents=True, exist_ok=True)
        path = self._data_dir / f"drawing_{int(timestamp)}.webp"
        # Two sittings in the same second must not collide.
        n = 0
        while path.exists():
            n += 1
            path = self._data_dir / f"drawing_{int(timestamp)}_{n}.webp"
        sheet.to_image().save(str(path), format="WEBP", lossless=True, quality=100, method=4)
        self._prune_old_drawings()
        filepath = str(path)

        result = DrawingResult(
            filepath=filepath,
            width=self.width,
            height=self.height,
            description=description,
            timestamp=timestamp,
            mood=mood,
            tools_used=tools,
            colors_used=[f"#{r:02x}{g:02x}{b:02x}" for r, g, b in colors],
            strokes=n_strokes,
        )
        self._record_drawing(result, gestures, hues)
        self._sheet = None
        return result

    # Internal hooks for the session driver — it records intent into
    # the op log so history remembers the gesture/hue she chose.
    def _tag(self, gesture: str | None = None, hue: float | None = None) -> None:
        if gesture is None and hue is None:
            return
        # A gesture tag carries the hue it was made in — the color
        # currently on the utensil — so her art history can say what
        # she reached for, not just how she moved.
        if hue is None and self._sheet is not None:
            r, g, b, _a = self._sheet._color
            hue = _hue_degrees(r, g, b)
        if hue is not None:
            hue = _finite_or(hue, 0.0) % 360.0
        self._op_log.append({"op": "tag", "gesture": gesture, "hue": hue})

    def _prune_old_drawings(self) -> None:
        """Keep the newest ``_MAX_SAVED_DRAWINGS`` files; delete older."""
        if self._data_dir is None:
            return
        candidates: list[tuple[float, Path]] = []
        for path in self._data_dir.glob("drawing_*.webp"):
            stem = path.stem.removeprefix("drawing_")
            try:
                if "_" in stem:
                    base, seq = stem.rsplit("_", 1)
                    ts = int(base) + int(seq) / 1000
                else:
                    ts = float(stem)
            except ValueError:
                continue
            candidates.append((ts, path))
        candidates.sort()
        excess = len(candidates) - _MAX_SAVED_DRAWINGS
        for _, path in candidates[: max(excess, 0)]:
            try:
                path.unlink()
            except OSError as e:
                logger.warning("could not prune old drawing %s: %s", path, e)


def _flood_mask_np(
    comp: np.ndarray,
    seed: tuple[int, int],
    tolerance: float,
) -> np.ndarray:
    """``cv2.floodFill`` MASK_ONLY in NumPy — the cv2-absent path.

    Same semantics: 8-connectivity region growing where a candidate
    pixel joins when every channel sits within ``tolerance`` of the
    pixel it was reached from (the non-FIXED_RANGE comparison), the
    seed included. Returns the (H, W) boolean region.
    """
    h, w = comp.shape[:2]
    region = np.zeros((h, w), bool)
    c = comp.astype(np.int32)
    x0, y0 = seed
    region[y0, x0] = True
    stack = [(y0, x0)]
    while stack:
        y, x = stack.pop()
        base = c[y, x]
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                ny, nx = y + dy, x + dx
                if (dy == 0 and dx == 0) or not (0 <= ny < h and 0 <= nx < w):
                    continue
                if region[ny, nx]:
                    continue
                if np.abs(c[ny, nx] - base).max() <= tolerance:
                    region[ny, nx] = True
                    stack.append((ny, nx))
    return region
