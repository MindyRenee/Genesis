"""Painting — how she moves when she sits down to draw.

This module is *her side* of the program: the part that decides where
her hand goes and what it carries. It is deliberately free play — the
way a person explores a paint program is by trying things. She picks
a color anywhere on the wheel, dials a brush anywhere in parameter
space (any size, any softness, any scatter, any texture — including
lifting paint off the sheet again), and moves through any path across
the page.

The sitting is hers without fences: there is no gesture menu, no
prescribed color sectors, no fixed sitting length, no fixed mark
count, no bounded brush or palette ranges, and no gate on when she may
draw. Every mark is a fresh roll over the whole domain; her own art
history is the only thing that leans the next roll.

There is no prescription here: no fixed technique list, no required
subject, no chemical pipeline. The medium (``canvas.Canvas``) supplies
paper, color, and a parameterized brush; this supplies motion.
"""

from __future__ import annotations

import colorsys
import itertools
import math
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from Outer_World.Python.art.canvas import Canvas, DrawingResult
    from Self_World.Python.limbic_system.emotion import EmotionalState

__all__ = ["Painter"]

# The sitting ends when a geometric draw lands (probability per mark)
# and a free walk ends when its own geometric draw lands. Neither has
# a ceiling: a sitting can hold one mark or a thousand.
_P_SIT_END = 0.12
_P_STEP_END = 0.12
_P_POLYGON_END = 0.25


class Painter:
    """Her hand at the program — free, exploratory mark-making.

    Each call to :meth:`paint` is one sitting: a fresh sheet, a run of
    marks she chooses move by move, then the finished piece. Nothing
    is planned ahead of time, and nothing caps what she may try.
    """

    def __init__(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(seed)

    # ── A sitting ─────────────────────────────────────────────────

    def paint(
        self,
        canvas: Canvas,
        emotion: EmotionalState | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> DrawingResult | None:
        """One sitting at the program. Returns the finished drawing.

        ``emotion`` leans the rolls — her state bends the palette and
        the mark energy, never fences them. A neutral state is the
        identity lean. ``should_stop`` ends the sitting early — the
        partial piece still finishes, it just holds fewer marks.
        """
        if not canvas.new_sheet(paper=self._pick_paper()):
            return None
        lean = self._lean(emotion)
        for _ in range(self._sitting_length(lean)):
            if should_stop is not None and should_stop():
                break
            self._one_move(canvas, lean)
        return canvas.finish()

    def _lean(self, emotion: EmotionalState | None) -> tuple[float, float]:
        """How her current state leans the rolls — a soft bias, never a fence.

        Returns ``(valence, alertness)`` in clamped ``[-1, 1]`` /
        ``[0, 1]``. Valence shifts the palette toward warm and light
        when positive, cool and dark when negative; alertness scales
        mark energy — sitting length, walk length and step, brush
        size. The whole domain stays reachable either way; the lean
        only bends where the distribution sits inside it.
        """
        if emotion is None:
            return 0.0, 0.5
        valence = getattr(emotion, "valence", 0.0) or 0.0
        alertness = getattr(emotion, "alertness", 0.5) or 0.5
        return (
            float(max(-1.0, min(1.0, valence))),
            float(max(0.0, min(1.0, alertness))),
        )

    def _sitting_length(self, lean: tuple[float, float]) -> int:
        """How many marks this sitting holds — unbounded, geometric,
        lengthened by alertness."""
        _valence, alertness = lean
        energy = 0.6 + 0.8 * alertness
        return max(1, int(self._rng.geometric(_P_SIT_END) * energy))

    # ── Choices ───────────────────────────────────────────────────

    def _pick_paper(self) -> tuple[int, int, int]:
        """Any paper color at all — the whole wheel, both poles."""
        r, g, b = (int(v) for v in self._rng.integers(0, 256, size=3))
        return (r, g, b)

    def _pick_color(self, lean: tuple[float, float]) -> tuple[int, int, int, float]:
        """Any color anywhere on the wheel, any alpha — leaned by mood.

        Valence bends the roll: positive valence shifts the hue
        toward the warm arc and lifts value (light), negative toward
        the cool arc and dark. The whole wheel stays reachable.
        """
        valence, _alertness = lean
        hue = (float(self._rng.uniform(0.0, 360.0)) + valence * 40.0) % 360.0
        sat = float(self._rng.uniform(0.0, 1.0))
        val = float(min(1.0, max(0.0, self._rng.uniform(0.0, 1.0) + valence * 0.12)))
        r, g, b = colorsys.hsv_to_rgb(hue / 360.0, sat, val)
        alpha = float(self._rng.uniform(0.0, 1.0))
        return int(r * 255.999), int(g * 255.999), int(b * 255.999), alpha

    def _dial_brush(self, canvas: Canvas, lean: tuple[float, float]) -> dict:
        """Any point in brush space — her own implement this move,
        sized by mark energy."""
        _valence, alertness = lean
        energy = 0.6 + 0.8 * alertness
        span = float(max(canvas.width, canvas.height))
        return {
            "size": float(math.exp(self._rng.uniform(math.log(0.25), math.log(span))) * energy),
            "opacity": float(self._rng.uniform(0.0, 1.0)),
            "hardness": float(self._rng.uniform(0.0, 1.0)),
            "scatter": float(self._rng.uniform(0.0, 1.0)),
            "texture": float(self._rng.uniform(0.0, 1.0)),
            "erase": bool(self._rng.uniform() < 0.12),
            "blend": str(self._rng.choice(("normal", "multiply"))),
        }

    @staticmethod
    def _name_it(brush: dict) -> str:
        """What the implement she dialed resembles — her label for it."""
        if brush["erase"]:
            return "eraser"
        if brush["scatter"] > 0.6:
            return "spray"
        if brush["hardness"] < 0.35:
            return "brush"
        if brush["texture"] > 0.65:
            return "crayon"
        if brush["blend"] == "multiply":
            return "marker"
        if brush["size"] < 2.0:
            return "pencil"
        if brush["size"] > 12.0:
            return "marker"
        return "pen"

    # ── Motion — any path a hand can make ─────────────────────────

    def _rand_point(self, canvas: Canvas) -> tuple[float, float]:
        return (
            float(self._rng.uniform(0.0, float(canvas.width))),
            float(self._rng.uniform(0.0, float(canvas.height))),
        )

    def _walk(self, canvas: Canvas, lean: tuple[float, float]) -> list[tuple[float, float]]:
        """One free walk — every turn and step is an open roll.

        The walk starts anywhere on the page, takes an unbounded
        number of steps, and each step's length and turn are drawn
        over their whole domains. Alertness scales the energy: a
        lively walk is longer with longer strides, a calm one shorter
        and tighter. Nothing is clamped: the canvas clips whatever
        runs past the edge.
        """
        _valence, alertness = lean
        energy = 0.6 + 0.8 * alertness
        w, h = float(canvas.width), float(canvas.height)
        span = min(w, h)
        x = float(self._rng.uniform(0.0, w))
        y = float(self._rng.uniform(0.0, h))
        heading = float(self._rng.uniform(0.0, math.tau))
        steps = max(1, int(self._rng.geometric(_P_STEP_END) * energy))
        pts = [(x, y)]
        for _ in range(steps):
            step = span * float(math.exp(self._rng.uniform(math.log(1e-3), 0.0))) * energy
            heading += float(self._rng.uniform(-math.pi, math.pi))
            x += step * math.cos(heading)
            y += step * math.sin(heading)
            pts.append((x, y))
        return pts

    @staticmethod
    def _walk_label(pts: list[tuple[float, float]]) -> str:
        """What the walk actually did — measured, never assigned."""
        if len(pts) < 2:
            return "dot"
        length = sum(math.hypot(bx - ax, by - ay) for (ax, ay), (bx, by) in itertools.pairwise(pts))
        if length <= 0.0:
            return "dot"
        net = math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1])
        return "loop" if net < 0.15 * length else "walk"

    def _one_move(self, canvas: Canvas, lean: tuple[float, float]) -> None:
        """One mark: pick up an implement, dip a color, move."""
        kind = float(self._rng.uniform())
        brush = self._dial_brush(canvas, lean)
        r, g, b, a = self._pick_color(lean)
        hue = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)[0] * 360.0
        canvas._tag(hue=hue)

        if kind < 0.12:
            self._make_shape(canvas, brush, (r, g, b, a))
            return
        if kind < 0.22:
            x, y = self._rand_point(canvas)
            canvas.pick_tool("fill")
            canvas.set_color(r, g, b, a)
            canvas.fill(x, y, tolerance=float(self._rng.uniform(0.0, 255.0)))
            return

        canvas.pick_tool(self._name_it(brush), size=brush["size"])
        canvas.set_brush(
            opacity=brush["opacity"],
            hardness=brush["hardness"],
            scatter=brush["scatter"],
            texture=brush["texture"],
            erase=brush["erase"],
            blend=brush["blend"],
        )
        canvas.set_color(r, g, b, a)
        pts = self._walk(canvas, lean)
        canvas._tag(gesture=self._walk_label(pts))
        canvas.stroke(pts)

    def _make_shape(
        self,
        canvas: Canvas,
        brush: dict,
        rgba: tuple[int, int, int, float],
    ) -> None:
        """A closed figure — ellipse, rect, or polygon; outline or solid."""
        r, g, b, a = rgba
        canvas.pick_tool(self._name_it(brush), size=brush["size"])
        canvas.set_brush(
            opacity=brush["opacity"],
            hardness=brush["hardness"],
            scatter=brush["scatter"],
            texture=brush["texture"],
            erase=brush["erase"],
            blend=brush["blend"],
        )
        canvas.set_color(r, g, b, a)
        kind = str(self._rng.choice(("ellipse", "rect", "polygon")))
        fill = bool(self._rng.uniform() < 0.5)
        w, h = float(canvas.width), float(canvas.height)
        if kind == "ellipse":
            x = float(self._rng.uniform(-w * 0.5, w))
            y = float(self._rng.uniform(-h * 0.5, h))
            canvas.ellipse(
                x,
                y,
                float(self._rng.uniform(0.0, w * 2.0)),
                float(self._rng.uniform(0.0, h * 2.0)),
                fill=fill,
            )
        elif kind == "rect":
            x = float(self._rng.uniform(-w * 0.5, w))
            y = float(self._rng.uniform(-h * 0.5, h))
            canvas.rect(
                x,
                y,
                float(self._rng.uniform(0.0, w * 2.0)),
                float(self._rng.uniform(0.0, h * 2.0)),
                fill=fill,
            )
        else:
            n = 3 + int(self._rng.geometric(_P_POLYGON_END))
            canvas.polygon([self._rand_point(canvas) for _ in range(n)], fill=fill)
