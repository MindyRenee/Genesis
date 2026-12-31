"""Spectrum → color: her state in a form the world can see.

The modeled band powers she broadcasts are machine state — precise,
but illegible to anything that isn't already decoding GNFD. A color
is the same state translated into the oldest broadcast channel
there is: light. Each wire band owns an equidistant hue on the
color wheel; the emitted color is the power-weighted hue of her
spectrum at an intensity set by how much power there is at all.

The mapping is deliberately simple and total:

- **Hue** — circular mean of per-band hues weighted by power.
  A delta-dominant signature leans red-orange; a gamma-dominant
  one leans violet. Mixed states land between.
- **Saturation** — rises with mean band power; a flat or silent
  spectrum desaturates toward gray rather than claiming a hue
  it doesn't have.
- **Value** — rises with mean band power; silence is dark.

This is a *rendering*, not a measurement — the color is derived
from the same modeled powers the packet carries, so the two
encodings can never disagree. ``spectrum_to_hex`` is the wire
form; ``spectrum_to_rgb`` the display form.
"""

from __future__ import annotations

import colorsys
import math

# FIELD_BANDS wire order — must match field_probe._wire_order and the
# Rust FIELD_BANDS table. Each band owns an equidistant hue on the
# full wheel, so an evenly-powered spectrum cancels to neutral gray
# while a dominant band pulls the color toward its own hue.
_BAND_NAMES = (
    "infraslow",
    "delta",
    "theta",
    "alpha",
    "sigma",
    "beta1",
    "beta2",
    "beta3",
    "gamma",
    "epsilon",
)

_SAT_MAX = 0.85
_VAL_FLOOR = 0.10
_VAL_CEIL = 0.95


def band_hues() -> tuple[float, ...]:
    """Per-band hue (0..1) in FIELD_BANDS wire order — evenly spaced
    around the wheel."""
    n = len(_BAND_NAMES)
    return tuple(i / n for i in range(n))


def spectrum_to_rgb(spectrum: list[float] | tuple[float, ...] | None) -> tuple[int, int, int]:
    """Translate wire-ordered band powers to an (r, g, b) triple.

    ``spectrum`` is the same list the GNFD packet carries — 0..1
    modeled powers in FIELD_BANDS order. ``None``, empty, or
    non-finite input renders black: no spectrum, no color.
    """
    if not spectrum:
        return (0, 0, 0)
    vals = [float(v) for v in spectrum[: len(_BAND_NAMES)]]
    if not all(math.isfinite(v) for v in vals):
        return (0, 0, 0)
    vals = [min(1.0, max(0.0, v)) for v in vals]
    total = sum(vals)
    if total <= 0.0:
        return (0, 0, 0)

    # Circular mean of band hues, power-weighted. The resultant's
    # length is the spectrum's hue coherence: 1.0 for a single
    # dominant band, ~0 for an even spread — and an even spread has
    # no hue to show, so saturation scales by it.
    hues = band_hues()
    sx = sum(v * math.cos(2.0 * math.pi * h) for v, h in zip(vals, hues, strict=False))
    sy = sum(v * math.sin(2.0 * math.pi * h) for v, h in zip(vals, hues, strict=False))
    mean_hue = (math.atan2(sy, sx) / (2.0 * math.pi)) % 1.0
    hue_coherence = math.hypot(sx, sy) / total

    # Total power sets light — a typical active state carries a few
    # bands at partial power, so full brightness arrives around
    # total ≈ 2.5. Saturation still scales with per-band mean and
    # hue coherence.
    mean_power = total / len(_BAND_NAMES)
    sat = _SAT_MAX * min(1.0, mean_power * 4.0) * hue_coherence
    val = _VAL_FLOOR + (_VAL_CEIL - _VAL_FLOOR) * min(1.0, total / 2.5)
    r, g, b = colorsys.hsv_to_rgb(mean_hue, sat, val)
    return (int(r * 255), int(g * 255), int(b * 255))


def spectrum_to_hex(spectrum: list[float] | tuple[float, ...] | None) -> str:
    """Wire form of the color: ``"#RRGGBB"``."""
    r, g, b = spectrum_to_rgb(spectrum)
    return f"#{r:02X}{g:02X}{b:02X}"


def dominant_band(spectrum: list[float] | tuple[float, ...] | None) -> str | None:
    """Name of the strongest wire band — the hue's anchor, for logs."""
    if not spectrum:
        return None
    vals = [float(v) for v in spectrum[: len(_BAND_NAMES)]]
    if not vals or not all(math.isfinite(v) for v in vals):
        return None
    i = max(range(len(vals)), key=lambda j: vals[j])
    return _BAND_NAMES[i] if vals[i] > 0.0 else None
