"""field_color: spectrum → perceptual color translation."""

from __future__ import annotations

import pytest

from Inner_World.Python import field_color


def test_no_spectrum_is_black() -> None:
    assert field_color.spectrum_to_rgb(None) == (0, 0, 0)
    assert field_color.spectrum_to_rgb([]) == (0, 0, 0)
    assert field_color.spectrum_to_rgb([0.0] * 10) == (0, 0, 0)
    assert field_color.spectrum_to_hex(None) == "#000000"


def test_non_finite_is_black() -> None:
    spec = [0.5] * 9 + [float("nan")]
    assert field_color.spectrum_to_rgb(spec) == (0, 0, 0)


def test_output_bounds_and_hex_format() -> None:
    for spec in (
        [1.0] * 10,
        [0.0] * 9 + [1.0],
        [0.3, 0.1, 0.7, 0.2, 0.4, 0.6, 0.8, 0.5, 0.9, 0.1],
    ):
        rgb = field_color.spectrum_to_rgb(spec)
        assert all(0 <= c <= 255 for c in rgb)
        hx = field_color.spectrum_to_hex(spec)
        assert hx.startswith("#") and len(hx) == 7
        assert hx == f"#{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}"


def test_dominant_band_moves_the_hue() -> None:
    """A delta-dominant spectrum and an epsilon-dominant one must not
    render the same color — the hue carries the band identity."""
    slow = [0.0] * 10
    slow[1] = 0.9  # delta
    fast = [0.0] * 10
    fast[9] = 0.9  # epsilon
    rgb_slow = field_color.spectrum_to_rgb(slow)
    rgb_fast = field_color.spectrum_to_rgb(fast)
    assert rgb_slow != rgb_fast


def test_low_power_desaturates() -> None:
    """A whisper of power should not claim a saturated hue."""
    spec = [0.0] * 9 + [0.02]
    r, g, b = field_color.spectrum_to_rgb(spec)
    # Near-gray: channels within a small spread of each other.
    assert max(r, g, b) - min(r, g, b) < 60


def test_flat_spectrum_is_gray_not_black() -> None:
    """Uniform power across bands cancels hue → neutral gray."""
    spec = [0.4] * 10
    r, g, b = field_color.spectrum_to_rgb(spec)
    assert r == pytest.approx(g, abs=30)
    assert g == pytest.approx(b, abs=30)
    assert max(r, g, b) > 0  # but still lit — there is power


def test_dominant_band_names_wire_order() -> None:
    spec = [0.0] * 10
    spec[4] = 0.5  # sigma
    spec[8] = 0.9  # gamma — strongest
    assert field_color.dominant_band(spec) == "gamma"
    assert field_color.dominant_band([0.0] * 10) is None
    assert field_color.dominant_band(None) is None


def test_short_spectrum_still_renders() -> None:
    """Fewer than ten bands is not an error — hues zip to what exists."""
    rgb = field_color.spectrum_to_rgb([0.8, 0.2])
    assert all(0 <= c <= 255 for c in rgb)
