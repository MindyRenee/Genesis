"""The mathematical eye — ``genesis_body.Eye``.

The Rust ``occipital_lobe::vision`` module is the ``eye-rs`` port: schematic-eye
optics, accommodation, pupil, neural retina, eye movements, color, and
the closed-loop ``Eye``. It reaches Python only when the
``genesis_body`` extension is built with the ``python`` feature, so
every test here skips cleanly when it is not.
"""

from typing import Any

import pytest

genesis_body: Any = None
try:
    import genesis_body as _genesis_body_ext

    genesis_body = _genesis_body_ext
except ImportError:  # pragma: no cover - extension not built
    pass

Eye: Any = getattr(genesis_body, "Eye", None) if genesis_body is not None else None

pytestmark = [  # noqa: V107 — pytest reads pytestmark by name
    pytest.mark.slow,
    pytest.mark.skipif(Eye is None, reason="genesis_body.Eye not built"),
]


def test_standard_scene_is_well_formed() -> None:
    scene = Eye.standard_scene()
    assert scene, "standard_scene should not be empty"
    for obj in scene:
        assert len(obj) == 5
        x, y, z, intensity, size_deg = obj
        assert z > 0.0
        assert intensity > 0.0
        assert size_deg > 0.0
        assert all(v == v for v in (x, y, z, intensity, size_deg))


def test_virtual_eye_steps_a_scene() -> None:
    eye = Eye(7)
    scene = Eye.standard_scene()
    state = eye.step_scene(scene, 0.05)
    for key in (
        "t",
        "pupil_mm",
        "lens_power_d",
        "gaze_az_deg",
        "gaze_el_deg",
        "lid_transmission",
        "scene_luminance",
        "detected",
        "ganglion_mean",
    ):
        assert key in state
    assert 1.0 <= state["pupil_mm"] <= 8.0
    assert state["t"] == pytest.approx(0.05)


def test_perceive_rgb24_returns_frame_state() -> None:
    eye = Eye(11)
    width, height = 64, 48
    # A neutral mid-gray frame — enough photons for the pipeline, no
    # structure required for the state contract.
    rgb24 = bytes([128] * (width * height * 3))
    state = eye.perceive_rgb24(width, height, rgb24, 1.0 / 30.0, 1.0)
    assert state["pupil_mm"] > 0.0
    assert state["scene_luminance"] >= 0.0
    assert "motion" in state
    assert "focus_score" in state


def test_perceive_rgb24_rejects_bad_length() -> None:
    eye = Eye(3)
    with pytest.raises(ValueError):
        eye.perceive_rgb24(4, 4, b"\x00" * 10, 0.03, 1.0)
