"""Focused tests for occipital_lobe saliency, motion, and visual cortex."""

import numpy as np
import pytest

from Self_World.Python.occipital_lobe.motion import MotionProcessor
from Self_World.Python.occipital_lobe.mtl_bridge import MemoryBridge
from Self_World.Python.occipital_lobe.saliency import _MAP_H, _MAP_W, SaliencyMap
from Self_World.Python.occipital_lobe.visual_cortex import (
    VENTRAL_FEATURE_DIM,
    VisualCortex,
)
from Self_World.Python.occipital_lobe.vtc import VTCFeatureSpace

# ── Saliency ──────────────────────────────────────────────────────


class TestSaliencyMap:
    """Tests for LIP saliency map and winner-take-all selection."""

    def test_blank_frame_has_no_winner(self):
        """A blank frame yields an all-zero map and no attended location."""
        saliency = SaliencyMap()
        result = saliency.compute(np.zeros((48, 64, 3), dtype=np.uint8))

        assert result.priority.shape == (_MAP_H, _MAP_W)
        assert result.scene_salience == 0.0
        assert result.attended is None
        assert saliency.attend_next(result) is None

    def test_local_contrast_attracts_attention_and_ior_suppresses_it(self):
        """Local contrast wins, and inhibition of return suppresses that cell."""
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        rng = np.random.default_rng(0)
        frame[:24, :32] = rng.integers(0, 256, (24, 32, 3), dtype=np.uint8)

        saliency = SaliencyMap()
        result = saliency.compute(frame)
        attended = saliency.attend_next(result, frame_shape=(48, 64))

        assert attended is not None
        assert attended.salience > 0.0
        assert 0 <= attended.map_y < _MAP_H
        assert 0 <= attended.map_x < _MAP_W
        assert attended.map_y < _MAP_H // 2
        assert attended.map_x < _MAP_W // 2
        assert 0.0 <= attended.y < 48.0
        assert 0.0 <= attended.x < 64.0
        assert attended.feature in result.feature_weights

        again = saliency.compute(frame)
        assert (
            again.priority[attended.map_y, attended.map_x]
            < result.priority[attended.map_y, attended.map_x]
        )

    def test_goal_bias_selects_target_and_clears(self):
        """Top-down goal bias gives a blank frame one attended target."""
        saliency = SaliencyMap()
        blank = np.zeros((48, 64, 3), dtype=np.uint8)
        assert saliency.attend_next(saliency.compute(blank)) is None

        saliency.set_goal_bias(0.0, 0.0)
        biased = saliency.compute(blank)
        attended = saliency.attend_next(biased, frame_shape=(48, 64))
        assert attended is not None
        assert attended.map_y <= 1
        assert attended.map_x <= 1

        saliency.clear_goal_bias()
        assert saliency._goal_map is None


# ── Motion ────────────────────────────────────────────────────────


def _square_frame(x0: int, y0: int = 40) -> np.ndarray:
    """A 40-pixel bright square on a 120×120 black frame."""
    frame = np.zeros((120, 120, 3), dtype=np.uint8)
    frame[y0 : y0 + 40, x0 : x0 + 40] = 200
    return frame


class TestMotionProcessor:
    """Tests for MT/V5 optic-flow estimation."""

    def test_first_frame_and_stationary_pair_report_no_motion(self):
        """One frame, or two identical frames, carry no motion."""
        processor = MotionProcessor(cell_px=40)
        frame = _square_frame(8)

        first = processor.process(frame)
        assert not first.moving
        assert first.fastest() is None
        assert first.regions == []

        second = processor.process(frame)
        assert not second.moving
        assert second.global_motion == 0.0
        assert second.regions == []

    def test_rightward_shift_detects_direction_and_region(self):
        """A square shifted right yields rightward flow and one region."""
        processor = MotionProcessor(cell_px=40)
        processor.process(_square_frame(8))
        field = processor.process(_square_frame(12))

        assert field.moving
        assert field.cells
        assert field.global_motion > 0.0
        assert abs(field.dominant_direction) < 0.2
        assert all(cell.u > 0.0 for cell in field.cells)
        assert all(abs(cell.v) < 1e-6 for cell in field.cells)
        assert field.fastest() is not None
        assert field.fastest().speed == max(cell.speed for cell in field.cells)
        assert len(field.regions) == 1
        assert len(field.regions[0].cells) == len(field.cells)
        assert field.regions[0].speed > 0.0

    def test_reset_and_resolution_change_clear_previous_frame(self):
        """A reset or a new frame size starts a fresh frame pair."""
        processor = MotionProcessor(cell_px=40)
        processor.process(_square_frame(8))
        assert processor.process(_square_frame(12)).moving

        processor.reset()
        assert not processor.process(_square_frame(12)).moving

        processor.process(_square_frame(8))
        resized = np.zeros((80, 80, 3), dtype=np.uint8)
        assert not processor.process(resized).moving


# ── Visual cortex ─────────────────────────────────────────────────


class _FakeEmbeddings:
    """Minimal embedding store for visual-cortex tests."""

    def __init__(self, vectors: dict[str, np.ndarray]) -> None:
        self._vectors = vectors

    def get_concept_vector(self, concept_name: str) -> np.ndarray | None:
        """Return the stored vector for a concept name."""
        return self._vectors.get(concept_name)


def _make_cortex(monkeypatch, **kwargs) -> VisualCortex:
    """Build a VisualCortex with disk persistence disabled."""
    monkeypatch.setattr(VTCFeatureSpace, "load", lambda self, path=None: False)
    monkeypatch.setattr(VTCFeatureSpace, "save", lambda self, path=None: None)
    monkeypatch.setattr(MemoryBridge, "load", lambda self, path=None: False)
    monkeypatch.setattr(MemoryBridge, "save", lambda self, path=None: None)
    return VisualCortex(**kwargs)


class TestVisualCortex:
    """Tests for the learned ventral stream."""

    def test_see_without_ventral_features_marks_view_novel(self, monkeypatch):
        """A frame the eye cannot resolve returns a novel empty percept."""
        cortex = _make_cortex(monkeypatch, vtc_n_components=4, embedding_dim=8, eye=object())
        percept = cortex.see(np.zeros((2, 2, 3), dtype=np.uint8))

        assert percept.vtc_vector is None
        assert percept.is_novel
        assert percept.concept is None
        assert percept.describe() == "see"

    def test_see_maps_look_fields_and_builds_vtc_vector(self, monkeypatch):
        """A valid ventral descriptor becomes a VTC vector and percept fields."""
        cortex = _make_cortex(monkeypatch, vtc_n_components=4, embedding_dim=8, eye=object())
        feats = np.linspace(0.1, 1.0, VENTRAL_FEATURE_DIM)
        look = {
            "visual_regime": "photopic",
            "dominant_color": "green",
            "scene_luminance": 0.25,
            "illuminant_name": "daylight",
        }
        monkeypatch.setattr(cortex, "_ventral_features", lambda frame: (look, feats))

        percept = cortex.see(np.zeros((8, 8, 3), dtype=np.uint8), learn=True)

        assert percept.vtc_vector is not None
        assert percept.vtc_vector.shape == (4,)
        assert percept.v1_summary == "photopic"
        assert percept.dominant_color == "green"
        assert percept.brightness == pytest.approx(0.25)
        assert percept.illuminant == "daylight"
        assert percept.vtc_prediction_error == 0.0
        assert percept.surprise == pytest.approx(0.5)
        status = cortex.status()
        assert status["vtc_samples"] == 1
        assert status["last_percept"]["concept"] is None

    def test_learn_and_imagine_use_mtl_bridge(self, monkeypatch):
        """Learning binds a VTC vector to a concept, and imagine reverses it."""
        embedding = np.linspace(0.2, 0.9, 8)
        cortex = _make_cortex(
            monkeypatch,
            embeddings=_FakeEmbeddings({"tree": embedding}),
            vtc_n_components=4,
            embedding_dim=8,
            eye=object(),
        )
        feats = np.linspace(0.1, 1.0, VENTRAL_FEATURE_DIM)
        monkeypatch.setattr(cortex, "_ventral_features", lambda frame: ({}, feats))

        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        assert cortex.learn_from_image(frame, "missing") is False
        assert cortex.learn_from_image(frame, "tree") is True
        assert cortex.mtl.n_examples == 1
        assert cortex.mtl.n_concepts == 1
        assert cortex.mtl.W is not None

        imagined = cortex.imagine("tree")
        assert imagined is not None
        assert imagined.shape == (4,)
        assert cortex.imagine("missing") is None

    def test_learn_and_imagine_without_embeddings_fail_safely(self, monkeypatch):
        """No embedding store means no learning and no generated vector."""
        cortex = _make_cortex(monkeypatch, vtc_n_components=4, embedding_dim=8, eye=object())
        frame = np.zeros((8, 8, 3), dtype=np.uint8)

        assert cortex.learn_from_image(frame, "tree") is False
        assert cortex.imagine("tree") is None
