"""Perception — understanding what arrives: text intent, sound, and faces.

This package bundles Genesis's perceptual subsystems into a coherent
unit. Consumers import from here rather than individual modules.

Subsystems:
    Perception, Intent, QuestionType — core perception and intent
        classification of what the user says
    IntegratedPerception — integrated perception pipeline
    perceive, compute_intent_probabilities — perception functions
    FaceRecognizer, DetectedFace, KnownFace — face recognition

The auditory front end lives in ``temporal_lobe`` (``ambient.py``
listener, ``auditory.py`` cortex, ``speech.py`` voice); the visual
front end lives in ``occipital_lobe`` (``vision.py`` — the
mathematical eye from ``genesis_body`` plus the afferent nerves —
with object and face recognition, epipolar geometry, motion,
saliency, and the visual-spacetime bridge gathered alongside);
the dorsal where-stream's spatial cognition lives in ``parietal_lobe``.
"""

from __future__ import annotations

from Self_World.Python.infrastructure.image_utils import (
    decode_image_bytes,
    load_image,
    resize_for_vision,
)
from Self_World.Python.occipital_lobe.recognition import DetectedFace, FaceRecognizer, KnownFace

# Re-exports of the temporal visual-memory names consumers reached
# through this package — the modules themselves are unchanged.
from Self_World.Python.temporal_lobe.mtl_bridge import MemoryBridge, TrainingExample
from Self_World.Python.temporal_lobe.vtc import VTCFeatureSpace

from .core import (
    IntegratedPerception,
    Intent,
    MultisensoryInput,
    MultisensoryIntegrator,
    PatternWeights,
    Perception,
    QuestionType,
    SensoryModality,
    compute_intent_probabilities,
    perceive,
)

__all__ = [
    "DetectedFace",
    "FaceRecognizer",
    "IntegratedPerception",
    "Intent",
    "KnownFace",
    "MemoryBridge",
    "MultisensoryInput",
    "MultisensoryIntegrator",
    "PatternWeights",
    "Perception",
    "QuestionType",
    "SensoryModality",
    "TrainingExample",
    "VTCFeatureSpace",
    "compute_intent_probabilities",
    "decode_image_bytes",
    "load_image",
    "perceive",
    "resize_for_vision",
]
