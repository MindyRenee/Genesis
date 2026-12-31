"""Perception — understanding what arrives: text intent, sound, and faces.

This package bundles Genesis's perceptual subsystems into a coherent
unit. Consumers import from here rather than individual modules.

Subsystems:
    Perception, Intent, QuestionType — core perception and intent
        classification of what the user says
    IntegratedPerception — integrated perception pipeline
    perceive, compute_intent_probabilities — perception functions
    DetectedFace, KnownFace — face-recognition vocabulary (the
        recognizer itself is ``genesis_body.FaceRecognizer`` in Rust)

The auditory front end lives in ``temporal_lobe`` (``auditory.py``
cortex, ``speech.py`` voice); the visual
front end lives in ``occipital_lobe`` (``vision.py`` — the
mathematical eye from ``genesis_body`` plus the afferent nerves —
with object and face recognition, epipolar geometry, motion,
saliency, and the visual-spacetime bridge gathered alongside);
the dorsal where-stream's spatial cognition lives in ``parietal_lobe``.
"""

from __future__ import annotations

from Self_World.Python.occipital_lobe.image_utils import (
    decode_image_bytes,
    load_image,
    resize_for_vision,
)
from Self_World.Python.occipital_lobe.mtl_bridge import MemoryBridge, TrainingExample
from Self_World.Python.occipital_lobe.recognition import DetectedFace, KnownFace
from Self_World.Python.occipital_lobe.vtc import VTCFeatureSpace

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
