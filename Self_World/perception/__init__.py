"""Perception — understanding what arrives: text intent, sound, and faces.

This package bundles Genesis's perceptual subsystems into a coherent
unit. Consumers import from here rather than individual modules.

Subsystems:
    Perception, Intent, QuestionType — core perception and intent
        classification of what the user says
    IntegratedPerception — integrated perception pipeline
    perceive, compute_intent_probabilities — perception functions
    FaceRecognizer, DetectedFace, KnownFace — face recognition
    AmbientListener, contains_wake_word, strip_wake_word — the ears

The visual front end lives in ``vision`` (the mathematical eye from
``genesis_body`` plus the afferent nerves); the dorsal where-stream
estimators live in ``parietal_lobe``.
"""

from __future__ import annotations

from infrastructure.image_utils import (
    decode_image_bytes,
    load_image,
    resize_for_vision,
)

# Re-exports of the temporal visual-memory names consumers reached
# through this package — the modules themselves are unchanged.
from temporal_lobe.mtl_bridge import MemoryBridge, TrainingExample
from temporal_lobe.recognition import DetectedFace, FaceRecognizer, KnownFace
from temporal_lobe.vtc import VTCFeatureSpace

from .ambient import AmbientListener, contains_wake_word, strip_wake_word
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
    "AmbientListener",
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
    "contains_wake_word",
    "decode_image_bytes",
    "load_image",
    "perceive",
    "resize_for_vision",
    "strip_wake_word",
]
