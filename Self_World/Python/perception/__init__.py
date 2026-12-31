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

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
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

# Members load lazily: the worlds sit inside import cycles, so an eager
# import here would deadlock the graph the first time any submodule is
# touched. ``__getattr__`` resolves each exported name to the submodule
# that defines it on first access; the TYPE_CHECKING block above keeps
# the same names visible to static checkers.

# exported name -> (module, attribute defined there)
_EXPORTS: dict[str, tuple[str, str]] = {
    "decode_image_bytes": ("Self_World.Python.occipital_lobe.image_utils", "decode_image_bytes"),
    "load_image": ("Self_World.Python.occipital_lobe.image_utils", "load_image"),
    "resize_for_vision": ("Self_World.Python.occipital_lobe.image_utils", "resize_for_vision"),
    "MemoryBridge": ("Self_World.Python.occipital_lobe.mtl_bridge", "MemoryBridge"),
    "TrainingExample": ("Self_World.Python.occipital_lobe.mtl_bridge", "TrainingExample"),
    "DetectedFace": ("Self_World.Python.occipital_lobe.recognition", "DetectedFace"),
    "KnownFace": ("Self_World.Python.occipital_lobe.recognition", "KnownFace"),
    "VTCFeatureSpace": ("Self_World.Python.occipital_lobe.vtc", "VTCFeatureSpace"),
    "IntegratedPerception": ("Self_World.Python.perception.core", "IntegratedPerception"),
    "Intent": ("Self_World.Python.perception.core", "Intent"),
    "MultisensoryInput": ("Self_World.Python.perception.core", "MultisensoryInput"),
    "MultisensoryIntegrator": ("Self_World.Python.perception.core", "MultisensoryIntegrator"),
    "PatternWeights": ("Self_World.Python.perception.core", "PatternWeights"),
    "Perception": ("Self_World.Python.perception.core", "Perception"),
    "QuestionType": ("Self_World.Python.perception.core", "QuestionType"),
    "SensoryModality": ("Self_World.Python.perception.core", "SensoryModality"),
    "compute_intent_probabilities": (
        "Self_World.Python.perception.core",
        "compute_intent_probabilities",
    ),
    "perceive": ("Self_World.Python.perception.core", "perceive"),
}


def __getattr__(name: str) -> Any:  # noqa: V103 — PEP 562 lazy-import hook
    """Resolve an exported name or ``pkg.module`` on first access."""
    if name in _EXPORTS:
        module_name, attr = _EXPORTS[name]
        value = getattr(importlib.import_module(module_name), attr)
        globals()[name] = value
        return value
    try:
        module = importlib.import_module(f"{__name__}.{name}")
    except ModuleNotFoundError as error:
        if error.name != f"{__name__}.{name}":
            raise
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from error
    globals()[name] = module
    return module


def __dir__() -> list[str]:
    """Expose the lazy members to ``dir()`` without importing them."""
    return sorted(set(globals()) | set(__all__) | set(_EXPORTS))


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
