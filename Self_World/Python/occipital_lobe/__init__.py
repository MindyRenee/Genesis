"""Occipital subsystem — vision: the eye and visual processing.

════════════════════════════════════════════════════════════════════════
ANATOMY AND FUNCTION
════════════════════════════════════════════════════════════════════════

The occipital lobe is the visual cortex. It receives the eye's
retinal signal through the lateral geniculate nucleus of the
thalamus and extracts form, motion, color, and depth. In Genesis
the afferent path is ``sight.optic_nerve`` — the mind's end of the
body's optic nerve — and everything downstream of it lives here:

- ``vision`` — the ``Vision`` organ: thalamic gate, frame capture,
  the mathematical eye, scene assembly, and integration into
  memory, chemistry, and brain waves.
- ``visual_cortex`` — the learned ventral "what" stream.
- ``vtc`` — the ventral temporal feature space (incremental PCA).
- ``mtl_bridge`` — the VTC → concept embedding projection.
- ``image_utils`` — image loading, decoding, and vision resizing.
- ``epipolar`` — MSTd two-view geometry: self-motion, heading,
  parallax depth.
- ``motion`` — MT/V5 optic flow between consecutive frames.
- ``saliency`` — LIP topographic saliency map and attentional
  selection (the dorsal "where" stream's priority map).
- ``visual_spacetime`` — the calibrated bridge from visual geometry
  into the shared self/inner/outer causal workspace.
- ``object_recognition`` — IT cortex: YOLOv5s object detection.
- ``recognition`` — FFA: YuNet detection + SFace face embeddings.
"""

from __future__ import annotations

import importlib
from types import ModuleType


def __getattr__(name: str) -> ModuleType:  # noqa: V103 — PEP 562 lazy-import hook
    """Resolve ``pkg.module`` on first access.

    Self_World modules sit inside import cycles, so members load
    lazily: ``import pkg`` stays cheap and ``pkg.module`` binds the
    real submodule only when something asks for it.
    """
    if name in __all__:
        module = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "epipolar",
    "image_utils",
    "motion",
    "mtl_bridge",
    "object_recognition",
    "recognition",
    "saliency",
    "sight",
    "vision",
    "visual_cortex",
    "visual_spacetime",
    "vtc",
]
