"""Occipital subsystem — vision: the eye and visual processing.

════════════════════════════════════════════════════════════════════════
ANATOMY AND FUNCTION
════════════════════════════════════════════════════════════════════════

The occipital lobe is the visual cortex. It receives the eye's
retinal signal through the lateral geniculate nucleus of the
thalamus and extracts form, motion, color, and depth. In Genesis
the afferent path is ``sight.optic_nerve`` — the mind's end of the
body's optic nerve — and the higher interpretation lives downstream
in ``vision`` and ``visual_cortex``.
"""

from __future__ import annotations

import importlib
from types import ModuleType


def __getattr__(name: str) -> ModuleType:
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
    "sight",
]
