"""Sight — the eye and its afferent path.

``optic_nerve`` is the mind's end of the body's optic nerve: the
retina (``genesis-retina``, the camera's sole carrier) writes raw
frames into a shared-memory segment and this module wraps them
zero-copy for the LGN.
``optic_relay`` publishes an X display into a second nerve-style
segment — her screen eye. Processing begins downstream, in
``vision``.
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
    "optic_nerve",
    "optic_relay",
]
