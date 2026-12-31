"""Art — the plastic arts: the canvas, the studio tools, and painting.

Rust mirror: ``Outer_World.Rust.art`` holds the structural and
mathematical body (raster surfaces, stroke geometry, color math, the
painter's open choice curves); this package holds the written
description of what she makes and why.
Mirror map — ``Outer_World.Rust.art``:
    ``canvas.rs``     ↔ ``canvas.py``      (raster surface, blending)
    ``color.rs``      ↔ ``canvas.py``      (sRGB↔linear, RGB↔HSV, spectra)
    ``geometry.rs``   ↔ ``canvas.py``      (bezier, catmull-rom, arc length)
    ``painting.rs``   ↔ ``painting.py``    (painter's free-play choices)
    — no counterpart: ``studio.py`` (tool wiring only)

"""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from . import canvas, painting, studio

# Members load lazily: the worlds sit inside import cycles, so an eager
# import here would deadlock the graph the first time any submodule is
# touched. ``pkg.module`` binds the real submodule on first access.


def __getattr__(name: str) -> ModuleType:  # noqa: V103 — PEP 562 lazy-import hook
    """Resolve ``pkg.module`` on first access."""
    if name in __all__:
        module = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Expose the lazy members to ``dir()`` without importing them."""
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "canvas",
    "painting",
    "studio",
]
