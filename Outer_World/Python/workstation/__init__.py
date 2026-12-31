"""Workstation — the places and instruments she acts through.
The Rust body (``Outer_World.Rust.src.workstation``) holds the physics:
minimum-jerk pointer trajectories, critically damped spring motion,
and display/DPI coordinate geometry.
Mirror map — ``Outer_World.Rust.src.workstation``:
    ``kinematics.rs``   ↔ ``desktop.py``    (pointer motion physics)
    ``display.rs``      ↔ ``desktop.py``    (geometry, coordinate maps)
    ``environment.rs``  ↔ ``environment.py`` (successor map, (I−γP)⁻¹)
    — no counterpart: ``web_search.py``, ``project_composer.py``,
      ``project_creator.py`` (HTTP/scaffolding)

"""
# Rust mirror: ``Outer_World.Rust.src.workstation`` holds the
# structural and mathematical body (motion, display geometry, the
# successor map); this package holds the written description.

from __future__ import annotations

import importlib
from types import ModuleType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from . import environment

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
    "environment",
]
