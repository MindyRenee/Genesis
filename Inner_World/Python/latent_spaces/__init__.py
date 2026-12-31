"""Latent-space structure — typed boundaries between Genesis's domains.

The vesica piscis domains (self, inner, outer) keep their own categories
and coordinate dimensions; exchange across a boundary happens only through
registered, dimension-checked linear maps, and modalities such as language
cross as categories rather than as regions. See ``boundaries.py`` for the
graph that enforces this.

The light cone lives here too — the causal geometry of the shared Self
apex (``light_cones.py``), its plain numpy math (``light_cone_numpy``),
the optional torch twin (``light_cone_torch``), and the experience
bridge into it (``light_cone_runtime``).

The latent geometries themselves live here as well: the self's
geometric latent-state model (``latent_geometry``), the independent
self/inner/outer latent metrics (``personal_latent_spacetime``), and
the machine-native language latent geometry
(``language_latent_space``).
"""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from . import (
        boundaries,
        gabriels_horn,
        language_latent_space,
        latent_geometry,
        light_cone_numpy,
        light_cone_runtime,
        light_cone_torch,
        light_cones,
        personal_latent_spacetime,
    )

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
    "boundaries",
    "gabriels_horn",
    "language_latent_space",
    "latent_geometry",
    "light_cone_numpy",
    "light_cone_runtime",
    "light_cone_torch",
    "light_cones",
    "personal_latent_spacetime",
]
