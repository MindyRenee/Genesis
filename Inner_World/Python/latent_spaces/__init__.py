"""Latent-space structure — typed boundaries between Genesis's domains.

The domains (experiential, interoceptive, self, language) keep their own
categories and coordinate dimensions; exchange across a boundary happens
only through registered, dimension-checked linear maps. See
``boundaries.py`` for the graph that enforces this.

The light cone lives here too — the causal geometry of the shared Self
apex (``light_cones.py``), its plain numpy math (``light_cone_numpy``),
the optional torch twin (``light_cone_torch``), and the experience
bridge into it (``light_cone_runtime``).
"""

from __future__ import annotations

from . import boundaries, gabriels_horn, light_cone_numpy, light_cone_runtime, light_cones

__all__ = [
    "boundaries",
    "gabriels_horn",
    "light_cone_numpy",
    "light_cone_runtime",
    "light_cones",
]
