"""Latent-space structure — typed boundaries between Genesis's domains.

The domains (experiential, interoceptive, self, language) keep their own
categories and coordinate dimensions; exchange across a boundary happens
only through registered, dimension-checked linear maps. See
``boundaries.py`` for the graph that enforces this.
"""

from __future__ import annotations

from . import boundaries, gabriels_horn

__all__ = [
    "boundaries",
    "gabriels_horn",
]
