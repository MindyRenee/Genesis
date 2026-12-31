"""Spatial — the perceptual-symbolic layer of Genesis's reasoning.

Semantic reasoning traverses relations between *concepts*. This
package gives Genesis the complementary capacity: perceiving structure
in spatial input and reasoning about it symbolically — the parietal
"where/how" stream made explicit.

Pipeline:

    Grid (raw cells)
        |
        v
    perceive() -> Scene           objects + spatial relations
        |                           (the perceptual parse)
        +--> ground_scene()        Scene -> concept network edges
        |                           (semantic grounding)
        v
    SpatialReasoner.solve()        Transform hypotheses, verified
        |                           against every observed transition
        v
    SpatialSolution                rule + predictions

Consumers:
    - The cognition engine holds a ``SpatialReasoner`` instance
      (``prefrontal.spatial_reasoner``) sharing the competence
      substrate, and its learned rules surface in status.
    - The world channel poses tasks: a ``perceive()`` payload of
      ``{"transitions": [[before, after], ...], "queries": [...]}``
      is solved by ``mind._solve_world_spatial_task`` and answered
      back as an action carrying the predicted grids — see
      ``frontal_lobe/conversation.py``.
    - The same source verifies the answer with a
      ``{"task_outcome": {"success": bool, "score": float}}``
      payload; ``_record_world_spatial_outcome`` hands it to
      ``SpatialReasoner.record_task_outcome`` so the parietal
      competence learns from externally verified outcomes.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from Self_World.Python.parietal_lobe.grid import Grid
    from Self_World.Python.parietal_lobe.grounding import (
        ground_scene,
        scene_facts,
        scene_relations_for,
    )
    from Self_World.Python.parietal_lobe.scene import (
        ObjectRelation,
        PerceivedObject,
        Scene,
        SpatialRelationKind,
        perceive,
    )
    from Self_World.Python.parietal_lobe.transforms import Transform, Transition, propose

    from .solver import SpatialHypothesis, SpatialReasoner, SpatialSolution

# Members load lazily: the worlds sit inside import cycles, so an eager
# import here would deadlock the graph the first time any submodule is
# touched. ``__getattr__`` resolves each exported name to the submodule
# that defines it on first access; the TYPE_CHECKING block above keeps
# the same names visible to static checkers.

# exported name -> (module, attribute defined there)
_EXPORTS: dict[str, tuple[str, str]] = {
    "Grid": ("Self_World.Python.parietal_lobe.grid", "Grid"),
    "ground_scene": ("Self_World.Python.parietal_lobe.grounding", "ground_scene"),
    "scene_facts": ("Self_World.Python.parietal_lobe.grounding", "scene_facts"),
    "scene_relations_for": ("Self_World.Python.parietal_lobe.grounding", "scene_relations_for"),
    "ObjectRelation": ("Self_World.Python.parietal_lobe.scene", "ObjectRelation"),
    "PerceivedObject": ("Self_World.Python.parietal_lobe.scene", "PerceivedObject"),
    "Scene": ("Self_World.Python.parietal_lobe.scene", "Scene"),
    "SpatialRelationKind": ("Self_World.Python.parietal_lobe.scene", "SpatialRelationKind"),
    "perceive": ("Self_World.Python.parietal_lobe.scene", "perceive"),
    "Transform": ("Self_World.Python.parietal_lobe.transforms", "Transform"),
    "Transition": ("Self_World.Python.parietal_lobe.transforms", "Transition"),
    "propose": ("Self_World.Python.parietal_lobe.transforms", "propose"),
    "SpatialHypothesis": ("Self_World.Python.parietal_lobe.spatial.solver", "SpatialHypothesis"),
    "SpatialReasoner": ("Self_World.Python.parietal_lobe.spatial.solver", "SpatialReasoner"),
    "SpatialSolution": ("Self_World.Python.parietal_lobe.spatial.solver", "SpatialSolution"),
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
    "Grid",
    "ObjectRelation",
    "PerceivedObject",
    "Scene",
    "SpatialHypothesis",
    "SpatialReasoner",
    "SpatialRelationKind",
    "SpatialSolution",
    "Transform",
    "Transition",
    "ground_scene",
    "perceive",
    "propose",
    "scene_facts",
    "scene_relations_for",
]
