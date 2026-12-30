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

from Self_World.Python.parietal_lobe.grid import Grid
from Self_World.Python.parietal_lobe.grounding import ground_scene, scene_facts, scene_relations_for
from Self_World.Python.parietal_lobe.scene import (
    ObjectRelation,
    PerceivedObject,
    Scene,
    SpatialRelationKind,
    perceive,
)
from Self_World.Python.parietal_lobe.transforms import Transform, Transition, propose

from .solver import SpatialHypothesis, SpatialReasoner, SpatialSolution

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
