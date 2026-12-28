"""ParietalLobe — attention, the situation model, and spatial imagery.

The dorsal attention network (IPS substrate), the where/what-if world
model, and the spatial substrate (grid, scene, transforms, imagery)
live here.
"""

from __future__ import annotations

from Self_World.Python.occipital_lobe.saliency import SaliencyMap
from Self_World.Python.parietal_lobe.abstract_reasoning import AbstractReasoner
from Self_World.Python.parietal_lobe.attention import AttentionSystem
from Self_World.Python.parietal_lobe.correspondence import CorrespondenceLedger
from Self_World.Python.parietal_lobe.math import ParietalMath
from Self_World.Python.parietal_lobe.situation_model import SituationModel
from Self_World.Python.parietal_lobe.spatial_imagery import SpatialImagery
from Self_World.Python.parietal_lobe.structure import StructurePerceiver, discover_structure


class ParietalLobe:
    """The parietal region: the where-pathway and attentional control.

    Attributes:
        attention: dorsal attention network — selects what reaches cortex.
        situation_model: the running model of the current scene.
        correspondence: truth-checking over that model — posteriors on
            whether propositions correspond to the state of affairs it
            has settled.
        math: the number cortex — the parietal mathematics faculties
            the mind computes with.
        abstract: relational abstraction — skeletons, isomorphs, and
            bound systems over the concept network.
    """

    def __init__(self, network) -> None:
        self.network = network
        # Dorsal attention network — IPS substrate
        self.attention = AttentionSystem(network=network)
        # The running world model — entities, relations, affordances
        self.situation_model = SituationModel()
        # The correspondence ledger checks claims against this model —
        # truth lives where the described world is represented.
        self.correspondence = CorrespondenceLedger(self.situation_model)
        # LIP priority map — bottom-up saliency and winner-take-all
        # selection over the dorsal visual stream.
        self.saliency = SaliencyMap()
        # Depictive spatial workspace — imagery skills grounded in the
        # shared concept network.
        self.imagery = SpatialImagery(network=network)
        # Structural-form perception — the scene's organization as a
        # settled variational flow, with session memory.
        self.structure = StructurePerceiver()
        # The intraparietal number cortex — exact calculation,
        # symbolic manipulation, and the domain faculties
        # (statistics, analysis, topology, ...) the frontal reasoning
        # path routes to.
        self.math = ParietalMath()
        # Relational abstraction — skeletons, schemas, isomorphs, and
        # bound relational systems over the shared concept network.
        # The analogy and complexity faculties the frontal reasoning
        # path queries.
        self.abstract = AbstractReasoner(network=network)

    def compute_saliency(self, rgb, v1=None, motion=None):
        """Build the LIP priority map for one frame."""
        return self.saliency.compute(rgb, v1=v1, motion=motion)

    def attend_next(self, result=None, frame_shape=None):
        """Select the next attended location with inhibition of return."""
        return self.saliency.attend_next(result=result, frame_shape=frame_shape)

    def imagine(self, grid, skill):
        """Apply a spatial-imagery skill to an internal grid copy."""
        return self.imagery.imagine(grid, skill)

    def recognize_change(self, before, after):
        """Name the single skill explaining a before→after grid change."""
        return self.imagery.recognize_change(before, after)

    def observe_structure(self, scene):
        """Settle the scene's structural form with session memory."""
        return self.structure.observe(scene)

    def discover_structure(self, scene):
        """One-shot structural read with no session memory."""
        return discover_structure(scene)
