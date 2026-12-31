"""TemporalLobe — comprehension, lexicon, and semantic grounding.

Wernicke's area (comprehension), the anterior temporal semantic hub
(grounding, topic resolution), and the medial-temporal encoding
machinery (concept learning, episodic store) live here. The
network-only machinery is grown at construction; the pieces wired to
prefrontal state (synapses, memory store) grow as projections arrive —
the frontal lobe calls the grow_* methods when it has the deps, but
the objects live on this region.
"""

from __future__ import annotations

import logging
from typing import Any

from Inner_World.Python.latent_spaces.language_latent_space import LanguageLatentSpace
from Inner_World.Python.latent_spaces.light_cone_runtime import LightConeExperienceBridge
from Self_World.Python.temporal_lobe.comprehension import Comprehension
from Self_World.Python.temporal_lobe.concept_learner import ConceptLearner
from Self_World.Python.temporal_lobe.memory_store import MemoryStore
from Self_World.Python.temporal_lobe.semantic_grounding import SemanticGrounder
from Self_World.Python.temporal_lobe.spacetime_workspace import SpacetimeWorkspace
from Self_World.Python.temporal_lobe.topic_resolver import TopicResolver

logger = logging.getLogger(__name__)


class TemporalLobe:
    """The temporal region: heard words become meaning here.

    Attributes:
        comprehension: Wernicke's mechanism — text to propositions.
        semantic_grounder: binds surface forms to concepts (ATL hub).
        topic_resolver: extracts the discourse topic from input.
        concept_learner: word-label acquisition (grown with synapses).
        memory_store: episodic encoding (grown with frontal deps).
    """

    def __init__(self, network) -> None:
        self.network = network
        # Wernicke — utterance comprehension
        self.comprehension = Comprehension()
        # Shared geometry for the same parsed language used by grounding.
        self.language_latent_space = LanguageLatentSpace()
        # Self-state geometry — injected by Mind; understood language
        # crosses into it only through the registered L→S boundary.
        self.self_latent_space: Any = None
        # Anterior temporal semantic hub — grounding + topics
        self.semantic_grounder = SemanticGrounder(network)
        self.topic_resolver = TopicResolver(network)
        # Medial temporal — grown as projections arrive
        self.concept_learner: ConceptLearner | None = None
        self.memory_store: MemoryStore | None = None
        # Shared causal spacetime — one self apex across self/inner/outer.
        # The cognitive map publishes its observations into this same
        # workspace, and the status snapshot reads it back.
        self.spacetime = SpacetimeWorkspace()
        # The hippocampal-entorhinal organ — grid phases, place nodes,
        # anchors, transition graph. It is domain-agnostic: the world
        # channel feeds it grid coordinates, and the general channel
        # feeds it state-space position (see prefrontal). Orientation
        # is a general function, not a game function.
        from Self_World.Python.temporal_lobe.cognitive_map import CognitiveMap

        self.cognitive_map = CognitiveMap(spacetime=self.spacetime)
        # Grounded-experience → adaptive light-cone manifold bridge.
        self.light_cone_bridge = LightConeExperienceBridge()
        # Optional differentiable backend; None when PyTorch is absent.
        self.torch_light_cone = self._build_torch_field()

    def observe_language(
        self, text: str, result: Any, *, direction: str = "inbound"
    ) -> dict[str, Any]:
        """Update language geometry from a real parsed utterance."""
        snapshot = self.language_latent_space.observe(text, result, direction=direction)
        # Comprehended language crosses into self geometry through the
        # registered modality boundary — inbound from OUTER, outbound from
        # INNER — never by implicit coordinate sharing.
        space = getattr(self, "self_latent_space", None)
        if space is not None:
            try:
                space.cross_language_state(
                    snapshot.get("latent_state", ()),
                    confidence=float(snapshot.get("parse_confidence", 1.0)),
                    direction=direction,
                )
            except Exception as e:  # noqa: BLE001
                logger.debug(f"temporal.observe_language.self_latent: {e!r}")
        return snapshot

    def grow_concept_learner(self, synapses) -> ConceptLearner:
        """Grow the label-acquisition machinery on the synaptic substrate."""
        self.concept_learner = ConceptLearner(network=self.network, synapses=synapses)
        return self.concept_learner

    def grow_memory_store(self, **deps: Any) -> MemoryStore:
        """Grow episodic encoding from the deps the caller projects in."""
        self.memory_store = MemoryStore(**deps)
        return self.memory_store

    @staticmethod
    def _build_torch_field():
        """Instantiate the optional PyTorch light-cone field when available."""
        try:
            from Inner_World.Python.latent_spaces.light_cone_torch import TorchLightConeField

            return TorchLightConeField()
        except ImportError:
            return None

    def process_world_event(self, event, embeddings) -> bool:
        """Feed a grounded external event into the shared light-cone manifold."""
        return self.light_cone_bridge.process(event, embeddings)

    def light_cone_diagram(self, **kwargs):
        """Diagram primitives for the shared-apex light-cone view."""
        return self.light_cone_bridge.manifold.diagram(**kwargs)

    def light_cone_summary(self):
        """Structural diagnostics for the adaptive light-cone manifold."""
        return self.light_cone_bridge.manifold.summary()

    def spacetime_summary(self):
        """Causal diagnostics for the shared self/inner/outer workspace."""
        return self.spacetime.state_summary()
