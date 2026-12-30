"""Tests for emergent, salience-based thought selection in InnerLife.

These tests verify that Genesis's spontaneous thoughts emerge from its
actual internal state — concept activation, knowledge gaps, review
pressure, emotional salience, prediction error, body-state deviation —
rather than from a developer-defined menu of thought categories with
fixed weights and hardcoded seed lists.

Key behaviors tested:
- Topic selection from actual concept activation, not fixed seeds.
- Silence when no candidate is salient enough or expressible.
- Salience changes affect topic selection.
- Distress communication remains a state-triggered safety pathway.
- No hardcoded category weights drive selection.
"""

from __future__ import annotations

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from Inner_World.Python.reflection import Reflection
from Self_World.Python.frontal_lobe.reasoning import Reasoner
from Self_World.Python.frontal_lobe.reasoning.reasoner import ReasoningType
from Self_World.Python.limbic_system.curiosity import Curiosity
from Self_World.Python.limbic_system.emotion import EmotionalState
from Self_World.Python.sleep.inner_life import InnerLife
from Self_World.Python.temporal_lobe.concepts import ConceptNetwork, RelationType


def _make_network() -> ConceptNetwork:
    """Build a small concept network for testing."""
    net = ConceptNetwork()
    for name in ("alpha", "beta", "gamma", "delta", "epsilon"):
        net.add_concept(name, confidence=0.5)
    net.add_edge("alpha", "beta", RelationType.RELATED_TO, 0.8)
    net.add_edge("beta", "gamma", RelationType.RELATED_TO, 0.5)
    net.add_edge("gamma", "delta", RelationType.RELATED_TO, 0.3)
    return net


def _make_inner_life(network: ConceptNetwork | None = None, seed: int = 42) -> InnerLife:
    """Build an InnerLife with a small network and no callbacks."""
    net = network or _make_network()
    reasoning = Reasoner(net)
    curiosity = Curiosity(net, reasoning)
    reflection = Reflection(net)
    return InnerLife(
        net,
        curiosity,
        reflection,
        seed=seed,
    )


def _neutral_emotion() -> EmotionalState:
    """A neutral emotional state for baseline testing."""
    return EmotionalState(
        label="neutral",
        cognitive_style="balanced",
        alertness=0.5,
        valence=0.0,
        plasticity=0.5,
        creativity=0.5,
        openness_to_engage=0.5,
        caution=0.3,
    )


class TestSalienceCandidateCollection:
    """Tests for the candidate pool that drives thought selection."""

    def test_candidates_drawn_from_concept_activation(self):
        """Candidates should include recently-active concepts."""
        il = _make_inner_life()
        # Boost activation on a specific concept.
        concept = il.network.get_concept("alpha")
        if concept:
            concept.activation = 0.8
            concept.confidence = 0.6
        emotion = _neutral_emotion()
        candidates = il._collect_mental_candidates(emotion)
        topics = [c["topic"] for c in candidates]
        assert "alpha" in topics, "Active concept 'alpha' should appear in the candidate pool"

    def test_no_candidates_from_empty_network(self):
        """An empty network should produce no activation candidates."""
        net = ConceptNetwork()
        il = _make_inner_life(net)
        emotion = _neutral_emotion()
        candidates = il._collect_mental_candidates(emotion)
        # No concepts → no activation candidates. Other sources (curiosity,
        # review) may still produce candidates, but activation should not.
        activation_candidates = [c for c in candidates if c["source"] == "activation"]
        assert activation_candidates == [], "Empty network should produce no activation candidates"

    def test_low_confidence_concepts_excluded_from_activation(self):
        """Concepts below confidence 0.3 should not be activation candidates."""
        il = _make_inner_life()
        concept = il.network.get_concept("alpha")
        if concept:
            concept.activation = 0.9
            concept.confidence = 0.2  # below threshold
        emotion = _neutral_emotion()
        candidates = il._collect_mental_candidates(emotion)
        activation_topics = [c["topic"] for c in candidates if c["source"] == "activation"]
        assert "alpha" not in activation_topics, (
            "Low-confidence concept should not be an activation candidate"
        )

    def test_distress_candidate_only_when_negative_valence(self):
        """Distress candidates should only appear with negative valence."""
        il = _make_inner_life()
        # Positive emotion — no distress candidate.
        positive = EmotionalState(
            label="joy",
            cognitive_style="playful",
            alertness=0.6,
            valence=0.5,
            plasticity=0.5,
        )
        candidates = il._collect_mental_candidates(positive)
        distress = [c for c in candidates if c["mode"] == "distress"]
        assert distress == [], "Positive emotion should not produce distress candidate"

        # Negative emotion — distress candidate present.
        negative = EmotionalState(
            label="stressed",
            cognitive_style="alert",
            alertness=0.7,
            valence=-0.5,
            plasticity=0.3,
        )
        candidates = il._collect_mental_candidates(negative)
        distress = [c for c in candidates if c["mode"] == "distress"]
        assert len(distress) == 1, "Negative emotion should produce distress candidate"
        assert distress[0]["salience"] > 0.3, "Distress salience should scale with negative valence"

    def test_social_candidate_only_when_open_to_engage(self):
        """Social candidates should only appear when openness_to_engage > 0.3."""
        il = _make_inner_life()
        closed = EmotionalState(
            label="neutral",
            cognitive_style="balanced",
            alertness=0.5,
            valence=0.0,
            plasticity=0.5,
            openness_to_engage=0.2,  # closed
        )
        candidates = il._collect_mental_candidates(closed)
        social = [c for c in candidates if c["mode"] == "social"]
        assert social == [], "Closed state should not produce social candidate"

        open_state = EmotionalState(
            label="neutral",
            cognitive_style="balanced",
            alertness=0.5,
            valence=0.0,
            plasticity=0.5,
            openness_to_engage=0.8,  # open
        )
        candidates = il._collect_mental_candidates(open_state)
        social = [c for c in candidates if c["mode"] == "social"]
        assert len(social) == 1, "Open state should produce social candidate"

    def test_dream_residue_candidates_only_when_residues_exist(self):
        """Dream reflection candidates should only appear when residues exist."""
        il = _make_inner_life()
        emotion = _neutral_emotion()

        # No residues — no dream candidates.
        candidates = il._collect_mental_candidates(emotion)
        dream = [c for c in candidates if c["mode"] == "dream_reflection"]
        assert dream == [], "No residues should produce no dream candidates"

        # Add residues — dream candidates appear.
        il.add_dream_residues(["cognition", "memory"])
        candidates = il._collect_mental_candidates(emotion)
        dream = [c for c in candidates if c["mode"] == "dream_reflection"]
        assert len(dream) >= 1, "Residues should produce dream candidates"


class TestSalienceInhibition:
    """Tests for recency, arousal, and caution gating."""

    def test_recency_suppresses_repeated_topics(self):
        """Recently-thought-about topics should have reduced salience."""
        il = _make_inner_life()
        emotion = _neutral_emotion()
        # Record a thought about "alpha" recently.
        il._recent_thought_topics.append("alpha")
        il._recent_thought_topics.append("alpha")
        # Build a candidate for alpha with high salience.
        candidates = [
            {
                "topic": "alpha",
                "mode": "reflect",
                "salience": 0.8,
                "source": "activation",
            }
        ]
        inhibited = il._apply_salience_inhibition(candidates, emotion)
        # Should be suppressed (2 occurrences → 1 - 0.3*2 = 0.4 multiplier).
        assert inhibited[0]["salience"] < 0.8 * 0.5, (
            "Repeated topic should be significantly suppressed"
        )

    def test_low_arousal_suppresses_high_salience(self):
        """Low arousal should reduce salience (drowsy minds can't sustain)."""
        il = _make_inner_life()
        drowsy = EmotionalState(
            label="drowsy",
            cognitive_style="balanced",
            alertness=0.1,
            valence=0.0,
            plasticity=0.5,
        )
        candidates = [
            {
                "topic": "alpha",
                "mode": "reflect",
                "salience": 0.8,
                "source": "activation",
            }
        ]
        inhibited = il._apply_salience_inhibition(candidates, drowsy)
        assert inhibited[0]["salience"] < 0.8, "Low arousal should suppress salience"

    def test_caution_suppresses_expression(self):
        """High caution should suppress expression and social modes."""
        il = _make_inner_life()
        cautious = EmotionalState(
            label="neutral",
            cognitive_style="balanced",
            alertness=0.5,
            valence=0.0,
            plasticity=0.5,
            caution=0.9,
        )
        candidates = [
            {
                "topic": "alpha",
                "mode": "reflect",
                "salience": 0.5,
                "source": "activation",
            },
            {
                "topic": "expression",
                "mode": "expression",
                "salience": 0.5,
                "source": "expression_drive",
            },
        ]
        inhibited = il._apply_salience_inhibition(candidates, cautious)
        reflect_sal = next(c["salience"] for c in inhibited if c["mode"] == "reflect")
        expr_sal = next(c["salience"] for c in inhibited if c["mode"] == "expression")
        # Expression should be suppressed more than reflect.
        assert expr_sal < reflect_sal, (
            "High caution should suppress expression more than reflection"
        )

    def test_below_threshold_candidates_dropped(self):
        """Candidates with salience below 0.05 after inhibition should be dropped."""
        il = _make_inner_life()
        emotion = _neutral_emotion()
        candidates = [
            {
                "topic": "alpha",
                "mode": "reflect",
                "salience": 0.01,
                "source": "activation",
            }
        ]
        inhibited = il._apply_salience_inhibition(candidates, emotion)
        assert inhibited == [], "Below-threshold candidate should be dropped"


class TestSalienceSelection:
    """Tests for the soft-max sampling of salient candidates."""

    def test_most_salient_candidate_usually_wins(self):
        """The most salient candidate should win most often."""
        il = _make_inner_life(seed=123)
        candidates = [
            {"topic": "low", "mode": "reflect", "salience": 0.1, "source": "x"},
            {"topic": "high", "mode": "reflect", "salience": 0.9, "source": "x"},
            {"topic": "mid", "mode": "reflect", "salience": 0.3, "source": "x"},
        ]
        wins: dict[str, int] = {}
        for _ in range(100):
            selected = il._select_salient_candidate(list(candidates))
            if selected:
                wins[selected["topic"]] = wins.get(selected["topic"], 0) + 1
        assert wins.get("high", 0) > wins.get("low", 0), (
            "High-salience candidate should win more than low-salience"
        )
        assert wins.get("high", 0) > wins.get("mid", 0), (
            "High-salience candidate should win more than mid-salience"
        )

    def test_empty_candidates_returns_none(self):
        """No candidates should return None."""
        il = _make_inner_life()
        assert il._select_salient_candidate([]) is None

    def test_only_top_five_compete(self):
        """Only the top 5 candidates should be sampled from."""
        il = _make_inner_life(seed=42)
        # 10 candidates, top 5 are high, bottom 5 are low.
        candidates = []
        for i in range(5):
            candidates.append(
                {
                    "topic": f"top{i}",
                    "mode": "reflect",
                    "salience": 0.9,
                    "source": "x",
                }
            )
        for i in range(5):
            candidates.append(
                {
                    "topic": f"bot{i}",
                    "mode": "reflect",
                    "salience": 0.1,
                    "source": "x",
                }
            )
        wins: dict[str, int] = {}
        for _ in range(200):
            selected = il._select_salient_candidate(list(candidates))
            if selected:
                wins[selected["topic"]] = wins.get(selected["topic"], 0) + 1
        # Bottom candidates should never win (they're outside top 5).
        for i in range(5):
            assert wins.get(f"bot{i}", 0) == 0, (
                f"Bottom candidate 'bot{i}' should never win (outside top 5)"
            )


class TestGenerateThoughtSilence:
    """Tests that Genesis stays silent when it has nothing expressible."""

    def test_silence_with_empty_network(self):
        """No thoughts should be generated from an empty network."""
        net = ConceptNetwork()
        il = _make_inner_life(net, seed=42)
        emotion = _neutral_emotion()
        # With no concepts, no curiosity engine output, no bugs, no
        # self-model, the only candidates are from curiosity (which may
        # generate questions about gaps) and expression/connection/
        # existential drives. Without a cognition/composer, none of
        # these can be realized, so it should stay silent.
        # Run multiple times to check.
        for _ in range(10):
            thought = il._generate_thought(emotion)
            # It may produce a curiosity question (from the curiosity
            # engine), but it cannot produce a composed thought without
            # a cognition module. The key assertion: it doesn't produce
            # a thought from a hardcoded seed list.
            if thought is not None:
                # If it produced something, it must be a curiosity
                # question (the only mode that doesn't require composing
                # from knowledge).
                assert thought.trigger == "curiosity", (
                    f"Empty network should only produce curiosity questions, "
                    f"got trigger={thought.trigger}"
                )

    def test_silence_when_no_composer(self):
        """Without a composer, it can't realize reflect/memory/embodiment thoughts."""
        il = _make_inner_life(seed=42)
        # Boost activation so candidates exist.
        for cid in ("alpha", "beta"):
            concept = il.network.get_concept(cid)
            if concept:
                concept.activation = 0.8
                concept.confidence = 0.6
        emotion = _neutral_emotion()
        # No cognition/composer is set, so reflect/memory modes can't
        # compose. It should either stay silent or produce a curiosity
        # question (which doesn't need the composer).
        for _ in range(20):
            thought = il._generate_thought(emotion)
            if thought is not None:
                assert thought.trigger in ("curiosity",), (
                    f"Without composer, only curiosity questions should be "
                    f"realizable, got trigger={thought.trigger}"
                )


class TestNoHardcodedCategoryWeights:
    """Tests that the old fixed-weight category menu is gone."""

    def test_compute_thought_weights_removed(self):
        """The old _compute_thought_weights method should no longer exist."""
        il = _make_inner_life()
        assert not hasattr(il, "_compute_thought_weights"), (
            "_compute_thought_weights should be removed — replaced by "
            "salience-based candidate selection"
        )

    def test_build_thought_generators_removed(self):
        """The old _build_thought_generators method should no longer exist."""
        il = _make_inner_life()
        assert not hasattr(il, "_build_thought_generators"), (
            "_build_thought_generators should be removed — replaced by "
            "_realize_thought_from_candidate"
        )

    def test_select_weighted_thought_type_removed(self):
        """The old _select_weighted_thought_type method should no longer exist."""
        il = _make_inner_life()
        assert not hasattr(il, "_select_weighted_thought_type"), (
            "_select_weighted_thought_type should be removed — replaced by "
            "_select_salient_candidate"
        )

    def test_embodiment_thought_removed(self):
        """The old _embodiment_thought with hardcoded seeds should be gone."""
        il = _make_inner_life()
        assert not hasattr(il, "_embodiment_thought"), (
            "_embodiment_thought (hardcoded seed list) should be removed"
        )

    def test_interoceptive_thought_removed(self):
        """The old _interoceptive_thought with hardcoded seeds should be gone."""
        il = _make_inner_life()
        assert not hasattr(il, "_interoceptive_thought"), (
            "_interoceptive_thought (hardcoded seed list) should be removed"
        )

    def test_filter_known_concepts_removed(self):
        """The old _filter_known_concepts helper should be gone."""
        il = _make_inner_life()
        assert not hasattr(il, "_filter_known_concepts"), (
            "_filter_known_concepts (hardcoded seed filter) should be removed"
        )


class TestSalienceAffectsSelection:
    """Tests that changing internal state changes what it thinks about."""

    def test_activation_changes_topic(self):
        """Boosting a different concept's activation should change candidates."""
        il = _make_inner_life(seed=42)
        emotion = _neutral_emotion()

        # Boost alpha.
        alpha = il.network.get_concept("alpha")
        if alpha:
            alpha.activation = 0.9
            alpha.confidence = 0.6
        candidates_a = il._collect_mental_candidates(emotion)
        alpha_sal_a = [c["salience"] for c in candidates_a if c["topic"] == "alpha"]

        # Now boost beta instead, lower alpha.
        if alpha:
            alpha.activation = 0.1
        beta = il.network.get_concept("beta")
        if beta:
            beta.activation = 0.9
            beta.confidence = 0.6
        candidates_b = il._collect_mental_candidates(emotion)
        alpha_sal_b = [c["salience"] for c in candidates_b if c["topic"] == "alpha"]
        beta_sal_b = [c["salience"] for c in candidates_b if c["topic"] == "beta"]

        # Alpha should be less salient after deactivation.
        if alpha_sal_a and alpha_sal_b:
            assert alpha_sal_b[0] < alpha_sal_a[0], "Deactivating alpha should reduce its salience"
        # Beta should now be salient.
        assert len(beta_sal_b) > 0, "Activating beta should make it a candidate"

    def test_emotion_changes_distress_salience(self):
        """Moving from positive to negative emotion should add distress salience."""
        il = _make_inner_life(seed=42)
        positive = EmotionalState(
            label="joy",
            cognitive_style="playful",
            alertness=0.6,
            valence=0.5,
            plasticity=0.5,
        )
        negative = EmotionalState(
            label="stressed",
            cognitive_style="alert",
            alertness=0.7,
            valence=-0.6,
            plasticity=0.3,
        )
        pos_candidates = il._collect_mental_candidates(positive)
        neg_candidates = il._collect_mental_candidates(negative)
        pos_distress = [c["salience"] for c in pos_candidates if c["mode"] == "distress"]
        neg_distress = [c["salience"] for c in neg_candidates if c["mode"] == "distress"]
        assert pos_distress == [], "Positive emotion should have no distress salience"
        assert len(neg_distress) == 1 and neg_distress[0] > 0.3, (
            "Negative emotion should produce significant distress salience"
        )


class TestRecentTopicTracking:
    """Tests for the recency inhibition mechanism."""

    def test_recent_thought_topics_initialized(self):
        """_recent_thought_topics should be initialized as a bounded deque."""
        from collections import deque

        il = _make_inner_life()
        assert hasattr(il, "_recent_thought_topics")
        assert isinstance(il._recent_thought_topics, deque)
        assert il._recent_thought_topics.maxlen == 20

    def test_record_thought_appends_topic(self):
        """_record_thought should append the topic to recent_thought_topics."""
        from Self_World.Python.sleep.inner_life import SpontaneousThought

        il = _make_inner_life()
        emotion = _neutral_emotion()
        thought = SpontaneousThought(
            content="test",
            trigger="reflection",
            timestamp=0,
            metadata={"topic": "alpha"},
        )
        il._record_thought(thought, emotion)
        assert "alpha" in il._recent_thought_topics, (
            "Recorded thought topic should be in recent_thought_topics"
        )

    def test_record_thought_uses_trigger_when_no_topic(self):
        """When metadata has no topic, the trigger should be used."""
        from Self_World.Python.sleep.inner_life import SpontaneousThought

        il = _make_inner_life()
        emotion = _neutral_emotion()
        thought = SpontaneousThought(
            content="test",
            trigger="curiosity",
            timestamp=0,
        )
        il._record_thought(thought, emotion)
        assert "curiosity" in il._recent_thought_topics


# ─── Every reasoning type must reach speech ─────────────────────
#
# `_weave_reasoning` dispatches on ReasoningType to choose phrasing.
# A type with no branch is not an error — it is silently dropped, so
# the reasoning is computed, held, and then discarded without a word.
# That is exactly what happened to ABDUCTIVE: `reason_about` returns
# "fire is a possible explanation for smoke", and no branch matched, so
# the conclusion never reached `parts`. Enumerating the enum here makes
# a newly-added type fail loudly instead of quietly disappearing.

# The reasoning types _weave_reasoning has phrasing for. CONTRADICTION
# and SYNTHESIS are deliberately absent: a detected conflict and a
# combined synthesis are not standalone conclusions to speak aloud, they
# are meta-signals about the other results.
_SPOKEN_REASONING_TYPES = {
    "DEDUCTIVE",
    "ABDUCTIVE",
    "ANALOGICAL",
    "CAUSAL",
    "HYPOTHESIS",
}

_ABDUCTIVE_CONCLUSION = (
    "fire is a possible explanation for smoke (abductive inference: fire causes smoke)"
)


def _weave_one(reasoning_type):
    """Run one result of `reasoning_type` through the composer's dispatch."""
    from Inner_World.Python.thought_composer import ThoughtComposer
    from Self_World.Python.frontal_lobe.reasoning.reasoner import ReasoningResult

    composer = ThoughtComposer.__new__(ThoughtComposer)
    composer._rng = random.Random(0)
    composer._join_parts = lambda items: " ".join(items)
    parts: list[str] = []
    composer._weave_reasoning(
        parts,
        [
            ReasoningResult(
                conclusion=_ABDUCTIVE_CONCLUSION,
                reasoning_type=reasoning_type,
                evidence=[],
                confidence=0.5,
            )
        ],
        focused=False,
    )
    return " ".join(parts)


@pytest.mark.parametrize(
    "reasoning_type",
    [t for t in ReasoningType if t.name in _SPOKEN_REASONING_TYPES],
)
def test_reasoning_type_reaches_speech(reasoning_type) -> None:
    """Each spoken reasoning type produces non-empty prose."""
    assert _weave_one(reasoning_type), (
        f"{reasoning_type.value} produced no text — it has no branch in "
        f"_weave_reasoning and is being silently dropped"
    )


def test_abductive_inference_is_spoken_and_hedged() -> None:
    """Abductive reasoning surfaces, and keeps its uncertainty.

    Abduction runs from an observation back to a candidate cause, so it
    is a ranked guess. Presenting it flatly would overclaim, which is
    why the conclusion's own hedge must survive into the prose.
    """
    from Self_World.Python.frontal_lobe.reasoning.reasoner import ReasoningType

    spoken = _weave_one(ReasoningType.ABDUCTIVE)
    assert "fire" in spoken
    assert "possible" in spoken, f"abductive conclusion lost its hedge: {spoken!r}"


class TestInsightWriteBack:
    """An insight is a noticed connection — noticing it must close the loop.

    Without write-back the same "novel connection" pair re-fired every
    time it co-activated, because the gap was detected but never
    recorded. The insight now lands in the graph as a tentative
    related_to edge, so rediscovery is impossible by construction.
    """

    def test_novel_pair_writes_edge_and_does_not_refire(self):
        from Self_World.Python.sleep.inner_life import SpontaneousThought

        net = ConceptNetwork()
        net.add_concept("alpha", confidence=0.8)
        net.add_concept("beta", confidence=0.8)
        il = _make_inner_life(net)
        thought = SpontaneousThought(
            content="alpha meets beta",
            trigger="reflection",
            timestamp=0,
        )
        insight = il.detect_insight(thought, net)
        assert insight is not None, "unlinked pair should produce an insight"
        # The noticed connection is now part of the graph.
        edges = net.get_edges("alpha", "both")
        assert any(e.target == "beta" and e.origin == "insight" for e in edges), (
            "insight should write a tentative edge with provenance"
        )
        # The same co-activation can never re-fire — the loop is closed.
        assert il.detect_insight(thought, net) is None

    def test_dream_insight_never_writes_a_canonical_edge(self):
        from Self_World.Python.sleep.inner_life import SpontaneousThought

        net = ConceptNetwork()
        net.add_concept("gamma", confidence=0.8)
        net.add_concept("delta", confidence=0.8)
        il = _make_inner_life(net)
        dream = SpontaneousThought(
            content="gamma drifts with delta",
            trigger="dream",
            timestamp=0,
            is_dream=True,
        )
        # The pairing is still *noticed* — the insight fires.
        insight = il.detect_insight(dream, net)
        assert insight is not None
        # But it writes no canonical edge: dream chains random-walk
        # blended recall (holographic collisions resurface the same
        # false pair deterministically), so recurrence cannot be
        # evidence — promotion belongs to dream_synthesis and its
        # corroborating-path validation, not to repeat sightings.
        edges = net.get_edges("gamma", "both")
        assert not [e for e in edges if e.origin == "insight"], (
            "a dream sighting must stay hypothetical — no insight edge"
        )
        # Recurrence cannot ratchet the pair toward fact — and the
        # noticing itself depletes: a dream remembers what it already
        # announced, so the same pair does not re-fire as novel. The
        # ledger records *that she noticed*, never that the connection
        # is true — no edge is written either way.
        second = il.detect_insight(dream, net)
        assert second is None, "an already-announced dream pair is memory, not insight"
        edges = net.get_edges("gamma", "both")
        assert not [e for e in edges if e.origin == "insight"]
        # The ledger is pair-scoped: a different unlinked pairing in a
        # later dream is still genuinely novel and still fires.
        net.add_concept("epsilon", confidence=0.8)
        other = SpontaneousThought(
            content="gamma drifts with epsilon",
            trigger="dream",
            timestamp=0,
            is_dream=True,
        )
        assert il.detect_insight(other, net) is not None

    def test_charged_chemistry_renews_a_familiar_dream_pair(self):
        """A hot chemical night can make a noticed pair resurface.

        The seen-ledger is a dual-process trace: familiarity
        habituates the pairing, but a supra-baseline dopaminergic /
        cholinergic state (with norepinephrine suppressed, as in
        REM) leaves a charge that transiently restores the
        orienting response — the biology of a vivid recurring dream.
        """
        from Self_World.Python.sleep.inner_life import SpontaneousThought

        net = ConceptNetwork()
        net.add_concept("gamma", confidence=0.8)
        net.add_concept("delta", confidence=0.8)
        il = _make_inner_life(net)
        # Hot REM-like chemistry before the first noticing, so the
        # trace is born charged.
        il._last_core_chemicals = {
            "dopamine": 0.8,
            "acetylcholine": 0.8,
            "norepinephrine": 0.05,
            "adenosine": 0.1,
        }
        dream = SpontaneousThought(
            content="gamma drifts with delta",
            trigger="dream",
            timestamp=0,
            is_dream=True,
        )
        first = il.detect_insight(dream, net)
        assert first is not None
        assert first.confidence == 0.8  # first noticing is fully novel
        # The same pairing under the same hot chemistry resurfaces —
        # as a renewal, not a novelty.
        second = il.detect_insight(dream, net)
        assert second is not None, "charged chemistry should renew a warm trace"
        assert second.confidence == 0.6
        # But habituation always wins: each renewal increments the
        # familiarity count, so repeated co-activation under the same
        # chemistry must eventually go silent.
        renewals = 2
        while il.detect_insight(dream, net) is not None:
            renewals += 1
            assert renewals < 10, "habituation must extinguish renewals"

    def test_cold_chemistry_keeps_a_familiar_pair_silent(self):
        """Flat or stressed chemistry cannot renew a noticed pair."""
        from Self_World.Python.sleep.inner_life import SpontaneousThought

        net = ConceptNetwork()
        net.add_concept("gamma", confidence=0.8)
        net.add_concept("delta", confidence=0.8)
        il = _make_inner_life(net)
        dream = SpontaneousThought(
            content="gamma drifts with delta",
            trigger="dream",
            timestamp=0,
            is_dream=True,
        )
        assert il.detect_insight(dream, net) is not None
        # Even with a hot second encounter, the trace was born cold
        # (no chemistry at first noticing → zero charge), and flat
        # chemistry now gives G = 1 — below the renewal threshold.
        il._last_core_chemicals = {
            "dopamine": 0.35,
            "acetylcholine": 0.35,
            "norepinephrine": 0.30,
            "adenosine": 0.20,
        }
        assert il.detect_insight(dream, net) is None
        # And genuinely cold chemistry — high NE, high adenosine —
        # suppresses gain below neutral.
        il._last_core_chemicals = {
            "dopamine": 0.1,
            "acetylcholine": 0.1,
            "norepinephrine": 0.8,
            "adenosine": 0.6,
        }
        assert il.detect_insight(dream, net) is None

    def test_worn_trace_cannot_renew_even_under_hot_chemistry(self):
        """Enough notices habituate the pairing past any chemistry."""
        from Self_World.Python.sleep.inner_life import SpontaneousThought

        net = ConceptNetwork()
        net.add_concept("gamma", confidence=0.8)
        net.add_concept("delta", confidence=0.8)
        il = _make_inner_life(net)
        il._last_core_chemicals = {
            "dopamine": 0.9,
            "acetylcholine": 0.9,
            "norepinephrine": 0.0,
            "adenosine": 0.0,
        }
        dream = SpontaneousThought(
            content="gamma drifts with delta",
            trigger="dream",
            timestamp=0,
            is_dream=True,
        )
        pair_key = "\x1f".join(sorted(("delta", "gamma")))
        il._dream_seen_insights[pair_key] = {"n": 20, "c": 1.0, "t": __import__("time").time()}
        assert il.detect_insight(dream, net) is None


class TestCuriosityPersistence:
    """Asked questions must stay asked across a restart boundary."""

    def test_asked_questions_survive_restore(self):
        net = _make_network()
        reasoning = Reasoner(net)
        curiosity = Curiosity(net, reasoning)
        net.add_concept("wobble", confidence=0.1)
        emotion = _neutral_emotion()
        first = curiosity.generate_questions(emotion, active_concepts=["wobble"])
        assert any(q.target_concept == "wobble" for q in first), (
            "a low-confidence world concept should raise a question"
        )

        restored = Curiosity(net, reasoning)
        restored.restore_from_dict(curiosity.to_dict())
        second = restored.generate_questions(emotion, active_concepts=["wobble"])
        assert not any(q.target_concept == "wobble" for q in second), (
            "the same question must not regenerate after a restart"
        )

    def test_restore_rejects_malformed_state(self):
        curiosity = Curiosity(_make_network(), Reasoner(_make_network()))
        with pytest.raises(TypeError):
            curiosity.restore_from_dict({"asked_questions": "not-a-list"})


class TestQuestionComposerScaffoldFilter:
    """Internal scaffold nodes can never be question targets.

    A structural hub like ``_cat:emotion:positive`` has no definition
    and can never be given one by the user — it is bookkeeping, not
    knowledge. Asking about it produced the repeated unanswerable
    "what exactly is cat:emotion:positive?" loop.
    """

    def test_scaffold_topic_is_never_asked(self):
        from Self_World.Python.frontal_lobe.question_composer import QuestionComposer

        composer = QuestionComposer(ConceptNetwork(), seed=1)
        emotion = _neutral_emotion()
        assert composer.compose_follow_up("_cat:emotion:positive", emotion) is None
        # The display-normalized spelling is the same node.
        assert composer.compose_follow_up("cat:emotion:positive", emotion) is None

    def test_scaffold_neighbor_is_not_a_gap_target(self):
        from Self_World.Python.frontal_lobe.question_composer import QuestionComposer

        net = ConceptNetwork()
        net.add_concept("emotion", confidence=0.9)
        net.add_concept("_cat:emotion:positive", confidence=0.2)
        # A real gap neighbor, so the composer does produce questions —
        # the scaffold node is a decoy that must never be picked.
        net.add_concept("empathy", confidence=0.1)
        net.add_edge(
            "emotion",
            "_cat:emotion:positive",
            RelationType.RELATED_TO,
            0.9,
        )
        net.add_edge("emotion", "empathy", RelationType.RELATED_TO, 0.9)
        composer = QuestionComposer(net, seed=1)
        # Deterministic: empathy is the only legal gap target.
        q = composer._find_gap_question("emotion")
        assert q is not None and q["target_concept"] == "empathy", (
            f"scaffold node leaked into gap question: {q}"
        )
        emotion = _neutral_emotion()
        for _ in range(10):
            q = composer.compose_follow_up("emotion", emotion)
            if q is not None:
                assert "cat:" not in str(q.get("target_concept", "")), (
                    f"question targeted internal scaffolding: {q}"
                )
                assert "cat:" not in str(q.get("gap_detail", "")), (
                    f"question embedded internal scaffolding: {q}"
                )


class TestZeroWeightDreamNoise:
    """Zero-weight edges are graph placeholders, not spoken associations."""

    def test_zero_weight_neighbor_is_never_spoken(self):
        net = ConceptNetwork()
        net.add_concept("alpha", confidence=0.9)
        net.add_concept("beta", confidence=0.9)
        net.add_concept("gamma", confidence=0.9)
        net.add_edge("alpha", "beta", RelationType.RELATED_TO, 0.8)
        net.add_edge("alpha", "gamma", RelationType.RELATED_TO, 0.0)
        il = _make_inner_life(net, seed=7)

        for _ in range(50):
            name, _display, knowledge = il._neighbor_knowledge(net.get_associations("alpha"))
            assert name == "beta", f"zero-weight neighbor was spoken: {name}"
            assert knowledge and knowledge[0][2] >= 0.05

    def test_zero_weight_edge_is_not_a_weak_insight(self):
        from Self_World.Python.sleep.inner_life import SpontaneousThought

        net = ConceptNetwork()
        net.add_concept("alpha", confidence=0.9)
        net.add_concept("beta", confidence=0.9)
        net.add_edge("alpha", "beta", RelationType.RELATED_TO, 0.0)
        il = _make_inner_life(net)
        thought = SpontaneousThought(
            content="alpha meets beta",
            trigger="dream",
            timestamp=0,
            is_dream=True,
        )
        assert il.detect_insight(thought, net) is None

    def test_dream_seed_pool_skips_recent_topics(self):
        net = ConceptNetwork()
        words = [
            "apple",
            "banana",
            "cherry",
            "grape",
            "lemon",
            "mango",
            "melon",
            "olive",
            "peach",
            "pear",
            "plum",
            "berry",
            "fig",
            "kiwi",
            "lime",
            "nut",
            "date",
            "corn",
            "bean",
            "rice",
        ]
        for word in words:
            net.add_concept(word, confidence=0.9)
        il = _make_inner_life(net, seed=11)
        il._recent_thought_topics.append("apple")

        pool = il._dream_seed_pool()
        assert "apple" not in pool
        assert len(pool) >= 12


def test_inner_life_start_reopens_state_without_worker() -> None:
    """start() opens the metronome-advanced state; it never spawns a thread."""
    il = _make_inner_life()
    il.start()
    try:
        assert il._running
        assert not il._stop_event.is_set()
        assert not hasattr(il, "_thread")
    finally:
        il.stop()
    assert not il._running
    assert il._stop_event.is_set()
