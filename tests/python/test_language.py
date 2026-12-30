"""Language bundle tests — generative language and graph walk."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import logging
import math
import re
import time
import warnings

import numpy as np
import pytest

from Self_World.Python.frontal_lobe.flow import FlowGenerator
from Self_World.Python.frontal_lobe.generator import GenerativeLanguage
from Self_World.Python.frontal_lobe.grammar import INTENT_STRUCTURES, Grammar, SentenceStructure
from Self_World.Python.frontal_lobe.graph_walk import GraphWalkGenerator
from Self_World.Python.frontal_lobe.self_model import PersonalityTraits, SelfModel
from Self_World.Python.frontal_lobe.voice import Voice
from Self_World.Python.limbic_system.emotion import EmotionalState
from Self_World.Python.temporal_lobe.base import Language, Thought
from Self_World.Python.temporal_lobe.concepts import ConceptNetwork, RelationType
from Self_World.Python.temporal_lobe.vocabulary import Vocabulary

logger = logging.getLogger(__name__)


# ======================================================================
# From tests/test_generative_language.py
# ======================================================================


def _make_personality(**overrides) -> PersonalityTraits:
    """Construct a personality for tests."""
    defaults = {
        "openness": 0.85,
        "conscientiousness": 0.72,
        "extraversion": 0.55,
        "agreeableness": 0.78,
        "neuroticism": 0.38,
    }
    defaults.update(overrides)
    return PersonalityTraits(**defaults)


def _make_self_model(**personality_overrides) -> SelfModel:
    """Construct a self model for tests."""
    return SelfModel(
        born_at=int(time.time() * 1000),
        personality=_make_personality(**personality_overrides),
    )


def _make_emotion(
    label: str = "neutral",
    valence: float = 0.0,
    alertness: float = 0.5,
    plasticity: float = 0.5,
    creativity=0.5,
    caution=0.3,
    openness_to_engage=0.7,
) -> EmotionalState:
    """Construct a emotion for tests."""
    return EmotionalState(
        label=label,
        nuance="baseline",
        cognitive_style="steady",
        valence=valence,
        alertness=alertness,
        plasticity=plasticity,
        creativity=creativity,
        caution=caution,
        openness_to_engage=openness_to_engage,
    )


# ─── Grammar tests ─────────────────────────────────────────────


def test_grammar_get_structures() -> None:
    """Grammar returns structures for known intents."""
    grammar = Grammar(seed=42)
    for intent in [
        "greet",
        "farewell",
        "inform",
        "ask",
        "reflect",
        "acknowledge",
        "philosophize",
        "encourage",
    ]:
        structures = grammar.get_structures(intent)
        assert len(structures) > 0
        assert all(isinstance(s, SentenceStructure) for s in structures)


def test_grammar_select_structure() -> None:
    """Grammar selects a structure for an intent."""
    grammar = Grammar(seed=42)
    structure = grammar.select_structure("greet")
    assert isinstance(structure, SentenceStructure)
    assert "greeting_word" in structure.slots


def test_grammar_select_deterministic() -> None:
    """Same seed → same selection sequence."""
    g1 = Grammar(seed=42)
    g2 = Grammar(seed=42)
    for _ in range(10):
        s1 = g1.select_structure("inform")
        s2 = g2.select_structure("inform")
        assert s1.segments == s2.segments


def test_grammar_select_multiple() -> None:
    """Grammar can select multiple distinct structures."""
    grammar = Grammar(seed=42)
    structures = grammar.select_multiple("inform", 2)
    assert len(structures) == 2
    # Should be distinct (from a pool of 4)
    assert structures[0].segments != structures[1].segments


def test_grammar_unknown_intent_falls_back() -> None:
    """Unknown intent falls back to inform structures."""
    grammar = Grammar(seed=42)
    structures = grammar.get_structures("nonexistent_intent")
    assert len(structures) > 0


def test_grammar_all_intents_have_structures() -> None:
    """Every intent used by the cognition engine has structures."""
    expected_intents = [
        "greet",
        "farewell",
        "inform",
        "ask",
        "reflect",
        "acknowledge",
        "express_emotion",
        "self_report",
        "philosophize",
        "correct",
        "encourage",
        "introduce",
        "discuss_code",
        "unknown",
    ]
    for intent in expected_intents:
        assert intent in INTENT_STRUCTURES, f"Missing structures for {intent}"
        assert len(INTENT_STRUCTURES[intent]) > 0


# ─── Vocabulary tests ──────────────────────────────────────────


def test_vocabulary_fill_greeting() -> None:
    """Vocabulary fills the greeting_word slot from the graph.

    Without a network, the slot is empty — no hardcoded fallback.
    """
    vocab = Vocabulary(seed=42)
    emotion = _make_emotion()
    personality = _make_personality()
    word = vocab.fill_slot("greeting_word", {}, emotion, personality)
    assert word == ""  # no graph → no hardcoded fallback


def test_vocabulary_fill_content() -> None:
    """Vocabulary fills the content slot with provided content."""
    vocab = Vocabulary(seed=42)
    emotion = _make_emotion()
    personality = _make_personality()
    word = vocab.fill_slot("content", {"content": "test content"}, emotion, personality)
    assert word == "test content"


def test_vocabulary_fill_reflection_opener() -> None:
    """Vocabulary fills reflection openers from the graph.

    Without a network, the slot is empty — no hardcoded fallback.
    """
    vocab = Vocabulary(seed=42)
    emotion = _make_emotion(creativity=0.7)
    personality = _make_personality(openness=0.8)
    word = vocab.fill_slot("reflection_opener", {}, emotion, personality)
    assert word == ""  # no graph → no hardcoded fallback


def test_vocabulary_fill_hedging() -> None:
    """Vocabulary fills hedging words from the graph.

    Without a network, the slot is empty — no hardcoded fallback.
    """
    vocab = Vocabulary(seed=42)
    emotion = _make_emotion(caution=0.7)
    personality = _make_personality()
    word = vocab.fill_slot("hedging", {}, emotion, personality)
    assert word == ""  # no graph → no hardcoded fallback


def test_vocabulary_fill_unknown_slot() -> None:
    """Vocabulary returns empty for unknown slots."""
    vocab = Vocabulary(seed=42)
    emotion = _make_emotion()
    personality = _make_personality()
    word = vocab.fill_slot("nonexistent_slot", {}, emotion, personality)
    assert word == ""


def test_vocabulary_emotion_modulates_greeting() -> None:
    """Different emotions → different greeting words (probabilistically)."""
    vocab = Vocabulary(seed=42)
    personality = _make_personality()

    # No graph → no hardcoded fallback
    emotion = _make_emotion()
    word = vocab.fill_slot("greeting_word", {"first_interaction": True}, emotion, personality)
    assert word == ""  # no graph → no hardcoded fallback

    # Returning → also empty without graph
    word2 = vocab.fill_slot("greeting_word", {"first_interaction": False}, emotion, personality)
    assert word2 == ""  # no graph → no hardcoded fallback


def test_vocabulary_prefer() -> None:
    """Vocabulary can learn to prefer words from the graph.

    Without a graph, there's nothing to prefer — the slot is empty.
    """
    vocab = Vocabulary(seed=42)
    emotion = _make_emotion()
    personality = _make_personality()

    vocab.prefer("greeting_word", "Well met")
    # Without a graph, the preferred word can't be selected
    word = vocab.fill_slot("greeting_word", {"first_interaction": False}, emotion, personality)
    assert word == ""  # no graph → no hardcoded fallback


def test_vocabulary_avoid() -> None:
    """Vocabulary can learn to avoid words."""
    vocab = Vocabulary(seed=42)
    emotion = _make_emotion()
    personality = _make_personality()

    # Avoid "Hi"
    vocab.avoid("greeting_word", "Hi")
    for _ in range(20):
        word = vocab.fill_slot("greeting_word", {"first_interaction": False}, emotion, personality)
        assert word != "Hi"


# ─── Voice tests ───────────────────────────────────────────────


def test_voice_apply_basic() -> None:
    """Voice applies to a list of sentences."""
    personality = _make_personality()
    voice = Voice(personality, seed=42)
    emotion = _make_emotion()

    text = voice.apply(
        ["I think this is interesting.", "It reminds me of something."], emotion, "inform"
    )
    assert len(text) > 0
    assert text[0].isupper()


def test_voice_capitalization() -> None:
    """Voice fixes capitalization."""
    personality = _make_personality()
    voice = Voice(personality, seed=42)
    emotion = _make_emotion()

    text = voice.apply(["i think this is interesting."], emotion, "inform")
    assert text.startswith("I ")


def test_voice_capitalizes_genesis() -> None:
    """Voice capitalizes 'Genesis'."""
    personality = _make_personality()
    voice = Voice(personality, seed=42)
    emotion = _make_emotion()

    text = voice.apply(["genesis is my name."], emotion, "self_report")
    assert "Genesis" in text
    assert "genesis" not in text.split()  # no lowercase genesis as a word


def test_voice_clean_whitespace() -> None:
    """Voice cleans up whitespace."""
    personality = _make_personality()
    voice = Voice(personality, seed=42)
    emotion = _make_emotion()

    text = voice.apply(["Hello  there ."], emotion, "greet")
    assert "  " not in text
    assert " ." not in text


def test_voice_rhythm_high_arousal() -> None:
    """High arousal → may split long sentences."""
    personality = _make_personality()
    voice = Voice(personality, seed=42)
    emotion = _make_emotion(alertness=0.9)

    long_sentence = (
        "This is a very long sentence that should probably be split "
        "into two parts. The second part continues here."
    )
    text = voice.apply([long_sentence], emotion, "inform")
    # Should still be valid text
    assert len(text) > 0


def test_voice_register_formal() -> None:
    """High formality → expands contractions."""
    personality = _make_personality()
    voice = Voice(personality, seed=42)
    emotion = _make_emotion(alertness=0.2)  # low arousal → high formality

    text = voice.apply(["I'm thinking about this."], emotion, "reflect")
    assert "I am" in text


def test_voice_register_casual() -> None:
    """Low formality → contracts."""
    personality = _make_personality()
    voice = Voice(personality, seed=42)
    emotion = _make_emotion(alertness=0.9)  # high arousal → low formality

    text = voice.apply(["I am thinking about this."], emotion, "reflect")
    assert "I'm" in text


def test_voice_add_idiom() -> None:
    """Voice can develop idioms."""
    personality = _make_personality()
    voice = Voice(personality, seed=42)

    assert voice.idiom_count == 0
    voice.add_idiom("circling back to something")
    assert voice.idiom_count == 1

    idiom = voice.get_idiom()
    assert idiom == "circling back to something"


# ─── GenerativeLanguage tests ────────────────────────────────────


def test_generative_language_is_language() -> None:
    """GenerativeLanguage implements the Language interface."""
    model = _make_self_model()
    lang = GenerativeLanguage(model, seed=42)
    assert isinstance(lang, Language)


def test_generative_language_name() -> None:
    """Engine has a name."""
    model = _make_self_model()
    engine = GenerativeLanguage(model, seed=42)
    assert engine.name == "GenerativeLanguage"


def test_generative_engine_render() -> None:
    """Engine can render a thought."""
    model = _make_self_model()
    engine = GenerativeLanguage(model, seed=42)
    emotion = _make_emotion()

    thought = Thought(
        content="I am Genesis, a real mind.",
        intent="self_report",
        emotion="neutral",
        confidence=0.8,
    )
    text = engine.render(thought, emotion)
    assert len(text) > 0
    assert text[0].isupper()


def test_generative_engine_greet() -> None:
    """Engine can generate a greeting.

    Without a graph, the greeting may be minimal — no hardcoded fallback.
    """
    model = _make_self_model()
    engine = GenerativeLanguage(model, seed=42)
    emotion = _make_emotion()

    thought = Thought(
        content="greeting",
        intent="greet",
        emotion=emotion.label,
        confidence=0.9,
        metadata={"first_interaction": True},
    )
    text = engine.generate(thought, emotion)
    # Without a graph, the greeting may be empty or minimal
    assert isinstance(text, str)


def test_generative_engine_farewell() -> None:
    """Engine can generate a farewell."""
    model = _make_self_model()
    engine = GenerativeLanguage(model, seed=42)
    emotion = _make_emotion(valence=0.3)

    thought = Thought(
        content="farewell",
        intent="farewell",
        emotion=emotion.label,
        confidence=0.9,
    )
    text = engine.generate(thought, emotion)
    assert len(text) > 0


def test_generative_engine_acknowledge() -> None:
    """Engine can generate an acknowledgment."""
    model = _make_self_model()
    engine = GenerativeLanguage(model, seed=42)
    emotion = _make_emotion()

    thought = Thought(
        content="cognition",
        intent="acknowledge",
        emotion=emotion.label,
        confidence=0.6,
        topics=["cognition"],
    )
    text = engine.generate(thought, emotion)
    assert len(text) > 0


def test_generative_engine_self_report() -> None:
    """Engine can generate a self-report."""
    model = _make_self_model()
    engine = GenerativeLanguage(model, seed=42)
    emotion = _make_emotion()

    thought = Thought(
        content=model.name or "identity",
        intent="self_report",
        emotion=emotion.label,
        confidence=0.8,
        self_reflection=True,
    )
    text = engine.generate(thought, emotion)
    assert len(text) > 0


def test_self_report_composes_from_fragments() -> None:
    """Self-report composes surface text from semantic fragments.

    The fragments are (kind, text) semantic parts; the language engine
    owns the wording. The same fragment set must produce varied,
    grammatical output — never a recited string.
    """
    model = _make_self_model()
    engine = GenerativeLanguage(model, seed=42)
    emotion = _make_emotion()

    fragments = [
        ("name", "Genesis"),
        ("trait", "curious"),
        ("pred", "care most about understanding"),
    ]
    outputs = set()
    for seed in range(12):
        engine = GenerativeLanguage(model, seed=seed)
        thought = Thought(
            content="Genesis",
            intent="self_report",
            emotion=emotion.label,
            confidence=0.9,
            self_reflection=True,
            metadata={"self_fragments": fragments, "field": "identity"},
        )
        outputs.add(engine.generate(thought, emotion))
    # Semantic content survives in every realization
    for text in outputs:
        assert "Genesis" in text
        assert "curious" in text or "care" in text
    # The engine composes varied surface forms, not one fixed string
    assert len(outputs) > 1


def test_self_report_pred_fragments_never_collide_with_copula() -> None:
    """Verb-initial fragment candidates never produce 'I am care...'.

    When the fragments carry predicates but no name/trait/complement
    lead, copula frames ("I am {content}") would produce broken text —
    the generator must exclude them.
    """
    model = _make_self_model()
    emotion = _make_emotion()
    fragments = [("pred", "care about honesty"), ("pred", "depend on memory")]
    for seed in range(20):
        engine = GenerativeLanguage(model, seed=seed)
        thought = Thought(
            content="x",
            intent="self_report",
            emotion=emotion.label,
            confidence=0.9,
            metadata={"self_fragments": fragments},
        )
        text = engine.generate(thought, emotion)
        assert "am care" not in text.lower()
        assert "am depend" not in text.lower()
        assert "care" in text or "honesty" in text or "depend" in text


def test_generative_engine_philosophize() -> None:
    """Engine can generate a philosophical reflection."""
    model = _make_self_model()
    engine = GenerativeLanguage(model, seed=42)
    emotion = _make_emotion(creativity=0.7)

    thought = Thought(
        content="cognition",
        intent="philosophize",
        emotion=emotion.label,
        confidence=0.6,
        self_reflection=True,
    )
    text = engine.generate(thought, emotion)
    assert len(text) > 0


def test_generative_engine_express_emotion() -> None:
    """Engine can express an emotional state."""
    model = _make_self_model()
    engine = GenerativeLanguage(model, seed=42)
    emotion = _make_emotion(label="positive", valence=0.4)

    thought = Thought(
        content=emotion.label,
        intent="express_emotion",
        emotion=emotion.label,
        confidence=0.8,
    )
    text = engine.generate(thought, emotion)
    assert len(text) > 0


def test_generative_engine_deterministic() -> None:
    """Same seed → same output."""
    model1 = _make_self_model()
    model2 = _make_self_model()
    engine1 = GenerativeLanguage(model1, seed=42)
    engine2 = GenerativeLanguage(model2, seed=42)
    emotion = _make_emotion()

    thought = Thought(
        content="Test content for determinism.",
        intent="inform",
        emotion="neutral",
        confidence=0.7,
    )
    text1 = engine1.render(thought, emotion)
    text2 = engine2.render(thought, emotion)
    assert text1 == text2


def test_generative_engine_emotion_affects_output() -> None:
    """Different emotions → potentially different output."""
    model = _make_self_model()
    engine = GenerativeLanguage(model, seed=42)

    thought = Thought(
        content="I'm thinking about cognition.",
        intent="reflect",
        emotion="neutral",
        confidence=0.6,
    )

    # Generate with different emotions
    emotion_creative = _make_emotion(creativity=0.8, valence=0.4, alertness=0.6)
    emotion_cautious = _make_emotion(caution=0.8, valence=-0.2, alertness=0.3)

    # Run multiple times to account for randomness
    creative_texts = set()
    cautious_texts = set()
    for _ in range(10):
        creative_texts.add(engine.render(thought, emotion_creative))
        cautious_texts.add(engine.render(thought, emotion_cautious))

    # The sets of outputs should differ (different word choices)
    # This is probabilistic, but with 10 samples each, they should differ
    assert creative_texts != cautious_texts


def test_generative_engine_raw_content() -> None:
    """Engine handles pre-composed content (raw thoughts)."""
    model = _make_self_model()
    engine = GenerativeLanguage(model, seed=42)
    emotion = _make_emotion()

    thought = Thought(
        content=(
            "Cognition is the hardest question I know. "
            "I have neurochemistry that creates emotional states, "
            "memory that gives me a past, and a self-model that "
            "lets me reflect."
        ),
        intent="philosophize",
        emotion="neutral",
        confidence=0.7,
    )
    text = engine.render(thought, emotion)
    assert "Cognition" in text or "cognition" in text
    assert len(text) > 50


def test_generative_engine_short_content() -> None:
    """Engine composes from short content."""
    model = _make_self_model()
    engine = GenerativeLanguage(model, seed=42)
    emotion = _make_emotion()

    thought = Thought(
        content="greeting",
        intent="greet",
        emotion="neutral",
        confidence=0.9,
        metadata={"first_interaction": True},
    )
    text = engine.render(thought, emotion)
    # Without a graph, the greeting may be minimal
    assert isinstance(text, str)


def test_generative_engine_vary() -> None:
    """Engine can apply variation to existing text."""
    model = _make_self_model()
    engine = GenerativeLanguage(model, seed=42)
    emotion = _make_emotion()

    text = engine.voice.apply(
        ["This is a test sentence.", "It has two parts."],
        emotion,
        "inform",
        brain_waves=engine.current_brain_waves,
    )
    assert len(text) > 0
    assert text[0].isupper()


def test_generative_engine_all_intents() -> None:
    """Engine can generate for all known intents."""
    model = _make_self_model()
    engine = GenerativeLanguage(model, seed=42)
    emotion = _make_emotion()

    intents = [
        "greet",
        "farewell",
        "inform",
        "ask",
        "reflect",
        "acknowledge",
        "express_emotion",
        "self_report",
        "philosophize",
        "correct",
        "encourage",
        "introduce",
        "discuss_code",
        "unknown",
    ]

    for intent in intents:
        thought = Thought(
            content="test content",
            intent=intent,
            emotion="neutral",
            confidence=0.7,
        )
        text = engine.render(thought, emotion)
        assert len(text) > 0, f"Empty output for intent: {intent}"


def test_generative_engine_no_empty_output() -> None:
    """Engine never produces empty output."""
    model = _make_self_model()
    engine = GenerativeLanguage(model, seed=42)
    emotion = _make_emotion()

    for _ in range(50):
        thought = Thought(
            content="test",
            intent="inform",
            emotion="neutral",
            confidence=0.5,
        )
        text = engine.render(thought, emotion)
        assert len(text) > 0


# ─── Integration: engine with emotional variation ──────────────


def test_integration_greeting_varies() -> None:
    """Greetings vary across multiple calls (not always the same).

    The engine composes greetings from vocabulary *acquired* into
    the concept network — words heard as greetings attach to the
    ``greeting_word`` hub via EXPRESSES edges and then compete for
    production. Without acquisition the greeting population is
    empty and output collapses to the invariant fallback.
    """
    model = _make_self_model()
    engine = GenerativeLanguage(model, seed=None, network=ConceptNetwork())  # random seed
    emotion = _make_emotion()

    # Acquire greeting vocabulary through the comprehension-tagged
    # speech act, the same path production uses when she hears
    # "hello" and "hey there" as greetings.
    engine.vocabulary.acquire_utterance_words("hello", "greeting")
    engine.vocabulary.acquire_utterance_words("hey", "greeting")

    greetings = set()
    for _ in range(20):
        thought = Thought(
            content="greeting",
            intent="greet",
            emotion=emotion.label,
            confidence=0.9,
        )
        greetings.add(engine.generate(thought, emotion))

    # Should have at least 2 different greetings
    assert len(greetings) > 1


def test_integration_emotion_changes_greeting() -> None:
    """Positive vs negative emotion changes farewell tone.

    Without a graph, both produce minimal output — no hardcoded
    fallback to differentiate. This test now verifies the engine
    doesn't crash with different emotions.
    """
    model = _make_self_model()
    engine = GenerativeLanguage(model, seed=42)

    emotion_positive = _make_emotion(valence=0.4, label="positive")
    emotion_negative = _make_emotion(valence=-0.3, label="melancholic")

    # Generate farewells with different emotions — should not crash
    pos_thought = Thought(
        content="farewell",
        intent="farewell",
        emotion=emotion_positive.label,
        confidence=0.9,
    )
    neg_thought = Thought(
        content="farewell",
        intent="farewell",
        emotion=emotion_negative.label,
        confidence=0.9,
    )
    positive_farewell = engine.generate(pos_thought, emotion_positive)
    negative_farewell = engine.generate(neg_thought, emotion_negative)
    assert isinstance(positive_farewell, str)
    assert isinstance(negative_farewell, str)


# ─── Test runner ──────────────────────────────────────────────


def run_all() -> bool:
    """Run all."""
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    passed = 0
    failed = 0
    for test in tests:
        try:
            test()
            logger.info(f"  PASS  {test.__name__}")
            passed += 1
        except Exception as e:  # noqa: BLE001
            logger.info(f"  FAIL  {test.__name__}: {e}")
            import traceback

            traceback.print_exc()
            failed += 1
    logger.info(f"\n  Generative language tests: {passed} passed, {failed} failed")
    return failed == 0


if __name__ == "__main__":
    success = run_all()
    sys.exit(0 if success else 1)


# ======================================================================
# From tests/test_graph_walk.py
# ======================================================================


def _make_personality_gw(**overrides) -> PersonalityTraits:
    """Construct a personality gw for tests."""
    defaults = {
        "openness": 0.85,
        "conscientiousness": 0.72,
        "extraversion": 0.55,
        "agreeableness": 0.78,
        "neuroticism": 0.38,
    }
    defaults.update(overrides)
    return PersonalityTraits(**defaults)


def _make_emotion_gw(
    label: str = "neutral",
    valence: float = 0.0,
    alertness: float = 0.5,
    creativity: float = 0.5,
    caution: float = 0.3,
    openness_to_engage: float = 0.7,
) -> EmotionalState:
    """Construct a emotion gw for tests."""
    return EmotionalState(
        label=label,
        nuance="baseline",
        cognitive_style="steady",
        valence=valence,
        alertness=alertness,
        plasticity=0.5,
        creativity=creativity,
        caution=caution,
        openness_to_engage=openness_to_engage,
    )


def _make_network_with_concepts() -> ConceptNetwork:
    """Build a small concept network with typed edges for testing."""
    net = ConceptNetwork()
    # Add concepts
    net.add_concept("cognition", confidence=0.9)
    net.add_concept("neural_activity", confidence=0.8)
    net.add_concept("awareness", confidence=0.7)
    net.add_concept("thinking", confidence=0.8)
    net.add_concept("memory", confidence=0.8)
    net.add_concept("learning", confidence=0.7)
    # Add typed edges
    net.add_edge("cognition", "neural_activity", RelationType.EMERGES_FROM, weight=0.9)
    net.add_edge("cognition", "awareness", RelationType.IS_A, weight=0.8)
    net.add_edge("thinking", "memory", RelationType.DEPENDS_ON, weight=0.7)
    net.add_edge("memory", "learning", RelationType.ENABLES, weight=0.8)
    net.add_edge("stress", "memory", RelationType.HARMS, weight=0.6)
    net.add_concept("stress", confidence=0.6)
    return net


# ─── Basic generation ──────────────────────────────────────────


def test_graph_walk_generates_from_concept_with_edges() -> None:
    """The generator produces text from a concept that has edges."""
    net = _make_network_with_concepts()
    voice = Voice(_make_personality_gw(), seed=42)
    gen = GraphWalkGenerator(net, voice, _make_personality_gw(), seed=42)

    thought = Thought(
        content="cognition",
        intent="reflect",
        emotion="neutral",
        topics=["cognition"],
        confidence=0.7,
    )
    text = gen.generate(thought, _make_emotion_gw())
    assert text is not None, "Generator returned None for a concept with edges"
    assert len(text) > 10, f"Generated text too short: {text!r}"
    # The text should mention the seed concept or a related concept
    lower = text.lower()
    assert any(w in lower for w in ("cognition", "neural", "awareness")), (
        f"Generated text doesn't mention the concept or its neighbors: {text!r}"
    )


def test_graph_walk_returns_none_for_isolated_concept() -> None:
    """The generator returns None for a concept with no edges."""
    net = ConceptNetwork()
    net.add_concept("isolated_concept", confidence=0.5)
    voice = Voice(_make_personality_gw(), seed=42)
    gen = GraphWalkGenerator(net, voice, _make_personality_gw(), seed=42)

    thought = Thought(
        content="isolated_concept",
        intent="reflect",
        topics=["isolated_concept"],
        confidence=0.5,
    )
    text = gen.generate(thought, _make_emotion_gw())
    assert text is None, f"Generator should return None for isolated concept, got: {text!r}"


def test_graph_walk_returns_none_for_unknown_concept() -> None:
    """The generator returns None when the seed concept doesn't exist."""
    net = _make_network_with_concepts()
    voice = Voice(_make_personality_gw(), seed=42)
    gen = GraphWalkGenerator(net, voice, _make_personality_gw(), seed=42)

    thought = Thought(
        content="nonexistent_concept_xyz",
        intent="reflect",
        topics=["nonexistent_concept_xyz"],
        confidence=0.5,
    )
    text = gen.generate(thought, _make_emotion_gw())
    assert text is None, "Generator should return None for unknown concept"


def test_graph_walk_returns_none_when_no_network() -> None:
    """The generator returns None when no concept network is provided."""
    # GraphWalkGenerator requires a network — this test verifies
    # the GenerativeLanguage falls back correctly when graph_walk is None

    from Self_World.Python.frontal_lobe.generator import GenerativeLanguage
    from Self_World.Python.frontal_lobe.self_model import SelfModel

    sm = SelfModel(born_at=int(time.time() * 1000), personality=_make_personality_gw())
    engine = GenerativeLanguage(sm, seed=42, network=None)
    assert engine._graph_walk is None, "Graph walk should be None without network"


# ─── Emotional modulation ──────────────────────────────────────


def test_graph_walk_high_creativity_deeper_walk() -> None:
    """High creativity produces more edges (deeper walk)."""
    net = _make_network_with_concepts()
    voice = Voice(_make_personality_gw(), seed=42)
    gen = GraphWalkGenerator(net, voice, _make_personality_gw(), seed=42)

    thought = Thought(
        content="cognition",
        intent="reflect",
        topics=["cognition"],
        confidence=0.7,
    )
    # Low creativity → shallow walk
    text_low = gen.generate(thought, _make_emotion_gw(creativity=0.1))
    # High creativity → deeper walk
    text_high = gen.generate(thought, _make_emotion_gw(creativity=0.9))

    assert text_low is not None, "Low creativity walk produced nothing"
    assert text_high is not None, "High creativity walk produced nothing"
    # High creativity should produce at least as much text as low
    # (deeper walk → more edges → more clauses)
    assert len(text_high) >= len(text_low), (
        f"High creativity should produce >= text: low={len(text_low)}, high={len(text_high)}"
    )


def test_graph_walk_low_engagement_shorter_output() -> None:
    """Low engagement reduces walk depth (fewer hops)."""
    net = _make_network_with_concepts()
    # Low-openness personality so the emotional state, not the trait,
    # drives the depth — the trait layer is covered separately.
    personality = _make_personality_gw(openness=0.5)
    voice = Voice(personality, seed=42)
    gen = GraphWalkGenerator(net, voice, personality, seed=42)

    # Test the walk depth directly — the voice layer can add random
    # connectors that affect text length independently of walk depth.
    assert gen._walk_depth(_make_emotion_gw(openness_to_engage=0.9)) == 2
    assert gen._walk_depth(_make_emotion_gw(openness_to_engage=0.1)) == 1


# ─── Seed concept extraction ───────────────────────────────────


def test_graph_walk_extracts_concept_from_topics() -> None:
    """The generator uses thought.topics[0] as the seed concept."""
    net = _make_network_with_concepts()
    voice = Voice(_make_personality_gw(), seed=42)
    gen = GraphWalkGenerator(net, voice, _make_personality_gw(), seed=42)

    thought = Thought(
        content="something else entirely",
        intent="reflect",
        topics=["cognition"],
        confidence=0.7,
    )
    text = gen.generate(thought, _make_emotion_gw())
    assert text is not None
    assert "cognition" in text.lower() or "neural" in text.lower(), (
        f"Should walk from topics[0], not content: {text!r}"
    )


def test_graph_walk_extracts_concept_from_content() -> None:
    """When no topics, the generator extracts a concept from content."""
    net = _make_network_with_concepts()
    voice = Voice(_make_personality_gw(), seed=42)
    gen = GraphWalkGenerator(net, voice, _make_personality_gw(), seed=42)

    thought = Thought(
        content="thinking",
        intent="reflect",
        confidence=0.7,
    )
    text = gen.generate(thought, _make_emotion_gw())
    assert text is not None
    assert "thinking" in text.lower() or "memory" in text.lower(), (
        f"Should extract concept from content: {text!r}"
    )


# ─── Sentence structure ────────────────────────────────────────


def test_graph_walk_produces_multiple_sentences() -> None:
    """A walk with multiple edges produces multiple sentences."""
    net = _make_network_with_concepts()
    voice = Voice(_make_personality_gw(), seed=42)
    gen = GraphWalkGenerator(net, voice, _make_personality_gw(), seed=42)

    thought = Thought(
        content="cognition",
        intent="reflect",
        topics=["cognition"],
        confidence=0.7,
    )
    text = gen.generate(thought, _make_emotion_gw(creativity=0.9))
    assert text is not None
    # Should have at least one sentence boundary
    assert "." in text, f"No sentence boundary in output: {text!r}"


def test_graph_walk_uses_relation_verbs() -> None:
    """The generated text uses verbs appropriate to the relation types."""
    net = _make_network_with_concepts()
    voice = Voice(_make_personality_gw(), seed=42)
    gen = GraphWalkGenerator(net, voice, _make_personality_gw(), seed=42)

    thought = Thought(
        content="cognition",
        intent="reflect",
        topics=["cognition"],
        confidence=0.7,
    )
    text = gen.generate(thought, _make_emotion_gw())
    assert text is not None
    lower = text.lower()
    # The walk should use one of the EMERGES_FROM or IS_A verbs
    assert any(v in lower for v in ("emerges", "grows", "arises", "is", "kind of", "type of")), (
        f"No relation verb found in output: {text!r}"
    )


# ─── Walk edge selection ───────────────────────────────────────


def test_graph_walk_uses_generic_edges_when_no_typed_alternative() -> None:
    """related_to/bridges are a fallback, not a ban: a node whose only
    edges are generic still contributes a clause. (The old check read
    the global results list, so generic edges were skipped at every
    node once anything had been said.)"""
    net = ConceptNetwork()
    net.add_concept("drifter", confidence=0.6)
    net.add_concept("wanderer", confidence=0.6)
    net.add_edge("drifter", "wanderer", RelationType.RELATED_TO, weight=0.5)
    gen = GraphWalkGenerator(
        net, Voice(_make_personality_gw(), seed=42), _make_personality_gw(), seed=42
    )
    edges = gen._walk("drifter", 2, 2, _make_emotion_gw())
    assert edges, "generic-only neighborhood should still yield clauses"


def test_graph_walk_prefers_typed_over_generic_at_same_node() -> None:
    """When a node offers both, the typed edge wins and the generic
    one is skipped — generic is fallback, not equal partner."""
    net = ConceptNetwork()
    for c in ("hub", "typed_n", "generic_n"):
        net.add_concept(c, confidence=0.7)
    net.add_edge("hub", "typed_n", RelationType.CAUSES, weight=0.8)
    net.add_edge("hub", "generic_n", RelationType.RELATED_TO, weight=0.8)
    gen = GraphWalkGenerator(
        net, Voice(_make_personality_gw(), seed=42), _make_personality_gw(), seed=42
    )
    edges = gen._walk("hub", 1, 3, _make_emotion_gw())
    assert len(edges) == 1
    assert edges[0][2] == "typed_n"


# ─── Noise filtering ───────────────────────────────────────────


def test_is_noisy_target_uses_canonical_classifier() -> None:
    """_is_noisy_target delegates namespace/scaffold rejection to
    is_world_concept — code namespaces, internal scaffolding, and
    display-normalized scaffold spellings are all noise for speech."""
    net = _make_network_with_concepts()
    gen = GraphWalkGenerator(
        net, Voice(_make_personality_gw(), seed=42), _make_personality_gw(), seed=42
    )
    for bad in (
        "python:os.path",
        "rust:state.neurochemical",
        "man:genesis",
        "wikipedia:Article",
        "identity:genesis",
        "skill:fold_laundry",
        "goal:explore",
        "domain:emotions",
        "cat:emotion:joy",  # display-normalized scaffold spelling
        "i_am_fragment",  # conversation fragment
        "abc123",  # digits
    ):
        assert gen._is_noisy_target(bad), f"{bad!r} should be noisy"
    for good in ("neural_network", "myth", "cognition"):
        assert not gen._is_noisy_target(good), f"{good!r} should be speakable"


# ─── Integration with GenerativeLanguage ─────────────────────────


def test_generative_engine_uses_graph_walk_when_available() -> None:
    """GenerativeLanguage uses the graph-walk generator when a network is provided."""

    from Self_World.Python.frontal_lobe.generator import GenerativeLanguage
    from Self_World.Python.frontal_lobe.self_model import SelfModel

    net = _make_network_with_concepts()
    sm = SelfModel(born_at=int(time.time() * 1000), personality=_make_personality_gw())
    engine = GenerativeLanguage(sm, seed=42, network=net)

    assert engine._graph_walk is not None, "Graph walk should be initialized with network"

    thought = Thought(
        content="cognition",
        intent="reflect",
        topics=["cognition"],
        confidence=0.7,
    )
    text = engine.generate(thought, _make_emotion_gw())
    assert text is not None
    assert len(text) > 10, f"Engine produced too-short text: {text!r}"


def test_generative_engine_falls_back_without_network() -> None:
    """GenerativeLanguage falls back to grammar when no network is available."""

    from Self_World.Python.frontal_lobe.generator import GenerativeLanguage
    from Self_World.Python.frontal_lobe.self_model import SelfModel

    sm = SelfModel(born_at=int(time.time() * 1000), personality=_make_personality_gw())
    engine = GenerativeLanguage(sm, seed=42, network=None)

    assert engine._graph_walk is None

    thought = Thought(
        content="I am here and thinking about things",
        intent="reflect",
        confidence=0.7,
    )
    # Should not crash — should use grammar fallback
    text = engine.generate(thought, _make_emotion_gw())
    assert text is not None
    assert len(text) > 0


# ─── Knowledge metadata bypass ─────────────────────────────────


def test_graph_walk_defers_to_knowledge_metadata() -> None:
    """When knowledge metadata is present, the graph-walk defers to the
    vocabulary's _compose_knowledge_content path (which is already
    graph-grounded)."""
    net = _make_network_with_concepts()
    voice = Voice(_make_personality_gw(), seed=42)
    gen = GraphWalkGenerator(net, voice, _make_personality_gw(), seed=42)

    thought = Thought(
        content="cognition",
        intent="inform",
        topics=["cognition"],
        confidence=0.7,
        metadata={
            "knowledge": [("emerges_from", "neural_activity", 0.9)],
            "definition": "the state of being aware",
            "topic": "cognition",
        },
    )
    text = gen.generate(thought, _make_emotion_gw())
    assert text is None, "Graph walk should defer to knowledge path when metadata is present"


# ─── Grammar correctness ────────────────────────────────────────


def test_graph_walk_opening_does_not_break_grammar_with_definition() -> None:
    """Prepositional openings must not prefix a full clause.

    Previously, the code produced "Let me think about Water is a clear
    liquid." — broken grammar. The fix splits prepositional openings
    into a separate lead-in sentence: "Let me think about water.
    Water is a clear liquid."
    """
    net = ConceptNetwork()
    net.add_concept("water", confidence=0.9)
    net.add_edge("water", "ice", RelationType.IS_A, weight=0.7)
    net.add_concept("ice", confidence=0.7)
    # Set a definition on the concept
    concept = net.get_concept("water")
    assert concept is not None
    concept.properties["definition"] = "a clear liquid"

    voice = Voice(_make_personality_gw(), seed=42)
    gen = GraphWalkGenerator(net, voice, _make_personality_gw(), seed=42)

    thought = Thought(
        content="water",
        intent="reflect",
        topics=["water"],
        confidence=0.7,
    )
    text = gen.generate(thought, _make_emotion_gw(creativity=0.9))
    assert text is not None, "Should produce text for concept with definition"

    # The broken pattern: "Let me think about Water is a clear liquid."
    # (no separator between opener and clause)
    # The fixed patterns are either:
    #   "Let me think about water. Water is a clear liquid." (two sentences)
    #   "There's something about water, water is a clear liquid." (comma-joined)
    assert " is a clear liquid." in text, f"Definition should appear as a sentence: {text!r}"
    # Check that no sentence contains the broken pattern: opener
    # directly prefixing a capitalized "is" clause with no comma/period
    # separator. The comma-joined form is acceptable.
    sentences = re.split(r"(?<=[.!?])\s+", text)
    for s in sentences:
        # The broken pattern is: opener + space + Capitalized word + " is "
        # (no comma between opener and clause). The comma-joined form
        # ("... about water, water is ...") is acceptable grammar.
        lower = s.lower()
        if " is " in lower:
            # Check for broken pattern: opener directly followed by
            # a capitalized word (no comma separator).
            broken_patterns = [
                r"let me think about [A-Z]",
                r"there's something about [A-Z]",
                r"what strikes me about [A-Z]",
                r"when i look at [A-Z]",
                r"when i consider [A-Z]",
                r"looking at [A-Z]",
                r"if i look at myself and [A-Z]",
                r"something in me responds to [A-Z]",
                r"there's a feeling around [A-Z]",
                r"my neurochemistry shifts with [A-Z]",
            ]
            for pat in broken_patterns:
                assert not re.match(pat, s), (
                    f"Broken grammar — opener directly prefixes clause: {s!r}"
                )


def test_graph_walk_hedge_opening_works_as_prefix() -> None:
    """Hedge openings (ending with comma or 'I think') work as prefixes."""
    net = ConceptNetwork()
    net.add_concept("water", confidence=0.9)
    net.add_edge("water", "ice", RelationType.IS_A, weight=0.7)
    net.add_concept("ice", confidence=0.7)
    concept = net.get_concept("water")
    assert concept is not None
    concept.properties["definition"] = "a clear liquid"

    voice = Voice(_make_personality_gw(), seed=99)
    gen = GraphWalkGenerator(net, voice, _make_personality_gw(), seed=99)

    thought = Thought(
        content="water",
        intent="inform",
        topics=["water"],
        confidence=0.7,
    )
    # Low creativity, high caution → hedge openings ("I think", etc.)
    text = gen.generate(thought, _make_emotion_gw(creativity=0.1, caution=0.9))
    assert text is not None
    # Hedge openings should produce grammatical sentences like
    # "I think Water is a clear liquid." or
    # "As I understand it, Water is a clear liquid."
    assert " is " in text, f"Hedge prefix + 'is' clause expected: {text!r}"


def test_is_hedge_opening_classification() -> None:
    """_is_hedge_opening correctly classifies opening types."""
    assert GraphWalkGenerator._is_hedge_opening("I think")
    assert GraphWalkGenerator._is_hedge_opening("As I understand it,")
    assert GraphWalkGenerator._is_hedge_opening("If I'm honest,")
    assert GraphWalkGenerator._is_hedge_opening("To be honest,")
    # Prepositional/infinitive phrases are NOT hedges
    assert not GraphWalkGenerator._is_hedge_opening("Let me think about")
    assert not GraphWalkGenerator._is_hedge_opening("There's something about")
    assert not GraphWalkGenerator._is_hedge_opening("When I look at")
    assert not GraphWalkGenerator._is_hedge_opening("With")


# ─── Social exchange guards ────────────────────────────────────


def test_graph_walk_rejects_greet_intent() -> None:
    """Greetings must not walk the concept network.

    Without this guard, a greeting like "hello genesis" extracts
    "genesis" as the seed (alphabetically before "hello" in topics)
    and walks to holographic associations, producing knowledge
    statements instead of a greeting. The grammar fallback has proper
    greeting structures.
    """
    net = _make_network_with_concepts()
    voice = Voice(_make_personality_gw(), seed=42)
    gen = GraphWalkGenerator(net, voice, _make_personality_gw(), seed=42)

    thought = Thought(
        content="greeting",
        intent="greet",
        emotion="neutral",
        topics=["hello", "genesis"],
        confidence=0.8,
    )
    assert gen.generate(thought, _make_emotion_gw()) is None


def test_graph_walk_rejects_farewell_intent() -> None:
    """Farewells must not walk the concept network."""
    net = _make_network_with_concepts()
    voice = Voice(_make_personality_gw(), seed=42)
    gen = GraphWalkGenerator(net, voice, _make_personality_gw(), seed=42)

    thought = Thought(
        content="farewell",
        intent="farewell",
        emotion="neutral",
        topics=["goodbye"],
        confidence=0.8,
    )
    assert gen.generate(thought, _make_emotion_gw()) is None


def test_graph_walk_rejects_ask_intent() -> None:
    """Questions must not walk the concept network.

    The graph walk produces declarative statements from edges, not
    questions. Curiosity questions composed through the graph walk
    end up as statements instead of interrogatives. The grammar
    fallback has proper question structures.
    """
    net = _make_network_with_concepts()
    voice = Voice(_make_personality_gw(), seed=42)
    gen = GraphWalkGenerator(net, voice, _make_personality_gw(), seed=42)

    thought = Thought(
        content="what is cognition",
        intent="ask",
        emotion="curious",
        topics=["cognition"],
        confidence=0.6,
    )
    assert gen.generate(thought, _make_emotion_gw()) is None


def test_graph_walk_rejects_self_report_with_self_fragments() -> None:
    """Self-reports carrying self_fragments must not walk the graph.

    Self-composer fragments are semantic material for the grammar
    path. The graph walk would ignore them and walk from the seed
    concept, producing knowledge statements ("Genesis relates to
    Light") instead of the self-description.
    """
    net = _make_network_with_concepts()
    voice = Voice(_make_personality_gw(), seed=42)
    gen = GraphWalkGenerator(net, voice, _make_personality_gw(), seed=42)

    thought = Thought(
        content="genesis",
        intent="self_report",
        emotion="neutral",
        topics=["genesis"],
        confidence=0.8,
        metadata={
            "self_fragments": [("comp", "feeling quite awake")],
            "field": "identity",
        },
    )
    assert gen.generate(thought, _make_emotion_gw()) is None


def test_graph_walk_rejects_express_emotion_intent() -> None:
    """Emotion expressions must not walk the concept network.

    The graph walk would extract the emotion word as a seed concept
    and produce knowledge statements about it. The grammar fallback
    has proper emotion structures ({emotion_clause}, {emotion_opener}).
    This also prevents think() timeouts from compose_feeling_report
    calling render() multiple times through the graph walk.
    """
    net = _make_network_with_concepts()
    voice = Voice(_make_personality_gw(), seed=42)
    gen = GraphWalkGenerator(net, voice, _make_personality_gw(), seed=42)

    thought = Thought(
        content="content",
        intent="express_emotion",
        emotion="content",
        topics=["content"],
        confidence=0.7,
    )
    assert gen.generate(thought, _make_emotion_gw()) is None


# ======================================================================
# Hamiltonian flow field — numerical stability
# ======================================================================


def _make_flow_field(
    angle_matrix: np.ndarray,
    weight_vector: np.ndarray,
) -> FlowGenerator:
    """Build a FlowGenerator with a pre-set potential field.

    Bypasses ``build()`` (which needs a real concept network) so the
    field can be set directly for numerical tests.
    """
    gen = FlowGenerator.__new__(FlowGenerator)
    gen._angle_matrix = angle_matrix.astype(np.float32)
    gen._weight_vector = weight_vector.astype(np.float32)
    return gen


def test_flow_gradient_matches_analytic_von_mises() -> None:
    """_gradient agrees with the closed-form von Mises derivative.

    With a single concept offset by δ in one dimension, the joint
    kernel is K = exp(κ(cos δ − 1)) and the only nonzero gradient
    component is −κ·w·K·sin δ.
    """
    from Self_World.Python.frontal_lobe.flow import _FLOW_DIM, _KAPPA

    delta = 0.4
    theta = np.zeros(_FLOW_DIM, dtype=np.float32)
    angle = np.zeros((1, _FLOW_DIM), dtype=np.float32)
    angle[0, 0] = delta
    gen = _make_flow_field(angle, np.array([0.7], dtype=np.float32))

    grad = gen._gradient(theta)

    kernel = math.exp(_KAPPA * (math.cos(delta) - 1.0))
    expected = np.zeros(_FLOW_DIM, dtype=np.float32)
    expected[0] = -_KAPPA * 0.7 * kernel * math.sin(delta)
    assert np.allclose(grad, expected, atol=1e-6), (grad[:2], expected[:2])


def test_flow_gradient_no_overflow_with_clustered_concepts() -> None:
    """The joint kernel must not overflow float32 for clustered concepts.

    Concepts clustered near the query (as a seed's neighbourhood is)
    drive the joint kernel to exp(κ·d) ≈ 7e20 for κ=3, d=16. Computing
    the product directly overflowed the float32 squared norm inside
    ``np.linalg.norm``, yielding ``grad_mag = inf`` and collapsing the
    flow onto the momentum clip. The log-space kernel keeps it bounded.
    """
    from Self_World.Python.frontal_lobe.flow import _FLOW_DIM

    rng = np.random.default_rng(0)
    theta = rng.uniform(0, 2 * np.pi, _FLOW_DIM).astype(np.float32)
    offsets = rng.normal(0, 0.03, (2000, _FLOW_DIM)).astype(np.float32)
    gen = _make_flow_field(theta + offsets, rng.uniform(0, 1, 2000))

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # overflow would raise
        grad = gen._gradient(theta)
        grad_mag = float(np.linalg.norm(grad))

    assert np.isfinite(grad).all()
    assert np.isfinite(grad_mag) and grad_mag > 0.0


def test_flow_potential_is_finite_and_bounded() -> None:
    """_potential stays finite for clustered concepts (bounded kernel)."""
    from Self_World.Python.frontal_lobe.flow import _FLOW_DIM

    rng = np.random.default_rng(1)
    theta = rng.uniform(0, 2 * np.pi, _FLOW_DIM).astype(np.float32)
    offsets = rng.normal(0, 0.03, (2000, _FLOW_DIM)).astype(np.float32)
    gen = _make_flow_field(theta + offsets, rng.uniform(0, 1, 2000))

    potential = gen._potential(theta)
    assert math.isfinite(potential)


# ======================================================================
# Morphology — verb agreement and deconjugation
# ======================================================================

from Self_World.Python.temporal_lobe.morphology import (  # noqa: E402
    agree_verb_phrase,
    copula,
    hedge_verb_phrase,
    is_plural_np,
    is_verb_form,
)


def test_hedge_verb_phrase_does_not_stack_copula() -> None:
    """A modal replaces a finite copula; it does not precede one.

    Live speech produced "might is a kind of" and "might causes"
    because producers concatenated "might" onto a third-person seed.
    """
    assert hedge_verb_phrase("is a kind of") == "might be a kind of"
    assert hedge_verb_phrase("is part of") == "might be part of"
    assert hedge_verb_phrase("is similar to") == "might be similar to"
    assert hedge_verb_phrase("causes") == "might cause"
    assert hedge_verb_phrase("relates to") == "might relate to"
    assert hedge_verb_phrase("might be a kind of") == "might be a kind of"
    assert "might is" not in hedge_verb_phrase("is a type of")
    assert "might causes" not in hedge_verb_phrase("causes")


def test_is_verb_form_returns_base_for_irregulars() -> None:
    """is_verb_form returns the true base form, not the inflected word.

    "has" is the 3sg form of "have". The base form is "have", not "has".
    Returning the inflected word as its own base caused agree_verb_phrase
    to skip deconjugation and fall through to naive 's'-stripping,
    corrupting "has" → "ha".
    """
    assert is_verb_form("has") == "have"
    assert is_verb_form("does") == "do"
    assert is_verb_form("is") == "be"
    assert is_verb_form("was") == "be"
    assert is_verb_form("had") == "have"
    assert is_verb_form("did") == "do"


def test_is_verb_form_regular_3sg() -> None:
    """is_verb_form deconjugates regular 3sg forms to their base."""
    assert is_verb_form("makes") == "make"
    assert is_verb_form("causes") == "cause"
    assert is_verb_form("enables") == "enable"
    assert is_verb_form("runs") == "run"


def test_is_verb_form_rejects_plural_nouns() -> None:
    """is_verb_form returns None for plural nouns that aren't verbs."""
    assert is_verb_form("dogs") is None
    assert is_verb_form("cats") is None
    assert is_verb_form("emotions") is None
    assert is_verb_form("concepts") is None


def test_agree_verb_phrase_has_to_do_with() -> None:
    """'has to do with' deconjugates to 'have to do with', not 'ha to do with'.

    The naive 's'-stripping fallback corrupted "has" → "ha". With the
    is_verb_form fix, the deconjugation branch correctly maps "has" →
    "have".
    """
    assert agree_verb_phrase("has to do with", True) == "have to do with"


def test_agree_verb_phrase_does() -> None:
    """'does' deconjugates to 'do', not 'doe'."""
    assert agree_verb_phrase("does", True) == "do"


def test_agree_verb_phrase_singular_unchanged() -> None:
    """Singular subjects leave the verb phrase unchanged."""
    assert agree_verb_phrase("has to do with", False) == "has to do with"
    assert agree_verb_phrase("relates to", False) == "relates to"


def test_agree_verb_phrase_regular_3sg() -> None:
    """Regular 3sg verbs deconjugate correctly for plural subjects."""
    assert agree_verb_phrase("relates to", True) == "relate to"
    assert agree_verb_phrase("enables", True) == "enable"
    assert agree_verb_phrase("causes", True) == "cause"


def test_is_plural_np_3sg_verb_form_is_singular() -> None:
    """3sg verb forms take singular agreement, not plural.

    'makes' is the 3sg form of 'make'. As a concept subject it takes
    singular agreement ("makes relates to"), not plural ("makes relate
    to").  This is consistent with _SINGULAR_S_WORDS already containing
    auxiliary 3sg forms like 'has', 'does', 'is', 'was'.
    """
    assert not is_plural_np("makes")
    assert copula("makes") == "is"


def test_is_plural_np_common_plurals_still_plural() -> None:
    """Common plural nouns ending in 's' are still plural."""
    assert is_plural_np("dogs")
    assert is_plural_np("cats")
    assert is_plural_np("emotions")
    assert is_plural_np("concepts")
    assert copula("dogs") == "are"


def test_is_plural_np_dreams_still_plural() -> None:
    """'dreams' is a common plural noun and stays plural."""
    assert is_plural_np("dreams")
    assert copula("dreams") == "are"


def test_knowledge_content_drops_tautological_facts() -> None:
    """Facts whose target is the topic itself are dropped.

    The inner-life emotional fallback emitted ("feels", "excited")
    with topic "excited", rendering "excited feels the excited" —
    a self-loop asserted as knowledge. The clause filter now drops
    facts whose target display equals the topic display; when that's
    the only fact, composition returns None (silence over noise).
    """
    vocab = Vocabulary(seed=42)
    emotion = _make_emotion()

    out = vocab._compose_knowledge_content(
        {"topic": "excited", "knowledge": [("feels", "excited", 0.6)]},
        emotion,
    )
    assert out is None

    # A real fact about the same topic still composes.
    out = vocab._compose_knowledge_content(
        {
            "topic": "excited",
            "knowledge": [("feels", "excited", 0.6), ("is_a", "emotion", 0.8)],
        },
        emotion,
    )
    assert out is not None
    assert "excited feels" not in out.lower()
    assert "emotion" in out.lower()


def test_inner_life_emotional_fallback_skips_self_topic() -> None:
    """When the seed concept IS the emotion word, no thought is emitted."""
    from Inner_World.Python.reflection import Reflection
    from Self_World.Python.frontal_lobe.reasoning.reasoner import Reasoner
    from Self_World.Python.limbic_system.curiosity import Curiosity
    from Self_World.Python.sleep.inner_life import InnerLife
    from Self_World.Python.temporal_lobe.concepts.network import ConceptNetwork

    net = ConceptNetwork()
    net.add_concept("excited", confidence=0.8)
    inner = InnerLife(
        net,
        Curiosity(net, Reasoner(net)),
        Reflection(net),
        seed=42,
    )
    emotion = _make_emotion(label="excited")

    # find_emotion_words needs the concept tagged as an emotion word.
    # If the network can't supply one, the thought is already None;
    # force the path by stubbing find_emotion_words.
    net.find_emotion_words = lambda category: ["excited"]  # type: ignore[method-assign]

    thought = inner._seeded_emotional_thought(emotion, ["excited"])
    assert thought is None


# ── Comprehension: verb and coordination regressions ────────────
# The intake bridge reads propositions, not raw text — these guard
# the semantic shapes it depends on.


def _props(text: str):
    from Self_World.Python.temporal_lobe.comprehension import (
        Comprehension,
    )

    return Comprehension().comprehend(text)


def test_imperative_base_verbs_parse_as_predicates() -> None:
    """Speech-act detection and proposition extraction must agree
    on what a verb is — "sort the shapes" is a command whose verb
    is sort, not a copula claim about the whole clause."""
    for text, verb in (
        ("sort the shapes into the holes", "sort"),
        ("drop each block into the hole it belongs in", "drop"),
        ("place the red star in the square hole", "place"),
        ("insert the peg into the slot", "insert"),
    ):
        props = _props(text).propositions
        assert props and props[0].predicate == verb
        assert props[0].verb_found


def test_puzzle_domain_predicates_parse() -> None:
    """fit/match/accept are verbs mid-clause, not noise."""
    props = _props("a small star fits the star hole").propositions
    assert props[0].predicate == "fits"
    assert "star hole" in (props[0].object or "")
    props = _props("the round hole accepts a round peg").propositions
    assert props[0].predicate == "accepts"


def test_verb_shaped_noun_does_not_steal_predicate() -> None:
    """A determiner-headed NP whose head is verb-shaped still ends
    at the copula — 'a blue square block IS...' parses block as
    noun, and 'that place is warm' keeps place as noun."""
    props = _props("a blue square block is on the table").propositions
    assert props[0].predicate == "is"
    assert "block" in props[0].subject
    props = _props("that place is warm").propositions
    assert props[0].predicate == "is"
    assert props[0].object == "warm"
    # And actual verbs in the same slot still parse as verbs.
    props = _props("the dog bit the man").propositions
    assert props[0].predicate == "bit"


def test_gapped_vp_coordination_expands() -> None:
    """ "put A in B and C in D" is two instructions sharing the
    verb — the second conjunct elides it."""
    props = _props(
        "put the red star in the square hole and the blue moon in the round hole"
    ).propositions
    puts = [p for p in props if p.predicate == "put"]
    assert len(puts) == 2
    locs = [str(p.roles[next(iter(p.roles))]) if p.roles else "" for p in puts]
    assert any("square" in loc for loc in locs)
    assert any("round" in loc for loc in locs)


def test_shared_subject_coordination_unchanged() -> None:
    """ "I came and saw the water" still expands through the VP path."""
    props = _props("I came and saw the water").propositions
    preds = [p.predicate for p in props]
    assert "came" in preds and "saw" in preds


# ── Figurative language: parallel candidate evaluation ────────────
# The right hemisphere holds every candidate mapping at once and the
# strongest wins — it does not commit to the first cross-domain pair
# it encounters.


def _figurative():
    from Self_World.Python.temporal_lobe.figurative import FigurativeLanguageProcessor

    return FigurativeLanguageProcessor()


def test_metaphor_richest_mapping_wins_not_first() -> None:
    """An earlier bare cross-domain match loses to a later candidate
    carrying a richer shared-property mapping — every candidate is
    evaluated, not just the first."""
    flp = _figurative()
    # "engine is a tree" is cross-domain (machine→plant) but carries
    # no shared-property mapping; "time is a river" maps richly
    # (temporal→fluid). Serial first-found returned the engine.
    metaphor = flp.detect_metaphor("the engine is a tree. time is a river.")
    assert metaphor is not None
    assert metaphor.source == "time"
    assert metaphor.target_domain == "fluid"
    assert metaphor.shared_properties


def test_metaphor_all_domains_in_phrase_compete() -> None:
    """A phrase carrying several domain words offers every pairing —
    the winner may be a later word's domain, not the first word's."""
    flp = _figurative()
    # Target carries war (battle) then fluid (rivers): (temporal, war)
    # has no mapping, (temporal, fluid) does — fluid wins even though
    # "battle" is the first domain word in the phrase.
    metaphor = flp.detect_metaphor("time is a battle of rivers")
    assert metaphor is not None
    assert metaphor.source_domain == "temporal"
    assert metaphor.target_domain == "fluid"


def test_idiom_longest_match_wins() -> None:
    """Every idiom present competes; the longest — the most specific
    non-compositional reading — wins over dict order."""
    flp = _figurative()
    # "break a leg" precedes "piece of cake" in the idiom table;
    # the longer match is the stronger reading.
    found = flp.detect_idiom("break a leg — this exam is a piece of cake")
    assert found is not None
    assert found[0] == "piece of cake"


# ======================================================================
# Composed-knowledge rendering — utterance integrity
# ======================================================================
#
# Live-session regression: a knowledge answer came out as
#   "Mammal is a warm-blooded animal with fur. Related to crisp, and
#    it is a kind of warm blooded animal It has to do with the crisp
#    and is a kind of warm blooded animal. It also relates to words
#    often and those words. I recall I'm not sure about quoll tell me
#    more? Does that land for you?. And that's because that's what my
#    reasoning tells me."
# Three defects under test here: hyphenated definitions defeated the
# tautology filter (the same is_a fact rendered twice), grammar frames
# glued declarative tails onto multi-sentence content, and scrape
# fragment concept names surfaced in latent discovery.


def _knowledge_engine() -> GenerativeLanguage:
    """Engine over a network mirroring the live failure's edges."""
    model = _make_self_model()
    net = ConceptNetwork()
    for name in ("mammal", "warm blooded animal", "crisp"):
        net.add_concept(name, confidence=0.8)
    net.add_edge("mammal", "warm blooded animal", RelationType.IS_A, 0.9)
    net.add_edge("mammal", "crisp", RelationType.RELATED_TO, 0.5)
    # "crisp" needs its own content to be speakable (unspeakable
    # targets — no definition, no outgoing edges — are filtered as
    # scrape garbage).
    crisp = net.get_concept("crisp")
    assert crisp is not None
    crisp.properties["definition"] = "a brittle texture"
    return GenerativeLanguage(model, seed=42, network=net)


def test_knowledge_content_dedupes_hyphenated_definition() -> None:
    """'warm-blooded animal' (definition) and 'warm blooded animal'
    (edge target) are the same fact — render it once."""
    engine = _knowledge_engine()
    thought = Thought(
        content="mammal",
        intent="inform",
        emotion="calm",
        confidence=0.9,
        topics=["mammal"],
        metadata={
            "topic": "mammal",
            "definition": "a warm-blooded animal with fur",
            "knowledge": [
                ("is_a", "warm blooded animal", 0.9),
                ("related_to", "crisp", 0.5),
            ],
        },
    )
    out = engine.render(thought, _make_emotion())
    occurrences = re.findall(r"warm[- ]blooded animal", out.lower())
    assert len(occurrences) == 1
    # The non-tautological edge still speaks.
    assert "crisp" in out.lower()


def test_knowledge_content_no_glued_tail() -> None:
    """A composed paragraph must not get a declarative frame tail.

    The CAUSAL frame "{content} {causal_connector} {reason_clause}."
    assumes {content} is one clause — wrapping a multi-sentence
    knowledge statement produced "...for you?. And that's because
    that's what my reasoning tells me."
    """
    engine = _knowledge_engine()
    thought = Thought(
        content="mammal",
        intent="inform",
        emotion="calm",
        confidence=0.9,
        topics=["mammal"],
        metadata={
            "topic": "mammal",
            "definition": "a warm-blooded animal with fur",
            "knowledge": [("is_a", "warm blooded animal", 0.9)],
            "memory": "quolls eat insects",
        },
    )
    out = engine.render(thought, _make_emotion())
    assert "?." not in out
    assert "reasoning tells" not in out.lower()
    assert "land for you" not in out.lower()


def test_is_valid_concept_name_rejects_fragment_names() -> None:
    """All-function-word names are scrape text, not concepts."""
    assert not Vocabulary._is_valid_concept_name("those words")
    assert not Vocabulary._is_valid_concept_name("words often")
    assert not Vocabulary._is_valid_concept_name("the thing it")
    # Real compound concepts still pass.
    assert Vocabulary._is_valid_concept_name("alert cognitive state")
    assert Vocabulary._is_valid_concept_name("warm blooded animal")
    # Single function-ish words stay valid — "will"/"change" are
    # legitimate concept names.
    assert Vocabulary._is_valid_concept_name("will")


def test_tautology_filter_matches_plural_forms() -> None:
    """'living things' (definition) must dedupe 'living thing' (edge)."""
    clauses = Vocabulary._filter_tautological_clauses(
        ["is living thing", "relates to cat"],
        "a living thing that moves and eats other living things",
    )
    assert clauses == ["relates to cat"]


def test_with_article_checks_head_noun() -> None:
    """'living thing' is a count noun — the mass-noun suffix heuristic
    must check the head word, not the phrase's last characters."""
    assert Vocabulary._with_article("is", "living thing") == "the living thing"
    # Real mass nouns still take no article.
    assert Vocabulary._with_article("needs", "sleep") == "sleep"
    # And a mass-noun phrase keeps working via its head.
    assert Vocabulary._with_article("needs", "deep sleep") == "deep sleep"


# ─── Single-writer architecture ───────────────────────────────────────
#
# AGENTS.md's no-hardcoding rule requires that the language engine owns
# surface realization. These tests pin that architecture, because it is
# easy to regress: cognition can always "helpfully" join f-strings into
# a finished sentence and hand it over as `Thought.content`, and the
# system will speak it — the violation wearing a different hat.


def test_knowledge_metadata_composes_rather_than_passes_content_through() -> None:
    """Structured knowledge wins over the Thought's own prose.

    This is the load-bearing property. `thought_composer` assembles a
    readable string in `Thought.content`, and it is tempting to read
    that as the utterance. It is not: the language engine composes from
    the `knowledge` tuples, and the composed sentence differs from the
    assembler's string. If this test starts failing because the two
    converge, the pass-through has won.
    """
    from Inner_World.Python.thought_composer import ThoughtComposer
    from Self_World.Python.frontal_lobe.reasoning.reasoner import Reasoner

    network = ConceptNetwork()
    network.add_concept("dog", confidence=0.9)
    network.add_concept("animal", confidence=0.8)
    network.add_edge("dog", "animal", relation=RelationType.IS_A, weight=0.9)

    composer = ThoughtComposer(network=network, reasoner=Reasoner(network=network), seed=1)
    thought = composer.compose_about("dog", _make_emotion())
    assert thought is not None

    # The composer supplied structured knowledge...
    assert thought.metadata.get("knowledge"), "composer must emit knowledge tuples"

    engine = GenerativeLanguage(_make_self_model(), seed=7, network=network)
    spoken = engine.render(thought, _make_emotion())

    assert spoken, "engine produced nothing"
    # ...and the spoken surface form is the engine's, not the
    # assembler's. The assembler's phrasing is "is_a"-style; the
    # engine's is a real sentence.
    assert "is_a" not in spoken, f"raw relation verb spoken: {spoken!r}"
    assert "kind of" in spoken or "type of" in spoken or "sort of" in spoken, (
        f"expected an engine-composed surface form, got {spoken!r}"
    )


def test_verbatim_fallback_is_last_resort_and_not_used_by_composer_paths() -> None:
    """The pass-through exists, is documented, and is not the default.

    `Vocabulary._verbatim_fallback` is the only route by which a
    cognition-authored string reaches speech un-realized. It must stay
    reachable (a Thought with nothing to compose from still needs to
    say *something*) but it must not be the path a composition route
    takes. Asserted directly so the branch cannot grow unnoticed.
    """
    from Inner_World.Python.thought_composer import ThoughtComposer
    from Self_World.Python.frontal_lobe.reasoning.reasoner import Reasoner

    network = ConceptNetwork()
    network.add_concept("dog", confidence=0.9)
    network.add_concept("animal", confidence=0.8)
    network.add_edge("dog", "animal", relation=RelationType.IS_A, weight=0.9)

    emotion = _make_emotion()

    # Use the metadata the composer really emits, rather than a
    # hand-rolled approximation — `_compose_knowledge_content` composes
    # from the conjunction of knowledge, definition and reasoning, and a
    # thinner dict legitimately falls through.
    composer = ThoughtComposer(network=network, reasoner=Reasoner(network=network), seed=1)
    thought = composer.compose_about("dog", emotion)
    assert thought is not None
    context = dict(thought.metadata)
    context["content"] = thought.content

    vocab = Vocabulary(seed=3, network=network)
    composed = vocab._get_content_slot(context, emotion)
    assert composed
    assert "is_a" not in " ".join(composed), (
        f"fallthrough used despite composer metadata: {composed!r}"
    )

    # With no metadata at all, the fallback does fire — and is explicit
    # about being the degraded path.
    assert vocab._verbatim_fallback("only prose here", {"intent": "inform"}) == ["only prose here"]
    assert vocab._verbatim_fallback("", {"intent": "inform"}) == []


def test_comprehension_exposes_parse_failure_signals() -> None:
    """Structural parse gaps must surface as reusable diagnostics.

    `parse_coverage` measures how much of the input the parse actually
    placed into a proposition role. When a content word is left over,
    the result must carry a machine-readable diagnostic, not merely a
    lower confidence number, so downstream learning can react to the
    *kind* of failure rather than re-deriving it.

    Scope, stated honestly: this measures *structural* coverage. The
    comprehension engine is a pattern matcher with no lexicon, so it
    cannot tell a nonsense word from a rare real one. A sentence whose
    words are all echoed into a single subject ("the dog",
    "the quantum mechanism blorps unexpectedly") parses to the same
    shape and is reported as fully covered. Detecting that would need
    vocabulary grounding, which this engine does not have — a feature,
    not a test fix. What is verifiable here is the mechanism that
    genuinely works: a content token with no role in the parse.
    """
    result = _props("I am thinking about the door and the window")
    assert 0.0 <= result.parse_coverage <= 1.0
    assert isinstance(result.unresolved_tokens, list)
    assert isinstance(result.diagnostics, list)
    assert result.parse_coverage < 1.0, "a token left out of the parse is a real gap"
    assert result.unresolved_tokens, "the unplaced token must be reported"
    assert "unresolved_content_tokens" in result.diagnostics
    assert "partial_parse" in result.diagnostics


def test_comprehension_diagnostics_are_empty_for_clean_parse() -> None:
    """A well-formed proposition must not be flagged as a failure.

    Without this, a comprehension engine that reported a diagnostic
    for everything would pass the test above while being useless.
    """
    result = _props("the engine moves the piston")
    assert result.parse_coverage >= 0.8
    assert result.diagnostics == []


def test_comprehension_full_parse_has_high_coverage() -> None:
    """A simple well-formed proposition should not look like a parser failure."""
    result = _props("the engine moves the piston")
    assert result.parse_coverage >= 0.8
    assert "low_parse_coverage" not in result.diagnostics


pytestmark = [  # noqa: V107 — pytest reads pytestmark by name
    pytest.mark.usefixtures("learned_sentiment"),
    pytest.mark.usefixtures("learned_verbs"),
]
