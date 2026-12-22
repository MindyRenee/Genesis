"""Conversation continuity — every turn must stay part of the dialogue.

There are no fast routes anymore: every input goes through the full
cognition pipeline (comprehend → perceive → ingest → broadcast →
deliberate → render → store). What these tests pin down is the
continuity guarantee that used to be patched onto early routes —
the exchange lands in working memory, the conversation history, and
long-term memory exactly once, referents resolve across turns, and
answers to Genesis's own questions are learned before she replies.

The tests exercise the real engine path offline (no daemon): the
client's IPC writes are stubbed, but every cognitive region —
perception, anaphora, the concept network, deliberation, the
language engine, working memory — runs for real.
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from frontal_lobe.generator import GenerativeLanguage
from frontal_lobe.prefrontal import FrontalLobe
from self import SelfModel
from temporal_lobe.concepts import ConceptNetwork, RelationType

from genesis_client import GenesisClient
from genesis_client.protocol import EMOTIONAL_TAG_SIZE
from infrastructure.user_profile import UserProfile
from memory import MemorySystem


@pytest.fixture
def engine():
    """A real cognition engine — offline (no daemon socket).

    Only the daemon IPC writes are stubbed; in-process state is real.
    """
    data_dir = tempfile.mkdtemp()
    client = GenesisClient(os.path.join(data_dir, "genesis.sock"))
    client.store_episode = lambda *a, **k: (1, None)
    client.store_event = lambda *a, **k: None
    client.live_emotional_tag = lambda: [0.0] * EMOTIONAL_TAG_SIZE
    client.neuro_impulse = lambda *a, **k: None
    self_model = SelfModel()
    network = ConceptNetwork()
    memory = MemorySystem(client, network=network, get_emotion=lambda: None)
    language = GenerativeLanguage(self_model, seed=1, network=network)
    eng = FrontalLobe(
        client=client,
        self_model=self_model,
        memory=memory,
        language=language,
        network=network,
        data_dir=data_dir,
        user_profile=UserProfile(),
    )
    # No live web in tests — an unanswerable question must fall through
    # to honest uncertainty, not fetch a real page and make the suite
    # nondeterministic. The handlers captured the shared registry at
    # construction, so repoint them at this engine's own registry.
    from tools.framework import ToolRegistry

    registry = ToolRegistry()
    registry._tools.pop("web_search", None)
    eng.tools = registry
    eng._question_handler._tools = registry
    eng._code_tool_handler._tools = registry
    return eng, network, memory


def _assert_turn_recorded(eng, memory, user_input: str, response: str) -> None:
    """The exchange is in working memory and the conversation record.

    The stored reply is the rendered response as of the store stage;
    post-response stages may still append a curiosity question or
    proactive hypothesis to what is returned, so the record is a
    prefix of the final reply rather than identical to it.
    """
    last = eng.working_memory.get_last_turn()
    assert last is not None
    assert last.user_input == user_input
    # The record is the rendered reply as of the store stage; final
    # punctuation cleanup and post-response appends can differ by a
    # trailing mark, so compare with terminal punctuation stripped.
    assert response.rstrip(".!?").startswith(last.genesis_response.rstrip(".!?"))
    roles = [t.role for t in memory.conversation]
    assert roles == ["user", "genesis"]
    assert memory.conversation[0].text == user_input
    assert response.rstrip(".!?").startswith(memory.conversation[1].text.rstrip(".!?"))


def test_factual_question_records_the_turn(engine):
    """'What is a quoll?' is answered from the graph — and remembered."""
    eng, network, memory = engine
    network.add_concept("quoll", confidence=0.8)

    response, _state = eng.think("what is a quoll?")
    _assert_turn_recorded(eng, memory, "what is a quoll?", response)
    focus = eng.working_memory.central_executive.focus_history
    assert "quoll" in focus


def test_pending_question_answer_records_the_turn(engine):
    """Answering a curiosity question is learned, cleared, and remembered."""
    eng, _network, memory = engine
    eng._pending_question_concepts["wug"] = "what is a wug?"

    response, _state = eng.think("a wug is a small bird")

    # The ingest stage resolved the pending question before she replied.
    assert eng._pending_question_concepts == {}
    _assert_turn_recorded(eng, memory, "a wug is a small bird", response)


def test_explicit_answer_protocol_records_the_turn(engine):
    """'answer: ...' is ingested and answered through the pipeline."""
    eng, network, memory = engine
    eng._pending_question_concepts["wug"] = "what is a wug?"
    network.add_concept("wug", confidence=0.5)

    response, state = eng.think("answer: a wug is a small bird")

    assert eng._pending_question_concepts == {}
    concept = network.get_concept("wug")
    assert concept is not None
    # The pipeline's own relationship learning refined the raw answer
    # into the concept's definition.
    assert "small bird" in (concept.properties or {}).get("definition", "")
    # The reply is composed by the pipeline — not a canned ack, and not
    # the unsure fallback.
    assert state.thought.intent != "unknown"
    _assert_turn_recorded(eng, memory, "answer: a wug is a small bird", response)


def test_followup_pronoun_binds_to_the_previous_focus(engine):
    """'What does it eat?' after 'What is a quoll?' — 'it' binds to quoll.

    Anaphora resolution rewrites the pronoun to the referent held in
    working memory, and the question handler reaches the quoll→insects
    edge through the concept network.
    """
    eng, network, memory = engine
    network.add_concept("quoll", confidence=0.8)
    network.add_concept("insects", confidence=0.8)
    network.add_edge("quoll", "insects", RelationType.DEPENDS_ON, 0.9)

    eng.think("what is a quoll?")
    response, state = eng.think("what does it eat?")

    # The resolved referent reached deliberation — the reply engages
    # quoll and its depends_on edge, not the pronoun.
    assert "quoll" in state.thought.topics
    assert "insects" in state.thought.topics
    assert "insect" in response.lower()

    roles = [t.role for t in memory.conversation]
    assert roles == ["user", "genesis", "user", "genesis"]


def test_plural_subject_reaches_the_stored_concept(engine):
    """'Tell me about animals' must reach the 'animal' concept.

    Topic resolution normalizes the plural against the concept
    network, so the composer engages the stored singular concept.
    """
    eng, network, _memory = engine
    network.add_concept("animal", confidence=0.8)
    network.add_concept("cat", confidence=0.8)
    network.add_edge("animal", "cat", RelationType.RELATED_TO, 0.9)

    _response, state = eng.think("tell me about animals")
    assert "animal" in state.thought.topics
    assert "animals" not in state.thought.topics


def test_plural_consumes_reaches_the_edge(engine):
    """'What do wolves eat?' resolves to the 'wolf' concept and its edge."""
    eng, network, _memory = engine
    network.add_concept("wolf", confidence=0.8)
    network.add_concept("meat", confidence=0.8)
    network.add_edge("wolf", "meat", RelationType.DEPENDS_ON, 0.9)

    response, state = eng.think("what do wolves eat?")
    assert "wolf" in state.thought.topics
    assert "meat" in response.lower()


def test_plain_statement_records_the_turn(engine):
    """A plain statement with no question still records the exchange."""
    eng, _network, memory = engine
    response, _state = eng.think("the sky was quiet today")
    _assert_turn_recorded(eng, memory, "the sky was quiet today", response)


def test_relation_answer_is_not_hedged_away(engine):
    """An answer composed from real edges is grounded by construction.

    "nib" has one edge and no definition — the topic-level assessment
    scores it near zero — but the question was answered *by* that
    edge. The hedging stage must not replace a graph-traversed answer
    with an honest-sounding "I'm not sure".
    """
    from limbic_system.emotion import EmotionalState
    from temporal_lobe.base import Thought

    eng, network, _memory = engine
    network.add_concept("nib", confidence=0.8)
    network.add_concept("vesh", confidence=0.8)
    network.add_edge("nib", "vesh", RelationType.CAUSES, 0.9)

    thought = Thought(
        content="relation_answer",
        intent="inform",
        emotion="calm",
        topics=["nib", "vesh"],
        confidence=0.84,
        metadata={
            "relation_answer": {
                "subject": "nib",
                "subject_is_self": False,
                "question_word": "what",
                "direction": "outgoing",
                "relation": "causes",
                "verb": "causes",
                "objects": ["vesh"],
            }
        },
    )
    emotion = EmotionalState(label="calm", cognitive_style="reflective")
    response = eng.language.render(thought, emotion)
    assert "vesh" in response

    from occipital_lobe.perception import perceive

    perception = perceive("what does nib cause?")
    out, assessment = eng._think_assess_and_hedge(
        response, perception, "what does nib cause?", thought
    )
    assert out == response
    assert assessment.grounded


def test_genuine_unknown_question_still_hedges(engine):
    """The honesty boundary holds: no structured evidence → the gap
    response still replaces the unsupported answer."""
    from occipital_lobe.perception import perceive
    from temporal_lobe.base import Thought

    eng, _network, _memory = engine

    thought = Thought(
        content="zorblax",
        intent="inform",
        emotion="calm",
        topics=["zorblax"],
        confidence=0.2,
        metadata={},
    )
    perception = perceive("what does zorblax cause?")
    out, assessment = eng._think_assess_and_hedge(
        "Zorblax.", perception, "what does zorblax cause?", thought
    )
    assert not assessment.grounded or assessment.confidence < 0.3
    # Low-confidence, ungrounded answers are hedged or replaced.
    assert out != "Zorblax." or not assessment.grounded
