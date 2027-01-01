"""Unit tests for the spontaneous-thought data model.

The model separates vigilance (awake/hypnagogic/NREM/REM) from dynamics
(focused/creative wandering/rumination). Dreaming is a substrate, not a
chain type; dream-derived waking reflections are not learning targets.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from Inner_World.Python.thoughts import (
    SpontaneousThought,
    ThoughtDynamics,
    VigilanceState,
    classify_thought_dynamics,
)


class _CaptureLanguage:
    """Records the Thought passed to render()."""

    def __init__(self) -> None:
        self.thought: Any = None
        self.emotion: Any = None

    def render(self, thought: Any, emotion: Any):
        self.thought = thought
        self.emotion = emotion
        return "rendered"


def test_dream_is_vigilance_not_dynamics() -> None:
    """A dream chain has a sleep substrate and its own dynamics."""
    assert not hasattr(ThoughtDynamics, "DREAM")

    chain = [
        SpontaneousThought(
            content=f"dream {i}",
            trigger="dream",
            is_dream=True,
            vigilance=VigilanceState.REM,
        )
        for i in range(3)
    ]

    assert classify_thought_dynamics(chain, valence=0.6, novelty=0.8) == (
        ThoughtDynamics.CREATIVE_WANDERING
    )
    assert all(t.vigilance_state.is_sleep for t in chain)


@pytest.mark.parametrize(
    ("thought", "expected"),
    [
        (
            SpontaneousThought(
                content="drowsy",
                trigger="hypnagogic",
                metadata={"hypnagogic": True},
            ),
            VigilanceState.HYPNAGOGIC,
        ),
        (
            SpontaneousThought(
                content="deep replay",
                trigger="dream",
                metadata={"dream": True, "nrem": True},
            ),
            VigilanceState.NREM,
        ),
        (
            SpontaneousThought(
                content="vivid",
                trigger="dream",
                metadata={"dream": True, "rem": True},
            ),
            VigilanceState.REM,
        ),
        (
            SpontaneousThought(content="awake", trigger="spontaneous"),
            VigilanceState.AWAKE,
        ),
        (
            SpontaneousThought(
                content="explicit",
                trigger="spontaneous",
                vigilance="nrem",
            ),
            VigilanceState.NREM,
        ),
        (
            SpontaneousThought(content="lucid", trigger="spontaneous", is_lucid=True),
            VigilanceState.REM,
        ),
    ],
)
def test_vigilance_state_inference(thought, expected) -> None:
    assert thought.vigilance_state is expected


def test_dream_reflection_is_waking_cognition_about_a_dream() -> None:
    """Dream-reflection is dream-derived but not asleep."""
    thought = SpontaneousThought(
        content="I was dreaming about cats",
        trigger="dream-reflection",
        metadata={"topic": "cats", "dream": True, "reflection": True},
    )

    assert thought.vigilance_state is VigilanceState.AWAKE
    assert thought.is_dream is False
    assert thought.is_dream_derived() is True
    assert thought.is_learning_target() is False


@pytest.mark.parametrize("trigger", ["dream insight", "Dream_Insight", "DREAM-INSIGHT"])
def test_dream_derived_trigger_matching_is_normalized(trigger: str) -> None:
    thought = SpontaneousThought(content="x", trigger=trigger)
    assert thought.is_dream_derived() is True
    assert thought.is_learning_target() is False


def test_hypnagogia_remains_a_learning_target() -> None:
    thought = SpontaneousThought(
        content="drowsy reflection",
        trigger="hypnagogic",
        metadata={"hypnagogic": True},
    )
    assert thought.vigilance_state is VigilanceState.HYPNAGOGIC
    assert thought.is_dream_derived() is False
    assert thought.is_learning_target() is True


def test_focus_concept_is_the_attention_field() -> None:
    thought = SpontaneousThought(
        content="x",
        trigger="lucid-dream",
        focus_concept="cat",
    )
    assert thought.focus_concept == "cat"


def test_rendered_text_maps_dream_reflection_to_reflect() -> None:
    """A waking reflection on a dream is reflective, not informational."""
    thought = SpontaneousThought(
        content="cat",
        trigger="dream-reflection",
        metadata={"topic": "cat", "knowledge": []},
    )
    language = _CaptureLanguage()
    emotion = SimpleNamespace(label="neutral")

    assert thought.rendered_text(language, emotion) == "rendered"
    assert language.thought.intent == "reflect"
    assert language.thought.self_reflection is True
    assert language.thought.topics == ["cat"]


def test_rendered_text_honors_explicit_speech_act() -> None:
    thought = SpontaneousThought(
        content="cat",
        trigger="social",
        intent="question",
        metadata={"topic": "cat", "knowledge": []},
    )
    language = _CaptureLanguage()

    thought.rendered_text(language, SimpleNamespace(label="neutral"))
    assert language.thought.intent == "ask"


def test_rendered_text_self_fragments_are_self_report() -> None:
    thought = SpontaneousThought(
        content="genesis",
        trigger="identity",
        metadata={"self_fragments": [("name", "genesis")]},
    )
    language = _CaptureLanguage()

    thought.rendered_text(language, SimpleNamespace(label="neutral"))
    assert language.thought.intent == "self_report"
    assert language.thought.self_reflection is True


def test_rendered_text_collects_knowledge_targets_as_topics() -> None:
    thought = SpontaneousThought(
        content="cat",
        trigger="spontaneous",
        metadata={
            "topic": "cat",
            "knowledge": [("related_to", "feline", 0.5)],
        },
    )
    language = _CaptureLanguage()

    thought.rendered_text(language, SimpleNamespace(label="neutral"))
    assert language.thought.intent == "inform"
    assert language.thought.topics == ["cat", "feline"]
