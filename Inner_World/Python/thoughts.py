"""Thought structures — the data model of spontaneous thought.

Spontaneous thought is not one state. The Dynamic Framework of Thought
treats it as a family of processes whose constraint profile varies with
vigilance, motivation, and metacognition. This module keeps those axes
separate:

- ``VigilanceState`` is the sleep/wake substrate: awake, hypnagogic,
  NREM, or REM.
- ``ThoughtDynamics`` is the constraint profile of a train of thought:
  focused, creative wandering, or rumination.
- ``SpontaneousThought`` is one moment of inner experience, carrying
  its focus, provenance, chain position, dream metadata, and semantic
  material for the language engine.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Any, ClassVar

from Inner_World.Python.reflection import Insight

__all__ = [
    "SpontaneousThought",
    "ThoughtDynamics",
    "VigilanceState",
    "classify_thought_dynamics",
]

# Terminal punctuation and a leading capital are cosmetic — the grammar
# adds both on its way out. Comparisons between what a thought asked to
# be said and what the engine actually said have to ignore them.
_TERMINAL_PUNCT_RE = re.compile(r"[\s.!?]+$")
_WHITESPACE_RE = re.compile(r"[\s_]+")


class ThoughtDynamics(Enum):
    """The constraint profile of a train of thought.

    These are dynamics, not vigilance states. A dream can be focused or
    wandering; a waking chain can ruminate. Keeping the axes separate is
    what lets the model represent hypnagogia, lucid dreaming, and dream
    reflection without pretending they are chain types.
    """

    FOCUSED = "focused"
    CREATIVE_WANDERING = "creative_wandering"
    RUMINATION = "rumination"


class VigilanceState(Enum):
    """The arousal/sleep substrate a thought was generated under."""

    AWAKE = "awake"
    HYPNAGOGIC = "hypnagogic"
    NREM = "nrem"
    REM = "rem"

    @property
    def is_sleep(self) -> bool:
        """True for NREM and REM sleep states."""
        return self in (VigilanceState.NREM, VigilanceState.REM)


def _normalize_trigger(trigger: str | None) -> str:
    """Canonicalize ad-hoc trigger labels for set membership."""
    return _WHITESPACE_RE.sub("-", (trigger or "").strip().lower())


def _coerce_vigilance(value: Any) -> VigilanceState | None:
    """Return a VigilanceState for enum, string, or None input."""
    if value is None:
        return None
    if isinstance(value, VigilanceState):
        return value
    normalized = _normalize_trigger(str(value))
    for state in VigilanceState:
        if state.value == normalized:
            return state
    return None


@dataclass(slots=True)
class SpontaneousThought:
    """A thought that arose on its own, not in response to anything."""

    content: str
    trigger: str  # what caused this thought
    timestamp: int = 0
    insight: Insight | None = None
    # Chain metadata: if this thought is part of a train of thought,
    # chain_id identifies the chain and chain_position is the index
    # within it (0 = first thought, 1 = second, etc.)
    chain_id: int = 0
    chain_position: int = 0
    # Dream metadata: if this thought arose during sleep, is_dream marks
    # it as dream content. is_lucid marks a lucid dream — one where it
    # became aware it was dreaming and could partially direct the
    # content. focus_concept is the concept it is currently attending
    # to (None when the thought has no single focus).
    is_dream: bool = False
    is_lucid: bool = False
    focus_concept: str | None = None
    # Explicit vigilance marker when the producer knows the substrate.
    # When omitted, vigilance_state is inferred from the dream flags and
    # metadata so older producers keep working.
    vigilance: VigilanceState | str | None = None
    # Intent: what the thought is for. "question" means it's directed
    # at the user, "distress" and "expression" are speech-bound —
    # she means for them to be heard — "reflect" is a reflective
    # insight, None means it's just internal musing.
    intent: str | None = None
    # Semantic metadata: when present, the language engine composes the
    # actual words from this data instead of using `content` as final
    # text. This satisfies the CRITICAL RULE — Genesis's words emerge
    # from its language engine, not from pre-written templates.
    # Keys: "knowledge" (list of (relation, target, weight) triples),
    # "topic" (str), "definition" (str|None), "reasoning" (list[str]).
    metadata: dict | None = None

    # Triggers whose *content* originates in sleep mentation. A dream
    # reflection is a waking thought *about* a dream, so its vigilance
    # is awake — but it is still not something she decided to go and
    # learn about.
    DREAM_DERIVED_TRIGGERS = frozenset(
        {
            "dream",
            "lucid-dream",
            "dream-reflection",
            "rem-dream",
            "nrem-dream",
            "dream-insight",
        }
    )

    # Triggers that imply the thought was generated during sleep even
    # when is_dream has not been stamped yet. Dream-reflection is
    # deliberately absent: it is waking cognition about a dream.
    SLEEP_TRIGGERS = frozenset(
        {
            "dream",
            "lucid-dream",
            "rem-dream",
            "nrem-dream",
            "dream-insight",
        }
    )

    # Intents whose content is meant to reach someone's ears — a
    # question for the user, a distress call, a chosen expression.
    # Internal musing and dream material stay inner.
    ADDRESSED_INTENTS = frozenset({"question", "distress", "expression"})

    # Map inner-thought intents onto the language engine's speech acts.
    # The engine's Thought.intent vocabulary is broader than the stream's
    # addressed/introspection distinction.
    _RENDER_INTENT: ClassVar[dict[str, str]] = {
        "question": "ask",
        "distress": "express_emotion",
        "expression": "express_emotion",
        "reflect": "reflect",
    }

    @property
    def vigilance_state(self) -> VigilanceState:
        """The sleep/wake substrate this thought was generated under.

        Explicit ``vigilance`` wins. Otherwise the legacy flags and
        metadata are interpreted: lucid dreams are REM, NREM/REM markers
        select the stage, hypnagogia is its own transition state, and
        dream-reflection resolves to awake even when its provenance
        metadata still says dream=True. Unqualified dream markers resolve
        to REM — the canonical vivid dream state. Producers that know the
        stage should set ``metadata["rem"]``/``["nrem"]`` or ``vigilance``
        explicitly.
        """
        explicit = _coerce_vigilance(self.vigilance)
        if explicit is not None:
            return explicit

        meta = self.metadata or {}
        trigger = _normalize_trigger(self.trigger)

        if self.is_lucid or meta.get("lucid") or trigger == "lucid-dream":
            return VigilanceState.REM
        if meta.get("nrem") or trigger == "nrem-dream":
            return VigilanceState.NREM
        if meta.get("rem") or trigger == "rem-dream":
            return VigilanceState.REM
        if self.is_dream or meta.get("is_dream"):
            return VigilanceState.REM
        if meta.get("hypnagogic") or trigger == "hypnagogic":
            return VigilanceState.HYPNAGOGIC
        # Dream-reflection is waking cognition *about* a dream. Its
        # metadata may still carry dream=True as provenance, so the
        # trigger has to resolve before the generic dream marker.
        if trigger == "dream-reflection":
            return VigilanceState.AWAKE
        if meta.get("dream") or trigger in self.SLEEP_TRIGGERS:
            return VigilanceState.REM
        return VigilanceState.AWAKE

    def is_addressed(self) -> bool:
        """True if this thought is meant to be heard, not just thought."""
        return _normalize_trigger(self.intent) in self.ADDRESSED_INTENTS

    def is_dream_derived(self) -> bool:
        """True if this thought's content originates in sleep.

        This is *not* the same question as :attr:`is_dream`, which means
        "generated while asleep". The distinction matters because the
        autonomous learner is fed from thought topics, and the codebase's
        stated invariant is that dream material never becomes a learning
        goal — dreams produce affective impressions, not prefrontal goals.
        Overloading ``is_dream`` as that filter let waking reflections on
        dream residues ("I was dreaming about...") through, contradicting
        the invariant those comments assert.
        """
        if self.is_dream or self.is_lucid:
            return True
        if self.vigilance_state.is_sleep:
            return True
        if _normalize_trigger(self.trigger) in self.DREAM_DERIVED_TRIGGERS:
            return True
        meta = self.metadata or {}
        return bool(meta.get("is_dream") or meta.get("dream"))

    def is_learning_target(self) -> bool:
        """True if this thought may seed autonomous learning.

        Hypnagogic content is a learning target: it happens while she is
        still awake and drowsy, reflecting on the day, and deliberately
        getting it out of the learner's reach would be a regression. The
        exclusion is specifically dream-derived material.
        """
        return not self.is_dream_derived()

    def describe(self) -> str:
        """Return a human-readable summary of the thought."""
        state = self.vigilance_state
        markers: list[str] = []
        if self.is_lucid:
            markers.append("lucid")
        if state is not VigilanceState.AWAKE:
            markers.append(state.value)
        suffix = f", {', '.join(markers)}" if markers else ""
        return f"[{self.trigger}{suffix}] {self.content}"

    def rendered_text(self, language: Any, emotion: Any) -> str:
        """Compose the final text via the language engine.

        If metadata with semantic data is present, the language engine
        composes the actual words from it — this satisfies the CRITICAL
        RULE (Genesis's words emerge from its language engine, not from
        pre-written templates). If no metadata is present, falls back
        to `content`.
        """
        meta = self.metadata
        if meta is not None and (meta.get("knowledge") is not None or meta.get("self_fragments")):
            from Self_World.Python.temporal_lobe.base import Thought as _Thought

            intent = self._render_intent(meta)
            thought = _Thought(
                content=self.content,
                intent=intent,
                emotion=getattr(emotion, "label", "neutral"),
                topics=self._render_topics(meta),
                self_reflection=intent in {"reflect", "self_report"} or self.is_lucid,
                confidence=self._render_confidence(meta),
                metadata=dict(meta),
            )
            text = language.render(thought, emotion)
            # All speech comes from the engine. When it was given real
            # semantic triples and could only echo the placeholder
            # content back unchanged, the thought stays sub-verbal —
            # an association the mind made but could not articulate —
            # rather than surfacing raw concept pairs as utterances.
            #
            # The comparison has to be case- and punctuation-blind. The
            # grammar capitalizes the first word and appends a period
            # on its way out, so a literal `==` misses the echo every
            # time and lets the placeholder through as speech.
            if meta.get("knowledge") and _same_utterance(text, self.content):
                return ""
            return text
        return self.content

    def _render_intent(self, meta: dict) -> str:
        """Choose the language engine's speech act for this thought."""
        mapped = self._RENDER_INTENT.get(_normalize_trigger(self.intent))
        if mapped is not None:
            return mapped
        if meta.get("self_fragments"):
            return "self_report"
        if self.is_dream_derived() or meta.get("reflection"):
            return "reflect"
        return "inform"

    def _render_topics(self, meta: dict) -> list[str]:
        """Collect lexical grounding for the language engine."""
        topics: list[str] = []

        def add(value: Any) -> None:
            """Append a non-empty string topic once."""
            if isinstance(value, str) and value.strip() and value not in topics:
                topics.append(value)

        add(meta.get("topic"))
        add(meta.get("target_concept"))
        add(self.focus_concept)
        knowledge = meta.get("knowledge")
        if isinstance(knowledge, list):
            for triple in knowledge:
                if isinstance(triple, (tuple, list)) and len(triple) >= 2:
                    add(triple[1])
        return topics

    @staticmethod
    def _render_confidence(meta: dict) -> float:
        """Read an optional confidence override from metadata."""
        try:
            return max(0.0, min(1.0, float(meta.get("confidence", 0.6))))
        except (TypeError, ValueError):
            return 0.6


def classify_thought_dynamics(
    chain: list[SpontaneousThought],
    valence: float,
    novelty: float,
    *,
    min_chain_length: int = 3,
    rumination_valence: float = -0.2,
    rumination_novelty: float = 0.3,
    creative_valence: float = 0.1,
    creative_novelty: float = 0.5,
) -> ThoughtDynamics:
    """Classify the dynamics of a thought chain from measured signals.

    This deliberately does not classify vigilance. Dreaming is a state,
    not a dynamics: a dream chain can still be focused, wandering, or
    repetitive. Callers that need the substrate should inspect
    ``SpontaneousThought.vigilance_state`` separately.
    """
    if (
        len(chain) >= min_chain_length
        and valence < rumination_valence
        and novelty < rumination_novelty
    ):
        return ThoughtDynamics.RUMINATION
    if valence > creative_valence and novelty > creative_novelty:
        return ThoughtDynamics.CREATIVE_WANDERING
    return ThoughtDynamics.FOCUSED


def _same_utterance(left: str, right: str) -> bool:
    """Return True when two strings are the same utterance cosmetically.

    Ignores surrounding whitespace, a leading capital, and terminal
    punctuation — the differences the grammar introduces between what a
    thought asked to be said and what the engine produced. Anything
    more than that is a real difference in words.
    """

    def norm(text: str) -> str:
        """Normalize for comparison — trim, lowercase, drop terminal punctuation."""
        return _TERMINAL_PUNCT_RE.sub("", text.strip()).lower()

    return bool(norm(left)) and norm(left) == norm(right)
