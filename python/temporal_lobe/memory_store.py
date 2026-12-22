"""Memory storage — conversation and cognitive event persistence.

Extracted from FrontalLobe as a focused subsystem. Stores
conversation turns and significant cognitive events to long-term
memory with emotionally-tagged salience. Also applies neurochemical
side effects from interactions and learning.

Dependencies (passed to ``__init__``):
    - memory: MemorySystem for storing conversation memories and user facts
    - client: GenesisClient for store_event (cognitive memory) and neuro summary
    - regulator: EmotionalRegulator for neurochemical responses to interactions
    - self_model: SelfModel for learning user facts and interests
    - is_bonded_speaker: callable reporting whether the current
      attributed speaker is the person her profile names
    - current_speaker_getter: callable returning the attributed
      speaker's name, or "" when the turn is unattributed
    - last_memory_mode_getter: callable returning current memory mode
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import TYPE_CHECKING

from limbic_system.emotion import EmotionalState
from occipital_lobe.perception import Perception

from genesis_client import GenesisClient
from genesis_client.protocol import EMOTIONAL_TAG_SIZE
from genesis_client.swallow import note_swallowed

if TYPE_CHECKING:
    from limbic_system.emotional_regulator import EmotionalRegulator
    from self import SelfModel

    from memory import MemorySystem

__all__ = ["MemoryStore"]

logger = logging.getLogger(__name__)


class MemoryStore:
    """Store conversation turns and cognitive events to long-term memory.

    All storage is best-effort — cognition never crashes on memory-
    storage problems. Emotional tags capture the neurochemical state
    at the time of the interaction for later emotional associations.
    """

    def __init__(
        self,
        memory: MemorySystem,
        client: GenesisClient,
        regulator: EmotionalRegulator | None,
        self_model: SelfModel,
        is_bonded_speaker: Callable[[], bool],
        current_speaker_getter: Callable[[], str],
        last_memory_mode_getter: Callable[[], str],
    ) -> None:
        """Wire the memory store to its engine, client, and self-model."""
        self._memory = memory
        self._client = client
        self._regulator = regulator
        self._self_model = self_model
        self._is_bonded_speaker = is_bonded_speaker
        self._current_speaker_getter = current_speaker_getter
        self._last_memory_mode_getter = last_memory_mode_getter

    # ─── Emotional response ──────────────────────────────────────

    def apply_emotional_response(
        self,
        perception: Perception,
        emotion: EmotionalState,
        learning_events: list | None = None,
    ) -> None:
        """Apply neurochemical side effects based on the interaction.

        Genesis's emotional state changes in response to interactions.
        But it's in control — the regulator decides how strongly to
        feel each response, based on its current state.
        """
        from occipital_lobe.perception import Intent

        if self._regulator is None:
            return

        is_bonded = self._is_bonded_speaker()
        is_encouragement = perception.intent == Intent.ENCOURAGEMENT
        is_correction = perception.intent == Intent.CORRECTION
        is_comfort = perception.intent == Intent.COMFORT
        is_deep = perception.intent in (Intent.PHILOSOPHY, Intent.CODE_DISCUSSION)

        # Low road first (LeDoux, 1996): conditioned cues associate to
        # the turn's signed US and any supra-threshold aversive net
        # startles the body *before* the cortical appraisal below
        # decides how much of the response she allows.
        if perception.topics:
            self._regulator.condition_cues(
                perception.topics,
                us=perception.sentiment,
                ctx=perception.intent.name,
            )

        self._regulator.respond_to_interaction(
            emotion=emotion,
            sentiment=perception.sentiment,
            is_encouragement=is_encouragement,
            is_correction=is_correction,
            is_bonded=is_bonded,
            is_deep_conversation=is_deep,
            is_comfort=is_comfort,
        )

        if learning_events:
            conv_count = sum(1 for e in learning_events if e.event_type == "conversation")
            if conv_count > 0:
                self._regulator.respond_to_learning(emotion, conv_count)

    # ─── Conversation memory ─────────────────────────────────────

    def store_conversation_memory(
        self,
        user_input: str,
        response: str,
        perception: Perception,
        emotion: EmotionalState,
    ) -> None:
        """Store the conversation turn as a memory.

        Salience is determined by the emotional weight of the
        interaction. Philosophical discussions and emotional exchanges
        are more salient than casual greetings.
        """
        from occipital_lobe.perception import Intent

        if perception.intent in (Intent.PHILOSOPHY, Intent.SELF_INQUIRY):
            salience = 0.9
        elif perception.intent == Intent.EMOTION_SHARE:
            salience = 0.8
        elif perception.intent == Intent.COMFORT:
            salience = 0.75
        elif perception.intent == Intent.CODE_DISCUSSION:
            salience = 0.7
        elif perception.intent == Intent.INTRODUCTION:
            salience = 0.85
        elif perception.intent in (Intent.GREETING, Intent.FAREWELL):
            salience = 0.3
        else:
            salience = 0.5

        emotional_tag = self.build_emotional_tag(emotion, perception)
        # The turn belongs to whoever she attributes it to — a known
        # speaker is named in her own memory; the unattributed stay
        # "User" until they introduce themselves.
        speaker = self._current_speaker_getter() or "User"
        text = f"{speaker}: {user_input} | Genesis: {response}"
        self._memory.store_memory(
            text=text,
            salience=salience,
            emotional_tag=emotional_tag,
            source="conversation",
            memory_mode=self._last_memory_mode_getter(),
        )

        # Consolidate immediately so the conversation memory is
        # promoted to LTM before the STM ring buffer (256 slots) is
        # overwritten by the high volume of background thoughts,
        # insights, and learning events. Without this, a conversation
        # turn can be lost from STM in ~3 seconds — faster than the
        # background consolidation loop's 3-second interval.
        try:
            self._client.consolidate()
        except (OSError, ConnectionError) as e:
            note_swallowed(
                "temporal_lobe.memory_store.store_conversation_memory",
                e,
            )

    # ─── Dopamine level ──────────────────────────────────────────

    def get_dopamine_level(self) -> float:
        """Get the current dopamine level for habit go/no-go modulation.

        Reads the body's own report — the daemon's effective dopamine
        concentration. The TD learner's reward signal is a separate
        channel (learned prediction, not a level) and stays available
        through ``td_learner.get_dopamine_signal()`` for callers that
        want it; blending the two here would be a proxy.
        """
        try:
            state = self._client.get_state(timeout=2.0)
            return float(state.chemicals.get("dopamine", 0.5))
        except Exception:  # noqa: BLE001 — daemon absent → neutral
            return 0.5

    # ─── Emotional tag ───────────────────────────────────────────

    @staticmethod
    def build_emotional_tag(
        emotion: EmotionalState,
        perception: Perception,
    ) -> list[float] | None:
        """Carry the body's own chemical vector as the memory tag.

        The tag is the effective-level map the daemon reported on the
        emotion read, indexed by the protocol's chemical order —
        never fabricated from emotion axes. ``None`` when the reading
        carries no chemicals: the daemon stamps the live tag on store
        regardless, so absent is honest absence, not a proxy.
        """
        from genesis_client.protocol import CHEM_NAMES

        chemicals = getattr(emotion, "chemicals", None) or {}
        if not chemicals:
            return None
        tag = [0.5] * EMOTIONAL_TAG_SIZE
        for idx, name in CHEM_NAMES.items():
            # The wire tag is EMOTIONAL_TAG_SIZE wide; CHEM_NAMES covers
            # the full chemical set including the v3 additions that are
            # not on the wire. Only the first EMOTIONAL_TAG_SIZE indices
            # have a slot.
            if idx < EMOTIONAL_TAG_SIZE and name in chemicals:
                tag[idx] = chemicals[name]
        return tag

    # ─── Cognitive memory ────────────────────────────────────────

    def store_cognitive_memory(
        self,
        text: str,
        event_type: int,
        source_module: int,
        salience: float,
        emotional_tag: list[float] | None = None,
    ) -> None:
        """Store a significant cognitive event to long-term memory.

        Lets Genesis remember its own cognitive processes — when it
        was surprised, what it decided, what it learned. Storage is
        best-effort: any failure is swallowed so cognition never
        crashes on memory-storage problems.
        """
        try:
            self._client.store_event(
                timestamp=int(time.time() * 1000),
                event_type=event_type,
                source_module=source_module,
                salience=max(0.0, min(1.0, salience)),
                emotional_tag=emotional_tag,
                text=text[:188],
            )
        except Exception as e:  # noqa: BLE001
            logger.warning(f"cognitive memory store failed: {e}")

    # ─── Learn from input ────────────────────────────────────────

    def learn_from_input(self, perception: Perception) -> None:
        """Learn facts from the user's input."""
        if "name" in perception.entities:
            name = perception.entities["name"]
            self._memory.learn_user_fact("name", name)
            self._self_model.add_relationship_note(f"User's name is {name}")

        for topic in perception.topics:
            if topic not in ("just", "like", "know", "think", "really"):
                self._self_model.learn(
                    f"user_interest_{topic}",
                    perception.raw_text[:100],
                )
