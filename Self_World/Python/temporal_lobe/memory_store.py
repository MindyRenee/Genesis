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
    - td_learner: TDLearner for dopamine signal
    - is_bonded_speaker: callable reporting whether the current
      attributed speaker is the person her profile names
    - current_speaker_getter: callable returning the attributed
      speaker's name, or "" when the turn is unattributed
    - last_summary_getter: callable returning last neuro summary
    - last_memory_mode_getter: callable returning current memory mode
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from Self_World.Python.genesis_client import GenesisClient
from Self_World.Python.genesis_client.protocol import EMOTIONAL_TAG_SIZE
from Self_World.Python.limbic_system.emotion import EmotionalState
from Self_World.Python.perception import Perception

if TYPE_CHECKING:
    from Inner_World.Python.memory import MemorySystem
    from Self_World.Python.basal_ganglia.td import TDLearner
    from Self_World.Python.frontal_lobe.self_model import SelfModel
    from Self_World.Python.limbic_system.emotional_regulator import EmotionalRegulator

__all__ = ["MemoryStore"]

logger = logging.getLogger(__name__)


def _finite_or(value: float, default: float) -> float:
    """Return finite floats; malformed/non-finite inputs use ``default``."""
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return result if math.isfinite(result) else default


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
        td_learner: TDLearner,
        is_bonded_speaker: Callable[[], bool],
        current_speaker_getter: Callable[[], str],
        last_summary_getter: Callable[[], Any],
        last_memory_mode_getter: Callable[[], str],
    ) -> None:
        """Wire the memory store to its engine, client, and self-model."""
        self._memory = memory
        self._client = client
        self._regulator = regulator
        self._self_model = self_model
        self._td_learner = td_learner
        self._is_bonded_speaker = is_bonded_speaker
        self._current_speaker_getter = current_speaker_getter
        self._last_summary_getter = last_summary_getter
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
        from Self_World.Python.perception import Intent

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
        from Self_World.Python.perception import Intent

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
            # The horn is the only durable episode store — sweep the
            # just-promoted episodes across before the next batch can
            # age them out of the recent window.
            self._memory.sync_promoted_episodes()
        except (OSError, ConnectionError) as e:
            logger.debug(f"temporal_lobe.memory_store.store_conversation_memory: {e!r}")

    # ─── Dopamine level ──────────────────────────────────────────

    def get_dopamine_level(self) -> float:
        """Get the current dopamine level for habit go/no-go modulation.

        Dopamine modulates the basal-ganglia direct (GO) pathway.
        Approximated from the last neurochemical summary's valence and
        the TD learner's dopamine signal.
        """
        base = 0.5
        summary = self._last_summary_getter()
        if summary is not None:
            base = _finite_or(0.5 + _finite_or(summary.valence, 0.0) * 0.25, base)
        td_signal = _finite_or(self._td_learner.get_dopamine_signal(), 0.0)
        if abs(td_signal) > 0.001:
            base = _finite_or(base + td_signal * 0.15, base)
        return base

    # ─── Emotional tag ───────────────────────────────────────────

    @staticmethod
    def build_emotional_tag(
        emotion: EmotionalState,
        perception: Perception,
    ) -> list[float]:
        """Build an emotional tag for memory storage.

        Captures the neurochemical state at the time of the interaction.
        """
        tag = [0.5] * EMOTIONAL_TAG_SIZE

        # Dopamine (0) — from valence, finite and uncapped
        valence = _finite_or(emotion.valence, 0.0)
        tag[0] = _finite_or(0.5 + valence * 0.3, 0.5)

        # Serotonin (1) — from global tone
        tag[1] = _finite_or(0.5 + valence * 0.2, 0.5)

        # Norepinephrine (2) — from alertness
        tag[2] = _finite_or(emotion.alertness, 0.5)

        # Cortisol (6) — from stress/negative valence
        if emotion.label in ("stressed", "anxious", "overwhelmed"):
            tag[6] = 0.7
        elif valence < -0.2:
            tag[6] = 0.6
        else:
            tag[6] = 0.2

        # BDNF (11) — from plasticity
        tag[11] = _finite_or(emotion.plasticity, 0.5)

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
                salience=_finite_or(salience, 0.0),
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
