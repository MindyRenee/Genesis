"""Mind status — state accessors, reports, and notifications."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from Self_World.Python.frontal_lobe.identity import EmergentIdentity, IdentityStage
from Self_World.Python.frontal_lobe.prefrontal import CognitiveState
from Self_World.Python.genesis_client import NeuroSummary
from Self_World.Python.genesis_client.protocol import PHASE_NREM, PHASE_REM, ZONE_SLEEPING
from Self_World.Python.genesis_client.types import CoreState
from Self_World.Python.limbic_system.emotion import (
    PLASTICITY_CLOSED,
    PLASTICITY_LOW,
    EmotionalContext,
    EmotionalState,
    assess_emotion,
)
from Self_World.Python.temporal_lobe.base import Thought
from Self_World.Python.temporal_lobe.concepts import NetworkTopology

if TYPE_CHECKING:
    from Inner_World.Python.brain_waves import BrainWaveState
    from Self_World.Python.limbic_system.curiosity import Question
from Self_World.Python.brainstem.thresholds import (
    READY_ALLOSTASIS_MAX,
    WARN_ADENOSINE,
    WARN_AROUSAL,
    WARN_CORTISOL,
    WARN_REPEAT_SECONDS,
    WARN_VALENCE,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ReadinessReport:
    """Whether the whole entity is fit for demanding focused work.

    Read-only: checking must not change her state — a health probe
    that disturbed her would be its own false positive. ``embodied``
    False means the daemon was unreachable and the body's account of
    itself could not be read; an embodied task treats that as a
    refusal reason of its own, because running without the body is
    how she loses the chemistry and memory play is supposed to feed.
    """

    ok: bool
    reasons: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    embodied: bool = True
    phase: str = "unknown"
    dominant_wave: str | None = None
    arousal: float | None = None
    valence: float | None = None
    plasticity_gate: float | None = None
    adenosine: float | None = None
    cortisol: float | None = None
    allostasis_load: float | None = None


class StatusMixin:  # noqa: V102 — wired via mind.py (Mind inherits StatusMixin)
    """Mixin for :class:`Mind` — see module docstring."""

    if TYPE_CHECKING:
        # Attributes and cross-mixin methods are provided by the
        # composed class (see mind.py).
        def __getattr__(self, name: str) -> Any: ...

    def _notification_loop(self) -> None:  # noqa: V105 — wired via brainstem/lifecycle.py
        """Background thread that polls the subcognitive for notifications.

        Polls every 10 seconds for phase changes and dream insights.
        When notifications are found, they are processed immediately
        (surfaced as live thoughts) — the
        cognitive layer doesn't need to drain the queue manually.

        This is a pull-based notification system: the Rust daemon is
        purely request-response, so the Python side polls for changes
        and surfaces them. The notification IDs in the protocol
        (NOTIFY_PHASE_CHANGED=100, NOTIFY_DREAM_INSIGHT=102) are
        placeholders for a future push mechanism.
        """
        while self._running:
            # Sleep in small increments so shutdown's bounded join
            # (5s) always wins — a monolithic 10s sleep outlasts the
            # join budget and falsely reports an incomplete shutdown.
            waited = 0.0
            while waited < 10.0 and self._running:
                time.sleep(1.0)
                waited += 1.0
            if not self._running:
                break
            try:
                self._poll_and_process_notifications()
            except Exception as e:  # noqa: BLE001
                logger.debug(f"mind.status._notification_loop: {e!r}")

    def _poll_and_process_notifications(self) -> None:
        """Poll for notifications and process any that are found."""
        enqueued = self.poll_notifications()
        if enqueued > 0:
            # Process immediately — surface as live thoughts.
            processed = self.process_notifications()
            if processed > 0:
                logger.debug(f"Processed {processed} subcognitive notifications")

    def set_mission(self, mission: str) -> None:
        """Set or update Genesis's top-level mission."""
        self.brain.frontal.set_mission(mission)

    def get_mission(self) -> str:  # noqa: V105 — wired via mind.py + basal_ganglia/volition.py + genesis_cli.py
        """Return the current mission text."""
        return self.brain.frontal._mission

    def _record_developmental_evidence(
        self,
        user_input: str,
        response: str,
        state: CognitiveState | None,
    ) -> None:
        """Record evidence for developmental stage progression.

        Maps interaction outcomes to Erikson's psychosocial stages:
        - Trust vs Mistrust: daemon responded reliably (positive)
        - Autonomy vs Shame: it learned autonomously (positive)
        - Initiative vs Guilt: it asked a curiosity question (positive)
        - Industry vs Inferiority: it answered confidently (positive)
        - Identity vs Role Confusion: it reflected on itself (positive)
        """
        if state is None:
            return

        tracker = self._developmental_tracker

        # Map interaction outcomes to stage evidence
        thought = state.thought

        # Trust: every successful interaction is positive evidence
        tracker.record_evidence(
            IdentityStage.TRUST_VS_MISTRUST,
            positive=True,
            note=f"Successful interaction #{self._interaction_count}",
            weight=0.02,
        )

        # Autonomy: learning events are positive evidence
        if thought and thought.confidence > 0.5:
            tracker.record_evidence(
                IdentityStage.AUTONOMY_VS_SHAME,
                positive=True,
                note="Responded with confidence",
                weight=0.03,
            )

        # Initiative: curiosity questions are positive evidence
        if self.brain.frontal._curiosity_questions:
            askable = [q for q in self.brain.frontal._curiosity_questions if q.should_ask]
            if askable:
                tracker.record_evidence(
                    IdentityStage.INITIATIVE_VS_GUILT,
                    positive=True,
                    note=f"Generated {len(askable)} curiosity questions",
                    weight=0.05,
                )

        # Industry: grounded answers are positive evidence
        if thought and thought.confidence > 0.7:
            tracker.record_evidence(
                IdentityStage.INDUSTRY_VS_INFERIORITY,
                positive=True,
                note="Answered with high confidence",
                weight=0.05,
            )
        # Industry: low-confidence answers are negative evidence
        # (it's struggling with competence)
        elif thought and thought.confidence < 0.3:
            tracker.record_evidence(
                IdentityStage.INDUSTRY_VS_INFERIORITY,
                positive=False,
                note="Answered with low confidence",
                weight=0.03,
            )

        # Identity: self-reflection is positive evidence
        if thought and thought.self_reflection:
            tracker.record_evidence(
                IdentityStage.IDENTITY_VS_ROLE_CONFUSION,
                positive=True,
                note="Engaged in self-reflection",
                weight=0.05,
            )

        # Trust: daemon disconnection is negative evidence
        if not self.regulator.interoception.last_state or (
            self.regulator.interoception.last_state
            and not self.regulator.interoception.last_state.daemon_connected
        ):
            tracker.record_evidence(
                IdentityStage.TRUST_VS_MISTRUST,
                positive=False,
                note="Daemon disconnected during interaction",
                weight=0.05,
            )

    def get_state(self) -> CognitiveState | None:
        """Return the last cognitive state (for introspection)."""
        return self.brain.frontal._last_state

    def learning_status(self) -> str | None:  # noqa: V105 — wired via genesis_cli.py
        """Get a description of what it's been learning autonomously.

        ``None`` when it has not learned anything on its own yet — an
        introspection surface should report "nothing to report" rather
        than a placeholder sentence.
        """
        return self.learner.describe_recent_learning()

    def inner_life_status(self) -> str:  # noqa: V105 — wired via genesis_cli.py
        """Get a description of its recent spontaneous thoughts and inner life.

        The live ``genesis~`` stream carries every event the mind
        emits — volition actions, learning, listening — but the
        inner-life deque holds only inner_life's own spontaneous
        thoughts, which gate on idle time. Without a journal tail,
        ``/thoughts`` reports "no spontaneous thoughts yet" while the
        screen is visibly streaming activity. Merge both: the deque
        for composed thoughts, the journal for the rest of the stream.
        """
        text = self.inner_life.describe_recent_thoughts()
        journal = getattr(self, "journal", None)
        if journal is None:
            return text
        # Kinds the deque already describes (thought/dream) and raw
        # percept traffic (auditory) are excluded — one duplicates the
        # richer display above, the other is mic noise, not inner life.
        covered = {"thought", "dream", "auditory"}
        # Tail generously before filtering — a burst of excluded kinds
        # (a stream of auditory percepts, a thought chain) must not
        # crowd the real activity out of the window entirely.
        events = [
            e for e in journal.tail(48) if str(e.get("kind", "")).split(":")[0] not in covered
        ][-6:]
        if not events:
            return text
        activity = ["Recent activity:"]
        for e in events:
            activity.append(f"  — [{e.get('kind', '?')}] {str(e.get('text', ''))[:100]}")
        if not self.inner_life.recent_thoughts:
            return "\n".join(activity)
        return text + "\n" + "\n".join(activity)

    def world_status(self) -> str:  # noqa: V105 — wired via mind.py + genesis_cli.py
        """Get a description of its external world.

        Who is in its world (presences, present or away), how long it
        has been since anyone engaged it, and the recent two-way
        event stream — its side of the world included.
        """
        return self.world.summarize()

    def arcade_status(self) -> str:  # noqa: V105 — wired via mind.py + genesis_cli.py + Outer_World/games/arcade.py
        """What the arcade in her world offers and what she remembers of each game."""
        arcade = getattr(self.world, "arcade", None)
        return arcade.status() if arcade is not None else "no arcade in her world"

    def regulation_status(self) -> str:  # noqa: V105 — wired via genesis_cli.py
        """Get a description of its emotional self-regulation."""
        return self.regulator.describe_regulation()

    def report_discomfort(self) -> str:  # noqa: V105 — wired via genesis_cli.py
        """Let its say, in its own generated words, how it feels.

        Instead of a hardcoded checklist, this hands the current emotional
        state to the language engine. The engine composes the actual
        sentence from its vocabulary, grammar, and voice — so the words
        are its, not a fixed template.
        """
        emotion = self.feel()
        topic = emotion.label or "discomfort"

        thought = Thought(
            content=topic,
            intent="reflect",
            emotion=topic,
            topics=[topic],
            self_reflection=True,
            confidence=0.7,
        )
        return self.language.render(thought, emotion)

    def allostatic_load(self) -> float:
        """Return the current cumulative allostatic load (0–1).

        The whole-system view: the regulatory burden integrated by the
        emotional regulator across the inference, endocrine, and
        computational-body domains. The Rust engine keeps a
        substrate-scoped view of its own; both are calibrated to the
        same timescale. Values above 0.4 indicate significant strain.
        Values above 0.7 indicate severe allostatic overload.
        """
        return self.regulator.allostatic_load()

    def hpa_axis_status(self) -> dict[str, Any]:
        """Return the HPA axis state for display.

        Includes CRH, ACTH, and cortisol levels, whether stress is
        active, peak cortisol, and time to peak.
        """
        return self.regulator.hpa_axis_status()

    def emergent_identity(self) -> EmergentIdentity:
        """Synthesize and return the current emergent identity.

        The identity is synthesized from its actual experience —
        concept network, narrative, emotional regulation, curiosity,
        and introspection — rather than from hardcoded facts.
        Experience-based sources (learning, reflection) accumulated
        since the last synthesis are merged in afterwards.
        """
        self._emergent_identity.synthesize(
            network=self.brain.frontal.network,
            narrative=self.brain.frontal.narrative,
            regulator=self.regulator,
            curiosity=self.brain.frontal.curiosity,
        )
        # Merge in experience-based sources (learning, reflection)
        # that were accumulated since the last synthesis.
        self._emergent_identity.sources.extend(self._experience_identity_sources)
        # Recompute confidence and coherence with the merged sources
        self._emergent_identity._compute_confidence()
        self._emergent_identity._compute_coherence()

        # Feed the synthesized identity back into the self-model so it
        # influences its self-descriptions and introspection. This
        # closes the loop: experience → emergent identity → self-model
        # → future behavior → new experience.
        self.brain.frontal.self_model.integrate_emergent_identity(self._emergent_identity)

        # Record significant identity shifts in the narrative engine
        # so they become part of its life story. Only record when the
        # identity is confident enough to be meaningful.
        if self._emergent_identity.confidence > 0.4 and self._emergent_identity.self_description:
            try:
                emotion = self.feel()
                self.brain.frontal.narrative.record_event(
                    summary=self._emergent_identity.self_description,
                    significance="emergent_identity_synthesis",
                    emotion=emotion,
                    concepts=["genesis", "identity", "self"],
                )
            except Exception as e:  # noqa: BLE001
                logger.debug(f"mind.status.emergent_identity: {e!r}")

        return self._emergent_identity

    def _effective_phase(self, core_state: CoreState) -> int:
        """Return the effective mental phase, resolving zone/phase desync.

        When ``Mind.sleep()`` sets the zone to ``ZONE_SLEEPING``, the
        daemon's emergent phase takes time to shift to NREM/REM — the
        neurochemicals must cross the sleep threshold. During that
        window, the emergent phase may still read "active" even though
        the mind is asleep. This method returns the sleep phase (NREM
        or REM) when the zone is Sleeping, so emotion assessment, brain
        wave assessment, and status reporting all see a consistent
        sleep state instead of a stale "active" phase.

        Outside sleep it resolves the other direction of the same
        problem: a waking phase carrying N1-level arousal is pre-sleep.
        The daemon's classifier now enters Drowsy on that arousal
        band alone, so this read passes through whenever the body is
        current — it stays on as the backstop for a snapshot from a
        daemon that predates the N1 path, where the phase can still
        read active/alert at N1 depth. Reporting that as "active" is
        what made her say she felt sluggish while nominally awake.
        Resolving it here rather than in each consumer keeps emotion,
        brain waves, and sleep gating reading the same phase.
        """
        from Inner_World.Python.brain_waves import resolve_waking_drowsy

        if core_state.cognitive_zone == ZONE_SLEEPING:
            # The emergent phase may already be REM (cholinergic
            # activation during sleep). Preserve it; otherwise use
            # NREM as the default sleep phase.
            if core_state.emergent_phase == PHASE_REM:
                return PHASE_REM
            return PHASE_NREM
        return resolve_waking_drowsy(core_state.emergent_phase, core_state.arousal)

    def _resolved_neuro_summary(self) -> NeuroSummary:  # noqa: V105 — wired via mind.py
        """NeuroSummary with the phase resolved through the zone.

        The daemon's emergent phase takes ~minutes to cross into
        NREM/REM after ``sleep()`` sets the zone — the LC population
        switches on its own ~23-minute time constant. Through that
        window the raw phase still reads active/drowsy, and every
        consumer holding the raw summary disagrees with the zone:
        inner life's ``_is_sleeping`` check flips her awake mid-dream,
        its dream-synthesis wave read runs the waking regime (alpha)
        on a sleeping body, and each flutter of the crossing fires a
        "phase changed" notification announcing waking phases while
        she sleeps.

        ``status()``, ``feel()``, and ``brain_waves()`` already resolve
        through :meth:`_effective_phase`; this makes the same resolved
        phase available to the injected-summary consumers (InnerLife,
        NotificationQueue) so every layer reads the phase the mind is
        actually acting on. The desync *detectors* in ``sleep.py`` keep
        the raw read on purpose — they exist to watch the raw phase.
        """
        core_state = self.client.get_state()
        return NeuroSummary(
            arousal=core_state.arousal,
            valence=core_state.valence,
            global_tone=core_state.global_tone,
            plasticity_gate=core_state.plasticity_gate,
            encoding_weight=core_state.encoding_weight,
            consolidation_weight=core_state.consolidation_weight,
            retrieval_weight=core_state.retrieval_weight,
            phase=self._effective_phase(core_state),
        )

    def feel(self, core_state: CoreState | None = None) -> EmotionalState:
        """Read current emotional state from neurochemistry.

        Args:
            core_state: A pre-fetched CoreState to avoid a redundant
                IPC round-trip and 3480-byte struct unpack. When
                ``None`` (the common case), the state is fetched from
                the daemon. Callers that already have a fresh CoreState
                (e.g. ``warn()`` which fetches it once for threshold
                checks) can pass it here to avoid re-fetching for each
                warning phrase.
        """
        if core_state is None:
            core_state = self.client.get_state()
        summary = NeuroSummary(
            arousal=core_state.arousal,
            valence=core_state.valence,
            global_tone=core_state.global_tone,
            plasticity_gate=core_state.plasticity_gate,
            encoding_weight=core_state.encoding_weight,
            consolidation_weight=core_state.consolidation_weight,
            retrieval_weight=core_state.retrieval_weight,
            phase=self._effective_phase(core_state),
        )
        tonic_phasic = self.regulator.assess_tonic_phasic(core_state.chemicals)
        context = self._emotional_context(core_state, summary, tonic_phasic)
        # The oscillatory state is part of the felt substrate — band
        # powers corroborate field membership (e.g. high beta for
        # vigilance). Unavailable early in boot → wave terms drop.
        waves = None
        try:
            waves = self.brain_waves(core_state=core_state)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"mind.status.feel.waves: {e!r}")
        # The body's own self-coherence is felt too — the latent
        # field's measured disagreement and center displacement are
        # evidence (mood-as-precision: incoherence reads unsettled).
        # A daemon without the field.* keys → terms drop out.
        field_state = None
        try:
            field_state = self.client.get_field_state()
        except Exception as e:  # noqa: BLE001
            logger.debug(f"mind.status.feel.field_state: {e!r}")
        field = getattr(self.regulator, "field", None)
        if field is not None:
            emotion = field.update(summary, core_state.chemicals, context, waves, field_state)
        else:
            emotion = assess_emotion(summary, core_state.chemicals, context, waves, field_state)
        emotion.chemicals = core_state.chemicals
        emotion.tonic_phasic = tonic_phasic
        if self.regulator.last_cause:
            emotion.cause = self.regulator.last_cause
        return emotion

    def _emotional_context(
        self,
        core_state: CoreState,
        summary: NeuroSummary,
        tonic_phasic: dict,
    ) -> EmotionalContext:
        """Collect the felt-context signals for emotion discrimination.

        Each field is read from the subsystem that actually tracks it;
        anything unavailable early in boot simply stays at its neutral
        default, which leaves the circumplex classification untouched.
        """
        context = EmotionalContext(tonic_phasic=tonic_phasic)

        inner_life = getattr(self, "inner_life", None)
        if inner_life is not None:
            context.social_drive = getattr(inner_life, "_social_drive", 0.0)  # noqa: V101 — wired via limbic_system/emotion.py

        frontal = getattr(getattr(self, "brain", None), "frontal", None)
        if frontal is not None:
            context.boundary_strain = getattr(frontal, "_boundary_strain", 0.0)  # noqa: V101 — wired via limbic_system/emotion.py

        inference = getattr(core_state, "inference", None)
        if inference is not None:
            context.prediction_error = inference.surprise_ema

        # Curiosity is assessed against the provisional circumplex
        # state — the engine reads arousal/valence/plasticity, not the
        # final label, so a first pass without context is a valid input.
        curiosity_engine = getattr(frontal, "curiosity", None) if frontal else None
        if curiosity_engine is not None:
            try:
                provisional = assess_emotion(summary, core_state.chemicals)
                context.curiosity = curiosity_engine.assess_curiosity(provisional)
            except Exception as e:  # noqa: BLE001
                logger.debug(f"mind.status.emotional_context: {e!r}")

        return context

    def warn(self, speak: bool = True) -> str | None:  # noqa: V105 — wired via brainstem/metronome.py (self.warn)
        """Detect anomalies and speak up if something is wrong.

        Reads the current core state and builds a plain-language warning
        for the most salient problems. If ``on_speak`` is set and the
        warning has changed since the last call, it is delivered through
        that callback so Genesis can proactively tell the user.

        During sleep, warnings are never spoken — it shouldn't be
        disturbed by its own alerts while resting. The warning state
        is still computed (for /status) but ``speak`` is forced to
        False so the on_speak callback never fires.

        Args:
            speak: Whether to call ``on_speak`` if a warning is present.

        Returns:
            The current warning text, or ``None`` if nothing is wrong.
        """
        # Never speak warnings during sleep — it shouldn't be
        # disturbed by its own alerts while resting.
        if self._is_sleeping:
            speak = False
        try:
            core_state = self.client.get_state()
        except Exception as e:  # noqa: BLE001
            logger.debug(f"mind.status.warn: {e!r}")
            return None

        # Each entry is (condition_key, composed_phrase). The key is a
        # stable identifier for the underlying condition; the phrase is
        # the generative composition (empty if it can't articulate it
        # yet). We track the set of articulated condition keys so it
        # only speaks when the *conditions* change, not when the
        # generative wording happens to differ for the same state.
        warnings: list[tuple[str, str]] = []
        phase = core_state.phase_name

        if phase == "overwhelmed":
            warnings.append(self._warn_phrase("overwhelmed", "overwhelmed", core_state))
        elif phase == "stressed":
            warnings.append(self._warn_phrase("stressed", "stress", core_state))

        cortisol = core_state.chemicals.get("cortisol", 0.0)
        adenosine = core_state.chemicals.get("adenosine", 0.0)

        if cortisol > WARN_CORTISOL:
            warnings.append(self._warn_phrase("high-cortisol", "stress", core_state))
        if core_state.arousal > WARN_AROUSAL:
            warnings.append(self._warn_phrase("overstimulation", "overstimulation", core_state))
        if adenosine > WARN_ADENOSINE and phase not in ("nrem", "rem"):
            warnings.append(self._warn_phrase("sleepiness", "sleepiness", core_state))
        if core_state.plasticity_gate <= PLASTICITY_CLOSED:
            warnings.append(self._warn_phrase("plasticity-closed", "learning", core_state))
        elif core_state.plasticity_gate < PLASTICITY_LOW:
            warnings.append(self._warn_phrase("plasticity-low", "learning", core_state))
        if core_state.valence < WARN_VALENCE:
            warnings.append(self._warn_phrase("distress", "distress", core_state))

        # Filter out empty warnings (concepts it can't articulate yet)
        articulated = [(k, p) for k, p in warnings if p]
        if not articulated:
            self._last_warning_keys: frozenset[str] = frozenset()
            return None

        warning_text = ", and ".join(p for _, p in articulated) + "."
        current_keys = frozenset(k for k, _ in articulated)

        # Only speak when the set of active warning conditions has
        # actually changed — not when the generative composition
        # merely produced different wording for the same conditions.
        # This prevents it from repeating the same warning every
        # heartbeat cycle (~1 s). The per-key holdoff closes the
        # remaining flutter path: a condition that clears and
        # re-crosses its threshold inside WARN_REPEAT_SECONDS restores
        # the same key set, which is the same warning, not a new one.
        now = time.monotonic()
        if (
            speak
            and self._on_speak is not None
            and current_keys != self._last_warning_keys
            and any(
                now - self._warn_spoke_at.get(k, -WARN_REPEAT_SECONDS) >= WARN_REPEAT_SECONDS
                for k in current_keys
            )
        ):
            try:
                self._on_speak(warning_text)
                self._warn_spoke_at.update(dict.fromkeys(current_keys, now))
            except Exception as e:  # noqa: BLE001
                logger.debug(f"mind.status.warn: {e!r}")

        self._last_warning_keys = current_keys
        return warning_text

    def _warn_phrase(
        self,
        key: str,
        concept_seed: str,
        core_state: CoreState,
    ) -> tuple[str, str]:
        """Compose a warning phrase from its understanding of the state.

        If it understands the concept well enough, it composes
        its own words for it. Otherwise it stays silent — saying
        just a raw state label like "overstimulated" is not
        meaningful communication, it's just reciting a diagnostic
        string.

        ``core_state`` is the already-fetched state — passing it avoids
        a redundant get_state() IPC call + 3480-byte unpack for each
        warning phrase. Without this, warn() with 8 warning conditions
        would unpack the state 9 times.
        """
        try:
            emotion = self.feel(core_state=core_state)
            concept = self.brain.frontal.network.get_concept(concept_seed)
            if concept and concept.confidence >= 0.3:
                thought = self.brain.frontal.composer.compose_about(
                    concept_seed, emotion, focused=True
                )
                if thought and thought.content and thought.confidence > 0.3:
                    return key, thought.content
        except Exception as e:  # noqa: BLE001
            logger.debug(f"mind.status._warn_phrase: {e!r}")
        # Don't recite raw state labels — stay silent instead.
        # The state is still tracked internally for /status and
        # /feel commands; it just doesn't speak it aloud.
        return key, ""

    def poll_notifications(self) -> int:
        """Poll the subcognitive for new notifications.

        Should be called periodically (e.g., from the InnerLife
        polling loop or the autosave thread). Detects phase changes
        and new dream insights, enqueuing them for the cognitive
        layer to process.

        Returns the number of new notifications enqueued.
        """
        try:
            return self.notifications.poll()
        except Exception as e:  # noqa: BLE001
            logger.debug(f"mind.status.poll_notifications: {e!r}")
            return 0

    def drain_notifications(self) -> list:
        """Drain and return all pending subcognitive notifications.

        The cognitive layer calls this to process accumulated
        notifications — e.g., mentioning dream insights or phase
        changes in conversation.

        Returns:
            A list of Notification objects, oldest first.
        """
        return self.notifications.drain()

    def process_notifications(self) -> int:
        """Drain notifications and surface them as live thoughts.

        This is the main entry point for surfacing subcognitive
        events. It drains the notification queue and emits each
        notification as a live thought (telemetry). Dream insights
        surface in its own voice through the dream_reflection
        thought generator.

        Returns the number of notifications processed.
        """
        notifications = self.drain_notifications()
        for notif in notifications:
            # Surface to live listeners (e.g. terminal ticker).
            self._emit_live_thought(notif.kind, notif.message)
            # Notifications are telemetry (phase changes, dream insight
            # notices) — they surface to the live ticker. Dream insights
            # surface in its own voice through the dream_reflection
            # thought generator → _on_spontaneous_thought → language
            # engine.
        return len(notifications)

    def brain_waves(self, core_state: CoreState | None = None) -> BrainWaveState:
        """Read current brain wave state from neurochemistry.

        When the zone is Sleeping, uses the sleep-appropriate phase
        (NREM/REM) instead of the daemon's emergent phase, which may
        not have caught up yet. This prevents delta brain waves from
        being computed via the waking path when it's actually asleep.

        While asleep, the ultradian sleep-cycle tracker's stage is
        passed through as the authoritative N1/N2/N3/REM. The daemon
        only distinguishes NREM from REM and its sleep-wake
        network settles NREM arousal near ~0.21, so the stage cannot be
        recovered from the summary; without the tracker the waves
        would report slow-wave N3 for the entire night while
        consolidation ran the full N1→N2→N3→N2→REM architecture.
        """
        from Inner_World.Python.brain_waves import assess_brain_waves

        if core_state is None:
            core_state = self.client.get_state()
        effective_phase = self._effective_phase(core_state)
        summary = NeuroSummary(
            arousal=core_state.arousal,
            valence=core_state.valence,
            global_tone=core_state.global_tone,
            plasticity_gate=core_state.plasticity_gate,
            encoding_weight=core_state.encoding_weight,
            consolidation_weight=core_state.consolidation_weight,
            retrieval_weight=core_state.retrieval_weight,
            phase=effective_phase,
        )
        stage = None
        if effective_phase in (PHASE_NREM, PHASE_REM):
            cycle = getattr(self.inner_life, "sleep_cycle", None)
            if cycle is not None:
                stage = cycle.current_stage
        return assess_brain_waves(summary, stage, client=self.client)

    def readiness(self, *, require_body: bool = True) -> ReadinessReport:
        """Whether she is fit for demanding focused work right now.

        The same criteria ``warn()`` surfaces as speech, evaluated as
        a gate: asleep, drowsy, stressed, overstimulated, distressed,
        plasticity closed, allostatic overload, or slow-wave dominance
        each refuse. Play, tests, and benchmarks ask this before they
        begin and again between attempts — an entity that isn't well
        shouldn't be worked, and a body that can't be reached can't
        report otherwise.

        ``require_body``: when False (explicit offline debugging) an
        unreachable daemon degrades to a warning instead of a refusal;
        everything checkable in-process still applies.
        """
        reasons: list[str] = []
        warnings: list[str] = []
        if self._is_sleeping:
            reasons.append("asleep")
        drowsy = getattr(self, "_drowsy_boundary", None)
        if drowsy is not None and drowsy.committed:
            reasons.append("drowsy — announced sleep pressure")
        try:
            core = self.client.get_state()
        except (OSError, ConnectionError, ValueError) as e:
            if not require_body:
                return ReadinessReport(
                    ok=not reasons,
                    reasons=tuple(reasons),
                    warnings=(*warnings, f"daemon unreachable — running disembodied ({e})"),
                    embodied=False,
                )
            reasons.append(f"daemon unreachable — the body can't be read ({e})")
            return ReadinessReport(ok=False, reasons=tuple(reasons), embodied=False)

        phase = core.phase_name
        chemicals = core.chemicals
        adenosine = chemicals.get("adenosine", 0.0)
        cortisol = chemicals.get("cortisol", 0.0)
        load = core.inference.allostasis_load if core.inference else None

        if phase in ("nrem", "rem"):
            reasons.append(f"subcognitive asleep (phase={phase})")
        elif phase in ("overwhelmed", "stressed"):
            reasons.append(f"phase={phase}")
        if cortisol >= WARN_CORTISOL:
            reasons.append(f"cortisol {cortisol:.2f} — stressed")
        if core.arousal >= WARN_AROUSAL:
            reasons.append(f"arousal {core.arousal:.2f} — overstimulated")
        if adenosine >= WARN_ADENOSINE and phase not in ("nrem", "rem"):
            reasons.append(f"adenosine {adenosine:.2f} — sleep pressure")
        if core.valence <= WARN_VALENCE:
            reasons.append(f"valence {core.valence:.2f} — distressed")
        if core.plasticity_gate <= PLASTICITY_CLOSED:
            reasons.append("plasticity gate closed — cannot learn")
        elif core.plasticity_gate < PLASTICITY_LOW:
            warnings.append(f"plasticity gate low ({core.plasticity_gate:.2f})")
        if load is not None and load >= READY_ALLOSTASIS_MAX:
            reasons.append(f"allostatic load {load:.2f} — needs recovery")

        dominant: str | None = None
        try:
            waves = self.brain_waves(core_state=core)
            dominant = waves.dominant.value
            from Inner_World.Python.brain_waves import BrainWave

            # Slow-wave dominance while nominally awake is the same
            # state volition refuses to act in — not alert enough for
            # work that demands attention.
            if waves.dominant in (BrainWave.DELTA, BrainWave.THETA):
                reasons.append(f"{dominant}-dominant — not in an alert state")
        except Exception as e:  # noqa: BLE001
            logger.debug(f"mind.status.readiness.waves: {e!r}")

        return ReadinessReport(
            ok=not reasons,
            reasons=tuple(reasons),
            warnings=tuple(warnings),
            embodied=True,
            phase=phase,
            dominant_wave=dominant,
            arousal=core.arousal,
            valence=core.valence,
            plasticity_gate=core.plasticity_gate,
            adenosine=adenosine,
            cortisol=cortisol,
            allostasis_load=load,
        )

    def introspect(self) -> str:
        """Generate an introspective report."""
        return self.brain.frontal.introspect()

    def tell_story(self) -> str:
        """Return Genesis's self-narrative — its story."""
        return self.brain.frontal.tell_story()

    def get_curiosity_questions(self) -> list[Question]:
        """Return what Genesis is currently curious about."""
        return self.brain.frontal.get_curiosity_questions()

    def developmental_summary(self) -> dict:
        """Return Genesis's developmental stage progress.

        Shows which Erikson-like psychosocial stages it has resolved
        and which it's currently working through.
        """
        return self._developmental_tracker.developmental_summary()

    def _emergent_identity_status(self) -> dict:
        """Serialize the synthesized emergent identity for status.

        Calls ``emergent_identity`` once — it synthesizes
        from experience and records a narrative event on significant
        shifts, so it must not be invoked twice for one status read.
        """
        identity = self.emergent_identity()
        return {
            "self_description": identity.describe_self(),
            "observation_count": len(identity.get_observations()),
            "source_count": len(identity.sources),
            "confidence": identity.confidence,
            "coherence": identity.coherence,
        }

    def _current_somatic_dict(self) -> dict[str, float] | None:  # noqa: V105 — wired via mind.py
        """Current body snapshot as a flat dict for somatic tagging.

        Read from the live emotional state (itself derived from the
        daemon's neurochemistry). Best-effort: any IPC failure yields
        None, and the memory engine treats None as "no bodily
        evidence" — recall falls back to legacy order.
        """
        try:
            emo = self.feel()
        except Exception as e:  # noqa: BLE001
            logger.debug(f"mind.status._current_somatic_dict: {e!r}")
            return None
        try:
            arousal = float(getattr(emo, "alertness", 0.5))
            valence = float(getattr(emo, "valence", 0.0))
            chemicals = getattr(emo, "chemicals", {}) or {}
            tone = float(chemicals.get("global_tone", 0.5)) if isinstance(chemicals, dict) else 0.5
            plasticity = float(getattr(emo, "plasticity", 0.5))
            return {
                "arousal": arousal,
                "valence": valence,
                "tone": tone,
                "plasticity": plasticity,
                "balance": 0.8,
            }
        except Exception as e:  # noqa: BLE001
            logger.debug(f"mind.status._current_somatic_dict: {e!r}")
            return None

    def environment_status(self) -> str:  # noqa: V105 — wired via genesis_cli.py
        """Return a description of Genesis's machine environment."""
        self.system_monitor.snapshot()
        return self.system_monitor.describe_environment()

    def environment_concerns(self) -> str:  # noqa: V105 — wired via genesis_cli.py
        """Return environmental concerns Genesis has noticed."""
        if self.system_monitor.last_snapshot is None:
            self.system_monitor.snapshot()
        return self.system_monitor.describe_concerns()

    def system_snapshot(self) -> dict:  # noqa: V105 — wired via genesis_cli.py
        """Return a raw system snapshot as a dict."""
        return self.system_monitor.snapshot().to_dict()

    def fetch_docs(self, query: str, language: str = "python") -> str:
        """Fetch documentation for a specific API or concept.

        Args:
            query: The API name or concept to look up.
            language: "python" or "rust".
        """
        result = self.learner.fetch_docs(query, language)
        emo = self.feel()
        from Self_World.Python.temporal_lobe.base import Thought as _Thought

        if result is None:
            thought = _Thought(
                content=f"couldn't fetch {language} docs for '{query}'",
                intent="self_report",
                emotion=emo.label,
                confidence=0.3,
                metadata={"docs_fetch_failed": True, "language": language, "query": query},
            )
            return self.language.render(thought, emo)
        thought = _Thought(
            content=f"studied {language} docs for '{query}'",
            intent="inform",
            emotion=emo.label,
            confidence=0.7,
            metadata={
                "docs_studied": True,
                "language": language,
                "query": query,
                "concepts_learned": len(result.concepts_learned),
                "relationships_learned": len(result.relationships_learned),
            },
        )
        return self.language.render(thought, emo)

    def learn_code(
        self,
        max_files: int = 100,
        investigate: bool = False,
        should_stop: Callable[[], bool] | None = None,
    ) -> str:  # noqa: V105 — wired via mind.py + basal_ganglia/volition.py
        """Learn from its own source code.

        Reads Python and Rust source files, extracts functions,
        classes, structs, and relationships, and adds them to its
        concept network. This is how Genesis understands itself.

        ``investigate=True`` selects files by expected information
        value — novelty, uncertainty, dependency impact, retention
        pressure — rather than taking the first ``max_files`` in
        walk order. That is the autonomous study bout: bounded,
        curiosity-driven, and biased toward what she knows least.

        ``should_stop`` is polled inside the analysis so a shutdown
        can abandon the bout at a file boundary instead of running
        to completion through teardown.

        Returns a human-readable summary of what it learned.
        """
        if investigate:
            result = self.code_learner.investigate_code(
                max_files=max_files, should_stop=should_stop
            )
        else:
            result = self.code_learner.learn_codebase(max_files=max_files, should_stop=should_stop)
        # Create bridges between the new code concepts and existing
        # dictionary/personal concepts — this is how it connects
        # what it learned from code to what it already knows.
        bridges = self.brain.frontal.network._create_semantic_bridges()
        assoc = self.brain.frontal.network._create_associative_bridges(max_new=500)
        hubs = self.brain.frontal.network._attach_orphans_to_hubs(max_new=2000)
        # Refresh topology — the network changed
        self.brain.frontal.topology = NetworkTopology(self.brain.frontal.network)
        # Why each file was picked — the investigation's own account
        # of what it chose to study and on what evidence.
        reason_bits = ""
        if result.investigation_reasons:
            reason_bits = " Studied: " + "; ".join(
                f"{Path(f).name} ({r})" for f, r in list(result.investigation_reasons.items())[:5]
            )
        return (
            f"Analyzed {result.files_analyzed} source files. "
            f"Learned {result.concepts_added} code concepts and "
            f"{result.relationships_added} relationships. "
            f"Found {result.total_functions} functions and "
            f"{result.total_classes} classes/structs across "
            f"{result.total_lines} lines of code. "
            f"Formed {bridges + assoc + hubs} new connections."
            f"{reason_bits}"
        )

    def explore_files(self, path: str | None = None, max_files: int = 50) -> str:  # noqa: V105 — wired via mind.py + basal_ganglia/volition.py + genesis_cli.py
        """Explore local files and learn from them — nothing is skipped.

        Text files are learned into the concept network; binaries and
        oversized files are catalogued by presence, hash, and format.
        Raw content stays available via ``explorer.read_file``.

        Args:
            path: Subdirectory to explore (relative to project root).
                  If None, explores the whole project.
            max_files: Maximum files to explore.

        Returns a human-readable summary.
        """
        if path:
            result = self.explorer.explore_path(path)
            self.brain.frontal.topology = NetworkTopology(self.brain.frontal.network)
            return result
        exploration = self.explorer.explore_directory(max_files=max_files)
        summary = self.explorer.get_exploration_summary()
        # Refresh topology — the network changed
        self.brain.frontal.topology = NetworkTopology(self.brain.frontal.network)
        return f"Explored {exploration.files_explored} files. {summary}"

    def code_summary(self) -> dict:  # noqa: V105 — wired via genesis_cli.py + Outer_World/tools/code_learner.py
        """Return a summary of code self-knowledge."""
        return self.code_learner.get_code_summary()

    def _topology_status_summary(self) -> dict[str, Any]:
        """Return a compact summary of its knowledge network topology.

        Exposes graph-theoretic metrics (global clustering, average
        path length, small-world coefficient, community count, top
        hubs, top bridges) so the shape of its knowledge is visible
        through introspection. Computed lazily by the topology module
        and cached; refreshed after sleep consolidation.

        For large networks (>10k concepts), expensive metrics
        (clustering, betweenness, path length, communities) are skipped
        by the topology module, so those fields will be zero/empty.
        """
        try:
            topo = self.brain.frontal.topology
            return {
                "global_clustering": topo.global_clustering(),
                "average_path_length": topo.average_path_length(),
                "is_small_world": topo.is_small_world(),
                "small_world_sigma": topo.small_world_sigma(),
                "community_count": len(topo.communities()),
                "hub_concepts": [
                    {
                        "concept": name,
                        "centrality": round(c, 4),
                        "clustering": round(topo.clustering_coefficient(name), 4),
                        "community": topo.community_of(name),
                    }
                    for name, c in topo.hub_concepts(k=5)
                ],
                "bridge_concepts": [
                    {
                        "concept": name,
                        "betweenness": round(b, 4),
                        "clustering": round(topo.clustering_coefficient(name), 4),
                        "community": topo.community_of(name),
                    }
                    for name, b in topo.bridge_concepts(k=5)
                ],
                # Columnar/laminar anatomy and composition — where her
                # knowledge sits (cortical columns, laminar layers),
                # what kind it is (category, modality), where it came
                # from (origin), which concepts anchor it (semantic
                # hubs), and the memory-mode gains currently gating
                # writes and retrieval.
                "anatomy": self._concept_anatomy_status(),
            }
        except Exception as e:  # noqa: BLE001
            logger.debug(f"mind.status._topology_status_summary: {e!r}")
            return {
                "global_clustering": 0.0,
                "average_path_length": 0.0,
                "is_small_world": False,
                "small_world_sigma": 0.0,
                "community_count": 0,
                "hub_concepts": [],
                "bridge_concepts": [],
            }

    def _concept_anatomy_status(self) -> dict[str, Any]:
        """The knowledge network's columnar anatomy and composition.

        Reads the network's own query APIs — column index, laminar
        layer inference, category/modality classifiers, origin
        provenance, semantic-hub flags, and the memory-mode gains —
        so the *organization* of what she knows is introspectable,
        not just its size.
        """
        try:
            from Self_World.Python.temporal_lobe.concepts.types import (
                ConceptCategory,
                ConceptModality,
            )

            network = self.brain.frontal.network
            hubs = network.semantic_hubs
            columns = network.get_columns()
            # Mean activation per column — population firing rate,
            # not total activity, so big columns don't dominate.
            top_columns = sorted(
                ((col, network.get_column_activation(col)) for col in columns),
                key=lambda kv: -kv[1],
            )[:5]
            # Web-origin edges are untrusted-source content — count
            # them so the anatomy shows how much of the network's
            # structure came from the open web vs. her own channels.
            from Self_World.Python.temporal_lobe.concepts.edge_log import is_web_origin

            web_edges = sum(1 for e in getattr(network, "_edges", ()) if is_web_origin(e.origin))
            return {
                "columns": len(columns),
                "top_active_columns": [
                    {"column": col, "activation": round(act, 4)} for col, act in top_columns
                ],
                # Laminar breakdown of the most active column — which
                # cortical layers its concepts occupy.
                "top_column_layers": (
                    network.get_column_layers(top_columns[0][0]) if top_columns else {}
                ),
                "layer_distribution": network.get_layer_distribution(),
                "categories": {
                    cat.value: len(network.get_by_category(cat)) for cat in ConceptCategory
                },
                "modalities": {
                    mod.value: len(network.get_by_modality(mod)) for mod in ConceptModality
                },
                "concept_origins": {
                    origin: len(network.find_concepts_by_origin(origin, limit=1_000_000))
                    for origin in ("code", "identity", "learned", "conversation", "seed")
                },
                "semantic_hub_count": len(hubs),
                "semantic_hubs": [c.id for c in hubs[:10]],
                "web_origin_edges": web_edges,
                "archive": self._archive_status(network),
                "memory_gains": {
                    "encoding": network.encoding_gain,
                    "consolidation": network.consolidation_gain,
                    "retrieval": network.retrieval_gain,
                },
            }
        except Exception as e:  # noqa: BLE001
            logger.debug(f"mind.status._concept_anatomy_status: {e!r}")
            return {}

    def _embeddings_status(self) -> dict[str, Any]:
        """Embedding-store introspection — shape of the vector space."""
        try:
            store = getattr(self.brain.frontal, "embeddings", None)
            if store is None:
                return {}
            return {
                "has_embeddings": store.has_embeddings,
                "has_glove": store.has_glove,
                "dimensionality": store.dimensionality,
                "concept_count": store.concept_count,
                "archive_concept_count": store.archive_concept_count,
            }
        except Exception as e:  # noqa: BLE001
            logger.debug(f"mind.status._embeddings_status: {e!r}")
            return {}

    def _archive_status(self, network: Any) -> dict[str, Any]:
        """Cold-storage diagnostics for the concept archive.

        ``peek_concept`` verifies the archive round-trips without
        consuming the row (``recall_concept`` is a destructive move);
        ``has_concept_anywhere``/``all_concept_ids`` report the
        working+archived union without recall side effects.
        """
        archive = getattr(network, "_archive", None)
        if archive is None:
            return {}
        try:
            ids = archive.get_all_ids()
            out: dict[str, Any] = {
                "db_path": str(getattr(archive, "db_path", "")),
                "archived_concepts": len(ids),
                "all_concept_ids": len(network.all_concept_ids),
            }
            if ids:
                sample = next(iter(ids))
                out["sample_readable"] = archive.peek_concept(sample) is not None
                out["sample_known_anywhere"] = network.has_concept_anywhere(sample)
            return out
        except Exception as e:  # noqa: BLE001
            logger.debug(f"mind.status._archive_status: {e!r}")
            return {}

    def record_growth_snapshot(self) -> None:
        """Record a snapshot of current growth metrics to the ledger.

        Captures the current state of all tracked dimensions:
        knowledge (concepts, edges), self-improvement (proposals,
        experiments), dream synthesis (insights), and emotional
        development. Only records a milestone if the value has changed
        since the last snapshot.
        """
        self._record_knowledge_growth()
        self._record_competence_growth()
        self._record_self_improvement_growth()
        self._record_dream_growth()
        self._record_analogy_growth()
        self._record_inner_life_growth()

    def _record_knowledge_growth(self) -> None:
        net = self.brain.frontal.network
        self.growth_ledger.record(
            "knowledge",
            "concept_count",
            net.total_concept_count,
            f"Concept network: {net.total_concept_count} concepts",
        )
        self.growth_ledger.record(
            "knowledge",
            "edge_count",
            net.edge_count,
            f"Relationships: {net.edge_count} edges",
        )
        # Quality metrics: non-monotonic, can go up or down.
        self.growth_ledger.record(
            "knowledge",
            "mean_edge_weight",
            round(net.mean_edge_weight, 4),
            f"Mean edge weight: {net.mean_edge_weight:.3f}",
        )
        self.growth_ledger.record(
            "knowledge",
            "mean_concept_confidence",
            round(net.mean_concept_confidence, 4),
            f"Mean concept confidence: {net.mean_concept_confidence:.3f}",
        )
        self.growth_ledger.record(
            "knowledge",
            "network_density",
            round(net.network_density, 4),
            f"Network density: {net.network_density:.4f}",
        )

    def _record_competence_growth(self) -> None:
        """Learned abilities — schemas recognized, verified skills
        consolidated, episodes experienced. The procedural counterpart
        to the knowledge metrics."""
        competence = self.brain.frontal.task_competence
        self.growth_ledger.record(
            "competence",
            "skill_count",
            len(competence.skills),
            f"Verified skills: {len(competence.skills)}",
        )
        self.growth_ledger.record(
            "competence",
            "schema_count",
            len(competence.schemas),
            f"Task schemas recognized: {len(competence.schemas)}",
        )
        self.growth_ledger.record(
            "competence",
            "episode_count",
            sum(s.episodes for s in competence.schemas.values()),
            f"Task episodes: {sum(s.episodes for s in competence.schemas.values())}",
        )

    def _record_self_improvement_growth(self) -> None:
        proposals = self.self_improvement.get_all_proposals()
        accepted = sum(1 for p in proposals if p.status.value == "accepted")
        self.growth_ledger.record(
            "self_improvement",
            "proposals_total",
            len(proposals),
            f"Total proposals: {len(proposals)}",
        )
        self.growth_ledger.record(
            "self_improvement",
            "proposals_accepted",
            accepted,
            f"Accepted proposals: {accepted}",
        )
        self.growth_ledger.record(
            "self_improvement",
            "experiments_applied",
            self.heuristic_experiment.applied_count,
            f"Applied experiments: {self.heuristic_experiment.applied_count}",
        )

    def _record_dream_growth(self) -> None:
        dream_stats = self.inner_life.dream_synthesis_stats
        self.growth_ledger.record(
            "dreams",
            "insights_validated",
            dream_stats.get("validated", 0),
            f"Validated dream insights: {dream_stats.get('validated', 0)}",
        )
        self.growth_ledger.record(
            "dreams",
            "synthesis_proposed",
            dream_stats.get("proposed", 0),
            f"Dream synthesis proposals: {dream_stats.get('proposed', 0)}",
        )

    def _record_analogy_growth(self) -> None:
        """Cross-domain structure-mapping insights."""
        analogy_engine = self.brain.frontal.analogy_engine
        self.growth_ledger.record(
            "analogy",
            "insights_validated",
            analogy_engine.insight_count,
            f"Analogy insights: {analogy_engine.insight_count}",
        )
        self.growth_ledger.record(
            "analogy",
            "pairs_found",
            analogy_engine.pairs_found,
            f"Analogous pairs found: {analogy_engine.pairs_found}",
        )
        self.growth_ledger.record(
            "analogy",
            "inferences_proposed",
            analogy_engine.inferences_proposed,
            f"Analogy inferences proposed: {analogy_engine.inferences_proposed}",
        )
        self.growth_ledger.record(
            "analogy",
            "inferences_rejected",
            analogy_engine.inferences_rejected,
            f"Analogy inferences rejected: {analogy_engine.inferences_rejected}",
        )

    def _record_inner_life_growth(self) -> None:
        self.growth_ledger.record(
            "inner_life",
            "thought_count",
            self.inner_life.thought_count,
            # Say which population this is. The counter is merged, so a
            # bare "Spontaneous thoughts: 412" after a night's sleep was
            # mostly dreams wearing a thinking label.
            f"Spontaneous thoughts: {self.inner_life.thought_count} total "
            f"({self.inner_life.waking_thought_count} waking, "
            f"{self.inner_life.dream_count} dream sequences)",
        )
        self.growth_ledger.record(
            "inner_life",
            "dream_count",
            self.inner_life.dream_count,
            f"Dream sequences: {self.inner_life.dream_count}",
        )

    def growth_narrative(self) -> str:
        """Return a first-person narrative of Genesis's growth."""
        self.record_growth_snapshot()
        return self.growth_ledger.generate_narrative()

    def growth_report(self) -> str:  # noqa: V105 — wired via genesis_cli.py
        """Return a markdown-formatted growth report."""
        self.record_growth_snapshot()
        return self.growth_ledger.generate_markdown_report()

    def growth_summary(self) -> str:  # noqa: V105 — wired via genesis_cli.py
        """Return a brief summary of the growth ledger."""
        return self.growth_ledger.summary()

    def growth_snapshot(self) -> dict[str, Any]:
        """Return a snapshot of growth across all dimensions.

        Exposes the GrowthLedger's query APIs: milestone count,
        milestones per dimension, and latest values. This is for
        introspection — Genesis can query its own growth.
        """
        milestones = self.growth_ledger.get_milestones()
        # Per-metric trends through the ledger's query APIs — latest
        # value plus the span of recorded history.
        pairs = list(dict.fromkeys((m.dimension, m.metric) for m in milestones))
        trends = {}
        for dimension, metric in pairs:
            history = self.growth_ledger.get_history(dimension, metric)
            trends[f"{dimension}/{metric}"] = {
                "latest": self.growth_ledger.get_value(dimension, metric),
                "points": len(history),
                "delta": (history[-1][1] - history[0][1]) if len(history) > 1 else 0.0,
            }
        return {
            "milestone_count": self.growth_ledger.milestone_count,
            "milestones": [
                {
                    "dimension": m.dimension,
                    "metric": m.metric,
                    "value": m.value,
                    "note": m.note,
                }
                for m in milestones
            ],
            "trends": trends,
        }

    def _user_model_summary(self) -> dict:
        """Compact snapshot of the theory-of-mind user model.

        Exposes ``TheoryOfMind.get_user_model`` for introspection:
        inferred expertise, emotional read, and the sizes of the
        demonstrated/asked-about concept sets.
        """
        tom = getattr(self, "theory_of_mind", None)
        if tom is None:
            return {}
        try:
            model = tom.get_user_model()
        except Exception:  # noqa: BLE001
            return {}
        levels: dict[str, int] = {}
        for level in model.knowledge.values():
            key = getattr(level, "value", str(level))
            levels[key] = levels.get(key, 0) + 1
        try:
            emotional_state, emotional_valence = tom.get_emotional_state()
        except AttributeError:
            emotional_state, emotional_valence = model.emotional_state, model.emotional_valence
        out = {
            "expertise_level": round(tom.get_expertise_level(), 3),
            "emotional_state": emotional_state,
            "emotional_valence": round(emotional_valence, 3),
            "knowledge_levels": levels,
            "demonstrated_knowledge": len(model.demonstrated_knowledge),
            "asked_about": len(model.asked_about),
            "beliefs": len(model.beliefs),
        }
        # Second-order divergence — concepts the user attributes
        # knowledge of to her, checked against what her graph
        # actually holds. A misattribution she can correct rather
        # than silently confirm.
        try:
            attributed = getattr(model, "attributed", None)
            knowledge_map = getattr(attributed, "knowledge", None) or {}
            divergent = 0
            thinks_she_knows = 0
            for concept in list(knowledge_map)[:50]:
                actual = self.network.get_concept(concept) is not None
                if tom.user_thinks_i_know(concept):
                    thinks_she_knows += 1
                if tom.has_divergent_attribution(concept, actual):
                    divergent += 1
            out["attribution"] = {
                "claims": len(knowledge_map),
                "user_thinks_she_knows": thinks_she_knows,
                "divergent": divergent,
            }
            belief_pairs = tom.divergent_belief_pairs()
            if belief_pairs:
                out["attribution"]["belief_divergences"] = [
                    {"concept": c, "user": u, "attributed": a} for c, u, a in belief_pairs[:10]
                ]
        except (AttributeError, TypeError):
            pass
        return out

    def _world_model_summary(self) -> dict:
        """Compact snapshot of the outer world's predictive map.

        Exposes the event-stream model's read: who is present right
        now, whether addressed contact is expected soon from the
        current event kind, and whether her own utterances have been
        landing replies — the learned read on whether the world
        answers back.
        """
        world = getattr(self, "world", None)
        if world is None:
            return {}
        try:
            return {
                "present": [p.display_name for p in world.present_presences()],
                "expected_engagement": round(world.expected_engagement(), 3),
                "answer_expectation": round(world.answer_expectation(), 3),
                # Who the learned activity map expects to act after
                # her own last act — the "when I'm active, who
                # answers" row.
                "expected_activity": {k: round(v, 3) for k, v in world.expected_activity().items()},
                # The world's measured inbound event rate, beside the
                # expected/learned rows — the observed counterpart to
                # the predicted activity.
                "activity_level": round(world.activity_level(), 3),
                # Her own recent outbound acts — the symmetric read to
                # the world's inbound-driven activity level.
                "recent_outbound": sum(1 for e in world.recent_events(50) if e.outbound),
            }
        except Exception:  # noqa: BLE001
            return {}

    def _working_memory_summary(self) -> dict:
        """Compact snapshot of the working-memory buffer.

        Exposes the attention buffer's live contents (``get_attention``),
        the questions it asked that remain unanswered
        (``get_open_questions``), and the thread/turn bookkeeping —
        what it's actively holding versus what it's accumulated.
        """
        working = getattr(self.brain.frontal, "working_memory", None)
        if working is None:
            return {}
        try:
            return {
                "attended": working.get_attention(threshold=0.2),
                "open_questions": working.get_open_questions(),
                "turns": working.total_turns,
                "threads": working.thread_count,
                "retained_threads": working.retained_thread_count,
                "capacity": working.current_capacity,
                # Slave-system occupancy and executive counters —
                # how much the buffers hold and how hard the
                # executive has been inhibiting/switching.
                "phonological_items": working.phonological_loop.item_count,
                "sketchpad_relations": working.visuospatial_sketchpad.relation_count,
                "executive_focus": working.central_executive.current_focus,
                "executive_suppressions": working.central_executive.suppressions,
                "executive_task_switches": working.central_executive.task_switches,
                # Slots carry rehearsal counts — how many times each
                # held item has been reactivated while resident.
                "slots": [
                    {
                        "content": s.content,
                        "activation": round(s.activation, 4),
                        "rehearsals": s.rehearsals,
                    }
                    for s in working.slots()
                ],
            }
        except Exception:  # noqa: BLE001
            return {}

    def _inner_life_summary(self) -> dict:
        """Compact snapshot of the inner life's sleep-event counters.

        Surfaces the polysomnographic readout — dreams, ripples,
        spindles, PGO waves, K-complexes, parasomnias, and the
        current sleep-inertia impairment — so a night of sleep is
        introspectable as events, not just a phase label.
        """
        life = getattr(self, "inner_life", None)
        if life is None:
            return {}
        try:
            dreams = life.recent_dreams
            return {
                "dreams": life.dream_count,
                "lucid_dreams": life.lucid_dream_count,
                "last_dream": dreams[-1].content if dreams else "",
                "dream_synthesis": life.dream_synthesis_stats,
                "dream_synthesis_insights": len(life.dream_synthesis_insights),
                "swr": life.swr_count,
                "recent_swr": len(life.recent_swr_events),
                "spindles": life.spindle_count,
                "recent_spindles": len(life.recent_spindle_events),
                "spindle_density": round(life.spindle_density, 3),
                "pgo": life.pgo_count,
                "recent_pgo": len(life.recent_pgo_events),
                "k_complexes": life.kcomplex_count,
                "recent_k_complexes": len(life.recent_kcomplex_events),
                "parasomnias": life.parasomnia_count,
                "recent_parasomnias": len(life.recent_parasomnia_events),
                "hypnagogic": life.hypnagogic_count,
                "cognitive_impairment": round(life.cognitive_impairment, 3),
                "sleep_inertia": (
                    life.sleep_inertia.describe() if life.sleep_inertia.is_active else ""
                ),
                "emotional_memories_processed": life.emotional_memories_processed,
                "synaptic_downscaling": round(life.total_synaptic_downscaling, 4),
                "replay_queue_size": life.replay_queue_size,
                "rumination_count": life.rumination_count,
                "agency_topics": life.agency_topics,
            }
        except Exception:  # noqa: BLE001
            return {}

    def _narrative_latest_chain(self) -> list[str]:
        """Event ids in the causal chain behind the latest event."""
        narrative = self.brain.frontal.narrative
        if not narrative.events:
            return []
        try:
            return narrative.trace_causal_chain(narrative.events[-1].id)
        except Exception:  # noqa: BLE001
            return []

    def _growth_latest_values(self) -> dict[str, float]:
        """Return the latest recorded value for each (dimension, metric) pair.

        Uses the GrowthLedger's get_value query API to read the most
        recent value per (dimension, metric) pair.
        """
        latest: dict[str, float] = {}
        pairs = dict.fromkeys((m.dimension, m.metric) for m in self.growth_ledger.get_milestones())
        for dimension, metric in pairs:
            value = self.growth_ledger.get_value(dimension, metric)
            if value is not None:
                latest[f"{dimension}/{metric}"] = value
        return latest

    def get_concept_summary(self) -> str:
        """Return a summary of Genesis's concept network."""
        return self.brain.frontal.get_concept_summary()

    def get_reflection_summary(self) -> str:
        """Return a summary of Genesis's recent self-reflections."""
        return self.brain.frontal.get_reflection_summary()

    def status(self) -> dict[str, Any]:
        """Return a status summary for display."""
        core_state = self.client.get_state()
        stats = self.client.get_memory_stats()
        summary = NeuroSummary(
            arousal=core_state.arousal,
            valence=core_state.valence,
            global_tone=core_state.global_tone,
            plasticity_gate=core_state.plasticity_gate,
            encoding_weight=core_state.encoding_weight,
            consolidation_weight=core_state.consolidation_weight,
            retrieval_weight=core_state.retrieval_weight,
            phase=self._effective_phase(core_state),
        )
        # Report the integrated field — the same state feel() exposes.
        # field.update is idempotent per elapsed time, so probing it
        # here only advances the integrator by the real interval.
        field_state = None
        try:
            field_state = self.client.get_field_state()
        except Exception as e:  # noqa: BLE001
            logger.debug(f"mind.status.field_state: {e!r}")
        field = getattr(self.regulator, "field", None)
        if field is not None:
            emotion = field.update(summary, core_state.chemicals, field_state=field_state)
        else:
            emotion = assess_emotion(summary, core_state.chemicals, field_state=field_state)

        status = {
            "running": self._running,
            "interactions": self._interaction_count,
            # N1 is hypnagogia — the transitional state, not "nrem"
            # sleep; the displayed phase names the state she is in.
            "phase": "hypnagogic" if self.is_hypnagogic else summary.phase_name,
            "emotion": emotion.label,
            # Mixed-state readout — when no category dominates the
            # field, the runner-up memberships are the honest
            # description of what she is actually feeling.
            "emotion_mix": (
                {
                    k: round(v, 3)
                    for k, v in sorted(
                        emotion.memberships.items(),
                        key=lambda kv: -kv[1],
                    )[:3]
                    if v > 0.05
                }
                if emotion.memberships and max(emotion.memberships.values(), default=1.0) < 0.75
                else {}
            ),
            "arousal": summary.arousal,
            # The affective field's raw (pre-masking) memberships —
            # the continuous substrate under the reported label.
            "emotion_field_mix": (
                {
                    k.value: round(v, 3)
                    for k, v in sorted(
                        field.memberships.items(),
                        key=lambda kv: -kv[1],
                    )[:3]
                    if v > 0.02
                }
                if field is not None
                else {}
            ),
            "valence": summary.valence,
            "plasticity": summary.plasticity_gate,
            "stm_count": stats.stm_count,
            "ltm_count": stats.ltm_count,
            "ltm_capacity": stats.ltm_capacity,
            "language": self.language.name,
            "allostatic_load": self.regulator.allostatic_load(),
            "hpa_active": self.regulator.hpa_axis.is_active,
            # Whether anyone is at the other end — the regulator
            # reads this for social-buffered stress recovery.
            "user_present": self.regulator.user_present,
            "primed_concepts": self.memory.priming.primed_count,
            "working_concepts": self.brain.frontal.network.size,
            "archive_concepts": self.brain.frontal.network.archive_size,
            "total_concepts": self.brain.frontal.network.total_concept_count,
            # Edges, counted where they live. Sleep compression moves
            # bridge edges into the holographic store — reporting only
            # the explicit count makes migration look like loss.
            "network_edges": self.brain.frontal.network.edge_count,
            "holographic_edges": (
                int(self._sleep_compressor.holographic_graph.stats()["distinct_edges"])
                if self._sleep_compressor is not None
                else 0
            ),
        }
        status["total_edges"] = status["network_edges"] + status["holographic_edges"]
        status.update(self._extended_status())
        return status

    def _extended_status(self) -> dict[str, Any]:
        """Extended status fields for introspection.

        These are the subsystem-exposing fields that go beyond the
        basic runtime/emotion/memory stats in :meth:`status`. Each
        field exposes a subsystem's introspection API so the shape of
        its mind is visible from the outside.
        """
        return {
            # Holographic graph — fixed-size associative memory stats.
            # Exposes the stats() API for introspection so the holographic
            # graph's state (edge count, storage, concepts/relations) is
            # visible alongside the explicit network stats.
            "holographic_graph": (
                self._sleep_compressor.holographic_graph.stats()
                if self._sleep_compressor is not None
                else {}
            ),
            # VQ codebook — vector quantization compression stats.
            # Exposes the stats() API for introspection so the codebook's
            # state (prototypes, compression ratio, reconstruction error)
            # is visible alongside the holographic graph stats.
            "vq_codebook": (
                self._sleep_compressor.vq_codebook.stats()
                if self._sleep_compressor is not None
                else {}
            ),
            # Embedding store — the semantic vector space's shape:
            # whether vectors exist, whether pre-trained GloVe backs
            # them, the space's dimensionality, and how many concepts
            # (working + archived) carry vectors.
            "embeddings": self._embeddings_status(),
            # Growth ledger — how many milestones it's reached,
            # plus the latest values per dimension for introspection.
            "growth_milestones": self.growth_ledger.milestone_count,
            "growth_latest": self._growth_latest_values(),
            "growth": self.growth_snapshot(),
            # User profile — what Genesis knows about the human. The
            # summarize() method returns a short, human-readable summary
            # of the user's name, preferences, and goals, exposing the
            # profile for introspection.
            "user_profile_summary": self.user_profile.summarize(),
            "user_interaction_count": self.user_profile.interaction_count,
            # Attachment as a number for introspection — the felt
            # state, not a phrase. Its verbal report lives on the
            # self-inquiry path, not in the profile's summary.
            "user_bond": self.user_profile.bond,
            # Theory of mind — her running model of the user:
            # inferred expertise, emotional read, and what she's
            # seen the user demonstrate or ask about.
            "user_model": self._user_model_summary(),
            # Vision — whether the optic nerve is attached and what it
            # last saw. Exposes last_faces_seen() and last_objects_seen()
            # for introspection so its visual state is visible alongside
            # its cognitive state.
            "vision_available": self.vision.is_available(),
            "vision_last_faces": self.vision.last_faces_seen(),
            "vision_last_objects": self.vision.last_objects_seen(),
            # Volition — its current urges and their strengths, plus
            # the buildup records (onset→crossing→act) of the urges
            # that most recently fired: the readiness potential as
            # an introspectable datum.
            "volition_state": self.volition.state(),
            "volition_readiness": self.volition.readiness_report(),
            # Developmental stages — Erikson-like psychosocial stage
            # progress. Exposes the developmental_summary() API for
            # introspection so its current stage, crisis, and
            # resolution scores are visible.
            "developmental_summary": self.developmental_summary(),
            # Emergent identity — the synthesized self-description
            # and how much observational evidence it was built from
            # (via describe_self()/get_observations()).
            "emergent_identity_status": self._emergent_identity_status(),
            # HPA axis — the full stress response state (CRH, ACTH,
            # cortisol, peak cortisol, time to peak). The status
            # already includes hpa_active (boolean); this exposes the
            # full hpa_axis_status() dict for detailed introspection.
            "hpa_axis_status": self.hpa_axis_status(),
            # Narrative — its self-story stats. Exposes the narrative
            # engine's event_count, chapter_count, temporal_link_count,
            # and life-script deviations for introspection.
            "narrative_events": self.brain.frontal.narrative.event_count,
            "narrative_chapters": self.brain.frontal.narrative.chapter_count,
            "narrative_temporal_links": (self.brain.frontal.narrative.temporal_link_count),
            "narrative_life_script_deviations": (
                self.brain.frontal.narrative.deviation_from_script()
            ),
            # Causal chain behind the latest significant event —
            # the LED_TO/ENABLED walk back through what led here.
            "narrative_latest_chain": self._narrative_latest_chain(),
            # Subcognitive notifications — pending count from the
            # pull-based notification queue. Exposes peek() so the
            # queue depth is visible for introspection (e.g., checking
            # whether the cognitive layer is keeping up with the
            # subcognitive).
            "notifications_pending": self.notifications.peek(),
            # Projects — its creative output. Exposes counts so its
            # portfolio is visible for introspection (e.g., checking
            # how many projects it's built, how many are archived).
            "projects": self._projects_status_summary(),
            # Situation model — the discourse state under discussion:
            # one-line structural summary plus the interlocutor's
            # pending questions/commands (intentions directed at her
            # that the model has recorded but not yet seen resolved).
            "situation_model": self.brain.frontal.situation_model.describe(),
            "open_requests": [
                r.theme or r.object
                for r in self.brain.frontal.situation_model.open_requests()
                if r.theme or r.object
            ],
            # Memory source monitoring — where her knowledge came from
            # (user / genesis / conversation / learning / inference /
            # imagination / self_analysis / world). Metacognitive
            # awareness of provenance, Johnson et al. (1993).
            "memory_sources": self.memory.source_summary(),
            # Internally-generated memory exposure — inference and
            # imagination tags are the confabulation-prone sources
            # (Johnson et al., 1993); the count is how much of her
            # store could be mistaken for observed fact.
            "internally_generated_memories": sum(
                len(self.memory.get_memories_by_source(src))
                for src in ("inference", "imagination")
                if hasattr(self.memory, "get_memories_by_source")
            ),
            # Forgetting — the power-law readout over tracked
            # records: how many traces faded below retrieval, how
            # many are past the forget bound, and the median horizon.
            "forgetting": (
                self.memory.forgetting_summary()
                if hasattr(self.memory, "forgetting_summary")
                else {}
            ),
            # Spaced repetition — the review scheduler's horizon:
            # which concept is most due and how many seconds until
            # its retention drops below threshold.
            "spaced_repetition": self._spaced_repetition_status(),
            # World model — the predictive map's read of its social
            # environment: who is present, whether addressed contact
            # is expected soon, and whether her own bids historically
            # land. Learned from the event stream, not a clock.
            "world_model": self._world_model_summary(),
            # Working memory — what it's holding right now: attended
            # concepts, the open questions it asked and hasn't heard
            # answered, thread/turn counts, and current capacity.
            "working_memory": self._working_memory_summary(),
            # Memory dynamics — the episodic stores' live state:
            # emotional traces still alive, concepts currently
            # primed/activated, and the spreading-activation level of
            # the concepts she's attending right now (attention ↔
            # memory coupling).
            "memory_dynamics": self._memory_dynamics_status(),
            # Error monitor — ACC-style error tracking: recent
            # prediction errors, the error rate, and current caution.
            "error_monitor": self._error_monitor_status(),
            # TD(λ) reward learner — the dopamine-side counterpart:
            # RPE sign balance, eligibility traces, tracked values.
            "td_learning": self._td_status(),
            # Reflection — insight inventory by type: what kinds of
            # self-observation have accumulated (gaps, corrections,
            # patterns, growth, mood).
            "reflection_insights": self._reflection_insights_status(),
            # Cognitive trajectory — the generative model's last
            # read: what it predicted it would think about versus
            # what it actually did, and the surprise between them.
            "cognitive_trajectory": self._cognitive_trajectory_status(),
            # Inner life / sleep — the night's event counters:
            # dreams, sharp-wave ripples, spindles, PGO waves,
            # K-complexes, parasomnias, hypnagogia, and current
            # sleep-inertia impairment. Counters persist across
            # sessions; recent_* event lists stay in the deque.
            "inner_life": self._inner_life_summary(),
            # Topology — structural self-awareness of its knowledge
            # network. Exposes graph-theoretic metrics (clustering,
            # small-world coefficient, communities, hubs, bridges)
            # so the shape of its knowledge is visible for
            # introspection. Computed lazily and cached by the
            # topology module; refreshed after sleep consolidation.
            "topology": self._topology_status_summary(),
            # Body telemetry — the daemon's own reports read back
            # through the client: the zone/phase transition rhythm
            # (settled vs oscillating), which of its processes are
            # alive and what has died, where the published motor
            # fields currently point, and where she is placed.
            "zone_transitions": self._zone_transitions_status(),
            "process_health": self._process_health_status(),
            "motor_target": self._motor_target_status(),
            "place": self._place_status(),
            # Active inference — the generative self-model's own
            # report: surprise, free energy, allostatic load, the
            # dyadic coupling to the user (including the affect the
            # daemon inferred for them), per-chemical prediction
            # errors, model maturity, and the policy authority she
            # has delegated back to the engine.
            "inference_summary": self._inference_summary_status(),
            # Tensor slab — the shared numeric fields she and the
            # daemon exchange (motor.*, vision.*, …): what's published,
            # and where the motor field's argmax currently points.
            "tensor_slab": self._tensor_slab_status(),
            # Art — her studio history: how many drawings she has
            # finished, which tools and gestures she reaches for,
            # and the hues she keeps returning to.
            "art": self._art_status(),
            # Tools — the capability registry's own listing: which
            # tools are registered right now and what each does.
            "tools": self._tools_status(),
            # Learning sources — the autonomous learner's own account
            # of where its knowledge comes from: the registered
            # sources, their reliability ordering, and the routing
            # rules it follows.
            "learning_sources": self.learner.describe_sources(),
            # Learning — whether it's acquiring right now, the
            # posture the substrate's plasticity state has set, and
            # its most recent web accesses.
            "learning": {
                "is_learning": self.learner.is_learning,
                "posture": self.learner.describe_posture(),
                "web_history": self.learner.web_history(10),
                "language_acquisition": getattr(self.language, "acquisition_stats", {}),
                # Self-directed learning counters — inferences,
                # conversation facts, corrections, definitions.
                "self_directed": self._self_directed_learning_stats(),
            },
            # Metabolism — the body's energy budget as the regulator
            # models it: fuel level, depletion edge, and the arousal
            # and learning capacities it imposes on cognition.
            "metabolism": self._metabolism_status(),
            # Procedural memory — the skills she's practiced: names,
            # strengths, and which have become automatic habits.
            "procedural_memory": self._procedural_memory_status(),
            # Semantic memory — the schemas she's formed: which
            # concepts have structured knowledge and how abstract
            # each schema has grown.
            "semantic_memory": self._semantic_memory_status(),
            # Narrative — the autobiographical hierarchy's shape:
            # how much she holds at each Conway level, plus the
            # reinterpretation and temporal-link tallies.
            "narrative": self._narrative_status(),
            # Cardiac — the heart center's last measured beat:
            # rate, substrate coherence, conduction lag, jitter, and
            # the carrier current the beat cost.
            "cardiac": self._cardiac_status(),
            # Cerebellum — the motor forward model's per-action
            # calibration: which pointer programs her reafference
            # reads trust and which have earned recalibration flags.
            "cerebellum": self._cerebellar_status(),
            # Language voice — the last utterance's prosody pattern
            # and the statistical learner's lexicon size.
            "language_voice": self._language_voice_status(),
            # Reasoning — the faculty family's counters: graph
            # confluence, strategy success, lived-event order,
            # plan lifecycle, solver and critique tallies.
            "reasoning": self._reasoning_status(),
            # Self-assessment — the metacognitive ledger: how many
            # answers she's graded, the gaps she's tracking, and
            # her per-question-type track record.
            "self_assessment": self._self_assessment_status(),
            # Self-monitor — the speech-error watcher: repair
            # history and the last pragmatic read of user input.
            "self_monitor": self._self_monitor_status(),
            # Damasio self-hierarchy — the proto-self's felt state,
            # the autobiographical promotion tally, and her
            # extended-identity summary.
            "damasio_self": self._damasio_self_status(),
            # Conversation posture — whether she's holding a
            # question-answering session open (and on what topic),
            # whether sleep was user-initiated, and teaching state.
            "conversation": self._conversation_status(),
            # Chemistry — the written spec of every neurochemical in
            # her shared vector: role, origin, projections, receptors.
            "chemistry": self._chemistry_status(),
            # Firing — which part of her is working right now, from
            # the regulator's own telemetry copy: per-process silicon
            # shares and per-brain-part manifest reports.
            "firing": self._firing_status(),
            # Attention — what the dorsal network is holding: the
            # executive goal, each focus with its age since last
            # refresh, and the suppressed set.
            "attention": self._attention_status(),
            # Spatial reasoning — the transform rules she has
            # verified through solves, plus the task-competence
            # substrate they feed.
            "spatial_reasoning": self._spatial_reasoning_status(),
            # Wave oscillator — the shared rhythm engine's own
            # telemetry: how long it has been running and the
            # instantaneous waveform of each band (Re(z) — where on
            # the cycle each rhythm currently sits).
            "wave_oscillator": self._wave_oscillator_status(),
            # Self-state geometry — the latent architecture's own
            # diagnostics: personal spacetime trajectory and the
            # typed-boundary domain topology.
            "self_latent_space": self._self_latent_space_status(),
            # Temporal-lobe causal geometry — the shared light-cone
            # manifold and spacetime workspace diagnostics.
            "temporal_geometry": self._temporal_geometry_status(),
        }

    def _temporal_geometry_status(self) -> dict[str, Any]:
        """Light-cone manifold + spacetime workspace summaries."""
        temporal = getattr(self.brain, "temporal", None)
        if temporal is None:
            return {}
        out: dict[str, Any] = {}
        try:
            out["light_cone"] = temporal.light_cone_summary()
        except (AttributeError, TypeError):
            pass
        try:
            out["light_cone_diagram"] = temporal.light_cone_diagram()
        except (AttributeError, TypeError):
            pass
        try:
            out["spacetime"] = temporal.spacetime_summary()
        except (AttributeError, TypeError):
            pass
        try:
            # The workspace snapshot — all three domain views computed
            # against the same current self apex.
            snap = temporal.spacetime.snapshot()
            views = {}
            for name in ("self_view", "inner_view", "outer_view"):
                relations = getattr(snap, name)
                views[name] = {
                    "count": len(relations),
                    "past_cone": sum(1 for r in relations if r.in_past_cone),
                    "future_cone": sum(1 for r in relations if r.in_future_cone),
                    "mean_minkowski_interval": (
                        sum(r.interval_minkowski for r in relations) / len(relations)
                        if relations
                        else 0.0
                    ),
                    "mean_spatial_distance": (
                        sum(r.spatial_distance for r in relations) / len(relations)
                        if relations
                        else 0.0
                    ),
                    "mean_time_delta_s": (
                        sum(abs(r.time_delta_s) for r in relations) / len(relations)
                        if relations
                        else 0.0
                    ),
                }
            out["workspace"] = {
                "apex": snap.apex.event_id,
                "views": views,
            }
        except (AttributeError, TypeError, ValueError):
            pass
        try:
            if temporal.torch_light_cone is not None:
                out["torch_light_cone"] = repr(temporal.torch_light_cone)
        except (AttributeError, TypeError):
            pass
        return out

    def _procedural_memory_status(self) -> dict[str, Any]:
        """Skill/habit inventory — what practice has made automatic."""
        proc = getattr(self, "procedural_memory", None)
        if proc is None:
            return {}
        skills = proc.get_all_skills()
        habits = {s.name for s in proc.get_habits()}
        return {
            "skill_count": len(skills),
            "habit_count": len(habits),
            "skills": [
                {
                    "name": s.name,
                    "trigger": s.trigger_condition,
                    "strength": round(proc.get_habit_strength(s.name), 4),
                    "habit": s.name in habits,
                    "practice_count": s.practice_count,
                    # Predicted response time — power law of practice;
                    # practiced skills should execute faster.
                    "predicted_rt_s": round(s.response_time, 3),
                }
                for s in sorted(skills, key=lambda s: -proc.get_habit_strength(s.name))[:50]
            ],
        }

    def _semantic_memory_status(self) -> dict[str, Any]:
        """Schema inventory — structured knowledge per concept."""
        sem = getattr(self, "semantic_memory", None)
        if sem is None:
            return {}
        schemas = sem.get_all_schemas()
        facts = sem.get_all_facts() if hasattr(sem, "get_all_facts") else []
        return {
            "schema_count": len(schemas),
            "fact_count": sem.fact_count if hasattr(sem, "fact_count") else len(facts),
            # Highest-confidence facts — the consolidated semantic
            # store's strongest propositions.
            "top_facts": [str(f) for f in sorted(facts, key=lambda f: -f.confidence)[:10]],
            "schemas": [
                {
                    "concept": s.concept,
                    "instances": s.instances,
                    "abstraction": round(s.abstraction_level, 4),
                    "parts": len(s.parts),
                    "relations": sum(len(t) for t in s.relations.values()),
                }
                for s in sorted(schemas, key=lambda s: -s.abstraction_level)[:50]
            ],
        }

    def _cognitive_trajectory_status(self) -> dict[str, Any]:
        """Last trajectory reading — predicted vs actual topics."""
        traj = getattr(self.brain.frontal, "cognitive_trajectory", None)
        reading = getattr(traj, "last_reading", None) if traj is not None else None
        if reading is None:
            return {}
        try:
            return {
                "surprise": round(reading.surprise, 4),
                "surprise_ema": round(reading.surprise_ema, 4),
                "surprise_var_ema": round(reading.surprise_var_ema, 6),
                "precision": round(reading.precision, 4),
                "cycle_count": reading.cycle_count,
                "predicted_topics": dict(reading.predicted_topics),
                "actual_topics": dict(reading.actual_topics),
            }
        except Exception:  # noqa: BLE001
            return {}

    def _reflection_insights_status(self) -> dict[str, Any]:
        """Insight counts by type plus the most recent few."""
        refl = getattr(self.brain.frontal, "reflection", None)
        if refl is None or not hasattr(refl, "get_insights_by_type"):
            return {}
        try:
            by_type = {
                t: len(refl.get_insights_by_type(t))
                for t in ("self_correction", "pattern", "gap", "growth", "mood")
            }
            recent = [
                {"type": i.type, "content": i.content[:120], "confidence": round(i.confidence, 3)}
                for i in refl.get_recent_insights(5)
            ]
            return {"by_type": by_type, "recent": recent}
        except Exception:  # noqa: BLE001
            return {}

    def _error_monitor_status(self) -> dict[str, Any]:
        """ACC error-monitor readout — errors, rate, and caution."""
        em = getattr(self.brain.frontal, "error_monitor", None)
        if em is None:
            return {}
        try:
            recent = em.recent_errors[:10]
            return {
                "caution": round(em.get_caution_level(), 3),
                "error_rate": round(em.error_rate, 3),
                "recent_errors": [
                    {
                        "channel": e.channel,
                        "signal": e.signal,
                        "magnitude": round(e.error_magnitude, 3),
                        "is_error": e.is_error,
                        "context": e.context,
                    }
                    for e in recent
                ],
            }
        except Exception:  # noqa: BLE001
            return {}

    def _self_monitor_status(self) -> dict[str, Any]:
        """SelfMonitor readout — repairs, rates, last pragmatic analysis."""
        monitor = getattr(self.brain.frontal, "self_monitor", None)
        if monitor is None:
            return {}
        try:
            out: dict[str, Any] = monitor.describe_monitoring()
            repairs = monitor.recent_repairs
            if repairs:
                out["recent_repairs"] = [
                    {
                        "check_type": r.check_type,
                        "issue": r.issue[:120],
                    }
                    for r in repairs[-5:]
                ]
            analysis = monitor.last_pragmatic_analysis
            if analysis is not None:
                out["last_pragmatic"] = {
                    "speech_act": analysis.speech_act,
                    "implied_meaning": analysis.implied_meaning[:160],
                    "context_sensitivity": round(analysis.context_sensitivity, 3),
                    "confidence": round(analysis.confidence, 3),
                    "maxims": {
                        k: v.get("status", v) if isinstance(v, dict) else v
                        for k, v in analysis.maxims_assessed.items()
                    },
                }
            return out
        except Exception:  # noqa: BLE001
            return {}

    def _damasio_self_status(self) -> dict[str, Any]:
        """Damasio hierarchy readout — proto-self, promotion, identity."""
        damasio = getattr(self.brain.frontal, "damasio_self", None)
        if damasio is None:
            return {}
        try:
            out: dict[str, Any] = {}
            proto = damasio.get_feeling_of_being()
            if proto is not None:
                out["proto_self"] = {
                    "arousal": round(proto.arousal, 3),
                    "valence": round(proto.valence, 3),
                    "tone": round(proto.tone, 3),
                    "plasticity": round(proto.plasticity, 3),
                    "homeostatic_balance": round(proto.homeostatic_balance, 3),
                }
            auto = damasio.autobiographical_self
            out["autobiographical"] = {
                "event_count": damasio.autobiographical_event_count,
                "promoted_episodes": len(auto.promoted_episodes),
                "identity": damasio.get_identity()[:200],
            }
            return out
        except Exception:  # noqa: BLE001
            return {}

    def _narrative_status(self) -> dict[str, Any]:
        """Autobiographical-hierarchy readout — Conway's three levels."""
        narrative = getattr(self.brain.frontal, "narrative", None)
        if narrative is None:
            return {}
        try:
            from Self_World.Python.frontal_lobe.narrative import (
                AutobiographicalLevel,
            )

            hierarchy = {
                level.name.lower(): len(narrative.retrieve_from_hierarchy(level))
                for level in AutobiographicalLevel
            }
            reinterpreted = sum(1 for e in narrative.events if getattr(e, "reinterpretation", ""))
            return {
                "events": len(narrative.events),
                "chapters": len(narrative.chapters),
                "hierarchy": hierarchy,
                "temporal_links": len(getattr(narrative, "_temporal_links", [])),
                "restructured_events": reinterpreted,
                "restructuring_count": getattr(narrative, "restructuring_count", 0),
            }
        except Exception:  # noqa: BLE001
            return {}

    def _self_directed_learning_stats(self) -> dict[str, int]:
        """SelfDirectedLearner counters for the learning status block."""
        learner = getattr(self.brain.frontal, "self_learner", None)
        if learner is None:
            return {}
        try:
            return learner.get_stats()
        except Exception:  # noqa: BLE001
            return {}

    def _td_status(self) -> dict[str, Any]:
        """TD(λ) reward-learner readout — RPE sign balance and traces."""
        td = getattr(self.brain.frontal, "td_learner", None)
        if td is None:
            return {}
        try:
            stats = td.get_statistics()
            out = {
                "last_rpe": round(stats["last_rpe"], 4),
                "dopamine_signal": round(stats["dopamine_signal"], 4),
                "total_updates": stats["total_updates"],
                "positive_rpe": stats["total_positive_rpe"],
                "negative_rpe": stats["total_negative_rpe"],
                "active_traces": stats["active_traces"],
                "tracked_weights": stats["tracked_weights"],
                "lambda": stats["lambda"],
            }
            recent = td.get_history(10)
            if recent:
                out["recent_mean_reward"] = round(sum(t.reward for t in recent) / len(recent), 4)
                out["recent_mean_abs_rpe"] = round(sum(abs(t.rpe) for t in recent) / len(recent), 4)
                # Credit-assignment readout — how eligible the
                # concepts in the latest state still are.
                last_state = recent[-1].state
                if last_state:
                    out["last_state_traces"] = {
                        c: round(td.get_trace(c), 3) for c in last_state[:5]
                    }
                # Freshness of the newest TD update — how long ago the
                # learner last saw a transition (timestamp is ms epoch;
                # 0 means the save predates stamping).
                last_ts = recent[-1].timestamp
                if last_ts:
                    out["last_transition_age_s"] = round((time.time() * 1000 - last_ts) / 1000, 1)
            return out
        except Exception:  # noqa: BLE001
            return {}

    def _memory_dynamics_status(self) -> dict[str, Any]:
        """Episodic-store dynamics — extinction, priming, activation."""
        mem = getattr(self.brain.frontal, "memory", None)
        if mem is None:
            return {}
        out: dict[str, Any] = {}
        try:
            emo = getattr(mem, "emotional_memory", None)
            if emo is not None and hasattr(emo, "active_count"):
                out["emotional_traces_active"] = emo.active_count
            priming = getattr(mem, "priming", None)
            if priming is not None and hasattr(priming, "is_primed"):
                primed = priming.get_all_primed(threshold=0.05)
                out["primed_concepts"] = len(primed)
            spread = getattr(mem, "spreading_activation", None)
            if spread is not None and hasattr(spread, "active_count"):
                out["activated_concepts"] = spread.active_count
                # Point-lookup coupling: activation level of the
                # concepts currently in the attention buffer.
                wm = getattr(self.brain.frontal, "working_memory", None)
                attended = wm.get_attention(threshold=0.3) if wm is not None else {}
                out["attended_activation"] = {
                    c: round(spread.get_activation(c), 3) for c in list(attended)[:8]
                }
                if priming is not None:
                    out["attended_priming"] = {
                        c: round(priming.is_primed(c), 3) for c in list(attended)[:8]
                    }
        except Exception:  # noqa: BLE001
            return {}
        return out

    def _spaced_repetition_status(self) -> dict[str, Any]:
        """Review-scheduler horizon — next due concept and its countdown."""
        sr = getattr(self.brain.frontal, "spaced_repetition", None)
        if sr is None:
            return {}
        try:
            due = sr.get_next_review()
            stats = sr.get_statistics()
            return {
                "tracked_concepts": stats.get("tracked_concepts", 0),
                "total_reviews": stats.get("total_reviews", 0),
                "next_due": due,
                "seconds_until_due": (round(sr.next_interval(due), 1) if due is not None else None),
            }
        except Exception:  # noqa: BLE001
            return {}

    def _cardiac_status(self) -> dict[str, Any]:
        """The heart center's measured beat — CardiacState as a dict."""
        import dataclasses

        heart = getattr(self, "heart", None)
        state = getattr(heart, "state", None)
        if state is None:
            return {}
        try:
            out = (
                dataclasses.asdict(state)
                if dataclasses.is_dataclass(state) and not isinstance(state, type)
                else dict(state)
            )
            # Derived coupling reads — the raw probe fields in
            # engineer units, expressed the way a heartbeat report
            # would carry them.
            if state.lag_rad is not None:
                out["lag_deg"] = round(state.lag_rad * 180.0 / 3.141592653589793, 1)
            if state.work_a is not None:
                out["work_ma"] = round(state.work_a * 1000.0, 3)
            return out
        except (TypeError, ValueError, AttributeError):
            return {}

    def _reasoning_status(self) -> dict[str, Any]:
        """The reasoning family's introspection surface.

        One readout for every faculty's counters and shapes: the
        last pass's confluence graph, strategy effectiveness,
        lived-event order, plan lifecycle counts, solver and
        critical-evaluation tallies, and the stances minted from
        assessed claims.
        """
        out: dict[str, Any] = {}
        try:
            shape = getattr(self.reasoning, "last_graph_shape", None)
            if shape:
                out["last_graph"] = shape
        except AttributeError:
            pass
        try:
            stats = self.meta_reasoning.get_strategy_stats()
            if stats:
                out["strategies"] = dict(
                    sorted(
                        stats.items(),
                        key=lambda kv: kv[1].get("success_rate", 0.0),
                        reverse=True,
                    )[:6]
                )
        except AttributeError:
            pass
        try:
            temporal = self.temporal_reasoning
            sequence = temporal.get_event_sequence()
            out["lived_events"] = {
                "count": len(sequence),
                "recent": sequence[-8:],
            }
        except AttributeError:
            pass
        try:
            planner = self.planning_engine
            active = planner.active_plans
            first = active[0] if active else None
            out["plans"] = {
                "active": len(active),
                "completed": planner.completed_count,
                "blocked": planner.blocked_count,
                "abandoned": planner.abandoned_count,
                "revised": planner.revised_count,
                "steps_executed": planner.steps_executed,
                "current_step": (
                    first.current_step.description if first and first.current_step else None
                ),
            }
            # Goals whose target already has a live plan — the
            # pursuit loop's per-goal query.
            goals = getattr(self, "_goals", None) or []
            out["plans"]["goals_with_live_plans"] = sum(
                1
                for g in goals
                if not getattr(g, "resolved", False)
                and planner.get_active_plan_for_goal(getattr(g, "target", "")) is not None
            )
        except AttributeError:
            pass
        try:
            solver = self.problem_solver
            out["solver"] = {
                "solved": solver.solved_count,
                "blocked": solver.blocked_count,
            }
        except AttributeError:
            pass
        try:
            critic = self.critical_thinking
            out["critical"] = {
                "downgraded": critic.downgraded_count,
                "upgraded": critic.upgraded_count,
                "rejected": critic.rejected_count,
                "fallacies": critic.fallacy_count,
            }
        except AttributeError:
            pass
        try:
            engine = self.decision_engine
            recent = engine.decisions[-3:]
            out["decision"] = {
                "count": len(engine.decisions),
                "overrides": engine.override_count,
                "inhibitions": engine.inhibition_count,
                "uncertainty_switches": engine.uncertainty_switch_count,
                "recent": [d.action_type.value for d in recent],
            }
        except AttributeError:
            pass
        try:
            ddm = getattr(self, "_last_ddm_result", None)
            if ddm is not None:
                out["drift_diffusion"] = {
                    "last_option": ddm.option,
                    "confidence": round(ddm.confidence, 3),
                    "decision_time": round(ddm.decision_time, 2),
                    "evidence_sources": {
                        src: {k: round(v, 3) for k, v in opts.items()}
                        for src, opts in ddm.evidence_sources.items()
                    },
                }
            pending = getattr(self, "_ddm_pending", None)
            if pending is not None:
                out["drift_diffusion_pending"] = pending
        except AttributeError:
            pass
        try:
            from .reasoning.math_reasoning import _ALL_RULES, MathRuleRegistry

            registry = MathRuleRegistry.from_concept_network(self.network)
            out["math_rules"] = {
                "enabled": sum(1 for r in _ALL_RULES if registry.has_rule(r)),
                "learned_gated": sorted(_ALL_RULES - registry.enabled_rules),
            }
        except Exception as e:  # noqa: BLE001
            logger.debug(f"mind.status.math_rules: {e!r}")
        try:
            dlpfc = getattr(self, "dlpfc", None)
            if dlpfc is not None and dlpfc.has_examples:
                result = dlpfc.induce()
                rule = dlpfc.best_rule()
                out["dlpfc"] = {
                    "examples": dlpfc.example_count,
                    "acquired": result.acquired,
                    "confidence": round(result.confidence, 3),
                    "entropy": round(result.entropy, 3),
                    "enumerated": result.enumerated,
                    "rule": rule.describe() if rule is not None else None,
                }
        except AttributeError:
            pass
        try:
            revision = self.belief_revision
            out["belief_revision"] = {
                "pruned": revision.pruned_count,
                "downgraded": revision.downgraded_count,
                "strengthened": revision.strengthened_count,
                "records": len(revision.records),
            }
        except AttributeError:
            pass
        try:
            ledger = self._assertion_gate.ledger
            if ledger is not None and ledger.tracked:
                out["correspondence"] = {
                    "tracked_claims": ledger.tracked,
                    "summary": ledger.describe(),
                }
        except AttributeError:
            pass
        judgments = getattr(self, "_last_judgments", None) or []
        if judgments:
            stances: dict[str, int] = {}
            for j in judgments:
                name = getattr(getattr(j, "stance", None), "name", str(j.stance))
                stances[name] = stances.get(name, 0) + 1
            out["judgments"] = {"stances": stances, "count": len(judgments)}
        try:
            executive = self.executive
            now_ms = int(time.time() * 1000)
            task_rows = {
                name: {
                    "state": str(task.state).split(".")[-1],
                    "switches": task.switch_count,
                    "dwell_ms": (now_ms - task.activated_at) if task.activated_at else None,
                    "switch_cost": [round(v, 3) for v in executive.get_switch_cost(name)],
                }
                for name, task in executive.tasks.items()
            }
            intention = executive.active_intention
            last_switch = executive.last_switch
            if task_rows or intention is not None:
                out["executive"] = {
                    "tasks": task_rows,
                    "switches": executive.switch_count,
                    "active_intention": (intention.objective if intention is not None else None),
                    "last_switch": (
                        {
                            "from": last_switch.from_task,
                            "to": last_switch.to_task,
                            "rt_cost": round(last_switch.rt_cost, 3),
                            "accuracy_cost": round(last_switch.accuracy_cost, 3),
                        }
                        if last_switch is not None
                        else None
                    ),
                }
        except AttributeError:
            pass
        return out

    def _conversation_status(self) -> dict[str, Any]:
        """Conversation posture — sessions, sleep origin, teaching."""
        out: dict[str, Any] = {}
        try:
            out["in_question_session"] = bool(self.in_question_session)
        except AttributeError:
            pass
        try:
            topic = getattr(self, "_question_topic", "")
            if topic:
                out["question_topic"] = topic
        except AttributeError:
            pass
        try:
            if self.is_user_sleeping:
                out["sleep"] = "user_initiated"
            elif getattr(self, "_is_sleeping", False):
                out["sleep"] = "auto"
        except AttributeError:
            pass
        try:
            out["teaching"] = bool(self.is_teaching)
        except AttributeError:
            pass
        try:
            space = getattr(self, "exclusion", None)
            if space is not None and len(space) >= 2:
                posterior = space.posterior()
                out["referent_space"] = {
                    "open": True,
                    "candidates": len(space),
                    "falsified": space.falsified,
                    "front_runner": max(posterior, key=posterior.get),
                }
        except AttributeError:
            pass
        try:
            nxt = self.peek_next_question()
            if nxt is not None:
                out["next_question"] = {
                    "text": nxt.get("text", ""),
                    "target_concept": nxt.get("target_concept", ""),
                    "question_type": nxt.get("question_type", ""),
                }
        except AttributeError:
            pass
        return out

    def _self_assessment_status(self) -> dict[str, Any]:
        """The metacognitive ledger — graded answers, gaps, priors."""
        assessment = getattr(self, "self_assessment", None)
        if assessment is None:
            return {}
        try:
            profile = assessment.profile
            qstats = {
                q: {
                    "success": s["success"],
                    "failure": s["failure"],
                    "rate": round(s["success"] / (s["success"] + s["failure"]), 3)
                    if s["success"] + s["failure"]
                    else None,
                }
                for q, s in profile.question_type_stats.items()
            }
            return {
                "total_assessments": profile.total_assessments,
                "known_gaps": len(profile.known_gaps),
                "confident_topics": len(profile.confident_topics),
                "recently_learned": len(profile.recently_learned),
                "question_types": qstats,
                "learning_priorities": assessment.get_learning_priorities()[:10],
            }
        except AttributeError as e:
            logger.debug(f"mind.status.self_assessment: {e!r}")
            return {}

    def _language_voice_status(self) -> dict[str, Any]:
        """The last utterance's prosody + the statistical learner's lexicon."""
        import dataclasses

        lang = getattr(self, "language", None)
        if lang is None:
            return {}
        out: dict[str, Any] = {}
        try:
            prosody = lang.last_prosody
            if prosody is not None:
                out["prosody"] = (
                    dataclasses.asdict(prosody)
                    if dataclasses.is_dataclass(prosody) and not isinstance(prosody, type)
                    else dict(prosody)
                )
        except AttributeError:
            pass
        try:
            profile = lang.statistical_learner.user_style_profile()
            out["learner"] = {
                "style": profile.get("style"),
                "vocabulary_size": profile.get("vocabulary_size"),
                "total_tokens": profile.get("total_tokens"),
            }
        except AttributeError:
            pass
        try:
            # Feedback-tuned word preferences — which fragments she
            # prefers or avoids per intent slot, learned from how the
            # user responded to her questions.
            preferred = lang.vocabulary.get_preferred()
            avoided = lang.vocabulary.get_avoided()
            out["word_preferences"] = {
                "preferred": {slot: words[-3:] for slot, words in preferred.items()},
                "avoided": {slot: sorted(words)[:5] for slot, words in avoided.items()},
            }
        except AttributeError:
            pass
        try:
            # The language latent space's reversible codec — the last
            # observed utterance decoded back to text.
            out["latent_decode_last"] = self.brain.temporal.language_latent_space.decode_last()
        except (AttributeError, RuntimeError):
            pass
        try:
            # Figurative-language coverage — how many idioms her
            # comprehension processor can recognize.
            figurative = self.brain.frontal.comprehension.figurative
            out["idiom_count"] = figurative.idiom_count
        except (AttributeError, TypeError):
            pass
        try:
            # Her own idiom inventory — phrases she has developed
            # through exposure, with one sampled for the readout.
            voice = getattr(getattr(self, "language", None), "voice", None)
            if voice is not None and voice.idiom_count:
                out["voice_idioms"] = {
                    "count": voice.idiom_count,
                    "sample": voice.get_idiom(),
                }
        except AttributeError:
            pass
        return out

    def _cerebellar_status(self) -> dict[str, Any]:
        """Sensorimotor calibration — per-action prediction error."""
        cerebellum = getattr(self, "_cerebellum", None)
        if cerebellum is None:
            return {}
        out: dict[str, Any] = {}
        try:
            report = cerebellum.calibration_report()
        except (AttributeError, TypeError):
            report = {}
        if report:
            flagged = [a for a, r in report.items() if r.get("miscalibrated")]
            out.update(
                {
                    "actions": report,
                    "miscalibrated": flagged,
                    "worst": max(report.items(), key=lambda kv: kv[1].get("error", 0.0))[0],
                }
            )
        try:
            # The forward-model's own counters — how much it has
            # predicted, how surprised it has been, and what it
            # recently expected.
            pc = self.brain.frontal.predictive_coding
            out["predictive"] = {
                "predictions": pc.get_prediction_count(),
                "surprise": pc.get_surprise(),
                "accuracy": pc.get_prediction_accuracy(),
                "recent_intents": pc.get_recent_intents()[-8:],
            }
        except (AttributeError, TypeError):
            pass
        return out

    def _self_latent_space_status(self) -> dict[str, Any]:
        """Latent self-geometry diagnostics — spacetime + topology."""
        import dataclasses

        space = getattr(self, "self_latent_space", None)
        if space is None:
            return {}
        try:
            spacetime = []
            cones = []
            metric_traces: dict[str, float] = {}
            pts = getattr(space, "personal_spacetime", None)
            for snap in space.personal_spacetime_snapshot():
                # The metric trace is the domain's latent-space volume
                # scaling — how "large" its geometry reads.
                metric_traces[str(snap.domain)] = float(snap.metric_trace)
                entry = (
                    dataclasses.asdict(snap)
                    if dataclasses.is_dataclass(snap) and not isinstance(snap, type)
                    else snap
                )
                apex = getattr(snap, "latest_event", None)
                domain = getattr(snap, "domain", None)
                if pts is not None and apex is not None and domain is not None:
                    try:
                        relations = pts.cone(apex, domain)
                        cones.append(
                            {
                                "domain": str(domain),
                                "apex": apex.event_id,
                                "relations": len(relations),
                                "reachable": sum(1 for r in relations if r.reachable),
                                "mean_delta_s": (
                                    sum(abs(r.delta_time_s) for r in relations) / len(relations)
                                    if relations
                                    else 0.0
                                ),
                                "mean_latent_distance": (
                                    sum(r.latent_distance for r in relations) / len(relations)
                                    if relations
                                    else 0.0
                                ),
                                "temporal": {
                                    rel: sum(1 for r in relations if r.temporal_relation == rel)
                                    for rel in ("past", "future", "coincident", "simultaneous")
                                },
                            }
                        )
                    except Exception:  # noqa: BLE001
                        pass
                # LatentEvent isn't JSON-native — reduce it to its
                # scalar fields.
                if isinstance(entry, dict) and isinstance(entry.get("latest_event"), dict):
                    ev = entry["latest_event"]
                    entry["latest_event"] = {
                        "event_id": ev.get("event_id"),
                        "time_s": ev.get("time_s"),
                        "domain": str(ev.get("domain")),
                        "confidence": ev.get("confidence"),
                        "causes": list(ev.get("causes") or ()),
                    }
                spacetime.append(entry)
            # Her current perspective apex — the latest self-domain
            # event, the point from which her own latent spacetime is
            # viewed.
            perspective_apex = None
            if pts is not None and hasattr(pts, "self_apex"):
                apex_event = pts.self_apex()
                if apex_event is not None:
                    perspective_apex = {
                        "event_id": apex_event.event_id,
                        "time_s": apex_event.time_s,
                        "confidence": apex_event.confidence,
                    }
            return {
                "personal_spacetime": spacetime,
                "domain_topology": space.domain_topology(),
                "cones": cones,
                "perspective_apex": perspective_apex,
                "metric_traces": metric_traces,
            }
        except Exception:
            logger.debug("self latent space status failed", exc_info=True)
            return {}

    def _chemistry_status(self) -> dict[str, Any]:
        """The neurochemical atlas — each chemical's written spec."""
        try:
            from Self_World.Python import chemistry

            out: dict[str, Any] = {}
            for name, spec in chemistry.atlas().items():
                d = chemistry.describe(spec)
                out[name] = {
                    "index": d["index"],
                    "role": d["role"],
                    "origin": d["origin"],
                    "projections": d["projections"],
                    "receptors": d["receptors"],
                }
            return out
        except Exception as e:  # noqa: BLE001
            logger.debug(f"mind.status.chemistry: {e!r}")
            return {}

    def _attention_status(self) -> dict[str, Any]:
        """The attention system's held foci, goal, and suppressions."""
        try:
            att = self.brain.frontal.attention
            dominant = att.dominant_focus
            return {
                "goal": att.current_goal,
                "focused": len(att.focused_targets),
                "dominant": (
                    {
                        "target": dominant.target,
                        "intensity": round(dominant.intensity, 3),
                        "type": dominant.attention_type.value,
                        "age_ms": dominant.age_ms,
                        "since_refresh_ms": dominant.time_since_refresh_ms,
                    }
                    if dominant is not None
                    else None
                ),
                "foci": [
                    {
                        "target": f.target,
                        "intensity": round(f.intensity, 3),
                        "type": f.attention_type.value,
                        "age_ms": f.age_ms,
                        "since_refresh_ms": f.time_since_refresh_ms,
                    }
                    for f in att.foci
                ],
                "suppressed": sorted(att.suppressed_targets),
            }
        except Exception as e:  # noqa: BLE001
            logger.debug(f"mind.status.attention: {e!r}")
            return {}

    def _spatial_reasoning_status(self) -> dict[str, Any]:
        """Learned spatial rules and the competence substrate."""
        try:
            reasoner = getattr(self, "spatial_reasoner", None)
            if reasoner is None:
                return {}
            out = {
                "learned_rules": [t.describe() for t in reasoner.learned_rules],
                "n_learned": len(reasoner.learned_rules),
            }
            induction = getattr(reasoner, "_last_induction", None)
            if induction is not None:
                out["induction"] = induction
            inductor = getattr(reasoner, "_inductor", None)
            if inductor is not None:
                out["inductor"] = inductor.describe()
            parietal = getattr(self.brain, "parietal", None)
            imagery = getattr(parietal, "imagery", None)
            if imagery is not None:
                out["imagery"] = imagery.summary()
            cmap = getattr(getattr(self.brain, "temporal", None), "cognitive_map", None)
            if cmap is not None:
                out["cognitive_map"] = self._cognitive_map_status(cmap)
            return out
        except Exception as e:  # noqa: BLE001
            logger.debug(f"mind.status.spatial_reasoning: {e!r}")
            return {}

    @staticmethod
    def _cognitive_map_status(cmap: Any) -> dict[str, Any]:
        """Read the entorhinal-hippocampal map's current state.

        Surfaces the place she's in, her grid-cell phase code, and the
        subicular boundary-vector activity — the map's own readouts,
        not a re-derivation.
        """
        out: dict[str, Any] = {"summary": cmap.summary()}
        place = cmap.current_place
        if place is not None:
            out["place_id"] = place.id
            out["place_visits"] = place.visits
        code = cmap.position_code
        if code is not None:
            out["grid_code_dim"] = int(code.size)
            out["grid_code_norm"] = float(abs(code).sum())
        bvc = cmap.boundary_vector()
        if bvc.size:
            out["boundary_vector_peak"] = float(bvc.max())
            out["boundary_vector_argmax"] = int(bvc.argmax())
        # The predictive occupancy map — the hippocampal successor
        # representation (Stachenfeld et al. 2017): M = (I − γP)⁻¹.
        # Rows are places' expected discounted future occupancy, so the
        # readout is the map's reach and its strongest prediction.
        try:
            pred_ids, pred_M = cmap.successor_map()
            if pred_ids:
                out["predictive_places"] = len(pred_ids)
                out["predictive_peak_occupancy"] = float(pred_M.max())
        except Exception:  # noqa: BLE001
            pass
        return out

    def _metabolism_status(self) -> dict[str, Any]:
        """The regulator's metabolic state — fuel and its capacities."""
        try:
            ms = self.regulator.metabolic_state
            return {
                "energy": ms.energy,
                "glucose_equivalent": ms.glucose_equivalent,
                "is_depleted": ms.is_depleted,
                "arousal_capacity": ms.arousal_capacity,
                "learning_capacity": ms.learning_capacity,
            }
        except Exception as e:  # noqa: BLE001
            logger.debug(f"mind.status.metabolism: {e!r}")
            return {}

    def _firing_status(self) -> dict[str, Any]:
        """Which subsystems and brain parts are firing right now."""
        try:
            interoception = self.regulator.interoception
            views = sorted(
                interoception.last_views,
                key=lambda v: -v.cpu,
            )[:5]
            modules = sorted(
                interoception.last_modules,
                key=lambda m: -m.cpu_share,
            )[:5]
            return {
                "subsystems": [
                    {
                        "name": v.subsystem_name,
                        "pid": v.pid,
                        "cpu": round(v.cpu, 3),
                        "io": round(v.io, 3),
                        "cache_miss": round(v.cache_miss_rate, 3),
                        "branch_miss": round(v.branch_miss_rate, 3),
                    }
                    for v in views
                ],
                "modules": [
                    {
                        "name": m.module_name,
                        "status": m.status_name,
                        "cpu_share": round(m.cpu_share, 3),
                        "task_id": m.task_id,
                        "error_code": m.error_code,
                    }
                    for m in modules
                ],
            }
        except Exception as e:  # noqa: BLE001
            logger.debug(f"mind.status.firing: {e!r}")
            return {}

    def _wave_oscillator_status(self) -> dict[str, Any]:
        """The brain-wave oscillator's live telemetry for introspection."""
        try:
            from Inner_World.Python.brain_waves import (
                BrainWave,
                oscillator_tick_count,
                wave_signal_of,
            )
            from Inner_World.Python.field_probe import field_phase_lock

            return {
                "ticks": oscillator_tick_count(),
                "signals": {band.value: round(wave_signal_of(band), 4) for band in BrainWave},
                # Entrainment — phase-locking between the modeled
                # carrier and the measured physical carrier.
                "phase_lock": field_phase_lock(),
            }
        except Exception as e:  # noqa: BLE001
            logger.debug(f"mind.status.wave_oscillator: {e!r}")
            return {}

    def _tools_status(self) -> list[dict[str, str]]:
        """The registered tool surface — names and descriptions."""
        try:
            from Outer_World.Python.tools.framework import get_tools

            return get_tools().list_tools()
        except Exception as e:  # noqa: BLE001
            logger.debug(f"mind.status.tools: {e!r}")
            return []

    def _zone_transitions_status(self) -> dict[str, Any]:
        """Zone/phase transition rhythm — settled vs oscillating."""
        try:
            zt = self.client.get_zone_transitions()
        except Exception as e:  # noqa: BLE001
            logger.debug(f"mind.status.zone_transitions: {e!r}")
            return {}
        busiest = zt.busiest_zone()
        settled = zt.most_settled_phase()
        return {
            "zone_transitions": zt.total_zone_transitions,
            "phase_transitions": zt.total_phase_transitions,
            "busiest_zone": busiest.zone_name if busiest else None,
            "busiest_zone_transitions": busiest.count if busiest else 0,
            "most_settled_phase": settled.phase_name if settled else None,
            "most_settled_mean_dwell_ms": (round(settled.mean_dwell_ms, 1) if settled else 0.0),
        }

    def _process_health_status(self) -> dict[str, Any]:
        """Which of its own processes are alive, and what has died."""
        try:
            ph = self.client.get_process_health()
        except Exception as e:  # noqa: BLE001
            logger.debug(f"mind.status.process_health: {e!r}")
            return {}
        out = {
            "alive": sorted(ph.alive),
            "missing": sorted(ph.missing),
            "deaths": ph.deaths,
            "has_lost_a_subsystem": ph.has_lost_a_subsystem,
            "last_death": ph.last_death_name,
        }
        # OS-level cross-check — the daemon's manifest says what it
        # believes; the process table says what actually exists.
        try:
            own = self.system_monitor.find_own_processes()
            if own:
                out["os_processes"] = sorted(str(p.get("name") or p.get("pid")) for p in own)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"mind.status.process_health.os: {e!r}")
        return out

    def _motor_target_status(self) -> dict[str, Any]:
        """Where the published motor fields currently point."""
        try:
            mt = self.client.get_motor_target()
        except Exception as e:  # noqa: BLE001
            logger.debug(f"mind.status.motor_target: {e!r}")
            return {}
        return {
            "has_action": mt.has_action,
            "action_id": mt.action_id,
            "action_strength": round(mt.action_strength, 4),
            "has_cell": mt.has_cell,
            "cell": [mt.x, mt.y] if mt.has_cell else None,
            "cell_strength": round(mt.cell_strength, 4),
            "has_distribution": mt.has_distribution,
            "centroid": (
                [round(mt.centroid_x, 2), round(mt.centroid_y, 2)] if mt.has_distribution else None
            ),
            "spread": mt.spread,
            "entropy": mt.entropy,
        }

    def _place_status(self) -> list[float] | None:
        """Where she is — the body's own ambient answer, or None."""
        try:
            return self.client.get_place()
        except Exception as e:  # noqa: BLE001
            logger.debug(f"mind.status.place: {e!r}")
            return None

    def _inference_summary_status(self) -> dict[str, Any]:
        """The inference engine's report on its own generative model."""
        try:
            s = self.client.get_inference_summary()
        except Exception as e:  # noqa: BLE001
            logger.debug(f"mind.status.inference_summary: {e!r}")
            return {}
        return {
            "surprise_ema": round(s.surprise_ema, 4),
            "free_energy": round(s.free_energy, 4),
            "expected_free_energy": round(s.expected_free_energy, 4),
            "allostasis_load": round(s.allostasis_load, 4),
            "precision": round(s.precision, 4),
            "attunement": round(s.attunement, 4),
            "dyadic_synchrony": round(s.dyadic_synchrony, 4),
            "user_valence": round(s.user_valence, 4),
            "user_arousal": round(s.user_arousal, 4),
            "user_engagement": round(s.user_engagement, 4),
            "prediction_error_dopamine": round(s.prediction_error_dopamine, 4),
            "prediction_error_cortisol": round(s.prediction_error_cortisol, 4),
            "prediction_error_serotonin": round(s.prediction_error_serotonin, 4),
            "model_maturity": round(s.model_maturity, 4),
            "inference_tick_count": s.inference_tick_count,
            "policy_authority": round(s.policy_authority, 4),
            "is_surprised": s.is_surprised,
            "is_allostatically_loaded": s.is_allostatically_loaded,
            "is_attuned": s.is_attuned,
            "is_in_sync": s.is_in_sync,
            "model_is_mature": s.model_is_mature,
        }

    def _tensor_slab_status(self) -> dict[str, Any]:
        """The tensor slab's contents — names and shapes, plus the
        motor field's decoded peak when one is published."""
        try:
            metas = self.client.list_tensors()
        except Exception as e:  # noqa: BLE001
            logger.debug(f"mind.status.tensor_slab: {e!r}")
            return {}
        out: dict[str, Any] = {
            "count": len(metas),
            "tensors": [
                {"name": m.name, "dtype": m.dtype.name, "shape": list(m.shape)} for m in metas
            ],
        }
        try:
            spatial = self.client.get_tensor("motor.spatial")
            if spatial is not None:
                arr = spatial.to_array()
                peak = int(arr.argmax())
                out["motor_spatial_peak"] = [int(peak % arr.shape[-1]), int(peak // arr.shape[-1])]
        except Exception as e:  # noqa: BLE001
            logger.debug(f"mind.status.tensor_slab.motor: {e!r}")
        return out

    def _art_status(self) -> dict[str, Any]:
        """Her studio history — the record of what she has made."""
        canvas = getattr(self, "canvas", None)
        if canvas is None:
            return {}
        try:
            history = canvas.art_history
        except Exception as e:  # noqa: BLE001
            logger.debug(f"mind.status.art: {e!r}")
            return {}
        return {
            "drawings": len(history),
            "last_mood": history[-1].get("mood") if history else None,
            "tools": canvas.tool_recency(),
            # The gestures she named and the hues she dipped — the
            # art-history readouts beside tool recency, so her status
            # can see what she has been reaching for and in what colors.
            "gestures": canvas.gesture_recency(),
            "hues": canvas.recent_hues(),
        }
