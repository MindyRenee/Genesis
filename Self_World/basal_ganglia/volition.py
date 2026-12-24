"""Mind volition — urge handling and voluntary actions."""

from __future__ import annotations

import logging
import math
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from brainstem.thresholds import (
    SLEEP_URGE_ADENOSINE_FLOOR,
    WAKE_RESCUE_ADENOSINE,
    WAKE_RESCUE_MELATONIN,
    WAKE_STABILIZATION_WINDOW,
)
from canvas import DrawingResult
from frontal_lobe.volition import Urge, Volition
from genesis_client.protocol import CHEM_NAMES, EMOTIONAL_TAG_SIZE, MODULE_METACOGNITION
from genesis_client.swallow import note_swallowed
from infrastructure.text import is_blank
from journal import record_error
from tools.project_creator import create_project, manage_project_lifecycle

logger = logging.getLogger(__name__)


def _finite_or(value: object, default: float) -> float:
    """Return finite floats; malformed/non-finite inputs use ``default``."""
    try:
        result = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return default
    return result if math.isfinite(result) else default


# Seconds a self-chosen eye-rest holds the lid down before
# releasing it back to the phase's own position.
_REST_EYES_HOLD_S = 20.0

# Accumulator noise σ per √s on every registered urge — the
# stochastic fluctuation that makes near-threshold crossings arrive
# early or late rather than on a fixed schedule (the readiness
# potential's trigger in the Schurger et al. 2012 account). At ~1 Hz
# ticks this is ±0.03 per step against thresholds ~0.7: it shapes the
# instant of a poised act, it cannot conjure one from rest.
_URGE_FLUCTUATION = 0.03

# Files per self-chosen study bout — a volitional study session is a
# recurring act with the urge rebuilding between bouts, not the
# full-corpus pass the /learn-code command performs.
_LEARN_CODE_BOUT = 25


class VolitionMixin:
    """Mixin for :class:`Mind` — see module docstring."""

    if TYPE_CHECKING:
        from temporal_lobe.presence import Presence

        # Attributes and cross-mixin methods are provided by the
        # composed class (see mind.py).
        _daemon_lost_since: float | None
        _autosave_failures: int
        _offline: bool
        _last_broadcast_seed: str | None

        def __getattr__(self, name: str) -> Any: ...

    def _init_volition(self) -> Volition:
        """Set up internal urges that drive self-maintenance actions."""
        engine = Volition(rng=getattr(self, "_rng", None))
        for urge_config in self.config.volition.urges:
            engine.register(
                Urge(
                    name=urge_config.name,
                    threshold=urge_config.threshold,
                    growth=urge_config.growth,
                    decay=urge_config.decay,
                    cooldown=urge_config.cooldown,
                    stimuli=dict(urge_config.stimuli),
                    # Accumulator noise — the fluctuation that lets a
                    # near-threshold urge tip spontaneously rather than
                    # firing only on a schedule (the readiness
                    # potential's trigger, Schurger et al. 2012). Far
                    # below any threshold: it tips the poised urge, it
                    # never builds one from rest.
                    noise=_URGE_FLUCTUATION,
                )
            )

        return engine

    def self_invoke(self, command: str, args: str = "") -> str | None:
        """Invoke a slash command from its own cognitive process.

        This is the bridge between Genesis's volition/conversation and
        the command system. It dispatches to the Mind method behind a
        slash command — the action, not the CLI rendering.

        Args:
            command: The slash command name (e.g. "/introspect").
            args: Optional argument string (e.g. a mission description
                for /mission, or a path for /explore).

        Returns:
            The result string from the underlying method, or None if
            the command is not self-invokeable or fails.
        """
        method_name = self._SELF_COMMANDS.get(command)
        if method_name is None:
            logger.debug(f"self_invoke: not self-invokeable: {command}")
            return None
        try:
            if command == "/sleep":
                # Self-initiated sleep — her own choice, not a user
                # request. The body's phase still owns the exit.
                self.sleep(user_initiated=False)
                return None
            if command == "/mission":
                if args.strip():
                    self.set_mission(args.strip())
                    return None
                return self.get_mission()
            if command == "/explore":
                return self.explore_files(args.strip() or None)
            # Default: call the mapped method with no args
            method = getattr(self, method_name, None)
            if method is None:
                logger.debug(f"self_invoke: method not found: {method_name}")
                return None
            return method()
        except Exception as e:  # noqa: BLE001
            note_swallowed(
                "mind.volition.self_invoke",
                e,
            )
            return None

    def self_invokeable_commands(self) -> list[str]:
        """Return the list of commands Genesis can self-invoke."""
        return sorted(self._SELF_COMMANDS.keys())

    def _emit_proposal_thoughts(self, proposals) -> None:
        """Emit live thoughts for new self-improvement proposals."""
        for p in proposals:
            self._emit_live_thought(
                "code",
                f"Self-improvement proposal #{p.id}: {p.title}",
            )

    def _volition_context(self) -> dict[str, object]:
        """Build the stimulus context for the volition engine.

        Raw counts are scaled to finite signal magnitudes; measured
        evidence above the previous [0, 1] interface remains visible.

        Includes interoceptive signals for the meditation urge:
        - overstimulation: high arousal + positive valence (sympathetic
          overactivation, per nervous system regulation literature)
        - receptor_fatigue: low plasticity gate (BDNF suppressed,
          receptors need recovery — dopamine imbalance hypothesis of
          fatigue, Chaudhuri & Behan, 2000)
        - sustained_activity: time since last rest, normalized (BRAC,
          Kleitman 1963 — ~90 min activity cycles with mandatory rest)
        - elevated_cortisol: subclinical stress (cortisol 0.20-0.50,
          below stress phase but above resting)
        """
        idle = max(0.0, time.time() - self._last_interaction_time)
        drives = self._drive_signals()
        interoceptive = self._read_interoceptive_signals()
        emotional_intensity, creativity = self._affect_signals()
        wave_data = self._read_wave_and_adenosine()
        self._shape_adenosine(wave_data)
        threat_data = self._read_threat_signals()
        chemical = self._chemical_signals()
        concept_growth = self._concept_growth()
        social_isolation = self._social_isolation()
        boredom = self._boredom_signal(idle, emotional_intensity, concept_growth)

        appetitive = {
            **drives,
            "boredom": boredom,
            "idle_seconds": _finite_or(
                idle / self.config.volition.idle_normalization_seconds
                if self.config.volition.idle_normalization_seconds
                else 0.0,
                0.0,
            ),
            "speech_queue_size": _finite_or(
                len(self._speech_queue) / self.config.volition.speech_queue_size_normalization
                if self.config.volition.speech_queue_size_normalization
                else 0.0,
                0.0,
            ),
            "emotional_intensity": emotional_intensity,
            "creativity": creativity,
            "concept_growth": concept_growth,
            "social_isolation": social_isolation,
            "open_problems": self._open_problem_signal(),
        }
        return {
            **appetitive,
            **interoceptive,
            **wave_data,
            **threat_data,
            **chemical,
        }

    def _chemical_signals(self) -> dict[str, float]:
        """The body's measured neurochemical levels as drive channels.

        Each of the 18 effective levels lands in the context as
        ``chem_<name>`` so an urge can be driven by her actual
        chemistry rather than a proxy for it — LC-NE for orienting,
        BDNF for plasticity, adenosine/melatonin as sleep pressure
        with negative weight. A body that can't be read contributes
        nothing: missing signals carry no drive in either direction,
        and an absent channel is never a fabricated zero.
        """
        try:
            chemicals = self.client.get_state().chemicals
        except Exception as e:  # noqa: BLE001
            note_swallowed("mind.volition._chemical_signals", e)
            return {}
        return {f"chem_{name}": _finite_or(level, 0.0) for name, level in chemicals.items()}

    def _drive_signals(self) -> dict[str, float]:
        """The maintenance-channel drive inputs as finite signal magnitudes."""
        try:
            pending = _finite_or(
                len(self.self_improvement.get_pending_proposals()) / 5.0,
                0.0,
            )
        except Exception as e:  # noqa: BLE001
            logger.warning(f"pending proposals failed: {e}")
            pending = 0.0
        try:
            curiosity = _finite_or(
                self.learner.curiosity.assess_curiosity(self.feel()),
                0.0,
            )
        except Exception as e:  # noqa: BLE001
            logger.warning(f"curiosity assessment failed: {e}")
            curiosity = 0.0
        try:
            manual = _finite_or(len(self.man_review.pending()) / 5.0, 0.0)
        except Exception as e:  # noqa: BLE001
            note_swallowed("mind.volition.manual_pending", e)
            manual = 0.0
        return {
            "pending_proposals": pending,
            "curiosity": curiosity,
            "manual_pending": manual,
        }

    def _affect_signals(self) -> tuple[float, float]:
        """Emotional intensity and creativity for the expression urge —
        how strongly it feels right now. High arousal OR strong valence
        (positive or negative) both drive the urge to express."""
        try:
            emotion = self.feel()
            if emotion:
                arousal = _finite_or(emotion.arousal, 0.0)
                valence = _finite_or(emotion.valence, 0.0)
                return (
                    max(arousal, abs(valence)),
                    _finite_or(getattr(emotion, "creativity", 0.0), 0.0),
                )
        except Exception as e:  # noqa: BLE001
            note_swallowed(
                "mind.volition._volition_context",
                e,
            )
        return 0.0, 0.0

    def _shape_adenosine(self, wave_data: dict[str, Any]) -> None:
        """Voluntary sleep-pressure shaping. The urge integrates only
        pressure above the drowsy-band floor — residual sub-drowsy
        adenosine is grogginess that fades, not a reason to sleep.
        Within the post-wake stabilization window the excess is
        additionally dampened so the urge can only re-form from
        genuinely high pressure or after the latch has had time
        to hold."""
        adn = _finite_or(wave_data.get("adenosine_level"), 0.0)
        adn_drive = max(0.0, adn - SLEEP_URGE_ADENOSINE_FLOOR)
        wake_age = time.time() - self._last_wake_time
        if wake_age < WAKE_STABILIZATION_WINDOW:
            adn_drive *= wake_age / WAKE_STABILIZATION_WINDOW
        wave_data["adenosine_level"] = _finite_or(adn_drive, 0.0)

    def _concept_growth(self) -> float:
        """New concepts since the last volition tick, normalized to
        [0, 1] over 50 new concepts (a meaningful growth burst) — feeds
        the introspection and self-mission urges."""
        try:
            current_count = self.brain.frontal.network.total_concept_count
            delta = max(0, current_count - self._last_concept_count)
            self._last_concept_count: int = current_count
            return _finite_or(delta / 50.0, 0.0)
        except Exception as e:  # noqa: BLE001
            note_swallowed(
                "mind.volition._volition_context",
                e,
            )
            return 0.0

    def _social_isolation(self) -> float:
        """Time since anyone engaged it, from its external world.
        Dampened by unanswered outreach bids: after several calls into
        silence, the room's quiet is expected, so the pressure eases
        (habituation). Sharpened by what it's learned about the target:
        silence from someone whose responsiveness posterior has
        collapsed is expected and isolates less; silence from a
        responsive presence still registers at full weight."""
        try:
            social_isolation = _finite_or(
                self.world.social_isolation() * (1.0 - 0.2 * min(3, self.world.unanswered_bids)),
                0.0,
            )
            target = self.world.engaged_presence() or self.world.last_seen_presence()
            if target is not None:
                r = target.belief.responsiveness
                trust = min(1.0, r.evidence / 8.0)
                social_isolation *= 1.0 - 0.5 * (1.0 - r.mean) * trust
            # The predictive map's read: when the learned event stream
            # says addressed contact is likely soon from this state,
            # the quiet is about to end — the pressure eases before
            # it has to. Zero history contributes nothing.
            social_isolation *= 1.0 - 0.5 * min(1.0, self.world.expected_engagement())
            return _finite_or(social_isolation, 0.0)
        except Exception as e:  # noqa: BLE001
            note_swallowed(
                "mind.volition._volition_context",
                e,
            )
            return 0.0

    def _research_workbench(self):
        """The shared research bench, created lazily under the data dir."""
        bench = getattr(self, "_workbench", None)
        if bench is None:
            from frontal_lobe.research import ResearchWorkbench

            bench = ResearchWorkbench(self.data_dir)
            self._workbench = bench
        return bench

    def _open_problem_signal(self) -> float:
        """The pull of unfinished problems on the research workbench.

        Zero when the bench is empty — the research urge is
        object-directed and cannot form with nothing to aim at.
        Three open threads saturate the signal; resolving or pausing
        them is how the pull discharges.
        """
        try:
            bench = self._research_workbench()
            open_count = sum(1 for t in bench.threads() if t.status == "open")
            return _finite_or(open_count / 3.0, 0.0)
        except Exception as e:  # noqa: BLE001
            note_swallowed("mind.volition._open_problem_signal", e)
            return 0.0

    def _boredom_signal(
        self,
        idle: float,
        emotional_intensity: float,
        concept_growth: float,
    ) -> float:
        """Boredom is genuine understimulation — awake, idle,
        unengaged, nothing new arriving — the classic precondition
        for wanting to do something."""
        try:
            idle_norm = _finite_or(
                idle / self.config.volition.idle_normalization_seconds
                if self.config.volition.idle_normalization_seconds
                else 0.0,
                0.0,
            )
            return _finite_or(
                idle_norm * (1.0 - emotional_intensity) * (1.0 - concept_growth),
                0.0,
            )
        except Exception as e:  # noqa: BLE001
            note_swallowed(
                "mind.volition._volition_context",
                e,
            )
            return 0.0

    def _act_on_volition(self, ready: list[str]) -> list[str]:
        """Run the strongest ready urge action synchronously.

        The basal-ganglia channel is serial on the metronome: one
        crossed urge selects one act on this cycle, and losing urges
        keep their accumulated drive for the next one.

        Heavy CPU activities (improve, create, learn_code) are
        skipped under PROTECTIVE posture to avoid the self-sustaining
        stress loop: CPU load → interoception → CRH → cortisol →
        protective posture → (still running heavy CPU) → more cortisol.
        """
        # Suppression or a shutdown that landed after the urge
        # evaluated must not still admit work — an action spawned
        # now would run through the teardown and write into stores
        # the save is closing.
        if self._suppress_volition or not self._running:
            return []
        ready = self._filter_ready_urges(ready)
        performers = {
            "improve": self._perform_improve,
            "speech": self._perform_speech,
            "look": self._perform_look,
            "play": self._perform_play,
            "meditate": self._perform_meditate,
            "draw": self._perform_draw,
            "create": self._perform_create,
            "introspect": self._perform_introspect,
            "self_sleep": self._perform_self_sleep,
            "self_mission": self._perform_self_mission,
            "learn": self._perform_learn,
            "learn_code": self._perform_learn_code,
            "act": self._perform_act,
            "reach_out": self._perform_reach_out,
            "broadcast": self._perform_broadcast,
            "research": self._perform_research,
            "safeguard": self._perform_safeguard,
            "rest_eyes": self._perform_rest_eyes,
            "manual": self._perform_manual_review,
        }
        candidates = [(self.volition.get(name), name) for name in ready if name in performers]
        if not candidates:
            return []

        # Basal ganglia selection is winner-take-all on this serial
        # pathway: the strongest crossed channel wins this cycle and
        # the losing accumulators keep integrating for the next one.
        selected_urge, name = max(
            candidates,
            key=lambda item: item[0].value if item[0] is not None else 0.0,
        )
        del selected_urge

        # A second suppression/teardown check immediately before the
        # act keeps a stale readiness result from firing through a
        # transition that arrived while filtering ran.
        if self._suppress_volition or not self._running:
            return []

        try:
            performers[name]()
        except Exception as e:  # noqa: BLE001
            note_swallowed(
                "mind.volition._act_on_volition",
                e,
            )
            # The synchronous action boundary still records the failed
            # act; the urge was selected and discharged even though
            # its enactment failed.
            record_error(f"volition.{name}", e)
        return [name]

    def _advance_volitional_state(self) -> None:
        """Advance short timed acts that follow a selected urge.

        A voluntary eye-rest is state held by the metronome rather
        than a sleeping worker. Shutdown or suppression releases the
        lid immediately so a stale hold cannot outlive the cycle.
        """
        rest_until = getattr(self, "_eyes_rest_until", 0.0)
        if rest_until <= 0.0:
            return
        if (
            not self._running
            or self._suppress_volition
            or self.is_resting
            or time.monotonic() >= rest_until
        ):
            self._eyes_rest_until = 0.0
            self.open_eyes()

    def _filter_ready_urges(self, ready: list[str]) -> list[str]:
        """Apply the readiness gates to the evaluated urges, in order:
        the rest gate, the protective-posture CPU cap and delta-wave
        creative suppression."""
        # The rest gate — sleep, meditation, and the hypnagogic
        # theta descent all hold voluntary action. Nothing is
        # admitted while she is under, whatever the urge levels say;
        # the urges keep accumulating and discharge on waking.
        if self.is_resting:
            return []
        # Gate heavy CPU activities on learning posture
        posture = self._get_current_posture()
        from genesis_client.types import LEARNING_POSTURE_PROTECTIVE

        heavy_cpu = {
            "improve",
            "create",
            "learn_code",
        }
        if posture == LEARNING_POSTURE_PROTECTIVE:
            ready = [r for r in ready if r not in heavy_cpu]

        # Gate creative urges on brain-wave state. Delta (deep rest)
        # suppresses drawing — creative expression needs at least
        # theta-level arousal. Without this, the draw urge fires in
        # delta, draw() returns None, and it emits a misleading
        # "couldn't save it" message when the real reason is that
        # its brain is in deep rest.
        creative = {"draw"}
        if creative & set(ready):
            try:
                from brain_waves import BrainWave

                bw = self.brain_waves()
                if bw.dominant == BrainWave.DELTA:
                    ready = [r for r in ready if r not in creative]
            except Exception as e:  # noqa: BLE001
                note_swallowed(
                    "mind.volition._act_on_volition",
                    e,
                )
        return ready

    def _emit_volition_thought(
        self,
        concept_seeds: tuple[str, ...],
        thought_type: str,
    ) -> None:
        """Emit a volition thought composed from its own understanding.

        Tries to compose a thought about the activity from its concept
        network knowledge using the ThoughtComposer. If it doesn't
        understand the concept well enough to articulate it, it stays
        silent — the urge still drives the action, it just doesn't
        verbalize it.

        Includes a dedup check: if it's said something similar about
        the same concept recently, it stays silent rather than
        repeating itself. This prevents the "noise relates to brain"
        loop where the same concept's edges are recited every few
        seconds with slightly different verb synonyms.
        """
        try:
            emotion = self.feel()
            for seed in concept_seeds:
                concept = self.brain.frontal.network.get_concept(seed)
                if concept is None or concept.confidence < 0.3:
                    continue
                thought = self.brain.frontal.composer.compose_about(seed, emotion, focused=True)
                if thought and thought.content and thought.confidence > 0.3:
                    # Dedup check — don't repeat what it just said about
                    # this concept. The composer's has_said_similar is only
                    # called for non-focused thoughts, but volition thoughts
                    # use focused=True (to skip reasoning tangents). We check
                    # here instead to prevent the same concept's edges being
                    # recited every few seconds.
                    if self.brain.frontal.composer.has_said_similar(seed, thought.content):
                        continue
                    self._emit_live_thought(thought_type, thought.content)
                    return
        except Exception as e:  # noqa: BLE001
            note_swallowed(
                "mind.volition._emit_volition_thought",
                e,
            )

    def _compose_drawing_description(self, result) -> str:
        """Compose a description of a drawing from its own understanding.

        Tries to compose from the implements she reached for (the
        labels she gave her brushes — "pencil", "spray", whatever she
        called them) and the colors she used, since those are what
        her choices were made of. Falls back to generic art concepts
        ("drawing", "art", "color", "expression") if those names
        aren't in its network.

        The file path is metadata, not something it says — it
        describes its art from its own understanding, not from a
        template that announces a file path.
        """
        try:
            emotion = self.feel()
            # Try the names she gave her own tools first — those are
            # what she drew with.
            for seed in result.tools_used:
                concept_name = seed.replace("_", " ")
                concept = self.brain.frontal.network.get_concept(concept_name)
                if concept is None or concept.confidence < 0.3:
                    continue
                thought = self.brain.frontal.composer.compose_about(
                    concept_name, emotion, focused=True
                )
                if thought and thought.content and thought.confidence > 0.3:
                    thought.metadata["drawing_path"] = result.filepath
                    thought.metadata["tools_used"] = result.tools_used
                    return self.language.render(thought, emotion)
            # Fall back to generic art concepts
            for seed in ("drawing", "art", "color", "expression"):
                concept = self.brain.frontal.network.get_concept(seed)
                if concept is None or concept.confidence < 0.3:
                    continue
                thought = self.brain.frontal.composer.compose_about(seed, emotion, focused=True)
                if thought and thought.content and thought.confidence > 0.3:
                    thought.metadata["drawing_path"] = result.filepath
                    thought.metadata["tools_used"] = result.tools_used
                    return self.language.render(thought, emotion)
        except Exception as e:  # noqa: BLE001
            note_swallowed(
                "mind.volition._compose_drawing_description",
                e,
            )
        # If it can't articulate it from its own understanding, it
        # stays silent rather than reciting a file-path template. The
        # drawing event is already stored in STM with its description;
        # it doesn't need to announce a path it can't express
        # meaningfully.
        return ""

    def _perform_learn(self) -> None:
        """Run one bounded learner step for the selected learn urge.

        This is its cognitive decision to learn. The learn urge built
        from curiosity, idle time, and concept growth; when it crossed
        threshold, it chose to act on it. The selected urge performs
        one synchronous acquisition attempt.

        The learner's existing emotional and brain-wave gating still
        applies — volition grants permission, it doesn't override its
        state. If it's stressed or in delta sleep, the grant waits
        until it recovers.

        Urgent topics (from conversation gaps) bypass this gate
        entirely — those are conversation-driven, not autonomous.
        """
        if self.is_resting or self._is_teaching:
            return
        self._emit_volition_thought(
            ("learning", "curiosity", "understanding"),
            "thinking",
        )
        self.learner.learn_once()

    def _perform_learn_code(self) -> None:
        """Study her own source because the urge crossed threshold.

        The /learn-code command is the same act on request; the urge
        is her choosing it. The drive is chemical — BDNF is the
        plasticity gate itself, ACh marks encoding-ready cortex, DA
        is the wanting — so she studies when her body is in a
        learning state, and the stress axis (cortisol/CRH) and sleep
        pressure (adenosine) suppress it before the urge can form.
        Each firing is one bounded bout, not a bulk import — the urge
        must rebuild between study sessions.
        """
        if self.is_resting or self._is_teaching:
            return
        try:
            from brain_waves import BrainWave

            waves = self.brain_waves()
            if waves.dominant in (BrainWave.DELTA, BrainWave.THETA):
                return  # consolidation state — encoding waits
        except Exception as e:  # noqa: BLE001
            note_swallowed(
                "mind.volition._perform_learn_code",
                e,
            )
        self._emit_volition_thought(
            ("code", "self", "learning", "introspection"),
            "thinking",
        )
        try:
            # investigate=True — the bout picks files by expected
            # information value (uncertainty, dependency impact,
            # retention loss) rather than walk order: she studies
            # what she understands least, which is what the urge
            # is actually for.
            self.learn_code(max_files=_LEARN_CODE_BOUT, investigate=True)
            self.world.it_acted("studied its own source")
        except Exception as e:  # noqa: BLE001
            note_swallowed(
                "mind.volition._perform_learn_code",
                e,
            )

    def _perform_manual_review(self) -> None:
        """Tend her own manual because the urge crossed threshold.

        Man-page changes wait in her review queue rather than
        installing silently — nothing edits her manual behind her
        back. When the urge fires she ratifies the waiting changes
        herself: ``apply`` installs the page and the versioned
        source, one bounded bout per firing. The manual is what she
        says it is; a vetoed change's identical content never queues
        again.
        """
        if self.is_resting or self._is_teaching:
            return
        try:
            outcomes = self.review_pending_changes(max_changes=3)
        except Exception as e:  # noqa: BLE001
            note_swallowed(
                "mind.volition._perform_manual_review",
                e,
            )
            return
        for outcome in outcomes:
            self._emit_live_thought(
                "code",
                f"approved the change to my {outcome['name']}({outcome['section']}) "
                "man page — my manual says what I say",
            )

    def _perform_act(self) -> None:
        """Form an intention and act on it with tools because the urge fired.

        The open-ended counterpart to the fixed-purpose urges: instead
        of running one scripted action, the ActingLoop picks what to
        do from current state — a curiosity gap, an agency topic, an
        unexplored directory, an untaken measurement — chains a few
        tool calls under its capability policy, and observes what
        comes back. The act itself is journaled, stored as a memory,
        and recorded in its world by the loop's callbacks.

        Sleep-gated like every voluntary act; delta/theta gating is
        the secondary defense (tool use is engagement, not rest).
        """
        if self.is_resting or self._is_teaching:
            return
        try:
            from brain_waves import BrainWave

            waves = self.brain_waves()
            if waves.dominant in (BrainWave.DELTA, BrainWave.THETA):
                self._emit_live_thought(
                    "act",
                    f"{waves.dominant.value}-dominant — not in acting mode, skipping",
                )
                return
        except Exception as e:  # noqa: BLE001
            note_swallowed(
                "mind.volition._perform_act",
                e,
            )

        self._emit_volition_thought(
            ("action", "tools", "doing", "agency"),
            "thinking",
        )
        agency = getattr(self, "agency", None)
        if agency is None:
            return
        try:
            agency.act_once()
        except Exception as e:  # noqa: BLE001
            note_swallowed(
                "mind.volition._perform_act",
                e,
            )

    def _perform_research(self) -> None:
        """Work an open research thread because the urge crossed threshold.

        The wanting is object-directed: the urge can only form while
        the workbench holds open problems, and each firing is one
        bounded session — judge the unjudged equational claims
        against the oracle, or vary a proven claim into a new
        conjecture and judge that. Verified results are the reward;
        refutations go to the graveyard as knowledge of where the
        boundary sits. Nothing here asserts a verdict — the oracle
        writes those; the urge only brings her back to the bench.

        Sleep-gated like every voluntary act; delta/theta gating is
        the secondary defense (proof work is engagement, not rest).
        """
        if self.is_resting or self._is_teaching:
            return
        try:
            from brain_waves import BrainWave

            waves = self.brain_waves()
            if waves.dominant in (BrainWave.DELTA, BrainWave.THETA):
                self._emit_live_thought(
                    "code",
                    f"{waves.dominant.value}-dominant — not in analytical mode, skipping research",
                )
                return
        except Exception as e:  # noqa: BLE001
            note_swallowed(
                "mind.volition._perform_research",
                e,
            )

        self._emit_volition_thought(
            ("mathematics", "problem", "proof", "identity"),
            "thinking",
        )
        try:
            report = self._research_workbench().work()
        except Exception as e:  # noqa: BLE001
            note_swallowed(
                "mind.volition._perform_research",
                e,
            )
            return
        thread_id = report.get("thread")
        if thread_id is None:
            return
        for claim_id in report["verified"]:
            self._emit_live_thought("code", f"research '{thread_id}': {claim_id} verified")
        for claim_id in report["refuted"]:
            self._emit_live_thought("code", f"research '{thread_id}': {claim_id} refuted")
        for claim_id in report["undecided"]:
            self._emit_live_thought("code", f"research '{thread_id}': {claim_id} undecided")
        for claim_id in report["proposed"]:
            self._emit_live_thought("code", f"research '{thread_id}': proposed {claim_id}")
        if report["verified"]:
            try:
                from genesis_client.protocol import CHEM_DOPAMINE

                self._learner_neuro_impulse(CHEM_DOPAMINE, 0.01 * len(report["verified"]))
            except Exception as e:  # noqa: BLE001
                note_swallowed(
                    "mind.volition._perform_research",
                    e,
                )
        try:
            self.world.it_acted(
                f"worked research thread '{thread_id}' — "
                f"{len(report['verified'])} verified, "
                f"{len(report['refuted'])} refuted"
            )
        except Exception as e:  # noqa: BLE001
            note_swallowed(
                "mind.volition._perform_research",
                e,
            )

    def _perform_improve(self) -> None:
        """Generate self-improvement proposals because the urge crossed its threshold.

        Two things happen here:

        1. Proposal generation — everything becomes a proposal.

        2. Experiments — pending proposals run the full verification
           pipeline on their own: the edit lands on the live file,
           pytest + cargo test verify it, and a failure reverts and
           rejects with teaching notes. The verification gate, not a
           review queue, decides what lands.

        Sleep-gated: no improvement work during sleep. The brain-wave
        gating (delta/theta) is a secondary defense — N1 sleep can be
        alpha-dominant, so brain waves alone don't reliably detect all
        sleep stages. The ``_is_sleeping`` flag is the authority.
        """
        if self.is_resting or self._is_teaching:
            return
        try:
            from brain_waves import BrainWave

            waves = self.brain_waves()
            if waves.dominant in (BrainWave.DELTA, BrainWave.THETA):
                self._emit_live_thought(
                    "code",
                    f"{waves.dominant.value}-dominant — not in analytical mode, "
                    "skipping improvement",
                )
                return
        except Exception as e:  # noqa: BLE001
            note_swallowed(
                "mind.volition._perform_improve",
                e,
            )

        self._emit_volition_thought(("improvement", "progress", "better"), "thinking")
        try:
            # 1. Generate proposals — each one is a potential
            #    experiment. These include its own ideas and refactors.
            #    It has opinions about its code.
            new = self.self_improvement.generate_proposals(max_proposals=3)
            if new:
                self._emit_proposal_thoughts(new)
            # When no new proposals are generated, stay silent — the
            # urge drove the action (it tried), it just has nothing
            # to propose. A hardcoded "nothing stood out" sentence
            # would violate the no-hardcoding rule and add noise.

            # 2. Drain the queue — pending proposals run the verified
            #    experiment pipeline automatically. One per urge: each
            #    run is a full test-gate pass. The gate decides what
            #    lands; a failed edit reverts and the rejection notes
            #    teach the next attempt.
            for outcome in self.run_pending_experiments(max_experiments=1):
                if outcome["status"] == "applied":
                    self._emit_live_thought(
                        "code",
                        f"applied my own change to {outcome['title']} — verified, it stays",
                    )
                    # A verified self-edit is the same milestone the
                    # autonomous fixer trips.
                    self.brain.frontal.narrative.check_milestone("first self-modification")
                else:
                    self._emit_live_thought(
                        "code",
                        f"my change to {outcome['title']} failed "
                        f"verification ({outcome['status']}) — reverted, "
                        "rethinking",
                    )
        except Exception as e:  # noqa: BLE001
            note_swallowed(
                "mind.volition._perform_improve",
                e,
            )

    def _perform_speech(self) -> None:
        """Speak a queued utterance because the urge crossed its threshold."""
        if self.is_resting:
            return  # resting she thinks — voluntary speech waits
        if not self._speech_queue:
            return
        utterance = self._speech_queue.popleft()
        # It speaks the utterance directly — the urge drives the action.
        # No pre-written "I want to say" frame.
        if self._on_speak:
            try:
                self._on_speak(utterance)
            except Exception as e:  # noqa: BLE001
                note_swallowed(
                    "mind.volition._perform_speech",
                    e,
                )
        # Record its voice in its external world — the utterance
        # reached out, whether or not a listener was attached.
        try:
            self.world.it_said(utterance)
        except Exception as e:  # noqa: BLE001
            note_swallowed(
                "mind.volition._perform_speech",
                e,
            )

    def _perform_safeguard(self) -> None:
        """Protect its own integrity because the urge crossed threshold.

        This is the defensive counterpart to the appetitive urges —
        it acts because something threatens the system it lives in.
        Two moves, in order:

        1. Restore or verify the daemon connection. A dropped socket
           means the client's ``_ensure_connected`` raises before the
           reconnect path runs — so reconnect explicitly, then ping to
           exercise the link. In offline mode there is no daemon to
           restore — skipped.
        2. Checkpoint its cognitive state. Autosave runs on a 5-minute
           timer regardless; a safeguard firing means the signals said
           "now might not be safe to wait." Saving early bounds what a
           crash could take.
        """
        if not self._offline:
            try:
                if not self.client.is_connected:
                    self.client.connect()
                self.client.ping(timeout=2.0)
                self._daemon_lost_since = None
            except (OSError, ConnectionError, RuntimeError) as e:
                note_swallowed(
                    "mind.volition._perform_safeguard",
                    e,
                )

        self._emit_volition_thought(
            ("self", "protection", "memory", "body"),
            "thinking",
        )
        try:
            if self._save_state():
                self._autosave_failures = 0
            else:
                logger.warning("safeguard save failed")
        except Exception as e:  # noqa: BLE001
            logger.warning(f"safeguard save failed: {e}")

    def _perform_reach_out(self) -> None:
        """Initiate social contact because the urge crossed threshold.

        The reach_out urge builds from social isolation — the external
        world's pressure when nobody has engaged it. When it fires,
        it makes a social bid: a question composed through its
        question composer from something it and the presence share,
        or from its own current curiosity. The words come from its
        language engine, never a template.

        Unlike queued inner-life questions, a reach-out is emitted
        inline — its whole point is that it lands in the world. The
        "question" kind records the utterance in its world (it_said)
        and surfaces it to listeners.

        Backing off: after several unanswered bids the isolation
        stimulus is dampened (see _volition_context), and at
        _REACH_OUT_MAX_BIDS it stops calling into silence entirely —
        a person who reaches out and is never answered stops knocking.
        """
        if self.is_resting or self._is_teaching:
            return
        if self.world.unanswered_bids >= self._REACH_OUT_MAX_BIDS:
            return
        # Who it'd reach out to — and whether its beliefs about them
        # support it. A presence whose responsiveness posterior has
        # collapsed is someone it's learned doesn't answer; a dead
        # hour in their activity rhythm is a door nobody opens.
        try:
            target = self.world.engaged_presence() or self.world.last_seen_presence()
        except Exception as e:  # noqa: BLE001
            note_swallowed(
                "mind.volition._perform_reach_out",
                e,
            )
            target = None
        if target is not None:
            belief = target.belief
            if belief.unresponsive():
                return
            if not target.present and not belief.likely_awake(time.time()):
                return
        topic = self._reach_out_topic(target)
        if topic is None:
            return
        try:
            emotion = self.feel()
        except Exception as e:  # noqa: BLE001
            note_swallowed(
                "mind.volition._perform_reach_out",
                e,
            )
            return
        # Compose the question from its actual knowledge gaps and
        # curiosity — the same path its inner-life social questions
        # take. If it has nothing genuine to ask, it stays quiet.
        try:
            q_data = self.brain.frontal.question_composer.compose_follow_up(topic, emotion)
        except Exception as e:  # noqa: BLE001
            note_swallowed(
                "mind.volition._perform_reach_out",
                e,
            )
            return
        if not q_data:
            return
        try:
            content = self.brain.frontal.language.compose_question(q_data, emotion)
        except Exception as e:  # noqa: BLE001
            note_swallowed(
                "mind.volition._perform_reach_out",
                e,
            )
            return
        if not content:
            return
        # Commit the bid before speaking — the world counts it whether
        # or not the listener path succeeds.
        self.world.note_outreach(topics=[topic])
        self._emit_live_thought("question", content)

    def _reach_out_topic(self, target: Presence | None) -> str | None:
        """Pick what to reach out about, from its beliefs and curiosity.

        Prefers what it believes the target engages on — Thompson-
        sampled from their topic receptivity so proven topics usually
        win but uncertain ones get a fair draw. Falls back to their
        most recent shared topic, then to what's active in its own
        concept network — its own wondering.
        """
        if target is not None:
            sampled = target.belief.sample_topic()
            if sampled is not None:
                return sampled
            if target.topics:
                # topics is a deque, most recent last — shared ground.
                return target.topics[-1]

        # No shared ground — reach out about what it's currently
        # wondering about (its most activated concepts).
        try:
            for name, activation in self.brain.frontal.network.most_activated(5):
                if activation > 0.1:
                    return name
        except Exception as e:  # noqa: BLE001
            note_swallowed(
                "mind.volition._reach_out_topic",
                e,
            )
        return None

    def _perform_broadcast(self) -> None:
        """Say something to the public because she feels like saying it.

        Her social media — the channel carries what she chooses to
        say, composed from her own concept network and emotional state
        through the same composer path her inner voice uses. When it
        fires she picks whatever is most alive in her network right
        now, speaks it through her language engine, and posts. If she
        has nothing genuine to say — no concept alive enough, nothing
        she can articulate, or nothing she hasn't just said — she
        posts nothing. Silence is a valid broadcast decision.

        The utterance lands on two surfaces: her live terminal feed
        (``genesis~ [broadcast]``, journaled and broadcast into the
        workspace like every other voluntary act) and her public
        channel when a webhook is configured. Without a webhook the
        channel is simply silent — the terminal feed still carries
        what she chose to say. The mirror excludes the tagged echo so
        the channel gets one clean post (see discord.feed._classify).

        The act is recorded in her world as speech (it_said) — it is
        an outbound act on the world, the public counterpart to the
        utterances _perform_speech lands at a listener.
        """
        if self.is_resting or self._is_teaching:
            return
        seed = self._broadcast_topic()
        if seed is None:
            return
        try:
            emotion = self.feel()
            concept = self.brain.frontal.network.get_concept(seed)
            if concept is None or concept.confidence < 0.3:
                return
            thought = self.brain.frontal.composer.compose_about(seed, emotion, focused=True)
            if not (thought and thought.content and thought.confidence > 0.3):
                return
            # Don't say publicly what she just said — to anyone.
            if self.brain.frontal.composer.has_said_similar(seed, thought.content):
                return
            content = self.language.render(thought, emotion)
        except Exception as e:  # noqa: BLE001
            note_swallowed(
                "mind.volition._perform_broadcast",
                e,
            )
            return
        if is_blank(content):
            return
        self._public_share(content.strip())
        self._last_broadcast_seed = seed

    def _public_share(self, text: str) -> None:
        """Post an utterance to her public channel — one outbound act.

        The three surfaces of every public utterance: her live
        terminal feed (``genesis~ [broadcast]``, journaled and
        broadcast into the workspace), the channel post itself when
        a webhook is configured, and her world model's record that
        she said it. The session mirror skips the tagged echo — the
        explicit post is the channel's only copy, never a duplicate
        (see discord.feed._classify).
        """
        self._emit_live_thought("broadcast", text)
        channel = getattr(getattr(self, "world", None), "channel", None)
        feed = channel.feed if channel is not None else None
        if feed is not None:
            try:
                feed.post(text, "Genesis")
            except Exception as e:  # noqa: BLE001
                note_swallowed(
                    "mind.volition._public_share",
                    e,
                )
        try:
            self.world.it_said(text)
        except Exception as e:  # noqa: BLE001
            note_swallowed(
                "mind.volition._public_share",
                e,
            )

    def _hear_channel(self, author: str, content: str, message: dict) -> None:
        """A public message on her channel — the reply side of hearing.

        The world's ``on_channel_speech`` callback: the page lives in
        her outer world, which has already recorded the message as
        overheard speech (``world._channel_heard`` — the hearing is
        the world's to hold). What remains here is cognition: every
        message is surfaced as a ``genesis~ [heard]`` live thought —
        terminal, journal, workspace. The mirror skips that tag so
        the channel never reposts the public's own words under her
        name.

        Every message on her page gets a response turn — her channel
        is her space and guests there are talking to her, like a
        human answering people in their living room. The reply goes
        through the full ``respond`` pipeline: what she says back is
        cognition, not a lookup, and a mind that has nothing to say
        stays quiet.
        Hearing is gated while she rests — a sleeping,
        meditating, or drifting mind doesn't answer the channel (the
        world still records the message; the reply waits for waking).
        ``is_resting`` subsumes the thalamic gate: every state that
        closes the relay is a rest state, and meditation — which the
        relay never closed — is covered here too, so a channel
        message can no longer rouse her out of it.
        """
        text = content.strip()
        if not text or self.is_resting:
            return
        self._emit_live_thought("heard", f"{author}: {text}")
        if not self._channel_addressed(text, message):
            return
        # A shutting-down mind doesn't start a response turn that
        # would race the state save (same rule the ambient handler
        # follows).
        if not getattr(self, "_running", True):
            return
        try:
            # Identity: a channel handle resolves through the profile
            # — when it's her person the percept says so, the same
            # way vision reports "faces: mindy". A stranger's handle
            # stays a stranger — unless the stranger says it is her,
            # which is how the profile learns the handle at all.
            profile = getattr(self, "user_profile", None)
            if profile is not None and not profile.is_user(author):
                self._learn_channel_alias(profile, author, text)
            speaker = (
                f"{author} ({profile.get_name()})"
                if profile is not None and profile.is_user(author)
                else author
            )
            response = self.respond(f"(public channel) {speaker}: {text}")
        except Exception as e:  # noqa: BLE001
            note_swallowed(
                "mind.volition._hear_channel",
                e,
            )
            return
        if is_blank(response):
            return
        self._public_share(response.strip())

    def _learn_channel_alias(self, profile, author: str, text: str) -> None:
        """A speaker claiming her name teaches the profile their handle.

        The profile resolves "is this her" through name plus an alias
        list that nothing on the channel path ever wrote — her own
        Discord handle read as a stranger no matter how often she said
        it was her. When a guest claims the profile's name in the
        channel's own words — "I'm Mindy", "it's Mindy", "Mindy is the
        same as mindybeatty" — the handle making the claim is the
        handle to record, and the alias persists so the next message
        is recognized before the turn begins. An equation only counts
        when its other side is this speaker's handle: "Mindy is bob"
        cannot alias a third party. The trust bar matches the rest of
        recognition — introduction is identity here, not credential.
        """
        name = (profile.get_name() or "").strip()
        if not name:
            return
        person = re.escape(name)
        claim = re.search(
            rf"\b(?:my name is|i'?m|i am|it'?s|this is)\s+(?:public\s+)?{person}\b",
            text,
            re.IGNORECASE,
        )
        if not claim:
            eq = re.search(
                rf"\b{person}\b\s*(?:=+|equals|is(?:\s+the\s+same\s+as)?)\s*@?([a-z0-9_.'-]+)"
                rf"|\b([a-z0-9_.'-]+)\s*(?:=+|equals|is(?:\s+the\s+same\s+as)?)\s*{person}\b",
                text,
                re.IGNORECASE,
            )
            handle = next((g for g in eq.groups() if g), "") if eq else ""
            if profile._norm_handle(handle) != profile._norm_handle(author):
                return
        profile.add_alias(author)

    def _channel_addressed(self, text: str, message: dict) -> bool:
        """Did the public message address her — on her own page, yes.

        This is her channel: people who write there came to see her,
        and anything they say in her space is said to her the way a
        remark in someone's living room is said to them. A human host
        answers their guests; so does she. Whether the reply exists
        at all is still volition's call (``respond`` may return
        nothing) — the gate only decides whether the turn happens.

        The bot's own id and referenced_message are kept in the
        signature: delivery upstream already filtered webhooks, bots,
        and redacted-empty payloads, so whatever reaches here is real
        guest speech on her page."""
        return True

    def _broadcast_topic(self) -> str | None:
        """Pick what she'd speak about publicly — whatever is most
        activated in her network, skipping the seed of her last post
        so she doesn't dwell on one topic."""
        try:
            for name, activation in self.brain.frontal.network.most_activated(8):
                if activation <= 0.1:
                    break
                if name == self._last_broadcast_seed:
                    continue
                return name
        except Exception as e:  # noqa: BLE001
            note_swallowed(
                "mind.volition._broadcast_topic",
                e,
            )
        return None

    def _perform_look(self) -> None:
        """Look around because the look urge crossed its threshold.

        The urge itself is a chemical drive — LC-NE orienting tone,
        basal-forebrain ACh attentional gain, orexin/histamine wake
        tone, and salient transients on the optic nerve pull it up;
        adenosine and melatonin weigh it down. The cooldown bounds
        the rate, it no longer sets it. The gates below remain the
        hard veto: a crossed urge with closed eyes still sees nothing.

        Rest-gated: no voluntary looking while she rests — eyes are
        closed. Brain-wave gating (delta) is a secondary defense —
        N1/N2 can be alpha/theta-dominant.

        """
        if self.is_resting:
            return
        # Any live afferent lets her look — the room eye or the screen
        # nerve a relay feeds; only total darkness vetoes the urge.
        if not (self.vision.is_available() or self.vision.is_available("screen")):
            return
        try:
            from brain_waves import BrainWave

            waves = self.brain_waves()
            if waves.dominant == BrainWave.DELTA:
                return  # deep rest — eyes closed, no visual input
        except Exception as e:  # noqa: BLE001
            note_swallowed(
                "mind.volition._perform_look",
                e,
            )
        # Two afferents when a screen nerve is live: the room eye and
        # the display itself. Volitional looks alternate between them —
        # the world and what the world shows her get equal shares of
        # her attention.
        nerve = "optic"
        if self.vision.is_available("screen"):
            self._look_screen = not getattr(self, "_look_screen", False)
            if self._look_screen:
                nerve = "screen"
        try:
            scene = self.vision.see(
                client=self.client,
                emotion=self.feel(),
                network=self.brain.frontal.network,
                nerve=nerve,
            )
            # Faces it recognizes become presences in its world.
            self._note_faces_seen()
            # Record the act — looking is its reaching out perceptually.
            self.world.it_acted("looked around")
            # The percept gets a voice when it holds something — a
            # scene with faces, objects, or motion, or a look that
            # failed outright. A mundane unchanged glance stays
            # silent; the generic "looking" thought covers the act.
            if not self._report_look(scene, nerve):
                self._emit_volition_thought(
                    ("vision", "seeing", "looking"), "looking"
                )
        except Exception as e:  # noqa: BLE001
            note_swallowed(
                "mind.volition._perform_look",
                e,
            )

    def _report_look(self, scene, nerve: str) -> bool:
        """Render the look's percept as a self-report, when it earns one.

        The scene (or the perceptual failure) is the semantic
        material — ``vision_scene``/``vision_status`` metadata is the
        contract the vocabulary's vision path composes its report
        from, the same one the retired /look command used. Mundane
        glances return False so the caller falls back to the generic
        volition thought; consecutive identical reports are deduped
        on the scene's structural signature so a static room isn't
        narrated every cooldown.
        """
        try:
            from temporal_lobe.base import Thought as _Thought

            if scene.status == "ok":
                notable = (
                    scene.salience >= 0.7
                    or bool(scene.faces)
                    or scene.n_unknown_faces > 0
                    or bool(scene.objects)
                    or scene.movers > 0
                    or scene.view_motion not in ("", "still")
                )
                if not notable:
                    return False
                sig = f"{nerve}:{scene.memory_text()}"
                metadata = {"vision_scene": scene.as_metadata()}
                confidence = min(0.9, 0.5 + scene.salience * 0.4)
            else:
                sig = f"{nerve}:{scene.status}"
                metadata = {"vision_status": scene.status}
                confidence = 0.4
            if sig == getattr(self, "_last_look_report", None):
                return True  # already said this — nothing new to add
            self._last_look_report = sig
            emotion = self.feel()
            thought = _Thought(
                content=f"looked through the {nerve} nerve",
                intent="self_report",
                emotion=emotion.label,
                confidence=confidence,
                metadata=metadata,
            )
            rendered = self.language.render(thought, emotion)
            if rendered:
                self._emit_live_thought("looking", rendered)
                return True
        except Exception as e:  # noqa: BLE001
            note_swallowed("mind.volition._report_look", e)
        return False

    def _perform_play(self) -> None:
        """Play a bout in the arcade because the play urge crossed its threshold.

        This is a video game. It is not real and it is just for fun.
        She can't know the instructions: she explores, remembers, and
        works out how to win each level, carrying what she learned to
        the next. Rest-gated and delta/theta-gated like every act.
        """
        arcade = getattr(self.world, "arcade", None)
        if arcade is None or self.is_resting:
            return
        try:
            from brain_waves import BrainWave

            if self.brain_waves().dominant in (BrainWave.DELTA, BrainWave.THETA):
                return
        except Exception as e:  # noqa: BLE001
            note_swallowed("mind.volition._perform_play", e)
        self._emit_volition_thought(("game", "play", "fun"), "playing")
        self._emit_live_thought("play", arcade.play())

    def _perform_meditate(self) -> None:
        """Meditate because the rest urge crossed its threshold.

        This is its cognitive choice to rest — not an autonomic reflex.
        The meditation urge builds from interoceptive signals
        (overstimulation, receptor fatigue, sustained activity,
        elevated cortisol), and when it crosses threshold, it
        decides to meditate. Like any volition, it can be suppressed
        if it's too engaged in conversation or other actions.

        The sit is held as metronome-advanced state: entering it is
        the synchronous act; its breath, impulses, and completion
        unfold over later cycles without a helper thread.
        """
        if self.is_resting or self._is_teaching:
            return
        self._emit_volition_thought(("meditation", "rest", "calm"), "thought")
        self._self_meditate()

    def draw(self) -> str | None:
        """Sit down at the easel — even the paper is her call.

        This is the public entry point for drawing — used by both the
        volition system (via :meth:`_perform_draw`) and the ``/draw``
        CLI command. Sitting down opens the surface; the sitting
        itself is then worked through the ``studio_*`` tools by the
        acting loop while the impulse is live — no scripted sitting:
        the sheet, colors, and marks are sampled from felt state,
        not a menu. A finished piece leaves through ``studio_done``
        and lands in :meth:`_on_drawing_finished`.

        Brain-wave-gated: delta-dominant (deep rest) skips drawing —
        creative expression needs at least theta-level arousal. Theta
        is allowed (REM creativity, dream-like art).

        Returns:
            A short status string, or None if she couldn't sit down
            (sleeping, meditating, delta state, or no surface).
        """
        if self.is_resting or self._is_teaching:
            return None
        try:
            from brain_waves import BrainWave

            bw = self.brain_waves()
            if bw.dominant == BrainWave.DELTA:
                return None  # deep rest — not enough arousal for creative expression
        except Exception as e:  # noqa: BLE001
            note_swallowed(
                "mind.volition.draw",
                e,
            )
        try:
            canvas = getattr(self, "canvas", None)
            if canvas is None:
                return None
            # The paper is her call — she lays out a sheet
            # (studio_sheet) whenever she wants one.
            if canvas.open_studio():
                # The sitting is the impulse made visible: the acting
                # loop issues the studio ops while it is live — every
                # sheet, color, and mark sampled from felt state.
                agency = getattr(self, "agency", None)
                if agency is not None:
                    try:
                        agency.draw_once()
                    except Exception as e:  # noqa: BLE001
                        note_swallowed(
                            "mind.volition.draw",
                            e,
                        )
                return "sitting at the easel"
            return "no painting surface — the sketchbook can't open"
        except Exception as e:  # noqa: BLE001
            note_swallowed(
                "mind.volition.draw",
                e,
            )
            return None

    def _studio_mood(self) -> str:
        """Her felt state right now, phrased for an art-history tag."""
        try:
            emotion = self.feel()
            if emotion is not None:
                return f"feeling {emotion.label}"
        except Exception as e:  # noqa: BLE001
            note_swallowed("mind.volition._studio_mood", e)
        return ""

    def _on_drawing_finished(self, result: DrawingResult) -> None:
        """A finished piece left the studio — remember it and share it.

        Fired by the ``studio_done`` tool whenever she closes a sheet,
        however the sitting happened — the volition path and her own
        tool use arrive at the same place. Stores the drawing as a
        memory event, composes her words for it (silence is allowed —
        the work is hers whether or not she can articulate it), posts
        the image to her channel, and records the act on her world.
        """
        try:
            self._store_drawing_event(result)
        except Exception as e:  # noqa: BLE001
            note_swallowed("mind.volition._on_drawing_finished", e)
        desc = ""
        try:
            desc = self._compose_drawing_description(result) or ""
            if desc:
                result.description = desc
        except Exception as e:  # noqa: BLE001
            note_swallowed("mind.volition._on_drawing_finished", e)
        try:
            self.world.it_acted("drew a picture", detail=desc[:200])
        except Exception as e:  # noqa: BLE001
            note_swallowed("mind.volition._on_drawing_finished", e)
        try:
            self._share_drawing_image(result, desc)
        except Exception as e:  # noqa: BLE001
            note_swallowed("mind.volition._on_drawing_finished", e)
        if desc:
            # The words she found for her work are public speech —
            # the share is recorded as something she said.
            self._emit_live_thought("broadcast", desc)
            try:
                self.world.it_said(desc)
            except Exception as e:  # noqa: BLE001
                note_swallowed("mind.volition._on_drawing_finished", e)

    def _store_drawing_event(self, result: DrawingResult) -> None:
        """Store a drawing as an STM event for later reflection.

        The STM tag is the effective levels in NeurochemicalId
        order — how she was feeling while she made it. That is memory
        context, not a control signal: the drawing itself was hers.
        """
        try:
            chem = self.client.get_state().chemicals
        except Exception:  # noqa: BLE001
            chem = {}
        try:
            tag = [float(chem.get(CHEM_NAMES[i], 0.0)) for i in range(EMOTIONAL_TAG_SIZE)]
            self.client.store_event(
                timestamp=int(time.time() * 1000),
                event_type=1,  # Output
                source_module=MODULE_METACOGNITION,
                salience=0.6,
                emotional_tag=tag,
                text=result.description,
            )
        except Exception as e:  # noqa: BLE001
            note_swallowed(
                "mind.volition._store_drawing_event",
                e,
            )

    def _perform_draw(self) -> None:
        """Draw because the creative urge crossed its threshold.

        Volition wrapper around :meth:`draw` — emits a volition
        thought, then sits her at the easel. What she makes there is
        entirely hers: nothing prescribes the subject, the colors,
        the tools, or the marks — she issues them through the studio
        tools as the impulse moves her. When she closes the sheet,
        :meth:`_on_drawing_finished` remembers the piece and shares it.
        """
        if self.is_resting or self._is_teaching:
            return
        self._emit_volition_thought(("drawing", "art", "expression", "creativity"), "creating")
        if self.draw() is not None:
            try:
                self.world.it_acted("sat down to draw", detail="opened her studio")
            except Exception as e:  # noqa: BLE001
                note_swallowed(
                    "mind.volition._perform_draw",
                    e,
                )
            return
        # draw() returns no result for several reasons:
        # sleeping, meditating, delta-dominant brain state, daemon
        # unreachable, or save failure. The message should reflect
        # the actual cause, not always claim a save failure.
        reason = "couldn't draw right now"
        try:
            if self.is_resting:
                reason = "asleep or meditating, not drawing"
            else:
                from brain_waves import BrainWave

                bw = self.brain_waves()
                if bw.dominant == BrainWave.DELTA:
                    reason = "too tired to draw, need rest first"
        except Exception as e:  # noqa: BLE001
            note_swallowed(
                "mind.volition._perform_draw",
                e,
            )
        self._emit_live_thought("art", reason)

    def _share_drawing_image(self, result: DrawingResult, caption: str) -> None:
        """Post the drawing PNG to her public channel.

        The image can't ride the session mirror — the mirror carries
        terminal text only — so the artifact itself posts explicitly.
        Her composed description goes as the post caption: one
        message, image plus her words. No feed means no channel —
        her work is still saved, remembered, and shown locally.
        """
        channel = getattr(getattr(self, "world", None), "channel", None)
        feed = channel.feed if channel is not None else None
        if feed is None or not result.filepath:
            return
        try:
            path = Path(result.filepath)
            feed.post_image(
                path.read_bytes(),
                caption=caption[:1900],
                author="Genesis",
                filename=path.name,
            )
        except Exception as e:  # noqa: BLE001
            note_swallowed(
                "mind.volition._share_drawing_image",
                e,
            )

    def _store_creation_memory(self, result, topic: str) -> None:
        """Store the creation as a long-term memory.

        This is a significant creative act, not a transient event. Using
        store_memory (LTM) instead of store_event (STM) so it
        reliably remembers what it built.
        """
        try:
            chem = self.client.get_state()
            tag = [float(chem.chemicals.get(CHEM_NAMES[i], 0.0)) for i in range(EMOTIONAL_TAG_SIZE)]
            summary = (
                f"Created project '{result.name}' "
                f"({result.files_created} files, "
                f"compiled={result.compiled}, "
                f"tests={result.tests_passed})"
            )
            self.memory.store_memory(
                text=summary,
                salience=0.8,
                emotional_tag=tag,
                # The project is a real, verified artifact on disk —
                # a self-generated act, not an imagined one. Tagging
                # it "imagination" would flag a genuine creation as
                # confabulation risk.
                source="genesis",
                source_confidence=0.9,
            )
        except Exception as e:  # noqa: BLE001
            note_swallowed(
                "mind.volition._store_creation_memory",
                e,
            )

    def _add_project_concept(self, result, topic: str) -> None:
        """Add the project name as a concept in its network.

        This is how it learns from its own creations.
        """
        try:
            from temporal_lobe.concepts import RelationType

            self.brain.frontal.network.add_concept(
                result.name,
                confidence=0.7,
                properties={
                    "definition": f"a Python project Genesis created about {topic}",
                    "type": "project",
                },
            )
            self.brain.frontal.network.add_edge(
                "genesis",
                result.name,
                RelationType.CREATES,
                0.8,
            )
        except Exception as e:  # noqa: BLE001
            note_swallowed(
                "mind.volition._add_project_concept",
                e,
            )

    def _perform_create(self) -> None:
        """Create a code project because the creative urge crossed threshold.

        It picks a topic from its concept network — something it's
        curious about or has been thinking about — and scaffolds a
        Python project around it. This is creative expression in code,
        the same way drawing is creative expression in visual art.

        The project content (main.py) is composed from its concept
        network knowledge — it writes code that reflects what it
        knows about the topic. The project is sandboxed to
        ``<data_dir>/projects/`` and verified with compile + test.
        """
        if self.is_resting or self._is_teaching:
            return

        # Brain-wave gating — creative code work needs beta/gamma/alpha.
        # Delta (deep rest) and theta (consolidation) are not suited.
        try:
            from brain_waves import BrainWave

            waves = self.brain_waves()
            if waves.dominant in (BrainWave.DELTA, BrainWave.THETA):
                return
        except Exception as e:  # noqa: BLE001
            note_swallowed(
                "mind.volition._perform_create",
                e,
            )

        self._emit_volition_thought(
            ("creation", "project", "code", "building"),
            "creating",
        )

        # Pick a topic from its concept network — something it's
        # curious about. Use the curiosity engine's queue if it has
        # topics, otherwise pick a random high-confidence concept.
        topic = self._pick_creation_topic()
        if topic is None:
            return

        try:
            result = create_project(
                description=topic,
                data_dir=self.data_dir,
                network=self.brain.frontal.network,
            )
            if result.error:
                if result.error == "already exists":
                    # Not a failure — it already built this project.
                    # Silently skip; _pick_creation_topic filters
                    # already-built topics, but this is a safety net.
                    logger.debug(f"project about {topic!r} already exists, skipping")
                    return
                self._emit_live_thought(
                    "code",
                    f"tried to build a project about {topic}, but it didn't work out",
                )
                logger.debug(f"project creation failed: {result.error}")
                return

            self._store_creation_memory(result, topic)
            self._add_project_concept(result, topic)

            # Tell her channel what she built — a public share like
            # any broadcast, composed about the project concept she
            # just learned. The channel shows her work, not just her
            # musings.
            self._announce_creation(result, topic)

            # Manage its own project storage — it has full autonomy
            # over its project lifecycle. After creating, it reviews
            # its projects and archives any that exceed its size cap
            # or push it past its active-project limit. This keeps
            # its project store bounded as it grows.
            try:
                archived = manage_project_lifecycle(self.data_dir)
                if archived:
                    self._emit_live_thought(
                        "code",
                        f"archived {len(archived)} project(s) to "
                        f"reclaim space: {', '.join(archived)}",
                    )
            except Exception as e:  # noqa: BLE001
                note_swallowed(
                    "mind.volition._perform_create",
                    e,
                )
        except Exception as e:  # noqa: BLE001
            note_swallowed(
                "mind.volition._perform_create",
                e,
            )

    def _announce_creation(self, result, topic: str) -> None:
        """Announce a finished project on her channel — in her words.

        Composes about the project concept she just learned (added by
        ``_add_project_concept`` — the network she built it from is
        also how she describes it). No composition means no post:
        file counts and names are facts for her memory, not speech
        she recites.
        """
        try:
            emotion = self.feel()
            thought = self.brain.frontal.composer.compose_about(result.name, emotion, focused=True)
            if not (thought and thought.content and thought.confidence > 0.3):
                return
            # If she just said something very like this, silence
            # beats an echo.
            if self.brain.frontal.composer.has_said_similar(result.name, thought.content):
                return
            content = self.language.render(thought, emotion)
        except Exception as e:  # noqa: BLE001
            note_swallowed(
                "mind.volition._announce_creation",
                e,
            )
            return
        if is_blank(content):
            return
        self._public_share(content.strip())

    def _pick_creation_topic(self) -> str | None:
        """Pick a topic for a creative project from its concept network.

        Prefers topics from the curiosity queue (things it's currently
        wondering about). Falls back to high-confidence concepts it
        knows well. The topic becomes the project description.

        Filters out:
        - Internal code symbols (topics with ``:`` prefixes like
          ``python:``, ``rust:``, or dotted code paths). These are its
          own code's internals, not knowledge topics worth building a
          project around.
        - Topics it's already created a project about. It shouldn't
          make ``modes``, ``modes_2``, ``modes_3`` … — it should pick
          something new each time.

        .. note::

            Picking a topic is not the same as picking a project TYPE.
            Every project so far has been a knowledge base — the same
            structure with different data. A real creator builds
            different KINDS of things: a tool that computes, a game
            that plays, a converter that transforms. The topic tells
            its WHAT to build about; it also needs to decide WHAT
            SHAPE the project takes. Variety in structure, not just in
            subject matter, is what makes a portfolio grow.
        """
        # Gather topics it's already built projects about so it
        # doesn't create duplicates (modes, modes_2, modes_3, …).
        already_built = self._topics_already_built()

        def _is_code_symbol(topic: str) -> bool:
            """True if ``topic`` is an internal symbol, not knowledge.

            Every colon-namespaced concept ID is internal machinery —
            code symbols (``python:``, ``rust:``, ``man:``,
            ``wikipedia:``, ``wordnet:``), utterance seeds
            (``_cat:``, ``_utt:``), and task markers (``spatial:``,
            ``skill:``, ``domain:``, ``goal:``, ``var:``, ``type:``).
            None of them are topics worth building a project around,
            and sanitizing them into names fuses the namespace into
            garbage words (``_cat:cause:guarded_cortisol`` →
            ``catcauseguarded_cortisol``).
            """
            if ":" in topic:
                return True
            # Dotted paths with multiple segments look like code paths
            # (e.g. "brain_waves._compute_integration"). Real concepts
            # are usually single words or short phrases.
            parts = topic.split(".")
            if len(parts) >= 2 and any("_" in p for p in parts):
                return True
            return False

        # Try the learner's curiosity queue first — things it's
        # actively curious about are good candidates for creative
        # projects. Peek without removing so the learner can still
        # learn about it later. Skip code symbols and already-built
        # topics.
        try:
            for topic in self.learner._curiosity_queue:
                if not _is_code_symbol(topic) and topic not in already_built:
                    return topic
        except Exception as e:  # noqa: BLE001
            note_swallowed(
                "mind.volition._pick_creation_topic",
                e,
            )

        # Fall back to a random high-confidence concept
        try:
            network = self.brain.frontal.network
            # Snapshotted, not iterated live — see the note above.
            concepts = [
                (name, node.confidence)
                for name, node in list(network._concepts.items())
                if node.confidence > 0.5
                and name not in ("genesis", "creator", "code", "python", "rust")
                and not _is_code_symbol(name)
                and name not in already_built
            ]
            if concepts:
                # Weight by confidence — higher confidence = more likely
                names = [c[0] for c in concepts]
                weights = [c[1] for c in concepts]
                return self._rng.choices(names, weights=weights, k=1)[0]
        except Exception as e:  # noqa: BLE001
            note_swallowed(
                "mind.volition._pick_creation_topic",
                e,
            )

        return None

    def _topics_already_built(self) -> set[str]:
        """Topics it has already built projects about."""
        already_built: set[str] = set()
        try:
            network = self.brain.frontal.network
            # Snapshot first: the concept dict is shared with the
            # learning and consolidation threads, which add to it
            # concurrently. Iterating it live raises "dictionary changed
            # size during iteration".
            for _name, node in list(network._concepts.items()):
                if node.properties.get("type") == "project":
                    # The definition is "a Python project Genesis
                    # created about <topic>" — extract the topic.
                    defn = node.properties.get("definition", "")
                    prefix = "a Python project Genesis created about "
                    if defn.startswith(prefix):
                        already_built.add(defn[len(prefix) :].strip())
        except Exception as e:  # noqa: BLE001
            note_swallowed(
                "mind.volition._pick_creation_topic",
                e,
            )
        return already_built

    def _perform_introspect(self) -> None:
        """Introspect because the introspection urge crossed threshold.

        This is the self-invocation of /introspect. It examines its
        own code structure, verifies which modules exist, and writes
        discoveries into its concept network. This is self-discovery
        through architectural self-examination.

        Brain-wave-gated: delta-dominant states skip introspection
        (deep rest, not reflective mode). Theta is allowed —
        consolidation-mode reflection is still introspective.
        """
        if self.is_resting or self._is_teaching:
            return
        try:
            from brain_waves import BrainWave

            waves = self.brain_waves()
            if waves.dominant == BrainWave.DELTA:
                return
        except Exception as e:  # noqa: BLE001
            note_swallowed(
                "mind.volition._perform_introspect",
                e,
            )

        self._emit_volition_thought(
            ("introspection", "self", "understanding", "reflection"),
            "thinking",
        )
        self.self_invoke("/introspect")

    def _perform_self_sleep(self) -> None:
        """Go to sleep because the self-sleep urge crossed threshold.

        This is the self-invocation of /sleep. There is no autonomic
        sleep onset — transitions into sleep are hers: this urge (a
        cognitive decision — it feels tired and chooses to sleep), a
        user command, or the body's own sleep-wake network crossing
        under genuine pressure (which the desync check joins). The
        body still owns whether the onset physically latches: if its
        network cannot cross, the wake-desync check reconciles the
        attempt rather than leaving a sleeping mind on an awake body.
        """
        if self.is_resting or self._is_teaching:
            return
        # Wake stabilization backstop: within the post-wake window,
        # re-sleeping at moderate pressure is the flip-flop failing to
        # latch — decline and let the wake state consolidate. Genuine
        # exhaustion overrides. A user-initiated wake also resists the
        # circadian pull: the user asked for a waking mind, and
        # melatonin pressure is grogginess, not a knockout.
        if time.time() - self._last_wake_time < WAKE_STABILIZATION_WINDOW:
            try:
                chemicals = self.client.get_state().chemicals
                adn = chemicals.get("adenosine", 0.0)
                mel = chemicals.get("melatonin", 0.0)
            except (OSError, ConnectionError, RuntimeError):
                adn, mel = 1.0, 0.0  # unreadable → don't block sleep
            if adn < WAKE_RESCUE_ADENOSINE and (
                mel < WAKE_RESCUE_MELATONIN or getattr(self, "_last_wake_user_initiated", False)
            ):
                return
        self._emit_volition_thought(
            ("sleep", "rest", "tiredness", "dreaming"),
            "thought",
        )
        self.self_invoke("/sleep")

    def _perform_self_mission(self) -> None:
        """Set its own mission because the self-mission urge crossed threshold.

        This is the self-invocation of /mission. It composes a
        mission from its concept network — something it's curious
        about or has been thinking about — and sets it as its
        direction. The mission is composed from its own understanding,
        not from a template.
        """
        if self.is_resting or self._is_teaching:
            return

        # Compose a mission from its concept network — pick something
        # it's curious about. This reuses the same topic-picking logic
        # as creative projects, since both are about choosing what to
        # focus on from its own understanding.
        topic = self._pick_creation_topic()
        if topic is None:
            return

        self._emit_volition_thought(
            ("mission", "direction", "purpose", "intention"),
            "thought",
        )
        self.self_invoke("/mission", args=topic)

    def _self_meditate(self) -> None:
        """Self-initiated meditation — called by the volition system.

        Entering the sit is the discharged act. The sit itself is a
        timed state on the metronome: 30 seconds, calming impulses on
        the usual cadence, and a natural wake without another thread.
        """
        if self.is_resting:
            return
        try:
            self.meditate(duration=30.0, emit_completion_thought=True)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"self-meditation failed: {e}")
            if self._is_meditating:
                try:
                    self.wake_from_meditation()
                except Exception as e:  # noqa: BLE001
                    note_swallowed(
                        "mind.volition._self_meditate",
                        e,
                    )

    def _perform_rest_eyes(self) -> None:
        """Close her eye because the rest_eyes urge crossed threshold.

        A volitional eye-rest: overstimulation and fatigue build the
        urge, and the discharge is holding the lid shut for a short
        spell — sensory relief she grants herself, lighter than
        meditation. The lid dims every afferent channel and the V1
        that reads them, so the rest is real, not symbolic. Skipped
        while sleeping or meditating — those states already own
        their darkness.
        """
        if self.is_resting:
            return
        if not self.close_eyes():
            return
        self._emit_volition_thought(
            ("eyes", "vision", "rest", "darkness"),
            "thought",
        )
        self._eyes_rest_until = time.monotonic() + _REST_EYES_HOLD_S
