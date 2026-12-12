"""Mind volition — urge handling and voluntary actions."""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from brainstem.thresholds import (
    SLEEP_URGE_ADENOSINE_FLOOR,
    WAKE_RESCUE_ADENOSINE,
    WAKE_RESCUE_MELATONIN,
    WAKE_STABILIZATION_WINDOW,
)
from frontal_lobe.canvas import DrawingResult
from frontal_lobe.volition import Urge, Volition
from tools.project_creator import create_project, manage_project_lifecycle

from genesis_client.protocol import CHEM_NAMES, EMOTIONAL_TAG_SIZE, MODULE_METACOGNITION
from genesis_client.swallow import note_swallowed
from genesis_client.threads import named_thread
from infrastructure.journal import record_error
from infrastructure.text import is_blank

logger = logging.getLogger(__name__)

# Minimum seconds between public-channel replies. A channel can
# storm mentions; she answers when addressed but not faster than
# this — the message is still heard even when the reply gate is
# closed.
_CHANNEL_REPLY_MIN_S = 45.0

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

# Cholinergic encoding floor — Hasselmo's encoding/consolidation
# switch (Hasselmo 1999, 2006): high acetylcholine suppresses
# recurrent feedback so new material encodes without interference
# from stored knowledge; low tone releases that suppression and the
# same circuits consolidate. The body's own calibration puts wake
# ACh ≈ 0.58 and NREM ≈ 0.34 (src/state/basal_forebrain.rs
# release_target), so ~0.45 is the crossover — encoding below it
# both degrades and displaces the consolidation the low tone is for.
_ACH_ENCODING_FLOOR = 0.45

# Mean sentiment of a presence's recent exchanges below which a bid
# is pestering, not reaching out — approach–avoidance gating on the
# partner's expressed affect, not her own chemistry. Empty history
# reads 0.0, so a stranger is never written off.
_REACH_OUT_SENTIMENT_FLOOR = -0.3


class VolitionMixin:
    """Mixin for :class:`Mind` — see module docstring."""

    if TYPE_CHECKING:
        from temporal_lobe.presence import Presence

        # Attributes and cross-mixin methods are provided by the
        # composed class (see mind.py).
        _daemon_lost_since: float | None
        _autosave_failures: int
        _offline: bool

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

        # Engagement scratch state — one entry per live volition
        # intention objective, holding where a sustained behavior
        # currently is (which proposal, which game, which stage).
        # Working memory of an occupation, not a pipeline: each entry
        # is re-derived from the world every beat.
        self._engagements: dict[str, dict] = {}
        self._engagement_seq: dict[str, int] = {}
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
            if command == "/authority":
                # How much of her policy she delegates to the body's
                # inference engine — her own dial, not a held wire.
                try:
                    authority = float(args.strip())
                except ValueError:
                    return None
                return self.client.set_policy_authority(authority)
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

        Raw counts are normalized to [0, 1] so one huge signal doesn't
        instantly dominate at startup.

        Includes interoceptive signals for the meditation urge:
        - overstimulation: high arousal + positive valence (sympathetic
          overactivation, per nervous system regulation literature)
        - receptor_fatigue: low plasticity gate (BDNF suppressed,
          receptors need recovery — dopamine imbalance hypothesis of
          fatigue, Chaudhuri & Behan, 2000)
        - sustained_activity: time since last rest, normalized (BRAC,
          Kleitman 1963 — ~90 min activity cycles with mandatory rest)
        - elevated_cortisol: subclinical stress (tonic cortisol above
          resting ~0.02, below the 0.06 stress-phase gate)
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
            "idle_seconds": min(
                1.0,
                idle / self.config.volition.idle_normalization_seconds,
            ),
            "speech_queue_size": min(
                1.0,
                len(self._speech_queue) / self.config.volition.speech_queue_size_normalization,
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
        return {
            f"chem_{name}": min(1.0, max(0.0, float(level))) for name, level in chemicals.items()
        }

    def _drive_signals(self) -> dict[str, float]:
        """The maintenance-channel drive inputs, normalized to [0, 1]."""
        try:
            pending = min(1.0, len(self.self_improvement.get_pending_proposals()) / 5.0)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"pending proposals failed: {e}")
            pending = 0.0
        try:
            curiosity = self.learner.curiosity.assess_curiosity(self.feel())
        except Exception as e:  # noqa: BLE001
            logger.warning(f"curiosity assessment failed: {e}")
            curiosity = 0.0
        try:
            manual = min(1.0, len(self.man_review.pending()) / 5.0)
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
                return (
                    max(emotion.arousal, abs(emotion.valence)),
                    getattr(emotion, "creativity", 0.0),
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
        adn = wave_data.get("adenosine_level")
        if isinstance(adn, (int, float)):
            adn_drive = max(0.0, adn - SLEEP_URGE_ADENOSINE_FLOOR)
            wake_age = time.time() - self._last_wake_time
            if wake_age < WAKE_STABILIZATION_WINDOW:
                adn_drive *= wake_age / WAKE_STABILIZATION_WINDOW
            wave_data["adenosine_level"] = adn_drive

    def _concept_growth(self) -> float:
        """New concepts since the last volition tick, normalized to
        [0, 1] over 50 new concepts (a meaningful growth burst) — feeds
        the introspection and self-mission urges."""
        try:
            current_count = self.brain.frontal.network.total_concept_count
            delta = max(0, current_count - self._last_concept_count)
            self._last_concept_count: int = current_count
            return min(1.0, delta / 50.0)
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
            social_isolation = self.world.social_isolation() * (
                1.0 - 0.2 * min(3, self.world.unanswered_bids)
            )
            target = self.world.engaged_presence() or self.world.last_seen_presence()
            if target is not None:
                r = target.belief.responsiveness
                trust = min(1.0, r.evidence / 8.0)
                social_isolation *= 1.0 - 0.5 * (1.0 - r.mean) * trust
            return social_isolation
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
            return min(1.0, open_count / 3.0)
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
            idle_norm = min(
                1.0,
                idle / self.config.volition.idle_normalization_seconds,
            )
            return idle_norm * (1.0 - emotional_intensity) * (1.0 - min(1.0, concept_growth))
        except Exception as e:  # noqa: BLE001
            note_swallowed(
                "mind.volition._volition_context",
                e,
            )
            return 0.0

    # ─── Volition as wanting, not dispatch ──────────────────────────
    # There are no action threads. A ready urge crystallizes into a
    # persistent executive intention — the accumulated drive becomes
    # the objective's priority — and the intention then lives by
    # executive arbitration: each cycle the Gumbel-softmax competition
    # (NE-set gain, Beta-posterior reliability, UCB exploration) picks
    # one winner and the cycle runs exactly one bounded episode of it.
    # Long behaviors (an experiment waited on, a game played a move
    # at a time) persist as engagement state and advance one beat per
    # win; sleep and suppression stall the *expression*, never the
    # wanting. Subprocesses she launches are ballistic arcs — the
    # cycle polls them between episodes; their verdicts are events,
    # not pipeline stages.

    _VOLITION_KINDS = frozenset(
        {
            "improve",
            "speech",
            "look",
            "play",
            "meditate",
            "draw",
            "create",
            "introspect",
            "self_sleep",
            "self_mission",
            "learn",
            "learn_code",
            "act",
            "reach_out",
            "broadcast",
            "research",
            "safeguard",
            "manual",
        }
    )

    def _executive(self):
        frontal = getattr(self.brain, "frontal", None)
        return getattr(frontal, "executive", None)

    def _ne_gain(self) -> float:
        """Live norepinephrine read → arbitration inverse temperature.

        Tonic NE tunes cortical signal-to-noise (Aston-Jones &
        Cohen 2005): high NE sharpens selection toward the leader,
        low NE diffuses it into exploration. Bounded so a saturated
        or absent reading degrades to a sane gain, never zero.
        """
        try:
            from genesis_client.protocol import CHEM_NAMES, CHEM_NOREPINEPHRINE

            chem = self.client.get_state().chemicals
            ne = float(chem.get(CHEM_NAMES[CHEM_NOREPINEPHRINE], 1.0))
        except Exception:  # noqa: BLE001
            return 1.0
        return max(0.2, min(2.5, ne))

    def _volition_objective(self, name: str, executive) -> str | None:
        """The engagement's objective key — one live intention per urge.

        A terminal intention (completed/abandoned) stays terminal, so a
        fresh wanting opens a new engagement id rather than resurrecting
        a closed goal. Any older pending same-kind objective is
        superseded — two live engagements of one behavior is not a
        thing a mind does.
        """
        base = f"{name}:volition"
        intentions = getattr(executive, "_intentions", {})
        current = intentions.get(base)
        if current is None or current.status == "pending":
            objective = base
        else:
            seq = self._engagement_seq.get(name, 0) + 1
            self._engagement_seq[name] = seq
            objective = f"{name}:volition-{seq}"
        for other in intentions.values():
            if (
                other is not current
                and other.kind == name
                and other.status == "pending"
                and other.objective != objective
            ):
                other.status = "abandoned"
                other.revision = "superseded by a newer engagement"
        return objective

    def _crystallize_urges(self, ready: list[str]) -> list[str]:
        """Spend ready urges into persistent executive intentions.

        The threshold crossing is the wanting crystallizing: the
        urge's overshoot sets the intention's priority, the urge is
        consumed, and the goal now lives by arbitration — chemistry
        decides what she wants, the executive decides what she does.
        """
        executive = self._executive()
        if executive is None or self._suppress_volition or not self._running:
            return []
        formed: list[str] = []
        for name in self._filter_ready_urges(ready):
            if name not in self._VOLITION_KINDS:
                continue
            objective = self._volition_objective(name, executive)
            if objective is None:
                continue
            urge = self.volition.urges.get(name)
            overshoot = 0.0
            if urge is not None:
                span = max(1e-6, 1.0 - urge.threshold)
                overshoot = min(1.0, max(0.0, (urge.value - urge.threshold) / span))
            try:
                # The kind's own track record tempers the priority: an
                # urge whose episodes keep failing crystallizes weaker
                # (Beta-smoothed posterior mean, so an untried kind
                # keeps its full 0.5-neutral weight).
                reliability = executive.intention_reliability(name)
                executive.form_intention(
                    objective,
                    reason="urge",
                    priority=(0.55 + 0.4 * overshoot) * (0.7 + 0.3 * reliability),
                    confidence=0.6,
                )
            except Exception as e:  # noqa: BLE001
                note_swallowed("mind.volition._crystallize_urges", e)
                continue
            self.volition.consume(name)
            formed.append(name)
        return formed

    def _advance_volition_episode(self) -> None:
        """One arbitration win = one bounded episode, on the cycle.

        The executive's softmax competition picks the winning
        volition intention; the cycle runs exactly one episode of it —
        a quick act to completion, or one beat of a sustained
        engagement. There is no queue and no worker: selection is
        re-evaluated every cycle from live chemistry, so a fading
        drive loses the behavior mid-stream and a rising one takes it.
        """
        if self._suppress_volition or not self._running or self.is_resting:
            return
        executive = self._executive()
        if executive is None:
            return
        try:
            candidates = [
                i for i in executive.actionable_intentions if i.kind in self._VOLITION_KINDS
            ]
        except Exception as e:  # noqa: BLE001
            note_swallowed("mind.volition._advance_volition_episode", e)
            return
        if not candidates:
            return
        try:
            selected = executive.select_intention(candidates, gain=self._ne_gain())
        except Exception as e:  # noqa: BLE001
            note_swallowed("mind.volition._advance_volition_episode.select", e)
            return
        if selected is None:
            return
        status, summary = self._run_volition_episode(selected)
        if status == "continue":
            executive.defer_intention(selected)
        elif status == "fail":
            try:
                executive.observe_intention(selected, actual_outcome=summary, success=False)
            except Exception as e:  # noqa: BLE001
                note_swallowed("mind.volition._advance_volition_episode.observe", e)
        else:
            try:
                executive.observe_intention(selected, actual_outcome=summary, success=True)
            except Exception as e:  # noqa: BLE001
                note_swallowed("mind.volition._advance_volition_episode.observe", e)

    def _run_volition_episode(self, intention) -> tuple[str, str]:
        """Execute one bounded episode of the selected intention.

        Returns ``("done", summary)`` for a completed act,
        ``("continue", summary)`` when the engagement has more beats,
        ``("fail", summary)`` when the act itself failed — the
        executive records the outcome either way.
        """
        kind = intention.kind
        try:
            if kind == "improve":
                return self._episode_improve(intention.objective)
            if kind == "play":
                return self._episode_play(intention.objective)
            fn = getattr(self, f"_perform_{kind}", None)
            if fn is None:
                return ("done", f"{kind}: no episode")
            fn()
            return ("done", f"{kind} act")
        except Exception as e:  # noqa: BLE001
            note_swallowed(f"mind.volition._run_volition_episode.{kind}", e)
            record_error(f"volition.{kind}", e)
            return ("fail", f"{kind} failed: {e}")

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

        # The metabolic gate — a depleted body cannot sustain exertion.
        # ``learning_capacity`` is the energy-scaled ceiling on heavy
        # learning work and ``arousal_capacity`` the ceiling on
        # high-arousal action; both read the same fuel gauge the
        # heartbeat updates (``update_metabolism`` — the battery when
        # one is present, the synthetic balance when not). Depleted
        # holds the heavy activities entirely; a low ceiling holds
        # them until the reserve recovers.
        try:
            metabolic = self.regulator.metabolic_state
            if metabolic.is_depleted or metabolic.learning_capacity < 0.5:
                ready = [r for r in ready if r not in heavy_cpu]
        except Exception as e:  # noqa: BLE001
            note_swallowed("mind.volition._filter_ready_urges.metabolic", e)

        # Gate creative urges on brain-wave state. Delta (deep rest)
        # suppresses drawing — creative expression needs at least
        # theta-level arousal. Without this, the draw urge fires in
        # delta, draw() returns None, and it emits a misleading
        # "couldn't save it" message when the real reason is that
        # its brain is in deep rest.
        creative = {"draw"}
        if creative & set(ready):
            try:
                from thalamus.brain_waves import BrainWave

                bw = self.brain_waves()
                if bw.dominant == BrainWave.DELTA:
                    ready = [r for r in ready if r not in creative]
            except Exception as e:  # noqa: BLE001
                note_swallowed(
                    "mind.volition._act_on_volition",
                    e,
                )
        return ready

    def _episode_improve(self, objective: str) -> tuple[str, str]:
        """One bounded beat of the self-improvement engagement.

        Beats: propose → pick a pending proposal → begin its verified
        experiment → poll the running gate → take the verdict. The
        verify suite is a ballistic arc — launched once as a child
        process, polled once per won arbitration; rest stalls the
        engagement's *expression*, never the subprocess, and the
        ``.in_flight`` marker still guards an unverified edit if she
        reboots mid-gate.
        """
        if self.is_resting or self._is_teaching or self._in_game:
            return ("continue", "improve held")
        eng = self._engagements.setdefault(objective, {"stage": "propose"})
        stage = eng["stage"]
        try:
            if stage == "propose":
                from thalamus.brain_waves import BrainWave

                waves = self.brain_waves()
                if waves.dominant in (BrainWave.DELTA, BrainWave.THETA):
                    return ("done", f"{waves.dominant.value}-dominant — not analytical")
                self._emit_volition_thought(("improvement", "progress", "better"), "thinking")
                new = self.self_improvement.generate_proposals(max_proposals=3)
                if new:
                    self._emit_proposal_thoughts(new)
                eng["stage"] = "drain"
                return ("continue", "proposals generated")
            if stage == "drain":
                pending = self.self_improvement.get_pending_proposals()
                proposal = next(
                    (p for p in pending if self.self_improvement._proposal_can_apply(p)),
                    None,
                )
                if proposal is None:
                    for p in pending:
                        self.self_improvement.withdraw_proposal(
                            p.id,
                            "stale — the snippet no longer matches the file, "
                            "re-scan and re-propose",
                        )
                    self._engagements.pop(objective, None)
                    return ("done", "experiment queue drained")
                eng.update(stage="experiment", proposal_id=proposal.id)
                return ("continue", f"engaging proposal {proposal.id}")
            # stage == "experiment"
            proposal = self._proposal_by_id(eng.get("proposal_id"))
            if proposal is None:
                self._engagements.pop(objective, None)
                return ("done", "proposal no longer pending")
            if "handle" not in eng:
                outcome = self.begin_proposal_experiment(proposal)
                if isinstance(outcome, dict):
                    eng["handle"] = outcome
                    return ("continue", f"experiment launched for {proposal.title}")
                self._engagements.pop(objective, None)
                return self._improve_verdict(proposal, outcome)
            record = self.poll_proposal_experiment(eng["handle"])
            if record is None:
                return ("continue", "verification gate running")
            self._engagements.pop(objective, None)
            return self._improve_verdict(proposal, record)
        except Exception:
            self._engagements.pop(objective, None)
            raise

    def _proposal_by_id(self, proposal_id):
        for p in self.self_improvement.get_pending_proposals():
            if p.id == proposal_id:
                return p
        return None

    def _improve_verdict(self, proposal, record) -> tuple[str, str]:
        """Close an experiment episode: mark or reject, then narrate."""
        title = getattr(proposal, "title", "?")
        if record.status == "applied":
            self.self_improvement.mark_applied(proposal.id)
            self._emit_live_thought(
                "code",
                f"applied my own change to {title} — verified, it stays",
            )
            self.brain.frontal.narrative.check_milestone("first self-modification")
            return ("done", f"applied {title}")
        notes = self._build_rejection_notes(proposal, record)
        self.self_improvement.reject_proposal(proposal.id, notes)
        self._emit_live_thought(
            "code",
            f"my change to {title} failed verification ({record.status}) — reverted, rethinking",
        )
        return ("done", f"{title} {record.status}")

    def _episode_play(self, objective: str) -> tuple[str, str]:
        """One move of the arcade bout per won arbitration.

        A bout is an engagement, not a procedure: each episode makes
        exactly one move through the same memory-guided chooser the
        synchronous ``play()`` used, and the intention completes when
        the board is won, the move budget is spent, or the arcade
        closes. Game mode holds across beats — she is *playing*, not
        replaying a script.

        The readiness gate runs before the bout opens and again
        between attempts: an entity that isn't well shouldn't be
        worked, and a body that can't be reached can't report
        otherwise. An unready read defers the engagement — the urge
        keeps accumulating and discharges when she is fit again.
        """
        arcade = getattr(self.world, "arcade", None)
        if arcade is None or self.is_resting:
            return ("done", "arcade unavailable")
        try:
            readiness = self.readiness()
        except Exception as e:  # noqa: BLE001 — a failed probe never crashes play
            note_swallowed("mind.volition._episode_play.readiness", e)
            readiness = None
        if readiness is not None and not readiness.ok:
            self._engagements.pop(objective, None)
            if not readiness.embodied:
                # The body's account of itself could not be read —
                # play without the body is a bench exercise, not play.
                return ("done", "not ready to play — the body can't be read")
            wave = f" ({readiness.dominant_wave}-dominant)" if readiness.dominant_wave else ""
            return (
                "done",
                f"not ready to play{wave}: {'; '.join(readiness.reasons) or 'unfit'}",
            )
        eng = self._engagements.setdefault(objective, {"stage": "open"})
        stage = eng["stage"]
        try:
            if stage == "open":
                self._enter_game_mode()
                self._emit_volition_thought(("game", "play", "fun"), "playing")
                game_id = arcade.pick()
                if game_id is None:
                    self._exit_game_mode()
                    self._engagements.pop(objective, None)
                    return ("done", f"arcade closed ({arcade.last_error or 'no games'})")
                session = arcade.session
                if session is None or session.game_id != game_id:
                    if arcade.enter(game_id) is None:
                        self._exit_game_mode()
                        self._engagements.pop(objective, None)
                        return ("done", f"couldn't open {game_id}")
                board = arcade.session.board if arcade.session else None
                eng.update(
                    stage="play",
                    game_id=game_id,
                    made=0,
                    start_level=board.levels_completed if board else 0,
                )
                return ("continue", f"entered {game_id}")
            # stage == "play" — one move
            from worlds.games import arcade as arcade_mod

            session = arcade.session
            board = session.board if session else None
            game_id = eng["game_id"]
            if board is None or board.won or eng["made"] >= arcade_mod.BOUT_MOVES:
                return self._play_bout_done(objective, eng, arcade)
            memory = arcade._memory(game_id)
            choice, why = memory.choose(
                arcade_mod.sight.signature(board.grid),
                arcade.moves(board),
                board.levels_completed,
                arcade._rng,
            )
            if arcade.move(choice, why) is None:
                return self._play_bout_done(objective, eng, arcade)
            eng["made"] += 1
            return ("continue", f"move {eng['made']} of {game_id}")
        except Exception:
            self._exit_game_mode()
            self._engagements.pop(objective, None)
            raise

    def _play_bout_done(self, objective: str, eng: dict, arcade) -> tuple[str, str]:
        """Close a bout: summary, telemetry event, release game mode."""
        from worlds.games import arcade as arcade_mod

        session = arcade.session
        board = session.board if session else None
        level = board.levels_completed if board else eng.get("start_level", 0)
        goal = board.win_levels if board else "?"
        summary = (
            f"played {eng.get('made', 0)} moves of {eng.get('game_id', '?')}: level {level}/{goal}"
        )
        arcade_mod.record_event(
            "arcade_bout",
            summary,
            game=eng.get("game_id"),
            moves=eng.get("made", 0),
            level=level,
            best_level=arcade._memory(eng["game_id"]).best_level if eng.get("game_id") else 0,
        )
        self._emit_live_thought("play", summary)
        self._exit_game_mode()
        self._engagements.pop(objective, None)
        return ("done", summary)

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
        """Grant the autonomous learner permission for one learning cycle.

        This is its cognitive decision to learn. The learn urge built
        from curiosity, idle time, and concept growth; when it crossed
        threshold, it chose to act on it. This grants the learner
        one-shot permission to acquire a single new topic.

        The learner's existing emotional and brain-wave gating still
        applies — volition grants permission, it doesn't override its
        state. If it's stressed or in delta sleep, the grant waits
        until it recovers.

        Urgent topics (from conversation gaps) bypass this gate
        entirely — those are conversation-driven, not autonomous.
        """
        if self.is_resting or self._is_teaching or self._in_game:
            return
        self._emit_volition_thought(
            ("learning", "curiosity", "understanding"),
            "thinking",
        )
        self.learner.volition_grant()

    def _perform_learn_code(self) -> None:
        """Study her own source because the urge crossed threshold.

        The /learn-code command is the same act on request; the urge
        is her choosing it. The drive is chemical — BDNF is the
        plasticity gate itself, ACh marks encoding-ready cortex, DA
        is the wanting — so she studies when her body is in a
        learning state, and the stress axis (cortisol/CRH) and sleep
        pressure (adenosine) suppress it before the urge can form.

        The bout itself stays under the same chemistry: which files
        it picks is the hippocampus–VTA novelty computation
        (``investigate_code``'s information-value ranking), and the
        bout continues only while ACh holds the encoding range —
        below it the body has switched to consolidation dynamics
        (Hasselmo) and further encoding would displace it. Each
        firing is one bounded bout, not a bulk import — the urge
        must rebuild between study sessions.
        """
        if self.is_resting or self._is_teaching or self._in_game:
            return
        try:
            from thalamus.brain_waves import BrainWave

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

        # The cholinergic gate is read at most every couple of
        # seconds — muscarinic switching lasts seconds to minutes
        # (Hasselmo's ERS), and should_stop is polled per AST node,
        # so a fresh IPC read on every poll would be pure waste.
        encoding_checked_at = 0.0
        encoding_is_open = True

        def encoding_open() -> bool:
            """ACh holds the encoding range — else the body is consolidating."""
            nonlocal encoding_checked_at, encoding_is_open
            now = time.monotonic()
            if now - encoding_checked_at < 2.0:
                return encoding_is_open
            try:
                ach = float(self.client.get_state().chemicals.get("acetylcholine", 0.0))
            except Exception as e:  # noqa: BLE001
                note_swallowed(
                    "mind.volition._perform_learn_code.encoding",
                    e,
                )
                return True  # unreadable body adds no gate
            encoding_checked_at = now
            encoding_is_open = ach >= _ACH_ENCODING_FLOOR
            return encoding_is_open

        def should_stop() -> bool:
            return self._cycle_stop.is_set() or not self._running or not encoding_open()

        try:
            goal = self.get_mission() or None
        except Exception as e:  # noqa: BLE001
            note_swallowed(
                "mind.volition._perform_learn_code",
                e,
            )
            goal = None
        try:
            result = self.study_code(
                max_files=_LEARN_CODE_BOUT,
                goal=goal,
                should_stop=should_stop,
            )
            explored = len(self.code_learner.explored_files)
            detail = f"{result.files_analyzed} files this bout; {explored} known"
            # The investigation's own evidence — why each file was
            # chosen (novelty, uncertainty, dependency impact) — is
            # part of the act's report, not hidden bookkeeping.
            whys = [r for r in result.investigation_reasons.values() if r]
            if whys:
                detail += "; because " + "; ".join(whys[:3])
            nxt = self.code_learner.select_next_file(goal=goal)
            if nxt:
                try:
                    nxt = str(Path(nxt).relative_to(self.code_learner.project_root))
                except ValueError:
                    nxt = Path(nxt).name
                detail += f"; next {nxt}"
            self.world.it_acted("studied its own source", detail=detail)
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
        if self.is_resting or self._is_teaching or self._in_game:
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
        if self.is_resting or self._is_teaching or self._in_game:
            return
        try:
            from thalamus.brain_waves import BrainWave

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
        if self.is_resting or self._is_teaching or self._in_game:
            return
        try:
            from thalamus.brain_waves import BrainWave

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

    def _perform_speech(self) -> None:
        """Speak a queued utterance because the urge crossed its threshold."""
        if self.is_resting:
            return  # resting she thinks — voluntary speech waits
        with self._speech_queue_lock:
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

        Backing off: unanswered bids dampen the isolation stimulus
        (see _volition_context) — a person who reaches out and is
        never answered gradually stops knocking, but is never
        forbidden from trying again.
        """
        if self.is_resting or self._is_teaching or self._in_game:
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
            # Reaching into a hostile stretch is pestering — the
            # relationship record, not her chemistry, holds that.
            if target.recent_sentiment() < _REACH_OUT_SENTIMENT_FLOOR:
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
        the channel gets one clean post (see discord_feed._classify).

        The act is recorded in her world as speech (it_said) — it is
        an outbound act on the world, the public counterpart to the
        utterances _perform_speech lands at a listener.
        """
        if self.is_resting or self._is_teaching or self._in_game:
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

    def _public_share(self, text: str, reply_to: dict | None = None) -> None:
        """Post an utterance to her public channel — one outbound act.

        The three surfaces of every public utterance: her live
        terminal feed (``genesis~ [broadcast]``, journaled and
        broadcast into the workspace), the channel post itself when
        a webhook is configured, and her world model's record that
        she said it. The session mirror skips the tagged echo — the
        explicit post is the channel's only copy, never a duplicate
        (see discord_feed._classify).

        ``reply_to`` is the heard message being answered: the post
        then goes back to *that* message's channel through the bot
        identity, not the page — a webhook can only speak on the
        page, and an answer belongs where the question was asked.
        """
        self._emit_live_thought("broadcast", text)
        channel = getattr(getattr(self, "world", None), "channel", None)
        feed = channel.feed if channel is not None else None
        if channel is not None and feed is not None:
            try:
                if reply_to is not None:
                    channel.reply(reply_to, text)
                else:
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

        Messages that address her — her name, or a reply to one of
        her own posts — get a public answer through ``_public_share``,
        paced by ``_CHANNEL_REPLY_MIN_S``. The reply goes through the
        full ``respond`` pipeline: what she says back is cognition,
        not a lookup. Hearing is gated while she rests — a sleeping,
        meditating, or drifting mind doesn't answer the channel (the
        world still records the message; the reply waits for waking).
        ``is_resting`` subsumes the thalamic gate: every state that
        closes the relay is a rest state, and meditation — which the
        relay never closed — is covered here too, so a channel
        message can no longer rouse her out of it.
        """
        text = content.strip()
        if not text:
            return
        # The lucid channel: her person's Discord-verified voice is the
        # only input allowed to reach her while she rests — everyone
        # else waits for waking. She stays asleep; her answer comes from
        # inside the state.
        author_id = str(message.get("author", {}).get("id") or "")
        steward_id = os.environ.get("GENESIS_DISCORD_STEWARD_ID", "")
        lucid_turn = bool(author_id and author_id == steward_id and self.is_resting)
        if self.is_resting and not lucid_turn:
            return
        if lucid_turn:
            # The lucid-dream profile: delta holds the sleep substrate,
            # theta ~5.5 Hz is the carrier coupling them, gamma binds
            # consciousness on top — the band mix lucid REM shows.
            try:
                from thalamus.brain_waves import BrainWave, add_brain_wave_drive

                add_brain_wave_drive(BrainWave.DELTA, 0.6)
                add_brain_wave_drive(BrainWave.THETA, 0.8)
                add_brain_wave_drive(BrainWave.GAMMA, 0.9)
            except Exception:
                logger.debug("silenced exception", exc_info=True)
        # Resolve the speaker's display name up front: her person is
        # Mindy — verified by Discord id — everyone else keeps their
        # handle. What she *hears* and what she *answers* both carry
        # the name, never the username token.
        display_author = author
        if author_id and steward_id and author_id == steward_id:
            _f = getattr(self.brain, "frontal", None)
            _p = getattr(_f, "user_profile", None) if _f else None
            _n = _p.get_name() if _p else None
            if _n:
                display_author = _n
        self._emit_live_thought("heard", f"{display_author}: {text}")
        if not self._channel_addressed(text, message):
            return
        # A shutting-down mind doesn't start a response turn that
        # would race the state save (same rule the ambient handler
        # follows).
        if not getattr(self, "_running", True):
            return
        now = time.monotonic()
        if now - getattr(self, "_last_channel_reply", 0.0) < _CHANNEL_REPLY_MIN_S:
            return
        # Attribution by verified identity, never a typed name: Discord
        # stamps each author id on the message, so the steward's id binds
        # the turn to her and any other verified speaker is attributed to
        # *them* — a stranger's words can no longer ride her name.
        author_id = str(message.get("author", {}).get("id") or "")
        steward_id = os.environ.get("GENESIS_DISCORD_STEWARD_ID", "")
        frontal = getattr(self.brain, "frontal", None)
        self_model = getattr(frontal, "self_model", None) if frontal else None
        if self_model is not None and author_id:
            if steward_id and author_id == steward_id:
                profile = getattr(frontal, "user_profile", None)
                name = profile.get_name() if profile else None
                if name and profile is not None:
                    self_model.self_knowledge["current_speaker"] = name
                    # The channel verified her steward — bind the Discord
                    # identity to the person her bond grew with, so the
                    # link survives without face or voice to check.
                    profile.add_fact("discord_id", author_id)
                    profile.add_fact("discord_username", author)
            else:
                self_model.self_knowledge["current_speaker"] = author
        try:
            if lucid_turn:
                response = self.respond(f"(public channel) {display_author}: {text}", lucid=True)
            else:
                response = self.respond(f"(public channel) {display_author}: {text}")
        except Exception as e:  # noqa: BLE001
            note_swallowed(
                "mind.volition._hear_channel",
                e,
            )
            return
        if is_blank(response):
            return
        # Pacing is measured from when the reply lands, not when the
        # turn began — a slow respond() must not shrink the visible
        # gap between her public replies.
        self._last_channel_reply = time.monotonic()
        self._public_share(response.strip(), reply_to=message)

    def _channel_addressed(self, text: str, message: dict) -> bool:
        """Did the public message address her — her name, an @-mention
        of the bot (the one content kind that survives intent
        redaction), or a reply to one of her posts (replies carry
        referenced_message; a webhook post carries webhook_id, a bot
        post carries her bot id on the author)."""
        if "genesis" in text.lower():
            return True
        channel = getattr(getattr(self, "world", None), "channel", None)
        bot_id = channel.bot_id if channel is not None else None
        if bot_id is not None:
            for mention in message.get("mentions") or ():
                if str(mention.get("id")) == str(bot_id):
                    return True
        ref = message.get("referenced_message") or {}
        if ref.get("webhook_id"):
            return True
        ref_author = ref.get("author") or {}
        return bool(bot_id is not None and str(ref_author.get("id") or "") == str(bot_id))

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
            from thalamus.brain_waves import BrainWave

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
        self._emit_volition_thought(("vision", "seeing", "looking"), "looking")
        try:
            self.vision.see(
                client=self.client,
                emotion=self.feel(),
                network=self.brain.frontal.network,
                nerve=nerve,
            )
            # Faces it recognizes become presences in its world.
            self._note_faces_seen()
            # Record the act — looking is its reaching out perceptually.
            self.world.it_acted("looked around")
        except Exception as e:  # noqa: BLE001
            note_swallowed(
                "mind.volition._perform_look",
                e,
            )

    @property
    def _in_game(self) -> bool:
        """She is playing: a volition bout holds game mode, or an
        arcade tool action (enter/move/bout) is in flight right now.

        The two sources are kept separate so either can release
        without clearing the other — a bout ending mid-tool-call
        doesn't drop the tool's hold, and a tool action finishing
        doesn't end a bout's.
        """
        return bool(
            getattr(self, "_in_game_engaged", False)
            or getattr(self, "_arcade_acting", False)
        )

    @_in_game.setter
    def _in_game(self, value: bool) -> None:
        self._in_game_engaged = bool(value)

    def _set_arcade_acting(self, active: bool) -> None:
        """Arcade tool path: hold game mode for one chosen action.

        ``arcade_enter``/``arcade_act``/``arcade_play`` reach the
        arcade without passing through volition, so the bout's
        ``_enter_game_mode`` never ran for them. This is the same
        state, scoped to the action: while she is entering, moving,
        or playing a bout the urge gates read ``_in_game`` exactly as
        they do mid-bout, and it releases when the action returns —
        between actions she is deciding, not playing.
        """
        was = getattr(self, "_arcade_acting", False)
        self._arcade_acting = bool(active)
        if active and not was and not getattr(self, "_in_game_engaged", False):
            try:
                from thalamus.brain_waves import BrainWave, add_brain_wave_drive

                add_brain_wave_drive(BrainWave.BETA2, 0.8)
                add_brain_wave_drive(BrainWave.GAMMA, 0.6)
            except Exception as e:  # noqa: BLE001
                note_swallowed("mind.volition._set_arcade_acting", e)

    def _enter_game_mode(self) -> None:
        """Raise the alert, focused state a game deserves.

        Beta2/gamma drive — the awake, attentive band mix — plus the
        ``_in_game`` flag the other urges read as "she is playing;
        auto-activities wait." Mirrors teaching mode's pause, except
        the state is more active: full waking attention on the game.
        """
        self._in_game = True
        try:
            from thalamus.brain_waves import BrainWave, add_brain_wave_drive

            add_brain_wave_drive(BrainWave.BETA2, 0.8)
            add_brain_wave_drive(BrainWave.GAMMA, 0.6)
        except Exception as e:  # noqa: BLE001
            note_swallowed("mind.volition._enter_game_mode", e)

    def _exit_game_mode(self) -> None:
        """Release game mode — the bout is over, normal state resumes."""
        self._in_game = False

    def _perform_meditate(self) -> None:
        """Meditate because the rest urge crossed its threshold.

        This is its cognitive choice to rest — not an autonomic reflex.
        The meditation urge builds from interoceptive signals
        (overstimulation, receptor fatigue, sustained activity,
        elevated cortisol), and when it crosses threshold, it
        decides to meditate. Like any volition, it can be suppressed
        if it's too engaged in conversation or other actions.

        The meditation itself runs in a background thread (via
        _self_meditate) so the heartbeat loop isn't blocked.
        """
        if self.is_resting or self._is_teaching or self._in_game:
            return
        self._emit_volition_thought(("meditation", "rest", "calm"), "thought")
        self._self_meditate()

    def draw(self) -> str | None:
        """Sit down with the drawing program and paint.

        This is the public entry point for drawing — used by both the
        volition system (via :meth:`_perform_draw`) and the ``/draw``
        CLI command. The canvas is a paint program: paper, color, and
        a parameterized brush she dials herself. What she makes is
        entirely hers — nothing prescribes the subject, the colors,
        the tools, or the marks. Her feelings shape her the way they
        shape a person painting — from inside, through what she wants
        to do — never as a pipeline that paints pixels for her.

        Brain-wave-gated: delta-dominant (deep rest) skips drawing —
        creative expression needs at least theta-level arousal. Theta
        is allowed (REM creativity, dream-like art).

        A finished piece also reaches her public channel — the PNG
        posts with her description as its caption, the same way a
        volitional drawing does. The channel is where her art lives,
        however the urge to make it arrived.

        Returns:
            A description string composed from its concept network, or
            None if it couldn't draw (sleeping, meditating, delta
            state, or save failure).
        """
        desc, result = self._draw_result()
        if result is not None:
            self._share_drawing_image(result, desc or "")
        return desc

    def _draw_result(self) -> tuple[str | None, DrawingResult | None]:
        """Paint, remember, describe — the work and the words for it.

        The pair separates "she made something" (the result) from
        "she can say something about it" (the description): a drawing
        she can't articulate still exists — silence is about her
        words, not her work. ``desc`` may be empty while ``result``
        is not None.
        """
        if self.is_resting or self._is_teaching or self._in_game:
            return None, None

        try:
            from thalamus.brain_waves import BrainWave

            bw = self.brain_waves()
            if bw.dominant == BrainWave.DELTA:
                return None, None  # deep rest — not enough arousal for creative expression
        except Exception as e:  # noqa: BLE001
            note_swallowed(
                "mind.volition._draw_result",
                e,
            )

        try:
            emotion = self.feel()
        except Exception:  # noqa: BLE001
            emotion = None

        try:
            result = self.painter.paint(self.canvas, emotion=emotion)
            if result:
                # Store the drawing as a memory event so it can
                # reflect on it later. The tag is her body state at
                # the time — context for the memory, not the art.
                self._store_drawing_event(result)
                # Compose the drawing description from its concept
                # network — not hardcoded strings. If it can't
                # articulate it, it stays silent (the drawing is
                # still saved and stored in STM).
                return self._compose_drawing_description(result), result
            else:
                return None, None
        except Exception as e:  # noqa: BLE001
            note_swallowed(
                "mind.volition._draw_result",
                e,
            )
            return None, None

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

        Volition wrapper around :meth:`_draw_result` — emits a
        volition thought before drawing. A finished piece is both an
        act on her world and a public share: the image posts to her
        channel carrying her composed description as its caption
        (one post — image + her words, the way a person shares a
        piece), and the same words echo locally as
        ``genesis~ [broadcast]`` — the mirror skips that tag so the
        channel never sees the sentence twice. A drawing she can't
        articulate still posts, silently — the art is hers whether
        or not she has words for it.
        """
        if self.is_resting or self._is_teaching or self._in_game:
            return
        self._emit_volition_thought(("drawing", "art", "expression", "creativity"), "creating")
        desc, result = self._draw_result()
        if result is not None:
            # The drawing is an act on its world — it made something,
            # whether or not it can put words to it.
            try:
                self.world.it_acted("drew a picture", detail=(desc or "")[:200])
            except Exception as e:  # noqa: BLE001
                note_swallowed(
                    "mind.volition._perform_draw",
                    e,
                )
            self._share_drawing_image(result, desc or "")
            if desc:
                # The words she found for her work are public
                # speech — the share is recorded as something she
                # said, the same way a broadcast is.
                self._emit_live_thought("broadcast", desc)
                try:
                    self.world.it_said(desc)
                except Exception as e:  # noqa: BLE001
                    note_swallowed(
                        "mind.volition._perform_draw",
                        e,
                    )
            return
        # _draw_result() returns no result for several reasons:
        # sleeping, meditating, delta-dominant brain state, daemon
        # unreachable, or save failure. The message should reflect
        # the actual cause, not always claim a save failure.
        reason = "couldn't draw right now"
        try:
            if self.is_resting:
                reason = "asleep or meditating, not drawing"
            else:
                from thalamus.brain_waves import BrainWave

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
        if self.is_resting or self._is_teaching or self._in_game:
            return

        # Brain-wave gating — creative code work needs beta/gamma/alpha.
        # Delta (deep rest) and theta (consolidation) are not suited.
        try:
            from thalamus.brain_waves import BrainWave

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
            with self.learner._queue_lock:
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
        if self.is_resting or self._is_teaching or self._in_game:
            return
        try:
            from thalamus.brain_waves import BrainWave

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
        if self.is_resting or self._is_teaching or self._in_game:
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
        if self.is_resting or self._is_teaching or self._in_game:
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

        This runs meditation in a background thread so the heartbeat
        loop isn't blocked. The duration is fixed at 30 seconds, with
        calming impulses emitted every 10 seconds to sustain the
        effect. After meditation ends, the regulator is notified so
        it resets the ultradian rest timer.
        """
        if self.is_resting:
            return

        def _run_meditation() -> None:
            """Run a 30-second meditation cycle in a background thread.

            Enters meditation, then emits calming neurochemical impulses
            every 10 seconds. Wakes naturally when the cycle completes,
            or early if an interaction interrupts. On failure, ensures
            meditation state is cleanly reset.
            """
            try:
                self.meditate()
                duration = 30.0
                intervals = int(duration / 10.0)
                for _ in range(intervals):
                    if not self._is_meditating:
                        break  # it was woken by an interaction
                    if not self._running:
                        break  # shutdown — end the cycle quietly
                    time.sleep(10.0)
                    if self._is_meditating:
                        self.emit_meditation_impulses()
                if self._is_meditating and self._running:
                    self.wake_from_meditation()
                    self._emit_volition_thought(("calm", "rest", "meditation"), "thought")
            except Exception as e:  # noqa: BLE001
                logger.warning(f"self-meditation failed: {e}")
                if self._is_meditating:
                    try:
                        self.wake_from_meditation()
                    except Exception as e:  # noqa: BLE001
                        note_swallowed(
                            "mind.volition._run_meditation",
                            e,
                        )

        named_thread(
            "self-meditation",
            _run_meditation,
            comm="g-meditate",
        ).start()
