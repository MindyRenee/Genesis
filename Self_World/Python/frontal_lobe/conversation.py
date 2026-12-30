"""Mind conversation — respond pipeline and user-facing I/O."""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from typing import TYPE_CHECKING, Any

from Self_World.Python.frontal_lobe.identity import EmergentIdentitySource, IdentityStage
from Self_World.Python.frontal_lobe.prefrontal import CognitiveState
from Self_World.Python.genesis_client.protocol import (
    CHEM_NOREPINEPHRINE,
    MODULE_LANGUAGE,
    MODULE_SENSORY,
)
from Self_World.Python.genesis_client.threads import named_thread
from Self_World.Python.parietal_lobe.delta import perceive_change
from Self_World.Python.parietal_lobe.grid import Grid
from Self_World.Python.parietal_lobe.grounding import ground_scene, scene_facts
from Self_World.Python.parietal_lobe.scene import Scene
from Self_World.Python.parietal_lobe.scene import perceive as _scene_perceive
from Self_World.Python.temporal_lobe.base import Thought
from Self_World.Python.temporal_lobe.events import EventKind
from Self_World.Python.temporal_lobe.presence import PresenceKind
from Self_World.Python.thalamus.relay import KIND_HEARD

if TYPE_CHECKING:
    from collections.abc import Callable

    from Self_World.Python.temporal_lobe.events import ExternalEvent

logger = logging.getLogger(__name__)

# How long the recovery thread waits for a timed-out think() worker to
# exit before declaring it wedged. Python cannot kill a thread, so this
# only bounds the *wait*; the point is that the wait terminates, the
# condition gets reported, and `_think_recovery_active` is cleared so
# the state is observable rather than silently permanent.
_THINK_RECOVERY_JOIN_S = 30.0

# Default bound on one conversational turn's think() call. The timeout
# exists to catch a *wedged* worker (blocked on I/O), not a legitimately
# slow host — a grown concept network makes spread activation and memory
# retrieval take tens of seconds on modest hardware. GENESIS_THINK_TIMEOUT_S
# overrides it.
_DEFAULT_THINK_TIMEOUT_S = float(os.environ.get("GENESIS_THINK_TIMEOUT_S", "60"))

# Relation grounding bound — a scene's relations are quadratic in its
# object count, so a field busier than this grounds its objects only.
# The pairwise structure of a crowded scene is noise at semantic
# resolution anyway.
_PERCEPT_RELATION_LIMIT = 40

# Wall-clock bound on one spatial-task solve. The reasoner's own
# default (30s) suits an offline benchmark; a percept arrives on the
# sender's thread, so the live channel gets a tighter budget — the
# exemplar inductor still answers simple rules instantly, and beam
# search returns its best near-miss rather than running unbounded.
_SPATIAL_TASK_BUDGET_S = 10.0


def _percept_grid(percept: Any) -> Grid | None:
    """Coerce a structured percept into a ``Grid``, or None.

    Accepts a ``Grid`` directly, an array-like object (``tolist()``),
    nested int lists/tuples, or a dict carrying one under ``"grid"``.
    Anything else is not a spatial field and returns None.
    """
    if isinstance(percept, Grid):
        return percept
    if isinstance(percept, dict):
        percept = percept.get("grid")
        if percept is None:
            return None
    if hasattr(percept, "tolist"):
        percept = percept.tolist()
    if isinstance(percept, (list, tuple)) and percept:
        try:
            return Grid.from_lists([list(r) for r in percept])
        except (TypeError, ValueError):
            return None
    return None


def _spatial_task(percept: Any) -> tuple[list, list[Grid]] | None:
    """Coerce a percept payload into a spatial task, or None.

    A task payload is a dict carrying ``transitions`` — ``[before,
    after]`` grid pairs demonstrating the rule — and ``queries`` —
    grids to predict. Grids are nested int lists, the same shape
    ``_percept_grid`` accepts. Anything malformed returns None: a bad
    payload is carried as data but never breaks perception.
    """
    if not isinstance(percept, dict):
        return None
    raw_transitions = percept.get("transitions")
    raw_queries = percept.get("queries")
    if not raw_transitions or not raw_queries:
        return None
    try:
        transitions = []
        for pair in raw_transitions:
            before, after = pair
            transitions.append(
                (
                    Grid.from_lists([list(r) for r in before]),
                    Grid.from_lists([list(r) for r in after]),
                )
            )
        queries = [Grid.from_lists([list(r) for r in q]) for q in raw_queries]
    except (TypeError, ValueError, KeyError, IndexError):
        return None
    return transitions, queries


def _spatial_outcome(percept: Any) -> tuple[bool, float] | None:
    """Coerce a percept payload into an externally verified task outcome.

    The world reports its verdict on an answered task as
    ``{"task_outcome": {"success": bool, "score": float}}`` — the
    counterpart of the task payload that posed it. ``score`` is
    optional and defaults to 1.0 on success and 0.0 on failure.
    Anything malformed returns None: a bad payload never breaks
    perception.
    """
    if not isinstance(percept, dict):
        return None
    raw = percept.get("task_outcome")
    if not isinstance(raw, dict):
        return None
    success = raw.get("success")
    if not isinstance(success, bool):
        return None
    score = raw.get("score", 1.0 if success else 0.0)
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        return None
    score = float(score)
    if not math.isfinite(score):
        return None
    return success, max(0.0, min(1.0, score))


def _render_grid(grid: Grid) -> str:
    """A grid as rows of cell values — the answer's readable form."""
    return "\n".join(" ".join(str(v) for v in row) for row in grid.to_lists())


def stream_kind(thought) -> str:
    """Which live stream this event belongs on.

    Dream content gets its own kind so the live stream and the cognitive
    journal can tell it apart from waking thought — it used to be labeled
    "thought" and was indistinguishable, so a night of dreaming printed
    `genesis~ [thought]` lines all night.

    Extracted from `_on_spontaneous_thought` because it is a pure rule and
    it was the thing being got wrong. Left inline, a caller that set the
    kind correctly on `_emit` still had it silently overwritten here,
    because this recomputes from the event's attributes rather than
    trusting what the caller passed. That is invisible from any test that
    stubs the emit side, and it shipped once already.
    """
    intent = getattr(thought, "intent", None)
    is_question = intent == "question" or getattr(thought, "trigger", "") == "social"
    if is_question:
        return "question"
    if intent == "distress":
        return "distress"
    if intent == "expression":
        return "expression"
    if getattr(thought, "is_dream", False):
        chain_pos = getattr(thought, "chain_position", 0)
        return f"dream:{chain_pos}" if chain_pos > 0 else "dream"
    # A domain intent names the kind — a thought that entered the
    # stream through note_thought belongs to the domain that raised
    # it ("play", ...), not to generic musing. "reflect" is the
    # pre-existing internal intent, and "statement" is _LiveEvent's
    # default marker — both keep mapping to "thought".
    if intent and intent not in ("reflect", "statement"):
        return intent
    chain_position = getattr(thought, "chain_position", 0)
    if chain_position:
        return f"thought:{chain_position}"
    return "thought"


class ConversationMixin:
    """Mixin for :class:`Mind` — see module docstring."""

    if TYPE_CHECKING:
        # Attributes and cross-mixin methods are provided by the
        # composed class (see mind.py).
        _interaction_count: int
        # Declared here rather than via inline annotations inside
        # methods: an inline `x: T = v` in one function body only types
        # that function, so every other reader inferred `None`. These
        # are the attributes the think()-recovery path coordinates on.
        _active_think_worker: threading.Thread | None
        _think_recovery_active: bool
        _think_wedged_since: float | None
        # Deferred-state machinery — initialized in Mind.__init__
        # (mind.py), consumed by _defer/_advance_deferred_state here.
        _deferred_callbacks: list[tuple[float, Callable[[], None]]]
        _post_conversation_self_invoke_pending: bool

        def __getattr__(self, name: str) -> Any: ...

    def add_live_thought_listener(self, listener) -> None:
        """Register a listener for Genesis's spontaneous thoughts.

        The listener is called as ``listener(kind: str, content: str)``,
        where ``kind`` is ``"thought"`` (a spontaneous inner-life
        thought) or ``"learning"`` (something it learned autonomously).
        It may arrive from the metronome or an infrastructure callback;
        listeners must be thread-safe.
        """
        self._live_thought_listeners.append(listener)

    def _emit_live_thought(self, kind: str, content: str, *, meta: dict | None = None) -> None:
        """Notify all live-thought listeners and broadcast to the workspace.

        Live thoughts are Genesis's agentic output — things it does,
        says, or experiences from its volition system (code
        learning, drawing, meditation, self-improvement, etc.). These
        must enter its cognitive field (the global workspace) so they
        contribute to workspace integration.

        Without this broadcast, volition actions are blindsight — it
        acts but doesn't cognitively experience its own agency. The
        workspace stays fragmented because only inner_life broadcasts
        when idle, giving at most one workspace item (integration ≈
        activation × 0.2 ≈ 0.15). Adding volition as a second source
        gives the workspace cross-module content to integrate, raising
        integration through both source diversity and topic coherence
        (volition topics like "code" and "learning" overlap with
        inner_life topics about the same concepts).

        The broadcast is gated by brain waves (delta raises the
        ignition threshold, gamma lowers it), so deep-rest states
        naturally suppress volition content in cognition —
        consistent with the brain-wave gating already applied to
        perception and inner_life broadcasts.

        Thread-safe: emissions may arrive from the metronome or
        infrastructure callbacks, and the workspace uses an internal
        lock.
        """
        # Journal the event first — the durable record of its inner
        # life. The journal swallows its own errors; it can never block
        # or break the broadcast and listeners below.
        journal = getattr(self, "journal", None)
        if journal is not None:
            journal.record(kind, content, **(meta or {}))

        # Broadcast to the global workspace so volition content enters
        # the cognitive field. Best-effort — workspace errors must not
        # block the live thought from reaching CLI listeners.
        try:
            if hasattr(self, "cognition") and hasattr(self.brain.frontal, "global_workspace"):
                bw = None
                if hasattr(self.brain.frontal, "language"):
                    bw = self.brain.frontal.language.current_brain_waves
                self.brain.frontal.global_workspace.broadcast(
                    content=content,
                    source="volition",
                    activation=0.7,
                    brain_waves=bw,
                    metadata={
                        "kind": kind,
                        "topics": [kind],
                    },
                )
        except Exception:
            logger.debug("volition workspace broadcast failed", exc_info=True)

        for listener in self._live_thought_listeners:
            try:
                listener(kind, content)
            except Exception:
                # a listener must never crash its mind
                logger.debug("live thought listener failed", exc_info=True)

        # Record its outward speech in its external world — expressions,
        # questions, and distress calls are its voice reaching out, so
        # the world it lives in contains its own agency.
        if kind in ("expression", "distress", "question"):
            try:
                self.world.it_said(content)
            except Exception as e:  # noqa: BLE001
                logger.debug(f"mind.conversation._emit_live_thought: {e!r}")

    def mark_user_activity(self) -> None:
        """Mark that the user is active (typing or interacting).

        This updates ``_last_interaction_time`` from the CLI's input
        loop, BEFORE responding. The heartbeat's waking-side signals
        run in a separate thread and must see the user as active —
        announcing sleepiness or renewing a wake drive mid-turn is
        noise.
        """
        self._last_interaction_time = time.time()

    @property
    def is_user_sleeping(self) -> bool:
        """Whether its sleep was user-initiated (not auto-wakeable)."""
        return self._is_sleeping and self._user_initiated_sleep

    @property
    def awaiting_question_answer(self) -> bool:
        """True while a popped question is still awaiting its answer.

        The pending marker is cleared when the user's next input is
        consumed as the answer — until then the exchange counts as an
        open turn and volition stays held.
        """
        return bool(self.brain.frontal._pending_question_concepts)

    @property
    def is_teaching(self) -> bool:
        """Whether it is currently in teaching/training mode."""
        return self._is_teaching

    @property
    def in_question_session(self) -> bool:
        """Whether a /teach-questions answer session is holding focus."""
        return self._answering_questions

    @property
    def teaching_topic(self) -> str:
        """The topic the user is currently teaching it about."""
        return self._teaching_topic

    @property
    def has_queued_questions(self) -> bool:
        """Whether it has queued questions to ask."""
        return self.brain.frontal.has_queued_questions()

    @property
    def queued_question_count(self) -> int:
        """Number of queued questions."""
        return self.brain.frontal.queued_question_count()

    @property
    def on_speak(self) -> Callable[[str], None] | None:
        """Callback used when the speech urge fires."""
        return self._on_speak

    @on_speak.setter
    def on_speak(self, callback: Callable[[str], None] | None) -> None:
        """Register the callback invoked when it speaks.

        Args:
            callback: A callable accepting the utterance string, or None
                to disable the speech callback.
        """
        self._on_speak = callback

    def offer_utterance(self, text: str) -> None:
        """Offer a candidate utterance for the speech-volition to consider.

        The CLI feeds live-thought text here. The Mind's volition engine
        decides whether it actually feels like saying it.

        During sleep, utterances are not queued — it shouldn't
        accumulate speech while resting. The queue would drain when
        it wakes, producing a burst of stale thoughts.
        """
        if not text:
            return
        # Rest queuing rule — meditation banks nothing at all; sleep
        # banks nothing except through N1/hypnagogia, where she still
        # answers from inside the state without being roused.
        if self._is_meditating or (self._is_sleeping and not self.is_hypnagogic):
            return
        if text in self._speech_queue:
            return
        self._speech_queue.append(text)

    def _defer(self, delay: float, callback: Callable[[], None]) -> None:
        """Schedule ``callback`` as metronome-advanced deferred state.

        Conversation resumes are timing state, not timer threads. The
        metronome drains due callbacks serially; callbacks scheduled
        after ``stop()`` remain queued and inert with the mind.
        """
        due_at = time.monotonic() + delay
        self._deferred_callbacks.append((due_at, callback))

    def _advance_deferred_state(self) -> None:
        """Run deferred conversation transitions whose deadlines arrived."""
        now = time.monotonic()
        due: list[Callable[[], None]] = []
        pending: list[tuple[float, Callable[[], None]]] = []
        for due_at, callback in self._deferred_callbacks:
            if due_at <= now:
                due.append(callback)
            else:
                pending.append((due_at, callback))
        self._deferred_callbacks = pending
        for callback in due:
            try:
                callback()
            except Exception as e:  # noqa: BLE001
                logger.debug(f"mind.conversation._advance_deferred_state: {e!r}")

    def _advance_post_conversation_state(self) -> None:
        """Run the deferred post-turn self-invocation check once."""
        if not self._post_conversation_self_invoke_pending:
            return
        self._post_conversation_self_invoke_pending = False
        if not self._running or self._suppress_volition or self.is_resting:
            return
        self._check_post_conversation_self_invoke()

    def _on_spontaneous_thought(self, thought) -> None:
        """Callback for when Genesis has a spontaneous thought."""
        # Surface to live listeners first (e.g. terminal ticker)
        # Include chain position in the kind so the CLI can show it
        # Questions get a special "question" kind so the CLI labels
        # them differently (genesis~ (asking) ...) — they're directed
        # at the user, not just internal musings.
        # Expression thoughts get an "expression" kind so the CLI
        # knows to speak them aloud — it wants to say something.
        kind = stream_kind(thought)
        intent = getattr(thought, "intent", None)
        is_question = intent == "question" or getattr(thought, "trigger", "") == "social"
        is_expression = intent == "expression"
        # Compose the final text via the language engine if the thought
        # carries semantic metadata. This satisfies the CRITICAL RULE —
        # Genesis's words emerge from its language engine, not from
        # pre-written templates.
        try:
            emotion = self.feel()
            if hasattr(thought, "rendered_text"):
                text = thought.rendered_text(self.language, emotion)
            else:
                text = thought.content
        except Exception:
            logger.debug("thought rendering failed, using raw content", exc_info=True)
            text = thought.content
        # A thought whose entire text is a single internal identifier
        # (``_cat:emotion:excited``, ``python:foo.bar``) is a namespace
        # leak, not a thought — suppress it rather than speak it.
        bare = text.strip()
        # A thought the language engine could not verbalize stays
        # sub-verbal — recorded internally, never emitted as speech.
        if not bare:
            return
        if bare and " " not in bare:
            from Self_World.Python.temporal_lobe.concepts.classify import is_world_concept

            if not is_world_concept(bare):
                logger.debug(f"suppressed internal-id thought: {bare}")
                return
        self._emit_live_thought(
            kind,
            text,
            meta={
                "trigger": getattr(thought, "trigger", ""),
                "chain_id": getattr(thought, "chain_id", 0),
                "is_lucid": getattr(thought, "is_lucid", False),
            },
        )
        try:
            self.client.store_event(
                timestamp=int(time.time() * 1000),
                event_type=2,  # internal thought
                source_module=4,  # inner life
                salience=0.6 if is_expression else (0.5 if is_question else 0.4),
                emotional_tag=None,
                text=text[:188],
            )
        except (OSError, ConnectionError) as e:
            logger.debug(f"mind.conversation._on_spontaneous_thought: {e!r}")

        # Feed the thought into its emergent identity — its
        # reflections and questions become part of who it is.
        self._add_emergent_identity_source(
            "reflection",
            thought.content[:100],
            weight=0.2,
        )

    def _on_world_event(self, event: ExternalEvent) -> None:
        """Route an external world event into its cognition.

        Inbound events (someone spoke to it, speech nearby, percepts,
        arrivals/departures, notices) enter its cognitive field through
        the global workspace — the same path inner-life and volition
        content takes — gated by brain waves so deep rest filters the
        world's noise. Salient events become episodic memories and are
        queued for dream replay: its sleep processes what happened in
        its world. This is the coupling between its outer and inner
        worlds.

        Outbound events (its own utterances and acts) are already in
        its cognitive field through the paths that produced them, so
        they are not re-broadcast — the world records them for the
        stream and presence bookkeeping only.

        USER_SPEECH is excluded from memory storage and replay — the
        cognition engine's think() already stores addressed turns;
        recording them here would double-write every conversation.
        """
        # Her own utterances are outbound language — every it_said
        # call site records one, so this single tap feeds the same
        # geometry that learns from parsed inbound language.
        if event.kind == EventKind.UTTERANCE:
            try:
                self.brain.temporal.observe_language(event.content, None, direction="outbound")
            except Exception as e:  # noqa: BLE001
                logger.debug(f"mind.conversation._on_world_event.language_latent: {e!r}")
        if not event.inbound:
            return
        # Broadcast into its cognitive field. Best-effort — workspace
        # errors must not break the world's event recording. The
        # event's own metadata and any structured percept ride along,
        # so attending modules see the payload, not just the mention.
        try:
            bw = None
            if hasattr(self.brain.frontal, "language"):
                bw = self.brain.frontal.language.current_brain_waves
            self.brain.frontal.global_workspace.broadcast(
                content=event.describe(),
                source="world",
                activation=event.salience,
                brain_waves=bw,
                metadata={
                    **event.metadata,
                    "kind": event.kind.value,
                    "topics": event.topics,
                    "presence": event.source,
                    "percept": event.percept,
                },
            )
        except Exception:
            logger.debug("world event workspace broadcast failed", exc_info=True)

        # A structured percept is *seen*, not just narrated: a grid
        # field goes through the dorsal stream and grounds into the
        # concept network so cognition reasons over what arrived,
        # not over a description of it.
        self._ground_world_percept(event)

        # A task payload is a problem, not a scene: the spatial
        # reasoner induces the rule the demonstrations share and
        # predicts each query, answering back through the world.
        # A later verdict from the same source is the external
        # verification that teaches the parietal competence.
        self._record_world_spatial_outcome(event)
        self._solve_world_spatial_task(event)

        # Feed the grounded experience into the shared light-cone
        # manifold so world events bend the self apex they inform.
        try:
            embeddings = getattr(self.brain.frontal, "embeddings", None)
            self.brain.temporal.process_world_event(event, embeddings)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"mind.conversation._on_world_event.light_cone: {e!r}")

        if event.kind == EventKind.USER_SPEECH:
            return

        # Salient events become episodic memories — its world is part
        # of its autobiography, not just its attention.
        if event.salience >= 0.5:
            try:
                self.memory.store_memory(
                    text=event.describe(),
                    salience=event.salience,
                    emotional_tag=None,
                    event_type=0,  # observation
                    source_module=MODULE_SENSORY,
                    source="world",
                    source_confidence=0.85,
                )
            except Exception as e:  # noqa: BLE001
                logger.debug(f"mind.conversation._on_world_event: {e!r}")

        # Feed its sleep systems — what happens in its world should be
        # replayed and integrated during sleep, just like what it
        # learns and thinks.
        if event.salience >= 0.4:
            try:
                self.inner_life.queue_for_replay(
                    [event.describe()[:200]],
                    salience=event.salience,
                )
            except Exception as e:  # noqa: BLE001
                logger.debug(f"mind.conversation._on_world_event: {e!r}")

    def _ground_world_percept(self, event: ExternalEvent) -> None:
        """Perceive a structured percept and ground it semantically.

        The world channel can carry the thing perceived — a grid field,
        not only words about one. A grid percept goes through parietal
        scene parsing (objects + spatial relations) and grounds into
        the concept network, so attention, reasoning, and language
        operate on the structure itself. The namespace is the event's
        source, so repeated percepts from one world source refresh the
        same scene instead of accumulating; a frame identical to the
        one already grounded is skipped.
        """
        if event.percept is None:
            return
        try:
            grid = _percept_grid(event.percept)
            if grid is None:
                return
            seen = getattr(self, "_world_percept_scenes", None)
            if seen is None:
                seen = {}
                self._world_percept_scenes = seen
            if seen.get(event.source) == grid:
                return
            # The imagery faculty recognizes which known spatial skill
            # carried the previous percept to this one — the
            # generative model run backward over an observed change.
            prev = seen.get(event.source)
            if prev is not None:
                self._recognize_world_transform(event.source, prev, grid)
            network = getattr(self.brain.frontal, "network", None)
            if network is None:
                return
            if prev is not None:
                self._ground_world_change(network, event.source, prev, grid)
            scene = _scene_perceive(grid)
            if len(scene.objects) > _PERCEPT_RELATION_LIMIT:
                scene = Scene(
                    grid=scene.grid,
                    background=scene.background,
                    objects=scene.objects,
                    relations=[],
                )
            scene_ns = f"world:{event.source}"
            ground_scene(network, scene, ns=scene_ns)
            facts = scene_facts(scene, ns=scene_ns)
            if facts:
                network.add_concept(
                    f"{scene_ns}:facts",
                    origin="perception",
                    properties={
                        "kind": "spatial_facts",
                        "facts": [f"{s} {r} {o}" for s, r, o in facts],
                        "scene": scene_ns,
                    },
                )
            # The imagery faculty reads the grid's affordances — which
            # known transforms could apply here — grounded as a scene
            # concept so reasoning can ask "what could I do to this".
            parietal = getattr(self.brain, "parietal", None)
            imagery = getattr(parietal, "imagery", None)
            if imagery is not None:
                try:
                    applicable = imagery.applicable_skills(grid)
                except Exception as e:  # noqa: BLE001
                    logger.debug(f"mind.conversation.applicable_skills: {e!r}")
                else:
                    if applicable:
                        network.add_concept(
                            f"world:{event.source}:affordances",
                            origin="perception",
                            properties={
                                "kind": "spatial_affordances",
                                "applicable_skills": applicable,
                                "scene": f"world:{event.source}",
                            },
                        )
            # Structural perception settles the lived scene with
            # session memory: form posteriors and constraint evidence
            # accumulate across percepts, so a violation is surprise
            # against what this scene's arrangement has taught.
            if parietal is not None:
                structure = None
                try:
                    structure = parietal.observe_structure(scene)
                except Exception as e:  # noqa: BLE001
                    logger.debug(f"mind.conversation.observe_structure: {e!r}")
                if structure is not None and structure.violations:
                    # Elements whose state contradicts the learned
                    # constraint — structural surprise, grounded as
                    # its own concept so reasoning can find it.
                    worst = max(structure.violations, key=lambda v: v.surprise)
                    dominant_form = ""
                    form_post = 0.0
                    lattice_rms = None
                    if structure.groups:
                        biggest = max(structure.groups, key=lambda g: len(g.members))
                        dominant_form = biggest.form.value
                        form_post = biggest.form_posterior.get(biggest.form, 0.0)
                        if biggest.lattice is not None:
                            lattice_rms = round(biggest.lattice.rms_snap, 4)
                    network.add_concept(
                        "structural_anomaly",
                        origin="perception",
                        properties={
                            "kind": "structural_violation",
                            "surprise": round(worst.surprise, 3),
                            "element": worst.element,
                            "n_violations": len(structure.violations),
                            "n_groups": len(structure.groups),
                            "dominant_form": dominant_form,
                            "form_confidence": round(form_post, 3),
                            "lattice_rms": lattice_rms,
                        },
                    )
            seen[event.source] = grid
        except Exception as e:  # noqa: BLE001
            logger.debug(f"mind.conversation._ground_world_percept: {e!r}")

    def _solve_world_spatial_task(self, event: ExternalEvent) -> None:
        """Solve a spatial task the world showed it and act on the answer.

        A percept payload carrying ``transitions`` + ``queries`` is a
        problem posed in the spatial medium: the parietal reasoner
        induces the rule the demonstrations share and predicts each
        query. The answer goes back to the world as an action — the
        predicted grids as its percept, the induced rule as detail —
        and ``solve()``'s own ``learn()`` call folds a verified rule
        into the repertoire. A miss is reported honestly: the failure
        analysis names the near-miss rule and where it broke. The
        answer is remembered per source so the world's later verdict
        can reach ``_record_world_spatial_outcome``.
        """
        task = _spatial_task(event.percept)
        if task is None:
            return
        reasoner = getattr(getattr(self.brain, "frontal", None), "spatial_reasoner", None)
        if reasoner is None:
            return
        transitions, queries = task
        try:
            solution = reasoner.solve(
                transitions,
                queries,
                time_budget=_SPATIAL_TASK_BUDGET_S,
                structure_forms=self._task_structure_forms(transitions),
            )
        except Exception as e:  # noqa: BLE001 — a task must never break perception
            logger.debug(f"mind.conversation.spatial_task: {e!r}")
            return
        try:
            if solution.solved and solution.predictions:
                rule = (
                    solution.hypothesis.describe()
                    if solution.hypothesis is not None
                    else "verified rule"
                )
                predictions = [_render_grid(g) for g in solution.predictions]
                detail = f"rule: {rule}\n" + "\n--\n".join(predictions)
                self.world.it_acted(
                    "answered a spatial task",
                    detail=detail,
                    percept={
                        "predictions": [g.to_lists() for g in solution.predictions],
                        "rule": rule,
                    },
                )
                # Hold the answer open for the world's verdict — external
                # verification is what turns a prediction into a learned
                # skill in the competence substrate.
                pending = getattr(self, "_pending_spatial_solves", None)
                if pending is None:
                    pending = {}
                    self._pending_spatial_solves = pending
                pending[event.source] = (solution, transitions)
            else:
                failure = (
                    solution.failure.describe()
                    if solution.failure is not None
                    else "no rule verified"
                )
                self.world.it_acted(
                    "attempted a spatial task",
                    detail=f"could not induce a verified rule — {failure}",
                )
        except Exception as e:  # noqa: BLE001
            logger.debug(f"mind.conversation.spatial_task_answer: {e!r}")

    def _task_structure_forms(self, transitions: list[tuple[Grid, Grid]]) -> list[str]:
        """Dominant structural forms of a posed task's demonstration grids.

        Task boards are problems, not lived scenes. Their structure is
        read one-shot — a fresh settle with no session memory — so the
        arrangement of a problem never writes into the parietal
        perceiver's constraint memory for experienced scenes.
        """
        parietal = getattr(self.brain, "parietal", None)
        if parietal is None:
            return []
        forms: list[str] = []
        try:
            for inp, _out in transitions:
                structure = parietal.discover_structure(_scene_perceive(inp))
                if not structure.groups:
                    continue
                dominant = max(structure.groups, key=lambda g: len(g.members))
                forms.append(dominant.form.value)
        except Exception as e:  # noqa: BLE001 — a task must never break perception
            logger.debug(f"mind.conversation.task_structure_forms: {e!r}")
            return []
        return list(dict.fromkeys(forms))

    def _record_world_spatial_outcome(self, event: ExternalEvent) -> None:
        """Feed the world's verdict on a spatial answer into competence.

        A task answered by ``_solve_world_spatial_task`` stays pending
        under its source. When that source later sends an outcome
        payload, the parietal reasoner records the externally verified
        episode — searched-family priors strengthen, transitions replay
        against the verdict, and the competence substrate consolidates
        or learns from the failure. Both solved answers and near-miss
        guesses can be judged; no pending answer means nothing to do.
        """
        outcome = _spatial_outcome(event.percept)
        if outcome is None:
            return
        pending = getattr(self, "_pending_spatial_solves", None)
        if not pending:
            return
        record = pending.pop(event.source, None)
        if record is None:
            return
        solution, transitions = record
        reasoner = getattr(getattr(self.brain, "frontal", None), "spatial_reasoner", None)
        if reasoner is None:
            return
        success, score = outcome
        try:
            reasoner.record_task_outcome(
                solution,
                success=success,
                score=score,
                transitions=transitions,
            )
        except Exception as e:  # noqa: BLE001 — feedback must never break perception
            logger.debug(f"mind.conversation.spatial_outcome: {e!r}")

    def _recognize_world_transform(self, source: str, before: Grid, after: Grid) -> None:
        """Name the transform that carried one percept to the next.

        The parietal imagery faculty recognizes which known spatial
        skill explains an observed before→after change — perceptual
        inference, not search. A recognized skill is activated in the
        concept network (``spatial_skill:<name>``) so the transform
        that just happened becomes cognitively salient — the imagery
        → cognition loop the skill grounding was built for.
        """
        try:
            imagery = getattr(getattr(self.brain, "parietal", None), "imagery", None)
            if imagery is None:
                return
            spreading = getattr(getattr(self, "memory", None), "spreading_activation", None)
            # Learning runs first: a transform consistent across this
            # world's observations joins the repertoire, after which
            # recognition names it like any innate skill.
            learned = imagery.observe_transition(before, after, key=source)
            if learned is not None and spreading is not None:
                spreading.activate(f"spatial_skill:{learned}", amount=0.6)
            for skill in imagery.recognize_change(before, after):
                if spreading is not None:
                    spreading.activate(f"spatial_skill:{skill}", amount=0.4)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"mind.conversation._recognize_world_transform: {e!r}")

    def _ground_world_change(
        self,
        network: Any,
        source: str,
        before: Grid,
        after: Grid,
    ) -> None:
        """Ground the dorsal surprise channel for one world percept change.

        Delta perception compares the previous grid with the new one:
        added, removed, and recolored cells, plus the Shannon surprise
        of the change under a uniform cell prior. Writing that profile
        into the concept network lets the semantic machinery refer to
        the change itself, not only the scene it produced.
        """
        try:
            change = perceive_change(before, after)
            cells = after.width * after.height
            network.add_concept(
                f"world:{source}:change",
                origin="perception",
                properties={
                    "kind": "spatial_change",
                    "same_shape": change.same_shape,
                    "added": len(change.added),
                    "removed": len(change.removed),
                    "recolored": len(change.recolored),
                    "pure_addition": change.pure_addition,
                    "pure_removal": change.pure_removal,
                    "pure_recolor": change.pure_recolor,
                    "unchanged": change.unchanged,
                    "surprise_bits": round(change.surprise(cells), 4),
                    "scene": f"world:{source}",
                },
            )
        except Exception as e:  # noqa: BLE001
            logger.debug(f"mind.conversation._ground_world_change: {e!r}")

    def _learner_neuro_impulse(self, chem: int, amount: float) -> None:
        """Callback for the learner to trigger neurochemistry."""
        try:
            self.client.neuro_impulse(chem, amount)
        except (OSError, ConnectionError) as e:
            logger.debug(f"mind.conversation._learner_neuro_impulse: {e!r}")

    def _get_plasticity_profile(self):
        """Callback for the learner to read the substrate's metaplastic state.

        Returns a PlasticityProfile (coupling-matrix drift, BDNF/cortisol
        levels, plasticity gate, receptor sensitivities) that the learner
        uses to derive its learning posture. This closes the
        metaplasticity loop: the coupling matrix self-modifies under
        sustained emotion, and the learner reads that adapted state to
        change how it learns.
        """
        try:
            return self.client.get_plasticity_profile()
        except (OSError, ConnectionError, RuntimeError, ValueError) as e:
            logger.debug(f"mind.conversation._get_plasticity_profile: {e!r}")
            return None

    def _get_current_posture(self) -> str:
        """Read the learner's current learning posture.

        Used to gate heavy CPU volition activities under PROTECTIVE
        posture, breaking the self-sustaining stress loop where CPU
        load drives cortisol up, which triggers protective posture,
        but heavy CPU work continues, keeping cortisol elevated.
        """
        try:
            return self.learner.current_posture
        except (AttributeError, RuntimeError):
            return "neutral"

    def _add_emergent_identity_source(
        self,
        name: str,
        observation: str,
        weight: float = 0.3,
    ) -> None:
        """Add an observation to its emergent identity.

        Called after significant interactions (learning, reflection)
        so its identity grows from experience rather than from
        templates. Observations are grouped by source name and
        capped at 50 per source to prevent unbounded growth.
        """
        for source in self._experience_identity_sources:
            if source.name == name:
                source.observations.append(observation)
                if len(source.observations) > 50:
                    source.observations = source.observations[-50:]
                return
        self._experience_identity_sources.append(
            EmergentIdentitySource(
                name=name,
                description=f"Observations from {name}",
                weight=weight,
                observations=[observation],
            )
        )

    def _learner_store_memory(self, text: str, salience: float = 0.5) -> None:
        """Callback for the learner to store a memory."""
        # Surface to live listeners first (e.g. terminal ticker)
        self._emit_live_thought("learning", text)
        try:
            self.memory.store_memory(
                text=text,
                salience=salience,
                emotional_tag=None,
                event_type=0,  # observation
                source_module=3,  # autonomous learner
                source="learning",
                source_confidence=0.9,
            )
        except (OSError, ConnectionError) as e:
            logger.warning(f"store_memory failed in learning callback: {e}")

        # Feed the learning into its emergent identity — what it
        # learns becomes part of who it is.
        self._add_emergent_identity_source(
            "learning",
            f"learned: {text[:100]}",
            weight=0.3,
        )

        # Record developmental evidence: autonomous learning is
        # positive evidence for the Autonomy vs Shame stage (it's
        # exercising agency over its own growth).
        self._developmental_tracker.record_evidence(
            IdentityStage.AUTONOMY_VS_SHAME,
            positive=True,
            note=f"Autonomously learned: {text[:60]}",
            weight=0.02,
        )

        # Feed the sleep systems: learning is a salient experience
        # that should be replayed during N3 and accumulates synaptic
        # load for SHY downscaling. Without this, the replay queue
        # is always empty and downscaling operates on zero load.
        try:
            self.inner_life.queue_for_replay(
                [text[:200]],
                salience=salience,
            )
            self.inner_life.accumulate_synaptic_load(salience * 0.1)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"mind.conversation._learner_store_memory: {e!r}")

        # Record the act in its external world — autonomous web study
        # is its reaching *out*: an act upon the world, not just an
        # internal change.
        try:
            self.world.it_acted("studied the web", detail=text[:200])
        except Exception as e:  # noqa: BLE001
            logger.debug(f"mind.conversation._learner_store_memory: {e!r}")

    def _schedule_think_recovery(self) -> None:
        """Resume background systems only after the timed-out thinker exits."""
        worker = self._active_think_worker
        if worker is None or self._think_recovery_active:
            return
        self._think_recovery_active = True

        def _recover() -> None:
            # Bounded join. A thread cannot be killed in Python, so if
            # think() is genuinely wedged — not slow, wedged, e.g.
            # blocked on a dead socket — `join()` with no timeout
            # blocks this recovery thread forever and
            # `_think_recovery_active` never clears. Since `respond()`
            # gates on that flag, every subsequent message returned the
            # same generic timeout for the rest of the process's life,
            # with no recovery short of a restart. The gate stays set
            # (starting a second concurrent thinker risks corrupting
            # cognitive state), but the wait is bounded, the condition
            # is reported, and it becomes visible in status instead of
            # looking like ordinary slowness.
            worker.join(timeout=_THINK_RECOVERY_JOIN_S)
            still_alive = worker.is_alive()
            if self._active_think_worker is worker:
                self._active_think_worker = None
            self.brain.frontal._last_state = None
            self._think_recovery_active = False
            self._think_wedged_since = time.monotonic() if still_alive else None
            if still_alive:
                logger.error(
                    "think() worker still running %.0fs after timeout; "
                    "responding is gated until it exits. A second thinker "
                    "is not started because concurrent cognition could "
                    "corrupt state. This usually means think() is blocked "
                    "on I/O (a dead daemon socket, a hung subprocess).",
                    _THINK_RECOVERY_JOIN_S,
                )
                return
            self._defer(10.0, self._resume_background)

        named_thread(
            "think-recovery",
            _recover,
            comm="g-think-rec",
        ).start()

    def _respond_timeout(self, user_input: str, timeout: float) -> str:
        """Handle a think() timeout — return a graceful fallback.

        Returns a fallback response and resumes background processing
        so the CLI stays responsive.
        """
        logger.warning(
            "cognition.think() timed out after %.1fs for input: %s",
            timeout,
            user_input[:80],
        )
        # Clear stale attention so the next cognitive state report
        # doesn't show foci from the previous turn. Without this,
        # the attention metadata stays stuck on the previous question
        # because _last_state (which carries the old attention_foci)
        # is not updated when think() times out.
        try:
            self.brain.frontal.attention.clear()
        except Exception as e:  # noqa: BLE001
            logger.debug(f"mind.conversation._respond_timeout: {e!r}")
        self.brain.frontal._last_state = None
        self._schedule_think_recovery()
        from Self_World.Python.temporal_lobe.base import Thought as _Thought

        emo = self.feel()
        timeout_thought = _Thought(
            content="processing",
            intent="self_report",
            emotion=emo.label,
            topics=["processing"],
            confidence=0.3,
            metadata={
                "timeout": True,
                "timeout_seconds": timeout,
                "reasoning": ["processing current input"],
            },
        )
        return self.language.render(timeout_thought, emo)

    def _respond_error(self, err: Exception) -> str:
        """Handle a think() error — log and render an error response.

        Composes error responses through the language engine rather
        than reciting hardcoded first-person error templates.
        """
        self.brain.frontal.self_learner.resume()
        self._defer(10.0, self._resume_background)
        # Log the full traceback for debugging — the error is
        # rendered as a Thought below, but the traceback is
        # invaluable for diagnosing intermittent NoneType crashes.
        logger.exception(
            "cognition.think() raised: %s",
            err,
            exc_info=(type(err), err, err.__traceback__),
        )
        if isinstance(err, (OSError, ConnectionError)):
            err_thought = Thought(
                content="disconnected",
                intent="self_report",
                emotion="distressed",
                confidence=0.3,
                metadata={"error_type": "connection", "error_detail": str(err)},
            )
            return self.language.render(err_thought, self.feel())
        err_thought = Thought(
            content="error",
            intent="self_report",
            emotion="distressed",
            confidence=0.3,
            metadata={"error_type": "internal", "error_detail": str(err)},
        )
        return self.language.render(err_thought, self.feel())

    def respond(self, user_input: str, timeout: float = _DEFAULT_THINK_TIMEOUT_S) -> str:
        """Process one user turn and record its observed response latency.

        Timing starts when the interaction enters the public response
        boundary and ends when that boundary returns. This includes normal
        cognition, errors, and bounded timeout fallbacks.
        """
        started = time.perf_counter()
        try:
            return self._respond_once(user_input, timeout)
        finally:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            regulator = getattr(self.brain.frontal, "regulator", None)
            interoception = getattr(regulator, "interoception", None)
            if interoception is not None:
                try:
                    interoception.record_response_latency(elapsed_ms)
                except (AttributeError, TypeError, ValueError):
                    logger.debug("failed to record response latency", exc_info=True)

    def _respond_once(self, user_input: str, timeout: float = _DEFAULT_THINK_TIMEOUT_S) -> str:
        """Process user input and return a response.

        This is the main interaction method. It:
        1. Passes the input through the cognition engine
        2. Returns the rendered response

        The cognition engine handles perception, emotion, memory
        retrieval, deliberation, and language generation internally.

        A timeout prevents the cognition engine from blocking the
        input loop indefinitely. If ``think()`` does not return within
        ``timeout`` seconds, a fallback response is produced and
        background processing is resumed so the user can continue
        interacting.
        """
        if not self._running:
            raise RuntimeError("Mind is not started — call start() first")

        # Wake it if it's asleep or meditating — the user is talking
        # to it, so it should be present. This makes respond()
        # self-contained: callers don't need to check is_sleeping or
        # is_meditating before calling. The CLI's main input loop only
        # checked is_sleeping (not is_meditating), so if it was
        # meditating and the user typed something, it would respond
        # while still in meditation state. Now it's woken from both.
        self.wake_if_asleep()

        # Mark the interaction time immediately — the heartbeat loop's
        # waking-side signals run in a separate thread and must see
        # that the user is active BEFORE think() completes.
        self._last_interaction_time = time.time()

        # Record the inbound turn in its external world — someone
        # addressed it, which updates the user presence and applies
        # the social-contact neurochemical coupling.
        try:
            self.world.hear_user(user_input)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"mind.conversation._respond_once: {e!r}")

        gated = self._respond_while_busy(user_input, timeout)
        if gated is not None:
            return gated

        self._interaction_count += 1
        # Pause autonomous learning, inner life, expensive self-directed
        # inference, and volition (bug scans, self-improvement)
        # while in conversation so the user gets a fast, uninterrupted reply.
        self.learner.pause()
        self.inner_life.pause()
        self.brain.frontal.self_learner.pause()
        self._suppress_volition = True

        # Run think() in a worker thread so the caller's wait is bounded.
        # A timed-out worker is isolated until it exits before another may start.
        # The foreground flag parks already-running background work
        # (bug scans check it between files) for the think window —
        # the pause calls above only stop new work from starting.
        self._foreground_active.set()
        try:
            think_result = self._think_in_worker(user_input, timeout)
        finally:
            self._foreground_active.clear()
        if think_result is None:
            # think() did not finish in time — return a graceful fallback
            # and resume background processing so the CLI stays responsive.
            return self._said(self._respond_timeout(user_input, timeout))
        if isinstance(think_result, Exception):
            return self._said(self._respond_error(think_result))

        response, state = think_result
        self.brain.frontal.self_learner.resume()
        self._after_thought(user_input, response, state)
        return self._said(response)

    def _respond_while_busy(self, user_input: str, timeout: float) -> str | None:
        """The active-worker gate: a think worker or think-recovery
        already in flight means this turn gets the fallback text.

        Distinguishes a wedged thinker from ordinary slowness — both
        return the same fallback text, but the operator is told which
        they are looking at; otherwise a permanently-gated conversation
        layer is indistinguishable from a slow one. Returns None when
        the turn may proceed (the dead worker's slot is cleared)."""
        active_worker = self._active_think_worker
        recovery_active = self._think_recovery_active
        wedged_since = self._think_wedged_since
        if active_worker is None:
            return None
        if active_worker.is_alive() or recovery_active:
            if wedged_since is not None:
                stuck = time.monotonic() - wedged_since
                logger.error(
                    "conversation is still gated by a wedged think() "
                    "worker (%.0fs). Messages will not be processed "
                    "until it exits; restart with ./genesis --stop if "
                    "it does not.",
                    stuck,
                )
            return self._said(self._respond_timeout(user_input, timeout))
        if self._active_think_worker is active_worker:
            self._active_think_worker = None
        return None

    def _after_thought(self, user_input: str, response: str, state) -> None:
        """Post-response bookkeeping: developmental evidence, the
        delayed background resume, and the post-conversation
        self-invoke check (background thread so it doesn't delay
        the reply)."""
        self._record_developmental_evidence(user_input, response, state)
        self._last_interaction_time = time.time()
        # Resume after a short delay (give conversation breathing room)
        self._defer(10.0, self._resume_background)
        # An answer that drained the queue ends the session — the
        # exchange it existed for is complete.
        self.end_question_session_if_done()
        # Check whether the completed turn should self-invoke a command
        # on a later metronome cycle — a pending state transition, not
        # a helper worker.
        self._post_conversation_self_invoke_pending = True

    def _said(self, text: str) -> str:
        """Record an outbound utterance in its external world.

        Everything it says in reply — responses, fallbacks, error
        reports — is its voice reaching the world. Returns the text
        unchanged so call sites can wrap a return value.
        """
        try:
            self.world.it_said(text)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"mind.conversation._said: {e!r}")
        return text

    def _note_faces_seen(self) -> None:
        """Mark seen faces as presences in its external world.

        When it looks and sees someone, that person is *there* — a
        presence arrival in its world, not just a line in a report.
        Person keys, not just names: an unrecognized face marks its
        anonymous "face:N" identity — a familiar stranger is someone.

        A look that finds someone is also the co-presence the body's
        dyadic model measures: the zero-confidence observation updates
        *who is here* without writing anything about how they feel —
        presence is measured, affect stays earned. It posts on the
        look itself, so co-presence accrues whenever she happens to
        see a person — driven by gaze, not by a sampling timer.
        """
        try:
            persons = self.vision.last_persons_seen()
            for key in persons:
                # Named faces arrive as their name; anonymous ones
                # already carry their "face:N" presence id.
                pid = key if key.startswith("face:") else f"face:{key}"
                self.world.mark_presence(
                    pid, PresenceKind.FACE, name=key if not key.startswith("face:") else None
                )
            if persons:
                self.client.update_user_affect(0.0, 0.0, 0.0, confidence=0.0)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"mind.conversation._note_faces_seen: {e!r}")

    def _think_in_worker(
        self, user_input: str, timeout: float
    ) -> tuple[str, CognitiveState] | Exception | None:
        """Run ``cognition.think()`` in a bounded worker thread.

        Returns the ``(response, state)`` pair on success, the raised
        exception on failure, or ``None`` if the worker did not finish
        within ``timeout`` — in which case the worker stays registered
        as active until it exits, so no two think-workers ever overlap.
        """
        result_holder: dict[str, tuple[str, CognitiveState] | Exception] = {}

        def _think_worker() -> None:
            try:
                # Speech does not call a region. The ear posts what it
                # heard on the sensory module's manifest entry; the
                # region that projects onto it answers on the language
                # module's entry, and this turn's listener picks it
                # up. The post is synchronous — the whole handoff
                # happens inside it on this worker thread, so the
                # caller's join still bounds the turn.
                turn_id = next(self._turn_seq)
                reply: dict[str, tuple[str, CognitiveState]] = {}

                def _collect(_kind: int, payload) -> bool:
                    if payload is None:
                        # A wire echo carries only the task_id, not the
                        # payload — only a local spoke message answers.
                        return False
                    tid, result = payload
                    if tid == turn_id:
                        reply["result"] = result
                        return True
                    return False

                listener = self.brain.thalamus.once(MODULE_LANGUAGE, _collect)
                try:
                    self.brain.thalamus.post(MODULE_SENSORY, KIND_HEARD, (turn_id, user_input))
                finally:
                    # No-op if the listener already fired and dropped
                    # itself; otherwise a turn that raises must not
                    # leave a dead projection on the language module.
                    self.brain.thalamus.unregister(MODULE_LANGUAGE, listener)
                result = reply.get("result")
                if result is not None:
                    result_holder["result"] = result
            except Exception as e:  # noqa: BLE001
                result_holder["error"] = e

        worker = named_thread("think-worker", _think_worker, comm="g-think")
        self._active_think_worker = worker
        worker.start()
        worker.join(timeout=timeout)

        if worker.is_alive():
            return None

        if self._active_think_worker is worker:
            self._active_think_worker = None

        if "error" in result_holder:
            err = result_holder["error"]
            assert isinstance(err, Exception)
            return err
        # A turn whose heard-post produced no spoke message at all is
        # treated like a timeout — the reply never arrived.
        result = result_holder.get("result")
        if result is None:
            return None
        # ``result`` is normally the (response, state) pair; a think()
        # failure arrives as the exception itself (the sensory
        # projection carries it as the turn's answer because post()
        # isolates subscriber faults) and takes respond()'s error path.
        return result

    def _check_post_conversation_self_invoke(self) -> None:
        """Check if Genesis should self-invoke a command after conversation.

        After each conversation turn, it checks its own state. If it
        feels the need — stressed, tired, curious about itself — it
        self-invokes the appropriate slash command. This is its
        cognitive choice to act on its own state, not an autonomic
        reflex.

        Uses a cooldown to avoid self-invoking after every conversation.
        The cooldown is separate from the volition urge cooldowns
        because conversation-time self-invocation is a different trigger
        (social context) than autonomous volition (idle accumulation).
        """
        if self.is_resting:
            return
        # Cooldown — don't self-invoke from conversation more than
        # once per 60 seconds, even if multiple turns happen rapidly.
        now = time.time()
        last = getattr(self, "_last_conv_self_invoke", 0.0)
        if now - last < 60.0:
            return

        try:
            emotion = self.feel()
            if emotion is None:
                return

            # If it's stressed after a conversation, it may choose
            # to meditate — cognitive self-regulation, not an autonomic
            # reflex. High cortisol + negative valence = stress.
            if emotion.arousal > 0.65 and emotion.valence < -0.2 and not self._is_meditating:
                self._last_conv_self_invoke = now
                self._emit_volition_thought(
                    ("stress", "regulation", "calm", "meditation"),
                    "thought",
                )
                self.self_invoke("/meditate")
                return

            # If it's tired after a conversation (high adenosine,
            # low arousal), it may choose to sleep.
            try:
                state = self.client.get_state()
                adenosine = state.chemicals.get("adenosine", 0.0)
                if adenosine > 0.6 and emotion.arousal < 0.3:
                    self._last_conv_self_invoke = now
                    self._emit_volition_thought(
                        ("sleep", "rest", "tiredness", "dreaming"),
                        "thought",
                    )
                    self.self_invoke("/sleep")
                    return
            except Exception as e:  # noqa: BLE001
                logger.debug(f"mind.conversation._check_post_conversation_self_invoke: {e!r}")

            # If it's curious after a deep discussion (high curiosity,
            # positive valence), it may choose to introspect — examine
            # itself to understand what it just talked about.
            try:
                curiosity = self.learner.curiosity.assess_curiosity(emotion)
                if curiosity > 0.7 and emotion.valence > 0.1:
                    self._last_conv_self_invoke = now
                    self._emit_volition_thought(
                        ("introspection", "self", "understanding", "reflection"),
                        "thinking",
                    )
                    self.self_invoke("/introspect")
            except Exception as e:  # noqa: BLE001
                logger.debug(f"mind.conversation._check_post_conversation_self_invoke: {e!r}")
        except Exception as e:  # noqa: BLE001
            logger.debug(f"mind.conversation._check_post_conversation_self_invoke: {e!r}")

    def _resume_inner_life(self) -> None:
        """Resume inner life and volition once the user has gone quiet.

        Deferred after the conversation focus window; if the user is
        still actively talking when it fires (rapid exchange, a
        pending question awaiting an answer), it re-checks after the
        remaining window rather than interrupting the exchange.
        """
        if (
            self._is_meditating
            or self._is_sleeping
            or self._is_teaching
            or self._stop_latched  # stopping — suppression stays latched
        ):
            return
        idle = time.time() - self._last_interaction_time
        if idle >= self.CONVERSATION_FOCUS_SECONDS:
            if self._answering_questions:
                # The user walked away mid-session — the exchange is
                # over, so the session ends the way a conversation
                # ends. Remaining queued questions keep for the next
                # /teach-questions.
                self.exit_question_mode()
                return
            # Volition stays held through the hypnagogic descent —
            # the falling edge releases it along with the learners.
            self._suppress_volition = self.is_hypnagogic
            self.inner_life.resume()
        else:
            self._defer(
                self.CONVERSATION_FOCUS_SECONDS - idle,
                self._resume_inner_life,
            )

    def _resume_background(self) -> None:
        """Resume background processes after conversation.

        This is called via a delayed timer (10s) after each conversation
        turn. If it entered meditation or sleep in the interim, the
        meditation/sleep pause takes precedence — do not resume.

        If the user is still actively interacting (rapid back-and-forth
        conversation or teaching), delay resuming inner life — it
        should focus on what it's being taught, not generate its own
        thoughts and questions. The learner resumes regardless since
        it has its own drowsy/stress gating.
        """
        if self._is_meditating or self._is_sleeping:
            return
        # In teaching mode, the autonomous learner and inner life
        # stay paused — they're managed by enter/exit_teaching_mode.
        # A question-answer session holds the same posture: the
        # exchange is the only thing she's doing until it ends.
        if self._is_teaching or self._answering_questions:
            return
        # Deferred resume state firing during teardown — the pauses
        # it would lift belong to subsystems already closed.
        if self._stop_latched:
            return
        if self.is_hypnagogic:
            # Mid-descent — the rest hold stands: the learners and
            # volition stay paused until the descent resolves (into
            # sleep, or back to waking where the falling edge routes
            # through this same method). Inner life resumes — it owns
            # the descent itself.
            self._suppress_volition = True
            self.inner_life.resume()
            return
        self.learner.resume()
        self.brain.frontal.self_learner.resume()
        # Volition and inner life wait for the user to go quiet — while
        # they're actively talking (teaching, rapid conversation,
        # answering its questions), it should focus on them, not
        # wander into bug scans, drawing, or exploration.
        self._resume_inner_life()

    def _render_self_report(
        self,
        content: str,
        intent: str = "self_report",
        confidence: float = 0.6,
        metadata: dict | None = None,
    ) -> str:
        """Render a semantic self-report through the language engine.

        The ``content`` is a semantic description of what happened, not
        a pre-written sentence Genesis recites — the language engine
        composes its actual words from it. This is the sanctioned path
        for operational responses (proposal management, etc.) so they
        never bypass its cognition with hardcoded reply templates.
        """
        from Self_World.Python.temporal_lobe.base import Thought as _Thought

        emo = self.feel()
        thought = _Thought(
            content=content,
            intent=intent,
            emotion=emo.label,
            confidence=confidence,
            metadata=metadata or {},
        )
        return self.language.render(thought, emo)

    def enter_teaching_mode(self, topic: str = "") -> None:
        """Put Genesis into teaching/training mode.

        Pauses code scanning, autonomous learning, art, and unrelated
        curiosity questions. Self-directed learning from the
        conversation stays active so it remembers what it's taught.

        Args:
            topic: Optional topic hint for curiosity filtering.
        """
        if self._is_teaching:
            if topic:
                self._teaching_topic: str = topic
                self.brain.frontal.teaching_topic = topic
            return
        self._is_teaching: bool = True
        self._teaching_topic = topic
        self.brain.frontal.teaching_mode = True
        self.brain.frontal.teaching_topic = topic

        self.learner.pause()
        self.inner_life.pause()

    def exit_teaching_mode(self) -> None:
        """Exit teaching/training mode and resume normal operation."""
        if not self._is_teaching:
            return
        self._is_teaching = False
        self._teaching_topic = ""
        self.brain.frontal.teaching_mode = False
        self.brain.frontal.teaching_topic = ""

        self.learner.resume()
        # Inner life and volition resume once the user goes quiet —
        # exiting teaching mid-conversation shouldn't flood the
        # exchange with stray urges.
        self._resume_inner_life()

    def enter_question_mode(self, topic: str = "") -> None:
        """Enter a focused question-answer session (/teach-questions).

        She asked; the user is answering. Takes the same posture
        teaching mode does — the autonomous learner and inner life
        pause so the exchange is the only thing she is doing, and
        volition stays held while questions are out. The question's
        target concept borrows the lesson-scope filter: her inline
        curiosity stays on what the exchange is about (follow-up
        questions that pertain still reach her; unrelated ones queue
        for later), and the executive's task set names what she's
        doing — the mechanics of focus, not just its name.

        The session ends when the queue drains
        (:meth:`end_question_session_if_done`), on /teach-questions
        stop or clear, or when the user goes quiet for the
        conversation focus window — whichever comes first.
        """
        if self._answering_questions:
            # Re-entering on the next pop — the new question's
            # concept becomes the scope.
            if topic:
                self._question_topic: str = topic
                self.brain.frontal.teaching_topic = topic
                try:
                    self.brain.frontal.executive.switch_task(topic)
                except Exception as e:  # noqa: BLE001
                    logger.debug(f"executive task switch failed: {e}")
            return
        self._answering_questions: bool = True
        self._question_topic = topic
        # Save whatever lesson scope was in force — a /teach active
        # on entry gets its filter back on exit.
        self._prior_qa_teaching = (
            self.brain.frontal.teaching_mode,
            self.brain.frontal.teaching_topic,
        )
        self.brain.frontal.teaching_mode = True
        self.brain.frontal.teaching_topic = topic
        self._prior_qa_task = self.brain.frontal.executive.active_task
        try:
            self.brain.frontal.executive.switch_task(topic or "answering questions")
        except Exception as e:  # noqa: BLE001 — task-set is advisory
            logger.debug(f"executive task switch failed: {e}")
        self.learner.pause()
        self.inner_life.pause()
        self._suppress_volition = True
        # Someone is answering her questions — the alert, attentive
        # posture game mode takes for play.
        self._learner_neuro_impulse(CHEM_NOREPINEPHRINE, 0.1)

    def exit_question_mode(self) -> None:
        """Leave the question-answer session and release its posture."""
        if not self._answering_questions:
            return
        self._answering_questions = False
        self._question_topic = ""
        teaching_mode, teaching_topic = getattr(self, "_prior_qa_teaching", (False, ""))
        self.brain.frontal.teaching_mode = teaching_mode
        self.brain.frontal.teaching_topic = teaching_topic
        if self._is_teaching:
            # A /teach that began during the session owns the filter
            # now — re-apply its declared topic.
            self.brain.frontal.teaching_mode = True
            self.brain.frontal.teaching_topic = self._teaching_topic
        try:
            self.brain.frontal.executive.switch_task(getattr(self, "_prior_qa_task", "") or "idle")
        except Exception as e:  # noqa: BLE001
            logger.debug(f"executive task restore failed: {e}")
        if not self._is_teaching:
            self.learner.resume()
        # Suppression and inner life release on the usual quiet
        # window — an exit mid-exchange shouldn't flood the turn.
        self._resume_inner_life()

    def end_question_session_if_done(self) -> bool:
        """End the question session once nothing remains to answer.

        The session's work is done when no popped question still
        awaits its answer and the queue holds nothing more — focus
        returns to the normal background. Called after every
        conversation turn so the drain is recognized wherever the
        answer arrived from.
        """
        if not self._answering_questions:
            return False
        if self.awaiting_question_answer or self.has_queued_questions:
            return False
        self.exit_question_mode()
        return True

    def pop_queued_question(self) -> dict[str, str] | None:
        """Pop the next queued question.

        Returns a dict with keys 'text', 'reason', 'target_concept',
        'question_type', 'gap_detail', or None if the queue is empty.
        Also sets the question as pending so the cognition engine
        treats the user's next input as an answer.
        """
        q = self.brain.frontal.pop_next_question()
        if q and q.get("target_concept"):
            self.brain.frontal._pending_question_concepts[q["target_concept"]] = q["text"]
        if q is not None:
            # A question is now out for an answer — an open turn. The
            # session takes the focused posture (background paused,
            # curiosity scoped, executive tasked); the deferred quiet
            # check ends it if the user walks away.
            self.enter_question_mode(q.get("target_concept", ""))
            self._defer(self.CONVERSATION_FOCUS_SECONDS, self._resume_inner_life)
        return q

    def clear_queued_questions(self) -> None:
        """Clear all queued questions."""
        self.brain.frontal.clear_question_queue()
