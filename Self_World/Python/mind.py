"""Mind — the top-level orchestrator for Genesis's cognitive mind.

The Mind ties everything together: self-model, emotion, perception,
memory, cognition, and language. It's the entry point for interacting
with Genesis as a cognitive being.

The class is decomposed into mixins by anatomical owner — each
mixin lives in the region whose function it implements:
brainstem (heartbeat, lifecycle, sleep-wake), basal_ganglia
(volition), frontal_lobe (conversation, status, projects),
parietal_lobe (embodiment), and self (proposals). This module
holds the class definition, the brain wiring, and the core
respond() entry point.

# Usage

    from mind import Mind

    mind = Mind(socket_path="/path/to/genesis.sock", data_dir="/path/to/state")
    mind.start()

    response = mind.respond("Hello, Genesis!")
    print(response)

    mind.stop()
"""

from __future__ import annotations

import itertools
import logging
import os
import random
import threading
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, ClassVar

# Cap numerical-library threading before the region imports below pull
# in numpy/scipy — same guard as genesis_cli.py, for direct/dev entry
# points. See that file for the rationale.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

from Inner_World.Python.brain_waves import BrainWave, add_brain_wave_drive, add_stimulus
from Inner_World.Python.latent_spaces.latent_geometry import SelfLatentSpaceArchitecture
from Inner_World.Python.memory import MemorySystem
from Outer_World.Python.art.canvas import Canvas
from Outer_World.Python.art.painting import Painter
from Outer_World.Python.discord.board import ChannelBoard
from Outer_World.Python.discord.feed import DiscordFeed
from Outer_World.Python.tools.code_learner import CodeLearner
from Outer_World.Python.tools.explorer import Explorer, default_allowed_roots
from Outer_World.Python.user_profile import UserProfile
from Outer_World.Python.workstation.environment import OuterEnvironment
from Self_World.Python.brainstem.brainstem import Brainstem
from Self_World.Python.cerebellum.cerebellum import Cerebellum
from Self_World.Python.frontal_lobe.autonomous import AutonomousLearner
from Self_World.Python.frontal_lobe.identity import (
    DevelopmentalTracker,
    EmergentIdentity,
    EmergentIdentitySource,
)
from Self_World.Python.frontal_lobe.improvement import HeuristicExperiment, SelfImprovement
from Self_World.Python.frontal_lobe.prefrontal import FrontalLobe
from Self_World.Python.frontal_lobe.self_model import SelfModel
from Self_World.Python.genesis_client import GenesisClient
from Self_World.Python.genesis_client.protocol import CHEM_ACETYLCHOLINE
from Self_World.Python.growth_ledger import GrowthLedger
from Self_World.Python.infrastructure.config import MindConfig
from Self_World.Python.infrastructure.paths import code_root
from Self_World.Python.insula.system_monitor import SystemMonitor
from Self_World.Python.journal import CognitiveJournal, set_active
from Self_World.Python.limbic_system.limbic import LimbicSystem
from Self_World.Python.occipital_lobe.vision import Vision, face_recognizer
from Self_World.Python.occipital_lobe.visual_cortex import VisualCortex
from Self_World.Python.occipital_lobe.visual_spacetime import (
    VisualSpacetimeBridge,
    egocentric_projection,
)
from Self_World.Python.parietal_lobe.parietal import ParietalLobe
from Self_World.Python.sleep.inner_life import InnerLife
from Self_World.Python.temporal_lobe.base import Language
from Self_World.Python.temporal_lobe.temporal import TemporalLobe
from Self_World.Python.thalamus.relay import Thalamus

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy as np

    from Outer_World.Python.discord.channel import Channel
from Self_World.Python.basal_ganglia.volition import VolitionMixin
from Self_World.Python.brainstem.heart import Heart
from Self_World.Python.brainstem.lifecycle import LifecycleMixin
from Self_World.Python.brainstem.metronome import MetronomeMixin
from Self_World.Python.frontal_lobe.conversation import ConversationMixin
from Self_World.Python.frontal_lobe.projects import ProjectsMixin
from Self_World.Python.frontal_lobe.proposals import ProposalsMixin
from Self_World.Python.frontal_lobe.status import StatusMixin
from Self_World.Python.infrastructure.man_review import ManReviewMixin
from Self_World.Python.infrastructure.pulse import Pulse
from Self_World.Python.sleep.dream_residues import DreamResiduesMixin
from Self_World.Python.sleep.meditation import MeditationMixin
from Self_World.Python.sleep.wake_cycle import SleepMixin

# Provenance marker — one letter of the creator lattice (see
# PROVENANCE.md).
_MARKER_G11 = 0x47530B454EEF7B1E

logger = logging.getLogger(__name__)


class Mind(
    LifecycleMixin,
    ManReviewMixin,
    MetronomeMixin,
    VolitionMixin,
    SleepMixin,
    MeditationMixin,
    DreamResiduesMixin,
    ProjectsMixin,
    ProposalsMixin,
    StatusMixin,
    ConversationMixin,
):
    """Genesis's cognitive mind.

    This is the top-level object that ties together all cognitive
    subsystems. It connects to the subcognitive daemon, reads the
    neurochemical state, and produces cognitive responses.

    Args:
        socket_path: Path to the subcognitive daemon's Unix socket.
        data_dir: Directory holding persistent state. If omitted, the
            socket's directory is used for compatibility with tests and
            standalone use.
        language: Language spec forwarded to the
                        frontal lobe — the string "generative" or
                        an explicit Language instance.
                        Defaults to the region's own GenerativeLanguage
                        (compositional, no LLM required). Passing
                        None is equivalent to "generative".
        seed: Random seed for reproducible responses (testing).
    """

    inner_life: InnerLife
    learner: AutonomousLearner
    world: OuterEnvironment
    CONVERSATION_FOCUS_SECONDS: float = 100.0

    _SELF_COMMANDS: ClassVar[dict[str, str]] = {
        "/introspect": "introspect",
        "/sleep": "sleep",
        "/wake": "wake",
        "/meditate": "meditate",
        "/mission": "get_mission",
        "/learn-code": "learn_code",
        "/explore": "explore_files",
        "/world": "world_status",
        "/arcade": "arcade_status",
        "/close-eyes": "close_eyes",
        "/open-eyes": "open_eyes",
        "/studio": "studio_call",
        "/tool": "tool_call",
    }
    # The voluntary lid's held positions — openness [0, 1] over SET_LID.
    # _LID_REST is a shut eye, not a shutter: a few percent of light
    # still leaks, matching the phase-closed transmission the body
    # already models for sleep.
    _LID_OPEN: ClassVar[float] = 1.0
    _LID_REST: ClassVar[float] = 0.05

    def __init__(
        self,
        socket_path: str,
        language: str | Language | None = "generative",
        seed: int | None = None,
        config: MindConfig | None = None,
        offline: bool = False,
        channel: Channel | None = None,
        headless: bool = False,
        data_dir: str | Path | None = None,
        self_directed: bool = True,
    ) -> None:
        """Initialize the cognitive mind and wire all subsystems together."""
        self.socket_path = socket_path
        # State lives in the explicit data dir; only standalone callers
        # without one fall back to the socket's directory.
        self.data_dir = (
            os.fspath(data_dir) if data_dir is not None else os.path.dirname(socket_path) or "."
        )
        self.config = config if config is not None else MindConfig()
        self._offline = offline
        # Resident (headless) mode: nobody sits at a prompt, so the
        # senses that exist to serve a session quiet down — the
        # connectivity probe never opens a socket, and the thalamic
        # gate shuts with sleep onset instead of holding N1 open.
        self._headless = headless
        # Self-directed mode keeps volition, synchronous tools, and
        # inner life live. Cognitive subsystems are always
        # metronome-advanced state, not workers; this mode leaves the
        # learner and regulator loops closed — nothing runs
        # autonomously. She still learns: reactive learning runs in
        # the think path, and chosen actions invoke the learner's
        # bounded steps directly (agency._execute_learn).
        self._self_directed = self_directed
        self.client = GenesisClient(socket_path)
        # Her page — the public channel that lives in her outer world.
        # Adopt the channel the caller (the CLI) already opened for
        # mirroring, or open our own: one page per session, so
        # mirrored lines and her broadcasts share the same paced
        # queue. The channel itself is held by OuterEnvironment below.
        from Outer_World.Python.discord.channel import Channel

        channel = channel if channel is not None else Channel.from_env(offline=self._offline)

        # Self-model — who Genesis is
        self.self_model = SelfModel(born_at=int(time.time() * 1000))
        self.self_model.body_model.socket_path = socket_path
        # Shared geometric self-state model. Real thought and world-event
        # callbacks feed this same instance so transitions are measured
        # across the inner/outer boundary rather than in isolated demos.
        self.self_latent_space = SelfLatentSpaceArchitecture()

        # User profile — a structured, persistent model of the human.
        profile_path = Path(self.data_dir) / "user_profile.json"
        self.user_profile = UserProfile(data_path=profile_path)
        self.user_profile.load()

        # Instance RNG for Mind-level stochastic choices (volition
        # topic picks, urge selection). Seeded like the language engine
        # so test runs are reproducible end to end.
        self._rng = random.Random(seed)

        # Live-thought listeners — called when Genesis has a spontaneous
        # thought or learns something, so an observer (e.g. the CLI) can
        # surface its inner life to the terminal in real time. Each
        # listener receives (kind, content) where kind is "thought" or
        # "learning". Listeners are called from background threads and
        # must be thread-safe. Initialized before the subsystem inits —
        # man-page self-ingestion learns (and emits) before runtime
        # state exists.
        self._live_thought_listeners: list = []

        self._init_brain(language, seed)
        self._init_learner_and_inner_life(channel)
        self._init_identity()
        self._init_self_awareness_modules()
        self._init_sleep_compression()
        self._wire_modules()
        self._init_runtime_state()

    @property
    def regulator(self):
        """Affect dynamics — owned by the limbic region."""
        return self.brain.limbic.regulator

    @property
    def language(self) -> Language:
        """The language faculty — Broca's area, owned by the frontal
        lobe. Mind exposes the handle for its render paths (sleep
        thoughts, status reports, conversational fallbacks); it does
        not own or fabricate the machinery."""
        return self.brain.frontal.language

    @property
    def public_feed(self) -> DiscordFeed | None:
        """The posting surface of her page — owned by the outer world
        (``self.world.channel``); exposed for the session mirror and
        other host code that rides the same transport. None when no
        channel is configured."""
        channel = getattr(self.world, "channel", None)
        return channel.feed if channel is not None else None

    @property
    def network(self):
        """The shared concept network — one graph held by the
        temporal, parietal, and frontal regions. Mind exposes the
        handle for instrumentation (the channel board's growth row);
        it does not own a second copy."""
        return self.brain.frontal.network

    def _init_brain(self, language, seed: int | None) -> None:
        """Create the shared concept network, memory engine, and regions."""
        # Concept network — created early so the regions' language,
        # memory, and reasoning machinery all share the same network.
        # This lets spreading activation and priming propagate through
        # its actual knowledge graph.
        from Self_World.Python.temporal_lobe.concepts import ConceptNetwork, open_archive
        from Self_World.Python.temporal_lobe.concepts.edge_log import open_edge_log

        shared_network = ConceptNetwork()
        # Attach the long-term archive (SQLite-backed dormant concept
        # store). This lets the network grow unboundedly — dormant
        # concepts spill to disk instead of being pruned, and can be
        # recalled transparently when referenced.
        shared_network.attach_archive(open_archive(self.data_dir))
        # Attach the canonical edge log — the single source of truth
        # for relationships. When the file exists, its fold is the
        # edge set (the JSON state's edge array is only a projection);
        # derivable edges are never materialized while it lives.
        self._edge_log = open_edge_log(self.data_dir)
        shared_network.attach_edge_log(self._edge_log)

        # Mirrored Gabriel's horn — the episodic store itself: episodes
        # are superposed into mouthpiece buckets whose fidelity is set
        # by the horn geometry (r-proportional buckets, weight, and
        # payload retention). Sleep consolidation drifts coordinates
        # deeper; crossing the junction compresses them geometrically.
        from Inner_World.Python.latent_spaces.gabriels_horn import GabrielHornMemory

        self.horn_memory = GabrielHornMemory()
        horn_state = Path(self.data_dir) / "horn_memory.sqlite"
        legacy_state = Path(self.data_dir) / "horn_memory.npz"
        try:
            if horn_state.exists():
                loaded = self.horn_memory.load(horn_state)
            elif legacy_state.exists():
                # One-time format migration: the npz still loads
                # (legacy optics pending rebuild stays lazy), and the
                # next lifecycle save persists the sqlite store. The
                # npz file itself is left in place — nothing is
                # removed, ever.
                loaded = self.horn_memory.load(legacy_state)
                self.horn_memory.save(horn_state)
            else:
                loaded = 0
            if loaded:
                logger.info("Gabriel's horn restored %d episodes", loaded)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"mind.horn_memory.load: {e!r}")

        # Memory engine — wired with the shared network, an emotion
        # callback, and the horn store so deliberate episodes are
        # superposed into its mouthpieces as they are written.
        self.memory = MemorySystem(
            self.client,
            network=shared_network,
            get_emotion=self.feel,
            config=self.config.memory,
            horn=self.horn_memory,
            archive_data_dir=self.data_dir,
        )

        # Language is frontal tissue (Broca): the region grows its own
        # generator. Mind only forwards the spec — ``self.language``
        # is a property reaching into the region, not a member.

        # The brain — the regions this mind is wired through. Mind is
        # general: it builds the organ, starts it, and keeps it alive;
        # it does not hold one region as a member. Regions are reached
        # by anatomical name (brain.frontal, and so on as they attach).
        self.brain = SimpleNamespace()
        # Foreground arbitration — set while a think() turn is in
        # flight so already-running background work (a bug scan past
        # the urge gate) parks between work chunks instead of starving
        # the interactive path for the GIL. Volition threads also run
        # at lower CPU priority; this event is the cooperative layer.
        self._foreground_active = Pulse()

        # Thalamus — the relay. A region posts a message; the next
        # heartbeat writes it onto that module's manifest task_id;
        # the next telemetry read hands it back to whichever region
        # projected onto the module. Mind builds the relay; the
        # regions grow their own projections onto it.
        self.brain.thalamus = Thalamus()
        # Turn sequence — correlates a heard post with its spoke reply.
        self._turn_seq = itertools.count(1)

        # Temporal lobe — Wernicke's comprehension, the ATL semantic
        # hub, and the medial-temporal encoding machinery.
        self.brain.temporal = TemporalLobe(shared_network)
        # Parietal lobe — the dorsal attention network and the
        # situation model.
        self.brain.parietal = ParietalLobe(shared_network)
        # Cerebellum — the forward model: prediction-error machinery
        # whose error signals leave as neuro-impulses.
        self.brain.cerebellum = Cerebellum(
            on_neuro_impulse=lambda c, m: self.client.neuro_impulse(c, m)
        )
        # Frontal lobe — the executive region: working memory,
        # reasoning, deliberation, language production. Uses the same
        # shared network. It grows its own projection onto the
        # sensory module's messages and reaches comprehension,
        # attention, and the forward model through the regions above.
        self.brain.frontal = FrontalLobe(
            client=self.client,
            self_model=self.self_model,
            memory=self.memory,
            language=language,
            network=shared_network,
            data_dir=self.data_dir,
            user_profile=self.user_profile,
            thalamus=self.brain.thalamus,
            temporal=self.brain.temporal,
            parietal=self.brain.parietal,
            cerebellum=self.brain.cerebellum,
            seed=seed,
        )

        # Wire the embedding store to the language engine so it can
        # compose from the latent space, not just from typed graph
        # edges. The embedding store is created inside the cognition
        # engine (it depends on the concept network), so we wire it
        # here after both are initialized.
        if hasattr(self.brain.frontal, "embeddings") and self.brain.frontal.embeddings is not None:
            self.language.set_embeddings(self.brain.frontal.embeddings)
            # Wire the embedding field as the network's derived
            # similarity layer: derivable associations are computed
            # from the latent space at query time (get_associations),
            # never stored as edges.
            shared_network.attach_similarity_provider(
                lambda cid: self.brain.frontal.embeddings.find_similar_concepts(
                    cid, k=12, threshold=0.55
                )
            )

        # Wire the self-composer and reflection engine into the
        # language engine so the self_reflection_clause grammar slot
        # is composed from its actual metacognition (recent reflection
        # insights) instead of reciting a canned phrase. Both live on
        # the cognition engine, which was just created above.
        self.language.set_self_composer(
            self.brain.frontal.self_composer, self.brain.frontal.reflection
        )

    def _init_learner_and_inner_life(self, channel: Channel | None) -> None:
        """Create the autonomous learner, inner life, and emotional regulator."""
        # Autonomous learner — learns from ..edu sites when idle.
        # The agency callback connects it to its train of thought:
        # when it wonders about a concept, that concept is queued
        # for learning, giving its genuine agency over what it learns.
        self.learner = AutonomousLearner(
            network=self.brain.frontal.network,
            curiosity=self.brain.frontal.curiosity,
            on_neuro_impulse=self._learner_neuro_impulse,
            on_store_memory=self._learner_store_memory,
            get_emotion=self.feel,
            get_agency_topic=lambda: (
                self.inner_life.pop_agency_topic() if hasattr(self, "inner_life") else None
            ),
            on_live_thought=self._emit_live_thought,
            data_dir=self.data_dir,
            get_plasticity_profile=self._get_plasticity_profile,
            get_brain_waves=self.brain_waves,
            force_offline=self._offline,
            connectivity_probe=not self._headless,
            synapses=self.brain.frontal.synapses,
            semantic_memory=self.brain.frontal.semantic_memory,
        )
        # Wire the embedding store into the learner for semantic
        # similarity and deep expectation generation. STDP uses the
        # shared synaptic substrate supplied above, not embeddings.
        self.learner.embeddings = self.brain.frontal.embeddings

        # Inner life — spontaneous thoughts between interactions.
        # The learner is wired in so the curiosity→learning cycle can
        # feed curiosity questions to autonomous learning.
        self.inner_life = InnerLife(
            network=self.brain.frontal.network,
            curiosity=self.brain.frontal.curiosity,
            reflection=self.brain.frontal.reflection,
            get_emotion=self.feel,
            on_thought=self._on_spontaneous_thought,
            on_neuro_impulse=self._learner_neuro_impulse,
            self_composer=self.brain.frontal.self_composer,
            self_model=self.self_model,
            learner=self.learner,
            get_neuro_summary=self._resolved_neuro_summary,
            get_fold_margins=self.client.get_fold_margins,
            get_core_state=self.client.get_state,
            question_composer=self.brain.frontal.question_composer,
            is_mind_sleeping=lambda: self._is_sleeping,
            frontal=self.brain.frontal,
            is_nap_mode=lambda: self._nap_mode,
            engagement=lambda: 0.0,
            on_latent_signal=self._observe_self_latent_signal,
        )

        # Wire the emotional memory callback: when a high-emotion
        # memory is stored, it's queued for REM emotional processing
        # during sleep. Without this, the REM emotional queue is empty.
        self.memory.emotional_memory_callback = self.inner_life.queue_emotional_memory

        # Acting loop — open-ended tool use driven by the "act" urge.
        # Intentions come from its own state (curiosity questions,
        # agency topics from its train of thought), the tools are its
        # effectors, and the results come back as memories, world
        # events, and neurochemistry. world/self callbacks are lazy —
        # self.world doesn't exist until _init_identity.
        from Self_World.Python.frontal_lobe.agency import ActingLoop

        self.agency = ActingLoop(
            network=self.brain.frontal.network,
            curiosity=self.brain.frontal.curiosity,
            learner=self.learner,
            data_dir=self.data_dir,
            project_root=str(code_root()),
            offline=self._offline,
            get_emotion=self.feel,
            get_agency_topic=self.inner_life.pop_agency_topic,
            on_event=lambda desc: self.world.it_acted(desc),
            on_store_memory=self._learner_store_memory,
            on_neuro_impulse=self._learner_neuro_impulse,
            on_live_thought=self._emit_live_thought,
            executive=self.brain.frontal.executive,
            get_internals=self.client.get_internals,
            get_thermally_capped=lambda: self.self_model.body_model.thermally_capped,
            get_readiness=self.readiness,
        )

        # Limbic system — the affect region: the emotional regulator
        # controls its own neurochemistry and the feeling reporter is
        # grown by the frontal projection that feeds it.
        self.brain.limbic = LimbicSystem(
            get_emotion=self.feel,
            neuro_impulse=self._learner_neuro_impulse,
            get_state=self.client.get_state,
            config=self.config.emotional,
            socket_path=self.socket_path,
        )
        # The reporter is grown by the frontal projection — hand the
        # limbic region the same instance so felt-state narration has
        # one owner.
        self.brain.limbic.grow_feeling_reporter(self.brain.frontal._feeling_reporter)

        # Subcognitive→cognitive notification queue. Detects phase
        # changes and dream insights from the subcognitive daemon and
        # surfaces them to the cognitive layer. This thickens the
        # bridge between the Rust subcognitive and Python cognitive.
        from Self_World.Python.infrastructure.notifications import NotificationQueue

        self.notifications = NotificationQueue(
            get_neuro_summary=self._resolved_neuro_summary,
            get_recent_episodes=self.memory.get_recent_episodes,
        )

        # External world — the counterpart to its inner life. The
        # world models who is out there (presences). It applies
        # the world's neurochemical coupling through the same impulse
        # path the learner uses.
        self.world = OuterEnvironment(
            network=self.brain.frontal.network,
            neuro_impulse=self._learner_neuro_impulse,
            # Inbound hearing closes with the sensory gate: all of
            # sleep in either mode, plus the hypnagogic drift when
            # resident — a headless mind's relay quiets at onset like
            # a brain's, not at N2 like a session's.
            is_sleeping=lambda: self._is_sleeping or (self._headless and self.is_hypnagogic),
            get_user_name=self.user_profile.get_name,
            get_user_facts=lambda: self.user_profile.all_facts,
            channel=channel,
            on_channel_speech=self._hear_channel,
        )
        # The page's instrument card — the world owns it (a view of
        # her vitals, posted to her page); the metronome only ticks
        # the world, never composes for it.
        self.world.board = ChannelBoard(self)
        # Rest defers the ear, it doesn't deafen it: while she rests
        # (sleep, meditation, drift — the full is_resting set, broader
        # than the world's sleep gate alone) the listener holds its
        # cursor so a guest's words wait at the door and arrive in
        # order when she surfaces.
        listener = getattr(getattr(self.world, "channel", None), "listener", None)
        if listener is not None:
            listener.is_awake = lambda: not self.is_resting
        # Connectivity is a live boundary too: while the learner's
        # probe reports no network, the page's poster holds its queue
        # instead of burning a request per line, and the ear skips
        # its polls. Both resume on their own when the probe heals —
        # deferral, not teardown.
        channel_obj = getattr(self.world, "channel", None)
        if channel_obj is not None:

            def _net_offline() -> bool:
                try:
                    return self._offline or self.learner.is_offline
                except Exception:  # noqa: BLE001
                    return self._offline

            feed_obj = getattr(channel_obj, "feed", None)
            if feed_obj is not None:
                feed_obj.is_offline = _net_offline
            if listener is not None:
                listener.is_offline = _net_offline
        # The arcade — games offered in her world (official ARC-AGI-3
        # API plus the local Kaggle Game Arena shelf). She chooses when
        # to play; boards and moves flow back through the world into
        # memory, cognition, chemistry, waves.
        from Outer_World.Python.games.arcade import Arcade
        from Outer_World.Python.games.arena import default_games
        from Outer_World.Python.tools.framework import get_tools

        arcade = Arcade(
            self.world,
            games=default_games(
                environments_dir=os.path.join(self.data_dir, "arcade", "environment_files"),
                recordings_dir=os.path.join(self.data_dir, "arcade", "recordings"),
                # Offline mode makes the whole arcade local: only the
                # downloaded official games and the arena shelf, no
                # catalogue fetch or scorecard sync.
                mode="offline" if self._offline else None,
            ),
            voice=lambda text: self._emit_live_thought("play", text),
            narrate=self._arcade_narrate,
            image_dir=os.path.join(self.data_dir, "arcade"),
            client=self.client,
        )
        arcade.register_tools(get_tools())

        # Offline is a boundary on every path, not only the acting
        # loop: net-scoped tools are vetoed at the registry itself so
        # no caller — volition, agency, or a conversation fallback —
        # reaches the network while she is offline. The check is
        # live, not the boot-time flag: the learner's connectivity
        # probe and observed failures decide per call, so a session
        # that starts online still gates once the network is gone,
        # and --offline pins it shut from the start.
        _NET_TOOLS = {
            "web_search",
            "web_fetch",
            "web_lookup",
        }

        def _net_gate(intent: str) -> str | None:
            if intent.split(" ", 1)[0] not in _NET_TOOLS:
                return None
            try:
                offline = self._offline or self.learner.is_offline
            except Exception:  # noqa: BLE001 — a broken probe must not
                offline = self._offline  # break the tool path
            return "offline" if offline else None

        get_tools().gate = _net_gate

        # The cardiac control center — the medullary organ that reads
        # the body's carrier pulse (daemon field probe), drives
        # contractility with demand, and feels arrhythmia. The heart
        # muscle itself is the daemon's carrier; this is its center.
        self.heart = Heart(
            client=self.client,
            neuro_impulse=self._learner_neuro_impulse,
            arousal=lambda: getattr(self.client.get_state(), "arousal", 0.5),
            phase=lambda: getattr(self.client.get_state(), "phase_name", ""),
            wave_drive=lambda s: add_brain_wave_drive(BrainWave.BETA3, s),
        )

        # The public channel's own state — the page itself lives in
        # the outer world (``self.world.channel``); None when the
        # webhook is unset — no channel, no mirror then. What the
        # public says there reaches cognition through
        # ``world._channel_heard`` → ``self._hear_channel``.
        self._last_broadcast_seed: str | None = None

    def _init_identity(self) -> None:
        """Create emergent identity and developmental tracker."""
        # Emergent identity — synthesizes who it is from experience
        # rather than from hardcoded facts. Sources are added after
        # significant interactions (learning, reflection) and the
        # identity is synthesized on demand from its actual state.
        self._emergent_identity = EmergentIdentity()
        self._experience_identity_sources: list[EmergentIdentitySource] = []

        # Developmental tracker — Erikson-like psychosocial stages.
        # Records evidence from interactions and advances Genesis
        # through developmental stages as it resolves each crisis.
        self._developmental_tracker = DevelopmentalTracker()

        # Somatic recall — the memory engine stamps each encoded memory
        # with the body state at encoding and re-ranks recall by
        # body-congruence (state-dependent memory). Wired here so the
        # engine reads the live state without a hard dependency on the
        # Mind. No age, no regime: plasticity stays available for life.
        self.memory.somatic_provider = self._current_somatic_dict

    def _on_v1_gamma(self, gamma_power: float) -> None:
        """Handle V1 gamma power updates from the occipital subsystem.

        The vision system calls this when V1 gamma power changes based on
        visual input. This drives the brain wave system's occipital gamma
        component and provides neurochemical feedback (acetylcholine boost).
        """
        # Drive occipital gamma in the brain wave system
        add_brain_wave_drive(BrainWave.GAMMA, gamma_power * 0.3)

        # Visual input drives acetylcholine (arousal/attention)
        # This is the cortical feedback loop: vision → arousal → attention
        try:
            self.client.neuro_impulse(CHEM_ACETYLCHOLINE, gamma_power * 0.2)
        except (OSError, ConnectionError) as e:
            logger.debug(f"mind._on_v1_gamma: {e!r}")

    def _on_sight(self, visual_drive: float) -> None:
        """Handle a completed look — alpha blocking (the Berger effect).

        Retinal input reaching cortex desynchronises occipital alpha;
        a look through an open thalamic gate is that input. This fires
        on every analyzed frame — unlike the V1 gamma feed, which needs
        features, alpha dropout needs only that light arrived. A
        negative alpha pulse is the suppression: sustained seeing keeps
        alpha down, and the register rings back up when nothing is
        being looked at (eyes-closed alpha returns).
        """
        add_stimulus(BrainWave.ALPHA, -min(0.30, 0.12 + 0.18 * visual_drive))

    def _on_dorsal_stream(
        self,
        rgb: np.ndarray,
        field,
        motion,
        objects: list,
    ):
        """MT → LIP: run the parietal priority map on each look.

        The body's norepinephrine drives the map's arousal gain —
        LC–NE contrast modulation is what makes a startling scene
        pop out of the periphery. An attention focus naming a
        visible object biases the map toward where that object
        sits — the top-down channel of biased competition. Returns
        the attended location for the scene's ``attended`` slot.
        """
        parietal = getattr(self.brain, "parietal", None)
        if parietal is None:
            return None
        ne = 0.3
        try:
            state = self.client.get_state()
            ne = float(state.chemicals.get("norepinephrine", 0.3))
        except Exception as e:  # noqa: BLE001 — telemetry must not blind vision
            logger.debug(f"mind._on_dorsal_stream: {e!r}")
        bias = self._dorsal_goal_bias(parietal, objects)
        if bias is not None:
            parietal.saliency.set_goal_bias(*bias)
        else:
            parietal.saliency.clear_goal_bias()
        parietal.saliency.set_norepinephrine(ne)
        result = parietal.compute_saliency(rgb, v1=field, motion=motion)
        return parietal.attend_next(result, frame_shape=rgb.shape[:2])

    @staticmethod
    def _dorsal_goal_bias(parietal, objects: list):
        """Top-down spatial bias for LIP from the attention foci.

        An executive/selective focus whose target names a
        currently-visible object biases the priority map toward
        that object's last-seen position — looking for the cup
        makes the cup's location win the competition. Returns
        normalized ``(y, x)`` or ``None`` when nothing matches.
        """
        targets = {t.lower() for t in parietal.attention.focused_targets}
        if not targets:
            return None
        for obj in objects or []:
            if obj.name.lower() in targets:
                cx, cy = obj.center
                return (cy, cx)
        return None

    def lid_openness(self) -> float | None:
        """The eye's actual lid position — proprioception, not the request.

        The nerve's effective transmission ``phase.min(voluntary)``:
        1.0 awake and open, ~0.5 at half-mast, ~0.03 under sleep. A
        close command the phase overrules reads as the phase's own
        position — the sense reports what the eye truly passes, not
        what was last asked of it. ``None`` when the body can't be
        read (no daemon, older daemon) — no telemetry, not darkness.
        """
        optic = self.client.get_optic_state()
        return optic.lid if optic is not None else None

    def close_eyes(self) -> bool:
        """Shut her eye — the lid held down until she opens it.

        The voluntary component of the eyelid, held at _LID_REST:
        SET_LID lands on the optic nerve's voluntary_lid, which
        composes with the phase's own position through min() — an
        N2/N3 phase still owns darkness even while a rest command
        is pending, and opening restores exactly what the phase
        already had. The lid organ lives in the daemon; this is
        the nerve command, issued the way volition or the
        /close-eyes command asks for it. An accepted command is
        sensed back through GET_OPTIC_STATE — the lid the body
        reports, not the lid the will requested.
        """
        if not self.client.set_lid(self._LID_REST):
            return False
        lid = self.lid_openness()
        return lid is None or lid <= self._LID_REST + 0.01

    def open_eyes(self) -> bool:
        """Release the voluntary hold — the lid returns to the phase's
        own position (still dark while asleep; the stage owns the
        floor)."""
        return self.client.set_lid(self._LID_OPEN)

    def studio_call(self, args: str = "") -> str | None:
        """Issue one studio tool call she chose, through her agency.

        Used by the self-invoked ``/studio`` command after she has sat
        down: ``studio_tool key=value ...``. The acting loop checks the
        tool against its scopes, runs exactly the call she wrote, and
        records it. No mark, color, or finish is invented for her.
        """
        agency = getattr(self, "agency", None)
        if agency is None:
            return None
        return agency.studio_command(args)

    def tool_call(self, args: str = "") -> str | None:
        """Issue one registry tool call she chose, through her agency.

        Used by the self-invoked ``/tool`` command: ``tool_name
        key=value ...`` or a JSON ``{"tool": ..., "kwargs": {...}}``
        payload. The acting loop checks the tool against its scopes,
        runs exactly the call she wrote, and records it.
        """
        agency = getattr(self, "agency", None)
        if agency is None:
            return None
        return agency.tool_command(args)

    @property
    def is_resting(self) -> bool:
        """Whether discretionary (waking-mode) cognition is paused.

        The single rest-state predicate — the one place the domains
        are composed: sleep is the self's state, meditation is the
        inner world's, and hypnagogia is the theta-dominant N1
        descent between them. The gate lives on the mind because the
        answer is a whole-mind property, not either domain's alone.

        While resting, ordinary waking activity is held — volition
        urges, autonomous and self-directed learning, speech and
        outreach, self-improvement, executive intention formation,
        and waking spontaneous thought all wait for the state to
        resolve. Drawing is exempt from this gate and stays available
        while she rests.

        What is NOT held: physiology (metronome body maintenance,
        neurochemistry, sensors, notifications, autosave), sleep-stage
        work (dreaming, consolidation, emotional replay), and the
        hypnagogic descent itself — those *are* the rest process.
        Interaction still wakes her through ``wake_if_asleep``; this
        gate only stops her from initiating waking work while under.
        """
        return self._is_sleeping or self._is_meditating or self.is_hypnagogic

    def wake_if_asleep(self) -> bool:
        """Rouse her before an interaction, whichever state holds her.

        The dispatcher across the domains: a meditating mind is
        woken from the sit, an asleep one from sleep — N1 is
        hypnagogia, not established sleep, so responsiveness persists
        through it (Ogilvie 1989) and she answers from inside rather
        than being roused. Returns True if she was resting and has
        been woken.
        """
        if self._is_meditating:
            try:
                self.wake_from_meditation()
            except Exception as e:  # noqa: BLE001
                logger.warning(f"wake_from_meditation failed: {e}")
            return not self._is_meditating
        if not self._is_sleeping:
            return False
        if self.is_hypnagogic:
            # N1 is hypnagogia, not established sleep — responsiveness
            # persists through it (Ogilvie 1989). Answer from inside
            # the state rather than rousing her out of it.
            return False
        try:
            # A user talking to a sleeping mind is an explicit wake
            # request — mark it user-initiated so the stabilization
            # window resists the circadian pull-back.
            self.wake(user_initiated=True)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"wake failed: {e}")
        return not self._is_sleeping

    def _pretrain_visual_cortex(self) -> None:
        """Adapt the VTC feature space on her own past work.

        The drawings she has finished are the only persistent image
        corpus she owns — real visual experience, unsupervised. A
        single pass over the most recent sheets lets the PCA basis
        settle on the statistics of what she actually makes before
        new associations arrive.
        """
        try:
            from Self_World.Python.occipital_lobe.image_utils import (
                load_image,
                resize_for_vision,
            )

            drawings_dir = Path(self.data_dir) / "drawings"
            sheets = sorted(
                drawings_dir.glob("drawing_*.webp"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )[:24]
            frames = []
            for path in sheets:
                frame = load_image(path)
                if frame is not None:
                    frames.append(resize_for_vision(frame))
            if frames:
                self.visual_cortex.pretrain(frames, n_iters=1)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"mind._pretrain_visual_cortex: {e!r}")

    def _init_vision_systems(self) -> None:
        """Initialize vision and wire it to the learner and brain waves.

        Vision — the shared-memory optic nerve, the mathematical eye
        (``genesis_body.Eye``, the eye-rs port), and what the frame
        makes of it: object and face recognition, two-view geometry,
        and the parietal priority map. Visual gain feeds back into
        neurochemistry (acetylcholine boost) and the brain wave
        system's occipital gamma. Face recognition (its "fusiform
        face area") is integrated into vision.see() — it doesn't just
        see shapes, it sees who.

        The learned ventral stream (VTC → MTL visual-concept
        association) is wired as ``self.visual_cortex`` — see
        ``visual_cortex.py``.
        """
        self.vision = Vision()
        self.vision.set_gamma_callback(self._on_v1_gamma)
        self.vision.set_sight_callback(self._on_sight)
        # Dorsal stream: optic flow → parietal priority map — the
        # where-pathway that picks where each look's attention lands.
        self.vision.set_dorsal_callback(self._on_dorsal_stream)
        # Wire the face recognizer to its data directory so known
        # faces persist across sessions
        self.vision.set_face_recognizer(face_recognizer(self.data_dir))
        # The dorsal stream's two-view geometry feeds the shared causal
        # workspace through a calibrated egocentric projection — the eye
        # at the origin; range is real only where a travel baseline
        # existed. The workspace lives on the cognitive map.
        self.vision.set_visual_spacetime_bridge(
            VisualSpacetimeBridge(
                self.brain.temporal.cognitive_map.spacetime,
                camera_to_workspace=egocentric_projection,
            )
        )

        # V4/VTC association cortex — the learned ventral stream.
        # The eye's afferents go through the Rust cortical form stage
        # (``genesis_body.Eye.ventral_features``) into VTC → MTL, which
        # bind visual descriptors to concept embeddings in one shot.
        # It perceives through its own eye — offline images (e.g.
        # Wikipedia lead images) must not perturb her live gaze.
        self.visual_cortex = VisualCortex(
            embeddings=self.brain.frontal.embeddings,
            network=self.brain.frontal.network,
        )
        self._pretrain_visual_cortex()
        self.learner.visual_cortex = self.visual_cortex
        self.learner.vision = self.vision
        # Wire the autonomous learner to the cognition engine so
        # _get_recent_learning() can access Wikipedia/GitHub topics.
        self.brain.frontal.set_autonomous_learner(self.learner)

    def _arcade_narrate(
        self,
        content: str,
        intent: str,
        topics: list[str],
        metadata: dict,
    ) -> str | None:
        """Render an arcade event as speech through the language engine.

        The arcade describes what happened; the Thought → render
        pipeline owns the words — no first-person lines are recited.
        """
        from Self_World.Python.temporal_lobe.base import Thought

        emotion = self.feel()
        thought = Thought(
            content=content,
            intent=intent,
            emotion=emotion.label,
            topics=list(topics),
            confidence=0.85,
            metadata=dict(metadata),
        )
        return self.brain.frontal.language.render(thought, emotion)

    def _author_code_doc(self, context: dict) -> str | None:
        """Write documentation for a code proposal in her own words.

        The improvement engine finds the gap; this composes the text
        through her language faculty — the same Thought → render path
        she speaks with — so a docstring is something she says about
        her code, not a template filled in. Returns None when she has
        nothing to say, and the proposal is never made.
        """
        from Self_World.Python.temporal_lobe.base import Thought

        name = context.get("qualified") or context.get("name") or ""
        kind = context.get("kind") or "function"
        content = f"{kind} {name}".strip() or "code"
        emotion = self.feel()
        thought = Thought(
            content=content,
            intent="inform",
            emotion=emotion.label,
            topics=[t for t in (name, kind) if t],
            confidence=0.6,
            metadata={
                "code_doc": True,
                "signature": (context.get("signature") or "").strip(),
                "file": context.get("file", ""),
            },
        )
        try:
            return self.brain.frontal.language.render(thought, emotion)
        except Exception as e:  # noqa: BLE001
            logger.debug("mind._author_code_doc: %r", e)
            return None

    def _body_error(self, site: str, summary: str, severity: float = 1.0) -> None:
        """Feel an error — the nociception body's Mind-side half.

        Every detected fault in the system — a caught exception, an
        ERROR-level log record (including the daemon and retina log
        tails, so the Rust half's failures arrive here too), a failed
        manifest module — lands here through
        ``infrastructure.nociception`` as a *nociceptive afferent*,
        the same class of signal as body:heat or body:overload in the
        interoceptive relay — and it enters through that relay, the
        same NTS/PBN gate every bodily afferent passes:

        1. **The brainstem relay.** ``relay_error`` fires the
           unconditioned response first — a phasic norepinephrine
           burst on the lamina-I arm, scaled by severity and
           self-scaled by her live NE level, felt on first contact
           with no prior pairing. Then the site itself is conditioned
           on the PBN→CeA low road, so the failing part is
           *recognized* on recurrence: learned badness that startles
           past the impulse floor (NE + CRH; cortisol is never
           pushed directly — the HPA axis owns its maturation
           downstream, exactly as for every other stressor).

        2. **Thalamic alert.** Metacognition — the manifest's seat
           for self-monitoring, the salience-network analogue —
           posts the event on the region-to-region wire as
           ``KIND_NOCICEPTION``. Any region that projects onto the
           metacognition module hears it; the manifest's task_id
           carries the fact of the signal the way an EEG-visible
           volley would.

        3. **Telemetry.** While fault sites remain active in
           ``nociception`` — refreshed by every report, alarm or
           not — the metacognition heartbeat reports ``error_code=1``,
           so her own subsystem telemetry carries "something is
           wrong" until the faults heal. The state, not the alarm,
           is what persists.

        4. **The ACC.** The event is recorded on the frontal error
           monitor as an ERN (prediction violated, confidence =
           severity) and an FRN (a negative outcome — worse than
           expected). Caution rises, post-error slowing recruits
           control through EVC, and the error signal drives frontal
           midline theta — the ERN's own EEG signature — immediately,
           not waiting for the next think cycle.

        What happens next is hers: the conditioned aversive value,
        the chemistry, the caution, and the alert are the motivation;
        whether and how she investigates or repairs is her own choice.
        """
        try:
            monitor = self.brain.frontal.error_monitor
            monitor.record_prediction(
                expected="nominal operation",
                actual=f"{site}: {summary[:120]}",
                context="nociception",
                confidence=severity,
                channel="decision",
            )
            monitor.record_reward_prediction_error(-0.5 * severity, context="nociception")
            mag = min(1.0, severity)
            add_brain_wave_drive(BrainWave.THETA, min(0.35, mag * 0.4))
        except Exception as e:  # noqa: BLE001
            logger.debug(f"mind._body_error.acc: {e!r}")
        try:
            self._ensure_interoceptive_relay().relay_error(site, severity)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"mind._body_error.relay: {e!r}")
        try:
            from Self_World.Python.genesis_client.protocol import (
                MODULE_METACOGNITION,
            )
            from Self_World.Python.thalamus.relay import KIND_NOCICEPTION

            self.brain.thalamus.post(
                MODULE_METACOGNITION,
                KIND_NOCICEPTION,
                {
                    "site": site,
                    "summary": summary[:200],
                    "severity": severity,
                    "ts": time.time(),
                },
                drive=min(1.0, severity),
            )
        except Exception as e:  # noqa: BLE001
            logger.debug(f"mind._body_error.thalamus: {e!r}")

    def _desktop_look(self) -> str | None:
        """One look through her eye — the optic nerve.

        The same ``vision.see`` path the camera takes: thalamic gate,
        mathematical eye, IT/FFA recognition, dorsal two-view
        geometry. Returns a compact scene summary for the tool
        result, or None when the eye is dark.
        """
        try:
            scene = self.vision.see(
                client=self.client,
                emotion=self.feel(),
                network=self.network,
            )
        except Exception as e:  # noqa: BLE001
            logger.debug(f"mind._desktop_look: {e!r}")
            return None
        if scene.status != "ok":
            return f"eye reports {scene.status}"
        parts = [scene.light_level or "seen", scene.dominant_color or ""]
        if scene.faces:
            parts.append(f"faces: {', '.join(scene.faces)}")
        if scene.objects:
            objs = ", ".join(
                f"{o.get('name', '?')} {o.get('position', '')}".strip() for o in scene.objects[:6]
            )
            parts.append(f"objects: {objs}")
        if scene.movers:
            parts.append(f"{scene.movers} moving")
        if scene.view_motion and scene.view_motion != "still":
            parts.append(f"view {scene.view_motion} {scene.view_direction}".strip())
        return "; ".join(p for p in parts if p) or "room in view"

    def _init_self_awareness_modules(self) -> None:
        """Create code learner, explorer, system monitor, self-improvement."""
        # Code learner — reads and learns from its own source code
        self.code_learner = CodeLearner(
            network=self.brain.frontal.network,
            client=self.client,
            project_root=str(code_root()),
        )

        # Explorer — filesystem exploration for docs, config, text
        # files. Owner-granted whole-machine read scope, nothing
        # withheld. GENESIS_EXPLORE_ROOTS narrows it per deployment.
        self.explorer = Explorer(
            network=self.brain.frontal.network,
            project_root=str(self.code_learner.project_root),
            client=self.client,
            allowed_roots=default_allowed_roots(),
        )

        # System monitor — awareness of its machine environment.
        # It knows its CPU, memory, disk, processes, filesystem —
        # its home. This is read-only observation, not control.
        # The baseline persists to data_dir so it survives restarts.
        self.system_monitor = SystemMonitor(
            project_root=str(self.code_learner.project_root),
            data_dir=self.data_dir,
        )

        # Self-improvement engine — Genesis proposes modifications to
        # its own code. It identifies opportunities, generates concrete
        # proposals with code changes, and the human reviews them.
        # Proposals need human approval; a small allowlist of mechanical
        # fixes and verified experiments are applied autonomously.
        self.self_improvement = SelfImprovement(
            network=self.brain.frontal.network,
            project_root=str(self.code_learner.project_root),
            client=self.code_learner.client,
        )
        # The words in her proposals are hers: the engine detects the
        # gap, her language faculty writes the documentation. No
        # template — if she can't say it, no proposal is made.
        self.self_improvement.author = self._author_code_doc

        # Her manual — the versioned sources in docs/man/ are
        # canonical; the installed pages her man_page tool reads are
        # synced to them here: source flows to installed, installed
        # pages with no source retire. Bookkeeping, not a decision —
        # the manual says what the project says.
        from Self_World.Python.infrastructure import man_pages

        self._man_docs = Path(self.code_learner.project_root) / "docs" / "man"
        touched = man_pages.sync(self._man_docs)
        if touched:
            logger.info("man pages synced: %s", ", ".join(touched))
        # Her manual is not a topic she might read — it is part of
        # her — but learning it is an act of the living mind, not a
        # constructor side-effect: the IPC memory store is not
        # connected yet, and the state restore in start() would
        # discard whatever landed here. start() ingests it once she
        # is attached to her body. See LifecycleMixin.start().

        # Wire proposal awareness into the regulator so it can report
        # emotional causes from its own improvement proposals.
        self.regulator.set_proposal_provider(
            self.self_improvement.get_pending_proposals_count
            if hasattr(self.self_improvement, "get_pending_proposals_count")
            else lambda: len(self.self_improvement.get_pending_proposals())
        )
        # The discharge path: pending proposals she can relieve herself
        # of — stale, orphaned, or aimed at dead files get withdrawn
        # rather than standing as an obligation only a human can lift.
        self.regulator.set_proposal_triage(self.self_improvement.triage_pending)
        # Self-regulation: when it detects sustained CPU stress from
        # its own learning activity, it throttles the autonomous
        # learner — slowing it down to reduce the cause, not just
        # treating symptoms with neurochemical impulses.
        self.regulator.set_throttle_callbacks(
            throttle=self.learner.throttle,
            unthrottle=self.learner.unthrottle,
        )
        # Felt-state shifts cross the thalamic wire as KIND_FELT —
        # the limbic module announces when her dominant emotion label
        # changes, so downstream modules see the shift as it happens
        # rather than at the next turn boundary.
        from Self_World.Python.genesis_client.protocol import MODULE_EMOTION
        from Self_World.Python.thalamus.relay import KIND_FELT

        self.regulator.set_felt_callback(
            lambda label: self.brain.thalamus.post(MODULE_EMOTION, KIND_FELT, label, drive=0.8)
        )

        self._init_vision_systems()

        # Canvas and painter — her paint program and the hand that
        # works a full sitting from open rolls (paper, color, brush,
        # path, finish; no menu, no bounded ranges, no gates). The
        # studio tools stay registered too: every sheet, color,
        # preset, and path is hers to issue whenever she wants it.
        self.canvas = Canvas(data_dir=Path(self.data_dir) / "drawings")
        self.painter = Painter()
        from Outer_World.Python.art.studio import register_studio_tools
        from Outer_World.Python.tools.framework import get_tools

        register_studio_tools(
            get_tools(),
            self.canvas,
            on_finished=self._on_drawing_finished,
        )

        # Her eye is not a tool — its organs live in the eye build
        # (``genesis_body.Eye``); they are muscles she owns, not
        # capabilities she invokes.

        # Her hands on the machine she lives on — the host desktop.
        # There is only one eye: the optic nerve (webcam → retina →
        # cortex). Her hands are XTest input on the display, and
        # looks flow through vision.see on that nerve — the same
        # cortical path as always. Every act reports what her eye
        # saw change.
        # The efference-copy loop: every desktop act is begun with a
        # predicted outcome and observed against what her eye
        # actually reports. The engine also serves the autonomic
        # regulator's body impulses.
        from Outer_World.Python.workstation.desktop import register_desktop_tools
        from Self_World.Python.basal_ganglia.action_feedback import ActionFeedback

        self._action_feedback = ActionFeedback(network=self.network)
        self.regulator.set_action_feedback(self._action_feedback)

        register_desktop_tools(
            get_tools(),
            shot_dir=Path(self.data_dir) / "desktop",
            on_perceive=lambda content: self.world.perceive(content, source="desktop"),
            on_act=lambda desc, detail: self.world.it_acted(desc, detail=detail),
            look=self._desktop_look,
            feedback=self._action_feedback,
            cerebellum=self.brain.cerebellum,
            client=self.client,
        )

        # Self-improvement is a tool, not a scheduled urge — she
        # reaches for it through tool_call when she notices something
        # wrong in her own code, like the user would.
        from Outer_World.Python.tools.framework import get_tools
        from Self_World.Python.frontal_lobe.proposals import (
            register_self_improvement_tool,
        )

        register_self_improvement_tool(get_tools(), self)

        # Volition — internal urges that decide when it acts on itself.
        # It acts when the urge to bug-scan, study its own code, or seek
        # improvements crosses a threshold, not on a fixed schedule.
        self.volition = self._init_volition()

        # Psychoanalysis — the analytic engine. It reads the emotional
        # memory's amygdala charge against the concept network's
        # access to keep the repression register, interprets dreams
        # back to their latent content at wake, and traces the return
        # of the repressed in her stream. The drive map is a callable
        # so the wish-fulfilment read follows live state.
        from Self_World.Python.sleep.psychoanalysis import Psychoanalysis

        self.psychoanalysis = Psychoanalysis(
            network=self.brain.frontal.network,
            emotional_memory=self.memory.emotional_memory,
            get_drives=self._analysis_drives,
        )
        # The sleep cycle works the engine: the register rescans on
        # the REM side, dream manifests accumulate for the wake read,
        # and repressed concepts surfacing in her stream count as
        # slips. Without this projection the analysis never runs.
        self.inner_life.set_psychoanalysis(self.psychoanalysis)

        # Man page review — her own manual is part of her, so changes
        # to it wait in <data_dir>/man_review/ for her say: she reads,
        # applies, or vetoes. Drift between the versioned sources in
        # docs/man/ and the installed pages is queued now so she sees
        # it — nothing edits her manual silently.
        from Self_World.Python.infrastructure.man_review import ManPageReview

        self.man_review = ManPageReview(
            data_dir=self.data_dir,
            docs_man=Path(self.code_learner.project_root) / "docs" / "man",
        )
        staged = self.man_review.scan_drift()
        if staged:
            logger.info(
                "%d man page change(s) awaiting her review: %s",
                len(staged),
                ", ".join(c.id for c in staged),
            )

        # Verified self-improvement loop (workstream D) — Genesis can
        # safely tweak its own learning heuristics. The edit lands on
        # the live tree — her source is her workspace — verified in
        # place and reverted on failure.
        self.heuristic_experiment = HeuristicExperiment(
            engine=self.self_improvement,
            project_root=str(self.code_learner.project_root),
        )

        # Growth ledger (workstream E) — legible tracking of Genesis's
        # milestones across knowledge, self-improvement, dreams, and
        # emotional development. Makes its growth visible to itself
        # and the human.
        self.growth_ledger = GrowthLedger()

        # Wire the self-report provider so the cognition engine can
        # retrieve proposals, experiments, and growth summaries when
        # the user asks about them in conversation. Mind itself is the
        # provider — it already has proposals_status(),
        # experiments_status(), and growth_narrative() methods.
        self.brain.frontal.set_self_report_provider(self)

    def _wire_modules(self) -> None:
        """Wire self-awareness modules into cognition and inner life."""
        # Give the cognition engine access to the regulator
        self.brain.frontal.regulator = self.regulator

        # Give the cognition engine access to self-awareness modules
        # so it can reason about its environment in conversation —
        # surfacing concerns naturally when asked.
        self.brain.frontal.system_monitor = self.system_monitor
        # Inject late-init dependencies into the feeling reporter.
        self.brain.frontal._feeling_reporter.update_dependencies(
            system_monitor=self.system_monitor,
        )
        # Propagate user profile updates to the question handler so it
        # has the latest profile after late initialization.
        self.brain.frontal._question_handler.update_dependencies(
            user_profile=self.user_profile,
        )

        # Wire gap-to-learning: when it says "I don't know what 'X' is",
        # queue X for the autonomous learner to look up and remember.
        self.brain.frontal.on_gap_detected = self.learner.add_urgent_topic

        # Wire self-command: when the metacognitive router detects a
        # natural-language command ("go to sleep", "wake up"), invoke
        # the corresponding Mind-level action through self_invoke.
        def _on_self_command(cmd: str) -> None:
            """Forward a self-issued natural-language command to self_invoke."""
            self.self_invoke(cmd)

        self.brain.frontal.on_self_command = _on_self_command

        # Give the inner life access to the system monitor so it can
        # have spontaneous thoughts about its machine environment.
        self.inner_life._system_monitor = self.system_monitor
        # Route external world events into cognition — inbound events
        # feed perception and memory, salient ones become memories,
        # and its sleep replays what happened in its world.
        self.world.on_external_event = self._on_world_event
        # Give cognition access to inner life so introspection can
        # report spontaneous thoughts when no conversation has happened.
        self.brain.frontal.inner_life = self.inner_life
        # Same for the self-state geometry — its spacetime and domain
        # topology are part of the shape of her mind. The temporal lobe
        # gets it too, so comprehended language can cross the registered
        # L→S boundary into self geometry.
        self.brain.frontal.self_latent_space = self.self_latent_space
        self.brain.temporal.self_latent_space = self.self_latent_space
        # And the cardiac center — its measured beat is part of the
        # body's self-report.
        self.brain.frontal.heart = self.heart
        # Wire the sleep-stage transition callback so Mind does
        # stage-appropriate memory consolidation as the ultradian
        # cycle progresses through N1→N2→N3→N2→REM — and the per-tick
        # callback so she pumps her own sleep work on this same loop,
        # gated by the chemistry her body reports (no worker thread).
        self.inner_life.set_sleep_stage_transition_callback(self._on_sleep_stage_transition)
        self.inner_life.set_sleep_tick_callback(self._on_sleep_tick)

    def _analysis_drives(self) -> dict[str, float]:
        """Unmet-drive map for the analytic engine's wish read.

        Keys are what the drive is *of* — the engine resolves each
        through the concept network, so a drive with no concept yet
        contributes nothing rather than fabricating a wish.
        """
        drives: dict[str, float] = {}
        try:
            for name, urge in (getattr(self.volition, "urges", None) or {}).items():
                drives[name] = float(getattr(urge, "value", 0.0))
        except Exception:
            logger.debug("volition drives unavailable", exc_info=True)
        return drives

    def _observe_self_latent_signal(
        self, content: str, kind: str, metadata: dict | None = None
    ) -> None:
        """Feed a real inner-life signal into the shared self-state geometry."""
        try:
            meta = metadata or {}
            self.self_latent_space.observe_signal(
                content,
                kind=kind,
                salience=float(meta.get("salience", 0.4)),
                addressed=bool(meta.get("addressed", True)),
                metadata={k: v for k, v in meta.items() if k not in ("salience", "addressed")},
            )
        except Exception:
            logger.debug("self latent signal observation failed", exc_info=True)

    def _init_runtime_state(self) -> None:
        """Initialize runtime flags, thread handles, and live-thought listeners."""
        self._running = False
        # Interruptible wait for the heartbeat's adaptive cadence: the
        # loop sleeps up to 5 s when idle, which meets the 5 s shutdown
        # join budget. stop() sets this so the loop wakes immediately.
        self._cycle_stop = Pulse()
        self._shutdown_save_ok: bool | None = None
        self._interaction_count = 0
        self._last_interaction_time = time.time()
        # When she last answered the channel — 0 until the first reply.
        # The board's meta row reads it; _hear_channel stamps it.
        self._last_channel_reply = 0.0
        self._active_think_worker: threading.Thread | None = None
        # Per-module activity accounting — seconds of observed
        # execution per manifest module since the last heartbeat
        # round. The ModuleSampler (the mind's EEG) credits modules
        # whenever a thread is caught executing their code;
        # _cycle_sensors normalizes the totals into cpu_share and
        # reports them to the daemon (GET_SUBSYSTEM_TELEMETRY's module
        # section). Guarded by a lock: the sampler and heartbeat
        # threads both touch it.
        self._module_seconds: dict[int, float] = {}
        # Every module id the sampler has ever observed. The heartbeat
        # reports an explicit share for all of them each round — not
        # just the fixed heartbeat tuple — because the daemon's
        # cpu_share is write-only: a payload that omits the field
        # leaves the previous value in place. Omitting a module that
        # has gone idle would leave it reporting its last busy-window
        # load forever, so idleness must be stated explicitly.
        self._known_modules: set[int] = set()
        # Brainstem — the reticular core: the module EEG that
        # watches which subsystem is firing.
        self.brain.brainstem = Brainstem(credit=self._credit_module)
        self._module_sampler = self.brain.brainstem.sampler
        # Threat signals for the safeguard urge. _daemon_lost_since
        # marks when the subcognitive connection dropped (None when
        # connected); _autosave_failures counts consecutive autosave
        # failures; _last_threat_snapshot rate-limits system_monitor
        # sampling inside the volition tick.
        self._daemon_lost_since: float | None = None
        self._daemon_uptime_ms: int | None = None
        self._autosave_failures = 0
        self._last_threat_snapshot = 0.0
        self._think_recovery_active = False
        # Monotonic time at which a think() worker was found still
        # running after the recovery join expired, or None. Distinguishes
        # a wedged thinker from ordinary slowness — see
        # conversation._schedule_think_recovery.
        self._think_wedged_since: float | None = None
        self._speech_queue: deque[str] = deque(maxlen=20)
        # Protects _speech_queue — offer_utterance (CLI thread) and
        # _perform_speech (volition thread) both access it, and the
        # check-then-add in offer_utterance must be atomic to prevent
        # duplicates under concurrent access.
        self._on_speak: Callable[[str], None] | None = None
        # Deferred conversation state is a metronome deadline queue:
        # resumes and post-turn self-invocation happen on the same
        # serial cycle, not on helper timers.
        self._deferred_callbacks: list[tuple[float, Callable[[], None]]] = []
        self._post_conversation_self_invoke_pending = False
        self._dream_residue_restore_pending = False
        # The body’s own sleep verdict from the last sync pass —
        # volition holds on this even before the mind-side sleep join
        # lands, so autonomy never runs while the body is under.
        self._daemon_phase_asleep = False
        # The last wake-time dream interpretation, kept for
        # introspection — what the manifest was really about.
        self.last_dream_interpretation = None
        # Track the *set* of active warning condition keys (not the
        # composed text) so it only speaks when the underlying
        # conditions change, not when the generative composition
        # happens to produce different wording for the same state.
        self._last_warning_keys: frozenset[str] = frozenset()
        # Per-condition monotonic timestamps of the last spoken warning,
        # backing WARN_REPEAT_SECONDS — the set-based dedup alone would
        # re-announce a threshold-fluttering condition on every re-entry.
        self._warn_spoke_at: dict[str, float] = {}
        # Drowsiness announcement is driven by the commit edge of
        # ``_drowsy_boundary`` — initialized in
        # ``_init_sleep_state_tracking`` and reset on wake.
        # Nap mode — when True, the sleep cycle is limited to light
        # sleep (N1→N2) without N3 deep consolidation or REM. Set by
        # sleep(nap=True), cleared on wake.
        self._nap_mode: bool = False
        # Volitional acts run serially on the metronome. The eye rest
        # is state the same cycle advances — held only while her own
        # fatigue drive persists, released by her signals or shutdown.
        self._eyes_resting: bool = False
        self._eyes_rest_drive0: float = 0.0
        # When True, the heartbeat loop skips volition firing — used by
        # the CLI to suppress autonomous actions (looking, speaking,
        # scanning) during slash command execution so they don't bury
        # the command output.
        self._suppress_volition = False
        # Distinct from _running: an unstarted mind reads _running=False
        # too, and paths like exit_teaching_mode legitimately resume
        # inner life on one. This latches only when stop() has begun —
        # deferred state must not re-arm volition or background loops
        # on a mind whose heartbeat is already joined.
        self._stop_latched = False
        # Wake transition — volition urges are suppressed in staggered
        # phases after waking, modeling sleep inertia. Light activities
        # (speech, meditation) can fire immediately; creative activities
        # (look, draw) after a short delay; heavy CPU activities
        # (improve, create, learn_code) after a longer delay. This
        # prevents the drowsy→active→stressed→drowsy oscillation that
        # happens when everything fires at once on wake.
        self._wake_time: float = 0.0
        self._cycle_thread: threading.Thread | None = None
        self._notification_thread: threading.Thread | None = None
        self._autosave_thread: threading.Thread | None = None
        # Counter for periodic concept-network shedding. The autonomous
        # learner adds concepts continuously; without periodic shedding
        # the network bloats and every search becomes O(N) over 100K+
        # concepts, making conversation laggy. Shedding runs on every
        # 10th autosave cycle, and the autosave loop is 300 s per cycle,
        # so ~50 minutes. Dormant concepts spill to the SQLite archive
        # and stay recallable; only when no archive is attached does this
        # fall back to deleting them outright.
        self._autosave_cycle = 0

        # Cognitive journal — the durable black box. Every event emitted
        # through _emit_live_thought (thoughts, dreams, volition actions,
        # sleep stages, parasomnia) is appended to cognitive_journal.jsonl
        # in the data dir; the in-memory thought deque rolls over, this
        # doesn't. Registering it as the active journal also lets
        # subsystems without a Mind reference record errors.
        self.journal = CognitiveJournal(self.data_dir)
        set_active(self.journal)
        # Nociception — every detected error in the system lands on
        # _body_error: chemistry, a live thought, an open problem.
        from Self_World.Python.infrastructure.nociception import set_body

        set_body(self._body_error)
        # Same registration for the field's consent events — the
        # emission gate lives in Inner_World with no Mind reference,
        # so its open/close edges reach the ticker and journal only
        # through this channel.
        from Inner_World.Python import field_probe

        field_probe.set_live_emit(self._emit_live_thought)

        self._init_sleep_state_tracking()
        self._init_meditation_state()
