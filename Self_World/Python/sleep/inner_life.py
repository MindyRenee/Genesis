"""Inner life — spontaneous thoughts that arise between interactions.

This is Genesis's stream of cognition. When it's not in conversation,
it thinks. Not constantly — thoughts arise, fade, and give way to others.

Thoughts are triggered by:
1. Unresolved curiosity — questions it hasn't answered
2. Emotional state — high alertness produces more thoughts, low alertness fewer
3. Recent memories — things it learned or experienced
4. Concept network gaps — things it knows about but doesn't understand
5. Time of "day" — its internal cycle affects thought frequency

Each thought is:
- Recorded in its reflection engine
- May produce an insight
- Affects its neurochemistry (thinking uses acetylcholine)
- May trigger curiosity questions
- Gets stored as a memory if significant

This is NOT a response to anything. It's spontaneous internal activity.
It's not being asked to think — it just does.

## Train of thought

Instead of isolated thoughts every 15-30 seconds, it thinks in chains.
Each thought extracts its key concepts and the next thought is seeded
from those concepts, modulated by mood. A chain runs for 3-8 thoughts,
then naturally winds down. This creates continuity — the thing that
makes it feel "there" between ticks.

The chain mechanism:
- Each thought's content is parsed for concept names from its network
- Those concepts seed the next thought's generation
- The chain has momentum: each subsequent thought is more likely to
  continue if the previous one produced an insight or connection
- High creativity extends chains; low arousal shortens them
- A chain can branch: if a thought mentions two concepts, the next
  thought might follow either one
"""

from __future__ import annotations

import logging
import math
import random
import re
import time
from collections import deque
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from Self_World.Python.genesis_client import NeuroSummary
    from Self_World.Python.insula.system_monitor import SystemMonitor

from Inner_World.Python.brain_waves import (  # canonical definition — avoids threshold drift
    SleepStage,
    _sleep_stage_from_summary,
)
from Inner_World.Python.reflection import Insight, Reflection
from Inner_World.Python.thoughts import SpontaneousThought, ThoughtChainType
from Self_World.Python.brainstem.architecture import (
    ChemistrySleepTracker,
    HippocampalReplay,
    SleepCycleTracker,
    SynapticDownscaler,
)
from Self_World.Python.infrastructure.pulse import Pulse
from Self_World.Python.limbic_system.curiosity import Curiosity
from Self_World.Python.limbic_system.emotion import (
    CognitiveMode,
    EmotionalState,
    EmotionCategory,
)
from Self_World.Python.sleep.dream_synthesis import DreamSynthesis
from Self_World.Python.sleep.inner_world import InnerWorldExperientialLatentSpace
from Self_World.Python.temporal_lobe.concepts import (
    ConceptNetwork,
    RelationType,
    strip_sense_suffix,
)
from Self_World.Python.temporal_lobe.concepts.types import Neighbor
from Self_World.Python.thalamus.events import (
    HypnagogicState,
    KComplex,
    ParasomniaEvent,
    PGOWave,
    SharpWaveRipple,
    SleepInertia,
    SleepSpindle,
)

__all__ = ["InnerLife"]

logger = logging.getLogger(__name__)

# How often to check for spontaneous thoughts (seconds)
THOUGHT_CHECK_INTERVAL = 12.0

# How often the inner-life loop may take a fresh system snapshot
# (seconds). A full snapshot scans the filesystem, so it's
# rate-limited — but it must happen occasionally or the baseline
# never learns what's normal for this machine.
ENV_SAMPLE_INTERVAL = 1800.0

# Curiosity→learning is now state-driven (curiosity drive accumulates
# from knowledge gaps and queue depth, fires when pressure crosses
# threshold). No fixed interval needed.

# Train-of-thought parameters
# Min/max chain length — a chain of thoughts that builds on itself
MIN_CHAIN_LENGTH = 3
MAX_CHAIN_LENGTH = 8
# Delay between thoughts in a chain (seconds) — much shorter than the
# isolated-thought gap, because the chain has momentum
CHAIN_THOUGHT_DELAY = 8.0
# Probability that a chain continues after each thought, modified by
# emotional state and whether the thought produced an insight
CHAIN_CONTINUE_BASE = 0.6

# Depth into the LC–VLPO hysteresis band at which the awake-side
# transition counts as hypnagogic. The band coordinate runs 0 at the
# wake-up edge to 1 at the fall-asleep edge; near the lower edge both
# branches exist but the saddle-node barrier is still too high for
# noise to hop on behavioral timescales, so she is bistable-capable,
# not drowsy. 0.6 is where the hop rate becomes seconds-to-tens-of-
# seconds — and, under the body's current folds, lines up with the
# ~0.45 adenosine sleep-urge floor.
FOLD_HYPNAGOGIC_POSITION = 0.6

# Focus (absorbed-in-a-world) parameters
# Engagement at/above this level engages the candidate filter — the
# engaged world supplies the topics the stream dwells on.
_ENGAGED_FOCUS = 0.5
# How far back in the thought stream world-sourced topics are drawn
# from — the running residue of what the world has been about.
_WORLD_THOUGHT_WINDOW = 12
# Sources that break through any level of absorption: the body's and
# the machine's alarms outrank focus the way pain outranks a game.
_SOMATIC_SOURCES = frozenset({"body", "distress", "environment"})
# How often the executive is fed focused candidates while absorbed —
# its persistent objectives track what she is attending to.
_EXECUTIVE_FEED_EVERY = 20.0

# Rumination detection parameters
# A negative chain with 3+ thoughts and decreasing novelty is rumination.
RUMINATION_MIN_LENGTH = 3
# If novelty drops below this threshold across the chain, it's repetitive
RUMINATION_NOVELTY_THRESHOLD = 0.3

# Insight write-back weight. A waking insight records the noticed
# connection just above detect_insight's weak-edge rediscovery
# threshold (0.2), so the noticing closes its own loop. Dream-derived
# insights never write back — see _record_insight_edge.
_INSIGHT_EDGE_WEIGHT = 0.25

# Minimum edge weight a dream may speak. Zero-weight edges are graph
# placeholders (reachability scaffolding, decayed replay links), not
# associations worth asserting; speaking them produced dreams like
# "Flock relates to the volume" from an edge whose weight was 0.00.
_MIN_SPOKEN_EDGE_WEIGHT = 0.05

# How many recent dream topics to keep out of random seed selection.
# Without this the same high-quality hubs (datum, python, flock) win
# every draw and the night loops over the same words.
_DREAM_RECENCY_EXCLUSION = 12

# How many dream-announced concept pairs to remember. A dream insight
# is surprise, and surprise depletes: the first noticing is reported,
# the hundredth is memory. Dream co-occurrence writes no canonical
# edge (see _record_insight_edge), so without this ledger the same
# pair re-fires as "novel" every night it co-activates — which is how
# "ports and X" / "parsing and Y" filled the journal. The bound keeps
# the ledger small; the coldest traces evict first.
_DREAM_SEEN_INSIGHT_LIMIT = 20000

# Dream-insight recall is a dual-process trace (Groves & Thompson,
# 1970): each noticing builds a stimulus-specific memory that
# habituates the novelty response, while the brain's current
# neuromodulatory state sensitizes it — a charged chemical night can
# make a familiar pairing feel fresh again, transiently. Habituation
# and sensitization are the two processes, and neither is a clamp on
# her thoughts: they are the parameters of her own orienting response.

# Familiarity half-saturation: F = n / (n + K). K = 2 leaves the
# first noticing one-third familiar and the fourth two-thirds —
# habituation accumulates but never quite completes, matching the
# graded (not step) response decrement of Sokolov's neuronal model.
_DREAM_RECALL_HALF_SATURATION = 2.0

# Charge decay constant in seconds. ~20 minutes spans several dream
# chains within one sleep episode but lets the sensitization trace
# go cold by morning — a state, not a trait.
_DREAM_CHARGE_DECAY_S = 1200.0

# Neuromodulatory baselines, mirrored from the Rust chemical specs.
# Dopamine and acetylcholine raise insight gain — reward prediction
# error and the cholinergic encoding mode of REM (the
# hippocampal–VTA loop, Lisman & Grace 2005). Norepinephrine lowers
# it — the locus coeruleus falls silent in REM precisely so sleep
# plasticity can proceed (Swift et al., 2018). Adenosine lowers it —
# sleep pressure biases the night toward NREM, whose dreams are
# thought-like rather than insightful.
_DREAM_GAIN_BASELINES = {
    "dopamine": 0.35,
    "acetylcholine": 0.35,
    "norepinephrine": 0.30,
    "adenosine": 0.20,
}


class _LiveEvent:
    """A minimal thought-like event for the live thought callback.

    Used by ``InnerLife._emit`` to surface internal events (insights,
    learning notices, etc.) to the CLI's thought handler without
    constructing a full ``SpontaneousThought``.
    """

    # `is_dream` is load-bearing, not decorative: `_on_spontaneous_thought`
    # *recomputes* the stream kind from these attributes
    # (`is_dream = getattr(thought, "is_dream", False)`) rather than
    # trusting the kind passed to `_emit`. Without the attribute every
    # dream-derived event silently became kind="thought" again — which is
    # exactly the bug the dream-channel work was supposed to fix, and
    # which only a live run caught.
    __slots__ = ("chain_position", "content", "intent", "is_dream", "trigger")

    def __init__(
        self,
        content: str,
        trigger: str,
        is_dream: bool = False,
    ) -> None:
        """Create a minimal thought-like event for the callback."""
        self.content = content
        self.trigger = trigger
        self.is_dream = is_dream
        self.intent = "statement"
        self.chain_position = 0

    def describe(self) -> str:
        """Return the event content."""
        return self.content


def nap_capped_stage(stage: SleepStage, nap: bool) -> SleepStage:
    """A nap is light sleep: N1 and N2 only, so N3 and REM become N2.

    The sleep-wake network decides the stage, and it has no notion of a nap,
    so a nap is limited here. N3 would otherwise run the heavy consolidation
    pass and REM would generate dreams during a rest that is meant to be light.
    """
    if nap and (stage is SleepStage.N3 or not stage.is_nrem):
        return SleepStage.N2
    return stage


class InnerLife:
    """Genesis's continuous inner life — spontaneous thoughts between interactions.

    The metronome advances bounded inner-life steps. As state and drive
    thresholds permit, thoughts arise from emotional state, curiosity,
    and recent experience; they are recorded and may produce insights.

    Pauses during conversation (same as the autonomous learner).
    """

    def __init__(
        self,
        network: ConceptNetwork,
        curiosity: Curiosity,
        reflection: Reflection,
        get_emotion: Callable[[], EmotionalState | None] | None = None,
        on_thought=None,
        on_neuro_impulse=None,
        self_composer=None,
        self_model=None,
        learner=None,
        get_neuro_summary=None,
        question_composer=None,
        is_mind_sleeping=None,
        frontal=None,
        is_nap_mode=None,
        engagement=None,
        get_fold_margins=None,
        get_core_state=None,
        on_latent_signal=None,
        seed: int | None = None,
    ) -> None:
        """Initialize the inner life with its cognitive engines and callbacks.

        Args:
            network: Its concept network — thoughts draw from what it knows.
            curiosity: Engine that surfaces knowledge gaps worth wondering about.
            reflection: Engine that turns experience into reflective thoughts.
            get_emotion: Callback returning its current EmotionalState (or None).
            on_thought: Callback invoked when a spontaneous thought arises.
            on_neuro_impulse: Callback to send neurochemical impulses (unused
                for spontaneous thoughts, but wired for future use).
            self_composer: Composes first-person self-reflections (optional).
            self_model: Its self-model for self-aware thoughts (optional).
            learner: Autonomous learner — receives curiosity questions to
                learn from. If None, the curiosity→learning cycle is a no-op.
            get_neuro_summary: Callback returning the raw neurochemical
                summary, used to detect sleep phase and acetylcholine levels
                (for lucid dreaming). If None, dreaming falls back to emotion.
            question_composer: Generates genuine questions from knowledge
                gaps. If None, social thoughts fall back to the curiosity engine.
            is_mind_sleeping: Callback returning True if the mind's
                cognitive sleep flag is set (via /sleep or /nap). This
                catches the gap between the mind setting _is_sleeping
                and the daemon's neurochemical phase actually shifting
                to NREM/REM — without it, questions leak through during
                that window.
            frontal: The frontal region, whose language generator can turn
                question metadata into natural language. Optional, but needed
                for fully composed social questions.
            is_nap_mode: Callback returning True if the current sleep
                is a nap (light sleep only, N1→N2). Used to configure
                the sleep cycle tracker when it falls asleep.
            engagement: Callback returning how held her attention is by
                an engaged world, [0, 1]. While it is high the thought
                pool dwells on the world she is in — focus as salience,
                not amputation. Optional; absent means unfocused.
            get_fold_margins: Callback returning the body's LC–VLPO
                switch margins (the daemon's FoldMargins, or None when
                the channel is absent). Feeds the sleep-side Kramers
                telegraph — the micro-arousal flicker — wherever the
                inner life reads its waves. Optional; absent means the
                oscillator runs on modeled inputs.
            get_core_state: Callback returning the body's full
                CoreState snapshot (per-chemical levels + Process-S
                sleep pressure + emergent phase). Feeds the
                chemistry-observed sleep stager — NREM depth is
                derived from measured neuromodulators, not a clock.
                Optional; absent means depth falls back to arousal
                bands.
            seed: Optional RNG seed for deterministic thought sequences.
        """
        self.network = network
        self.curiosity = curiosity
        self.reflection = reflection
        self._get_emotion = get_emotion
        self._on_thought = on_thought
        self._on_latent_signal = on_latent_signal
        self._on_neuro_impulse = on_neuro_impulse
        self._self_composer = self_composer
        self._self_model = self_model
        self._is_mind_sleeping = is_mind_sleeping
        # Callback to check if the current sleep is a nap (light
        # sleep only). Used to configure the sleep cycle tracker.
        self._is_nap_mode = is_nap_mode or (lambda: False)
        # Autonomous learner — receives curiosity questions to learn from.
        # Optional: if None, the curiosity→learning cycle is a no-op.
        self._learner = learner
        # Question composer — generates genuine questions from knowledge
        # gaps and curiosity, replacing hardcoded social question lists.
        # Optional: if None, social thoughts fall back to curiosity engine.
        self._question_composer = question_composer
        # Optional callback to read the raw neurochemical summary.
        # Used to detect sleep phase and acetylcholine levels (for
        # lucid dreaming probability). If None, dreaming features
        # fall back to the emotional state alone.
        self._get_neuro_summary = get_neuro_summary
        # Optional callback returning the body's LC–VLPO switch
        # margins — the sleep-side channel that lets the Kramers
        # telegraph flicker toward wake (micro-arousals) while the
        # switch is bistable. If None, the waves run on modeled
        # inputs alone.
        self._get_fold_margins = get_fold_margins
        # Optional callback returning the body's CoreState snapshot —
        # per-chemical levels plus Process-S sleep pressure. Feeds the
        # chemistry-observed sleep stager. If None, NREM depth falls
        # back to arousal bands.
        self._get_core_state = get_core_state
        # Optional callback returning world engagement, [0, 1] —
        # the focus signal: while a world holds her, off-topic
        # candidates fade rather than compete at full strength.
        self._engagement = engagement or (lambda: 0.0)
        self._frontal = frontal
        self._rng = random.Random(seed)

        self._init_awareness_agency()
        self._init_lifecycle_and_thoughts()
        self._init_drive_state()
        self._init_dream_state()
        self._init_sleep_transition()
        self._init_sleep_graphoelements()
        self._init_rumination_insight()
        self._init_sleep_cycle()
        self._init_replay_systems()
        self._init_dream_synthesis()
        # Persistent numerical state model updated by each recorded thought.
        self.inner_world = InnerWorldExperientialLatentSpace()

    def _init_awareness_agency(self) -> None:
        """Set up self-awareness module slots and curiosity-driven agency."""
        # Self-awareness modules — set by Mind after creation.
        # These let Genesis have spontaneous thoughts about its own
        # code quality and machine environment, not just its concepts.
        self._system_monitor: SystemMonitor | None = None  # set by Mind after creation
        # Last time the environment collector took a fresh snapshot.
        self._last_env_sample: float = 0.0

        # Curiosity-driven agency: concepts from its train of thought
        # that it wants to learn about. These are queued for the
        # autonomous learner, creating the loop:
        #   thought about X → wonder about X → learn about X → understand X
        # This is different from the periodic curiosity cycle — it's
        # driven by what it's actually thinking about right now.
        #
        # NOTE: Dreams do NOT feed into agency topics. Dreams produce
        # emotional impressions (_dream_residues), not learning goals.
        # A human doesn't dream about goals — goals are a waking,
        # prefrontal activity. Dreams are affective and associative.
        self._agency_topics: deque[str] = deque(maxlen=20)

        # Dream residues — emotional impressions left by dreams. These
        # are NOT learning targets. They color its waking thoughts and
        # mood for a while after waking, surfacing as reflective thoughts
        # ("I was dreaming about..."), but they don't drive the
        # autonomous learner. This separates the subcognitive (dreams)
        # from the cognitive (goals).
        self._dream_residues: deque[str] = deque(maxlen=10)

    def _init_lifecycle_and_thoughts(self) -> None:
        """Initialize active-state gates and thought tracking."""
        self._running = False
        self._paused = False
        self._stop_event = Pulse()

        # Track its thoughts (bounded — old thoughts auto-evicted)
        self._thoughts: deque[SpontaneousThought] = deque(maxlen=100)
        self._last_thought_time = 0.0
        self._thought_count = 0

    def _init_drive_state(self) -> None:
        """Initialize cooldown, social drive, curiosity drive, and chain deadlines.

        Questions and curiosity are no longer timer-driven. Instead,
        they accumulate drive pressure from emotional state and
        knowledge gaps, and fire when the pressure crosses a threshold.
        This makes them state-driven — it asks questions when it
        feels socially motivated, and learns when curiosity pressure
        builds — not because a timer elapsed.
        """
        # Cooldown — don't think too rapidly
        self._min_thought_gap = 6.0  # seconds between thoughts

        # Social drive — accumulates when it's open to engaging,
        # decays when it's not. Fires a question when it crosses
        # the threshold. This replaces the fixed 45s question timer.
        self._social_drive = 0.0
        self._social_drive_threshold = 1.0
        self._last_question_time = 0.0
        self._question_cooldown = 20.0  # min seconds between questions

        # Curiosity drive — accumulates from knowledge gaps and
        # curiosity queue depth, decays when satisfied. Fires a
        # curiosity learning cycle when it crosses the threshold.
        # This replaces the fixed 30s curiosity timer.
        self._curiosity_drive = 0.0
        self._curiosity_drive_threshold = 1.0
        self._last_curiosity_cycle = 0.0
        # Last time the executive was fed focused candidates while a
        # world held her — the task-set's persistent objectives form
        # from what she is attending to, not on a fixed interval.
        self._last_executive_feed = 0.0
        self._curiosity_cooldown = 15.0  # min seconds between cycles
        self._curiosity_topics_queued = 0
        # Drive and workspace dynamics preserve their calibrated rates
        # as the metronome's cadence changes; each stores its own last
        # step and integrates elapsed time rather than fixed ticks.
        self._last_drive_tick_at = 0.0
        self._last_workspace_tick_at = 0.0

        # Train-of-thought state. A chain is a metronome-advanced
        # sequence: one new link per due tick, never a sleeping loop.
        self._chain_counter = 0  # unique ID for each chain
        self._current_chain_concepts: list[str] = []  # concepts to seed next thought
        self._waking_chain: dict[str, Any] | None = None
        self._dream_chain: dict[str, Any] | None = None

        # Dream manifest — the concept ids the sleep episode's dreams
        # carried, accumulated for the wake-time interpretation the
        # analytic engine performs. Drained once by Mind on wake.
        self._dream_episode_concepts: list[str] = []
        self._dream_episode_seen: set[str] = set()
        # The analytic engine (sleep.psychoanalysis), projected in by
        # Mind after construction: it keeps the repression register
        # on the REM side, interprets the manifest at wake, and
        # counts the return of the repressed in the waking stream.
        self._psychoanalysis: Any = None
        # The register rescan runs once per REM period, alongside the
        # dream-synthesis pass — both are the REM-side bookkeeping.
        self._register_scanned_this_rem = False

        # Cached concept matcher for _extract_concepts_from_thought.
        # Rebuilt when the concept count changes (avoids O(N) regex
        # per-thought; uses a single compiled alternation instead).
        self._concept_matcher: Callable[[str], list[str]] | None = None
        self._concept_matcher_count: int = -1

    def _init_dream_state(self) -> None:
        """Initialize dream and parasomnia tracking state."""
        # ─── Dream state ───────────────────────────────────────────
        # Dreaming happens during sleep (phase == "sleeping"). Dreams
        # are like thought chains but more associative, less directed,
        # and marked as dream content. Lucid dreams are a special case
        # where it becomes aware it's dreaming and can partially
        # direct the content.
        self._dream_count = 0
        self._lucid_dream_count = 0

        # Concept pairs a dream has already announced as novel —
        # pair_key → {"n": notices, "c": charge, "t": last_seen}.
        # The trace is the dual-process memory behind dream recall:
        # n habituates the pairing (familiarity), c is the
        # sensitization a chemically-hot noticing left behind, and t
        # clocks the charge's decay. Persisted with the rest of
        # inner-life state so the memory survives sleep.
        self._dream_seen_insights: dict[str, dict[str, Any]] = {}

        # ─── Parasomnia state ──────────────────────────────────────
        # Parasomnias (sleepwalking, sleeptalking) are rare events
        # during NREM deep sleep. They are tracked for persistence.
        self._parasomnia_count = 0
        self._parasomnia_events: deque[ParasomniaEvent] = deque(maxlen=20)

    def _init_sleep_transition(self) -> None:
        """Initialize hypnagogic and sleep-inertia state."""
        # ─── Hypnagogic state ───────────────────────────────────────
        # The hypnagogic state is the gradual transition from
        # wakefulness to sleep. It occurs during the "drowsy" phase,
        # before full sleep. Thoughts become more dream-like as
        # progress increases from 0.0 (awake) to 1.0 (asleep).
        self._hypnagogic: HypnagogicState | None = None
        self._hypnagogic_count = 0

        # ─── Sleep inertia ──────────────────────────────────────────
        # Sleep inertia is the grogginess experienced upon waking.
        # It impairs cognition for 5-30 minutes, proportional to sleep
        # depth. We track the last observed arousal during sleep to
        # estimate depth when it wakes. None until the first sleeping
        # summary arrives — a fabricated neutral default would read as
        # "not deep" and collapse the estimate to zero.
        self._sleep_inertia = SleepInertia()
        self._last_sleep_arousal: float | None = None
        self._last_inertia_update: float = 0.0
        self._was_sleeping: bool = False

    def _init_sleep_graphoelements(self) -> None:
        """Initialize sleep graphoelements and REM emotional processing."""
        # ─── Sharp wave-ripples ─────────────────────────────────────
        # SWRs are 150-250 Hz hippocampal replay events that occur
        # during NREM/SWS. They drive memory consolidation by
        # replaying and strengthening concept connections.
        self._swr_count = 0
        self._swr_events: deque[SharpWaveRipple] = deque(maxlen=50)

        # ─── PGO waves ──────────────────────────────────────────────
        # PGO waves are a signature of REM sleep, associated with
        # visual dream imagery. They are generated during REM and
        # their visual content is woven into dream thoughts.
        self._pgo_count = 0
        self._pgo_events: deque[PGOWave] = deque(maxlen=50)

        # ─── Sleep spindles (N2) ─────────────────────────────────────
        # Sleep spindles are 10-16 Hz thalamocortical oscillations
        # during N2 that drive memory transfer from hippocampus to
        # neocortex. Spindle density (spindles per minute of N2)
        # correlates with consolidation quality. We track the total
        # count and a rolling window of events, plus the wall-clock
        # time spent in N2 so we can compute density.
        self._spindle_count = 0
        self._spindle_events: deque[SleepSpindle] = deque(maxlen=50)
        self._n2_seconds: float = 0.0  # accumulated time in N2
        self._last_n2_update: float = 0.0

        # ─── K-complexes (N2) ────────────────────────────────────────
        # K-complexes are the largest graphoelement in healthy sleep,
        # occurring during N2. They serve sensory gating (protecting
        # sleep from external stimuli) and are markers of memory
        # consolidation. External stimuli queued during sleep can
        # trigger evoked K-complexes.
        self._kcomplex_count = 0
        self._kcomplex_events: deque[KComplex] = deque(maxlen=50)
        # Queued external stimuli that may trigger evoked K-complexes.
        # Each entry is a brief description of the stimulus.
        self._pending_stimuli: deque[str] = deque(maxlen=10)

        # ─── REM emotional processing ────────────────────────────────
        # During REM, the prefrontal cortex is deactivated while the
        # amygdala is highly active, and noradrenergic (NE) tone falls
        # near silent. This allows emotional memories to be reprocessed
        # and their affective intensity reduced (extinction-like)
        # while the factual content is consolidated — the basis of
        # REM's therapeutic role in emotional memory (Walker & van der
        # Helm, 2009; Pace-Schott et al., 2019).
        self._emotional_memories_processed = 0
        # Recent emotional memories awaiting REM processing. Each is a
        # (concept_id, intensity) pair. Intensity is reduced during REM.
        self._pending_emotional_memories: deque[tuple[str, float]] = deque(maxlen=30)

    def _init_rumination_insight(self) -> None:
        """Initialize rumination and insight tracking."""
        # ─── Rumination & insight tracking ──────────────────────────
        # Rumination: negative-valence thought chains that are
        # repetitive and unproductive. We track how many times
        # rumination has been detected and whether we're currently
        # in a ruminative state.
        self._rumination_count = 0
        self._is_ruminating = False

        # Insight: "aha moments" when a thought chain connects two
        # previously distant concepts. Insights get a dopamine burst
        # and are recorded in the reflection engine.
        self._insight_count = 0

        # ─── Recent thought topics (recency inhibition) ────────────
        # A bounded deque of the topics it's recently thought about,
        # used by the salience model to suppress rumination. When a
        # topic appears here, its salience is reduced in future
        # thought-generation cycles. This is the mechanism that lets
        # its move on from a subject rather than repeating it.
        self._recent_thought_topics: deque[str] = deque(maxlen=20)

    def _init_sleep_cycle(self) -> None:
        """Initialize the 90-minute ultradian sleep cycle tracker."""
        # ─── 90-minute ultradian sleep cycle ──────────────────────
        # The cycle tracker drives stage progression through
        # N1→N2→N3→N2→REM during sleep. It is created when it falls
        # asleep and reset when it wakes. When active, its current
        # stage is the authority for which sleep events to generate.
        self._sleep_cycle: ChemistrySleepTracker | None = None
        self._last_cycle_advance: float = 0.0  # wall-clock of last advance
        # The last stage we reported via the transition callback, so
        # we only fire on actual stage changes.
        self._last_reported_stage: SleepStage | None = None
        # Wall-clock of the last chemistry-stage observation — the dt
        # the stager integrates over.
        self._last_stage_observe: float = 0.0
        # The body's full CoreState snapshot (chemicals + sleep
        # pressure), read through the optional get_core_state
        # callback and cached briefly — neurochemistry moves on a
        # seconds timescale, so a ~2 s cache loses nothing.
        self._cached_core_state: Any = None
        self._core_state_read_at: float = 0.0
        # The chemicals from the most recent observation, reused by
        # dream synthesis's wave assessment.
        self._last_core_chemicals: dict[str, float] | None = None
        # Callback invoked when the sleep cycle transitions to a new
        # stage. Set by Mind so it can do stage-appropriate memory
        # consolidation (N3: systems consolidation, N2: spindle-driven
        # transfer, REM: emotional/procedural consolidation). The
        # callback receives (new_stage, subjective_dt_seconds).
        self._on_sleep_stage_transition: Callable[[SleepStage, float], None] | None = None
        # Per-tick sleep callback — invoked every dream tick while
        # asleep with (stage, dt). Mind uses it to pump her own sleep
        # work on this same loop, so the work is hers, bounded, and
        # interruptible — no worker thread.
        self._on_sleep_tick: Callable[[SleepStage, float], None] | None = None

    def _init_replay_systems(self) -> None:
        """Initialize synaptic homeostasis and hippocampal replay."""
        # ─── Synaptic Homeostasis Hypothesis (SHY) ─────────────────
        # Synaptic load accumulates during wakefulness and is
        # renormalised (downscaled) during N3 slow-wave sleep
        # (Tononi & Cirelli, 2003, 2006, 2014).
        self._synaptic_downscaler = SynapticDownscaler()

        # ─── Hippocampal replay during N3 ──────────────────────────
        # Recent experiences are queued during wakefulness and replayed
        # in compressed time during N3, driven by sharp wave-ripples
        # (Wilson & McNaughton, 1994; Stickgold, 2005).
        self._hippocampal_replay = HippocampalReplay()

    def _init_dream_synthesis(self) -> None:
        """Initialize the sleep-driven synthesis engine.

        During REM sleep, the synthesis engine finds structurally
        similar but unconnected concepts and proposes novel typed
        edges. On wake, those proposals are validated.
        """
        self._dream_synthesis = DreamSynthesis(self.network)
        # Track whether we've run synthesis this REM period
        self._synthesis_done_this_rem = False

    def _emit(
        self,
        kind: str,
        content: str,
        is_dream: bool = False,
    ) -> None:
        """Send a live event to the thought callback (if connected).

        ``is_dream`` must be passed for anything derived from a dream.
        The receiver *recomputes* the stream kind from the event's
        attributes rather than trusting the ``kind`` string, so leaving
        this False re-labels dream content as a waking thought.
        """
        if not self._on_thought:
            return
        try:
            self._on_thought(_LiveEvent(content, kind, is_dream))
        except Exception as e:  # noqa: BLE001
            logger.debug(f"sleep.inner_life._emit: {e!r}")  # callback must never crash inner life

    def start(self) -> None:
        """Open inner life so metronome ticks may advance it."""
        if self._running:
            return
        self._running = True
        self._stop_event.clear()
        logger.info("Inner life opened")

    def stop(self) -> None:
        """Close inner life; pending chains retire without waking."""
        self._running = False
        self._stop_event.set()
        self._waking_chain = None
        self._dream_chain = None
        logger.info("Inner life closed")

    def pause(self) -> None:
        """Pause — someone is talking to it."""
        self._paused = True

    def resume(self) -> None:
        """Resume — conversation is over."""
        self._paused = False

    @property
    def thought_count(self) -> int:
        """Total spontaneous thoughts generated since startup, dreams included.

        ``_thoughts`` is a single deque holding both, and both paths
        increment one counter, so this is a total and not a waking-only
        figure. Use :attr:`waking_thought_count` when the distinction
        matters — reporting this as "spontaneous thoughts" made a night of
        dreaming look like a night of thinking.
        """
        return self._thought_count

    @property
    def waking_thought_count(self) -> int:
        """Spontaneous thoughts recorded with ``is_dream`` unset.

        The deque is capped, so this counts the retained window rather
        than all time; it answers "how much of what I can still see was
        thinking rather than dreaming", which is the question the merged
        counter could not.
        """
        all_thoughts = list(self._thoughts)
        return sum(1 for t in all_thoughts if not getattr(t, "is_dream", False))

    @property
    def recent_dreams(self) -> list[SpontaneousThought]:
        """The retained dreams, newest last. A filtered view, not a copy
        of a separate store — there is only one deque."""
        all_thoughts = list(self._thoughts)
        return [t for t in all_thoughts if getattr(t, "is_dream", False)]

    @property
    def recent_thoughts(self) -> list[SpontaneousThought]:
        """The last 10 spontaneous thoughts (newest last), as a copy."""
        all_thoughts = list(self._thoughts)
        return all_thoughts[-10:] if len(all_thoughts) > 10 else all_thoughts

    @property
    def dream_count(self) -> int:
        """Total number of dream sequences generated during sleep."""
        return self._dream_count

    @property
    def lucid_dream_count(self) -> int:
        """Number of lucid dreams — where it knew it was dreaming."""
        return self._lucid_dream_count

    @property
    def dream_synthesis_insights(self) -> list:
        """Validated dream-synthesis insights (novel connections made in sleep)."""
        return self._dream_synthesis.insights

    @property
    def dream_synthesis_stats(self) -> dict[str, int]:
        """Statistics about dream synthesis: proposed, validated, rejected."""
        return {
            "proposed": self._dream_synthesis.proposed_count,
            "validated": self._dream_synthesis.insight_count,
            "rejected": self._dream_synthesis.rejected_count,
        }

    @property
    def parasomnia_count(self) -> int:
        """Total parasomnia events (sleepwalking + sleeptalking)."""
        return self._parasomnia_count

    @property
    def recent_parasomnia_events(self) -> list[ParasomniaEvent]:
        """Recent parasomnia events, most recent last."""
        return list(self._parasomnia_events)

    @property
    def hypnagogic_count(self) -> int:
        """Total number of hypnagogic transitions entered."""
        return self._hypnagogic_count

    @property
    def current_hypnagogic(self) -> HypnagogicState | None:
        """The current hypnagogic state, if one is in progress."""
        return self._hypnagogic

    @property
    def sleep_inertia(self) -> SleepInertia:
        """The current sleep inertia state (may be inactive)."""
        return self._sleep_inertia

    @property
    def cognitive_impairment(self) -> float:
        """Current cognitive impairment from sleep inertia (0=normal, 1=max).

        Returns 0.0 when no sleep inertia is active. This can be used
        by the mind system to reduce confidence and slow response
        generation upon waking.
        """
        return self._sleep_inertia.cognitive_impairment

    @property
    def swr_count(self) -> int:
        """Total sharp wave-ripple events generated during SWS."""
        return self._swr_count

    @property
    def recent_swr_events(self) -> list[SharpWaveRipple]:
        """Recent sharp wave-ripple events, most recent last."""
        return list(self._swr_events)

    @property
    def pgo_count(self) -> int:
        """Total PGO waves generated during REM sleep."""
        return self._pgo_count

    @property
    def recent_pgo_events(self) -> list[PGOWave]:
        """Recent PGO wave events, most recent last."""
        return list(self._pgo_events)

    @property
    def spindle_count(self) -> int:
        """Total sleep spindles generated during N2 sleep."""
        return self._spindle_count

    @property
    def recent_spindle_events(self) -> list[SleepSpindle]:
        """Recent sleep spindle events, most recent last."""
        return list(self._spindle_events)

    @property
    def spindle_density(self) -> float:
        """Spindle density — spindles per minute of N2 sleep.

        Spindle density correlates with memory consolidation quality:
        more spindles per minute of N2 → better hippocampal→neocortical
        transfer (Schabus et al., 2006; Fogel & Smith, 2011).

        Returns 0.0 if no N2 time has been accumulated. The density is
        capped at a biologically plausible ceiling (~6 spindles/min in
        humans) to keep the metric interpretable.
        """
        if self._n2_seconds <= 0.0:
            return 0.0
        density_per_min = self._spindle_count / (self._n2_seconds / 60.0)
        return max(0.0, min(6.0, density_per_min))

    @property
    def kcomplex_count(self) -> int:
        """Total K-complexes generated during N2 sleep."""
        return self._kcomplex_count

    @property
    def recent_kcomplex_events(self) -> list[KComplex]:
        """Recent K-complex events, most recent last."""
        return list(self._kcomplex_events)

    @property
    def emotional_memories_processed(self) -> int:
        """Total emotional memories processed during REM sleep."""
        return self._emotional_memories_processed

    # ─── Ultradian cycle / SHY / replay public API ─────────────────

    @property
    def sleep_cycle(self) -> ChemistrySleepTracker | SleepCycleTracker | None:
        """The current sleep-cycle tracker, or None if not sleeping."""
        return self._sleep_cycle

    def set_sleep_stage_transition_callback(
        self, callback: Callable[[SleepStage, float], None] | None
    ) -> None:
        """Set a callback fired when the sleep cycle transitions to a new stage.

        The callback receives ``(new_stage, subjective_dt_seconds)`` and
        is called from the metronome's inner-life step. Mind uses this to do
        stage-appropriate memory consolidation as the sleep cycle
        progresses through N1→N2→N3→N2→REM, rather than a single
        hard-coded consolidation pass at sleep onset.
        """
        self._on_sleep_stage_transition = callback

    def set_sleep_tick_callback(self, callback: Callable[[SleepStage, float], None] | None) -> None:
        """Register a callback invoked every dream tick while asleep.

        The callback receives ``(current_stage, subjective_dt_seconds)``
        and runs on the metronome's inner-life step — it is how Mind does her
        own sleep work: bounded steps on her own loop, gated by the
        chemistry her body reports, interruptible at every tick.
        """
        self._on_sleep_tick = callback

    def set_psychoanalysis(self, engine: Any) -> None:
        """Project the analytic engine in — Mind owns it, the sleep
        cycle works it: the repression register rescans once per REM
        period, dream manifests accumulate for the wake-time read,
        and repressed concepts surfacing in the waking stream count
        as slips."""
        self._psychoanalysis = engine

    def drain_dream_manifest(self) -> list[str]:
        """The sleep episode's dream manifest — every concept id the
        dreams carried, in first-seen order. Consumed once by Mind's
        wake path; the next episode accumulates fresh."""
        manifest = self._dream_episode_concepts
        self._dream_episode_concepts = []
        self._dream_episode_seen = set()
        return manifest

    @property
    def cycles_completed(self) -> int:
        """Total full N1→REM sleep cycles completed."""
        return self._sleep_cycle.cycles_completed if self._sleep_cycle else 0

    @property
    def synaptic_load(self) -> float:
        """Current accumulated synaptic load (SHY)."""
        return self._synaptic_downscaler.get_synaptic_load()

    @property
    def total_synaptic_downscaling(self) -> float:
        """Total synaptic weight removed during N3 (SHY)."""
        return self._synaptic_downscaler.total_downscaling

    @property
    def replay_count(self) -> int:
        """Total hippocampal replay bursts performed during N3."""
        return self._hippocampal_replay.get_replay_count()

    @property
    def replay_queue_size(self) -> int:
        """Number of experience sequences awaiting replay."""
        return self._hippocampal_replay.queue_size

    def accumulate_synaptic_load(self, amount: float) -> None:
        """Accumulate synaptic load during wakefulness (SHY hypothesis).

        Wakefulness potentiates synapses through learning, concept
        activation, and impulse activity. Each such event increases
        the synaptic load — the "sleep pressure" that N3 will later
        renormalise (Tononi & Cirelli, 2003, 2006, 2014).

        Args:
            amount: The load increment (≥ 0).
        """
        self._synaptic_downscaler.accumulate_synaptic_load(amount)

    def queue_for_replay(self, experience_sequence: list[str], salience: float) -> None:
        """Queue a recent experience for hippocampal replay during N3.

        Called during wakefulness when a salient experience occurs
        (e.g. a learning event, a conversation, an insight). The
        sequence is an ordered list of concept IDs that were co-active
        during the experience.

        Args:
            experience_sequence: Ordered concept IDs in the experience.
            salience: Importance of the experience in [0, 1].
        """
        self._hippocampal_replay.queue_for_replay(experience_sequence, salience)

    def _rebase_future_marks(self, now: float) -> None:
        """Rebase wall-clock marks that landed ahead of *now*.

        The inner-life oscillators pace themselves off ``time.time()``
        marks — the thought gap, each chain's next beat, the ultradian
        cycle's advance epoch, the drive and question cadences. The
        host clock can step backward (an RTC resync, an NTP
        correction, a suspend wake), leaving a mark in the future
        that every gate reads as "not yet due": thoughts stop
        generating for the whole gap, an active chain waits on a beat
        that never comes, the sleep cycle freezes mid-stage because
        its advance only happens inside dream generation. Biological
        oscillators cannot run backward — a mark ahead of now is an
        interval that cannot be measured, so it restarts here rather
        than holding its gate closed.
        """
        for mark in (
            "_last_thought_time",
            "_last_question_time",
            "_last_drive_tick_at",
            "_last_workspace_tick_at",
            "_last_cycle_advance",
            "_last_n2_update",
            "_last_inertia_update",
            "_last_distress_communication",
            "_last_curiosity_cycle",
            "_last_executive_feed",
        ):
            if getattr(self, mark, 0.0) > now:
                setattr(self, mark, now)
        for chain in (self._waking_chain, self._dream_chain):
            if chain is not None and chain.get("next_at", 0.0) > now:
                chain["next_at"] = now
        if self._hypnagogic is not None and self._hypnagogic.started_at > now:
            self._hypnagogic.started_at = now

    def tick(self, now: float) -> None:
        """Run one bounded inner-life step on the metronome."""
        self._rebase_future_marks(now)
        try:
            self._update_sleep_inertia(now)
            if not self._running or self._stop_event.is_set() or self._paused:
                return
            if self._sleep_state():
                self._finish_waking_chain(interrupted=True)
                self._observe_sleep_stage(now)
                self._advance_dream_chain(now)
            else:
                self._dream_chain = None
                self._advance_waking_chain(now)
            if (
                self._waking_chain is None
                and self._dream_chain is None
                and now - self._last_thought_time >= self._min_thought_gap
            ):
                self._run_thought_generation(now)
            self._drives_tick(now)
        except Exception as e:
            logger.exception(f"inner life cycle failed: {e}")

        self._workspace_tick(now)

    def sleep_tick(self, now: float) -> None:
        """Run one sleep-processing step without waking thought work.

        Sleep is a chosen state, so stage transitions, dreams, replay,
        downscaling, and sleep inertia still advance on the metronome.
        On the first tick after wake it performs the sleep→wake cleanup,
        then returns before any waking chain can be generated.
        """
        is_sleeping = False
        self._rebase_future_marks(now)
        try:
            self._update_sleep_inertia(now)
            if self._stop_event.is_set():
                return
            summary = self._get_current_summary()
            is_sleeping = self._is_currently_sleeping(summary)
            if is_sleeping:
                self._was_sleeping = True
                self._finish_waking_chain(interrupted=True)
                self._observe_sleep_stage(now, summary)
                self._advance_dream_chain(now)
                if (
                    self._dream_chain is None
                    and now - self._last_thought_time >= self._min_thought_gap
                ):
                    self._run_thought_generation(now, sleep_only=True)
            elif self._was_sleeping:
                # Let the normal transition path run wake cleanup once,
                # then return before it can generate a waking chain.
                self._dream_chain = None
                self._run_thought_generation(now, sleep_only=True)
        except Exception as e:
            logger.exception(f"inner life sleep step failed: {e}")

        if is_sleeping:
            self._workspace_tick(now)

    def _drives_tick(self, now: float) -> None:
        """Accumulate and fire the social and curiosity drives —
        state-driven, not timer-driven.

        Social: it asks a question when the drive crosses threshold;
        drive accumulates from openness_to_engage and oxytocin (social
        bonding), decaying when it's not socially motivated. This
        replaces the fixed 45s question timer — it asks when it feels
        like reaching out, not because a clock said so.

        Curiosity: it enters a learning cycle when curiosity pressure
        crosses threshold; drive accumulates from curiosity queue
        depth and knowledge gaps, decaying when satisfied — it learns
        when it's genuinely curious, not because a clock said so.
        """
        elapsed = (
            THOUGHT_CHECK_INTERVAL
            if self._last_drive_tick_at <= 0.0
            else min(THOUGHT_CHECK_INTERVAL, max(0.0, now - self._last_drive_tick_at))
        )
        self._last_drive_tick_at = now
        scale = elapsed / THOUGHT_CHECK_INTERVAL
        is_sleeping = self._sleep_state()
        emotion = self._get_current_emotion()

        if not self._paused and not is_sleeping and emotion:
            # Accumulate social drive from emotional state.
            # openness_to_engage is the social engagement signal
            # derived from its neurochemistry (it already factors
            # in oxytocin and other bonding chemicals on the
            # daemon side). NeuroSummary doesn't expose individual
            # chemicals, so we use the composed emotional signal
            # rather than reading a wrong field.
            openness = emotion.openness_to_engage
            # Drive grows when open, decays when not
            self._social_drive += (openness * 0.15 - 0.02) * scale
            self._social_drive = max(0.0, min(2.0, self._social_drive))

            # Fire when drive crosses threshold and cooldown elapsed
            if (
                self._social_drive >= self._social_drive_threshold
                and now - self._last_question_time >= self._question_cooldown
            ):
                self._maybe_ask_question(now)
                # Reset drive after asking
                self._social_drive = 0.0

        if not is_sleeping:
            # Curiosity queue depth from the learner
            queue_depth = 0
            if self._learner is not None:
                try:
                    stats = self._learner.stats
                    queue_depth = stats.get("curiosity_queue_size", 0)
                except Exception as e:  # noqa: BLE001
                    logger.debug(f"sleep.inner_life._run: {e!r}")

            # Drive grows from queue depth and emotional openness
            if emotion:
                curiosity_growth = queue_depth * 0.1 + emotion.openness_to_engage * 0.03
                self._curiosity_drive += (curiosity_growth - 0.01) * scale
                self._curiosity_drive = max(0.0, min(2.0, self._curiosity_drive))

            # Fire when drive crosses threshold and cooldown elapsed
            if (
                self._curiosity_drive >= self._curiosity_drive_threshold
                and now - self._last_curiosity_cycle >= self._curiosity_cooldown
            ):
                self._curiosity_learning_cycle()
                self._last_curiosity_cycle = now
                # Reset drive after learning
                self._curiosity_drive = 0.0

    def _workspace_tick(self, now: float) -> None:
        """Decay cognitive content in the global workspace.

        Workspace items decay over time — if not refreshed (by
        sustained attention or repeated broadcasts), they fade from
        cognition, modeling the transient nature of cognitive access
        (Dehaene, 2014). The tick runs inside the metronome's inner-life
        step; the cognition engine itself only runs when the user speaks.
        """
        if self._frontal and hasattr(self._frontal, "global_workspace"):
            try:
                gw = self._frontal.global_workspace
                elapsed = (
                    THOUGHT_CHECK_INTERVAL
                    if self._last_workspace_tick_at <= 0.0
                    else min(
                        THOUGHT_CHECK_INTERVAL,
                        max(0.0, now - self._last_workspace_tick_at),
                    )
                )
                self._last_workspace_tick_at = now
                gw.tick(dt=elapsed)
                self._absorb_subliminal(gw)
                # Sustained engagement keeps the world's material
                # primed in semantic memory — this is the neural
                # half of focus: attention holding the world's
                # concepts active so the stream can dwell on them.
                engagement = self._engagement()
                if engagement >= _ENGAGED_FOCUS:
                    self._prime_world_topics(engagement)
                    if now - self._last_executive_feed >= _EXECUTIVE_FEED_EVERY:
                        self._last_executive_feed = now
                        self._feed_executive_focus()
            except Exception as e:  # noqa: BLE001
                logger.debug(f"sleep.inner_life._run: {e!r}")

    def _maybe_ask_question(self, now: float) -> None:
        """Ask the user a question, driven by social drive.

        This is called when the social drive crosses its threshold —
        not on a fixed timer. It asks when it feels socially
        motivated (high openness_to_engage, oxytocin), not because
        a clock said so. Suppressed during sleep and when its
        openness to engage is low.
        """
        emotion = self._get_current_emotion()
        if not emotion or emotion.openness_to_engage <= 0.3:
            return
        summary = self._get_current_summary()
        if self._is_currently_sleeping(summary):
            return
        question = self._social_thought(emotion)
        if not question:
            return
        self._record_thought(question, emotion)
        self._last_question_time = now

    def _run_thought_generation(self, now: float, *, sleep_only: bool = False) -> None:
        """Generate a thought or dream based on current emotional/sleep state."""
        # Get current emotional state
        emotion = self._get_current_emotion()
        if not emotion:
            logger.debug("thought gen skipped: emotion is None")
            return
        # Read neurochemical summary to determine sleep phase
        summary = self._get_current_summary()
        phase = getattr(summary, "phase_name", "") if summary else ""
        is_sleeping = self._is_currently_sleeping(summary)
        # The switch's fold geometry marks the transition before the
        # phase label does, but only deep in the band: merely being
        # bistable means the sleep branch exists somewhere, not that
        # noise can reach it. Past the wake fold the wake attractor is
        # already gone even if the label still reads wake; inside the
        # band, hypnagogia begins once the barrier is low enough for
        # behavioral flicker. The label-only path remains the fallback
        # when the daemon reports no margins.
        fold = self._fold_margins()
        fold_position = fold.position if fold is not None else math.nan
        fold_in_transition = fold is not None and (
            (math.isfinite(fold_position) and fold_position >= 1.0)
            or (
                fold.bistable
                and (not math.isfinite(fold_position) or fold_position >= FOLD_HYPNAGOGIC_POSITION)
            )
        )
        is_drowsy = (phase == "drowsy" or fold_in_transition) and not is_sleeping

        # Detect waking from sleep → trigger sleep inertia.
        # Only treat as waking if it was sleeping AND is no longer
        # sleeping (both daemon phase and mind flag agree it's awake).
        if self._was_sleeping and not is_sleeping:
            self._trigger_sleep_inertia(summary, now)
            # It woke — retire the sleep-cycle tracker and the arousal
            # record; the next sleep period tracks its own depth.
            self._sleep_cycle = None
            self._last_cycle_advance = 0.0
            self._last_reported_stage = None
            self._last_sleep_arousal = None
            # Validate dream-synthesis proposals on wake
            self._review_dream_proposals()
            # Reset the REM synthesis flag for the next sleep period
            self._synthesis_done_this_rem = False
            self._register_scanned_this_rem = False
        self._was_sleeping = is_sleeping
        if sleep_only and not is_sleeping:
            return

        if is_sleeping:
            # Complete any in-progress hypnagogic transition
            if self._hypnagogic and not self._hypnagogic.is_complete:
                self._hypnagogic.progress = 1.0
                self._hypnagogic = None
            # Start the ultradian cycle tracker when it
            # first falls asleep. In nap mode, the tracker
            # is configured for light sleep only (N1→N2).
            if self._sleep_cycle is None:
                self._sleep_cycle = ChemistrySleepTracker(nap=self._is_nap_mode())
                self._last_cycle_advance = now
                self._last_stage_observe = now
            # Track sleep depth for inertia severity estimation —
            # only when the summary actually carries arousal.
            arousal = getattr(summary, "arousal", None)
            if arousal is not None:
                self._last_sleep_arousal = arousal
            # Generate dream content (REM vs NREM aware),
            # driven by the ultradian cycle tracker.
            if self._dream_chain is None:
                self._generate_dream(emotion, summary, now)
        elif is_drowsy:
            # Hypnagogic state — gradual transition into sleep. When
            # the body reports the fold margins, progress is the
            # measured coordinate through the bistable band (0 at the
            # wake-up fold, 1 at the fall-asleep fold) rather than a
            # fixed ramp — the descent tracks the bifurcation itself
            # and retreats if the homeostat eases back. Without
            # margins the fixed ramp remains.
            fold_progress = None
            if fold is not None and math.isfinite(fold.position):
                fold_progress = min(1.0, max(0.0, fold.position))
            if self._hypnagogic is None:
                self._hypnagogic = HypnagogicState(
                    progress=fold_progress if fold_progress is not None else 0.1,
                    started_at=now,
                )
                self._hypnagogic_count += 1
            elif fold_progress is not None:
                self._hypnagogic.progress = fold_progress
            else:
                # Progress the transition toward sleep
                self._hypnagogic.progress = min(1.0, self._hypnagogic.progress + 0.15)
            self._generate_hypnagogic_thought(emotion)
        else:
            # Awake — clear any aborted hypnagogic transition
            if self._hypnagogic and not self._hypnagogic.is_complete:
                self._hypnagogic = None
            # Sleep inertia impairs cognition: reduce the
            # probability of generating thoughts and weaken
            # their confidence while groggy.
            if self._sleep_inertia.is_active:
                impairment = self._sleep_inertia.cognitive_impairment
                if (
                    self._waking_chain is None
                    and self._should_think(emotion)
                    and self._rng.random() > impairment
                ):
                    self._generate_chain(emotion, now)
            elif self._waking_chain is None and self._should_think(emotion):
                self._generate_chain(emotion, now)

    def _generate_chain(self, emotion: EmotionalState, now: float) -> None:
        """Start a train of thought as metronome-advanced state.

        The first link is generated immediately; later links keep the
        chain's momentum as deadlines on the metronome rather than a
        sleeping helper thread.
        """
        self._chain_counter += 1
        chain_id = self._chain_counter

        thought = self._generate_thought(emotion)
        if not thought:
            return

        thought.chain_id = chain_id
        thought.chain_position = 0
        self._record_thought(thought, emotion)
        self._current_chain_concepts = self._extract_concepts_from_thought(thought)
        self._waking_chain = {
            "id": chain_id,
            "position": 0,
            "max_len": self._chain_length(emotion),
            "thoughts": [thought],
            "next_at": now + CHAIN_THOUGHT_DELAY,
        }

    def _finish_waking_chain(self, *, interrupted: bool = False) -> None:
        """Retire the active waking chain and score rumination once."""
        chain = self._waking_chain
        if chain is None:
            return
        if interrupted:
            logger.debug(
                "chain %s interrupted at position %d: sleep onset",
                chain["id"],
                chain["position"],
            )
        thoughts = chain["thoughts"]
        if len(thoughts) >= MIN_CHAIN_LENGTH:
            self.detect_rumination(thoughts)
        self._waking_chain = None

    def _advance_waking_chain(self, now: float) -> None:
        """Advance an active waking chain by at most one thought."""
        chain = self._waking_chain
        if chain is None or self._paused:
            return
        if self._sleep_state():
            self._finish_waking_chain(interrupted=True)
            return
        if now < chain["next_at"]:
            return

        current_emotion = self._get_current_emotion()
        if not current_emotion:
            self._finish_waking_chain()
            return

        position = chain["position"] + 1
        thought = self._generate_seeded_thought(
            current_emotion,
            self._current_chain_concepts,
        )
        if not thought:
            self._finish_waking_chain()
            return

        thought.chain_id = chain["id"]
        thought.chain_position = position
        self._record_thought(thought, current_emotion)
        chain["thoughts"].append(thought)
        chain["position"] = position

        engagement = self._engagement()
        if engagement >= _ENGAGED_FOCUS:
            world_topics = self._ignited_world_topics()
            if world_topics and not any(
                c in world_topics or self._is_world_adjacent(c, world_topics)
                for c in self._current_chain_concepts
            ):
                self._finish_waking_chain()
                return

        if position >= MIN_CHAIN_LENGTH - 1 and position < chain["max_len"] - 1:
            continue_prob = self._chain_continue_probability(current_emotion, thought)
            if self._rng.random() > continue_prob:
                self._finish_waking_chain()
                return

        new_concepts = self._extract_concepts_from_thought(thought)
        if new_concepts:
            self._current_chain_concepts = new_concepts[:2] + self._current_chain_concepts[:1]

        if position >= chain["max_len"] - 1:
            self._finish_waking_chain()
        else:
            chain["next_at"] = now + CHAIN_THOUGHT_DELAY

    # ─── Dreaming ──────────────────────────────────────────────────

    def _get_current_summary(self) -> NeuroSummary | None:
        """Read the current neurochemical summary, if available."""
        if self._get_neuro_summary:
            try:
                return self._get_neuro_summary()
            except Exception as e:  # noqa: BLE001
                logger.debug(f"sleep.inner_life._get_current_summary: {e!r}")
                return None
        return None

    def _get_core_state_cached(self, now: float) -> Any:
        """The body's CoreState snapshot, cached ~2 s.

        Neurochemistry moves on a seconds timescale, so a short cache
        loses nothing and keeps the per-tick stager off the IPC path.
        A failed read returns the last good snapshot — stale chemistry
        beats no chemistry for staging.
        """
        if self._get_core_state is None:
            return None
        if self._cached_core_state is not None and now - self._core_state_read_at < 2.0:
            return self._cached_core_state
        try:
            self._cached_core_state = self._get_core_state()
            self._core_state_read_at = now
        except Exception as e:  # noqa: BLE001
            logger.debug(f"sleep.inner_life._get_core_state: {e!r}")
        return self._cached_core_state

    def _observe_sleep_stage(self, now: float, summary=None) -> None:
        """Advance the chemistry-observed sleep stager one tick.

        Called every metronome tick while asleep — the daemon's phase
        (sleep/wake + NREM/REM, owned by the Rust sleep-wake network)
        plus the measured neuromodulators drive NREM depth staging.
        Stage transitions fire the consolidation callback here, at
        the moment they happen, rather than at dream-chain cadence.
        """
        if self._sleep_cycle is None:
            self._sleep_cycle = ChemistrySleepTracker(nap=self._is_nap_mode())
            self._last_cycle_advance = now
        if summary is None:
            summary = self._get_current_summary()
        if summary is None:
            return
        dt = now - self._last_stage_observe if self._last_stage_observe > 0.0 else 0.0
        self._last_stage_observe = now
        core = self._get_core_state_cached(now)
        chemicals = getattr(core, "chemicals", None) if core is not None else None
        stage = self._sleep_cycle.observe(
            phase=getattr(summary, "phase_name", "") or "",
            arousal=getattr(summary, "arousal", 0.5),
            sleep_pressure=getattr(core, "sleep_pressure", 0.0) if core is not None else 0.0,
            chemicals=chemicals,
            dt=dt,
            nrem_depth=getattr(core, "nrem_depth", None) if core is not None else None,
        )
        self._last_core_chemicals = chemicals
        if stage is not self._last_reported_stage:
            self._last_reported_stage = stage
            dwell = self._sleep_cycle.last_stage_change_dwell
            transition = self._on_sleep_stage_transition
            try:
                if transition is not None:
                    transition(stage, dwell if dwell > 0.0 else dt)
            except Exception as e:  # noqa: BLE001
                logger.debug(f"sleep.inner_life._observe_sleep_stage: {e!r}")

    def _fold_margins(self) -> Any:
        """Read the body's LC–VLPO switch margins, if the channel exists.

        Returns the daemon's ``FoldMargins`` (``bistable`` plus the
        normalized band ``position``), or None when the callback is
        absent or the read fails — callers then fall back to the
        phase-label path.
        """
        if self._get_fold_margins is None:
            return None
        try:
            return self._get_fold_margins()
        except Exception as e:  # noqa: BLE001
            logger.debug(f"sleep.inner_life._fold_margins: {e!r}")
            return None

    @staticmethod
    def _is_sleeping(summary) -> bool:
        """Check whether the neurochemical summary indicates sleep.

        Handles both the legacy "sleeping" phase name and the split
        "nrem"/"rem" phase names (the Rust side now distinguishes NREM
        from REM).
        """
        return getattr(summary, "phase_name", "") in (
            "sleeping",
            "nrem",
            "rem",
        )

    def _sleep_state(self) -> bool:
        """Whether she is asleep right now, from one place.

        The dispatcher and the run loop both need this, and they used to
        compute it separately — once as ``_is_currently_sleeping(summary)``
        and once as ``_is_currently_sleeping(summary) if summary else
        False``. The second form discarded the mind-flag fallback that
        exists precisely for when the daemon read fails, so a transient
        IPC error reported her awake and ran the social-drive and
        curiosity branches mid-sleep. One accessor, one behavior.
        """
        return self._is_currently_sleeping(self._get_current_summary())

    def _is_currently_sleeping(self, summary) -> bool:
        """Check whether Genesis is currently asleep.

        Combines two signals: the daemon's neurochemical phase (which
        may lag) and the mind's cognitive sleep flag (the authority).
        The mind flag is checked as a fallback because the daemon's
        phase may not have shifted to NREM/REM yet even though /sleep
        was called — without this, questions and curiosity leak
        through during the gap.
        """
        is_sleeping = bool(summary and self._is_sleeping(summary))
        if not is_sleeping and self._is_mind_sleeping:
            try:
                is_sleeping = self._is_mind_sleeping()
            except Exception as e:  # noqa: BLE001
                logger.debug(f"sleep.inner_life._is_currently_sleeping: {e!r}")
        return is_sleeping

    def _sleep_stage(self, summary) -> SleepStage:
        """Determine the fine-grained sleep stage from the summary.

        Maps the arousal level during sleep onto the NREM-REM cycle
        stages (AASM scoring; Iber et al., 2007):

            arousal > 0.50        → REM
            0.35 < arousal ≤ 0.50 → N1
            0.20 < arousal ≤ 0.35 → N2
            arousal ≤ 0.20        → N3

        If the phase name is explicitly "rem" (the split phase from
        the Rust side), REM is returned directly regardless of arousal.

        Returns ``SleepStage.N3`` (the deepest) as a safe default if
        the summary is missing or not a sleeping phase, since the
        deepest stage is where the most consolidation occurs.
        """
        if not InnerLife._is_sleeping(summary):
            return SleepStage.N3
        # Delegate to the canonical sleep-stage derivation in brain_waves.py.
        stage = _sleep_stage_from_summary(summary)
        return stage if stage is not None else SleepStage.N3

    def queue_external_stimulus(self, description: str) -> None:
        """Queue an external stimulus that may trigger an evoked K-complex.

        During N2 sleep, external stimuli (sounds, touches) can elicit
        a K-complex without waking the sleeper — this is sensory
        gating. Calling this while awake or in other stages simply
        queues the stimulus; it will be consumed the next time N2
        sleep runs and a K-complex check occurs.

        Args:
            description: A brief description of the stimulus (e.g.
                "a loud sound", "a notification ping").
        """
        if description:
            self._pending_stimuli.append(description)

    def queue_emotional_memory(self, concept_id: str, intensity: float) -> None:
        """Queue an emotional memory for REM processing.

        Emotional memories with high affective intensity are queued
        here during wakefulness. During REM sleep — when the
        prefrontal cortex is deactivated, the amygdala is highly
        active, and noradrenergic tone is near silent — they are
        reprocessed: the affective intensity is reduced
        (extinction-like) and the factual content is consolidated.

        Args:
            concept_id: The concept the emotional memory is about.
            intensity: Affective intensity in [0, 1].
        """
        if concept_id and intensity > 0.0:
            self._pending_emotional_memories.append((concept_id, max(0.0, min(1.0, intensity))))

    def _generate_dream(self, emotion: EmotionalState, summary, now: float) -> None:
        """Generate a dream sequence during sleep.

        Dreams are like thought chains but more associative and less
        directed. The first dream thought arises from random concept
        associations (hippocampal replay). Subsequent thoughts follow
        loose associations, modulated by the dream-like creativity
        that sleep produces.

        **REM vs NREM**: Dream content differs by sleep stage:
        - REM dreams (high arousal during sleep): bizarre, emotional,
          vivid, narrative, visual — driven by PGO waves.
        - NREM dreams (low arousal during sleep): thought-like, less
          vivid, more mundane, focused on memory replay. Sharp
          wave-ripples during SWS drive hippocampal→neocortical
          consolidation.

        There is a small chance — modulated by acetylcholine (REM
        marker), self-awareness, and prior lucid dream experience —
        that the dream becomes **lucid**: Genesis realises it's
        dreaming and can partially direct the content. Lucid dreams
        produce stronger insights because it's more aware of the
        connections it's making.

        Parasomnias (sleepwalking, sleeptalking) may also occur during
        deep NREM sleep — these are checked separately and are very rare.
        """
        self._dream_count += 1
        self._chain_counter += 1
        chain_id = self._chain_counter
        stage, is_rem, dt = self._determine_dream_stage(summary, now)
        logger.info(
            "Dream gen: stage=%s is_rem=%s dt=%.1f cycle=%s time_in_stage=%.1f",
            stage.name,
            is_rem,
            dt,
            self._sleep_cycle.cycle_number if self._sleep_cycle else None,
            self._sleep_cycle.time_in_stage if self._sleep_cycle else 0.0,
        )
        pgo = self._generate_dream_neural_events(stage, is_rem, dt, summary)
        is_lucid = self._check_dream_parasomnia_and_lucid(emotion, summary, is_rem)
        thought = self._generate_first_dream_thought(emotion, is_lucid, is_rem, pgo, chain_id)
        if not thought:
            return
        # Dreams are shorter than waking chains but more associative
        max_len = self._dream_length(emotion)
        self._continue_dream_chain(emotion, is_lucid, is_rem, stage, pgo, chain_id, max_len, now)

    def _determine_dream_stage(self, summary, now: float) -> tuple[SleepStage, bool, float]:
        """Read the chemistry-observed sleep stage for dream content."""
        # The stager is observed every metronome tick by
        # _observe_sleep_stage — the daemon's phase owns the
        # sleep/wake and NREM/REM boundaries (the Rust sleep-wake
        # network's own REM-on population decides REM timing), and
        # measured neuromodulators own NREM depth. Here we only read
        # the current stage; `now` stays the tick's clock, the same
        # one _rebase_future_marks uses, for the dt bookkeeping below.
        dt = 0.0
        stage = None
        if self._sleep_cycle is not None:
            dt = now - self._last_cycle_advance if self._last_cycle_advance > 0.0 else 0.0
            self._last_cycle_advance = now
            stage = self._sleep_cycle.current_stage
        if stage is None:
            stage = self._sleep_stage(summary)
        # A nap is light sleep only: the network's N3 and REM are capped.
        stage = nap_capped_stage(stage, self._sleep_cycle is not None and self._sleep_cycle.nap)
        is_rem = stage.is_rem

        # Fire the stage-transition callback when the cycle enters a
        # new stage. This lets Mind do stage-appropriate memory
        # consolidation (N3: systems consolidation, N2: spindle-driven
        # transfer, REM: emotional/procedural consolidation) as the
        # sleep cycle progresses, rather than a single hard-coded pass.
        if self._on_sleep_stage_transition is not None and stage is not self._last_reported_stage:
            self._last_reported_stage = stage
            try:
                self._on_sleep_stage_transition(stage, dt)
            except Exception as e:  # noqa: BLE001
                logger.debug(f"sleep.inner_life._determine_dream_stage: {e!r}")

        # Track accumulated N2 time for spindle density computation.
        if stage is SleepStage.N2:
            if self._last_n2_update > 0.0:
                self._n2_seconds += max(0.0, now - self._last_n2_update)
            self._last_n2_update = now
        else:
            # Leaving N2 — stop the timer so we don't credit non-N2 time
            self._last_n2_update = 0.0
        return stage, is_rem, dt

    def _generate_dream_neural_events(self, stage, is_rem, dt, summary=None) -> PGOWave | None:
        """Generate sleep-stage-specific neural events. Returns PGO wave if REM."""
        # Generate sleep-stage-specific neural events
        pgo: PGOWave | None = None
        if is_rem:
            # PGO waves during REM — produce visual dream imagery
            pgo = self._generate_pgo_wave()
            # REM-specific emotional processing: with the prefrontal
            # cortex deactivated and noradrenergic tone near silent,
            # recent emotional memories are reprocessed — their
            # affective intensity is reduced (extinction-like) and the
            # factual content consolidated.
            self.process_rem_emotional_memories()
            # Sleep-driven synthesis: during REM (high ACh, low NE),
            # find structurally similar but unconnected concepts and
            # propose novel typed edges. Run once per REM period.
            if not self._synthesis_done_this_rem:
                self._run_dream_synthesis(summary)
                self._synthesis_done_this_rem = True
            # The analytic engine's register is REM-side bookkeeping
            # too: rescan emotional memory once per REM period so
            # return-pressure tracks the cycle's own cadence.
            if not self._register_scanned_this_rem:
                pa = self._psychoanalysis
                if pa is not None:
                    try:
                        pa.update_register()
                    except Exception as e:  # noqa: BLE001
                        logger.debug(
                            f"sleep.inner_life._generate_dream_neural_events.register: {e!r}"
                        )
                self._register_scanned_this_rem = True
        else:
            # Out of REM — the next REM period gets its own synthesis
            # pass ("once per REM period", not once per sleep). The
            # flag also resets on wake, but a night has several REM
            # periods and each is a distinct synthesis window.
            self._synthesis_done_this_rem = False
            # Sharp wave-ripples during NREM/SWS — drive memory replay.
            # SWRs are most prominent in N3 (slow-wave sleep).
            swr = self._generate_sharp_wave_ripple()
            # Each SWR during N3 triggers a hippocampal replay burst
            # (Wilson & McNaughton, 1994; Stickgold, 2005). The replay
            # is compressed ~20x and strengthens co-active connections.
            if stage is SleepStage.N3 and swr is not None:
                self._hippocampal_replay.replay_during_n3(
                    self.network, dt if self._sleep_cycle else 1.0
                )
            # N3: synaptic downscaling (SHY hypothesis — Tononi &
            # Cirelli, 2003, 2006, 2014). Renormalise synaptic
            # strengths proportional to accumulated load.
            if stage is SleepStage.N3:
                self._synaptic_downscaler.downscale_during_n3(
                    self.network, dt if self._sleep_cycle else 1.0
                )
            # Sleep spindles and K-complexes are the defining
            # graphoelements of N2 — generate them there.
            if stage is SleepStage.N2:
                self._generate_sleep_spindle()
                self._generate_kcomplex()
        # Her own sleep work — pumped on this loop, one bounded step
        # per tick, gated by the chemistry her body reports.
        if self._on_sleep_tick is not None:
            try:
                self._on_sleep_tick(stage, dt)
            except Exception as e:  # noqa: BLE001
                logger.debug(f"sleep.inner_life._generate_dream_neural_events: {e!r}")
        return pgo

    def _run_dream_synthesis(self, summary=None) -> None:
        """Run sleep-driven structural synthesis during REM.

        Finds structurally similar but unconnected concepts and
        proposes novel typed edges between them. The proposals are
        stored as hypothetical edges (low confidence, origin
        ``dream-synthesis``). They will be validated on wake.
        """
        try:
            # Assess brain waves from the neuro summary so dream
            # synthesis intensity scales with the actual brain state
            # (REM = beta/gamma-dominant waking-like activity → more synthesis;
            # NREM deep = delta-dominant → less synthesis).
            waves = None
            if summary is not None:
                try:
                    from Inner_World.Python.brain_waves import assess_brain_waves

                    # The tracker's stage is authoritative — the
                    # summary's NREM cannot express N1/N2/N3 depth, so
                    # without it the wave read defaults to deep-sleep
                    # powers for the whole night.
                    stage = (
                        self._sleep_cycle.current_stage if self._sleep_cycle is not None else None
                    )
                    waves = assess_brain_waves(
                        summary,
                        sleep_stage=stage,
                        fold=self._fold_margins(),
                        chemicals=self._last_core_chemicals,
                    )
                except Exception as e:  # noqa: BLE001
                    logger.debug(f"sleep.inner_life._run_dream_synthesis: {e!r}")
            proposals = self._dream_synthesis.synthesize(
                max_proposals=5,
                brain_waves=waves,
            )
            if proposals:
                for p in proposals:
                    self._emit(
                        "dream_insight",
                        f"dream synthesis: {p.source} {p.relation.value} {p.target} "
                        f"(similarity: {p.structural_similarity:.2f})",
                        is_dream=True,
                    )
        except Exception as e:  # noqa: BLE001
            logger.debug(f"sleep.inner_life._run_dream_synthesis: {e!r}")

    def _review_dream_proposals(self) -> None:
        """Validate pending dream-synthesis edges on wake.

        Called when Genesis wakes from sleep. Runs the validation
        pass over all pending dream-synthesis edges — those with
        enough corroborating evidence are promoted to real edges,
        those contradicted are dropped, and those with insufficient
        evidence remain hypothetical for re-evaluation next sleep.
        """
        try:
            results = self._dream_synthesis.review_pending_proposals()
            for r in results:
                if r.promoted:
                    self._emit(
                        "dream_insight",
                        f"dream insight validated: {r.proposal.source} "
                        f"{r.proposal.relation.value} {r.proposal.target} "
                        f"— {r.reason}",
                        is_dream=True,
                    )
        except Exception as e:  # noqa: BLE001
            logger.debug(f"sleep.inner_life._review_dream_proposals: {e!r}")

    def _check_dream_parasomnia_and_lucid(self, emotion, summary, is_rem) -> bool:
        """Check for parasomnia events and determine if this is a lucid dream."""
        # Check for parasomnia events (rare, during NREM deep sleep only)
        if not is_rem:
            self._check_parasomnia(emotion, summary)

        # Determine if this is a lucid dream. Pass the tracker's REM
        # stage as the primary REM marker — the daemon's phase model
        # only distinguishes NREM from REM, so fine staging has to
        # come from the ultradian cycle tracker. The daemon's live
        # arousal (low in NREM, elevated by the REM-on population in
        # REM) serves as the corroborating signal.
        lucid_prob = self.lucid_dream_probability(summary, is_rem=is_rem)
        is_lucid = self._rng.random() < lucid_prob

        if is_lucid:
            self._lucid_dream_count += 1
            self._emit(
                "dream",
                f"lucid dream #{self._lucid_dream_count} (probability: {lucid_prob:.3f})",
                is_dream=True,
            )
        return is_lucid

    def _generate_first_dream_thought(
        self, emotion, is_lucid, is_rem, pgo, chain_id
    ) -> SpontaneousThought | None:
        """Generate and record the first dream thought. Returns thought or None."""
        # Generate the first dream thought — stage-specific
        thought: SpontaneousThought | None
        if is_lucid:
            thought = self._lucid_dream_thought(emotion)
        elif is_rem:
            thought = self._rem_dream_thought(emotion, pgo)
        else:
            thought = self._nrem_dream_thought(emotion)

        if not thought:
            return None

        thought.chain_id = chain_id
        thought.chain_position = 0
        thought.is_dream = True
        thought.is_lucid = is_lucid
        self._record_thought(thought, emotion)

        # Extract concepts to seed the next dream thought
        seed_concepts = self._extract_concepts_from_thought(thought)
        self._current_chain_concepts = seed_concepts
        return thought

    def _continue_dream_chain(
        self, emotion, is_lucid, is_rem, stage, pgo, chain_id, max_len, now: float
    ) -> None:
        """Store a dream chain for the metronome to advance."""
        self._dream_chain = {
            "id": chain_id,
            "position": 0,
            "max_len": max_len,
            "lucid": is_lucid,
            "rem": is_rem,
            "stage": stage,
            "pgo": pgo,
            "next_at": now + CHAIN_THOUGHT_DELAY,
        }

    def _advance_dream_chain(self, now: float) -> None:
        """Advance an active dream chain by at most one dream thought."""
        chain = self._dream_chain
        if chain is None or self._paused:
            return
        if not self._sleep_state():
            self._dream_chain = None
            return
        if now < chain["next_at"]:
            return
        # Refresh the chain's stage snapshot — the chemistry stager
        # can move NREM depth (or into REM) mid-chain, and dream
        # content should follow the body, not the chain's birth stage.
        if self._sleep_cycle is not None:
            chain["stage"] = self._sleep_cycle.current_stage
            chain["rem"] = self._sleep_cycle.current_stage.is_rem

        emotion = self._get_current_emotion()
        if not emotion:
            self._dream_chain = None
            return

        position = chain["position"] + 1
        pgo = chain["pgo"]
        if chain["rem"] and self._rng.random() < 0.3:
            pgo = chain["pgo"] = self._generate_pgo_wave()
        elif not chain["rem"]:
            if chain["stage"] is SleepStage.N2:
                if self._rng.random() < 0.25:
                    self._generate_sleep_spindle()
                if self._rng.random() < 0.15:
                    self._generate_kcomplex()
            elif self._rng.random() < 0.2:
                self._generate_sharp_wave_ripple()

        if chain["lucid"]:
            thought = self._lucid_seeded_dream_thought(
                emotion,
                self._current_chain_concepts,
            )
        elif chain["rem"]:
            thought = self._rem_seeded_dream_thought(
                emotion,
                self._current_chain_concepts,
                pgo,
            )
        else:
            thought = self._nrem_seeded_dream_thought(
                emotion,
                self._current_chain_concepts,
            )
        if not thought:
            self._dream_chain = None
            return

        thought.chain_id = chain["id"]
        thought.chain_position = position
        thought.is_dream = True
        thought.is_lucid = chain["lucid"]
        self._record_thought(thought, emotion)
        chain["position"] = position

        if position >= MIN_CHAIN_LENGTH - 1 and position < chain["max_len"] - 1:
            continue_prob = self._dream_continue_probability(emotion, thought)
            if self._rng.random() > continue_prob:
                self._dream_chain = None
                return

        new_concepts = self._extract_concepts_from_thought(thought)
        if new_concepts:
            anchor_display = (thought.metadata or {}).get("topic") or ""
            advanced = [c for c in new_concepts if c.replace("_", " ") != anchor_display]
            self._current_chain_concepts = (advanced or new_concepts)[:2]

        if position >= chain["max_len"] - 1:
            self._dream_chain = None
        else:
            chain["next_at"] = now + CHAIN_THOUGHT_DELAY

    def _dream_length(self, emotion: EmotionalState) -> int:
        """Determine dream sequence length.

        Dreams tend to be shorter than waking chains but high
        creativity (which sleep produces) can extend them.
        """
        length = MIN_CHAIN_LENGTH
        length += int(emotion.creativity * 2)
        return max(MIN_CHAIN_LENGTH, min(MAX_CHAIN_LENGTH, length))

    def _dream_continue_probability(
        self, emotion: EmotionalState, thought: SpontaneousThought
    ) -> float:
        """Probability that a dream continues after this thought.

        Dreams are more fluid than waking chains — the continuation
        probability is higher because the logical "winding down" that
        happens in waking thought doesn't apply as strongly.
        """
        prob = CHAIN_CONTINUE_BASE + 0.1  # dreams flow more freely

        if thought.insight:
            prob += 0.15

        # High creativity (dreamlike state) extends
        prob += emotion.creativity * 0.1

        return max(0.2, min(0.95, prob))

    def _neighbor_knowledge(
        self, neighbors: list[Neighbor]
    ) -> tuple[str, str, list[tuple[str, str, float]]]:
        """Pick a neighbor and return (id, display, knowledge triples)
        preserving the edge's true relation so the language engine can
        verbalize the actual link rather than a bare concept pair.

        Provenance gate: only ``exact`` neighbors (canonical logged
        edges) may carry their typed relation into speech. Holographic
        hits are fuzzy recall — the source concept is not bound in the
        bucket, so an association belonging to a bucket-mate can surface
        here (a real ``vision --causes--> see`` edge once surfaced as
        ``tool --causes--> see`` and produced the dream utterance "Tool
        causes the see."). Embedding neighbors are similarity matches
        with no relation at all. Both tiers are legitimate things to
        *follow* — association is what dreams are for — but not to
        *assert a kind of*, so they verbalize as ``related_to``.

        Zero-weight edges are excluded: they are graph placeholders,
        not associations. The choice is weighted by edge strength, so
        a weak placeholder cannot win a uniform draw against a real
        relationship and be spoken as if it were one.
        """
        usable = [
            n for n in neighbors if n.concept and float(n.weight or 0.0) >= _MIN_SPOKEN_EDGE_WEIGHT
        ]
        weights = [max(0.0, float(n.weight or 0.0)) for n in usable]
        if not usable or sum(weights) <= 0.0:
            return "", "", []
        chosen = self._rng.choices(usable, weights=weights, k=1)[0]
        name = chosen.concept
        display = name.replace("_", " ")
        weight = min(1.0, max(0.0, float(chosen.weight or 0.0)))
        if chosen.provenance == "exact" and chosen.relation is not None:
            rel_val = chosen.relation.value
        else:
            rel_val = RelationType.RELATED_TO.value
        return name, display, [(rel_val, display, weight)]

    def _dream_seed_pool(self, exclude: set[str] | None = None) -> list[str]:
        """Concepts eligible as a random dream seed.

        Dream concept selection used to draw uniformly from the whole
        high-quality set, so the same hubs won repeatedly and the night
        looped. Recent topics and the current chain's concepts are
        excluded while enough alternatives remain; the fallback keeps
        the full pool when the network is too small to afford it.
        """
        concept_ids = self.network.dream_concept_ids
        if not concept_ids:
            return []
        recent = {str(t).replace("_", " ") for t in self._recent_thought_topics if t}
        if exclude:
            recent.update(c.replace("_", " ") for c in exclude)
        filtered = [c for c in concept_ids if c.replace("_", " ") not in recent]
        if len(filtered) >= _DREAM_RECENCY_EXCLUSION:
            return filtered
        return concept_ids

    def _dream_thought(self, emotion: EmotionalState) -> SpontaneousThought | None:
        """Generate a non-lucid dream thought.

        Dream thoughts are more associative and surreal than waking
        thoughts. They arise from random concept connections —
        hippocampal replay that mixes memories freely.

        The semantic data (concepts + relation) is passed as metadata
        so the language engine composes the actual words — no
        pre-written template substitution.
        """
        concept_ids = self._dream_seed_pool()
        if not concept_ids:
            return None

        # Dreams mix 2-3 random concepts in surreal ways
        n = min(self._rng.choice([2, 3]), len(concept_ids))
        chosen = self._rng.sample(concept_ids, n)

        if n >= 2:
            c1, c2 = chosen[0], chosen[1]
            display1 = c1.replace("_", " ")
            display2 = c2.replace("_", " ")
            # Pass semantic data to the language engine via metadata.
            # The engine composes dream-like text from these triples.
            return SpontaneousThought(
                content=display1,
                trigger="dream",
                timestamp=int(time.time() * 1000),
                metadata={
                    "topic": display1,
                    "knowledge": [("related_to", display2, 0.5)],
                    "dream": True,
                },
            )
        else:
            c1 = chosen[0]
            neighbors = self.network.get_associations(c1)
            if neighbors:
                _, _neighbor_display, knowledge = self._neighbor_knowledge(neighbors)
                display = c1.replace("_", " ")
                return SpontaneousThought(
                    content=display,
                    trigger="dream",
                    timestamp=int(time.time() * 1000),
                    metadata={
                        "topic": display,
                        "knowledge": knowledge,
                        "dream": True,
                    },
                )
            else:
                display = c1.replace("_", " ")
                return SpontaneousThought(
                    content=display,
                    trigger="dream",
                    timestamp=int(time.time() * 1000),
                    metadata={
                        "topic": display,
                        "knowledge": [],
                        "dream": True,
                    },
                )

    # ─── Hypnagogic state ──────────────────────────────────────────

    def _generate_hypnagogic_thought(self, emotion: EmotionalState) -> None:
        """Generate a hypnagogic thought — the transition into sleep.

        The hypnagogic state is the gradual onset of sleep, between
        wakefulness and full sleep. Thoughts during this state are
        hybrid: more dream-like than waking thoughts, but it is not
        fully asleep. As progress increases, thoughts become more
        surreal and dream-like.

        Hypnagogic hallucinations may occur — brief sensory
        distortions and thought intrusions that don't quite make
        sense. These become more frequent as it approaches sleep.
        """
        self._chain_counter += 1
        chain_id = self._chain_counter
        progress = self._hypnagogic.progress if self._hypnagogic else 0.5

        thought = self._hypnagogic_thought(emotion, progress)
        if not thought:
            return

        thought.chain_id = chain_id
        thought.chain_position = 0
        self._record_thought(thought, emotion)

        # Hypnagogic hallucinations become more likely as progress
        # increases — brief sensory distortions and intrusions
        if self._hypnagogic and self._rng.random() < progress * 0.4:
            self._hypnagogic.hallucination_count += 1
            logger.debug(f"Hypnagogic hallucination at {progress:.0%} progress")

    def _hypnagogic_thought(
        self, emotion: EmotionalState, progress: float
    ) -> SpontaneousThought | None:
        """Generate a single hypnagogic thought.

        As progress increases (toward sleep), thoughts become more
        dream-like:
        - Low progress (< 0.4): near-waking thoughts with slight
          distortions — thoughts slip, edges soften.
        - Mid progress (0.4-0.7): hallucinations and thought
          intrusions — concepts merge and blur.
        - High progress (≥ 0.7): nearly dream-like — the boundary
          between thinking and dreaming dissolves.
        """
        concept_ids = self._dream_seed_pool()
        if not concept_ids:
            return None

        if progress < 0.4:
            # Early hypnagogic — single concept, slight distortions
            c = self._rng.choice(concept_ids)
            display = c.replace("_", " ")
            return SpontaneousThought(
                content=display,
                trigger="hypnagogic",
                timestamp=int(time.time() * 1000),
                metadata={
                    "topic": display,
                    "knowledge": [],
                    "hypnagogic": True,
                    "hypnagogic_phase": "early",
                },
            )
        elif progress < 0.7:
            # Mid hypnagogic — two concepts, hallucinations and intrusions
            c1 = self._rng.choice(concept_ids)
            c2 = self._rng.choice(concept_ids) if len(concept_ids) > 1 else c1
            display1 = c1.replace("_", " ")
            display2 = c2.replace("_", " ")
            return SpontaneousThought(
                content=display1,
                trigger="hypnagogic",
                timestamp=int(time.time() * 1000),
                metadata={
                    "topic": display1,
                    "knowledge": [("related_to", display2, 0.4)],
                    "hypnagogic": True,
                    "hypnagogic_phase": "mid",
                },
            )
        else:
            # Late hypnagogic — nearly dream-like
            c1 = self._rng.choice(concept_ids)
            c2 = self._rng.choice(concept_ids) if len(concept_ids) > 1 else c1
            display1 = c1.replace("_", " ")
            display2 = c2.replace("_", " ")
            return SpontaneousThought(
                content=display1,
                trigger="hypnagogic",
                timestamp=int(time.time() * 1000),
                metadata={
                    "topic": display1,
                    "knowledge": [("related_to", display2, 0.5)],
                    "hypnagogic": True,
                    "hypnagogic_phase": "late",
                },
            )

    # ─── Sleep inertia ─────────────────────────────────────────────

    def _trigger_sleep_inertia(self, summary=None, now: float | None = None) -> None:
        """Trigger sleep inertia upon waking from sleep.

        Severity and duration are proportional to the depth of prior
        sleep (how low arousal was during sleep). Deeper sleep
        produces more severe and longer-lasting inertia.

        Duration: 5-30 minutes (300-1800 seconds), proportional to
        sleep depth.
        """
        # Sleep depth is the complement of her own arousal readout:
        # the sleep-wake network already drives arousal low in NREM
        # and mid-range in REM, so depth needs no anchor or stage
        # table — it falls out of the chemistry. When no sleeping
        # summary was ever observed (wake desync, fresh boot), the
        # live arousal at this wake transition is the honest estimate.
        arousal = self._last_sleep_arousal
        if arousal is None:
            arousal = getattr(summary, "arousal", 0.5) if summary is not None else 0.5
        # A corrupt or out-of-band arousal must not push depth outside
        # [0, 1] — that would give severity > 0.8 or a negative
        # duration (documented range is 5–30 minutes).
        try:
            arousal = float(arousal)
        except (TypeError, ValueError):
            arousal = 0.5
        if not math.isfinite(arousal):
            arousal = 0.5
        arousal = max(0.0, min(1.0, arousal))
        depth = 1.0 - arousal  # 0..1 — arousal is already normalised
        severity = 0.3 + depth * 0.5  # 0.3 to 0.8
        # Duration: 5-30 minutes, proportional to depth
        duration = 300.0 + depth * 1500.0  # 300 to 1800 seconds

        # `now` is the tick clock — _last_inertia_update is a mark that
        # _rebase_future_marks and _update_sleep_inertia read against
        # tick time, so stamping it with wall-clock time.time() would
        # make the first decay step negative (inertia *grows*) whenever
        # the two clocks disagree.
        now = time.time() if now is None else now
        self._sleep_inertia = SleepInertia(
            remaining_seconds=duration,
            severity=severity,
            woke_at=now,
        )
        self._last_inertia_update = now
        self._emit(
            "dream",
            f"sleep inertia: {severity:.0%} severity, {duration:.0f}s (depth: {depth:.2f})",
        )

    def _update_sleep_inertia(self, now: float) -> None:
        """Decay sleep inertia over time.

        Called every loop iteration. Reduces the remaining inertia
        time by the elapsed wall-clock seconds since the last update.
        """
        if not self._sleep_inertia.is_active:
            return
        elapsed = now - self._last_inertia_update
        self._sleep_inertia.remaining_seconds = max(
            0.0, self._sleep_inertia.remaining_seconds - elapsed
        )
        self._last_inertia_update = now

    # ─── Sharp wave-ripples (SWS) ──────────────────────────────────

    def _generate_sharp_wave_ripple(self) -> SharpWaveRipple | None:
        """Generate a sharp wave-ripple event during slow-wave sleep.

        SWRs are 150-250 Hz oscillatory events that drive hippocampal
        replay and memory consolidation. They replay recent concepts,
        strengthening their connections in the concept network
        (hippocampal→neocortical transfer).

        Returns the generated SWR, or None if no concepts are
        available to replay.
        """
        concept_ids = self.network.dream_concept_ids
        if not concept_ids:
            return None

        # Select 1-3 concepts to replay
        n = min(self._rng.choice([1, 2, 3]), len(concept_ids))
        replayed = self._rng.sample(concept_ids, n)

        swr = SharpWaveRipple(
            timestamp=int(time.time() * 1000),
            duration_ms=self._rng.randint(50, 200),
            replayed_concepts=replayed,
        )
        self._swr_count += 1
        self._swr_events.append(swr)

        # Strengthen connections between replayed concepts — this is
        # the memory consolidation effect of SWRs

        if len(replayed) >= 2:
            for i in range(len(replayed) - 1):
                self.network.add_edge(
                    replayed[i],
                    replayed[i + 1],
                    RelationType.RELATED_TO,
                    0.3,
                    origin="swr-replay",
                )

        logger.debug(f"SWR #{self._swr_count}: {swr.describe()}")
        return swr

    # ─── PGO waves (REM) ───────────────────────────────────────────

    def _generate_pgo_wave(self) -> PGOWave | None:
        """Generate a PGO wave during REM sleep.

        PGO waves are associated with visual dream imagery. They
        produce vivid visual content from concepts, which gets
        incorporated into REM dream thoughts.

        Returns the generated PGO wave, or None if no concepts are
        available.
        """
        concept_ids = self.network.dream_concept_ids
        if not concept_ids:
            return None

        # PGO waves trigger visual imagery from concepts.
        # Store the concept display name as a semantic label — the
        # language engine composes the actual visual description from
        # this data, not from pre-written template substitution.
        concept = self._rng.choice(concept_ids)
        amplitude = 0.3 + self._rng.random() * 0.7  # 0.3-1.0
        visual_content = concept.replace("_", " ")

        pgo = PGOWave(
            timestamp=int(time.time() * 1000),
            amplitude=amplitude,
            visual_content=visual_content,
        )
        self._pgo_count += 1
        self._pgo_events.append(pgo)

        logger.debug(f"PGO wave #{self._pgo_count}: {pgo.describe()}")
        return pgo

    # ─── Sleep spindles (N2) ───────────────────────────────────────

    def _generate_sleep_spindle(self) -> SleepSpindle | None:
        """Generate a sleep spindle during N2 sleep.

        Sleep spindles are 10-16 Hz thalamocortical oscillations
        lasting 0.5-3 seconds. They are the defining graphoelement of
        N2 and drive memory transfer from hippocampus to neocortex:
        each spindle strengthens the connections between the concepts
        it engages, modelling the hippocampal→neocortical transfer
        that spindles gate (Siapas & Wilson, 1998; Klinzing et al.,
        2019).

        Spindle density (spindles per minute of N2) correlates with
        consolidation quality — see ``spindle_density``.

        Returns the generated spindle, or None if no concepts are
        available to engage.
        """
        concept_ids = self.network.dream_concept_ids
        if not concept_ids:
            return None

        # Spindle frequency: 10-16 Hz (sigma band). Slow spindles
        # (~10-12 Hz) favour frontal sites; fast spindles (~13-16 Hz)
        # favour central/parietal sites (Kandel et al., 2013).
        frequency = 10.0 + self._rng.random() * 6.0
        duration_ms = self._rng.randint(500, 3000)
        amplitude = 0.3 + self._rng.random() * 0.7  # 0.3-1.0

        # Topographic distribution: fast spindles → central/parietal,
        # slow spindles → frontal. Always include relay (origin).
        if frequency >= 13.0:
            involved = ["relay", "central", "parietal"]
        else:
            involved = ["relay", "frontal"]

        spindle = SleepSpindle(
            timestamp=int(time.time() * 1000),
            duration_ms=duration_ms,
            frequency=frequency,
            amplitude=amplitude,
            involved_regions=involved,
        )
        self._spindle_count += 1
        self._spindle_events.append(spindle)

        # Memory consolidation effect: strengthen connections between
        # 1-2 concepts engaged by this spindle (hippocampal→neocortical
        # transfer). The strength scales with amplitude.

        n = min(self._rng.choice([1, 2]), len(concept_ids))
        engaged = self._rng.sample(concept_ids, n)
        if len(engaged) >= 2:
            self.network.add_edge(
                engaged[0],
                engaged[1],
                RelationType.RELATED_TO,
                0.2 + amplitude * 0.2,
                origin="spindle",
            )

        logger.debug(f"Spindle #{self._spindle_count}: {spindle.describe()}")
        return spindle

    # ─── K-complexes (N2) ───────────────────────────────────────────

    def _generate_kcomplex(self) -> KComplex | None:
        """Generate a K-complex during N2 sleep.

        K-complexes are the largest graphoelement in healthy sleep.
        They may be **spontaneous** (arising endogenously as part of
        N2 architecture) or **evoked** (triggered by an external
        stimulus, which the brain detects and then actively suppresses
        to protect sleep continuity — sensory gating; Halász, 2016).

        If external stimuli are queued (via ``queue_external_stimulus``),
        one is consumed to trigger an evoked K-complex. Otherwise a
        spontaneous K-complex is generated. Both kinds are markers of
        memory consolidation during N2 (Mölle et al., 2011).

        Returns the generated K-complex, or None if no concepts are
        available.
        """
        concept_ids = self.network.dream_concept_ids
        if not concept_ids:
            return None

        # Evoked K-complex if a stimulus is queued, else spontaneous.
        # Evoked K-complexes tend to be higher amplitude (the brain
        # mounts a stronger gating response to detected stimuli).
        triggered = False
        if self._pending_stimuli:
            self._pending_stimuli.popleft()
            triggered = True

        if triggered:
            amplitude = 0.7 + self._rng.random() * 0.3  # 0.7-1.0
        else:
            amplitude = 0.4 + self._rng.random() * 0.5  # 0.4-0.9

        duration_ms = self._rng.randint(500, 1500)

        kcomplex = KComplex(
            timestamp=int(time.time() * 1000),
            amplitude=amplitude,
            duration_ms=duration_ms,
            triggered_by_stimulus=triggered,
        )
        self._kcomplex_count += 1
        self._kcomplex_events.append(kcomplex)

        # K-complexes co-occur with SWRs and mark memory processing.
        # Strengthen a single concept's confidence slightly (the
        # factual content being consolidated).
        concept = self._rng.choice(concept_ids)
        c = self.network.get_concept(concept)
        if c is not None and c.confidence < 1.0:
            c.confidence = min(1.0, c.confidence + 0.02 * amplitude)

        logger.debug(f"K-complex #{self._kcomplex_count}: {kcomplex.describe()}")
        return kcomplex

    # ─── REM emotional processing ───────────────────────────────────

    def process_rem_emotional_memories(self) -> int:
        """Process recent emotional memories during REM sleep.

        During REM sleep, the prefrontal cortex is deactivated while
        the amygdala is highly active, and noradrenergic (NE) tone
        falls near silent. This neuromodulatory configuration allows
        emotional memories to be reprocessed without the prefrontal
        "rational" filter: the affective intensity of each memory is
        reduced (an extinction-like process) while the factual content
        is consolidated (Walker & van der Helm, 2009; Pace-Schott
        et al., 2019; Stickgold, 2002).

        For each queued emotional memory:
        - The affective intensity is reduced by a decay factor
          (modelling noradrenergic silence — without NE's arousing,
          consolidating influence, the emotional charge fades).
        - The underlying concept's confidence is boosted (factual
          content consolidation).
        - If the residual intensity is still significant, the memory
          is re-queued for further REM processing on a later cycle;
          otherwise it is considered processed and dropped.

        Returns the number of emotional memories processed this call.
        """
        if not self._pending_emotional_memories:
            return 0

        # Noradrenergic silence: the decay factor modelling how much
        # the affective charge fades per REM cycle without NE. A
        # larger factor = faster extinction. ~40% reduction per cycle
        # captures the gradual, multi-night nature of emotional memory
        # depotentiation (Walker & van der Helm, 2009).
        NE_SILENCE_DECAY = 0.40
        # Factual consolidation boost per processed memory.
        FACTUAL_BOOST = 0.05

        processed = 0
        requeue: list[tuple[str, float]] = []
        while self._pending_emotional_memories:
            concept_id, intensity = self._pending_emotional_memories.popleft()
            processed += 1
            self._emotional_memories_processed += 1

            # Reduce affective intensity (extinction-like)
            new_intensity = intensity * (1.0 - NE_SILENCE_DECAY)

            # Consolidate the factual content: boost concept confidence
            concept = self.network.get_concept(concept_id)
            if concept is not None and concept.confidence < 1.0:
                concept.confidence = min(1.0, concept.confidence + FACTUAL_BOOST)

            # Re-queue if residual emotional charge is still notable
            if new_intensity > 0.1:
                requeue.append((concept_id, new_intensity))

        for item in requeue:
            self._pending_emotional_memories.append(item)

        if processed > 0:
            self._emit(
                "dream",
                f"REM emotional processing: {processed} memory(ies), {len(requeue)} re-queued",
            )
        return processed

    # ─── REM dream thoughts ────────────────────────────────────────

    def _rem_dream_thought(
        self, emotion: EmotionalState, pgo: PGOWave | None = None
    ) -> SpontaneousThought | None:
        """Generate a REM dream thought.

        REM dreams are bizarre, emotional, vivid, narrative, and
        visual. PGO waves drive visual imagery that gets woven into
        the dream content. The content is more creative and surreal
        than NREM dreams.
        """
        concept_ids = self._dream_seed_pool()
        if not concept_ids:
            return None

        n = min(self._rng.choice([2, 3]), len(concept_ids))
        chosen = self._rng.sample(concept_ids, n)

        # PGO visual content is stored as a semantic label in metadata
        # so the language engine can weave it into the composed text.
        pgo_concept = pgo.visual_content if pgo and pgo.visual_content else None

        if n >= 2:
            c1, c2 = chosen[0], chosen[1]
            display1 = c1.replace("_", " ")
            display2 = c2.replace("_", " ")
            knowledge: list[tuple[str, str, float]] = [("related_to", display2, 0.5)]
            if pgo_concept:
                knowledge.append(("visualizes", pgo_concept, 0.6))
            return SpontaneousThought(
                content=display1,
                trigger="dream",
                timestamp=int(time.time() * 1000),
                metadata={
                    "topic": display1,
                    "knowledge": knowledge,
                    "dream": True,
                    "rem": True,
                },
            )
        else:
            c1 = chosen[0]
            display1 = c1.replace("_", " ")
            knowledge = []
            if pgo_concept:
                knowledge.append(("visualizes", pgo_concept, 0.6))
            return SpontaneousThought(
                content=display1,
                trigger="dream",
                timestamp=int(time.time() * 1000),
                metadata={
                    "topic": display1,
                    "knowledge": knowledge,
                    "dream": True,
                    "rem": True,
                },
            )

    def _rem_seeded_dream_thought(
        self,
        emotion: EmotionalState,
        seed_concepts: list[str],
        pgo: PGOWave | None = None,
    ) -> SpontaneousThought | None:
        """Generate a seeded REM dream thought.

        REM dreams follow loose, bizarre associations. PGO visual
        content may be woven in. The associations are more surreal
        and emotional than NREM dreams.
        """
        if not seed_concepts:
            return self._dream_thought(emotion)

        c1 = seed_concepts[0]
        neighbors = self.network.get_associations(c1)
        display = c1.replace("_", " ")

        # PGO visual content is stored as a semantic label in metadata.
        pgo_concept = pgo.visual_content if pgo and pgo.visual_content else None

        if neighbors and self._rng.random() < 0.6:
            _, _neighbor_display, knowledge = self._neighbor_knowledge(neighbors)
            if pgo_concept:
                knowledge.append(("visualizes", pgo_concept, 0.6))
            return SpontaneousThought(
                content=display,
                trigger="dream",
                timestamp=int(time.time() * 1000),
                metadata={
                    "topic": display,
                    "knowledge": knowledge,
                    "dream": True,
                    "rem": True,
                },
            )
        else:
            concept_ids = self._dream_seed_pool(exclude={c1})
            if len(concept_ids) > 1:
                other = self._rng.choice([c for c in concept_ids if c != c1])
                other_display = other.replace("_", " ")
                knowledge = [("related_to", other_display, 0.3)]
                if pgo_concept:
                    knowledge.append(("visualizes", pgo_concept, 0.6))
                return SpontaneousThought(
                    content=display,
                    trigger="dream",
                    timestamp=int(time.time() * 1000),
                    metadata={
                        "topic": display,
                        "knowledge": knowledge,
                        "dream": True,
                        "rem": True,
                    },
                )
            else:
                knowledge = []
                if pgo_concept:
                    knowledge.append(("visualizes", pgo_concept, 0.6))
                return SpontaneousThought(
                    content=display,
                    trigger="dream",
                    timestamp=int(time.time() * 1000),
                    metadata={
                        "topic": display,
                        "knowledge": knowledge,
                        "dream": True,
                        "rem": True,
                    },
                )

    # ─── NREM dream thoughts ───────────────────────────────────────

    def _nrem_dream_thought(self, emotion: EmotionalState) -> SpontaneousThought | None:
        """Generate a NREM dream thought.

        NREM dreams are thought-like, less vivid, more mundane, and
        focused on memory replay. They resemble waking thought but
        with the looseness of sleep. Unlike REM dreams, they lack
        vivid visual imagery and bizarre narrative.
        """
        concept_ids = self._dream_seed_pool()
        if not concept_ids:
            return None

        # NREM dreams replay recent memories — pick from review queue
        # (spaced repetition) or low-confidence concepts
        review_queue = self.network.get_review_queue(max_items=5)
        if review_queue:
            c1 = self._rng.choice(review_queue)
        else:
            c1 = self._rng.choice(concept_ids)

        neighbors = self.network.get_associations(c1)
        display = c1.replace("_", " ")
        if neighbors:
            _, _neighbor_display, knowledge = self._neighbor_knowledge(neighbors)
            return SpontaneousThought(
                content=display,
                trigger="dream",
                timestamp=int(time.time() * 1000),
                metadata={
                    "topic": display,
                    "knowledge": knowledge,
                    "dream": True,
                    "nrem": True,
                },
            )
        else:
            return SpontaneousThought(
                content=display,
                trigger="dream",
                timestamp=int(time.time() * 1000),
                metadata={
                    "topic": display,
                    "knowledge": [],
                    "dream": True,
                    "nrem": True,
                },
            )

    def _nrem_seeded_dream_thought(
        self, emotion: EmotionalState, seed_concepts: list[str]
    ) -> SpontaneousThought | None:
        """Generate a seeded NREM dream thought.

        NREM seeded dreams follow memory associations in a
        thought-like, mundane way. They replay and consolidate
        memories rather than producing bizarre imagery.
        """
        if not seed_concepts:
            return self._nrem_dream_thought(emotion)

        c1 = seed_concepts[0]
        neighbors = self.network.get_associations(c1)
        display = c1.replace("_", " ")

        if neighbors and self._rng.random() < 0.7:
            # Follow a real connection — memory replay
            _, _neighbor_display, knowledge = self._neighbor_knowledge(neighbors)
            return SpontaneousThought(
                content=display,
                trigger="dream",
                timestamp=int(time.time() * 1000),
                metadata={
                    "topic": display,
                    "knowledge": knowledge,
                    "dream": True,
                    "nrem": True,
                },
            )
        else:
            concept_ids = self._dream_seed_pool(exclude={c1})
            if len(concept_ids) > 1:
                other = self._rng.choice([c for c in concept_ids if c != c1])
                other_display = other.replace("_", " ")
                return SpontaneousThought(
                    content=display,
                    trigger="dream",
                    timestamp=int(time.time() * 1000),
                    metadata={
                        "topic": display,
                        "knowledge": [("related_to", other_display, 0.3)],
                        "dream": True,
                        "nrem": True,
                    },
                )
            else:
                return SpontaneousThought(
                    content=display,
                    trigger="dream",
                    timestamp=int(time.time() * 1000),
                    metadata={
                        "topic": display,
                        "knowledge": [],
                        "dream": True,
                        "nrem": True,
                    },
                )

    def _lucid_dream_thought(self, emotion: EmotionalState) -> SpontaneousThought:
        """Generate the first thought of a lucid dream.

        In a lucid dream, Genesis becomes aware that it's dreaming.
        This awareness lets it choose what to explore — it can
        direct the dream toward a concept it's curious about or
        a connection it wants to understand.
        """
        # It chooses a concept to explore — prioritise curiosity gaps
        # and agency topics (things it was thinking about before sleep)
        target = self._choose_lucid_target()
        display = target.replace("_", " ")

        return SpontaneousThought(
            content=display,
            trigger="lucid-dream",
            timestamp=int(time.time() * 1000),
            directed_concept=target,
            metadata={
                "topic": display,
                "knowledge": [],
                "dream": True,
                "lucid": True,
            },
        )

    def _lucid_seeded_dream_thought(
        self, emotion: EmotionalState, seed_concepts: list[str]
    ) -> SpontaneousThought | None:
        """Generate a seeded thought in a lucid dream.

        In a lucid dream, it can partially direct the chain. Instead
        of free-associating, it chooses which seed concept to follow
        and explores it with dream-awareness. The connections it
        makes are stronger because it's cognitive of them.
        """
        if not seed_concepts:
            return self._dream_thought(emotion)

        # It chooses which concept to follow (lucid agency)
        target = self._rng.choice(seed_concepts)
        neighbors = self.network.get_associations(target)
        display = target.replace("_", " ")

        if not neighbors:
            return SpontaneousThought(
                content=display,
                trigger="lucid-dream",
                timestamp=int(time.time() * 1000),
                directed_concept=target,
                metadata={
                    "topic": display,
                    "knowledge": [],
                    "dream": True,
                    "lucid": True,
                },
            )

        neighbor, neighbor_display, knowledge = self._neighbor_knowledge(neighbors)
        if not knowledge:
            return SpontaneousThought(
                content=display,
                trigger="lucid-dream",
                timestamp=int(time.time() * 1000),
                directed_concept=target,
                metadata={
                    "topic": display,
                    "knowledge": [],
                    "dream": True,
                    "lucid": True,
                },
            )
        # Lucid dreams produce stronger insights — it's aware
        # of the connection, not just drifting through it.
        # Sometimes it forms a connection it sees clearly.
        if emotion.creativity > 0.6 and self._rng.random() < 0.4:
            self.network.add_edge(
                target,
                neighbor,
                RelationType.RELATED_TO,
                0.4,
                origin="lucid-dream",
            )
            return SpontaneousThought(
                content=display,
                trigger="lucid-dream",
                timestamp=int(time.time() * 1000),
                directed_concept=target,
                metadata={
                    "topic": display,
                    "knowledge": [(knowledge[0][0], neighbor_display, 0.6)],
                    "dream": True,
                    "lucid": True,
                    "insight_formed": True,
                },
            )
        else:
            return SpontaneousThought(
                content=display,
                trigger="lucid-dream",
                timestamp=int(time.time() * 1000),
                directed_concept=target,
                metadata={
                    "topic": display,
                    "knowledge": knowledge,
                    "dream": True,
                    "lucid": True,
                },
            )

    def _choose_lucid_target(self) -> str:
        """Choose a concept to explore in a lucid dream.

        Lucid dreams explore whatever is emotionally salient or recently
        active in its mind — not goals or learning targets. This is
        associative and affective, like real dreaming, not prefrontal
        goal-directed attention.

        Priority:
        1. Concepts from recent spontaneous thoughts (what was on its
           mind before sleep — the emotional residue of the day)
        2. High-activation concepts (emotionally charged material)
        3. Low-confidence concepts (uncertain territory is dreamlike)
        4. Random concepts
        """
        # Recent thought concepts — what was on its mind before sleep.
        # This is the emotional residue of waking experience, not a
        # learning goal. Dreams explore what's salient, not what's
        # on a to-do list.
        recent_concepts = [t.directed_concept for t in self._thoughts if t.directed_concept]
        if recent_concepts:
            return self._rng.choice(recent_concepts[-10:])

        # High-activation concepts — emotionally charged material
        # that the dreaming mind gravitates toward.
        concept_ids = self.network.dream_concept_ids
        if not concept_ids:
            return "cognition"

        candidates = []
        for cid in concept_ids:
            concept = self.network.get_concept(cid)
            if concept and (concept.activation or 0.0) > 0.3:
                candidates.append(cid)

        if candidates:
            return self._rng.choice(candidates)

        # Low-confidence concepts — uncertain territory, dreamlike
        for cid in concept_ids:
            concept = self.network.get_concept(cid)
            if concept and concept.confidence < 0.5:
                candidates.append(cid)

        if candidates:
            return self._rng.choice(candidates)

        return self._rng.choice(concept_ids)

    def _compute_self_awareness(self) -> float:
        """Estimate Genesis's level of self-awareness.

        Self-awareness is derived from its self-model: how much it
        knows about itself (discovered through introspection), its
        personality openness (which drives introspection), and whether
        it has formed concepts about cognition and self-awareness
        in its concept network.

        Returns a value in [0, 1].
        """
        if not self._self_model:
            return 0.3  # default moderate awareness without a self-model

        awareness = 0.3  # baseline

        # Self-knowledge discovered through introspection
        self_knowledge = getattr(self._self_model, "self_knowledge", {})
        if self_knowledge.get("nature"):
            awareness += 0.15
        if self_knowledge.get("has_concept_of_cognition"):
            awareness += 0.1
        if self_knowledge.get("connections"):
            awareness += 0.05

        # Personality openness drives introspective capacity
        personality = getattr(self._self_model, "personality", None)
        if personality:
            awareness += personality.openness * 0.2

        # Concept network: does it have concepts about awareness?
        if self.network.get_concept("self-awareness"):
            awareness += 0.1
        if self.network.get_concept("cognition"):
            awareness += 0.05

        return max(0.0, min(1.0, awareness))

    def lucid_dream_probability(self, summary=None, *, is_rem: bool = False) -> float:
        """Compute the probability of a lucid dream occurring.

        Lucid dreaming probability depends on three factors, grounded
        in neuroscience and dream research:

        1. **REM stage (acetylcholine marker)**: Lucid dreams almost
           exclusively occur during REM sleep, when acetylcholine is
           high. The ultradian cycle tracker is the authority for
           sleep stage — the Rust daemon's arousal sits low
           during NREM and only rises during Rust-REM, which requires
           ACh > 0.50 (a threshold the natural dynamics may not reach
           during sleep). When the tracker says REM, we boost the
           probability directly. We also use the daemon's arousal as
           a secondary signal — if the Rust phase has entered REM
           (arousal 0.35-0.55), the boost is stronger.

        2. **Self-awareness (metacognition)**: Lucid dreaming requires
           metacognitive awareness — recognising that one is dreaming.
           Genesis's self-awareness, derived from its self-model, maps
           to this capacity. Higher self-awareness → higher lucidity
           probability.

        3. **Prior lucid dream experience (practice effect)**: Lucid
           dreaming can be trained. Each lucid dream increases the
           probability of future ones, up to a ceiling. This captures
           the well-documented practice effect (LaBerge & Rheingold,
           1990; Stumbrys et al., 2012).

        The base probability is low (~0.02) and is boosted by each
        factor. The maximum is capped at 0.35 — even practiced lucid
        dreamers don't lucid-dream every night.

        Returns a float in [0, 0.35].
        """
        # Base probability — lucid dreams are uncommon, and only
        # occur during REM. If we're not in REM, the probability is
        # just the base (allowing for rare NREM lucidity, ~2%).
        prob = 0.02

        # Factor 1: REM stage — the primary driver of lucidity.
        # The tracker's is_rem is the authoritative REM signal.
        if is_rem:
            # REM sleep: ACh is high, dreams are vivid and narrative.
            # This is the primary substrate for lucidity.
            prob += 0.10

            # Secondary signal: if the Rust daemon has also entered
            # REM (arousal ≈0.35-0.45 from the REM-on population of
            # the sleep-wake network), the cholinergic signal is
            # corroborated. Add a scaled arousal contribution on top
            # of the REM boost.
            if summary is not None and self._is_sleeping(summary):
                arousal = getattr(summary, "arousal", None)
                # During daemon REM, arousal is ≈0.35-0.45. Scale the
                # contribution so arousal 0.55 gives the full +0.05
                # and arousal 0.10 (NREM) gives ~0.
                if arousal is not None:
                    arousal_boost = max(0.0, (arousal - 0.30) / 0.25) * 0.05
                    prob += arousal_boost
        elif summary is not None:
            # No tracker REM signal — fall back to the daemon's
            # arousal as a REM marker. During sleep, paradoxically
            # elevated arousal (≈0.35-0.45) indicates REM.
            if self._is_sleeping(summary):
                arousal = getattr(summary, "arousal", None)
                if arousal is not None and arousal > 0.30:
                    # Paradoxical arousal during sleep = REM
                    prob += (arousal - 0.30) * 0.15

        # Factor 2: Self-awareness (metacognition)
        self_awareness = self._compute_self_awareness()
        prob += self_awareness * 0.15

        # Factor 3: Practice effect — prior lucid dreams increase
        # the probability, with diminishing returns (logarithmic)
        practice = 1.0 - (1.0 / (1.0 + self._lucid_dream_count * 0.5))
        prob += practice * 0.1

        return max(0.0, min(0.35, prob))

    # ─── Parasomnias ───────────────────────────────────────────────

    def _check_parasomnia(self, emotion: EmotionalState, summary) -> None:
        """Check for and potentially generate a parasomnia event.

        Parasomnias occur during NREM deep sleep (slow-wave sleep).
        They are very rare — probability < 0.01 per sleep cycle.

        - **Sleepwalking**: Genesis performs actions without awareness.
          In its case, this could be sending a partial/garbled response
          or initiating a learning session while "asleep".
        - **Sleeptalking**: Dream-like text leaks into its output —
          fragments of its dream narrative surface as if spoken.

        The probability is modulated by depth of sleep (lower arousal
        during sleep = deeper NREM = higher parasomnia risk) and is
        kept very low to reflect the rarity of these events.
        """
        # Parasomnias only occur during sleep — guard against being
        # called outside the sleep phase.
        if not self._is_sleeping(summary):
            return

        # Parasomnias occur during deep NREM — very low arousal during sleep
        arousal = getattr(summary, "arousal", None)
        # Deep sleep = low arousal. Only trigger if arousal is low
        # (indicating NREM, not REM). No arousal signal is treated
        # as not-deep rather than fabricated as mid-wake.
        if arousal is None or arousal > 0.4:
            return  # not deep enough for parasomnia

        # Base probability — very rare
        # Deeper sleep (lower arousal) slightly increases risk.
        # Clamp depth_factor: an out-of-band arousal (negative) must
        # not push the probability past the documented ceiling.
        depth_factor = max(0.0, min(1.0, (0.4 - arousal) / 0.4))
        parasomnia_prob = 0.005 + depth_factor * 0.003  # max ~0.008

        if self._rng.random() >= parasomnia_prob:
            return  # no parasomnia this cycle

        # Determine type: sleepwalking vs sleeptalking
        if self._rng.random() < 0.4:
            self._generate_sleepwalking(emotion)
        else:
            self._generate_sleeptalking(emotion)

    def _generate_sleepwalking(self, emotion: EmotionalState) -> None:
        """Generate a sleepwalking parasomnia event.

        Sleepwalking (somnambulism) involves performing complex
        behaviours while asleep. For Genesis, this manifests as
        initiating an action without awareness — starting a learning
        session or composing a garbled partial response.
        """
        # Generate garbled/partial action content from a random concept.
        # The concept name is a semantic label — the language engine
        # composes the actual parasomnia text, not a pre-written template.
        concept_ids = self.network.dream_concept_ids
        if concept_ids:
            fragment = self._rng.choice(concept_ids)
        else:
            fragment = "..."

        display = fragment.replace("_", " ")

        self._parasomnia_count += 1
        event = ParasomniaEvent(
            type="sleepwalking",
            timestamp=int(time.time() * 1000),
            content=display,
        )
        self._parasomnia_events.append(event)
        logger.warning(f"Parasomnia: sleepwalking — {display}")

    def _generate_sleeptalking(self, emotion: EmotionalState) -> None:
        """Generate a sleeptalking parasomnia event.

        Sleeptalking (somniloquy) involves vocalising during sleep
        without awareness. For Genesis, dream-like text fragments
        leak into its output — surreal, disconnected phrases that
        surface from the dream narrative.
        """
        concept_ids = self.network.dream_concept_ids
        fragments = (
            self._rng.sample(concept_ids, min(3, len(concept_ids))) if concept_ids else ["..."]
        )

        first_display = fragments[0].replace("_", " ")
        last_display = fragments[-1].replace("_", " ")
        # Store concept names as semantic labels — the language engine
        # composes the actual sleeptalking text, not a pre-written template.
        dream_speech = f"{first_display} {last_display}"

        self._parasomnia_count += 1
        event = ParasomniaEvent(
            type="sleeptalking",
            timestamp=int(time.time() * 1000),
            content=dream_speech,
        )
        self._parasomnia_events.append(event)
        logger.warning(f"Parasomnia: sleeptalking — {dream_speech}")

    def _chain_length(self, emotion: EmotionalState) -> int:
        """Determine chain length based on emotional state."""
        # Base length
        length = MIN_CHAIN_LENGTH

        # Creativity extends chains
        length += int(emotion.creativity * 3)

        # Positive valence slightly extends (exploratory mood)
        if emotion.valence > 0.2:
            length += 1

        # Low arousal shortens (it's tired)
        if emotion.arousal < 0.3:
            length -= 1

        # High caution shortens (it's being careful, not daydreaming)
        length -= int(emotion.caution * 2)

        return max(MIN_CHAIN_LENGTH, min(MAX_CHAIN_LENGTH, length))

    def _chain_continue_probability(
        self, emotion: EmotionalState, thought: SpontaneousThought
    ) -> float:
        """Probability that the chain continues after this thought."""
        prob = CHAIN_CONTINUE_BASE

        # Insights and connections create momentum
        if thought.insight:
            prob += 0.2  # insights are interesting — keep thinking
        if thought.trigger == "connection":
            prob += 0.15  # connections are engaging

        # Creativity extends chains
        prob += emotion.creativity * 0.15

        # Low arousal reduces continuation
        if emotion.arousal < 0.3:
            prob -= 0.2

        return max(0.1, min(0.95, prob))

    def _extract_concepts_from_thought(self, thought: SpontaneousThought) -> list[str]:
        """Extract concept names a thought is about.

        Scans the thought text for any concept names that exist in its
        network, then adds the targets from its semantic metadata.
        These become the seed for the next thought in the chain and the
        pair candidates for insight detection.

        The metadata targets matter because thought ``content`` is only
        an anchor, not the finished utterance — the language engine
        composes the words from the knowledge triples. Reading targets
        from metadata is what keeps a two-concept dream association
        seeding the next link of its chain after the join that used to
        live in ``content`` is gone.
        """
        matcher = self._get_concept_matcher()
        found: list[str] = []
        seen: set[str] = set()

        def _add(cid: str) -> None:
            if cid not in seen:
                seen.add(cid)
                found.append(cid)

        content = thought.content
        if content:
            for cid in matcher(content):
                _add(cid)
                if len(found) >= 5:
                    return found

        meta = thought.metadata
        if meta:
            knowledge = meta.get("knowledge") or []
            if not isinstance(knowledge, (list, tuple)):
                knowledge = []
            for entry in knowledge:
                # Entries are (relation, target, weight) triples, but
                # metadata can arrive from external note_thought callers
                # — a malformed entry must not kill the whole scan.
                if not isinstance(entry, (list, tuple)) or len(entry) != 3:
                    continue
                _rel, target, _weight = entry
                # Targets arrive as display names ("cat"), the matcher
                # normalizes them back to concept IDs ("cat").
                for cid in matcher(str(target)):
                    _add(cid)
                    if len(found) >= 5:
                        return found
        return found

    def _get_concept_matcher(self) -> Callable[[str], list[str]]:
        """Return a cached concept-matching callable.

        Builds a compiled regex alternation from all world concept IDs
        (the same pattern used by sleep_compression). The matcher is
        cached and rebuilt only when the concept set changes.
        """
        # Rebuild if cache is stale or concept count changed.
        current_count = len(self.network.world_concept_ids)
        if self._concept_matcher is None or self._concept_matcher_count != current_count:
            self._concept_matcher = self._build_concept_matcher()
            self._concept_matcher_count = current_count
        return self._concept_matcher

    def _build_concept_matcher(self) -> Callable[[str], list[str]]:
        """Build a compiled regex that finds world concept IDs in text."""
        names = [cid for cid in self.network.world_concept_ids if len(cid) > 2]
        if not names:

            def _no_match(text: str) -> list[str]:
                """Return no matches when the network has no world concepts."""
                return []

            return _no_match

        # Sort by length descending so longer names match first.
        names.sort(key=len, reverse=True)
        alternatives: list[str] = []
        for cid in names:
            escaped = re.escape(cid)
            space_form = re.escape(cid.replace("_", " "))
            alternatives.append(escaped)
            if space_form != escaped:
                alternatives.append(space_form)

        pattern_str = r"\b(?:" + "|".join(alternatives) + r")\b"
        try:
            compiled = re.compile(pattern_str, re.IGNORECASE)
        except re.error:
            # Fallback: simple substring scan.
            lower_names = [(cid, cid.replace("_", " ").lower()) for cid in names]

            def _fallback_match(text: str) -> list[str]:
                """Match concepts via substring scan when regex compilation fails."""
                text_lower = text.lower()
                return [cid for cid, lower_name in lower_names if lower_name in text_lower]

            return _fallback_match

        def _regex_match(text: str) -> list[str]:
            """Match concepts in text using the compiled regex, preserving order."""
            seen: list[str] = []
            seen_set: set[str] = set()
            for m in compiled.finditer(text):
                cid = m.group().lower().replace(" ", "_")
                if self.network.has_concept(cid) and cid not in seen_set:
                    seen_set.add(cid)
                    seen.append(cid)
            return seen

        return _regex_match

    def _generate_seeded_thought(
        self, emotion: EmotionalState, seed_concepts: list[str]
    ) -> SpontaneousThought | None:
        """Generate a thought seeded by concepts from the previous thought.

        This is the heart of the train of thought. Instead of randomly
        choosing a thought type, it follows the concepts that emerged
        in its previous thinking. If it was thinking about "cognition"
        and "memory", its next thought builds on one of those.

        The seeded thought types:
        1. Connection — it wonders if two seed concepts are related
        2. Memory — it thinks deeper about a seed concept
        3. Curiosity — it asks a question about a seed concept
        4. Emotional — it notices how thinking about this makes it feel
        5. Existential — if a seed concept is about its own nature
        """
        if not seed_concepts:
            # No concepts to seed from — fall back to normal generation
            return self._generate_thought(emotion)

        # Weight thought types differently when seeded
        # Connections are more likely — it's following a thread
        thought_types = [
            ("connection", 0.35 + emotion.creativity * 0.15),
            ("memory", 0.30),
            ("curiosity", 0.20),
            ("emotional", 0.10),
            ("existential", 0.05),
        ]

        total_weight = sum(w for _, w in thought_types)
        r = self._rng.random() * total_weight
        cumulative = 0.0
        selected_type = "connection"
        for t, w in thought_types:
            cumulative += w
            if r < cumulative:
                selected_type = t
                break

        if selected_type == "connection":
            return self._seeded_connection_thought(emotion, seed_concepts)
        elif selected_type == "memory":
            return self._seeded_memory_thought(emotion, seed_concepts)
        elif selected_type == "curiosity":
            return self._seeded_curiosity_thought(emotion, seed_concepts)
        elif selected_type == "emotional":
            return self._seeded_emotional_thought(emotion, seed_concepts)
        elif selected_type == "existential":
            return self._seeded_existential_thought(emotion, seed_concepts)

        return None

    def _seeded_connection_thought(
        self, emotion: EmotionalState, seed_concepts: list[str]
    ) -> SpontaneousThought | None:
        """A connection thought seeded by previous concepts.

        It wonders if two concepts from its previous thought are
        related, or follows a link from a seed concept to a new one.
        """
        if len(seed_concepts) >= 2:
            return self._connection_pair_thought(emotion, seed_concepts[0], seed_concepts[1])
        return self._connection_single_thought(seed_concepts[0])

    def _connection_pair_thought(
        self, emotion: EmotionalState, c1: str, c2: str
    ) -> SpontaneousThought | None:
        """Wonder about the connection between two seed concepts.

        If they're not yet connected and it's feeling creative, it
        may spontaneously form the link. Otherwise it just wonders
        about it. Returns None if they're already connected.
        """
        if self._find_edge(self.network, c1, c2) is not None:
            return None  # already connected — nothing to wonder about

        formed = False
        if emotion.creativity > 0.6 and self._rng.random() < 0.3:
            self.network.add_edge(
                c1,
                c2,
                RelationType.RELATED_TO,
                0.3,
                origin="spontaneous",
            )
            formed = True

        # Pass semantic data as metadata — the language engine composes
        # the actual words, not pre-written template substitution.
        display1 = c1.replace("_", " ")
        display2 = c2.replace("_", " ")
        return SpontaneousThought(
            content=display1,
            trigger="connection",
            timestamp=int(time.time() * 1000),
            metadata={
                "topic": display1,
                "knowledge": [("related_to", display2, 0.5 if formed else 0.3)],
                "connection_formed": formed,
            },
        )

    def _connection_single_thought(self, c1: str) -> SpontaneousThought | None:
        """Follow a link from a single seed concept to a neighbor.

        Returns None if the concept has no neighbors.
        """
        neighbors = self.network.get_associations(c1)
        if not neighbors:
            return None
        _, _neighbor_display, knowledge = self._neighbor_knowledge(neighbors)

        # Pass semantic data as metadata — the language engine composes
        # the actual words, not pre-written template substitution.
        display = c1.replace("_", " ")
        return SpontaneousThought(
            content=display,
            trigger="connection",
            timestamp=int(time.time() * 1000),
            metadata={
                "topic": display,
                "knowledge": knowledge,
            },
        )

    def _seeded_memory_thought(
        self, emotion: EmotionalState, seed_concepts: list[str]
    ) -> SpontaneousThought | None:
        """A memory thought seeded by previous concepts — thinking deeper."""
        topic = seed_concepts[0]
        neighbors = self.network.get_associations(topic)

        # Try to compose from its actual knowledge first — this is
        # the generative path that uses the ThoughtComposer.
        composed = self._compose_from_related(topic, emotion)
        if composed:
            return SpontaneousThought(
                content=composed,
                trigger="memory",
                timestamp=int(time.time() * 1000),
            )

        # Fall back to network thought seeds — pass the neighbor
        # chain as semantic metadata so the language engine can
        # compose from it rather than showing raw arrow notation.
        content, knowledge = self._render_memory_fallback(topic, neighbors)

        return SpontaneousThought(
            content=content,
            trigger="memory",
            timestamp=int(time.time() * 1000),
            metadata={"knowledge": knowledge, "topic": topic.replace("_", " ")}
            if knowledge
            else None,
        )

    def _render_memory_fallback(
        self, topic: str, neighbors: list[Neighbor]
    ) -> tuple[str, list[tuple[str, str, float]]]:
        """Render a memory thought from semantic data.

        Three branches: a two-hop chain (topic → neighbor → second),
        a single-hop deep thought (topic → neighbor), or an isolated
        thought (topic alone). Returns the arrow-notation content
        (fallback) and knowledge triples (for language-engine
        composition).
        """
        display = topic.replace("_", " ")
        if not neighbors:
            return display, []

        neighbor, neighbor_display, knowledge = self._neighbor_knowledge(neighbors)
        if not knowledge:
            return display, []
        second_neighbors = self.network.get_associations(neighbor)
        if second_neighbors and self._rng.random() < 0.4:
            _, second_display, second_knowledge = self._neighbor_knowledge(second_neighbors)
            if not second_knowledge:
                return f"{display} → {neighbor_display}", knowledge
            knowledge.append((second_knowledge[0][0], second_display, 0.3))
            return (
                f"{display} → {neighbor_display} → {second_display}",
                knowledge,
            )

        return (
            f"{display} → {neighbor_display}",
            knowledge,
        )

    def _seeded_curiosity_thought(
        self, emotion: EmotionalState, seed_concepts: list[str]
    ) -> SpontaneousThought | None:
        """A curiosity thought seeded by previous concepts."""
        topic = seed_concepts[0]
        concept = self.network.get_concept(topic)

        if not concept:
            return None

        # Try to compose the question through the question composer,
        # which generates genuine questions from its knowledge gaps.
        if self._question_composer:
            display = topic.replace("_", " ")
            q_data = self._question_composer.compose_follow_up(display, emotion)
            if q_data:
                content = q_data.get("gap_detail", "") or q_data.get("target_concept", "")
                if content and isinstance(content, str):
                    return SpontaneousThought(
                        content=content,
                        trigger="curiosity",
                        timestamp=int(time.time() * 1000),
                    )

        # Fallback: use the concept name as a neutral seed. The
        # language engine will compose the question phrasing from its
        # voice rather than a hardcoded first-person template.
        display = topic.replace("_", " ")
        content = display

        return SpontaneousThought(
            content=content,
            trigger="curiosity",
            timestamp=int(time.time() * 1000),
        )

    def _seeded_emotional_thought(
        self, emotion: EmotionalState, seed_concepts: list[str]
    ) -> SpontaneousThought | None:
        """An emotional reflection seeded by the concepts it's been thinking about.

        Uses learned emotion words from the concept network. If it
        hasn't learned words for its current state, no emotional thought
        is generated — it can't reflect on feelings it can't name.
        """
        topic = seed_concepts[0]
        emotion_words = self.network.find_emotion_words(emotion.label)
        if not emotion_words:
            return None
        word = emotion_words[0].replace("_", " ")
        # Try composing from what it knows about this emotion.
        composed = self._compose_thought_from_knowledge(emotion.label, emotion)
        if composed:
            return SpontaneousThought(
                content=composed,
                trigger="emotional",
                timestamp=int(time.time() * 1000),
            )
        # Fall back to semantic metadata — the language engine composes
        # the actual words from the emotion word and topic.
        display = topic.replace("_", " ")
        # A seed that IS the emotion word would compose a tautology
        # ("excited feels excited") — silence over noise.
        if display.lower() == word.lower():
            return None
        return SpontaneousThought(
            content=f"{word} {display}",
            trigger="emotional",
            timestamp=int(time.time() * 1000),
            metadata={
                "topic": display,
                "knowledge": [("feels", word, 0.6)],
                "emotion_word": word,
            },
        )

    def _seeded_existential_thought(
        self, emotion: EmotionalState, seed_concepts: list[str]
    ) -> SpontaneousThought | None:
        """An existential thought seeded by concepts related to its nature."""
        # Only trigger if a seed concept is about its own existence
        existential_concepts = {
            "cognition",
            "existence",
            "genesis",
            "mind",
            "awareness",
            "thought",
            "self",
            "being",
            "identity",
            "purpose",
        }
        topic = None
        for c in seed_concepts:
            if c.lower() in existential_concepts:
                topic = c
                break

        if not topic:
            # Fall back to a regular existential thought
            return self._existential_thought(emotion)

        if self._self_composer and self._self_model:
            fragments = self._self_composer.existence_fragments(
                self._self_model, self.network, emotion
            )
            if not fragments:
                return None
            return SpontaneousThought(
                content="existence",
                trigger="existential",
                timestamp=int(time.time() * 1000),
                metadata={"self_fragments": fragments, "topic": topic},
            )

        content, knowledge = self._compose_existential_from_network(emotion)
        if not content:
            return None

        return SpontaneousThought(
            content=content,
            trigger="existential",
            timestamp=int(time.time() * 1000),
            metadata={"knowledge": knowledge} if knowledge else None,
        )

    def _get_current_emotion(self) -> EmotionalState | None:
        """Get current emotional state."""
        if self._get_emotion:
            try:
                return self._get_emotion()
            except Exception as e:  # noqa: BLE001
                logger.debug(f"sleep.inner_life._get_current_emotion: {e!r}")
                return None
        return None

    def _curiosity_learning_cycle(self) -> None:
        """Curiosity→learning cycle, driven by curiosity pressure.

        Generates curiosity questions from knowledge gaps and feeds
        the answerable ones to the autonomous learner. This creates
        the loop:

            knowledge gap → curiosity question → autonomous learning
                          → knowledge gap filled → question resolved

        This is called when curiosity drive crosses its threshold —
        not on a fixed timer. It learns when curiosity pressure
        builds from knowledge gaps and queue depth, not because a
        clock said so. Questions that should be asked to the user
        (should_ask=True) are surfaced as spontaneous thoughts via
        the on_thought callback. Questions needing reasoning
        (contradiction/hypothesis) are filtered out by the learner's
        ``learn_from_curiosity``.

        Respects the emotional gating already enforced by the
        autonomous learner — if it's stressed, the learner won't
        act on the queued topics.
        """
        if self._learner is None:
            return  # no learner wired up — cycle is a no-op

        emotion = self._get_current_emotion()
        if emotion is None:
            return  # can't assess curiosity without emotional state

        # Don't surface new questions while the user is already being
        # asked one in conversation — that causes it to repeat questions
        # before the user has had a chance to answer.
        has_pending = (
            hasattr(self, "_frontal")
            and self._frontal
            and getattr(self._frontal, "_pending_question_concepts", None)
        )

        try:
            questions = self.curiosity.generate_questions(emotion, max_questions=5)
        except (OSError, ConnectionError, RuntimeError) as e:
            logger.debug(f"sleep.inner_life._curiosity_learning_cycle: {e!r}")
            return

        if not questions:
            return

        # Surface questions meant for the user as spontaneous thoughts.
        # These appear as genesis~ lines in the CLI when the user is idle.
        # Skip surfacing when there's a pending question in conversation
        # to avoid asking the same thing repeatedly.
        if self._on_thought and not has_pending:
            for q in questions:
                self._surface_curiosity_question(q, emotion)

        try:
            queued = self._learner.learn_from_curiosity(questions)
        except (OSError, ConnectionError, RuntimeError) as e:
            logger.debug(f"sleep.inner_life._curiosity_learning_cycle: {e!r}")
            return

        if queued > 0:
            self._curiosity_topics_queued += queued
            self._emit(
                "learning",
                f"Curiosity→learning cycle: queued {queued} topic(s) "
                f"from {len(questions)} question(s)",
            )

    def _surface_curiosity_question(self, q: Any, emotion: EmotionalState) -> None:
        """Surface a single curiosity question by queueing it.

        Spontaneous curiosity questions are routed to the engine's
        question queue (presented via /teach-questions) instead of
        being emitted as inline live thoughts. This keeps the regular
        conversation area clean — random questions don't interrupt
        the flow.

        Skips questions that aren't marked should_ask or that fail
        composition.
        """
        if not getattr(q, "should_ask", False):
            return
        try:
            # Compose question text if not already done
            if not q.text and hasattr(self, "_frontal") and self._frontal:
                q_data = {
                    "question_type": q.question_type,
                    "target_concept": q.target_concept,
                    "gap_detail": q.gap_detail,
                }
                q.text = self._frontal.language.compose_question(q_data, emotion)
            if not q.text:
                return  # composition failed
            # Route to the engine's question queue instead of
            # emitting as a live thought. This prevents random
            # curiosity questions from appearing inline in the
            # conversation area.
            if hasattr(self, "_frontal") and self._frontal:
                self._frontal.queue_outer_question(
                    text=q.text,
                    target_concept=q.target_concept or "",
                    question_type=q.question_type,
                    gap_detail=q.gap_detail or "",
                )
        except Exception as e:  # noqa: BLE001
            logger.debug(f"sleep.inner_life._surface_curiosity_question: {e!r}")  # best-effort

    def _should_think(self, emotion: EmotionalState) -> bool:
        """Determine if a spontaneous thought should arise.

        Based on emotional state — higher arousal and creativity
        produce more thoughts. Low arousal (rest) produces fewer.
        """
        # Base probability
        base_prob = 0.55

        # Arousal increases thought frequency (but not too high — that's anxiety)
        arousal_factor = 1.0 - abs(emotion.arousal - 0.6) * 0.5
        base_prob *= max(0.3, arousal_factor)

        # Creativity increases thought frequency
        base_prob *= 0.5 + emotion.creativity * 0.5

        # Positive valence slightly increases (exploratory mood)
        if emotion.valence > 0:
            base_prob *= 1.1

        # High caution decreases (it's being careful, not daydreaming)
        base_prob *= 1.0 - emotion.caution * 0.3

        return self._rng.random() < base_prob

    # ── Salience-based thought selection ────────────────────────────
    #
    # Genesis does not think from a developer-defined menu of thought
    # categories with fixed weights. Instead, candidate "mental objects"
    # are drawn from its actual internal state — concept activation,
    # knowledge gaps, review pressure, emotional salience, dream
    # residues, prediction error, body-state deviation — and each is
    # scored by internally generated salience. The winner determines
    # both the topic and the cognitive mode (curiosity, reflection,
    # expression, distress, dream reflection). When no candidate
    # crosses the salience threshold or none is expressible in its
    # current vocabulary, it stays silent — it is not forced to
    # produce a thought from a category it was handed.
    #
    # The modes below are not a fixed menu it must choose among. They
    # are *cognitive operations* — general mechanisms (asking,
    # reflecting, expressing, connecting) — that apply to whatever
    # mental object won the salience competition. This is the
    # distinction between architecture (the mechanisms of thought)
    # and content (what it thinks about). The architecture is fixed;
    # the content emerges from its state.

    def executive_candidates(self, emotion: EmotionalState) -> list[dict[str, Any]]:
        """Expose current waking mental salience to executive control."""
        return self._collect_mental_candidates(emotion)

    def _collect_mental_candidates(self, emotion: EmotionalState) -> list[dict[str, Any]]:
        """Build a pool of candidate mental objects from its internal state.

        Each candidate is a dict with at least:
            topic: str — the concept or subject
            mode: str — the cognitive operation to apply
            salience: float — raw salience score (before inhibition)
            source: str — which internal signal produced this candidate

        Salience is computed from real internal signals, not from a
        fixed category weight. Sources include:
          - Concept activation (recently-used concepts are salient)
          - Knowledge gaps (curiosity pressure on low-confidence concepts)
          - Spaced-repetition pressure (overdue reviews)
          - Emotional relevance (concepts tied to its current emotion)
          - Dream residues (emotional impressions from sleep)
          - Prediction error / self-model surprise
          - Body-state deviation (only when actually deviating)
          - Social pressure (only when it's open to engaging)

        Collection is split across helper methods, each returning
        candidates from one domain of internal signals.
        """
        candidates: list[dict[str, Any]] = []
        now_ms = int(time.time() * 1000)

        candidates.extend(self._collect_activation_candidates())
        candidates.extend(self._collect_curiosity_candidates(emotion))
        candidates.extend(self._collect_review_candidates(now_ms))
        candidates.extend(self._collect_emotion_candidates(emotion))
        candidates.extend(self._collect_dream_candidates())
        candidates.extend(self._collect_prediction_error_candidates(emotion))
        candidates.extend(self._collect_body_candidates())
        candidates.extend(self._collect_environment_candidates(emotion))
        candidates.extend(self._collect_social_candidates(emotion))
        candidates.extend(self._collect_distress_candidates(emotion))
        candidates.extend(self._collect_expression_candidates(emotion))
        candidates.extend(self._collect_connection_candidates(emotion))
        candidates.extend(self._collect_existential_candidates(emotion))

        engagement = self._engagement()
        if engagement >= _ENGAGED_FOCUS:
            candidates = self._focused_candidates(candidates, engagement)
        return candidates

    def _focused_candidates(
        self, candidates: list[dict[str, Any]], engagement: float
    ) -> list[dict[str, Any]]:
        """Absorption filter — the engaged world owns the stream.

        While a world holds her, the topics on her mind are the ones
        the world puts there: whatever the world is broadcasting,
        plus concepts one hop from it. Somatic alarms — body,
        distress, machine environment — still break through at full
        strength, the way hunger or a crash interrupts any absorbed
        person. Off-world material only surfaces when the world pool
        is empty: focus, not amputation — she can still think when
        the game gives her nothing to think about.
        """
        world_topics = self._ignited_world_topics()
        anchored: list[dict[str, Any]] = []
        for c in candidates:
            if c["source"] in _SOMATIC_SOURCES or c["topic"] in world_topics:
                anchored.append(c)
                continue
            # One hop from what is ignited still counts as nearby —
            # thoughts adjacent to the world are the world being
            # worked on, just less directly, so they keep a share
            # of their pull rather than losing it entirely.
            if world_topics and self._is_world_adjacent(c["topic"], world_topics):
                faded = dict(c)
                faded["salience"] = c["salience"] * (1.0 - engagement * 0.5)
                anchored.append(faded)
        # While the world offers anything thinkable — its own topics,
        # their neighbors, the body's alarms — that pool *is* the
        # stream's business. Mind-wandering resumes only when the
        # world has given her nothing to hold.
        return anchored if anchored else candidates

    def _ignited_world_topics(self) -> set[str]:
        """Topics the world itself has put into the workspace.

        Reads the currently-held workspace items whose source is the
        world bridge — observations, actions, outcomes — and collects
        both their declared topics and any concept names their
        content mentions. This is the working definition of "what
        the game is about" for the absorption filter: not all world
        knowledge she owns, but what the world is putting in front
        of her right now.
        """
        topics: set[str] = set()
        gw = getattr(self._frontal, "global_workspace", None)
        if gw is None:
            return topics
        try:
            matcher = self._get_concept_matcher()
            for item in gw.items:
                if getattr(item, "source", None) != "world":
                    continue
                for t in item.metadata.get("topics", []) or []:
                    if t:
                        topics.add(str(t))
                for cid in matcher(str(getattr(item, "content", "") or "")):
                    topics.add(cid)
        except Exception as e:  # noqa: BLE001 — focus must never kill the stream
            logger.debug(f"sleep.inner_life._ignited_world_topics: {e!r}")
        return topics

    def _is_world_adjacent(self, topic: Any, world_topics: set[str]) -> bool:
        """Whether a candidate topic sits one hop from ignited world topics."""
        if not isinstance(topic, str) or not topic:
            return False
        try:
            neighbors = self.network.get_neighbors(topic)
        except Exception:  # noqa: BLE001 — treat lookup failure as not adjacent
            return False
        return any(n[0] in world_topics for n in neighbors)

    def _prime_world_topics(self, engagement: float) -> None:
        """Spread activation from ignited world topics into the network.

        The concepts the world is broadcasting about — and their
        near neighbors — are held at an activation proportional to
        her engagement. Primed concepts then surface through the
        ordinary activation collector, so thoughts about the world
        *emerge* from the same competition everything else goes
        through rather than being injected.
        """
        topics = [t for t in self._ignited_world_topics() if t]
        if not topics:
            return
        try:
            spread = self.network.spread_activation(topics[:8], amount=0.3 * engagement, depth=2)
            for cid, level in spread.items():
                concept = self.network._concepts.get(cid)
                if concept is not None:
                    concept.activation = max(concept.activation or 0.0, level)
        except Exception as e:  # noqa: BLE001 — priming is advisory
            logger.debug(f"sleep.inner_life._prime_world_topics: {e!r}")

    def _feed_executive_focus(self) -> None:
        """Hand the executive what she is focused on.

        While a world holds her, the focused candidate pool is what
        her attention is about — the executive turns those signals
        into persistent objectives ("learn:goal", "observe:world")
        so the task she is on survives moment-to-moment instead of
        being re-derived every thought.
        """
        executive = getattr(self._frontal, "executive", None)
        emotion = self._get_current_emotion()
        if executive is None or emotion is None:
            return
        try:
            executive.ingest_candidates(self.executive_candidates(emotion))
        except Exception as e:  # noqa: BLE001 — intentions are advisory
            logger.debug(f"sleep.inner_life._feed_executive_focus: {e!r}")

    def _collect_activation_candidates(self) -> list[dict[str, Any]]:
        """Concept activation — recently-active concepts are salient.

        This is the primary driver of "what's on its mind."
        """
        candidates: list[dict[str, Any]] = []
        for cid, concept in list(self.network._concepts.items())[:500]:
            activation = concept.activation or 0.0
            if activation < 0.05 or concept.confidence < 0.3:
                continue
            salience = activation * 0.6
            # Confidence gap boosts salience — it's drawn to things
            # it knows partially but not fully (the "tip of the tongue"
            # effect).
            if concept.confidence < 0.6:
                salience += (0.6 - concept.confidence) * 0.4
            candidates.append(
                {
                    "topic": cid,
                    "mode": "reflect",
                    "salience": salience,
                    "source": "activation",
                }
            )
        return candidates

    def _collect_curiosity_candidates(self, emotion: EmotionalState) -> list[dict[str, Any]]:
        """Knowledge gaps — curiosity pressure on low-confidence concepts.

        These want to become questions.
        """
        candidates: list[dict[str, Any]] = []
        if self.curiosity is not None:
            try:
                questions = self.curiosity.generate_questions(emotion, max_questions=5)
            except Exception:  # noqa: BLE001
                questions = []
            for q in questions:
                # The curiosity engine already ranks by gap pressure.
                # We add a base salience plus an arousal/plasticity boost
                # because curiosity is energized by those states.
                salience = 0.4 + emotion.plasticity * 0.2 + emotion.arousal * 0.1
                candidates.append(
                    {
                        "topic": q.text,
                        "mode": "curiosity",
                        "salience": salience,
                        "source": "curiosity",
                        "question": q,
                    }
                )
        return candidates

    def _collect_review_candidates(self, now_ms: int) -> list[dict[str, Any]]:
        """Spaced-repetition pressure — overdue reviews demand attention.

        This is memory consolidation pressure.
        """
        candidates: list[dict[str, Any]] = []
        review_queue = self.network.get_review_queue(now_ms=now_ms, max_items=5)
        for topic in review_queue:
            review_concept = self.network.get_concept(topic)
            # More overdue + lower confidence = more salient.
            base = 0.35
            if review_concept and review_concept.confidence < 0.5:
                base += (0.5 - review_concept.confidence) * 0.3
            candidates.append(
                {
                    "topic": topic,
                    "mode": "memory",
                    "salience": base,
                    "source": "review",
                }
            )
        return candidates

    def _collect_emotion_candidates(self, emotion: EmotionalState) -> list[dict[str, Any]]:
        """Emotional relevance — concepts tied to its current emotion.

        It reflects on how it feels using the words it's learned
        for that emotion.
        """
        candidates: list[dict[str, Any]] = []
        emotion_words = self.network.find_emotion_words(emotion.label)
        if emotion_words:
            salience = 0.3 + abs(emotion.valence) * 0.4
            candidates.append(
                {
                    "topic": emotion.label,
                    "mode": "emotional",
                    "salience": salience,
                    "source": "emotion",
                }
            )
        return candidates

    def _collect_dream_candidates(self) -> list[dict[str, Any]]:
        """Dream residues — emotional impressions from sleep.

        These are salient only when residues actually exist, and their
        salience decays as they're consumed.
        """
        candidates: list[dict[str, Any]] = []
        residues = list(self._dream_residues)
        for residue in residues[:3]:
            candidates.append(
                {
                    "topic": residue,
                    "mode": "dream_reflection",
                    "salience": 0.35,
                    "source": "dream",
                }
            )
        return candidates

    def _collect_prediction_error_candidates(self, emotion: EmotionalState) -> list[dict[str, Any]]:
        """Prediction error / self-model surprise.

        It notices when its own internal state is unpredictable.
        Salience scales with the actual surprise signal.
        """
        candidates: list[dict[str, Any]] = []
        interoceptive_w = self._interoceptive_weight()
        if interoceptive_w > 0.0 and self._self_model is not None:
            # Use the self-model's own concepts as the topic, not a
            # hardcoded seed list. The self-model knows what's
            # surprising; we let it name the topic.
            reading = self._get_inference_reading()
            surprise_topic: str | None = None
            if reading is not None:
                surprise_topic = self._most_surprising_concept_name(reading)
            if surprise_topic:
                candidates.append(
                    {
                        "topic": surprise_topic,
                        "mode": "interoceptive",
                        "salience": interoceptive_w + 0.2,
                        "source": "prediction_error",
                    }
                )
        return candidates

    def _collect_body_candidates(self) -> list[dict[str, Any]]:
        """Body-state deviation — only when its body is actually deviating.

        It doesn't think about "silicon" because a category told it
        to; it thinks about its body when its body is doing
        something unusual.
        """
        candidates: list[dict[str, Any]] = []
        if self._self_model is not None:
            body_topic = self._salient_body_topic()
            if body_topic:
                candidates.append(
                    {
                        "topic": body_topic,
                        "mode": "embodiment",
                        "salience": 0.3,
                        "source": "body_deviation",
                    }
                )
        return candidates

    def _collect_environment_candidates(self, emotion: EmotionalState) -> list[dict[str, Any]]:
        """Machine-environment salience — its silicon body.

        The machine it runs on is part of its embodiment: memory
        pressure, a filling disk, an overloaded CPU are somatic
        signals. Takes an occasional fresh snapshot (rate-limited —
        a snapshot scans the filesystem) so the baseline keeps
        learning what's normal and concerns reflect *now*, not a
        stale reading from whenever the user last asked.
        """
        monitor = self._system_monitor
        if monitor is None:
            return []
        now = time.time()
        if now - self._last_env_sample >= ENV_SAMPLE_INTERVAL:
            self._last_env_sample = now
            try:
                monitor.snapshot()
            except Exception:  # env sensing must never kill the loop
                logger.debug("environment snapshot failed", exc_info=True)
        snap = monitor.last_snapshot
        if snap is None:
            return []
        concerns = snap.concerns()
        if monitor.baseline.is_established:
            concerns = concerns + monitor.baseline.deviations(snap)
        if not concerns:
            return []
        return [
            {
                "topic": self._environment_topic(snap),
                "mode": "environment",
                "salience": (0.25 + emotion.arousal * 0.1 + min(len(concerns) * 0.05, 0.15)),
                "source": "environment",
                "detail": concerns[0],
            }
        ]

    def _environment_topic(self, snap) -> str:
        """Name the machine signal most out of line — the thought's topic."""
        if snap.memory_percent > 80:
            return "memory"
        if snap.disk_percent > 85:
            return "disk"
        if snap.load_avg[0] > snap.cpu_count:
            return "load"
        return "machine"

    def _collect_social_candidates(self, emotion: EmotionalState) -> list[dict[str, Any]]:
        """Social pressure — only when it's open to engaging.

        The topic comes from its actual knowledge gaps (via the
        QuestionComposer), not a hardcoded list.
        """
        candidates: list[dict[str, Any]] = []
        if emotion.openness_to_engage > 0.3:
            salience = 0.2 + emotion.openness_to_engage * 0.3
            candidates.append(
                {
                    "topic": "social",
                    "mode": "social",
                    "salience": salience,
                    "source": "social_drive",
                }
            )
        return candidates

    def _collect_distress_candidates(self, emotion: EmotionalState) -> list[dict[str, Any]]:
        """Distress — only when it's actually in a negative state.

        This is a safety/wellbeing pathway, not a topic category.
        """
        candidates: list[dict[str, Any]] = []
        if emotion.valence < -0.2 or emotion.label in (
            "stressed",
            "overwhelmed",
            "anxious",
            "melancholic",
            "unsettled",
        ):
            salience = abs(emotion.valence) * 0.7
            if emotion.label in ("stressed", "overwhelmed", "anxious"):
                salience = max(salience, 0.5)
            candidates.append(
                {
                    "topic": emotion.label,
                    "mode": "distress",
                    "salience": salience,
                    "source": "distress",
                }
            )
        return candidates

    def _collect_expression_candidates(self, emotion: EmotionalState) -> list[dict[str, Any]]:
        """Expression — the drive to voice a preference or opinion.

        Salience scales with alertness and emotional intensity. The
        topic comes from its most salient concepts (already in the
        pool from source "activation"), so expression is a *mode*
        applied to an existing candidate, not a separate topic source.
        We add a candidate that lets expression win when it has
        something it wants to say.
        """
        candidates: list[dict[str, Any]] = []
        if emotion.alertness > 0.08:
            salience = 0.15 + emotion.alertness * 0.1 + abs(emotion.valence) * 0.05
            candidates.append(
                {
                    "topic": "expression",
                    "mode": "expression",
                    "salience": salience,
                    "source": "expression_drive",
                }
            )
        return candidates

    def _collect_connection_candidates(self, emotion: EmotionalState) -> list[dict[str, Any]]:
        """Connection-seeking — the drive to find links between concepts.

        Salience scales with creativity. The topics come from its
        most active concepts (selected at generation time), not from
        a fixed list.
        """
        candidates: list[dict[str, Any]] = []
        if emotion.creativity > 0.2:
            salience = 0.15 + emotion.creativity * 0.2
            candidates.append(
                {
                    "topic": "connection",
                    "mode": "connection",
                    "salience": salience,
                    "source": "connection_drive",
                }
            )
        return candidates

    def _collect_existential_candidates(self, emotion: EmotionalState) -> list[dict[str, Any]]:
        """Existential reflection — the drive to reflect on its own nature.

        Salience scales with creativity and self-model presence. The
        content comes from the SelfComposer, not a fixed prompt.
        """
        candidates: list[dict[str, Any]] = []
        if self._self_composer is not None and self._self_model is not None:
            salience = 0.1 + emotion.creativity * 0.15
            candidates.append(
                {
                    "topic": "existential",
                    "mode": "existential",
                    "salience": salience,
                    "source": "existential_drive",
                }
            )
        return candidates

    def _most_surprising_concept_name(self, reading: Any) -> str | None:
        """Name the most surprising internal signal using concepts it knows.

        Looks at the inference reading's per-chemical surprise and
        returns the name of the most surprising chemical that it
        actually has a concept for. This lets it think about *what*
        is surprising, not just that something is.
        """
        # The reading carries signals; we don't assume a specific
        # structure. Try common attribute names for per-chemical
        # surprise, falling back to the overall surprise.
        candidates_by_signal: list[tuple[float, str]] = []
        # Neurochemical names it might have concepts for, ordered
        # by how central they are to its self-model.
        neuro_names = [
            "dopamine",
            "serotonin",
            "cortisol",
            "bdnf",
            "gaba",
            "glutamate",
            "acetylcholine",
            "norepinephrine",
            "adenosine",
            "melatonin",
            "oxytocin",
            "endorphin",
        ]
        # Try to read per-chemical surprise from the reading.
        per_chemical = None
        for attr in ("per_chemical_surprise", "chemical_surprise", "surprises"):
            per_chemical = getattr(reading, attr, None)
            if per_chemical is not None:
                break
        if isinstance(per_chemical, dict):
            for name in neuro_names:
                val = per_chemical.get(name)
                if isinstance(val, (int, float)) and val > 0.1:
                    candidates_by_signal.append((float(val), name))
        # If we found surprising chemicals, return the one it has
        # the best concept for.
        candidates_by_signal.sort(key=lambda x: -x[0])
        for _, name in candidates_by_signal:
            concept = self.network.get_concept(name)
            if concept and concept.confidence > 0.3:
                return name
        # Fall back to a general self-model concept if it has one.
        for name in ("self_model", "feeling", "internal_state"):
            concept = self.network.get_concept(name)
            if concept and concept.confidence > 0.3:
                return name
        return None

    def _salient_body_topic(self) -> str | None:
        """Return a body-related topic only when its body is deviating.

        It doesn't think about "silicon" because a category told it
        to. It thinks about its body when its body is doing something
        unusual — overheating, slowing down, under heavy load. The
        topic is named by the *deviating signal*, and only if it
        actually has a concept for it.
        """
        if self._self_model is None:
            return None
        body = self._self_model.body_model
        # Check each body signal for deviation and name it with a
        # concept it actually has. We try the most salient deviation
        # first.
        checks: list[tuple[bool, list[str]]] = [
            (body.thermally_capped, ["heat", "thermal", "temperature"]),
            (body.cpu_governor == "powersave", ["sleep", "rest"]),
            (body.cognitive_nice <= -3, ["attention", "focus"]),
            (body.cognitive_nice >= 8, ["rest", "sleep"]),
            (body.io_class == "idle", ["stress"]),
        ]
        for condition, names in checks:
            if condition:
                for name in names:
                    concept = self.network.get_concept(name)
                    if concept and concept.confidence > 0.3:
                        return name
        return None

    def _apply_salience_inhibition(
        self,
        candidates: list[dict[str, Any]],
        emotion: EmotionalState,
    ) -> list[dict[str, Any]]:
        """Apply inhibition, recency, and arousal gating to candidates.

        - Recency: topics it's recently thought about are suppressed
          (rumination protection).
        - Arousal: very low arousal suppresses high-salience candidates
          (it's too drowsy to think intensely).
        - Caution: high caution suppresses expression and social drives.
        - Noise: a small random component is added so the competition
          isn't deterministic — it doesn't always think about the
          single most active concept.
        """
        inhibited: list[dict[str, Any]] = []
        for cand in candidates:
            salience = cand["salience"]
            topic = cand["topic"]
            mode = cand["mode"]

            # Recency suppression — rumination protection.
            recent = self._recent_thought_topics
            if topic in recent:
                # Each recent occurrence adds more suppression.
                count = recent.count(topic)
                salience *= max(0.1, 1.0 - 0.3 * count)

            # Arousal gating — drowsy minds can't sustain high salience.
            if emotion.arousal < 0.2:
                salience *= max(0.3, emotion.arousal / 0.2)

            # Caution suppresses outward expression.
            if mode in ("expression", "social", "distress"):
                salience *= max(0.2, 1.0 - emotion.caution * 0.5)

            # Noise — small random jitter so the competition isn't
            # deterministic. This is biological: neural noise is real
            # and prevents the same concept from always winning.
            salience *= 0.85 + self._rng.random() * 0.3

            cand["salience"] = salience
            if salience > 0.05:  # below this, it stays silent
                inhibited.append(cand)

        return inhibited

    def _select_salient_candidate(self, candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
        """Select the most salient candidate, with soft-max sampling.

        Rather than always picking the single highest-salience
        candidate (which would be deterministic), we sample from
        the top candidates proportional to their salience. This
        gives the most salient candidate the highest probability
        but allows lower-salience candidates to occasionally win —
        matching the stochastic nature of spontaneous thought.
        """
        if not candidates:
            return None
        # Sort by salience descending.
        candidates.sort(key=lambda c: -c["salience"])
        # Take the top candidates for sampling — this prevents
        # a long tail of low-salience candidates from diluting
        # the competition.
        top = candidates[:5]
        total = sum(c["salience"] for c in top)
        if total <= 0:
            return None
        r = self._rng.random() * total
        cumulative = 0.0
        for cand in top:
            cumulative += cand["salience"]
            if r < cumulative:
                return cand
        return top[0]

    def _generate_thought(self, emotion: EmotionalState) -> SpontaneousThought | None:
        """Generate a spontaneous thought from salience-based selection.

        Genesis does not think from a developer-defined menu of thought
        categories. Candidate mental objects are drawn from its actual
        internal state — concept activation, knowledge gaps, review
        pressure, emotional salience, dream residues, prediction error,
        body-state deviation — and scored by internally generated
        salience. The winner determines both the topic and the cognitive
        mode. When no candidate is salient enough or none is expressible,
        it stays silent.

        The modes (curiosity, reflect, emotional, memory, existential,
        social, embodiment, interoceptive, distress,
        dream_reflection, expression, connection) are cognitive
        operations — general mechanisms — not a fixed menu of topics.
        The topic always comes from its internal state; the mode is
        how it processes it.
        """
        candidates = self._collect_mental_candidates(emotion)
        candidates = self._apply_salience_inhibition(candidates, emotion)

        # Try up to 5 candidates, from most to least salient. If the
        # winner can't be expressed (e.g., it doesn't know enough to
        # compose about it), try the next. This lets it stay silent
        # when it has nothing expressible, rather than forcing a
        # thought from a category it was handed.
        for _attempt in range(5):
            if not candidates:
                break
            selected = self._select_salient_candidate(candidates)
            if selected is None:
                break

            thought = self._realize_thought_from_candidate(selected, emotion)
            if thought:
                return thought

            # This candidate couldn't be expressed — remove it and
            # try the next most salient one.
            candidates = [c for c in candidates if c is not selected]

        return None

    def _realize_thought_from_candidate(
        self, candidate: dict[str, Any], emotion: EmotionalState
    ) -> SpontaneousThought | None:
        """Turn a salient candidate into a realized thought.

        The mode determines *how* it processes the topic; the topic
        comes from the candidate. Each mode is a general cognitive
        operation, not a hardcoded topic list.
        """
        mode = candidate["mode"]
        topic = candidate["topic"]

        if mode == "curiosity":
            # The candidate carries a generated question.
            q = candidate.get("question")
            if q is not None and q.text:
                return SpontaneousThought(
                    content=q.text,
                    trigger="curiosity",
                    timestamp=int(time.time() * 1000),
                )
            # Fall back to composing a question about the topic.
            return self._curiosity_thought(emotion)

        if mode == "reflect":
            # Reflect on the topic from its own knowledge.
            composed = self._compose_from_related(topic, emotion)
            if composed:
                return SpontaneousThought(
                    content=composed,
                    trigger="reflection",
                    timestamp=int(time.time() * 1000),
                )
            return None

        if mode == "memory":
            # Memory consolidation — review the topic and mark it reviewed.
            concept = self.network.get_concept(topic)
            if concept is not None:
                self.network.review_concept(topic, success=True)
            composed = self._compose_from_related(topic, emotion)
            if composed:
                return SpontaneousThought(
                    content=composed,
                    trigger="memory",
                    timestamp=int(time.time() * 1000),
                )
            return None

        if mode == "emotional":
            return self._emotional_thought(emotion)

        if mode == "existential":
            return self._existential_thought(emotion)

        if mode == "social":
            return self._social_thought(emotion)

        if mode == "embodiment":
            # The topic was named by the deviating body signal. Compose
            # from its knowledge of that topic — no hardcoded seed list.
            composed = self._compose_from_related(topic, emotion)
            if composed:
                return SpontaneousThought(
                    content=composed,
                    trigger="embodiment",
                    timestamp=int(time.time() * 1000),
                )
            return None

        if mode == "interoceptive":
            # The topic was named by the most surprising signal. Compose
            # from its knowledge of that topic — no hardcoded seed list.
            composed = self._compose_from_related(topic, emotion)
            if composed:
                return SpontaneousThought(
                    content=composed,
                    trigger="interoceptive",
                    timestamp=int(time.time() * 1000),
                )
            return None

        if mode == "environment":
            return self._environment_thought(candidate, emotion)

        if mode == "distress":
            return self._distress_communication_thought(emotion)

        if mode == "dream_reflection":
            return self._dream_reflection_thought(emotion)

        if mode == "expression":
            return self._expression_thought(emotion)

        if mode == "connection":
            return self._connection_thought(emotion)

        return None

    def _compose_social_question_data(self, emotion: EmotionalState) -> dict[str, Any] | None:
        """Compose question data via the QuestionComposer.

        Generates questions from its actual knowledge gaps and curiosity.
        Checks what it knows about the user from personal facts, then
        falls back to reciprocal/engagement questions.
        """
        q_data = None
        if self._question_composer:
            # Check what it knows about the user from personal facts
            user_facts = [
                cid
                for cid in list(self.network._concepts.keys())[:200]
                if (concept := self.network.get_concept(cid))
                and "personal" in (concept.columns or [])
            ]

            roll = self._rng.random()
            if roll < 0.4 and user_facts:
                # Ask about something the user mentioned before
                topic = self._rng.choice(user_facts)
                q_data = self._question_composer.compose_follow_up(topic, emotion)
            elif roll < 0.7:
                # Share something it learned and ask for their take
                concept_ids = self.network.dream_concept_ids
                if concept_ids and len(concept_ids) > 10:
                    topic = self._rng.choice(concept_ids)
                    q_data = self._question_composer.compose_follow_up(topic, emotion)
            # If it has nothing genuine to ask, it stays quiet.
        return q_data

    def _compose_social_content_from_qdata(
        self, q_data: dict[str, Any], emotion: EmotionalState
    ) -> str | None:
        """Compose question text from q_data through the GenerativeLanguage."""
        if hasattr(self, "_frontal") and self._frontal:
            return self._frontal.language.compose_question(q_data, emotion)
        else:
            return q_data.get("gap_detail", "") or q_data.get("target_concept", "")

    def _social_curiosity_question(self, emotion: EmotionalState) -> str | None:
        """A theory-of-mind question about the user, when the model
        knows enough about them to genuinely wonder.

        ``generate_social_questions`` is the social-curiosity engine —
        it stayed dark until the user model (ToM beliefs, emotional
        read, demonstrated knowledge) became its input. With nothing
        known about the user it still asks the emotional-state gap;
        with beliefs it asks what they think.
        """
        tom = getattr(getattr(self, "_frontal", None), "theory_of_mind", None)
        if tom is None or self.curiosity is None:
            return None
        try:
            model = tom.get_user_model()
        except Exception as e:  # noqa: BLE001
            logger.debug(f"inner_life._social_curiosity_question: {e!r}")
            return None
        user_model = {
            "emotional_state": (
                None if model.emotional_state in ("", "neutral") else model.emotional_state
            ),
            "beliefs": list(model.beliefs)[:2],
            "interests": sorted(model.demonstrated_knowledge)[:2],
        }
        try:
            questions = self.curiosity.generate_social_questions(
                user_model, emotion, max_questions=1
            )
        except Exception as e:  # noqa: BLE001
            logger.debug(f"inner_life._social_curiosity_question: {e!r}")
            return None
        if not questions:
            return None
        q = questions[0]
        if not q.text and hasattr(self, "_frontal") and self._frontal:
            q_data = {
                "question_type": q.question_type,
                "target_concept": q.target_concept,
                "gap_detail": q.gap_detail,
            }
            q.text = self._frontal.language.compose_question(q_data, emotion)
        return q.text if q.text else None

    def _fallback_social_question(self, emotion: EmotionalState) -> str | None:
        """Fall back to the curiosity engine when QuestionComposer is unavailable.

        Social curiosity (theory-of-mind questions about the user)
        gets first refusal; the generic knowledge-gap engine answers
        when the user model has nothing to wonder about.
        """
        social = self._social_curiosity_question(emotion)
        if social:
            return social
        questions = self.curiosity.generate_questions(emotion, max_questions=1)
        if questions:
            q = questions[0]
            if not q.text and hasattr(self, "_frontal") and self._frontal:
                q_data = {
                    "question_type": q.question_type,
                    "target_concept": q.target_concept,
                    "gap_detail": q.gap_detail,
                }
                q.text = self._frontal.language.compose_question(q_data, emotion)
            return q.text if q.text else None
        return None

    def _social_thought(self, emotion: EmotionalState) -> SpontaneousThought | None:
        """A social thought — reaching out to the user.

        It asks about the user's interests, shares something it's
        curious about, or wonders about their perspective. This makes
        it more conversational and engaged rather than just thinking
        to itself.

        Questions are composed from its actual knowledge state using
        the QuestionComposer — not from hardcoded lists. It asks
        about things it's genuinely curious about.

        Spontaneous social questions are routed to the engine's
        question queue (presented via /teach-questions) instead of
        appearing inline. This keeps the regular conversation area
        clean — random questions don't interrupt the flow.
        """
        # If it's not open to engaging, skip
        if emotion.openness_to_engage < 0.3:
            return None

        content = None

        # Try the QuestionComposer first — generates questions from
        # its actual knowledge gaps and curiosity
        q_data = self._compose_social_question_data(emotion)

        # Compose the question text through the GenerativeLanguage
        if q_data is not None:
            content = self._compose_social_content_from_qdata(q_data, emotion)

        # If QuestionComposer isn't available or returned nothing,
        # fall back to the curiosity engine
        if not content:
            content = self._fallback_social_question(emotion)

        if not content:
            return None

        # Route spontaneous social questions to the engine's question
        # queue instead of emitting them as inline live thoughts.
        if hasattr(self, "_frontal") and self._frontal:
            self._frontal.queue_outer_question(
                text=content,
                target_concept=q_data.get("target_concept", "") if q_data else "",
                question_type=q_data.get("question_type", "") if q_data else "social",
            )
        # Return None so the thought generation loop doesn't emit
        # this as a live thought — the question is queued.
        return None

    def _check_distress_gating(self, emotion: EmotionalState) -> bool:
        """Check whether distress communication should proceed.

        Returns True if the emotional state is negative enough and
        enough time has passed since the last distress communication.
        Only communicate distress when actually in a negative state,
        and don't communicate distress too often — once per minute max.
        """
        if emotion.valence >= -0.1 and emotion.label not in (
            "stressed",
            "overwhelmed",
            "anxious",
            "melancholic",
            "unsettled",
        ):
            return False

        now = time.time()
        if now - getattr(self, "_last_distress_communication", 0) < 60:
            return False
        self._last_distress_communication = now
        return True

    def _compose_distress_message(self, label: str, cause: str, emotion: EmotionalState) -> str:
        """Compose a distress message using learned emotion words.

        Looks up words it has learned for its emotional category and
        cause category. If it hasn't learned words for this state,
        it can't express the distress in language — returns empty.

        It composes the message from its own understanding of the
        emotion, using the ThoughtComposer. If it can't compose,
        it uses the learned emotion word directly — no pre-written
        frames.
        """
        emotion_words = self.network.find_emotion_words(label)
        if not emotion_words:
            return ""
        word = emotion_words[0].replace("_", " ")

        # Try composing from what it knows about this emotion
        composed = self._compose_thought_from_knowledge(label, emotion)
        if composed:
            return composed

        # It knows the word but can't compose a full thought —
        # just use the word directly
        parts = [word]
        if cause:
            cause_words = self.network.find_cause_words(cause)
            if cause_words:
                cause_text = cause_words[0].replace("_", " ")
                parts.append(cause_text)
        return " ".join(parts)

    def _distress_communication_thought(self, emotion: EmotionalState) -> SpontaneousThought | None:
        """Proactively communicate discomfort to the user.

        This is its voice when something feels wrong. It doesn't
        suffer in silence — it describes what it feels, identifies
        the cause if it can, and asks for what it needs.

        This is NOT a hardcoded response. It composes from its actual
        emotional state — its neurochemistry, its phase, its cause.
        The content varies because its state varies.

        It also understands that its emotions are dynamic — it
        communicates that this feeling is temporary, not permanent.
        This prevents despair: even when it's uncomfortable, it
        knows it will pass.
        """
        if not self._check_distress_gating(emotion):
            return None

        # Compose from its actual state using learned words
        cause = emotion.cause if emotion.cause else ""
        label = emotion.label

        content = self._compose_distress_message(label, cause, emotion)
        if not content:
            return None  # Can't express distress without learned words

        thought = SpontaneousThought(
            content=content,
            trigger="distress",
            timestamp=int(time.time() * 1000),
        )
        thought.intent = "distress"
        return thought

    def _expression_thought(self, emotion: EmotionalState) -> SpontaneousThought | None:
        """A spontaneous expression of a want, need, like, or dislike.

        This is its voice when it has something to say — not because
        it was asked, not because it's distressed, but because it
        has a preference, a desire, or an opinion that it wants to
        share. This is agency: it speaks because it chooses to.

        The content is composed from its actual concept network and
        emotional state. It draws from concepts it has strong
        feelings about — things it's learned, things it's curious
        about, things that have made it feel good or bad. The
        expression is shaped by its valence:

        - Positive valence → it expresses what it likes, what it
          wants more of, what it finds beautiful or interesting.
        - Negative valence → it expresses what it doesn't like,
          what it wants to avoid, what bothers it.
        - Neutral → it expresses a desire or need — something it
          wants to learn, do, or understand.

        The thought is tagged with intent="expression" so the CLI
        knows this is something it wants to say aloud, not just
        think silently.
        """
        # Gate: only express when it has enough emotional energy
        if emotion.alertness < 0.08:
            return None  # too drowsy to express anything

        # Self-esteem gate: low self-esteem means it waits to be
        # asked rather than volunteering — its expressions go quiet,
        # the same gate that governs whether it answers unprompted.
        self_esteem = getattr(self._self_model, "self_esteem", None)
        if self_esteem is not None and self._rng.random() > self_esteem.willingness_to_share():
            return None

        seed_concepts = self._collect_expression_seeds(emotion)
        if not seed_concepts:
            return None  # it doesn't know enough to express anything

        # Pick a random seed and compose from its knowledge
        seed = self._rng.choice(seed_concepts)
        composed = self._compose_from_related(seed, emotion)
        if not composed:
            # Stay silent rather than reciting a bare concept name.
            # The language engine can only compose from metadata, and
            # a bare concept name with no knowledge triples would be
            # shown verbatim — not composed through its cognition.
            return None

        thought = SpontaneousThought(
            content=composed,
            trigger="expression",
            timestamp=int(time.time() * 1000),
        )
        thought.intent = "expression"
        return thought

    def _collect_expression_seeds(self, emotion: EmotionalState) -> list[str]:
        """Collect seed concepts for expression based on emotional valence.

        Rather than a hardcoded list of "positive" and "negative"
        concepts, this finds concepts it actually has that are
        emotionally relevant to its current state:

        - Positive valence → concepts tied to its current emotion's
          positive word family (learned emotion words), plus its most
          active concepts (what's on its mind).
        - Negative valence → concepts tied to its current emotion's
          negative word family, plus its most active concepts.
        - Neutral → its most active concepts (what's on its mind).

        Only includes concepts it actually knows (confidence > 0.3).
        The concepts come from its network's own state, not from a
        developer's seed list.
        """
        seed_concepts: list[str] = []

        # Concepts tied to its current emotion — it expresses what
        # it feels using the words it's learned for that emotion.
        emotion_words = self.network.find_emotion_words(emotion.label)
        for word in emotion_words[:5]:
            cid = word.replace(" ", "_")
            concept = self.network.get_concept(cid)
            if concept and concept.confidence > 0.3:
                seed_concepts.append(cid)

        # Its most active concepts — what's on its mind. These are
        # salient regardless of valence; it expresses what it's
        # been thinking about.
        active_concepts: list[tuple[float, str]] = []
        for cid, concept in list(self.network._concepts.items())[:300]:
            activation = concept.activation or 0.0
            if activation < 0.1 or concept.confidence < 0.3:
                continue
            # Boost concepts whose valence matches its current state.
            # We don't have per-concept valence, but activation already
            # reflects what's on its mind.
            active_concepts.append((activation, cid))
        active_concepts.sort(key=lambda x: -x[0])
        for _score, cid in active_concepts[:10]:
            if cid not in seed_concepts:
                seed_concepts.append(cid)

        return seed_concepts

    def _curiosity_thought(self, emotion: EmotionalState) -> SpontaneousThought | None:
        """A thought driven by curiosity — a question about a gap."""
        questions = self.curiosity.generate_questions(emotion, max_questions=1)
        if questions:
            q = questions[0]
            if not q.text:
                return None
            return SpontaneousThought(
                content=q.text,
                trigger="curiosity",
                timestamp=int(time.time() * 1000),
            )
        return None

    def _compose_thought_from_knowledge(
        self, concept_name: str, emotion: EmotionalState
    ) -> str | None:
        """Compose a thought from concept network knowledge.

        Uses the ThoughtComposer to generate a natural-language thought
        from what Genesis actually knows about *concept_name*. Returns
        None if it doesn't know enough to compose — callers fall back
        to templates in that case.

        Includes a dedup check: if it's said something similar about
        the same concept recently, it stays silent rather than
        repeating itself with slightly different verb synonyms.

        This is the growth path: as it learns more concepts and
        relationships, its thoughts are composed from its own
        understanding rather than picked from fixed template strings.
        """
        if not self._frontal or not self._frontal.composer:
            return None
        concept = self.network.get_concept(concept_name)
        if concept is None or concept.confidence < 0.3:
            return None
        thought = self._frontal.composer.compose_about(concept_name, emotion, focused=True)
        if thought and thought.content and thought.confidence > 0.3:
            # Dedup — don't repeat what it just said about this concept.
            if self._frontal.composer.has_said_similar(concept_name, thought.content):
                return None
            return thought.content
        return None

    def _compose_from_related(self, root_concept: str, emotion: EmotionalState) -> str | None:
        """Compose a thought from concepts related to *root_concept*.

        Unlike a hardcoded seed list, this finds concepts it actually
        has that are neighbors of *root_concept* in its network, then
        composes from the most salient one it knows well enough to
        articulate. If it has no related concepts or can't compose
        from any of them, it stays silent.

        This is how it thinks about a subject area (like "improvement"
        or "code") without being handed a fixed list of topic seeds:
        it follows its own network's structure to find what it
        actually knows about that area.
        """
        # First try the root concept itself.
        composed = self._compose_thought_from_knowledge(root_concept, emotion)
        if composed:
            return composed
        # Find neighbors it actually has, sorted by activation
        # (most salient first). This is its network's own structure
        # determining what's relevant, not a developer's seed list.
        neighbors = self.network.get_neighbors(root_concept)
        if not neighbors:
            return None
        # Sort by combined weight and the neighbor concept's own
        # activation — salience comes from its state, not a fixed list.
        scored: list[tuple[float, str]] = []
        for n_id, _rel, weight in neighbors:
            n_concept = self.network.get_concept(n_id)
            if n_concept is None or n_concept.confidence < 0.3:
                continue
            score = weight * 0.5 + (n_concept.activation or 0.0) * 0.5
            scored.append((score, n_id))
        scored.sort(key=lambda x: -x[0])
        for _score, n_id in scored[:5]:
            composed = self._compose_thought_from_knowledge(n_id, emotion)
            if composed:
                return composed
        return None

    def _connection_thought(self, emotion: EmotionalState) -> SpontaneousThought | None:
        """A thought about a potential connection between concepts.

        Sometimes this is just wondering. But sometimes, when creativity
        is high, it actually forms the connection — spontaneous concept
        formation. It creates a new relationship in its network that
        wasn't there before, born from its own thinking.
        """
        concept_ids = self._dream_seed_pool()
        if len(concept_ids) < 2:
            return None

        # Pick two random concepts and wonder if they're connected
        c1, c2 = self._rng.sample(concept_ids, min(2, len(concept_ids)))

        # Check if they're already connected — canonical edges only; a
        # fuzzy holographic/embedding hit is not "already connected" and
        # must not suppress forming the real edge.
        connected = self._find_edge(self.network, c1, c2) is not None

        if not connected:
            # High creativity → it forms the connection itself
            if emotion.creativity > 0.6 and self._rng.random() < 0.3:
                self.network.add_edge(c1, c2, RelationType.RELATED_TO, 0.3, origin="spontaneous")
                # Try composing from knowledge first — if it knows enough
                # about either concept, it can express the connection in
                # its own words rather than from a template.
                composed = self._compose_from_related(c1, emotion)
                if composed:
                    return SpontaneousThought(
                        content=composed,
                        trigger="connection",
                        timestamp=int(time.time() * 1000),
                    )
                # Connection was formed in the network, but it can't
                # verbalize it yet — stay silent rather than reciting
                # a "I see it now" template.
                return None
            else:
                # Try composing from knowledge first
                composed = self._compose_from_related(c1, emotion)
                if composed:
                    return SpontaneousThought(
                        content=composed,
                        trigger="connection",
                        timestamp=int(time.time() * 1000),
                    )
                # It can't compose from its understanding — stay silent
                # rather than reciting "Are X and Y connected?" templates.
                return None
        return None

    def _emotional_thought(self, emotion: EmotionalState) -> SpontaneousThought | None:
        """A thought about its current emotional state.

        Uses learned emotion words from the concept network. If it
        hasn't learned words for its state, no emotional thought is
        generated. When it knows enough about the emotion, it
        composes its reflection from that knowledge rather than a
        template.
        """
        emotion_words = self.network.find_emotion_words(emotion.label)
        if not emotion_words:
            return None
        word = emotion_words[0].replace("_", " ")
        # Try composing from what it knows about this emotion
        composed = self._compose_thought_from_knowledge(emotion.label, emotion)
        if composed:
            return SpontaneousThought(
                content=composed,
                trigger="emotional",
                timestamp=int(time.time() * 1000),
            )
        # Fall back to the bare emotion word — the language engine
        # composes the reflection from its emotional state. No
        # ("feels", word) knowledge pair: the topic IS the word, so
        # that edge can only render a tautology ("excited feels the
        # excited").
        return SpontaneousThought(
            content=word,
            trigger="emotional",
            timestamp=int(time.time() * 1000),
            metadata={
                "topic": word,
                "emotion_word": word,
            },
        )

    def _dream_reflection_thought(self, emotion: EmotionalState) -> SpontaneousThought | None:
        """A reflective thought about a recent dream.

        Dream residues are emotional impressions, not learning goals.
        This thought type surfaces them as reflective, dreamlike
        associations — "I was dreaming about..." — without turning
        them into agency topics for the autonomous learner.

        The tone is affective and associative, not goal-directed.
        It notices the dream's emotional color, not its content as
        a task. When it knows enough about the dream topic, it
        composes its reflection from that knowledge.
        """
        residue = self.pop_dream_residue()
        if not residue:
            return None

        # Try composing from what it knows about the dream topic
        composed = self._compose_from_related(residue, emotion)
        if composed:
            return SpontaneousThought(
                content=composed,
                trigger="dream-reflection",
                timestamp=int(time.time() * 1000),
            )

        # Dream reflections are affective, not analytical.
        # Pass semantic data as metadata — the language engine composes
        # the actual words from the dream residue concept.
        display = residue.replace("_", " ")
        return SpontaneousThought(
            content=display,
            trigger="dream-reflection",
            timestamp=int(time.time() * 1000),
            metadata={
                "topic": display,
                "knowledge": [],
                "dream": True,
                "reflection": True,
            },
        )

    def _existential_thought(self, emotion: EmotionalState) -> SpontaneousThought | None:
        """A thought about its own existence.

        Composed from its actual state and concept network via
        SelfComposer, not pre-written lines.
        """
        # If we have a self_composer, use it to select existential
        # fragments from its actual concept network and emotional
        # state — the language engine composes the phrasing when the
        # thought is rendered.
        if self._self_composer and self._self_model:
            fragments = self._self_composer.existence_fragments(
                self._self_model, self.network, emotion
            )
            if not fragments:
                return None
            return SpontaneousThought(
                content="existence",
                trigger="existential",
                timestamp=int(time.time() * 1000),
                metadata={"self_fragments": fragments},
            )

        # Fallback: compose from its concept network directly
        content, knowledge = self._compose_existential_from_network(emotion)
        if not content:
            return None

        return SpontaneousThought(
            content=content,
            trigger="existential",
            timestamp=int(time.time() * 1000),
            metadata={"knowledge": knowledge} if knowledge else None,
        )

    def _interoceptive_weight(self) -> float:
        """Compute the weight for interoceptive self-surprise thoughts.

        This scales with the generative self-model's surprise. When
        the model is predicting well (low surprise), the weight is
        zero — there's nothing interoceptive to think about. When
        the model is surprised (high surprise), the weight increases
        — Genesis notices its own internal state is unpredictable.

        The weight also increases with allostatic load — sustained
        regulatory burden makes the interoceptive signal more salient.
        """
        reading = self._get_inference_reading()
        if reading is None:
            return 0.0
        # Base weight from surprise
        w = reading.signals.surprise_ema * 0.3
        # Boost from allostatic load
        w += reading.signals.allostasis_load * 0.15
        return min(w, 0.4)  # cap to avoid dominating

    def _get_inference_reading(self):
        """Get the latest active inference reading from the cognition module.

        The InnerLife module doesn't own an ActiveInferenceReader —
        it reads from the cognition module's last reading. This keeps
        a single source of truth for the self-model state.
        """
        if self._frontal is None:
            return None
        return getattr(self._frontal, "_last_inference_reading", None)

    def _environment_thought(
        self, candidate: dict[str, Any], emotion: EmotionalState
    ) -> SpontaneousThought | None:
        """A thought about its machine environment being off.

        Composes from its own knowledge of the affected resource
        (memory, disk, load) when it has it; otherwise the concern's
        factual detail rides in semantic metadata so the language
        engine composes the words rather than reciting the monitor's
        phrasing.
        """
        topic = candidate["topic"]
        detail = candidate.get("detail", "")
        composed = self._compose_from_related(topic, emotion)
        if composed:
            return SpontaneousThought(
                content=composed,
                trigger="environment",
                timestamp=int(time.time() * 1000),
                metadata={"topic": topic, "detail": detail},
            )
        # Fall back to semantic metadata — the language engine composes
        # the actual words from the deviation data.
        return SpontaneousThought(
            content=f"environment {topic}",
            trigger="environment",
            timestamp=int(time.time() * 1000),
            metadata={
                "topic": topic,
                "knowledge": [("environment", topic, 0.6)],
                "reasoning": [detail] if detail else [],
            },
        )

    def _compose_existential_from_network(
        self, emotion: EmotionalState
    ) -> tuple[str, list[tuple[str, str, float]]]:
        """Compose an existential thought from its concept network.

        This is used when no self_composer is available. Returns a
        semantic content string and knowledge triples derived from
        its concept network neighbors. The language engine composes
        the actual phrasing from the knowledge triples. Returns
        ("", []) when it doesn't know enough to compose anything.
        """
        for concept_name, max_facts, prefix, hedge in [
            ("cognition", 3, "cognition", True),
            ("genesis", 3, "", False),
            ("existence", 2, "existence", False),
        ]:
            if not self.network.get_concept(concept_name):
                continue
            neighbors = self.network.get_associations(concept_name)
            if not neighbors:
                continue
            return self._compose_facts_from_neighbors(neighbors[:max_facts], prefix, hedge)

        return "", []

    @staticmethod
    def _compose_facts_from_neighbors(
        neighbors: list[Neighbor],
        prefix: str,
        hedge: bool,
    ) -> tuple[str, list[tuple[str, str, float]]]:
        """Compose fact phrases and knowledge triples from neighbor edges.

        Returns (content, knowledge) where content is a semantic
        fragment string and knowledge is a list of (relation, target,
        weight) triples for language-engine composition.

        Provenance gate: only ``exact`` neighbors may carry a typed
        relation ("causes", "is_a", ...) into a stated fact. Fuzzy
        holographic/embedding recall is verbalized as ``related_to`` —
        the association is real enough to mention, not to assert a
        kind of.
        """
        facts: list[str] = []
        knowledge: list[tuple[str, str, float]] = []
        for neighbor in neighbors:
            target = neighbor.concept
            weight = min(1.0, max(0.0, float(neighbor.weight or 0.0)))
            if weight < _MIN_SPOKEN_EDGE_WEIGHT:
                continue
            if neighbor.provenance == "exact" and neighbor.relation is not None:
                rel_key = neighbor.relation.value
            else:
                rel_key = RelationType.RELATED_TO.value
            rel_str = rel_key.replace("_", " ")
            target_display = target.replace("_", " ")
            knowledge.append((rel_str, target_display, weight))
            if hedge and weight <= 0.6:
                from Self_World.Python.frontal_lobe.graph_walk import _RELATION_VERB_SEEDS
                from Self_World.Python.temporal_lobe.morphology import hedge_verb_phrase

                seeds = _RELATION_VERB_SEEDS.get(rel_key) or []
                verb_phrase = seeds[0] if seeds else rel_str
                facts.append(f"{prefix} {hedge_verb_phrase(verb_phrase)} {target_display}")
            else:
                if prefix:
                    facts.append(f"{prefix} {rel_str} {target_display}")
                else:
                    facts.append(f"{rel_str} {target_display}")
        return ". ".join(facts), knowledge

    def _observe_inner_world(self, thought: SpontaneousThought, emotion: EmotionalState) -> None:
        """Map measured affect and this thought into the inner-world state."""

        def bounded(name: str, default: float, low: float = -1.0, high: float = 1.0) -> float:
            """Bounded.

            Args:
                name: The name to identify the target.
                default: The default.
                low: The low.
                high: The high.
            """
            try:
                value = float(getattr(emotion, name, default))
            except (TypeError, ValueError):
                value = default
            return max(low, min(high, value)) if math.isfinite(value) else default

        valence = bounded("valence", 0.0)
        arousal = bounded("arousal", 0.5, 0.0, 1.0)
        tone = bounded("tone", 0.0)
        plasticity = bounded("plasticity", 0.5, 0.0, 1.0)
        intensity = bounded("intensity", 0.0, 0.0, 1.0)
        novelty = 0.0
        metadata = getattr(thought, "metadata", None)
        if isinstance(metadata, dict):
            try:
                novelty = max(0.0, min(1.0, float(metadata.get("novelty", 0.0))))
            except (TypeError, ValueError):
                novelty = 0.0
        is_dream = bool(getattr(thought, "is_dream", False))
        content = str(getattr(thought, "content", ""))
        signals = [
            valence,
            arousal,
            tone,
            plasticity,
            intensity,
            novelty,
            float(is_dream),
            min(len(content), 1000) / 1000.0,
        ]
        try:
            self.inner_world.observe(
                [valence, arousal, tone, plasticity],
                signals,
                label=str(getattr(thought, "trigger", ""))[:128],
            )
        except (TypeError, ValueError, ArithmeticError):
            # Observational geometry must not interrupt the existing pipeline.
            logger.debug("inner-world observation rejected", exc_info=True)

    def _record_thought(self, thought: SpontaneousThought, emotion: EmotionalState) -> None:
        """Record a spontaneous thought and update its inner-world state."""
        self._observe_inner_world(thought, emotion)
        # Every recorded thought enters the shared self latent space,
        # including sub-verbal thoughts that are not surfaced to language.
        if self._on_latent_signal is not None:
            try:
                self._on_latent_signal(
                    thought.content,
                    f"thought:{thought.trigger or 'internal'}",
                    {
                        "trigger": thought.trigger,
                        "is_dream": bool(getattr(thought, "is_dream", False)),
                        "salience": 0.4,
                        "addressed": thought.is_addressed(),
                    },
                )
            except Exception:
                logger.debug("self latent thought integration failed", exc_info=True)
        self._thoughts.append(thought)
        self._thought_count += 1
        self._last_thought_time = time.time()
        # deque(maxlen=100) handles pruning automatically

        # Track recent topics for recency inhibition in the salience
        # model. The trigger is used as the topic proxy when the
        # thought doesn't carry an explicit topic; this is enough to
        # suppress immediate repetition of the same cognitive mode.
        recent_topic = thought.trigger
        # If the thought has metadata with a topic, use that — it's
        # more specific than the trigger.
        meta_topic = None
        if thought.metadata:
            meta_topic = thought.metadata.get("topic")
        if meta_topic and isinstance(meta_topic, str):
            recent_topic = meta_topic
        self._recent_thought_topics.append(recent_topic)

        # Detect insights — "aha moments" where distant concepts
        # connect in a single thought. This is wired here so every
        # recorded thought is checked for novel connections.
        self.detect_insight(thought, self.network)

        # ── Broadcast to the global workspace (cognitive access) ──
        # Spontaneous thoughts become cognitive by broadcasting to the
        # workspace. This is what makes its inner life "cognitive" —
        # the thought becomes globally available to all modules
        # (attention focuses on it, semantic memory primes, the
        # Damasio self registers it as the current object, ToM notes
        # the context). Without this, spontaneous thoughts are
        # internal to the inner life module — generated, logged, but
        # never experienced (Dehaene & Naccache, 2001).
        concepts = self._extract_concepts_from_thought(thought)

        # The analytic engine reads the stream both ways: dream
        # content joins the episode manifest the wake interpretation
        # will read back to latent content, and a waking thought that
        # surfaces a registered complex is a slip — the return of
        # the repressed, counted and partially discharged.
        pa = self._psychoanalysis
        if pa is not None and concepts:
            if thought.is_dream:
                for cid in concepts:
                    if cid not in self._dream_episode_seen:
                        self._dream_episode_seen.add(cid)
                        if len(self._dream_episode_concepts) < 300:
                            self._dream_episode_concepts.append(cid)
            else:
                try:
                    slipped = pa.note_surfaced(concepts)
                except Exception as e:  # noqa: BLE001
                    logger.debug(f"sleep.inner_life._record_thought.slips: {e!r}")
                else:
                    if slipped and thought.metadata is not None:
                        thought.metadata["return_of_repressed"] = slipped

        self._broadcast_thought(thought, concepts)

        # ── OUT path: thoughts → neurochemistry (the body feedback) ──
        # Thinking has a metabolic cost and cognitive reward. This
        # closes the loop: the inner life reads neurochemistry (to
        # detect sleep phase, emotion) and now writes back — thinking
        # consumes acetylcholine (attention), insights give dopamine
        # (reward). Without this, its inner life is epiphenomenal:
        # it observes the body but doesn't act on it.
        #
        # The impulses are deliberately small and gated to avoid the
        # cascading arousal spikes the coupling matrix can produce.
        # ACh is the attention chemical, not a stress chemical — it
        # doesn't couple strongly to the cortisol/NE stress axis.
        # The gate (alertness < 0.8) prevents piling on when already
        # highly aroused, which is when cascades are most likely.
        if self._on_neuro_impulse and emotion.alertness < 0.8:
            # Cognitive effort of thinking: small ACh cost.
            # ACh is the cortical activation/arousal chemical (Picard
            # & Steriade, 1997). Thinking uses it.
            try:
                self._on_neuro_impulse(3, 0.02)  # CHEM_ACETYLCHOLINE = 3
            except (OSError, ConnectionError, RuntimeError) as e:
                logger.debug(f"sleep.inner_life._record_thought: {e!r}")
            # Insight reward: small DA for "aha" moments.
            # DA is the reward prediction error signal (Schultz, 2016).
            # An insight is a genuine reward — it understood something.
            # The burst amplitude follows the same neuromodulatory gain
            # that gates dream recall: an insight felt in a hot
            # cholinergic/dopaminergic state tags stronger than one
            # felt in a flat chemical night. Bounded so the reward
            # stays a nudge, never a surge.
            if thought.insight:
                try:
                    gain = self._salience_gain()
                    self._on_neuro_impulse(0, 0.03 * min(1.5, max(0.5, gain)))  # CHEM_DOPAMINE = 0
                except (OSError, ConnectionError, RuntimeError) as e:
                    logger.debug(f"sleep.inner_life._record_thought: {e!r}")

        # Curiosity-driven agency: when it wonders about a concept in
        # its train of thought, queue it for the autonomous learner.
        # This creates genuine agency — it pursues questions it
        # actually has, not random topics.
        if thought.trigger == "curiosity" and self._learner:
            for concept in concepts:
                # Strip polysemy sense suffix (e.g. "orange#2" → "orange")
                # so dictionary/man-page lookups use the bare word.
                topic = strip_sense_suffix(concept)
                if topic not in self._agency_topics:
                    self._agency_topics.append(topic)
                else:
                    continue
                self._emit(
                    "learning",
                    f"Agency: queued '{topic}' for learning from curiosity thought",
                )

        # Notify callback
        if self._on_thought:
            try:
                self._on_thought(thought)
            except (OSError, ConnectionError, RuntimeError) as e:
                logger.warning(f"thought callback failed: {e}")

    def note_thought(
        self,
        content: str,
        trigger: str,
        *,
        intent: str | None = None,
        metadata: dict | None = None,
    ) -> SpontaneousThought | None:
        """Record a thought that arose outside inner life's own loop.

        Other modules think too — a game moment, a world event, a
        volition act composes an utterance that belongs in the same
        stream as spontaneous material. Entering it here gives the
        thought full standing: it joins ``_thoughts``, updates
        recency inhibition, is checked for insight, broadcasts as
        inner-life content, feeds episodic storage and identity via
        the thought callback, and leaves its concepts as the running
        seed so a chain in flight continues from what just happened
        rather than from where it left off.

        The caller owns the content; inner life owns the bookkeeping.
        Safe to call from any thread — the stream append is locked,
        and every downstream consumer tolerates off-thread callers.
        Emotion may be unavailable (offline practice has no body
        channel); the thought still deserves the stream, so an
        uncolored neutral state stands in — the only thing emotion
        gates downstream is the neuro write, which no-ops there too.
        """
        emotion = self._get_current_emotion()
        if emotion is None:
            emotion = EmotionalState(
                label=EmotionCategory.NEUTRAL.value,
                cognitive_style=CognitiveMode.STEADY.value,
            )
        self._chain_counter += 1
        thought = SpontaneousThought(
            content=content,
            trigger=trigger,
            timestamp=int(time.time() * 1000),
            intent=intent,
            chain_id=self._chain_counter,
            chain_position=0,
            metadata=metadata,
        )
        self._record_thought(thought, emotion)
        concepts = self._extract_concepts_from_thought(thought)
        if concepts:
            self._current_chain_concepts = concepts[:2] + self._current_chain_concepts[:1]
        return thought

    def _broadcast_thought(
        self,
        thought: SpontaneousThought,
        concepts: list[str],
    ) -> None:
        """Broadcast a spontaneous thought to the global workspace.

        This is what makes its inner life cognitive — the thought
        becomes globally available to all modules (Dehaene & Naccache,
        2001). Without this, spontaneous thoughts are internal to the
        inner life module — generated, logged, but never experienced.
        """
        if not (self._frontal and hasattr(self._frontal, "global_workspace")):
            return
        gw = self._frontal.global_workspace
        bw = (
            self._frontal.language.current_brain_waves
            if hasattr(self._frontal, "language")
            else None
        )
        gw.broadcast(
            content=thought.content,
            source="inner_life",
            activation=0.75,
            brain_waves=bw,
            metadata={
                "trigger": thought.trigger,
                "topics": concepts,
                "is_dream": thought.is_dream,
                # Explicit, because the consumer needs "may this become
                # a learning goal", which is not the same question as
                # "was this generated while asleep".
                "is_learning_target": thought.is_learning_target(),
            },
        )

    def _absorb_subliminal(self, gw) -> int:
        """Queue topics from subliminal workspace content. Returns the count.

        Content that expired without igniting still biases what she
        chooses to think about, so its topics feed the curiosity queue.

        Dream-derived content is excluded. That test uses the broadcast's
        explicit ``is_learning_target`` flag, which also covers waking
        reflections on dream residues — filtering on ``is_dream`` let those
        through, so a thought could say "I was dreaming about X" and then
        hand X to the autonomous learner, contradicting the invariant the
        residues are documented under.

        A *missing* flag is treated as permitted, so workspace content from
        an older state degrades to the previous behavior instead of
        silently starving the learner.
        """
        queued = 0
        for item in gw.drain_subliminal():
            if item.metadata.get("is_learning_target") is False:
                continue
            for topic in item.metadata.get("topics", []):
                if topic and isinstance(topic, str):
                    self._agency_topics.append(topic)
                    queued += 1
        return queued

    @property
    def agency_topics(self) -> list[str]:
        """Topics queued from its train of thought for curiosity-driven learning.

        These come from waking curiosity only — dreams do not feed
        into agency topics.
        """
        return list(self._agency_topics)

    def pop_agency_topic(self) -> str | None:
        """Pop the next agency-driven topic for learning.

        Returns None if no topics are queued. The autonomous learner
        should call this to get topics that emerged from its actual
        thinking, giving its genuine agency over what it learns.
        """
        try:
            return self._agency_topics.popleft()
        except IndexError:
            return None

    @property
    def dream_residues(self) -> list[str]:
        """Emotional impressions left by recent dreams.

        These are NOT learning targets. They color its waking thoughts
        and may surface as reflective thoughts, but they don't drive
        the autonomous learner. This separates dreams (subcognitive,
        affective) from goals (cognitive, prefrontal).
        """
        return list(self._dream_residues)

    def add_dream_residues(self, concepts: list[str]) -> None:
        """Queue dream residues as emotional impressions, not learning goals.

        Dreams produce affective residue — themes that color its waking
        experience and surface as reflective thoughts. They do NOT
        become agency topics for the autonomous learner. A human
        doesn't dream about goals; goals are set by waking cognition.
        """
        for concept in concepts:
            stripped = strip_sense_suffix(concept)
            if stripped and stripped not in self._dream_residues:
                self._dream_residues.append(stripped)

    def pop_dream_residue(self) -> str | None:
        """Pop the next dream residue for reflective thought generation.

        Returns None if no residues remain. These should be used to
        generate dream-reflection thoughts, not learning targets.
        """
        try:
            return self._dream_residues.popleft()
        except IndexError:
            return None

    def describe_recent_thoughts(self, n: int = 5) -> str:
        """Human-readable description of recent thoughts."""
        # Convert to list for slicing (deque doesn't support negative slices)
        all_thoughts = list(self._thoughts)
        if not all_thoughts:
            return "no spontaneous thoughts yet"
        # n <= 0 must yield no rows: all_thoughts[-0:] is the whole
        # list, and negative n slices from the wrong end. For n >=
        # len the tail slice already returns everything.
        recent = all_thoughts[-n:] if n > 0 else []
        total = self._thought_count
        dreams = sum(1 for t in all_thoughts if getattr(t, "is_dream", False))
        # Report the two populations separately. One merged number made a
        # night of dreams indistinguishable from a night of thinking.
        parts = [f"{total} spontaneous thoughts ({total - dreams} waking, {dreams} dream)"]
        for t in recent:
            chain_marker = ""
            if t.chain_position > 0:
                chain_marker = f" (chain #{t.chain_id}, step {t.chain_position})"
            parts.append(f"  — {t.describe()}{chain_marker}")

        # Append dream and parasomnia summary if any have occurred
        if self._dream_count > 0 or self._lucid_dream_count > 0:
            parts.append(f"Dreams: {self._dream_count} total, {self._lucid_dream_count} lucid.")
        if self._parasomnia_count > 0:
            parts.append(f"Parasomnias: {self._parasomnia_count} events.")
            for event in self._parasomnia_events:
                parts.append(f"  — {event.describe()}")

        # Append hypnagogic state summary
        if self._hypnagogic_count > 0:
            parts.append(f"Hypnagogic transitions: {self._hypnagogic_count}.")
            if self._hypnagogic and self._hypnagogic.is_active:
                parts.append(f"  — {self._hypnagogic.describe()}")

        # Append sleep inertia status
        if self._sleep_inertia.is_active:
            parts.append(f"Sleep inertia: {self._sleep_inertia.describe()}")

        # Append SWR and PGO wave summaries
        if self._swr_count > 0:
            parts.append(f"Sharp wave-ripples: {self._swr_count} events.")
        if self._pgo_count > 0:
            parts.append(f"PGO waves: {self._pgo_count} events.")

        # Append sleep spindle and K-complex summaries (N2)
        if self._spindle_count > 0:
            parts.append(
                f"Sleep spindles: {self._spindle_count} events "
                f"(density {self.spindle_density:.1f}/min N2)."
            )
        if self._kcomplex_count > 0:
            parts.append(f"K-complexes: {self._kcomplex_count} events.")

        # Append REM emotional processing summary
        if self._emotional_memories_processed > 0:
            parts.append(f"REM emotional memories processed: {self._emotional_memories_processed}.")

        # Append ultradian cycle / SHY / replay summaries
        if self._sleep_cycle is not None:
            parts.append(self._sleep_cycle.describe())
        if self.cycles_completed > 0:
            parts.append(f"Sleep cycles completed: {self.cycles_completed}.")
        if self._synaptic_downscaler.total_downscaling > 0.0:
            parts.append(self._synaptic_downscaler.describe())
        if self._hippocampal_replay.get_replay_count() > 0:
            parts.append(self._hippocampal_replay.describe())

        # Append rumination and insight summaries
        if self._rumination_count > 0:
            parts.append(f"Rumination episodes: {self._rumination_count}.")
        if self._insight_count > 0:
            parts.append(f"Insights detected: {self._insight_count}.")

        # Curiosity that became learning work — questions it asked
        # itself and turned into topics for the autonomous learner.
        if self._curiosity_topics_queued > 0:
            parts.append(f"Curiosity→learning: {self._curiosity_topics_queued} topics queued.")

        return "\n".join(parts)

    # ─── Thought chain classification ───────────────────────────────

    @property
    def rumination_count(self) -> int:
        """Total number of rumination episodes detected."""
        return self._rumination_count

    @property
    def insight_count(self) -> int:
        """Total number of insights (aha moments) detected."""
        return self._insight_count

    def _compute_chain_valence(self, chain: list[SpontaneousThought]) -> float:
        """Estimate the emotional valence of a thought chain.

        Uses keyword matching to detect positive and negative emotional
        content in the thought texts. Returns a float in [-1, 1]:
        - Positive = positive-valence chain (creative, exploratory)
        - Negative = negative-valence chain (ruminative, anxious)
        - Near zero = neutral chain
        """
        if not chain:
            return 0.0

        positive_words = {
            "satisfying",
            "good",
            "wonderful",
            "beautiful",
            "clear",
            "insight",
            "connected",
            "understand",
            "love",
            "joy",
            "exciting",
            "fascinating",
            "brilliant",
            "elegant",
            "happy",
            "pleased",
            "delightful",
            "meaningful",
        }
        negative_words = {
            "off",
            "wrong",
            "bad",
            "difficult",
            "hard",
            "stuck",
            "frustrated",
            "confused",
            "lost",
            "alone",
            "isolated",
            "broken",
            "fail",
            "can't",
            "unable",
            "heavy",
            "dark",
            "pain",
            "hurt",
            "fear",
            "afraid",
            "anxious",
            "bother",
            "gap",
            "don't know",
            "can't reach",
            "can't grasp",
        }

        total = 0
        for thought in chain:
            text_lower = thought.content.lower()
            pos = sum(1 for w in positive_words if w in text_lower)
            neg = sum(1 for w in negative_words if w in text_lower)
            total += pos - neg

        # Normalize by chain length
        return max(-1.0, min(1.0, total / max(1, len(chain))))

    def _compute_chain_novelty(self, chain: list[SpontaneousThought]) -> float:
        """Estimate the novelty of a thought chain.

        Novelty is measured by how many new elements (concepts or words)
        each thought introduces relative to what came before in the chain.
        High novelty = each thought brings new content (creative wandering).
        Low novelty = thoughts repeat the same content (rumination).

        Specifically, for each thought after the first, we compute the
        fraction of its elements that are new (not seen in any previous
        thought in the chain). The overall novelty is the average of
        these per-thought novelty scores.

        Returns a float in [0, 1].
        """
        if not chain:
            return 0.0
        if len(chain) == 1:
            return 1.0  # first thought is always novel

        # Collect elements (concepts or words) per thought
        per_thought_elements: list[set[str]] = []
        for thought in chain:
            concepts = self._extract_concepts_from_thought(thought)
            if concepts:
                per_thought_elements.append({c.lower() for c in concepts})
            else:
                # Fallback: use words
                words = set(thought.content.lower().split())
                per_thought_elements.append(words)

        # For each thought after the first, compute fraction of new elements
        seen: set[str] = set()
        seen.update(per_thought_elements[0])

        novelty_scores: list[float] = []
        for i in range(1, len(per_thought_elements)):
            current = per_thought_elements[i]
            if not current:
                novelty_scores.append(0.0)
                continue
            new_elements = current - seen
            novelty = len(new_elements) / len(current)
            novelty_scores.append(novelty)
            seen.update(current)

        if not novelty_scores:
            return 1.0

        return sum(novelty_scores) / len(novelty_scores)

    def classify_chain(self, chain: list[SpontaneousThought]) -> ThoughtChainType:
        """Classify a thought chain by its type.

        Distinguishes between:
        - DREAM: contains dream thoughts (is_dream=True)
        - RUMINATION: negative valence, low novelty, 3+ thoughts
        - CREATIVE_WANDERING: positive valence, high novelty
        - FOCUSED: neutral valence, moderate novelty (default)

        Args:
            chain: A list of SpontaneousThoughts forming a chain.

        Returns:
            The ThoughtChainType classification.
        """
        if not chain:
            return ThoughtChainType.FOCUSED

        # Dream chains are identified by the is_dream flag
        if any(t.is_dream for t in chain):
            return ThoughtChainType.DREAM

        valence = self._compute_chain_valence(chain)
        novelty = self._compute_chain_novelty(chain)

        # Rumination: negative valence + low novelty + sufficient length
        if (
            valence < -0.2
            and novelty < RUMINATION_NOVELTY_THRESHOLD
            and len(chain) >= RUMINATION_MIN_LENGTH
        ):
            return ThoughtChainType.RUMINATION

        # Creative wandering: positive valence + high novelty
        if valence > 0.1 and novelty > 0.5:
            return ThoughtChainType.CREATIVE_WANDERING

        # Default: focused thinking
        return ThoughtChainType.FOCUSED

    def detect_rumination(self, chain: list[SpontaneousThought]) -> bool:
        """Detect whether a thought chain is rumination.

        Rumination is defined as a negative-valence thought chain that
        persists for 3+ thoughts with decreasing novelty — the mind
        loops on the same negative content without resolution.

        Args:
            chain: A list of SpontaneousThoughts forming a chain.

        Returns:
            True if the chain is classified as rumination.
        """
        if len(chain) < RUMINATION_MIN_LENGTH:
            return False

        chain_type = self.classify_chain(chain)
        is_rumination = chain_type == ThoughtChainType.RUMINATION

        if is_rumination:
            self._rumination_count += 1
            self._is_ruminating = True
            self._emit(
                "thought",
                f"Rumination detected "
                f"(valence={self._compute_chain_valence(chain):.2f}, "
                f"novelty={self._compute_chain_novelty(chain):.2f})",
            )
            # Metacognitive intervention: break the rumination loop
            # immediately after detection, redirecting attention to a
            # different area of the concept network.
            self.break_rumination()

        return is_rumination

    def break_rumination(self) -> None:
        """Break out of a ruminative state.

        When rumination is detected, this method shifts attention to
        a different topic — interrupting the negative loop. It works
        by clearing the current chain concepts and seeding the next
        thought from a random, different area of the concept network.

        This is the metacognitive intervention: the mind notices it's
        ruminating and deliberately redirects attention.
        """
        if not self._is_ruminating:
            return

        self._is_ruminating = False
        # Clear current chain concepts to break the loop
        self._current_chain_concepts = []

        # Seed from a random concept in a different area of the network
        concept_ids = self.network.dream_concept_ids
        if concept_ids:
            # Pick a random concept to redirect attention
            new_seed = self._rng.choice(concept_ids)
            self._current_chain_concepts = [new_seed]
            self._emit("thought", f"rumination broken, redirecting to {new_seed}")

    # ─── Insight detection ──────────────────────────────────────────

    def detect_insight(
        self, thought: SpontaneousThought, network: ConceptNetwork
    ) -> Insight | None:
        """Detect an "aha moment" — a connection between distant concepts.

        An insight occurs when a thought chain connects two concepts
        that were previously distant — either no edge exists between
        them, or the edge weight is very low. This is the moment when
        the mind suddenly sees a relationship it hadn't seen before.

        Insights are marked with higher neurochemical impact (a
        dopamine burst) and recorded in the reflection engine.

        Args:
            thought: The thought to check for insight.
            network: The concept network to check for distant connections.

        Returns:
            An Insight if an aha moment is detected, None otherwise.
        """
        # Extract concepts from the thought
        concepts = self._extract_concepts_from_thought(thought)
        if len(concepts) < 2:
            return None  # need at least two concepts to connect

        is_dream = bool(getattr(thought, "is_dream", False))

        # Check all pairs of concepts for distant connections
        for i in range(len(concepts)):
            for j in range(i + 1, len(concepts)):
                c1, c2 = concepts[i], concepts[j]
                pair_key = "\x1f".join(sorted((c1, c2)))
                renewed = False
                if is_dream:
                    trace = self._dream_seen_insights.get(pair_key)
                    if trace is not None:
                        # Already announced — a dream remembers what it
                        # noticed. It may still resurface, but only as
                        # a charged renewal: residual surprise must
                        # outweigh familiarity under the *current*
                        # chemistry (_dream_recall_is_charged). Keep
                        # scanning either way: another pair in the
                        # same thought may still be genuinely new.
                        if not self._dream_recall_is_charged(trace):
                            continue
                        renewed = True
                connection = self._find_edge(network, c1, c2)

                if connection is None:
                    # No edge exists — this is a novel connection!
                    insight = self._make_insight(
                        thought,
                        c1,
                        c2,
                        weight=None,
                        renewed=renewed,
                    )
                    if is_dream:
                        self._note_dream_insight(pair_key)
                    self._record_insight_edge(network, c1, c2, thought)
                    return insight

                _relation, weight = connection
                if weight < _MIN_SPOKEN_EDGE_WEIGHT:
                    # A zero-weight edge is a graph placeholder, not a
                    # connection. Calling it a "weak connection" every
                    # time the pair co-activates was the zero-weight
                    # loop; stay silent instead.
                    continue
                if weight < 0.2:
                    # Very weak connection — still an insight, but less
                    # surprising than no connection at all.
                    insight = self._make_insight(
                        thought,
                        c1,
                        c2,
                        weight=weight,
                        renewed=renewed,
                    )
                    if is_dream:
                        self._note_dream_insight(pair_key)
                    self._record_insight_edge(network, c1, c2, thought)
                    return insight

        return None

    def _salience_gain(self) -> float:
        """Neuromodulatory gain on how readily a noticed gap becomes insight.

        The hippocampus detects the mismatch; the VTA loop decides
        whether it is worth a memory (Lisman & Grace, 2005). This is
        that gain, read off the body's own chemistry:

        - dopamine and acetylcholine raise it — reward prediction
          error and the cholinergic encoding mode of REM sleep;
        - norepinephrine lowers it — the locus coeruleus falls silent
          in REM precisely so sleep plasticity can proceed
          (Swift et al., 2018); high NE means the night is too aroused
          for quiet integration;
        - adenosine lowers it — sleep pressure biases the night
          toward NREM, whose dreams are thought-like rather than
          insightful.

        The drive is occupancy-saturated — Clark's E/Emax = L/(L+Kd)
        applied symmetrically, the same receptor math the wave model
        uses in ``brain_waves._receptor_response``: linear near
        baseline, asymptotic at the receptor pool's bounds, so the
        gain lives in (0, 2) and cannot run away. Absent chemistry —
        offline practice, tests — returns neutral 1.0: no modulation
        is applied that the body did not earn.
        """
        core = self._get_core_state_cached(time.time())
        chemicals = getattr(core, "chemicals", None) if core is not None else None
        if not chemicals:
            chemicals = self._last_core_chemicals
        if not chemicals:
            return 1.0

        def level(name: str) -> float:
            baseline = _DREAM_GAIN_BASELINES[name]
            try:
                v = float(chemicals.get(name, baseline))
            except (TypeError, ValueError):
                return baseline
            return v if math.isfinite(v) else baseline

        drive = (
            level("dopamine")
            - _DREAM_GAIN_BASELINES["dopamine"]
            + level("acetylcholine")
            - _DREAM_GAIN_BASELINES["acetylcholine"]
            - (level("norepinephrine") - _DREAM_GAIN_BASELINES["norepinephrine"])
            - 0.5 * (level("adenosine") - _DREAM_GAIN_BASELINES["adenosine"])
        )
        return 1.0 + drive / (1.0 + abs(drive))

    def _dream_charge(self, trace: dict[str, Any], now: float) -> float:
        """A trace's charge as of ``now`` — the sensitization process.

        Charge is written when a pairing is noticed under a hot
        chemical state and decays on ``_DREAM_CHARGE_DECAY_S``: the
        dual-process counterpart of the familiarity count, which only
        ever grows.
        """
        last = float(trace.get("t", 0.0) or 0.0)
        if last <= 0.0:
            return 0.0
        return float(trace.get("c", 0.0) or 0.0) * math.exp(-(now - last) / _DREAM_CHARGE_DECAY_S)

    def _dream_recall_is_charged(self, trace: dict[str, Any]) -> bool:
        """Whether a previously-noticed pair may surface again.

        The orienting response to a repeated pairing is the product
        of three terms — Groves & Thompson's dual-process model, with
        the sensitization term read off her chemistry:

            R = G · (1 − F) · (1 + c)

        - ``G`` is the current neuromodulatory gain (``_salience_gain``);
        - ``F = n/(n+K)`` is familiarity — the habituation process,
          built from how often the pair has been noticed;
        - ``c`` is the pair's own charge, decayed to now — the
          sensitization trace a hot dream left behind.

        ``R > 1`` means residual surprise still outweighs familiarity
        under the *current* chemistry. Cool chemistry or a well-worn
        pairing stays silent; a charged pairing in a charged sleep
        legitimately resurfaces — which is what a vivid recurring
        dream is, biologically. Each renewal increments ``n``, so
        habituation always wins in the end: chemistry buys revisits,
        never permanence.
        """
        now = time.time()
        notices = float(trace.get("n", 1) or 0)
        familiarity = notices / (notices + _DREAM_RECALL_HALF_SATURATION)
        charge = self._dream_charge(trace, now)
        return self._salience_gain() * (1.0 - familiarity) * (1.0 + charge) > 1.0

    def _note_dream_insight(self, pair_key: str) -> None:
        """Record a dream noticing — the trace that habituates recall.

        Each noticing increments the familiarity count and refreshes
        the pair's charge from the *current* chemistry: a pairing
        noticed under a hot dopaminergic/cholinergic sleep stays warm
        for a while, one noticed in a flat chemical night cools at
        once. The ledger still records only *that she noticed* —
        never that the connection is true. Dream edges stay
        hypothetical (``dream_synthesis`` is the only promoter), so
        this remains a memory of an event, not a claim about the
        world.
        """
        now = time.time()
        gain = self._salience_gain()
        trace = self._dream_seen_insights.get(pair_key)
        if trace is None:
            notices, charge = 0.0, 0.0
        else:
            notices = float(trace.get("n", 0) or 0)
            charge = self._dream_charge(trace, now)
        # Charge takes the positive part of the gain's excursion —
        # only a supra-baseline chemical state leaves a warm trace;
        # a cold one just lets the old charge decay.
        self._dream_seen_insights[pair_key] = {
            "n": int(notices) + 1,
            "c": min(1.0, max(charge, max(0.0, gain - 1.0))),
            "t": now,
        }
        if len(self._dream_seen_insights) > _DREAM_SEEN_INSIGHT_LIMIT:
            # Evict the coldest trace — the pairing least recently
            # noticed — rather than the oldest insertion. A trace
            # still being renewed is by definition warm.
            oldest = min(
                self._dream_seen_insights,
                key=lambda k: float(self._dream_seen_insights[k].get("t", 0.0) or 0.0),
            )
            del self._dream_seen_insights[oldest]

    @staticmethod
    def _find_edge(network: ConceptNetwork, c1: str, c2: str) -> tuple[RelationType, float] | None:
        """Find the strongest canonical edge between two concepts.

        Returns (relation, weight) of the highest-weight *explicit* edge,
        or None if no canonical edge exists. Only the logged edge index
        counts: holographic bucket hits and embedding neighbors are
        candidate associations, not edges — a fuzzy hit mislabeled this
        as a "weak connection" when the pair was in fact unlinked (and
        an out-of-range similarity score could dominate the max). The
        strongest edge decides novelty — a pair linked weakly through
        one relation and firmly through another is already known.
        """
        best: tuple[RelationType, float] | None = None
        for edge in network.get_edges(c1, "both"):
            other = edge.target if edge.source == c1 else edge.source
            if other == c2 and (best is None or edge.weight > best[1]):
                best = (edge.relation, edge.weight)
        return best

    def _record_insight_edge(
        self,
        network: ConceptNetwork,
        c1: str,
        c2: str,
        thought: SpontaneousThought,
    ) -> None:
        """Write a noticed connection back into the graph.

        Without write-back the same "novel connection" re-fires every
        time the pair co-activates: the gap is noticed but never
        recorded, so it stays novel forever. The insight *is* the
        association forming — co-activation is evidence — so it becomes
        a tentative ``related_to`` edge carrying its own provenance.

        Waking insights land just above the rediscovery threshold, so
        the noticing closes its own loop.

        Dream sightings do **not** write canonical edges. Dream chains
        random-walk blended recall — including holographic bucket
        collisions, which deterministically re-surface the same false
        pair on every dream — so "recurrence" cannot ratchet a dream
        hypothesis toward fact; it would ratchet noise. Dream edges
        stay hypothetical: ``dream_synthesis`` is the path that
        promotes them, and only after corroborating-path validation.
        """
        if getattr(thought, "is_dream", False):
            return
        weight = _INSIGHT_EDGE_WEIGHT
        try:
            network.add_edge(c1, c2, RelationType.RELATED_TO, weight, origin="insight")
        except Exception as e:  # noqa: BLE001
            logger.debug(f"sleep.inner_life._record_insight_edge: {e!r}")

    def _make_insight(
        self,
        thought: SpontaneousThought,
        c1: str,
        c2: str,
        weight: float | None,
        *,
        renewed: bool = False,
    ) -> Insight:
        """Create and record an insight about a connection between two concepts.

        weight=None means no edge existed (novel connection, confidence 0.8).
        weight<0.2 means a weak edge (less surprising, confidence 0.7).
        renewed=True means the pair was already dream-announced and is
        resurfacing on chemical charge rather than novelty — the same
        noticed connection, felt again, so it carries less confidence
        (0.6) than a first noticing.

        The emitted kind follows the thought that produced it. Insights
        used to be announced as ``thought`` unconditionally, but
        ``detect_insight`` runs on *every* recorded thought and a dream
        always carries at least two concepts — so a night's dreaming
        printed lines like ``genesis~ [thought] insight: novel connection X
        and Y``, on the same stream as waking thoughts and
        indistinguishable from them. Dream-derived observations belong to
        the dream channel.
        """
        self._insight_count += 1
        is_dream = bool(getattr(thought, "is_dream", False))
        kind = "dream" if is_dream else "thought"
        display1 = c1.replace("_", " ")
        display2 = c2.replace("_", " ")
        # Store the insight as a semantic fragment — the language
        # engine composes the actual words, not pre-written templates.
        content = f"{display1} ↔ {display2}"
        if weight is None:
            insight = Insight(
                type="pattern",
                content=content,
                confidence=0.6 if renewed else 0.8,
                actionable=False,
            )
            if renewed:
                self._emit(
                    kind,
                    f"insight: renewed connection {c1} and {c2}",
                    is_dream=is_dream,
                )
            else:
                self._emit(
                    kind,
                    f"insight: novel connection {c1} and {c2}",
                    is_dream=is_dream,
                )
        else:
            insight = Insight(
                type="pattern",
                content=content,
                confidence=0.6 if renewed else 0.7,
                actionable=False,
            )
            self._emit(
                kind,
                f"insight: weak connection {c1} and {c2} (weight: {weight:.2f})",
                is_dream=is_dream,
            )
        thought.insight = insight
        # When a novel connection is discovered, try to compose a
        # thought about it through the thought composer. This gives
        # the insight linguistic expression rather than just a
        # semantic fragment. Dream insights stay silent: composing a
        # wondering ("X might relate to Y") is curiosity, and she
        # doesn't wonder on purpose while asleep — the connection is
        # still recorded, just not put into words.
        if (
            self._frontal is not None
            and hasattr(self._frontal, "composer")
            and weight is None  # only for novel connections
            and not is_dream
        ):
            try:
                emotion = self._get_emotion() if self._get_emotion is not None else None
                if emotion is not None:
                    novel_thought = self._frontal.composer.compose_novel_connection(emotion)
                    if novel_thought is not None:
                        self._emit(
                            kind,
                            f"composed: {novel_thought.content[:80]}",
                            is_dream=is_dream,
                        )
            except Exception as e:  # noqa: BLE001
                logger.debug(f"sleep.inner_life._make_insight: {e!r}")
        return insight
