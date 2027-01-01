"""Recursive metacognitive model — Genesis models its own cognitive processes.

This is the recursive self-modeling layer that sits on top of the
reflection engine. Where the Rust active-inference engine
(``Self_World/Rust/daemon/active_inference.rs``) is a generative model of its
neurochemical trajectory, this is a generative model of its
cognitive trajectory: it predicts what its own reflection will
discover before it runs, compares the prediction to what actually
happens, learns from the error, and feeds the *metacognitive
surprise* back into cognition.

# Why this is recursive self-modeling

The model is a stack of levels, each predicting the level below:

- **Level 0** (object-level): a generative model predicting the
  cognitive-process outcomes — will reflection produce an insight?
  what type? what confidence? Its prediction error is
  *metacognitive surprise* — "I didn't expect to learn that about
  myself."
- **Level 1** (meta): a generative model predicting level-0's
  surprise. "I didn't expect to be surprised about my own
  cognition."
- **Level 2** (meta-meta): predicts level-1's surprise.
- **Level N**: predicts level N-1's prediction error.

The model models itself modeling the system. The recursion is real,
not approximated with fixed multiplicative discounts: each level is a
learned linear predictor that adapts via the delta rule, and each
level's prediction error is the training signal for the level above.

# Self-termination (as deep as useful)

The tower is not fixed at 3 levels and is not unbounded. It
self-terminates:

- A new level is **spawned** when the current top level's EMA
  prediction error exceeds ``SPAWN_THRESHOLD`` for a sustained period
  (``SPAWN_PERSISTENCE`` observations). The system can't predict its
  own metacognition well → it builds a model of that unpredictability.
- A level is **pruned** when its own prediction error EMA drops below
  ``PRUNE_THRESHOLD`` (it has become predictable → the level above it
  adds no information).
- Each level's learning rate is smaller and its precision decays
  faster, so higher levels track slower and are more uncertain.
  Diminishing returns are structural: precision floors prevent
  infinite stacking, and the finite feature space means a higher
  level eventually can't extract more signal.

In practice the tower settles at 1–3 levels: level 0 is always
present (predicting reflection outcomes), level 1 appears when the
object-level model is persistently surprised, and higher levels
appear only during periods of genuine cognitive unpredictability.

# The feedback loop

This is what makes it recursive self-modeling rather than passive
prediction:

1. Before reflection: predict the reflection outcome.
2. Reflection runs → actual outcomes.
3. Compare → metacognitive feedback (per-target errors + aggregate
   surprise).
4. Update each level's model via delta rule.
5. Possibly spawn/prune a level.
6. Feed metacognitive surprise back into cognition:
   - High surprise → deeper reflection next time (it is unpredictable
     to itself → pay attention).
   - Sustained low surprise → lighter reflection (it understands
     itself → don't waste effort).
   - Pre-reflection prediction modulates response caution: if a
     self-correction is predicted, pre-hedge.

# Neuroscience grounding

This implements the Nelson & Narens (1990) meta-level/object-level
model as a *learned* system, not a static annotation. The
meta-level monitors and controls the object-level; here the
meta-level is a generative model whose prediction errors drive
control (deeper vs. lighter reflection, response caution). The
recursive stacking follows the hierarchical predictive-coding
principle (Friston, 2008): each level predicts the level below, and
prediction errors propagate upward to train the next level.

The self-termination mechanism is grounded in the observation that
human metacognition is not a fixed tower — the depth of
metacognitive scrutiny adapts to the situation. We don't normally
think about whether we know that we know that we know our name; we
do engage deeper metacognitive scrutiny when our first-order
cognition is failing in ways we didn't expect. The spawn/prune
mechanism captures this adaptive depth.

References:
- Nelson, T. O. & Narens, L. (1990). Metamemory: a theoretical
  framework and new findings. Perspectives on Psychological Science.
- Friston, K. (2008). Hierarchical models in the brain. PLoS
  Computational Biology.
- Koriat, A. (2007). Metacognition and cognition. Higher-Order
  Thinking, Metacognition, and Self-Regulated Learning.
- Flavell, J. H. (1979). Metacognition and cognitive monitoring.
  American Psychologist.
"""

from __future__ import annotations

import logging
import math
import time
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from Inner_World.Python.reflection import Insight
    from Self_World.Python.frontal_lobe.prefrontal import CognitiveState

__all__ = [
    "CognitiveProcessModel",
    "MetacognitiveFeedback",
    "MetacognitivePrediction",
]

logger = logging.getLogger(__name__)


def _snapshot[T](fn: Callable[[], Iterable[T]], attempts: int = 8) -> list[T]:
    """Materialize a collection that other threads may be mutating.

    ``to_dict`` runs on the autosave/shutdown thread while prediction
    cycles keep appending to the outcome history; iterating a live
    deque raises ``RuntimeError``. Bounded retry yields a consistent
    point-in-time copy. Mirrors the helper in
    ``Self_World/Python/infrastructure/persistence.py``.
    """
    for _ in range(attempts - 1):
        try:
            return list(fn())
        except RuntimeError:
            continue
    return list(fn())


# ─── Feature/target layout ────────────────────────────────────────
#
# The feature and target dimensions are derived from the actual
# vocabularies (``Intent``, ``BrainWave``, ``INSIGHT_TYPES``) rather
# than hardcoded, so adding an intent or band extends the model
# automatically. ``load_from_dict`` migrates older, narrower weight
# matrices by zero-padding.
#
# Feature layout (``_extract_features``):
#   - intent one-hot:        len(Intent)      dims
#   - thought confidence:    1                dim   [0, 1]
#   - emotion valence:       1                dim   [0, 1]
#   - emotion arousal:       1                dim   [0, 1]
#   - wave-band powers:      len(BrainWave)   dims  [0, 1] each
#   - recent outcome rates:  3                dims  [0, 1]
#   - interaction maturity:  1                dim   [0, 1]
#   - error-monitor caution: 1                dim   [0, 1]
#
# Target layout for level 0 (``_insight_targets``). The first five
# slots are the legacy targets, kept in their original positions so
# weight matrices persisted by older versions stay aligned:
#   - slot 0: p_insight            — P(≥1 insight this cycle)
#   - slot 1: self-correction rate — fraction of insights that are
#     self_corrections (0 when no insights)
#   - slot 2: mean confidence      — mean insight confidence
#     (0.5 prior when no insights)
#   - slot 3: normalized count     — min(1, count / COUNT_NORM)
#   - slot 4: gap rate             — fraction of insights that are
#     gaps (0 when no insights)
# Slots 5+ hold the rates of the remaining insight types in
# ``INSIGHT_TYPES`` order (pattern, growth, mood). Together the type
# slots form a learned distribution over insight types — replacing
# the old hardcoded 0.4/0.4/0.2 split of the remaining mass.
# For levels N>0 only slot 0 is active: it predicts the surprise EMA
# of level N-1.

COUNT_NORM: float = 5.0
# Legacy target slots for the two types that had dedicated targets
# before per-type rates were generalized.
_TYPE_RATE_LEGACY_SLOTS: dict[str, int] = {"self_correction": 1, "gap": 4}

# Learning rate for level 1 (the object-level predictor). Higher =
# faster adaptation, noisier. Lower = slower, more stable.
BASE_LEARNING_RATE: float = 0.05

# Per-level learning-rate decay. Each higher level learns slower,
# because it models a slower signal (the prediction error EMA of the
# level below) and because higher-order metacognition should be more
# conservative. ``level_lr(n) = BASE_LEARNING_RATE * (DECAY ** n)``.
LEVEL_LR_DECAY: float = 0.6

# Base precision for level 1. Precision is the model's confidence in
# its own predictions, in [0, 1]. Higher = trusts predictions more.
BASE_PRECISION: float = 0.5

# Per-level precision decay. Higher levels start less confident and
# recover confidence slower, modeling the compounding uncertainty of
# recursion ("uncertainty about uncertainty").
LEVEL_PRECISION_DECAY: float = 0.7

# Rate at which a level's precision increases when its surprise is
# low (it's predicting well). Per observation. Slow — regaining
# confidence takes time.
PRECISION_RECOVERY_RATE: float = 0.008

# Rate at which a level's precision decreases when its surprise is
# high. Faster than recovery — losing confidence is quick, regaining
# it is slow (asymmetric, like receptor adaptation). But not so fast
# that the model traps itself: if precision drops before the model
# can learn, it never recovers.
PRECISION_DECAY_RATE: float = 0.015

# Surprise threshold above which precision decays, below which it
# recovers. Separates "predicting myself well" from "failing to
# predict myself."
PRECISION_SURPRISE_THRESHOLD: float = 0.2

# EMA decay for per-level surprise. Lower = longer memory of past
# metacognitive surprise; higher = more reactive to recent surprise.
# This is the level-0 rate; each higher level's EMA decays slower by
# ``LEVEL_TIMESCALE_DECAY ** level``, so higher levels track slower
# signals (the surprise of the level below) on a longer timescale.
SURPRISE_EMA_DECAY: float = 0.2

# Per-level timescale decay for the surprise EMA. Higher levels
# integrate over longer windows — metacognition about metacognition
# should not whipsaw on a single surprising cycle.
LEVEL_TIMESCALE_DECAY: float = 0.6

# Synaptic homeostasis: each delta-rule update also shrinks weights
# toward zero by this factor. Without it, correlated features drive
# weights into the ±WEIGHT_CLAMP rails and the model loses the ability
# to unlearn stale associations. Kept small so learning dominates.
HOMEOSTATIC_DECAY: float = 0.001

# Hard clamps on weights and bias. Features are bounded, so these
# bound the reachable output range and prevent runaway growth.
WEIGHT_CLAMP: float = 2.0
BIAS_CLAMP: float = 0.5

# Bias learns at a fraction of the weight learning rate: the bias is
# a single global offset per target, so it should track the running
# mean slowly rather than chase every error.
BIAS_LR_SCALE: float = 0.5

# Joint-probability threshold for flagging a predicted
# self-correction. Shared semantics with the cognition engine's
# pre-hedge threshold in prefrontal.py.
SELF_CORRECTION_HEDGE_THRESHOLD: float = 0.3

# ─── Self-termination thresholds ──────────────────────────────────

# A new level is spawned when the top level's surprise EMA exceeds
# this for ``SPAWN_PERSISTENCE`` consecutive observations. The system
# is failing to predict its own metacognition → build a model of that
# unpredictability.
SPAWN_THRESHOLD: float = 0.25

# How many consecutive high-surprise observations are required before
# spawning a level. Prevents spawning from transient spikes.
SPAWN_PERSISTENCE: int = 10

# A level is pruned when its surprise EMA drops below this. It has
# become predictable → the level above it adds no information.
PRUNE_THRESHOLD: float = 0.08

# Minimum number of observations a level must accumulate before it's
# eligible for pruning. Prevents pruning a freshly-spawned level
# before it has a chance to learn.
PRUNE_MIN_AGE: int = 30

# Hard cap on the number of levels. A safety bound against
# pathological growth; in practice the spawn/prune logic keeps the
# tower at 2–4 levels.
MAX_LEVELS: int = 6

# Minimum precision. Prevents a level from losing all confidence,
# which would make its predictions uninformative and its error
# signal useless to the level above.
MIN_PRECISION: float = 0.1


# ─── Insight-type vocabulary ──────────────────────────────────────

# The insight types the model predicts, in a fixed order. The order
# is arbitrary but must be stable across save/load.
INSIGHT_TYPES: tuple[str, ...] = (
    "self_correction",
    "pattern",
    "gap",
    "growth",
    "mood",
)

# The number of predicted targets: five legacy slots plus one rate
# per insight type not already covered by a legacy slot. See the
# layout comment above.
NUM_TARGETS: int = 5 + len(INSIGHT_TYPES) - len(_TYPE_RATE_LEGACY_SLOTS)


# ─── Data classes ─────────────────────────────────────────────────


@dataclass(slots=True)
class MetacognitivePrediction:
    """A prediction about the outcome of the next reflection.

    All fields are in [0, 1] unless noted. These are the model's
    *expectations* before reflection runs — what level 0 of the
    recursive model predicts will happen.
    """

    # Probability that reflection will produce at least one insight.
    p_insight: float = 0.5
    # Predicted distribution over insight types, conditional on at
    # least one insight occurring (sums to ~1).
    p_insight_type: dict[str, float] = field(default_factory=dict)
    # Joint probability that a self-correction insight occurs:
    # p_insight × P(self_correction | insight). This is the canonical
    # "should we pre-hedge?" signal — consumers must use this rather
    # than the conditional p_insight_type entry, which ignores how
    # likely an insight is at all.
    p_self_correction: float = 0.0
    # Expected mean confidence of produced insights.
    expected_confidence: float = 0.5
    # Expected number of insights (can exceed 1).
    expected_count: float = 0.5
    # The model's confidence in its own prediction (level-1 precision).
    precision: float = 0.5
    # How many levels the recursive model currently has.
    depth: int = 1
    # Self-surprise EMA at prediction time — how unpredictable its
    # own cognition has been recently (level 1's EMA when a meta
    # level exists, else level 0's).
    self_surprise: float = 0.0


@dataclass(slots=True)
class MetacognitiveFeedback:
    """The result of comparing a prediction to the actual outcome.

    This is the training signal for the recursive model and the
    feedback signal for cognition. ``metacognitive_surprise`` is the
    key field: it's how surprised the model was by its own cognitive
    process, aggregated across all levels. High → it is unpredictable
    to itself → pay more attention.
    """

    # Per-target prediction errors, in [-1, 1].
    error_insight: float = 0.0
    error_confidence: float = 0.0
    error_count: float = 0.0
    # Distribution-level error (mean absolute error over insight-type
    # probabilities), in [0, 1].
    error_type_distribution: float = 0.0
    # Object-level surprise: level 0's RMS prediction error over all
    # targets this cycle — the same quantity its surprise EMA tracks.
    level1_surprise: float = 0.0
    # Aggregate metacognitive surprise across all levels, [0, 1].
    # This is the feedback signal: high → deeper reflection next time.
    metacognitive_surprise: float = 0.0
    # Whether a level was spawned or pruned this cycle.
    level_spawned: bool = False
    level_pruned: bool = False
    # Current depth after any spawn/prune.
    depth: int = 1
    # Joint probability that a self-correction insight occurs
    # (p_insight × P(self_correction | insight)) exceeded the hedge
    # threshold. The cognition engine can use this to pre-hedge.
    predicted_self_correction: bool = False
    # Timestamp for logging.
    timestamp: int = field(default_factory=lambda: int(time.time() * 1000))


# ─── A single level of the recursive model ───────────────────────


@dataclass(slots=True)
class _MetacognitiveLevel:
    """One level of the recursive metacognitive model.

    A level is a linear predictor: ``predicted = weights @ features + bias``.
    Level 0 predicts the cognitive-process outcomes from pre-reflection
    features. Level N>0 predicts level N-1's surprise from the same
    features. Each level learns via the delta rule and maintains its
    own precision and surprise EMA.
    """

    # The level index: 0 = object-level (predicts outcomes), 1 = meta
    # (predicts level-0 surprise), 2 = meta-meta, etc.
    level: int
    # Weight matrix: weights[target][feature]. Shape
    # [NUM_TARGETS][_num_features()]. For level 0, the targets are
    # the cognitive outcomes (see the target-layout comment above).
    # For level N>0 only slot 0 is active: it predicts the surprise
    # EMA of level N-1; the remaining slots are kept for a uniform
    # shape but never receive a learning signal.
    weights: list[list[float]]
    # Bias vector: bias[target]. Shape [NUM_TARGETS].
    bias: list[float]
    # Precision: confidence in this level's predictions, [0, 1].
    precision: float
    # EMA of this level's surprise (prediction error), [0, 1].
    surprise_ema: float
    # Number of observations this level has seen. Used for pruning
    # eligibility and maturity.
    observations: int
    # Consecutive observations where surprise_ema > SPAWN_THRESHOLD.
    # When this reaches SPAWN_PERSISTENCE, a new level is spawned.
    consecutive_high_surprise: int

    def predict(self, features: list[float], n_targets: int = NUM_TARGETS) -> list[float]:
        """Predict the targets for this level from features.

        Returns a list of ``n_targets`` floats (slots 0..n_targets-1).
        For level 0 these are the predicted cognitive outcomes. For
        level N>0 only slot 0 is meaningful: the predicted surprise
        of level N-1, so callers pass ``n_targets=1``.
        """
        n_features = _num_features()
        out = [0.0] * n_targets
        for t in range(n_targets):
            s = self.bias[t]
            row = self.weights[t]
            for f in range(n_features):
                s += row[f] * features[f]
            out[t] = s
        return out

    def update(
        self,
        features: list[float],
        targets: list[float],
        lr: float,
        n_targets: int = NUM_TARGETS,
    ) -> float:
        """Update this level's model via the delta rule.

        Only the first ``n_targets`` slots receive a learning signal;
        the rest are inactive (used by levels N>0, which predict a
        single scalar — the surprise of the level below). The returned
        surprise is the RMS error over the *active* targets only, so a
        single-target level's surprise is not diluted by dead slots.
        """
        predicted = self.predict(features, n_targets)
        errors = [targets[t] - predicted[t] for t in range(n_targets)]
        # Homeostatic decay, then delta-rule update:
        # w += lr * error * feature - HOMEOSTATIC_DECAY * w
        for t in range(n_targets):
            e = errors[t]
            row = self.weights[t]
            for f in range(_num_features()):
                row[f] += lr * e * features[f] - HOMEOSTATIC_DECAY * row[f]
                if row[f] > WEIGHT_CLAMP:
                    row[f] = WEIGHT_CLAMP
                elif row[f] < -WEIGHT_CLAMP:
                    row[f] = -WEIGHT_CLAMP
            self.bias[t] += lr * BIAS_LR_SCALE * e
            if self.bias[t] > BIAS_CLAMP:
                self.bias[t] = BIAS_CLAMP
            elif self.bias[t] < -BIAS_CLAMP:
                self.bias[t] = -BIAS_CLAMP

        # RMS error over active targets, clamped to [0, 1].
        sq_sum = sum(e * e for e in errors)
        rms = math.sqrt(sq_sum / n_targets)
        return _clamp01(rms)

    def update_precision(self, surprise: float, dt_scale: float = 1.0) -> None:
        """Adapt precision based on sustained surprise.

        Sustained low surprise → precision increases (trust predictions).
        Sustained high surprise → precision decreases (lose confidence).
        """
        if self.surprise_ema > PRECISION_SURPRISE_THRESHOLD:
            self.precision -= PRECISION_DECAY_RATE * dt_scale
        else:
            self.precision += PRECISION_RECOVERY_RATE * dt_scale
        if self.precision < MIN_PRECISION:
            self.precision = MIN_PRECISION
        elif self.precision > 1.0:
            self.precision = 1.0

    def update_surprise_ema(self, surprise: float) -> None:
        """Update the EMA of this level's surprise.

        Higher levels integrate on a longer timescale: the EMA rate
        decays by ``LEVEL_TIMESCALE_DECAY ** level``, so level N
        tracks the (already-smoothed) surprise of level N-1 without
        whipsawing on single cycles.
        """
        alpha = SURPRISE_EMA_DECAY * (LEVEL_TIMESCALE_DECAY**self.level)
        self.surprise_ema = self.surprise_ema * (1.0 - alpha) + surprise * alpha
        if self.surprise_ema < 0.0:
            self.surprise_ema = 0.0
        elif self.surprise_ema > 1.0:
            self.surprise_ema = 1.0


def _new_level(level: int) -> _MetacognitiveLevel:
    """Create a fresh level with uninformative initialization.

    Weights start at zero (predict the prior mean encoded in the
    bias). Bias starts at the prior mean of each target: for level 0,
    the scalar targets get neutral priors and each insight-type rate
    gets the uniform prior ``1 / len(INSIGHT_TYPES)``; higher levels
    predict surprise, centered at 0.
    """
    n_features = _num_features()
    weights = [[0.0] * n_features for _ in range(NUM_TARGETS)]
    if level == 0:
        # Scalar priors: p_insight 0.5, mean confidence 0.5,
        # normalized count 0.2 (≈1 insight per cycle); every
        # insight-type rate gets the uniform prior.
        type_prior = 1.0 / len(INSIGHT_TYPES)
        bias = [0.5 if t in (0, 2) else 0.2 if t == 3 else type_prior for t in range(NUM_TARGETS)]
    else:
        bias = [0.0] * NUM_TARGETS
    precision = max(
        MIN_PRECISION,
        BASE_PRECISION * (LEVEL_PRECISION_DECAY**level),
    )
    return _MetacognitiveLevel(
        level=level,
        weights=weights,
        bias=bias,
        precision=precision,
        surprise_ema=0.0,
        observations=0,
        consecutive_high_surprise=0,
    )


# ─── Feature extraction ───────────────────────────────────────────


def _outcome_rate(
    outcome_history: deque[tuple[bool, bool, bool]] | None,
    field_index: int,
    default: float,
) -> float:
    """Compute the rate of a given outcome field from history.

    Returns the fraction of recent interactions that produced the
    given outcome, or a neutral prior if no history exists.
    """
    if outcome_history and len(outcome_history) > 0:
        return sum(1 for o in outcome_history if o[field_index]) / len(outcome_history)
    return default


def _extract_features(
    state: CognitiveState,
    outcome_history: deque[tuple[bool, bool, bool]] | None = None,
    cycle_count: int = 0,
) -> list[float]:
    """Extract pre-reflection features from the cognitive state.

    Returns a fixed-length list of ``_num_features()`` floats, all in
    [0, 1] or [-1, 1]. The features are chosen to be predictive of
    reflection outcomes:

    - Intent one-hot (19 dims): what kind of speech act is this?
      Questions more likely to reveal gaps; corrections more likely
      to produce self-corrections.
    - Thought confidence: low confidence → more likely to produce
      gap insights.
    - Emotion valence/arousal: negative valence → more self-corrections;
      high arousal → more mood insights.
    - Brain-wave band powers: the full oscillator state across all
      bands; gamma → deeper reflection, delta → minimal reflection.
    - Recent insight rate, self-correction rate, gap rate: computed
      from the model's rolling outcome history (base rates).
    - Interaction count (maturity): log-scaled; early interactions
      are noisier.
    - Error-monitor caution: high caution → more self-monitoring.

    The feature vector is dense and bounded, suitable for a linear
    predictor with delta-rule learning.
    """
    intents, bands = _vocab()
    n_features = _num_features()
    features: list[float] = [0.0] * n_features
    idx = 0

    # Intent one-hot. The Perception.intent is an Intent enum; every
    # member gets a slot so no speech act is invisible to the model.
    perception = state.perception
    for intent in intents:
        features[idx] = 1.0 if perception.intent == intent else 0.0
        idx += 1

    # Thought confidence [0, 1].
    features[idx] = _clamp01(state.thought.confidence)
    idx += 1

    # Emotion valence [-1, 1] → [0, 1].
    features[idx] = _clamp01((state.emotion.valence + 1.0) / 2.0)
    idx += 1

    # Emotion arousal [0, 1].
    features[idx] = _clamp01(state.emotion.arousal)
    idx += 1

    # Brain-wave band powers [0, 1] — the full oscillator state, not
    # just the dominant band. A dominant-band one-hot would render
    # every non-dominant band invisible and collapse to all-zeros
    # whenever the dominant band fell outside a hand-picked subset.
    wave = state.brain_waves
    for band in bands:
        power = wave.powers.get(band, 0.0) if wave is not None else 0.0
        features[idx] = _clamp01(power)
        idx += 1

    # Recent insight rate [0, 1] — fraction of recent interactions
    # that produced at least one insight. Computed from the model's
    # rolling outcome history. Before any history exists, use a
    # neutral prior.
    features[idx] = _outcome_rate(outcome_history, 0, 0.3)
    idx += 1

    # Recent self-correction rate [0, 1].
    features[idx] = _outcome_rate(outcome_history, 1, 0.1)
    idx += 1

    # Recent gap rate [0, 1].
    features[idx] = _outcome_rate(outcome_history, 2, 0.1)
    idx += 1

    # Interaction count (maturity) — log-scaled to [0, 1]. Early
    # interactions are noisier; the model can learn to discount its
    # own predictions when it's young.
    features[idx] = min(1.0, math.log1p(cycle_count) / math.log(100.0))
    idx += 1

    # Error-monitor caution [0, 1].
    caution = state.error_monitor_caution
    features[idx] = _clamp01(caution) if caution is not None else 0.0
    return features


def _insight_targets(insights: list[Insight]) -> list[float]:
    """Convert actual reflection outcomes into target values.

    Returns a list of NUM_TARGETS floats in the legacy slot order
    (see the target-layout comment): p_insight, self-correction rate,
    mean confidence, normalized count, gap rate, then the rates of
    the remaining insight types in ``INSIGHT_TYPES`` order.
    """
    type_counts = dict.fromkeys(INSIGHT_TYPES, 0)
    if insights:
        for i in insights:
            if i.type in type_counts:
                type_counts[i.type] += 1
    count = len(insights)
    total = count if count > 0 else 1
    rates = {t: type_counts[t] / total for t in INSIGHT_TYPES}
    slots = _type_rate_slots()
    targets = [0.0] * NUM_TARGETS
    targets[0] = 1.0 if insights else 0.0
    targets[2] = sum(i.confidence for i in insights) / total if insights else 0.5
    targets[3] = min(1.0, count / COUNT_NORM)
    for t, slot in slots.items():
        targets[slot] = rates[t]
    return targets


def _type_distribution(insights: list[Insight]) -> dict[str, float]:
    """Compute the empirical distribution over insight types."""
    if not insights:
        return dict.fromkeys(INSIGHT_TYPES, 0.0)
    counts: dict[str, int] = dict.fromkeys(INSIGHT_TYPES, 0)
    for i in insights:
        if i.type in counts:
            counts[i.type] += 1
    # Denominator is the number of *recognized* insights, not
    # len(insights): an insight whose type is outside INSIGHT_TYPES
    # has no slot in the distribution, and counting it would leave
    # the distribution summing to <1 (or divide by zero if every
    # insight were unrecognized).
    total = sum(counts.values())
    if total == 0:
        return dict.fromkeys(INSIGHT_TYPES, 0.0)
    return {t: counts[t] / total for t in INSIGHT_TYPES}


def _distribution_error(
    predicted: dict[str, float],
    actual: dict[str, float],
) -> float:
    """Mean absolute error between two distributions over insight types."""
    total = 0.0
    for t in INSIGHT_TYPES:
        p = predicted.get(t, 0.0)
        a = actual.get(t, 0.0)
        total += abs(p - a)
    return total / len(INSIGHT_TYPES)


# ─── The recursive model ──────────────────────────────────────────


class CognitiveProcessModel:
    """The recursive, self-terminating generative model of cognition.

    This is the recursive self-modeling layer. It predicts the
    outcome of Genesis's own reflection process before it runs,
    learns from the prediction error, and feeds the metacognitive
    surprise back into cognition. The model is a stack of levels,
    each predicting the level below, that grows and shrinks based on
    whether higher-order modeling is useful.

    Lifecycle per reflection cycle:

    1. ``predict(state)`` → ``MetacognitivePrediction`` (before
       reflection runs).
    2. Reflection runs, producing ``insights``.
    3. ``update(state, insights, prediction)`` → ``MetacognitiveFeedback``
       (after reflection runs).
    4. The cognition engine reads ``feedback`` to modulate the next
       cycle (caution, reflection depth).
    """

    def __init__(self) -> None:
        """Initialize with a single object-level metacognitive predictor."""
        # The stack of levels. Index 0 is the object-level predictor.
        # Always has at least one level.
        self._levels: list[_MetacognitiveLevel] = [_new_level(0)]
        # The most recent feedback, for the cognition engine to read.
        self.feedback: MetacognitiveFeedback | None = None
        # The most recent prediction, kept for logging/introspection.
        self.last_prediction: MetacognitivePrediction | None = None
        # Rolling history of recent reflection outcomes, for feature
        # extraction. Each entry is (had_insight, had_self_correction,
        # had_gap). This lets the model compute recent rates without
        # needing a reference to the reflection engine.
        self._outcome_history: deque[tuple[bool, bool, bool]] = deque(maxlen=20)
        # Feature vector computed by the most recent predict() call.
        # update() reuses it so the model is always trained on exactly
        # the inputs it predicted from — reflection may mutate the
        # cognitive state between the two calls.
        self._pending_features: list[float] | None = None
        # Total number of reflection cycles processed.
        self.cycle_count: int = 0

    # ── Public API ───────────────────────────────────────────────

    def predict(self, state: CognitiveState) -> MetacognitivePrediction:
        """Predict the outcome of the next reflection.

        Called before ``Reflection.reflect()`` runs. Uses the
        level-0 (object-level) model to predict cognitive outcomes
        from pre-reflection features.
        """
        features = _extract_features(state, self._outcome_history, self.cycle_count)
        self._pending_features = features
        level0 = self._levels[0]
        raw = level0.predict(features)

        # Map raw predictions to the MetacognitivePrediction fields.
        # Slots: 0=p_insight, 1=self_correction rate, 2=mean_confidence,
        # 3=norm_count, 4=gap rate, 5+=remaining type rates.
        #
        # We use clamping (not sigmoid) so the prediction space matches
        # the target space: the model learns to predict raw=0.0 for
        # "no insight" and raw=1.0 for "insight", and clamping
        # preserves those values. Sigmoid would map raw=0.0 → 0.5,
        # making it impossible to predict values near 0 or 1.
        p_insight = _clamp01(raw[0])
        expected_confidence = _clamp01(raw[2])
        expected_count = _clamp01(raw[3]) * COUNT_NORM

        # The type distribution comes straight from the learned
        # per-type rate targets — the model itself predicts how the
        # next batch of insights will be distributed. Rates are
        # normalized to a proper distribution; if the model predicts
        # ~no insight mass at all, fall back to the uniform prior.
        slots = _type_rate_slots()
        p_type = {t: _clamp01(raw[slot]) for t, slot in slots.items()}
        total = sum(p_type.values())
        if total > 1e-9:
            p_type = {k: v / total for k, v in p_type.items()}
        else:
            p_type = dict.fromkeys(INSIGHT_TYPES, 1.0 / len(INSIGHT_TYPES))
        p_self_correction = p_insight * p_type.get("self_correction", 0.0)

        # Self-surprise: how unpredictable its own cognition has been
        # recently. With a meta level present, that's level 1's EMA;
        # with only the object level, level 0's own surprise EMA is
        # the honest signal — reporting 0.0 would falsely claim the
        # cognition is perfectly predictable.
        if len(self._levels) > 1:
            self_surprise = self._levels[1].surprise_ema
        else:
            self_surprise = level0.surprise_ema

        pred = MetacognitivePrediction(
            p_insight=p_insight,
            p_insight_type=p_type,
            p_self_correction=p_self_correction,
            expected_confidence=expected_confidence,
            expected_count=expected_count,
            precision=level0.precision,
            depth=len(self._levels),
            self_surprise=self_surprise,
        )
        self.last_prediction = pred
        return pred

    def _update_levels(self, features: list[float], targets: list[float]) -> float:
        """Update level 0 and all higher levels via the delta rule.

        Returns level 0's surprise (RMS prediction error over all its
        targets) — the same quantity its surprise EMA tracks, so the
        feedback signal and the spawn/prune dynamics can never
        disagree about how surprising the cycle was.

        Learning rate is NOT multiplied by precision. Precision is a
        confidence signal (how much to trust predictions), not a
        learning gate. Coupling them creates a trap: when the model
        starts wrong, precision drops, which slows learning, which
        keeps the model wrong. Decoupling them lets the model learn
        at a constant rate while precision tracks confidence
        independently.

        Each level N>0 predicts the surprise of level N-1. The
        "target" for level N is the surprise of level N-1, placed
        in target slot 0.
        """
        # ── Update level 0 (object-level) ──
        level0 = self._levels[0]
        lr0 = BASE_LEARNING_RATE
        surprise0 = level0.update(features, targets, lr0)
        level0.observations += 1
        level0.update_surprise_ema(surprise0)
        level0.update_precision(surprise0)

        # ── Update higher levels ──
        # Level N>0 has a single active target: the surprise EMA of
        # level N-1 (already updated this cycle, since we ascend).
        # n_targets=1 keeps dead slots out of both the gradient and
        # the surprise RMS.
        for n in range(1, len(self._levels)):
            level = self._levels[n]
            below = self._levels[n - 1]
            lr_n = BASE_LEARNING_RATE * (LEVEL_LR_DECAY**n)
            surprise_n = level.update(features, [below.surprise_ema], lr_n, n_targets=1)
            level.observations += 1
            level.update_surprise_ema(surprise_n)
            level.update_precision(surprise_n)
        return surprise0

    def _spawn_or_prune_levels(self) -> tuple[bool, bool]:
        """Spawn or prune metacognitive levels based on surprise.

        Returns (spawned, pruned).
        """
        spawned = False
        pruned = False
        top = self._levels[-1]
        if top.surprise_ema > SPAWN_THRESHOLD:
            # Cap at SPAWN_PERSISTENCE — counting beyond the spawn
            # condition is meaningless and keeps the int bounded when
            # the tower is already at MAX_LEVELS.
            top.consecutive_high_surprise = min(
                top.consecutive_high_surprise + 1,
                SPAWN_PERSISTENCE,
            )
        else:
            top.consecutive_high_surprise = 0

        if top.consecutive_high_surprise >= SPAWN_PERSISTENCE and len(self._levels) < MAX_LEVELS:
            new_lvl = _new_level(len(self._levels))
            self._levels.append(new_lvl)
            top.consecutive_high_surprise = 0
            spawned = True
            logger.debug(
                "metacognitive model spawned level %d (surprise %.3f)",
                len(self._levels) - 1,
                top.surprise_ema,
            )

        # Prune: if a non-top, non-base level has become predictable,
        # remove it. We prune the highest such level (closest to top)
        # to keep the tower coherent.
        #
        # Levels above the pruned one are re-initialized: level N is
        # defined as "a model of level N-1's surprise", so removing a
        # level silently changes what every level above it was trained
        # to predict. Resetting them is cheaper than carrying stale
        # weights — they relearn the new target within a few cycles.
        if len(self._levels) > 1:
            for n in range(len(self._levels) - 1, 0, -1):
                lvl = self._levels[n]
                if lvl.observations >= PRUNE_MIN_AGE and lvl.surprise_ema < PRUNE_THRESHOLD:
                    self._levels.pop(n)
                    pruned = True
                    logger.debug(
                        "metacognitive model pruned level %d (surprise %.3f)",
                        n,
                        lvl.surprise_ema,
                    )
                    for above in range(n, len(self._levels)):
                        self._levels[above] = _new_level(above)
                    break
        return spawned, pruned

    def _compute_feedback(
        self,
        insights: list[Insight],
        prediction: MetacognitivePrediction,
        level0_surprise: float,
        spawned: bool,
        pruned: bool,
    ) -> MetacognitiveFeedback:
        """Compute the metacognitive feedback signal for the cognition engine."""
        actual_p_insight = 1.0 if insights else 0.0
        actual_mean_conf = sum(i.confidence for i in insights) / len(insights) if insights else 0.5
        actual_count = len(insights)
        actual_type_dist = _type_distribution(insights)

        error_insight = actual_p_insight - prediction.p_insight
        error_confidence = actual_mean_conf - prediction.expected_confidence
        error_count = min(1.0, actual_count / COUNT_NORM) - (prediction.expected_count / COUNT_NORM)
        # The type distribution is conditional on an insight
        # occurring. On cycles with no insights there is no
        # distribution to compare against — reporting the distance to
        # an all-zeros vector would fabricate a constant ~0.2 "error"
        # that says nothing about the model.
        error_type = (
            _distribution_error(prediction.p_insight_type, actual_type_dist) if insights else 0.0
        )

        # Level-1 surprise is level 0's own RMS prediction error over
        # all its targets — the same quantity its surprise EMA
        # tracks. The scalar error_* fields above remain as an
        # interpretable decomposition of that surprise.
        level1_surprise = level0_surprise

        # Aggregate metacognitive surprise across all levels: weighted
        # sum of each level's surprise EMA, with higher levels weighted
        # less (they model slower signals). This is the feedback
        # signal for cognition.
        if self._levels:
            total_weight = 0.0
            weighted_sum = 0.0
            for n, lvl in enumerate(self._levels):
                w = LEVEL_PRECISION_DECAY**n
                weighted_sum += w * lvl.surprise_ema
                total_weight += w
            meta_surprise = weighted_sum / total_weight if total_weight > 0 else 0.0
        else:
            meta_surprise = 0.0
        meta_surprise = max(0.0, min(1.0, meta_surprise))

        # predicted_self_correction is the joint probability computed
        # at predict() time — the canonical signal shared with the
        # cognition engine's pre-hedge threshold.
        predicted_self_correction = prediction.p_self_correction > SELF_CORRECTION_HEDGE_THRESHOLD

        return MetacognitiveFeedback(
            error_insight=error_insight,
            error_confidence=error_confidence,
            error_count=error_count,
            error_type_distribution=error_type,
            level1_surprise=level1_surprise,
            metacognitive_surprise=meta_surprise,
            level_spawned=spawned,
            level_pruned=pruned,
            depth=len(self._levels),
            predicted_self_correction=predicted_self_correction,
        )

    def update(
        self,
        state: CognitiveState,
        insights: list[Insight],
        prediction: MetacognitivePrediction,
    ) -> MetacognitiveFeedback:
        """Update the model after reflection completes.

        Compares the prediction to the actual outcomes, updates each
        level via the delta rule, adapts precision, and possibly
        spawns or prunes a level. Returns the feedback signal for the
        cognition engine.
        """
        # Train on the same features the prediction was made from.
        # If update() is called without a preceding predict() (or the
        # pending features were consumed), fall back to re-extracting
        # with the same cycle_count predict() would have seen.
        features = self._pending_features
        if features is None:
            features = _extract_features(state, self._outcome_history, self.cycle_count)
        self._pending_features = None
        self.cycle_count += 1
        targets = _insight_targets(insights)

        # Record the outcome for future feature extraction (recent
        # insight/self-correction/gap rates).
        had_insight = len(insights) > 0
        had_self_correction = any(i.type == "self_correction" for i in insights)
        had_gap = any(i.type == "gap" for i in insights)
        self._outcome_history.append((had_insight, had_self_correction, had_gap))

        level0_surprise = self._update_levels(features, targets)
        spawned, pruned = self._spawn_or_prune_levels()
        fb = self._compute_feedback(insights, prediction, level0_surprise, spawned, pruned)
        self.feedback = fb
        return fb

    # ── Introspection ────────────────────────────────────────────

    def depth(self) -> int:
        """Current recursion depth (number of levels)."""
        return len(self._levels)

    def precision(self) -> float:
        """Level-0 precision — confidence in cognitive predictions."""
        return self._levels[0].precision if self._levels else 0.0

    def self_surprise(self) -> float:
        """Aggregate metacognitive surprise (how unpredictable it is to itself)."""
        if self.feedback is not None:
            return self.feedback.metacognitive_surprise
        return 0.0

    def describe(self) -> str:
        """Human-readable description of the model state."""
        lines = [f"depth={len(self._levels)} cycles={self.cycle_count}"]
        for n, lvl in enumerate(self._levels):
            lines.append(
                f"  L{n}: precision={lvl.precision:.2f} "
                f"surprise_ema={lvl.surprise_ema:.3f} "
                f"obs={lvl.observations}"
            )
        if self.feedback is not None:
            spawn_prune = ""
            if self.feedback.level_spawned or self.feedback.level_pruned:
                spawn_prune = (
                    f" spawned={self.feedback.level_spawned} pruned={self.feedback.level_pruned}"
                )
            lines.append(
                f"  feedback: meta_surprise={self.feedback.metacognitive_surprise:.3f} "
                f"type_error={self.feedback.error_type_distribution:.3f}"
                f"{spawn_prune}"
            )
        return "\n".join(lines)

    # ── Persistence ─────────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        """Serialize the model to a dict for persistence."""
        return {
            "version": 1,
            "cycle_count": self.cycle_count,
            "outcome_history": _snapshot(lambda: self._outcome_history),
            "levels": [
                {
                    "level": lvl.level,
                    "weights": lvl.weights,
                    "bias": lvl.bias,
                    "precision": lvl.precision,
                    "surprise_ema": lvl.surprise_ema,
                    "observations": lvl.observations,
                    "consecutive_high_surprise": lvl.consecutive_high_surprise,
                }
                for lvl in self._levels
            ],
        }

    def load_from_dict(self, data: dict[str, Any]) -> None:
        """Restore the model from a serialized dict.

        Transient per-cycle state is always cleared: ``feedback``,
        ``last_prediction``, and the pending feature vector describe
        the *previous* runtime's last cycle, not the restored one.
        Leaving them in place would let the cognition engine act on
        metacognitive signals from before the restore.
        """
        self.feedback = None
        self.last_prediction = None
        self._pending_features = None
        self.cycle_count = _safe_int(data.get("cycle_count"), 0)
        # Restore outcome history (backward compatible: missing key → empty).
        history = data.get("outcome_history", [])
        self._outcome_history = deque(
            (
                (bool(o[0]), bool(o[1]), bool(o[2]))
                for o in history
                if isinstance(o, (list, tuple)) and len(o) >= 3
            ),
            maxlen=20,
        )
        levels_data = data.get("levels", [])
        if not levels_data:
            # Corrupt or empty — start fresh.
            self._levels = [_new_level(0)]
            return
        self._levels = []
        for i, ld in enumerate(levels_data[:MAX_LEVELS]):
            lvl = _migrate_level(ld, i)
            self._levels.append(lvl)
        if not self._levels:
            self._levels = [_new_level(0)]
        # Ensure level indices are contiguous 0..N-1. A saved tower
        # with gaps (from an older prune bug or hand-edited data)
        # would give levels the wrong "level below" semantics.
        for i, lvl in enumerate(self._levels):
            lvl.level = i


# ─── Helpers ──────────────────────────────────────────────────────


@lru_cache(maxsize=1)
def _vocab() -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    """Return (intents, brain-wave bands) in stable enum order.

    Imported lazily so this module stays cheap to load; the result is
    cached because the vocabularies are fixed at runtime.
    """
    from Inner_World.Python.brain_waves import BrainWave
    from Self_World.Python.perception import Intent

    return tuple(Intent), tuple(BrainWave)


@lru_cache(maxsize=1)
def _num_features() -> int:
    """Total feature count for the current vocabularies."""
    intents, bands = _vocab()
    # intents + confidence + valence + arousal + bands
    # + 3 outcome rates + maturity + caution
    return len(intents) + len(bands) + 8


@lru_cache(maxsize=1)
def _type_rate_slots() -> dict[str, int]:
    """Map each insight type to its target slot.

    ``self_correction`` and ``gap`` occupy their legacy dedicated
    slots; every other type gets a slot from 5 upward in
    ``INSIGHT_TYPES`` order. New insight types extend the target
    vector automatically (and ``NUM_TARGETS`` with them).
    """
    slots = dict(_TYPE_RATE_LEGACY_SLOTS)
    next_slot = 5
    for t in INSIGHT_TYPES:
        if t not in slots:
            slots[t] = next_slot
            next_slot += 1
    return slots


def _migrate_level(ld: dict[str, Any], index: int) -> _MetacognitiveLevel:
    """Build a level from serialized data, migrating older shapes.

    Weight matrices and bias vectors saved by older versions may have
    fewer targets (NUM_TARGETS grew when per-type rates were added)
    or fewer features (NUM_FEATURES grew when all brain-wave bands
    were encoded). Overlapping entries are preserved; new entries
    keep the fresh-level priors so old models degrade gracefully
    instead of crashing or silently misaligning features.
    """
    fresh = _new_level(index)
    saved_weights = ld.get("weights")
    if isinstance(saved_weights, list):
        for t in range(min(len(saved_weights), NUM_TARGETS)):
            row = saved_weights[t]
            if isinstance(row, list):
                n = min(len(row), _num_features())
                fresh.weights[t][:n] = [_safe_float(v, 0.0) for v in row[:n]]
    saved_bias = ld.get("bias")
    if isinstance(saved_bias, list):
        n = min(len(saved_bias), NUM_TARGETS)
        fresh.bias[:n] = [_safe_float(v, 0.0) for v in saved_bias[:n]]
    fresh.precision = max(MIN_PRECISION, min(1.0, _safe_float(ld.get("precision"), BASE_PRECISION)))
    fresh.surprise_ema = max(0.0, min(1.0, _safe_float(ld.get("surprise_ema"), 0.0)))
    fresh.observations = _safe_int(ld.get("observations"), 0)
    fresh.consecutive_high_surprise = _safe_int(ld.get("consecutive_high_surprise"), 0)
    return fresh


def _safe_float(value: Any, default: float) -> float:
    """Coerce a persisted value to float, falling back on corrupt data."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_int(value: Any, default: int) -> int:
    """Coerce a persisted value to int, falling back on corrupt data."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _clamp01(x: float) -> float:
    """Clamp a value to [0, 1]. NaN-safe."""
    if x != x:  # NaN check
        return 0.0
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return x
