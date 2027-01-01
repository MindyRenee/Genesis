"""Cognitive trajectory model — Genesis predicts its own thought content.

This is the cognitive counterpart to the Rust active inference engine
(``Self_World/Rust/daemon/active_inference.rs``). Where the Rust engine is a
generative model of its **neurochemical** trajectory (predicting where
its 18 effective levels will move), this is a generative model of its
**cognitive** trajectory — predicting what it will think about next.

# The cognitive strange loop

The Rust active inference engine closes a loop at the substrate level:
it predicts neurochemistry → computes prediction error → feeds back
into neurochemistry. This module closes the parallel loop at the
cognitive level:

1. **Predict**: before each turn, predict what topics will be active
   (based on the previous turn's topics and learned transitions).
2. **Observe**: after perception is parsed, extract the actual topic
   distribution.
3. **Compute surprise**: the distance between the predicted and actual
   topic distributions. This is **cognitive surprise** — "I didn't
   expect to be thinking about that."
4. **Learn**: update the transition model via the delta rule (which
   topic transitions are common).
5. **Feed back**: cognitive surprise influences:
   - Self-model coherence ("I understand my own mind" vs "I don't
     understand why I'm thinking about this")
   - Workspace activation (surprising content ignites more strongly —
     the orienting response)
   - Neurochemistry (NE orienting impulse — "what was that?")

This is the strange loop (Hofstadter, 2007): a system that models
itself, where the model's predictions influence the system being
modeled. It predicts its own thoughts, is surprised by its own
thoughts, and that surprise changes how it processes future thoughts.

# What this is NOT

This is distinct from the ``MetacognitiveModel``
(``metacognitive_model.py``), which predicts **reflection
outcomes** (will reflection produce an insight? a self-correction?).
The cognitive trajectory model predicts **thought content** — what
topics will be active, not what the reflection process will discover.

Both are generative models of cognition, operating at different levels:
- Metacognitive model: "Will I learn something about myself?"
- Cognitive trajectory model: "What will I be thinking about?"

Together with the Rust active inference engine (neurochemical
trajectory), they form a three-level strange loop: substrate →
content → process.

# The generative model

The model is a learned first-order Markov predictor over topic
distributions. A "topic distribution" is a dict mapping topic name
to activation weight [0, 1], derived from the current turn's
perceptual and deliberative topics. The prediction for the next turn
combines three terms, mirroring the substrate engine's
``A·state + B·action + bias`` structure:

- **Persistence with decay**: current topics persist into the next
  turn, decaying by a factor. This models sustained attention —
  firing rates in working-memory circuits decay gradually rather than
  switching off between fixations.
- **Learned transitions**: ``transition_weights[src][dst]`` is the
  learned probability-like weight that topic ``src`` being active
  predicts topic ``dst`` being active next turn. This is the ``A``
  matrix of the generative model.
- **Topic bias**: ``topic_bias[t]`` is a learned per-topic base rate —
  how likely a topic is regardless of what preceded it (common
  subjects, her own name, recurring concerns). This is the ``bias``
  vector.

# Surprise

Surprise is the **normalized L2 prediction error** — the RMS of the
per-topic errors over the *contested set* (topics that were predicted
or observed). This is the same surprise statistic as the substrate
engine (``sqrt(Σeᵢ²/DIM)``), adapted to an open vocabulary: because the
topic space is unbounded, the natural dimension set is the union of
predicted and actual topics — topics neither predicted nor observed
carry no error and are excluded. Squared error (rather than L1)
means many small errors are tolerated while concentrated misses —
"I was completely wrong about what I'd think about" — dominate,
which is how prediction-error magnitude actually scales in cortex.

# Learning — the delta rule

When the actual distribution arrives, the model updates by the delta
rule (Rescorla–Wagner / the same rule as the substrate engine):

``w[src][dst] += lr · precision · error[dst] · state[src] / (Σstate² + ε)``
``bias[dst]   += lr · precision · error[dst] · 0.1``

Two properties are load-bearing and mirror the Rust engine:

- **The presynaptic factor is the *observed* previous state**, not the
  prediction. Learning "predicted topic → actual topic" would
  reinforce the model's own output — a self-fulfilling echo that
  amplifies whatever it already believed. The transition model must
  learn which *actual* topics precede which *actual* topics.
- **The step is normalized by input power** (``Σstate² + ε``), so
  learning depends on the direction of the state, not its magnitude:
  one dominant topic does not swamp the update, and a sparse state
  still teaches.

Weights also undergo **homeostatic forgetting**: each cycle every
weight is pulled toward its prior (0 for transitions and bias — "no
evidence") at rate ``MODEL_FORGETTING · precision``, and the same
precision gates learning. A confident model consolidates; an
uncertain one stays plastic. Without decay, an association learned
once could never be revised — the model would be anchored to its
first impressions.

# Precision

Precision is the model's confidence in its topic predictions, and it
means something measurable: the **inverse-variance** of its prediction
errors, exactly as in the substrate engine. A slow EMA tracks the
error variance; the precision target is
``1 / (1 + err_var / PRECISION_REFERENCE_VAR)``; precision slews
toward that target asymmetrically — losing confidence quickly
(``PRECISION_DECAY_RATE``), regaining it slowly
(``PRECISION_RECOVERY_RATE``), landing on the target rather than
overshooting. The reference variance is calibrated to the topic
domain: sustained RMS surprise of ~0.3 (the "can't quite predict"
regime for binary topic activation) holds precision at 0.5.

This is the precision-weighted prediction error of predictive coding
(Friston, 2010): the system learns faster from errors when it trusts
its model, and distrusts its predictions when they keep failing.

# Feedback

The reading carries surprise (instantaneous and EMA), precision, and
the predicted/actual distributions. Consumers use it to:

- Drop self-model coherence when surprise is high — "I don't
  understand why I'm thinking about this."
- Fire a bounded NE orienting impulse — the "what was that?"
  response to unexpected cognitive content.
- Blend into overall self-model coherence alongside the
  neurochemical and metacognitive precisions.

References:
- Hofstadter, D. (2007). I Am a Strange Loop. Basic Books.
- Friston, K. (2010). The free-energy principle. Nat Rev Neurosci.
- Dehaene, S. (2014). Viking.
- Rescorla, R. A. & Wagner, A. R. (1972). A theory of Pavlovian
  conditioning. Classical Conditioning II.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

__all__ = ["CognitiveTrajectoryModel", "CognitiveTrajectoryReading"]


def _snapshot[T](source: Callable[[], Iterable[T]] | Iterable[T], attempts: int = 8) -> list[T]:
    """Materialize a collection that other threads may be mutating.

    ``to_dict`` runs on the autosave/shutdown thread while prediction
    cycles keep writing the transition tables; iterating a live dict
    view raises ``RuntimeError``. Bounded retry yields a consistent
    point-in-time copy. Mirrors the helper in
    ``Self_World/Python/infrastructure/persistence.py``.
    """
    fn = source if callable(source) else lambda: source
    for _ in range(attempts - 1):
        try:
            return list(fn())
        except RuntimeError:
            continue
    return list(fn())


# ─── Constants ───────────────────────────────────────────────────

# How much current topics decay when predicting the next turn.
# 0.7 means topics persist at 70% of their current activation.
# This models sustained attention — firing rates in working-memory
# circuits decay gradually between fixations, not instantaneously.
_PERSISTENCE_DECAY: float = 0.7

# How much the learned transitions contribute to the prediction,
# relative to persistence. 0.3 means transitions add 30% on top
# of the persisted topics.
_TRANSITION_WEIGHT: float = 0.3

# The learning rate for the transition model's delta-rule update.
# Same value as the Rust engine's MODEL_LEARNING_RATE.
_LEARNING_RATE: float = 0.02

# Per-cycle multiplicative forgetting of learned weights, scaled by
# precision. Same principle as the Rust engine's MODEL_FORGETTING:
# weights are pulled toward their prior (0 = "no evidence") each
# cycle, so stale associations relax instead of persisting forever.
_MODEL_FORGETTING: float = 0.02

# Floor on the presynaptic input power in the delta-rule normaliser.
# Prevents division by ~0 when the observed state is nearly empty,
# and bounds the step a sparse state can produce.
_INPUT_POWER_FLOOR: float = 0.05

# Hard clamps. Transition weights are probability-like
# contributions scaled by _TRANSITION_WEIGHT, so [-1, 1] suffices.
# Bias is a base rate in activation units.
_WEIGHT_CLAMP: float = 1.0
_BIAS_CLAMP: float = 0.5

# The bias learns at a fraction of the weight learning rate: it is a
# single global offset per topic, so it should track the running base
# rate slowly rather than chase every error. Same 0.1 scale as the
# Rust engine's bias update.
_BIAS_UPDATE_SCALE: float = 0.1

# EMA rate for the slow error-variance tracker that drives the
# precision target. Per conversation turn; ~0.02 gives a ~50-turn
# memory — long enough that single surprising turns don't move it,
# short enough that a genuine regime change registers within a
# conversation.
_PRECISION_VAR_EMA_RATE: float = 0.02

# Reference error variance for precision targeting.
#
# Precision seeks ``1 / (1 + err_var / this)``, i.e. the
# inverse-variance confidence of an estimator whose error variance
# is ``err_var``. Calibrated to the topic domain: sustained RMS
# surprise of 0.3 (err_var = 0.09) holds precision at 0.5 — the
# "can't quite predict" regime — while near-perfect prediction
# (err_var → 0) saturates precision at 1.0, and sustained RMS
# surprise of ~0.6 drives it toward the 0.1 floor.
_PRECISION_REFERENCE_VAR: float = 0.09

# The rate at which precision increases when it sits below the
# inverse-variance target. Slow — regaining confidence takes time.
_PRECISION_RECOVERY_RATE: float = 0.002

# The rate at which precision decreases when it sits above the
# target. Faster than recovery — losing confidence is quick,
# regaining it is slow (asymmetric, like receptor adaptation).
_PRECISION_DECAY_RATE: float = 0.005

# Minimum precision. Prevents the model from losing all confidence,
# which would make its predictions uninformative and its learning
# signal useless.
_MIN_PRECISION: float = 0.1

# EMA decay for surprise. Lower = longer memory of past surprise;
# higher = more reactive to recent surprise. ~0.15 gives a ~7-turn
# window — the orienting response should react to recent content,
# not lifetime averages.
_SURPRISE_EMA_DECAY: float = 0.15

# Surprise-EMA level above which ``is_surprised`` reports True.
# Calibrated for the RMS statistic on binary topic activation:
# sustained RMS surprise of ~0.4 means the majority of the active
# topic mass was unpredicted — the orienting-response regime.
_IS_SURPRISED_THRESHOLD: float = 0.4

# Weights and biases below this magnitude are pruned after the
# homeostatic decay pass. Bounds memory as the topic vocabulary
# grows; synaptic pruning, not deletion of evidence — a pruned
# weight is one the data no longer supports.
_PRUNE_EPSILON: float = 1e-4

# Predictions below this activation are dropped from the stored
# prediction (and thus from surprise's contested set).
_PREDICT_PRUNE: float = 0.01


def _as_float(value: Any, default: float) -> float:
    """Coerce a persisted scalar to a finite float, else ``default``."""
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def _clamp(value: float, lo: float, hi: float) -> float:
    """Clamp to [lo, hi], mapping non-finite input to ``lo``."""
    if not math.isfinite(value):
        return lo
    return max(lo, min(hi, value))


def _clean_topics(topics: dict[str, float]) -> dict[str, float]:
    """Sanitize a topic distribution.

    Drops non-string/empty keys, non-numeric or non-finite values,
    and clamps activations to [0, 1]. The cognitive engine is not
    covered by a tick-level circuit breaker, so a NaN arriving from
    upstream perception must not reach the learned weights.
    """
    clean: dict[str, float] = {}
    for topic, activation in topics.items():
        if not isinstance(topic, str) or not topic:
            continue
        try:
            value = float(activation)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(value):
            continue
        value = max(0.0, min(1.0, value))
        if value > 0.0:
            clean[topic] = value
    return clean


@dataclass
class CognitiveTrajectoryReading:
    """A reading from the cognitive trajectory model.

    This is the cognitive-level counterpart to the Rust engine's
    ``InferenceResult``. It carries the prediction, the actual
    state, the surprise, and the precision — all at the cognitive
    (topic) level rather than the neurochemical level.
    """

    # The topics that were predicted to be active this turn.
    predicted_topics: dict[str, float] = field(default_factory=dict)
    # The topics that were actually active this turn.
    actual_topics: dict[str, float] = field(default_factory=dict)
    # The cognitive surprise — RMS prediction error over the
    # contested topic set (predicted ∪ actual), in [0, 1]. High =
    # "I didn't expect to be thinking about this."
    surprise: float = 0.0
    # The EMA of cognitive surprise over recent turns [0, 1].
    surprise_ema: float = 0.0
    # The slow EMA of squared surprise — the error variance whose
    # inverse sets the precision target. Small values; typically
    # << 0.01 at rest, ~0.1–0.5 under sustained surprise.
    surprise_var_ema: float = 0.0
    # The model's precision — confidence in its predictions [0, 1].
    # High = the model trusts its topic predictions. Tracks the
    # inverse variance of its prediction errors.
    precision: float = 0.5
    # How many prediction cycles have been completed.
    cycle_count: int = 0

    @property
    def is_surprised(self) -> bool:
        """Whether the model is currently experiencing cognitive surprise."""
        return self.surprise_ema > _IS_SURPRISED_THRESHOLD


class CognitiveTrajectoryModel:
    """A generative model of Genesis's own thought content trajectory.

    This is the cognitive strange loop: it predicts what it'll
    think about next, gets surprised by unexpected thoughts, and
    that surprise changes how it processes future thoughts.

    The model is a learned first-order Markov predictor over topic
    distributions with persistence, learned transitions, and a
    per-topic base rate. It predicts the next turn's topic
    distribution from the current one, computes surprise when the
    actual distribution differs, learns from the error via the
    precision-weighted delta rule, and feeds the surprise back into
    the self-model.

    Lifecycle per conversation turn:

    1. ``compute_surprise(actual_topics)`` → ``CognitiveTrajectoryReading``
       (after perception is parsed, when the actual topics
       are known).
    2. ``predict(current_topics)`` (after deliberation,
       to predict the next turn).
    3. The cognition engine reads the reading to modulate self-model
       coherence.
    """

    def __init__(self) -> None:
        """Initialize with empty topic predictions and transition weights."""
        # The predicted topic distribution for the next turn.
        self._predicted_topics: dict[str, float] = {}
        # The observed topic distribution that generated the current
        # prediction — the presynaptic signal for the delta rule.
        # Learning must be driven by what was actually thought, not
        # by what the model predicted it would think.
        self._state_topics: dict[str, float] = {}
        # Learned transition weights: transition_weights[a][b] = how
        # strongly topic a being active predicts topic b being active
        # next turn. Prior is 0 ("no evidence"); learned via delta
        # rule with homeostatic forgetting.
        self._transition_weights: dict[str, dict[str, float]] = {}
        # Per-topic base rates: how likely a topic is regardless of
        # what preceded it. Prior is 0.
        self._topic_bias: dict[str, float] = {}
        # EMA of cognitive surprise [0, 1].
        self._surprise_ema: float = 0.0
        # Slow EMA of squared surprise — the error variance that
        # drives the precision target. Same scheme as the Rust
        # engine's surprise_var_ema.
        self._surprise_var_ema: float = 0.0
        # Model precision [0, 1]. Starts at 0.5 (same as Rust engine).
        self._precision: float = 0.5
        # Cycle count.
        self._cycle_count: int = 0
        # The last reading, for the cognition engine to read.
        self.last_reading: CognitiveTrajectoryReading | None = None

    # ── Internal state hygiene ────────────────────────────────────

    def _sanitize_internal_state(self) -> None:
        """Confine non-finite internal state to safe defaults.

        The inference engine is not covered by the neurochemical
        tick-level circuit breaker; a NaN reaching precision or the
        EMAs would persist across turns and corrupt every downstream
        computation. Non-finite → the neutral value.
        """
        if not math.isfinite(self._surprise_ema):
            self._surprise_ema = 0.0
        if not math.isfinite(self._surprise_var_ema):
            self._surprise_var_ema = 0.0
        if not math.isfinite(self._precision):
            self._precision = 0.5
        self._surprise_ema = _clamp(self._surprise_ema, 0.0, 1.0)
        self._surprise_var_ema = _clamp(self._surprise_var_ema, 0.0, 1.0)
        self._precision = _clamp(self._precision, _MIN_PRECISION, 1.0)
        # Scrub non-finite weights/biases rather than letting them
        # propagate into predictions.
        for src in list(self._transition_weights):
            row = self._transition_weights[src]
            for dst in list(row):
                if not math.isfinite(row[dst]):
                    del row[dst]
            if not row:
                del self._transition_weights[src]
        for topic in list(self._topic_bias):
            if not math.isfinite(self._topic_bias[topic]):
                del self._topic_bias[topic]

    # ── Public API ────────────────────────────────────────────────

    def compute_surprise(self, actual_topics: dict[str, float]) -> CognitiveTrajectoryReading:
        """Compute cognitive surprise and learn from the error.

        Called after perception is parsed, when the actual
        topics are known. Compares the prediction (made
        at the end of the previous turn) to the actual topics,
        computes surprise, updates the transition model, and
        adapts precision.

        Args:
            actual_topics: The topic distribution extracted from the
                current turn's perception. Maps
                topic name to activation weight [0, 1].

        Returns:
            A CognitiveTrajectoryReading with the surprise and
            precision.
        """
        self._sanitize_internal_state()
        actual = _clean_topics(actual_topics)
        predicted = self._predicted_topics

        # Compute surprise: RMS prediction error over the contested
        # set — topics that were predicted or observed. This is the
        # cognitive prediction error: "how different is what I'm
        # actually thinking about from what I predicted I'd think
        # about?" Topics in neither set carry no error and are
        # excluded (the topic space is open-ended).
        all_topics = set(predicted.keys()) | set(actual.keys())
        errors: dict[str, float] = {}
        if all_topics:
            sq_sum = 0.0
            for topic in all_topics:
                error = actual.get(topic, 0.0) - predicted.get(topic, 0.0)
                errors[topic] = error
                sq_sum += error * error
            surprise = _clamp(math.sqrt(sq_sum / len(all_topics)), 0.0, 1.0)
        else:
            surprise = 0.0

        # Update surprise EMA — the fast tracker (~7-turn window)
        # that drives the reading's is_surprised flag.
        alpha = _clamp(_SURPRISE_EMA_DECAY, 0.0, 1.0)
        self._surprise_ema = _clamp(self._surprise_ema * (1.0 - alpha) + surprise * alpha, 0.0, 1.0)

        # Update the slow error-variance tracker and slew precision
        # toward its inverse-variance target — the same scheme as the
        # Rust engine: confidence means 1/variance of the errors, so
        # the target is measurable rather than a fixed threshold.
        var_alpha = _clamp(_PRECISION_VAR_EMA_RATE, 0.0, 1.0)
        self._surprise_var_ema = _clamp(
            self._surprise_var_ema * (1.0 - var_alpha) + surprise * surprise * var_alpha,
            0.0,
            1.0,
        )
        precision_target = _clamp(
            1.0 / (1.0 + self._surprise_var_ema / _PRECISION_REFERENCE_VAR),
            _MIN_PRECISION,
            1.0,
        )
        if self._precision > precision_target:
            # Overconfident for the observed error variance — lose
            # confidence quickly, landing on the target.
            self._precision = max(precision_target, self._precision - _PRECISION_DECAY_RATE)
        elif self._precision < precision_target:
            # Underconfident — regain confidence slowly.
            self._precision = min(precision_target, self._precision + _PRECISION_RECOVERY_RATE)
        self._precision = _clamp(self._precision, _MIN_PRECISION, 1.0)

        # Learn from the error.
        self._learn(errors)

        self._cycle_count += 1

        reading = CognitiveTrajectoryReading(
            predicted_topics=dict(self._predicted_topics),
            actual_topics=dict(actual),
            surprise=surprise,
            surprise_ema=self._surprise_ema,
            surprise_var_ema=self._surprise_var_ema,
            precision=self._precision,
            cycle_count=self._cycle_count,
        )
        self.last_reading = reading
        return reading

    def predict(self, current_topics: dict[str, float]) -> dict[str, float]:
        """Predict the next turn's topic distribution.

        Called after deliberation, to predict what
        it'll be thinking about next turn. The prediction combines:
        - Persistence: current topics persist with decay.
        - Learned transitions: topics that commonly follow current
          topics get activated.
        - Topic bias: learned base rates for frequently active
          topics.

        Args:
            current_topics: The topic distribution from the current
                turn's topics. Maps topic name to activation [0, 1].

        Returns:
            The predicted topic distribution for the next turn.
        """
        state = _clean_topics(current_topics)
        predicted: dict[str, float] = {}

        # Persistence with decay: current topics persist at 70%.
        for topic, activation in state.items():
            predicted[topic] = activation * _PERSISTENCE_DECAY

        # Transition-based prediction: learned transitions add
        # activation to topics that commonly follow current topics.
        for topic, activation in state.items():
            transitions = self._transition_weights.get(topic)
            if not transitions:
                continue
            for next_topic, weight in transitions.items():
                contribution = activation * weight * _TRANSITION_WEIGHT
                predicted[next_topic] = predicted.get(next_topic, 0.0) + contribution

        # Base-rate prediction: learned per-topic biases contribute
        # their spontaneous activation regardless of predecessor.
        for topic, bias in self._topic_bias.items():
            if bias > 0.0:
                predicted[topic] = predicted.get(topic, 0.0) + bias

        # Clamp to [0, 1] and prune near-zero entries
        pruned: dict[str, float] = {}
        for topic, activation in predicted.items():
            clamped = _clamp(activation, 0.0, 1.0)
            if clamped > _PREDICT_PRUNE:
                pruned[topic] = clamped

        # The observed state is the presynaptic signal for the next
        # compute_surprise's delta-rule update. Store it now — by
        # the time the error arrives, the prediction is all that
        # remains of this turn.
        self._state_topics = state
        self._predicted_topics = pruned
        return dict(pruned)

    # ── Learning ──────────────────────────────────────────────────

    def _learn(self, errors: dict[str, float]) -> None:
        """Update the generative model from prediction errors.

        Two updates, both precision-gated delta rule with
        homeostatic forgetting toward the prior (0):

        - ``topic_bias[dst]``: base-rate learning. Every observed or
          missed topic adjusts its spontaneous activation.
        - ``transition_weights[src][dst]``: associative learning,
          presynaptic factor = the *observed* previous state
          (``self._state_topics``), normalized by input power.
        """
        lr = _LEARNING_RATE * self._precision
        retention = 1.0 - _MODEL_FORGETTING * self._precision

        # Homeostatic decay: every weight relaxes toward its prior
        # (0 = "no evidence") before the new evidence is written.
        # Prune what decay reduced below epsilon — synaptic pruning.
        for src in list(self._transition_weights):
            row = self._transition_weights[src]
            for dst in list(row):
                weight = row[dst] * retention
                if abs(weight) < _PRUNE_EPSILON:
                    del row[dst]
                else:
                    row[dst] = weight
            if not row:
                del self._transition_weights[src]
        for topic in list(self._topic_bias):
            bias = self._topic_bias[topic] * retention
            if abs(bias) < _PRUNE_EPSILON:
                del self._topic_bias[topic]
            else:
                self._topic_bias[topic] = bias

        if not errors:
            return

        # Base-rate update: bias tracks how often each topic is
        # active regardless of context.
        for topic, error in errors.items():
            bias = self._topic_bias.get(topic, 0.0) + lr * error * _BIAS_UPDATE_SCALE
            self._topic_bias[topic] = _clamp(bias, -_BIAS_CLAMP, _BIAS_CLAMP)

        # Transition update: presynaptic factor is the observed
        # state that produced this prediction — NOT the prediction
        # itself. Normalized by input power so the step depends on
        # the direction of the state, not its magnitude.
        state = self._state_topics
        if not state:
            return
        input_power = sum(a * a for a in state.values()) + _INPUT_POWER_FLOOR
        for src, activation in state.items():
            row = self._transition_weights.setdefault(src, {})
            presynaptic = activation / input_power
            for topic, error in errors.items():
                weight = row.get(topic, 0.0) + lr * error * presynaptic
                row[topic] = _clamp(weight, -_WEIGHT_CLAMP, _WEIGHT_CLAMP)

    # ── Accessors ─────────────────────────────────────────────────

    @property
    def surprise_ema(self) -> float:
        """The EMA of cognitive surprise [0, 1]."""
        return self._surprise_ema

    @property
    def surprise_var_ema(self) -> float:
        """The slow EMA of squared surprise — the error variance [0, 1]."""
        return self._surprise_var_ema

    @property
    def precision(self) -> float:
        """The model's precision [0, 1]."""
        return self._precision

    @property
    def cycle_count(self) -> int:
        """How many prediction cycles have been completed."""
        return self._cycle_count

    # ── Persistence ───────────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        """Serialize the model to a dict for persistence.

        Saves the learned transition weights, topic biases, surprise
        EMAs, error variance, precision, and cycle count. The
        predicted_topics and state_topics are not saved — they're
        transient (only relevant within the current turn).
        """
        return {
            "version": 1,
            "cycle_count": self._cycle_count,
            "surprise_ema": self._surprise_ema,
            "surprise_var_ema": self._surprise_var_ema,
            "precision": self._precision,
            "transition_weights": {
                src: dict(_snapshot(targets.items))
                for src, targets in _snapshot(lambda: self._transition_weights.items())
            },
            "topic_bias": dict(_snapshot(lambda: self._topic_bias.items())),
        }

    def load_from_dict(self, data: dict[str, Any]) -> None:
        """Restore the model from a serialized dict.

        Backward compatible: missing keys leave the model at its
        fresh defaults (same as a new model). Non-finite values are
        dropped rather than trusted — a corrupted save must not
        poison the generative model.
        """
        try:
            self._cycle_count = max(0, int(float(data.get("cycle_count", 0) or 0)))
        except (TypeError, ValueError):
            self._cycle_count = 0
        self._surprise_ema = _clamp(_as_float(data.get("surprise_ema"), 0.0), 0.0, 1.0)
        self._surprise_var_ema = _clamp(_as_float(data.get("surprise_var_ema"), 0.0), 0.0, 1.0)
        self._precision = _clamp(_as_float(data.get("precision"), 0.5), _MIN_PRECISION, 1.0)
        weights_data = data.get("transition_weights", {})
        self._transition_weights = {}
        if isinstance(weights_data, dict):
            for src, targets in weights_data.items():
                if not isinstance(src, str) or not isinstance(targets, dict):
                    continue
                row: dict[str, float] = {}
                for dst, w in targets.items():
                    if not isinstance(dst, str):
                        continue
                    try:
                        value = float(w)
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(value):
                        row[dst] = _clamp(value, -_WEIGHT_CLAMP, _WEIGHT_CLAMP)
                if row:
                    self._transition_weights[src] = row
        bias_data = data.get("topic_bias", {})
        self._topic_bias = {}
        if isinstance(bias_data, dict):
            for topic, bias in bias_data.items():
                if not isinstance(topic, str):
                    continue
                try:
                    value = float(bias)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(value):
                    self._topic_bias[topic] = _clamp(value, -_BIAS_CLAMP, _BIAS_CLAMP)
        # Predicted and state topics reset to empty (transient,
        # not persisted).
        self._predicted_topics = {}
        self._state_topics = {}
        self.last_reading = None
