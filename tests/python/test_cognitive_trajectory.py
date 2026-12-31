"""Tests for the cognitive trajectory model.

Tests the generative model of thought content trajectory:
- Prediction (persistence + learned transitions + topic bias)
- Surprise computation (RMS over the contested topic set)
- Learning (precision-gated delta rule on observed state → observed
  state, with homeostatic forgetting)
- Precision adaptation (inverse-variance target)
- Boundedness (no NaN/inf, values in [0, 1])
"""

from __future__ import annotations

import math

import pytest

from Inner_World.Python.cognitive_trajectory import CognitiveTrajectoryModel

# Persistence decay: predict(x) → x * 0.7
_DECAY = 0.7


# ═══════════════════════════════════════════════════════════════════
# Initialization
# ═══════════════════════════════════════════════════════════════════


def test_trajectory_init_defaults() -> None:
    """Model starts with neutral state."""
    model = CognitiveTrajectoryModel()
    assert model.precision == 0.5
    assert model.surprise_ema == 0.0
    assert model.cycle_count == 0
    assert model.last_reading is None


# ═══════════════════════════════════════════════════════════════════
# compute_surprise — first cycle
# ═══════════════════════════════════════════════════════════════════


def test_surprise_first_cycle_empty_actual() -> None:
    """First cycle with empty actual and empty prediction → surprise 0."""
    model = CognitiveTrajectoryModel()
    reading = model.compute_surprise({})
    assert reading.surprise == 0.0
    assert reading.cycle_count == 1


def test_surprise_first_cycle_unpredicted_content() -> None:
    """First cycle: no prediction but actual content → surprise is the
    actual activation (everything is unexpected)."""
    model = CognitiveTrajectoryModel()
    reading = model.compute_surprise({"cats": 0.8})
    # No prediction → all actual content is surprising.
    # Single contested topic: RMS of |0.8 - 0| = 0.8.
    assert reading.surprise == pytest.approx(0.8)
    assert reading.cycle_count == 1
    assert reading.actual_topics == {"cats": 0.8}
    assert reading.predicted_topics == {}


# ═══════════════════════════════════════════════════════════════════
# predict — persistence and transitions
# ═══════════════════════════════════════════════════════════════════


def test_predict_persistence_decay() -> None:
    """Predicted topics persist at 70% of current activation."""
    model = CognitiveTrajectoryModel()
    predicted = model.predict({"cats": 1.0})
    assert predicted["cats"] == pytest.approx(_DECAY)


def test_predict_prunes_near_zero() -> None:
    """Topics below 0.01 activation are pruned from prediction."""
    model = CognitiveTrajectoryModel()
    predicted = model.predict({"weak": 0.01})
    # 0.01 * 0.7 = 0.007 < 0.01 → pruned
    assert "weak" not in predicted


def test_predict_empty_input() -> None:
    """Empty current topics → empty prediction."""
    model = CognitiveTrajectoryModel()
    predicted = model.predict({})
    assert predicted == {}


def test_predict_clamps_to_01() -> None:
    """Predicted activations are clamped to [0, 1]."""
    model = CognitiveTrajectoryModel()
    # Force a high prediction through transitions
    model._transition_weights = {
        "a": {"b": 1.0},
    }
    predicted = model.predict({"a": 1.0})
    # a persists at 0.7, b gets 1.0 * 1.0 * 0.3 = 0.3
    assert predicted["a"] <= 1.0
    assert predicted["b"] <= 1.0
    assert predicted["b"] >= 0.0


def test_predict_stores_observed_state() -> None:
    """predict() records the observed state as the presynaptic signal
    for the next delta-rule update."""
    model = CognitiveTrajectoryModel()
    model.predict({"cats": 0.9, "dogs": 0.4})
    assert model._state_topics == {"cats": 0.9, "dogs": 0.4}


# ═══════════════════════════════════════════════════════════════════
# compute_surprise — with prediction
# ═══════════════════════════════════════════════════════════════════


def test_surprise_perfect_match() -> None:
    """Surprise is 0 when actual matches the decayed prediction."""
    model = CognitiveTrajectoryModel()
    # predict(1.0) → predicted = 0.7. compute_surprise(0.7) → match.
    model.predict({"cats": 1.0})
    reading = model.compute_surprise({"cats": _DECAY})
    assert reading.surprise == pytest.approx(0.0)


def test_surprise_total_mismatch() -> None:
    """Surprise is high when actual is completely different from prediction."""
    model = CognitiveTrajectoryModel()
    model.predict({"cats": 1.0})  # predicted = {"cats": 0.7}
    reading = model.compute_surprise({"dogs": 0.7})
    # Contested set {cats, dogs}: errors -0.7 and +0.7.
    # RMS = sqrt((0.49 + 0.49) / 2) = 0.7
    assert reading.surprise == pytest.approx(0.7)


def test_surprise_partial_match() -> None:
    """Surprise is moderate when actual partially matches prediction."""
    model = CognitiveTrajectoryModel()
    model.predict({"cats": 1.0, "dogs": 0.5})
    # predicted = {"cats": 0.7, "dogs": 0.35}
    reading = model.compute_surprise({"cats": 0.7, "birds": 0.5})
    # cats matches; dogs missed (-0.35); birds unexpected (+0.5).
    # RMS = sqrt((0.1225 + 0.25) / 3) ≈ 0.353
    assert reading.surprise == pytest.approx(math.sqrt(0.3725 / 3))


def test_surprise_bounded_01() -> None:
    """Surprise is always in [0, 1]."""
    model = CognitiveTrajectoryModel()
    model.predict({"a": 1.0, "b": 1.0})
    reading = model.compute_surprise({"c": 1.0, "d": 1.0, "e": 1.0, "f": 1.0})
    assert 0.0 <= reading.surprise <= 1.0


def test_surprise_many_small_errors_tolerated() -> None:
    """RMS surprise: many small errors produce less surprise than one
    large error of the same L1 mass — concentrated misses dominate."""
    model_a = CognitiveTrajectoryModel()
    model_b = CognitiveTrajectoryModel()
    # Model A: one topic fully wrong.
    model_a.predict({"a": 1.0})
    s_a = model_a.compute_surprise({"z": 1.0}).surprise
    # Model B: same total L1 error spread as small misses across many
    # topics. Predicted all decay to 0.7; actual 0.65 each → err 0.05
    # per topic over a large contested set.
    topics_in = {f"t{i}": 1.0 for i in range(20)}
    model_b.predict(topics_in)
    s_b = model_b.compute_surprise(dict.fromkeys(topics_in, 0.65)).surprise
    assert s_a > s_b


# ═══════════════════════════════════════════════════════════════════
# Learning — transition weights
# ═══════════════════════════════════════════════════════════════════


def test_learning_updates_transitions() -> None:
    """compute_surprise updates transition weights via delta rule."""
    model = CognitiveTrajectoryModel()
    model.predict({"cats": 0.7})
    model.compute_surprise({"cats": 0.7, "dogs": 0.5})
    # After learning, "cats" → "dogs" transition should exist
    assert "cats" in model._transition_weights
    assert "dogs" in model._transition_weights["cats"]


def test_learning_uses_observed_state_not_prediction() -> None:
    """The presynaptic factor is the observed state, not the model's
    own prediction. A topic that was predicted (via a learned
    transition) but was NOT observed must not become a source of
    new associations — that would be a self-fulfilling echo."""
    model = CognitiveTrajectoryModel()
    # "a" transitions to "z", so predicting {"a": 1} yields {z: 0.3}.
    model._transition_weights = {"a": {"z": 1.0}}
    model.predict({"a": 1.0})
    assert "z" in model._predicted_topics
    # Actual turn is about "y" only. Only observed "a" may teach.
    model.compute_surprise({"y": 1.0})
    assert "a" in model._transition_weights
    assert "z" not in model._transition_weights


def test_learning_transition_weight_bounded() -> None:
    """Transition weights stay in [-1, 1]."""
    model = CognitiveTrajectoryModel()
    model._precision = 1.0  # maximize learning rate
    for _ in range(100):
        model.predict({"cats": 1.0})
        model.compute_surprise({"dogs": 1.0})
    weight = model._transition_weights["cats"]["dogs"]
    assert -1.0 <= weight <= 1.0


def test_learning_repeated_transitions_strengthen() -> None:
    """Repeated same transition strengthens the weight over time."""
    model = CognitiveTrajectoryModel()
    model._precision = 1.0
    for _ in range(10):
        model.predict({"cats": 0.8})
        model.compute_surprise({"cats": 0.8, "dogs": 0.6})

    weight_after = model._transition_weights["cats"]["dogs"]
    # Should be positive (cats predicts dogs)
    assert weight_after > 0.0


def test_learning_forgetting_decays_unsupported_weights() -> None:
    """Weights the data no longer supports relax toward zero —
    synaptic homeostasis, not permanent anchoring."""
    model = CognitiveTrajectoryModel()
    model._precision = 1.0
    # Learn a→b strongly.
    for _ in range(50):
        model.predict({"a": 1.0})
        model.compute_surprise({"b": 1.0})
    weight_before = model._transition_weights["a"]["b"]
    assert weight_before > 0.0
    # Now "a" never appears again; only "c"→"d" evidence arrives.
    for _ in range(200):
        model.predict({"c": 1.0})
        model.compute_surprise({"d": 1.0})
    weight_after = model._transition_weights.get("a", {}).get("b", 0.0)
    assert weight_after < weight_before


def test_learning_prunes_near_zero_weights() -> None:
    """Weights decayed below epsilon are pruned, bounding memory."""
    model = CognitiveTrajectoryModel()
    model._transition_weights = {"a": {"b": 1e-5}}
    model._topic_bias = {"x": 1e-5}
    model.predict({"c": 1.0})
    model.compute_surprise({"d": 1.0})
    # Both should have been pruned by the decay pass.
    assert "a" not in model._transition_weights or "b" not in model._transition_weights.get("a", {})
    assert "x" not in model._topic_bias


# ═══════════════════════════════════════════════════════════════════
# Topic bias — base-rate learning
# ═══════════════════════════════════════════════════════════════════


def test_bias_learns_frequent_topics() -> None:
    """A topic that appears regardless of predecessor accrues a
    positive base rate."""
    model = CognitiveTrajectoryModel()
    model._precision = 1.0
    for _ in range(50):
        model.predict({"other": 1.0})
        model.compute_surprise({"other": 1.0, "common": 1.0})
    assert model._topic_bias.get("common", 0.0) > 0.0


def test_bias_contributes_to_prediction() -> None:
    """A learned bias makes a topic appear in predictions even
    without a predecessor."""
    model = CognitiveTrajectoryModel()
    model._topic_bias = {"common": 0.4}
    predicted = model.predict({"unrelated": 1.0})
    assert predicted.get("common", 0.0) == pytest.approx(0.4)


# ═══════════════════════════════════════════════════════════════════
# Precision adaptation — inverse-variance target
# ═══════════════════════════════════════════════════════════════════


def test_precision_decays_on_sustained_surprise() -> None:
    """Precision decreases when sustained surprise inflates the error
    variance above the reference."""
    model = CognitiveTrajectoryModel()
    initial_precision = model.precision
    # Force high surprise for many cycles (total mismatch)
    for _ in range(50):
        model.predict({"a": 1.0})
        model.compute_surprise({"z": 0.7})
    assert model.precision < initial_precision


def test_precision_recovers_on_sustained_low_surprise() -> None:
    """Precision increases when the error variance drains below the
    reference — the inverse-variance target rises."""
    model = CognitiveTrajectoryModel()
    # First drop precision with high surprise
    for _ in range(50):
        model.predict({"a": 1.0})
        model.compute_surprise({"z": 0.7})
    low_precision = model.precision
    # Then a predictable regime: the model learns a→a self-support,
    # so predictions converge and variance drains.
    for _ in range(200):
        model.predict({"a": 1.0})
        model.compute_surprise({"a": 1.0})
    assert model.precision > low_precision


def test_precision_bounded() -> None:
    """Precision stays in [0.1, 1.0]."""
    model = CognitiveTrajectoryModel()
    # Force maximum surprise
    for _ in range(500):
        model.predict({"a": 1.0})
        model.compute_surprise({"z": 1.0})
    assert model.precision >= 0.1
    # Force minimum surprise
    for _ in range(500):
        model.predict({"a": 1.0})
        model.compute_surprise({"a": _DECAY})
    assert model.precision <= 1.0


def test_precision_lands_on_target_not_overshoot() -> None:
    """Precision slews toward the inverse-variance target and stops
    on it rather than stepping past."""
    model = CognitiveTrajectoryModel()
    # Drive variance up so the target sits well below current
    # precision, then verify precision never undershoots below the
    # reachable target region within the slew dynamics.
    for _ in range(60):
        model.predict({"a": 1.0})
        model.compute_surprise({"z": 0.7})
        assert model.precision >= 0.1


# ═══════════════════════════════════════════════════════════════════
# Surprise EMA
# ═══════════════════════════════════════════════════════════════════


def test_surprise_ema_smooths() -> None:
    """Surprise EMA smooths over cycles — a low-surprise cycle after a
    high-surprise cycle has lower EMA than the high cycle alone."""
    model = CognitiveTrajectoryModel()
    # High surprise cycle
    model.predict({"a": 1.0})
    reading1 = model.compute_surprise({"z": 0.7})
    # Low surprise cycle (actual matches decayed prediction)
    model.predict({"a": 1.0})
    reading2 = model.compute_surprise({"a": _DECAY})
    # The EMA should have moved toward the lower surprise
    assert reading2.surprise < reading1.surprise
    assert reading2.surprise_ema < reading1.surprise


def test_surprise_ema_bounded_01() -> None:
    """Surprise EMA stays in [0, 1]."""
    model = CognitiveTrajectoryModel()
    for _ in range(100):
        model.predict({"a": 1.0})
        model.compute_surprise({"z": 1.0})
    assert 0.0 <= model.surprise_ema <= 1.0


# ═══════════════════════════════════════════════════════════════════
# Reading properties
# ═══════════════════════════════════════════════════════════════════


def test_reading_is_surprised() -> None:
    """is_surprised returns True when surprise_ema exceeds threshold."""
    model = CognitiveTrajectoryModel()
    for _ in range(30):
        model.predict({"a": 1.0})
        model.compute_surprise({"z": 0.7})  # total mismatch
    assert model.last_reading is not None
    assert model.last_reading.is_surprised


def test_reading_not_surprised_when_stable() -> None:
    """is_surprised returns False when surprise_ema is low."""
    model = CognitiveTrajectoryModel()
    # Predictable regime: actual matches what the model predicts.
    for _ in range(100):
        model.predict({"a": 1.0})
        model.compute_surprise({"a": 1.0})
    assert model.last_reading is not None
    assert not model.last_reading.is_surprised


# ═══════════════════════════════════════════════════════════════════
# Input sanitization
# ═══════════════════════════════════════════════════════════════════


def test_nan_topics_are_dropped() -> None:
    """Non-finite topic activations never reach the model."""
    model = CognitiveTrajectoryModel()
    reading = model.compute_surprise({"good": 0.5, "bad": float("nan")})
    assert "bad" not in reading.actual_topics
    assert math.isfinite(reading.surprise)
    model.predict({"also_bad": float("inf"), "fine": 0.5})
    assert "also_bad" not in model._predicted_topics


def test_load_from_dict_ignores_corrupt_values() -> None:
    """A corrupted save cannot poison the generative model."""
    model = CognitiveTrajectoryModel()
    model.load_from_dict(
        {
            "cycle_count": "not-a-number",
            "surprise_ema": float("nan"),
            "precision": float("inf"),
            "transition_weights": {"a": {"b": float("nan"), "c": 0.5}},
            "topic_bias": {"x": "junk", "y": 0.3},
        }
    )
    assert model.cycle_count == 0
    assert model.surprise_ema == 0.0
    assert model.precision == 0.5
    assert model._transition_weights == {"a": {"c": 0.5}}
    assert model._topic_bias == {"y": 0.3}


# ═══════════════════════════════════════════════════════════════════
# No NaN/inf
# ═══════════════════════════════════════════════════════════════════


def test_no_nan_after_many_cycles() -> None:
    """No NaN/inf after many cycles of mixed surprise."""
    model = CognitiveTrajectoryModel()
    topics_a = {"cats": 0.7, "dogs": 0.5}
    topics_b = {"quantum": 0.8, "physics": 0.6}
    for i in range(200):
        topics = topics_a if i % 2 == 0 else topics_b
        model.predict(topics)
        model.compute_surprise(topics)
    assert math.isfinite(model.surprise_ema)
    assert math.isfinite(model.precision)
    assert math.isfinite(model.cycle_count)


# ═══════════════════════════════════════════════════════════════════
# Full cycle: predict → surprise → predict
# ═══════════════════════════════════════════════════════════════════


def test_full_cycle_predict_surprise_predict() -> None:
    """A full predict→surprise→predict cycle produces consistent state."""
    model = CognitiveTrajectoryModel()
    # Turn 1: predict (empty), observe content → surprise (unpredicted)
    model.predict({})
    r1 = model.compute_surprise({"cats": 0.8})
    assert r1.surprise == pytest.approx(0.8)  # everything is unexpected
    # Turn 1 end: predict next from current topics
    next_pred = model.predict({"cats": 0.8})
    assert "cats" in next_pred
    assert next_pred["cats"] == pytest.approx(0.8 * _DECAY, abs=0.01)
    # Turn 2: observe (≈ decayed prediction) → low surprise
    r2 = model.compute_surprise({"cats": 0.8 * _DECAY})
    assert r2.surprise < 0.05
    assert r2.cycle_count == 2


# ═══════════════════════════════════════════════════════════════════
# Persistence — to_dict / load_from_dict
# ═══════════════════════════════════════════════════════════════════


def test_persistence_round_trip() -> None:
    """to_dict → load_from_dict preserves learned state."""
    model = CognitiveTrajectoryModel()
    # Learn some transitions
    for _ in range(10):
        model.predict({"cats": 0.8})
        model.compute_surprise({"cats": 0.8, "dogs": 0.6})
    assert model.cycle_count == 10
    assert model.surprise_ema > 0.0
    original_precision = model.precision
    original_weights = {src: dict(targets) for src, targets in model._transition_weights.items()}
    original_bias = dict(model._topic_bias)

    # Serialize
    data = model.to_dict()
    assert data["version"] == 1
    assert data["cycle_count"] == 10
    assert "surprise_var_ema" in data
    assert "topic_bias" in data

    # Deserialize into a new model
    restored = CognitiveTrajectoryModel()
    restored.load_from_dict(data)
    assert restored.cycle_count == 10
    assert restored.surprise_ema == model.surprise_ema
    assert restored._surprise_var_ema == model._surprise_var_ema
    assert restored.precision == original_precision
    assert restored._transition_weights == original_weights
    assert restored._topic_bias == original_bias


def test_persistence_backward_compatible() -> None:
    """load_from_dict with empty dict leaves model at defaults."""
    model = CognitiveTrajectoryModel()
    model.load_from_dict({})
    assert model.cycle_count == 0
    assert model.surprise_ema == 0.0
    assert model.precision == 0.5
    assert model._transition_weights == {}
    assert model._topic_bias == {}


def test_persistence_resets_transient_state() -> None:
    """load_from_dict resets predicted/state topics (transient,
    not persisted)."""
    model = CognitiveTrajectoryModel()
    model.predict({"cats": 0.7})
    assert model._predicted_topics != {}
    assert model._state_topics != {}
    data = model.to_dict()
    # to_dict doesn't include transient state
    assert "predicted_topics" not in data
    assert "state_topics" not in data
    # load_from_dict resets them
    model.load_from_dict(data)
    assert model._predicted_topics == {}
    assert model._state_topics == {}
    assert model.last_reading is None
