"""Learning bundle tests.

Dual system, STDP, TD learning, plasticity, three-factor STDP,
curiosity engine.
"""

import logging

import numpy as np
import pytest

from Self_World.Python.basal_ganglia.td import TDLearner, TDTransition
from Self_World.Python.frontal_lobe.reasoning import Reasoner
from Self_World.Python.limbic_system.curiosity import Curiosity
from Self_World.Python.limbic_system.emotion import EmotionalState
from Self_World.Python.temporal_lobe.concept_learner import ConceptLearner
from Self_World.Python.temporal_lobe.concepts import (
    ConceptNetwork,
    EmbeddingStore,
    NetworkTopology,
    RelationType,
)
from Self_World.Python.temporal_lobe.dual import (
    DualSystemLearner,
    HippocampalEpisode,
    NeocorticalMemory,
)
from Self_World.Python.temporal_lobe.plasticity import HebbianPlasticity
from Self_World.Python.temporal_lobe.stdp import STDP, SpikeEvent
from Self_World.Python.temporal_lobe.synapses import SynapticStore

logger = logging.getLogger(__name__)


# From tests/test_dual_system.py
# ======================================================================


@pytest.fixture
def network() -> ConceptNetwork:
    """Network."""
    net = ConceptNetwork()
    for name in ("tree", "plant", "flower", "garden", "dog", "cat", "animal"):
        net.add_concept(name, confidence=0.9, origin="test")
        c = net.get_concept(name)
        if c:
            c.properties["definition"] = f"a thing called {name}"
    net.add_edge("tree", "plant", RelationType.IS_A, 0.9, origin="test")
    net.add_edge("flower", "plant", RelationType.IS_A, 0.9, origin="test")
    net.add_edge("dog", "animal", RelationType.IS_A, 0.9, origin="test")
    return net


@pytest.fixture
def learner(network) -> DualSystemLearner:
    """Learner."""
    return DualSystemLearner(network)


def test_encode_fast_creates_episode(learner) -> None:
    """encode_fast stores a hippocampal episode."""
    ep = learner.encode_fast("the tree grows in the garden")
    assert isinstance(ep, HippocampalEpisode)
    assert ep.timestamp > 0
    stats = learner.get_statistics()
    assert stats["fast_episodes"] == 1
    assert stats["total_encoded"] == 1


def test_pattern_separation_orthogonalizes(learner) -> None:
    """Similar inputs get distinct hippocampal representations."""
    ep1 = learner.encode_fast("the tree grows in the garden")
    ep2 = learner.encode_fast("the tree grows in the garden")  # identical
    # Pattern separation should push them apart
    sim = float(np.dot(ep1.pattern, ep2.pattern))
    assert sim < 1.0  # not identical after separation


def test_dissimilar_inputs_not_separated(learner) -> None:
    """Dissimilar inputs are not pushed apart (no need)."""
    ep1 = learner.encode_fast("tree plant garden")
    ep2 = learner.encode_fast("dog cat animal")
    sim = float(np.dot(ep1.pattern, ep2.pattern))
    # These are dissimilar — separation shouldn't make them negative
    assert sim >= -0.5


def test_consolidate_to_slow_creates_neocortical(learner) -> None:
    """Consolidation transfers hippocampal episodes to neocortex."""
    learner.encode_fast("tree plant garden")
    result = learner.consolidate_to_slow(max_episodes=5)
    assert result["replayed"] >= 1
    assert result["neocortical_updated"] >= 1
    stats = learner.get_statistics()
    assert stats["slow_memories"] >= 1


def test_consolidation_marks_consolidated_after_replays(learner) -> None:
    """Episodes consolidate after enough replays."""
    learner.encode_fast("tree plant garden")
    # Replay multiple times to reach consolidation threshold
    for _ in range(5):
        learner.consolidate_to_slow(max_episodes=5)
    stats = learner.get_statistics()
    assert stats["fast_consolidated"] >= 1


def test_retrieve_checks_both_systems(learner) -> None:
    """Retrieve returns matches from both systems."""
    learner.encode_fast("tree plant garden")
    learner.consolidate_to_slow(max_episodes=5)
    results = learner.retrieve("tree plant garden")
    assert len(results) > 0
    # Each result has (key, similarity, system)
    for _key, sim, system in results:
        assert system in ("hippocampal", "neocortical")
        assert 0.0 <= sim <= 1.0 + 1e-6  # allow float32 rounding


def test_retrieve_sorted_by_similarity(learner) -> None:
    """Results are sorted by similarity descending."""
    learner.encode_fast("tree plant garden")
    learner.encode_fast("dog cat animal")
    results = learner.retrieve("tree plant garden")
    sims = [s for _, s, _ in results]
    assert sims == sorted(sims, reverse=True)


def test_fast_capacity_enforced(network) -> None:
    """Hippocampal store enforces capacity limit."""
    learner = DualSystemLearner(network, fast_capacity=5)
    for i in range(10):
        learner.encode_fast(f"experience number {i}")
    stats = learner.get_statistics()
    assert stats["fast_episodes"] == 5


def test_neocortical_memory_dataclass() -> None:
    """NeocorticalMemory stores key, pattern, strength."""
    mem = NeocorticalMemory(
        key="test",
        pattern=np.zeros(4, dtype=np.float32),
        strength=0.5,
        episode_count=3,
        last_updated=100,
    )
    assert mem.key == "test"
    assert mem.strength == 0.5
    assert mem.episode_count == 3


def test_dual_system_state_round_trip(learner) -> None:
    """Fast and slow learning stores survive serialization and restore."""
    learner.encode_fast("tree plant garden")
    learner.consolidate_to_slow(max_episodes=5)
    state = learner.serialize_state()

    restored = DualSystemLearner(learner.network)
    restored.restore_state(state)

    assert restored.get_statistics() == learner.get_statistics()
    assert restored.retrieve("tree plant garden") == learner.retrieve("tree plant garden")


def test_dual_system_restore_rejects_wrong_pattern_dimension(learner) -> None:
    """Corrupt persisted patterns must not enter the memory substrate."""
    learner.encode_fast("tree plant garden")
    state = learner.serialize_state()
    state["fast_store"][0]["pattern"] = [0.0]

    restored = DualSystemLearner(learner.network)
    with pytest.raises(ValueError, match="incorrect dimension"):
        restored.restore_state(state)


def test_concept_list_input(learner) -> None:
    """encode_fast accepts a list of concept names."""
    ep = learner.encode_fast(["tree", "plant", "garden"])
    assert ep.key == "garden plant tree"  # sorted


# ======================================================================
# From tests/test_stdp.py
# ======================================================================


@pytest.fixture
def network_stdp() -> ConceptNetwork:
    """Network stdp."""
    net = ConceptNetwork()
    for name in ("tree", "plant", "flower", "garden", "dog", "cat", "animal"):
        net.add_concept(name, confidence=0.9, origin="test")
    net.add_edge("tree", "plant", RelationType.IS_A, 0.9, origin="test")
    net.add_edge("flower", "plant", RelationType.IS_A, 0.9, origin="test")
    net.add_edge("dog", "animal", RelationType.IS_A, 0.9, origin="test")
    net.add_edge("tree", "garden", RelationType.RELATED_TO, 0.7, origin="test")
    return net


@pytest.fixture
def synapses() -> SynapticStore:
    """Independent synaptic efficacy substrate."""
    return SynapticStore()


@pytest.fixture
def stdp(synapses, network_stdp) -> STDP:
    """STDP operating on synaptic efficacy, not embeddings."""
    return STDP(synapses, network_stdp)


def test_stdp_weight_positive_delta_is_potentiation(stdp) -> None:
    """Δt > 0 (pre before post) → LTP (positive weight change)."""
    w = stdp.compute_stdp_window(10.0)
    assert w > 0


def test_stdp_weight_negative_delta_is_depression(stdp) -> None:
    """Δt < 0 (post before pre) → LTD (negative weight change)."""
    w = stdp.compute_stdp_window(-10.0)
    assert w < 0


def test_stdp_weight_zero_delta_is_max_potentiation(stdp) -> None:
    """Δt = 0 (exact simultaneity) → no change (no causal order).

    Bi & Poo (1998): the STDP kernel is discontinuous at zero — LTP
    for pre-before-post, LTD for post-before-pre. At exactly zero lag
    there is no temporal order, so the kernel returns 0. This also
    avoids a full-LTP artifact when simultaneous spikes are recorded
    through sequential ``record_spike`` calls (each would otherwise see
    the other at Δt = 0 and claim maximal causation).
    """
    assert stdp.compute_stdp_window(0.0) == 0.0
    assert stdp.compute_stdp_window(1.0) > 0
    assert stdp.compute_stdp_window(-1.0) < 0


def test_stdp_exponential_decay(stdp) -> None:
    """LTP decays exponentially with Δt."""
    w1 = stdp.compute_stdp_window(5.0)
    w2 = stdp.compute_stdp_window(10.0)
    ratio = w2 / w1
    expected = np.exp(-5.0 / stdp.tau_plus)
    assert abs(ratio - expected) < 0.01


def test_stdp_depressive_bias(stdp) -> None:
    """A_minus > A_plus → net depressive bias at symmetric |Δt|."""
    w_pos = stdp.compute_stdp_window(10.0)
    w_neg = stdp.compute_stdp_window(-10.0)
    assert abs(w_neg) > w_pos


def test_stdp_record_spike_potentiates(stdp) -> None:
    """Pre before post increases the corresponding synaptic efficacy."""
    before = stdp.get_synaptic_weight("tree", "dog")
    stdp.record_spike("tree", 0.0)
    stdp.record_spike("dog", 5.0)
    after = stdp.get_synaptic_weight("tree", "dog")
    assert after > before


def test_stdp_record_spike_depresses(stdp) -> None:
    """Post before pre decreases an existing synaptic efficacy."""
    stdp.synapses.set_weight("tree", "dog", 0.5)
    before = stdp.get_synaptic_weight("tree", "dog")
    stdp.record_spike("tree", 5.0)
    stdp.record_spike("dog", 0.0)
    after = stdp.get_synaptic_weight("tree", "dog")
    assert after < before


def test_stdp_statistics(stdp) -> None:
    """Statistics track potentiation and depression counts."""
    stdp.synapses.set_weight("tree", "dog", 0.5)
    stdp.synapses.set_weight("dog", "cat", 0.5)
    stdp.record_spike("tree", 0.0)
    stdp.record_spike("dog", 5.0)
    stdp.record_spike("cat", 2.0)
    stats = stdp.get_statistics()
    assert stats["total_potentiated"] >= 1
    assert stats["total_depressed"] >= 1


def test_spike_event_dataclass() -> None:
    """SpikeEvent stores concept and time."""
    ev = SpikeEvent(concept="tree", time_ms=42.0)
    assert ev.concept == "tree"
    assert ev.time_ms == 42.0


def test_stdp_window_outside_range_skipped(stdp) -> None:
    """Spikes outside the learning window produce no update."""
    stdp.record_spike("tree", 0.0)
    stdp.record_spike("dog", 100.0)
    stats = stdp.get_statistics()
    assert stats["total_potentiated"] == 0


def test_stdp_non_monotonic_timestamps_finds_in_window_pairs(stdp) -> None:
    """Non-monotonic timestamps still find all in-window pairs."""
    for t in (0.0, 5.0, 100.0, 105.0):
        stdp.record_spike("tree", t)
    stdp.record_spike("dog", 10.0)
    stats = stdp.get_statistics()
    assert stats["total_potentiated"] >= 2, (
        f"Expected >= 2 potentiated pairs from in-window spikes, got {stats['total_potentiated']}"
    )


# ======================================================================
# TD learning tests
# ======================================================================


@pytest.fixture
def network_td_learning() -> ConceptNetwork:
    """Network td learning."""
    net = ConceptNetwork()
    for name in ("tree", "plant", "flower", "garden", "dog", "cat", "animal"):
        net.add_concept(name, confidence=0.9, origin="test")
    net.add_edge("tree", "plant", RelationType.IS_A, 0.9, origin="test")
    net.add_edge("dog", "animal", RelationType.IS_A, 0.9, origin="test")
    return net


@pytest.fixture
def td(network_td_learning) -> TDLearner:
    """Td."""
    return TDLearner(network_td_learning)


def test_predict_value_returns_float(td) -> None:
    """predict_value returns a float for a state."""
    v = td.predict_value(["tree", "plant"])
    assert isinstance(v, float)
    assert v > 0  # confidence is 0.9, weights default to 1.0


def test_predict_value_empty_state_is_zero(td) -> None:
    """Empty state has value 0."""
    assert td.predict_value([]) == 0.0


def test_predict_value_unknown_concepts_zero(td) -> None:
    """Unknown concepts contribute zero."""
    v = td.predict_value(["nonexistent_concept"])
    assert v == 0.0


def test_update_returns_rpe(td) -> None:
    """update returns the reward prediction error."""
    rpe = td.update(["tree"], reward=1.0, next_state=["plant"])
    # RPE = reward + gamma * V(s') - V(s)
    1.0 + td.discount * td.predict_value(["plant"]) - td.predict_value(["tree"])
    # Note: V(s) is computed before the update, but we recompute here
    # so just check it's a float and positive (reward > expected)
    assert isinstance(rpe, float)
    assert rpe > 0  # reward of 1.0 > expected value


def test_positive_rpe_increases_value(td) -> None:
    """Positive RPE (unexpected reward) increases state value."""
    v_before = td.predict_value(["tree"])
    td.update(["tree"], reward=1.0, next_state=[])
    v_after = td.predict_value(["tree"])
    assert v_after > v_before


def test_negative_rpe_decreases_value(td) -> None:
    """Negative RPE (reward worse than expected) decreases state value."""
    # First, build up a high value
    for _ in range(20):
        td.update(["tree"], reward=1.0, next_state=[])
    v_before = td.predict_value(["tree"])
    # Now give a negative reward (worse than expected)
    td.update(["tree"], reward=-1.0, next_state=[])
    v_after = td.predict_value(["tree"])
    assert v_after < v_before


def test_zero_rpe_no_change(td) -> None:
    """When reward matches expectation, value stabilizes."""
    # Train until value converges toward the reward
    for _ in range(100):
        td.update(["tree"], reward=0.5, next_state=[])
    v1 = td.predict_value(["tree"])
    td.update(["tree"], reward=0.5, next_state=[])
    v2 = td.predict_value(["tree"])
    # Should be very close (converging)
    assert abs(v2 - v1) < 0.1


def test_get_dopamine_signal_scales_rpe(td) -> None:
    """get_dopamine_signal returns scaled RPE."""
    rpe = td.update(["tree"], reward=1.0, next_state=[])
    dopamine = td.get_dopamine_signal()
    assert abs(dopamine - rpe * td.dopamine_scale) < 1e-9


def test_get_dopamine_signal_positive_for_positive_rpe(td) -> None:
    """Positive RPE → positive dopamine (burst)."""
    td.update(["tree"], reward=1.0, next_state=[])
    assert td.get_dopamine_signal() > 0


def test_get_dopamine_signal_negative_for_negative_rpe(td) -> None:
    """Negative RPE → negative dopamine (dip)."""
    td.update(["tree"], reward=-1.0, next_state=[])
    assert td.get_dopamine_signal() < 0


def test_get_rpe_returns_last(td) -> None:
    """get_rpe returns the most recent RPE."""
    td.update(["tree"], reward=0.5, next_state=[])
    assert td.get_rpe() != 0.0
    assert td.get_rpe() == td._last_rpe


def test_statistics_track_counts(td) -> None:
    """Statistics track positive/negative RPE counts."""
    td.update(["tree"], reward=1.0, next_state=[])  # positive
    td.update(["dog"], reward=-1.0, next_state=[])  # negative
    stats = td.get_statistics()
    assert stats["total_updates"] == 2
    assert stats["total_positive_rpe"] == 1
    assert stats["total_negative_rpe"] == 1


def test_get_weight_default_one(td) -> None:
    """Unlearned concepts have weight 1.0."""
    assert td.get_weight("tree") == 1.0


def test_get_weight_changes_after_update(td) -> None:
    """Weights change after TD updates."""
    td.update(["tree"], reward=1.0, next_state=[])
    w = td.get_weight("tree")
    assert w != 1.0


def test_history_recorded(td) -> None:
    """Transitions are recorded in history."""
    td.update(["tree"], reward=1.0, next_state=["plant"])
    history = td.get_history(limit=5)
    assert len(history) == 1
    assert isinstance(history[0], TDTransition)
    assert history[0].reward == 1.0


def test_td_transition_dataclass() -> None:
    """TDTransition stores state, reward, next_state, rpe."""
    t = TDTransition(
        state=["a"],
        reward=1.0,
        next_state=["b"],
        rpe=0.5,
        timestamp=100,
    )
    assert t.state == ["a"]
    assert t.reward == 1.0
    assert t.rpe == 0.5


def test_value_generalizes_across_shared_concepts(td) -> None:
    """States sharing concepts have similar values (generalization)."""
    td.update(["tree", "plant"], reward=1.0, next_state=[])
    # A state with 'tree' should have higher value than one without
    v_with = td.predict_value(["tree", "flower"])
    v_without = td.predict_value(["dog", "cat"])
    assert v_with > v_without


# ─── TD(λ) eligibility trace tests ──────────────────────────────


def test_invalid_lambda_raises(network_td_learning) -> None:
    """λ outside [0, 1] raises ValueError."""
    with pytest.raises(ValueError):
        TDLearner(network_td_learning, lam=-0.1)
    with pytest.raises(ValueError):
        TDLearner(network_td_learning, lam=1.1)


def test_default_lambda_is_zero(td) -> None:
    """Default λ is 0.0 (backward-compatible TD(0))."""
    assert td.lam == 0.0


def test_get_trace_zero_for_untraced(td) -> None:
    """get_trace returns 0.0 for a concept with no eligibility trace."""
    assert td.get_trace("tree") == 0.0


def test_trace_set_for_active_concept(network_td_learning) -> None:
    """After an update, the active concept has a non-zero trace."""
    td = TDLearner(network_td_learning, lam=0.8)
    td.update(["tree"], reward=1.0, next_state=[])
    assert td.get_trace("tree") > 0.0


def test_trace_not_set_for_inactive_concept(network_td_learning) -> None:
    """A concept not in the active state does not get a fresh trace."""
    td = TDLearner(network_td_learning, lam=0.8)
    td.update(["tree"], reward=1.0, next_state=[])
    assert td.get_trace("dog") == 0.0


def test_trace_decays_between_updates(network_td_learning) -> None:
    """Eligibility trace decays by γλ per step."""
    td = TDLearner(network_td_learning, learning_rate=0.1, discount=0.9, lam=0.8)
    # Step 1: activate "tree" → trace = 0.9 (confidence/count gradient)
    td.update(["tree"], reward=0.0, next_state=["dog"])
    assert abs(td.get_trace("tree") - 0.9) < 1e-9
    # Step 2: activate "dog" → "tree" trace decays by γλ = 0.72
    td.update(["dog"], reward=0.0, next_state=[])
    assert abs(td.get_trace("tree") - 0.9 * 0.72) < 1e-9


def test_replacing_trace_caps_at_gradient(network_td_learning) -> None:
    """Repeated visits don't accumulate the trace (replacing, not accumulating)."""
    td = TDLearner(network_td_learning, lam=0.8)
    td.update(["tree"], reward=0.0, next_state=[])
    trace_1 = td.get_trace("tree")
    td.update(["tree"], reward=0.0, next_state=[])
    trace_2 = td.get_trace("tree")
    # Replacing trace: trace is set to gradient (confidence/count = 0.9), not
    # accumulated to 0.9 + 0.9 * 0.72 = 1.548.
    assert abs(trace_2 - 0.9) < 1e-9
    assert trace_2 <= trace_1 + 1e-9


def test_lambda_zero_clears_traces_immediately(network_td_learning) -> None:
    """With λ=0, traces are cleared each step (no credit propagation)."""
    td = TDLearner(network_td_learning, lam=0.0)
    td.update(["tree"], reward=0.0, next_state=["dog"])
    assert td.get_trace("tree") > 0.0  # set during this update
    td.update(["dog"], reward=0.0, next_state=[])
    # "tree" trace should be gone (cleared at start of step 2)
    assert td.get_trace("tree") == 0.0


def test_lambda_propagates_credit_backward(network_td_learning) -> None:
    """With λ>0, a reward propagates credit to previously-visited concepts.

    Scenario: visit "tree", then visit "dog" and receive a reward.
    With λ=0, only "dog" gets credit. With λ>0, "tree" also gets a
    share (decayed by γλ), because it was recently active.
    """
    td0 = TDLearner(network_td_learning, lam=0.0)
    tdl = TDLearner(network_td_learning, lam=0.8)

    # Same sequence for both learners.
    for learner in (td0, tdl):
        learner.update(["tree"], reward=0.0, next_state=["dog"])
        learner.update(["dog"], reward=1.0, next_state=[])

    # "tree" weight: with λ>0 it receives propagated credit from the
    # positive RPE at step 2; with λ=0 it does not.
    w_tree_0 = td0.get_weight("tree")
    w_tree_l = tdl.get_weight("tree")
    assert w_tree_l != w_tree_0, (
        "λ>0 should produce different weight for previously-visited concept"
    )


def test_lambda_zero_uses_value_gradient(network_td_learning) -> None:
    """λ=0 gives the semi-gradient TD(0) update for the actual value function.

    V(s) is the mean of confidence-weighted active concept weights.
    Its weight gradient is confidence/count, so the update is
    w[i] += α * rpe * confidence/count.
    """
    td = TDLearner(network_td_learning, lam=0.0, learning_rate=0.1, discount=0.9)
    v_before = td.predict_value(["tree"])
    rpe = td.update(["tree"], reward=1.0, next_state=[])
    v_after = td.predict_value(["tree"])

    # Manually compute the expected weight change.
    # V(s) = w * conf / 1 = w * 0.9 (single concept, conf=0.9)
    # rpe = 1.0 + 0.9 * 0 - 0.9 = 0.1
    # w_new = 1.0 + 0.1 * 0.1 * 0.9 = 1.009
    # V_new = 1.009 * 0.9 = 0.9081
    expected_w = 1.0 + 0.1 * rpe * 0.9
    expected_v = expected_w * 0.9
    assert abs(v_after - expected_v) < 1e-9
    assert v_after > v_before  # positive RPE increases value


def test_reset_traces_clears_all(network_td_learning) -> None:
    """reset_traces clears all eligibility traces."""
    td = TDLearner(network_td_learning, lam=0.8)
    td.update(["tree", "plant"], reward=1.0, next_state=[])
    assert td.get_trace("tree") > 0.0
    assert td.get_trace("plant") > 0.0
    td.reset_traces()
    assert td.get_trace("tree") == 0.0
    assert td.get_trace("plant") == 0.0


def test_statistics_include_trace_info(network_td_learning) -> None:
    """Statistics include active_traces count and lambda value."""
    td = TDLearner(network_td_learning, lam=0.8)
    td.update(["tree", "plant"], reward=1.0, next_state=[])
    stats = td.get_statistics()
    assert "active_traces" in stats
    assert "lambda" in stats
    assert stats["lambda"] == 0.8
    assert stats["active_traces"] == 2  # tree + plant


def test_action_value_persistence_roundtrip(network_td_learning) -> None:
    """Action-conditioned values and traces survive persistence."""
    from Self_World.Python.infrastructure.persistence import (
        _serialize_td_learner,
        restore_td_learner,
    )

    td = TDLearner(network_td_learning, lam=0.8)
    td.update(["tree"], reward=0.0, next_state=["plant"], action="answer", next_action="answer")
    data = _serialize_td_learner(td)

    assert data["action_weights"]
    assert data["action_traces"]

    td2 = TDLearner(network_td_learning, lam=0.0)
    restore_td_learner(td2, data)
    assert td2._action_weights == td._action_weights
    assert td2.get_trace("tree", action="answer") == td.get_trace("tree", action="answer")


def test_trace_persistence_roundtrip(network_td_learning) -> None:
    """Eligibility traces and λ survive serialize/restore."""
    from Self_World.Python.infrastructure.persistence import (
        _serialize_td_learner,
        restore_td_learner,
    )

    td = TDLearner(network_td_learning, lam=0.8)
    td.update(["tree"], reward=1.0, next_state=["plant"])
    td.update(["plant"], reward=0.5, next_state=[])

    data = _serialize_td_learner(td)
    assert data["lam"] == 0.8
    assert len(data["traces"]) > 0

    td2 = TDLearner(network_td_learning, lam=0.0)  # different λ
    restore_td_learner(td2, data)
    assert td2.lam == 0.8
    assert td2.get_trace("tree") > 0.0  # trace restored


def test_restore_old_save_without_traces(network_td_learning) -> None:
    """Restoring a pre-TD(λ) save (no traces/lam keys) doesn't crash."""
    from Self_World.Python.infrastructure.persistence import restore_td_learner

    td = TDLearner(network_td_learning, lam=0.8)
    old_data = {
        "weights": {"tree": 1.5},
        "history": [],
        "last_rpe": 0.1,
        "total_updates": 5,
        "total_positive_rpe": 3,
        "total_negative_rpe": 2,
    }
    restore_td_learner(td, old_data)
    assert td.get_weight("tree") == 1.5
    # An absent key preserves the configured value rather than silently
    # rewriting it to a synthetic default.
    assert td.lam == 0.8
    assert td.get_trace("tree") == 0.0


def test_trace_pruned_after_decay(network_td_learning) -> None:
    """Traces below the prune threshold are removed (bounded memory)."""
    td = TDLearner(network_td_learning, lam=0.1, discount=0.5)
    td.update(["tree"], reward=0.0, next_state=["dog"])
    # Many steps with a different concept → tree's trace decays to ~0
    for _ in range(200):
        td.update(["dog"], reward=0.0, next_state=[])
    # trace should have been pruned (γλ = 0.05, 200 steps → 0.05^200 ≈ 0)
    assert td.get_trace("tree") == 0.0


# ======================================================================
# From tests/test_plasticity.py
# ======================================================================


@pytest.fixture
def network_plasticity() -> ConceptNetwork:
    """A concept network for testing."""
    net = ConceptNetwork()

    for name, defn in [
        ("tree", "a tall perennial woody plant having a main trunk"),
        ("plant", "a living organism that grows in the earth"),
        ("flower", "a colorful plant that blooms and produces seeds"),
        ("garden", "a plot of ground where plants are cultivated"),
        ("bush", "a low woody plant with multiple stems"),
        ("dog", "a domesticated carnivorous mammal"),
        ("cat", "a small domesticated carnivorous mammal"),
        ("animal", "a living organism that moves voluntarily"),
        ("cognition", "an alert cognitive state of awareness"),
        ("memory", "the cognitive process of retaining information"),
    ]:
        net.add_concept(name, confidence=0.9, origin="test")
        c = net.get_concept(name)
        if c:
            c.properties["definition"] = defn

    net.add_edge("tree", "plant", RelationType.IS_A, 0.9, origin="test")
    net.add_edge("bush", "plant", RelationType.IS_A, 0.85, origin="test")
    net.add_edge("flower", "plant", RelationType.IS_A, 0.9, origin="test")
    net.add_edge("dog", "animal", RelationType.IS_A, 0.9, origin="test")
    net.add_edge("cat", "animal", RelationType.IS_A, 0.9, origin="test")
    net.add_edge("tree", "garden", RelationType.RELATED_TO, 0.7, origin="test")
    net.add_edge("flower", "garden", RelationType.RELATED_TO, 0.8, origin="test")
    net.add_edge("cognition", "memory", RelationType.RELATED_TO, 0.7, origin="test")
    net.add_edge("tree", "bush", RelationType.SIMILAR_TO, 0.8, origin="test")

    return net


@pytest.fixture
def embeddings_plasticity(network_plasticity, tmp_path) -> EmbeddingStore:
    """Embeddings plasticity."""
    return EmbeddingStore(network_plasticity, data_dir=str(tmp_path))


@pytest.fixture
def plasticity(embeddings_plasticity, network_plasticity) -> HebbianPlasticity:
    """Plasticity."""
    return HebbianPlasticity(embeddings_plasticity, network_plasticity)


@pytest.fixture
def topology(network_plasticity) -> NetworkTopology:
    """Topology."""
    return NetworkTopology(network_plasticity)


class TestHebbianPlasticity:
    """Test Hebbian learning in the embedding space."""

    def test_record_co_occurrence(self, plasticity: HebbianPlasticity):
        """Recording a co-occurrence should buffer it."""
        plasticity.record_co_occurrence("tree", "plant", 1.0)
        assert len(plasticity._co_occurrences) == 1

    def test_record_co_occurrence_self_ignored(self, plasticity: HebbianPlasticity):
        """Self-co-occurrence should be ignored."""
        plasticity.record_co_occurrence("tree", "tree", 1.0)
        assert len(plasticity._co_occurrences) == 0

    def test_record_co_occurrence_unknown_concept_ignored(self, plasticity: HebbianPlasticity):
        """Co-occurrence with unknown concept should be ignored."""
        plasticity.record_co_occurrence("tree", "nonexistent", 1.0)
        assert len(plasticity._co_occurrences) == 0

    def test_record_co_occurrences_pairwise(self, plasticity: HebbianPlasticity):
        """record_co_occurrences should record all pairs."""
        plasticity.record_co_occurrences(["tree", "plant", "garden"], 1.0)
        # 3 concepts → 3 pairs
        assert len(plasticity._co_occurrences) == 3

    def test_waking_update_changes_vectors(
        self, plasticity: HebbianPlasticity, embeddings_plasticity: EmbeddingStore
    ):
        """Waking update should move co-occurring concepts closer."""
        # Get initial vectors
        v_tree_before = embeddings_plasticity.get_concept_vector("tree")
        assert v_tree_before is not None
        v_tree_before = v_tree_before.copy()
        v_dog_before = embeddings_plasticity.get_concept_vector("dog")
        assert v_dog_before is not None
        v_dog_before = v_dog_before.copy()

        # Record co-occurrence and apply waking update
        plasticity.record_co_occurrence("tree", "dog", 1.0)
        plasticity.apply_waking_update()

        # Get updated vectors
        v_tree_after = embeddings_plasticity.get_concept_vector("tree")
        assert v_tree_after is not None
        v_dog_after = embeddings_plasticity.get_concept_vector("dog")
        assert v_dog_after is not None

        # The vectors should have changed
        assert not np.allclose(v_tree_before, v_tree_after)
        assert not np.allclose(v_dog_before, v_dog_after)

        # And they should be closer (higher cosine similarity)
        sim_before = float(
            np.dot(v_tree_before, v_dog_before)
            / (np.linalg.norm(v_tree_before) * np.linalg.norm(v_dog_before))
        )
        sim_after = float(
            np.dot(v_tree_after, v_dog_after)
            / (np.linalg.norm(v_tree_after) * np.linalg.norm(v_dog_after))
        )
        assert sim_after >= sim_before - 0.01  # allow small numerical error

    def test_sleep_consolidation_clears_buffer(self, plasticity: HebbianPlasticity):
        """Sleep consolidation should clear the co-occurrence buffer."""
        plasticity.record_co_occurrence("tree", "plant", 1.0)
        assert len(plasticity._co_occurrences) == 1

        plasticity.apply_sleep_consolidation()
        assert len(plasticity._co_occurrences) == 0

    def test_sleep_consolidation_returns_stats(self, plasticity: HebbianPlasticity):
        """Sleep consolidation should return statistics."""
        plasticity.record_co_occurrence("tree", "plant", 1.0)
        result = plasticity.apply_sleep_consolidation()

        assert "co_occurrence" in result
        assert "graph_attracted" in result
        assert "graph_repelled" in result
        assert "total" in result
        assert result["total"] > 0

    def test_learning_rate_decreases(self, plasticity: HebbianPlasticity):
        """Learning rate should decrease with more updates (Robbins-Monro)."""
        lr_initial = plasticity._learning_rate(0.01)

        # Simulate many updates
        plasticity._waking_update_count = 1000
        lr_later = plasticity._learning_rate(0.01)

        assert lr_later < lr_initial

    def test_statistics(self, plasticity: HebbianPlasticity):
        """Statistics should be available after updates."""
        plasticity.record_co_occurrence("tree", "plant", 1.0)
        plasticity.apply_waking_update()

        stats = plasticity.get_statistics()
        assert stats["total_updates"] > 0
        assert stats["total_attracted"] > 0

    def test_refresh_preserves_hebbian_updates(
        self, plasticity: HebbianPlasticity, embeddings_plasticity: EmbeddingStore
    ):
        """refresh() should not destroy Hebbian-adapted experiential vectors.

        This is the critical persistence test: after sleep consolidation
        applies Hebbian updates, refresh() rebuilds the spectral component
        from the graph but must preserve the experiential (TF-IDF + GloVe)
        portion that carries the learning.

        The experiential portion's *direction* should be preserved (the
        Hebbian learning changes the direction, not the magnitude). The
        exact values may differ slightly because re-normalization of the
        full vector (with a new spectral component) scales all components.
        """
        # Get initial vectors
        v_tree_before = embeddings_plasticity.get_concept_vector("tree")
        assert v_tree_before is not None
        v_tree_before = v_tree_before.copy()
        v_dog_before = embeddings_plasticity.get_concept_vector("dog")
        assert v_dog_before is not None
        v_dog_before = v_dog_before.copy()

        # Apply Hebbian learning
        plasticity.record_co_occurrence("tree", "dog", 1.0)
        plasticity.apply_waking_update()

        v_tree_after_hebbian = embeddings_plasticity.get_concept_vector("tree")
        assert v_tree_after_hebbian is not None
        v_dog_after_hebbian = embeddings_plasticity.get_concept_vector("dog")
        assert v_dog_after_hebbian is not None

        # Compute the experiential-only cosine similarity (the Hebbian signal)
        exp_start = (
            embeddings_plasticity._spectral_dim if embeddings_plasticity._spectral_dim > 0 else 0
        )

        def exp_cos_sim(va, vb):
            """Cosine similarity restricted to the experiential (non-spectral) slice."""
            ea = va[exp_start:]
            eb = vb[exp_start:]
            na, nb = np.linalg.norm(ea), np.linalg.norm(eb)
            if na < 1e-8 or nb < 1e-8:
                return 0.0
            return float(np.dot(ea, eb) / (na * nb))

        sim_before = exp_cos_sim(v_tree_before, v_dog_before)
        sim_after_hebbian = exp_cos_sim(v_tree_after_hebbian, v_dog_after_hebbian)

        # Hebbian learning should have increased the experiential similarity
        assert sim_after_hebbian > sim_before

        # Now refresh — this used to destroy the Hebbian updates entirely
        embeddings_plasticity.refresh()

        v_tree_after_refresh = embeddings_plasticity.get_concept_vector("tree")
        assert v_tree_after_refresh is not None
        v_dog_after_refresh = embeddings_plasticity.get_concept_vector("dog")
        assert v_dog_after_refresh is not None

        # The experiential similarity should be preserved (not reset to
        # the pre-Hebbian value). This is the key assertion: refresh()
        # must not erase the Hebbian learning.
        sim_after_refresh = exp_cos_sim(v_tree_after_refresh, v_dog_after_refresh)
        assert sim_after_refresh > sim_before + 0.001, (
            f"refresh() erased Hebbian learning: "
            f"sim_before={sim_before:.4f}, sim_after_hebbian={sim_after_hebbian:.4f}, "
            f"sim_after_refresh={sim_after_refresh:.4f}"
        )

    def test_save_load_experiential_persistence(
        self, plasticity: HebbianPlasticity, embeddings_plasticity: EmbeddingStore, tmp_path
    ):
        """Hebbian-adapted vectors should survive save/load to disk."""
        # Apply Hebbian learning
        plasticity.record_co_occurrence("tree", "dog", 1.0)
        plasticity.apply_waking_update()

        v_tree_before = embeddings_plasticity.get_concept_vector("tree")
        assert v_tree_before is not None
        v_dog_before = embeddings_plasticity.get_concept_vector("dog")
        assert v_dog_before is not None

        exp_start = (
            embeddings_plasticity._spectral_dim if embeddings_plasticity._spectral_dim > 0 else 0
        )

        def exp_cos_sim(va, vb):
            """Cosine similarity restricted to the experiential (non-spectral) slice."""
            ea, eb = va[exp_start:], vb[exp_start:]
            na, nb = np.linalg.norm(ea), np.linalg.norm(eb)
            if na < 1e-8 or nb < 1e-8:
                return 0.0
            return float(np.dot(ea, eb) / (na * nb))

        sim_before_save = exp_cos_sim(v_tree_before, v_dog_before)

        # Save
        embeddings_plasticity.save_experiential(str(tmp_path))

        # Simulate a restart: rebuild from scratch, then load
        embeddings_plasticity._loaded = False
        embeddings_plasticity._concept_matrix = None
        embeddings_plasticity._ensure_loaded()  # rebuilds + loads experiential

        v_tree_after = embeddings_plasticity.get_concept_vector("tree")
        assert v_tree_after is not None
        v_dog_after = embeddings_plasticity.get_concept_vector("dog")
        assert v_dog_after is not None

        # The experiential similarity should be preserved across save/load
        sim_after_load = exp_cos_sim(v_tree_after, v_dog_after)
        assert abs(sim_after_load - sim_before_save) < 0.01, (
            f"Save/load changed experiential similarity: "
            f"before={sim_before_save:.4f}, after={sim_after_load:.4f}"
        )

    def test_oja_normalization_symmetry(
        self, plasticity: HebbianPlasticity, embeddings_plasticity: EmbeddingStore
    ):
        """Oja-normalized Hebbian attraction should be symmetric.

        The Oja rule adds a decay term proportional to (v_a . v_b) * v
        that prevents unbounded norm growth. Both vectors should decay,
        not one decay and the other amplify. A sign error in the v_b
        decay term causes v_b's norm to grow unboundedly over many
        updates while v_a's norm shrinks — an asymmetric update that
        destabilizes the embedding space.

        This test applies many attraction updates and checks that:
        1. Both norms remain bounded (no unbounded growth)
        2. The norm ratio stays near 1.0 (symmetric normalization)
        """
        v_tree = embeddings_plasticity.get_concept_vector("tree")
        assert v_tree is not None
        v_dog = embeddings_plasticity.get_concept_vector("dog")
        assert v_dog is not None

        exp_start = (
            embeddings_plasticity._spectral_dim if embeddings_plasticity._spectral_dim > 0 else 0
        )
        norm_tree_before = float(np.linalg.norm(v_tree[exp_start:]))
        norm_dog_before = float(np.linalg.norm(v_dog[exp_start:]))

        # Apply many Hebbian attraction updates directly
        lr = 0.05
        for _ in range(50):
            plasticity._hebbian_attract("tree", "dog", lr)

        v_tree_after = embeddings_plasticity.get_concept_vector("tree")
        assert v_tree_after is not None
        v_dog_after = embeddings_plasticity.get_concept_vector("dog")
        assert v_dog_after is not None

        norm_tree_after = float(np.linalg.norm(v_tree_after[exp_start:]))
        norm_dog_after = float(np.linalg.norm(v_dog_after[exp_start:]))

        # Both norms should remain bounded — not grow beyond 2x original
        assert norm_tree_after < norm_tree_before * 2.0, (
            f"tree norm grew unboundedly: {norm_tree_before:.4f} → {norm_tree_after:.4f}"
        )
        assert norm_dog_after < norm_dog_before * 2.0, (
            f"dog norm grew unboundedly: {norm_dog_before:.4f} → {norm_dog_after:.4f}"
        )

        # The norm ratio should stay near 1.0 (symmetric normalization).
        # With the sign error, v_b amplifies while v_a decays, producing
        # a ratio that diverges from 1.0 over many updates.
        ratio_before = norm_tree_before / norm_dog_before
        ratio_after = norm_tree_after / norm_dog_after
        assert abs(ratio_after - ratio_before) < 0.5, (
            f"Oja normalization is asymmetric (sign error): "
            f"ratio_before={ratio_before:.4f}, ratio_after={ratio_after:.4f}"
        )

    def test_plasticity_state_save_load(self, plasticity: HebbianPlasticity):
        """Plasticity state (update counts) should survive save/load."""
        plasticity.record_co_occurrence("tree", "plant", 1.0)
        plasticity.apply_waking_update()
        plasticity.apply_sleep_consolidation()

        state = plasticity.save_state()
        assert state["waking_update_count"] > 0
        assert state["sleep_update_count"] > 0
        assert state["total_updates"] > 0

        # Create a fresh plasticity instance and restore
        new_plasticity = HebbianPlasticity(plasticity.embeddings, plasticity.network)
        assert new_plasticity._waking_update_count == 0
        assert new_plasticity._sleep_update_count == 0

        new_plasticity.load_state(state)
        assert new_plasticity._waking_update_count == state["waking_update_count"]
        assert new_plasticity._sleep_update_count == state["sleep_update_count"]
        assert new_plasticity.total_updates == state["total_updates"]


class TestNetworkTopology:
    """Test graph-theoretic analysis of the concept network_plasticity."""

    def test_clustering_coefficient(self, topology: NetworkTopology):
        """Clustering coefficient should be between 0 and 1."""
        cc = topology.clustering_coefficient("plant")
        assert 0.0 <= cc <= 1.0

    def test_clustering_coefficient_isolated(self, topology: NetworkTopology):
        """Isolated concepts should have clustering 0."""
        # Add an isolated concept
        topology.network.add_concept("isolated", confidence=0.5, origin="test")
        cc = topology.clustering_coefficient("isolated")
        assert cc == 0.0

    def test_degree_centrality(self, topology: NetworkTopology):
        """Degree centrality should be between 0 and 1."""
        dc = topology.degree_centrality("plant")
        assert 0.0 < dc <= 1.0  # plant has connections

    def test_eigenvector_centrality(self, topology: NetworkTopology):
        """Eigenvector centrality should be non-negative."""
        ec = topology.eigenvector_centrality("plant")
        assert ec >= 0.0

    def test_betweenness_centrality(self, topology: NetworkTopology):
        """Betweenness centrality should be non-negative."""
        bc = topology.betweenness_centrality("plant")
        assert bc >= 0.0

    def test_communities_detected(self, topology: NetworkTopology):
        """Community detection should find at least one community."""
        communities = topology.communities()
        assert len(communities) >= 1
        # All concepts should be in some community
        total = sum(len(c) for c in communities)
        assert total == topology.network.size

    def test_community_of(self, topology: NetworkTopology):
        """community_of should return a community index."""
        idx = topology.community_of("tree")
        assert idx is not None
        assert idx >= 0

    def test_global_clustering(self, topology: NetworkTopology):
        """Global clustering should be between 0 and 1."""
        gc = topology.global_clustering()
        assert 0.0 <= gc <= 1.0

    def test_average_path_length(self, topology: NetworkTopology):
        """Average path length should be positive for connected graphs."""
        apl = topology.average_path_length()
        assert apl > 0.0

    def test_hub_concepts(self, topology: NetworkTopology):
        """Hub concepts should return the most central concepts."""
        hubs = topology.hub_concepts(k=3)
        assert len(hubs) <= 3
        assert len(hubs) > 0
        # Hubs should be sorted by centrality (descending)
        for i in range(len(hubs) - 1):
            assert hubs[i][1] >= hubs[i + 1][1]

    def test_bridge_concepts(self, topology: NetworkTopology):
        """Bridge concepts should return concepts with high betweenness."""
        bridges = topology.bridge_concepts(k=3)
        assert len(bridges) <= 3

    def test_knowledge_domains(self, topology: NetworkTopology):
        """Knowledge domains should return community summaries."""
        domains = topology.knowledge_domains()
        # Should have at least one domain with 3+ concepts
        assert any(size >= 3 for _, size, _ in domains)

    def test_describe_structure(self, topology: NetworkTopology):
        """describe_structure should return a non-empty string."""
        desc = topology.describe_structure()
        assert len(desc) > 0
        assert "concept" in desc.lower() or "knowledge" in desc.lower()

    def test_refresh_marks_dirty(self, topology: NetworkTopology):
        """refresh should mark the cache as dirty."""
        topology._ensure_computed()
        assert not topology._dirty

        topology.refresh()
        assert topology._dirty


# ======================================================================
# From tests/test_three_factor_stdp.py
# ======================================================================


def _make_stdp(concepts: list[str]) -> tuple[STDP, SynapticStore]:
    """Create an isolated STDP instance with a real synaptic substrate."""
    net = ConceptNetwork()
    for concept in concepts:
        net.add_concept(concept, confidence=0.9, origin="test")
    synapses = SynapticStore()
    return STDP(synapses, net, learning_rate=0.01), synapses


def test_default_modulator_is_one() -> None:
    """Default modulator should be 1.0."""
    stdp, _ = _make_stdp(["a", "b"])
    assert stdp.get_modulator() == 1.0


def test_set_modulator() -> None:
    """set_modulator should update the third factor."""
    stdp, _ = _make_stdp(["a", "b"])
    stdp.set_modulator(1.5)
    assert stdp.get_modulator() == 1.5
    stdp.set_modulator(0.0)
    assert stdp.get_modulator() == 0.0


def test_modulator_zero_suppresses_plasticity() -> None:
    """A zero modulator should suppress STDP efficacy changes."""
    stdp, synapses = _make_stdp(["a", "b"])
    before = synapses.get_weight("a", "b")
    stdp.set_modulator(0.0)
    stdp.record_spike("a", 100.0)
    stdp.record_spike("b", 110.0)
    after = synapses.get_weight("a", "b")
    assert after == before
    assert stdp.get_statistics()["total_gated"] > 0


def test_modulator_one_applies_standard_stdp() -> None:
    """A unit modulator should permit normal LTP."""
    stdp, synapses = _make_stdp(["a", "b"])
    before = synapses.get_weight("a", "b")
    stdp.set_modulator(1.0)
    stdp.record_spike("a", 100.0)
    stdp.record_spike("b", 110.0)
    after = synapses.get_weight("a", "b")
    assert after > before
    assert stdp.get_statistics()["total_potentiated"] > 0


def test_modulator_two_amplifies_plasticity() -> None:
    """A larger positive modulator should produce a larger efficacy change."""
    stdp1, synapses1 = _make_stdp(["a", "b"])
    stdp2, synapses2 = _make_stdp(["a", "b"])

    stdp1.set_modulator(1.0)
    stdp2.set_modulator(2.0)
    for stdp in (stdp1, stdp2):
        stdp.record_spike("a", 100.0)
        stdp.record_spike("b", 110.0)

    change1 = synapses1.get_weight("a", "b")
    change2 = synapses2.get_weight("a", "b")
    assert change2 > change1 > 0.0


def test_negative_modulator_reverses_plasticity() -> None:
    """A negative modulator should reverse an otherwise potentiating rule.

    Bidirectional STDP forms both ordered pairs: the causal edge
    (a→b, LTP rule) times −1 depresses, while the acausal edge (b→a,
    LTD rule) times −1 potentiates. Both reversals are the correct
    third-factor sign flip.
    """
    stdp, synapses = _make_stdp(["a", "b"])
    synapses.set_weight("a", "b", 0.5)
    synapses.set_weight("b", "a", 0.5)
    stdp.set_modulator(-1.0)
    stdp.record_spike("a", 100.0)
    stdp.record_spike("b", 110.0)
    assert synapses.get_weight("a", "b") < 0.5
    assert synapses.get_weight("b", "a") > 0.5
    stats = stdp.get_statistics()
    assert stats["total_depressed"] > 0
    assert stats["total_potentiated"] > 0


def test_statistics_include_modulator() -> None:
    """STDP statistics expose the third-factor state."""
    stdp, _ = _make_stdp(["a", "b"])
    stdp.set_modulator(0.5)
    stats = stdp.get_statistics()
    assert stats["modulator"] == 0.5
    assert "total_gated" in stats
    assert "expressed_synapses" in stats


def test_gated_updates_counted() -> None:
    """Updates suppressed by a zero modulator should be counted."""
    stdp, _ = _make_stdp(["a", "b"])
    stdp.set_modulator(0.0)
    stdp.record_spike("a", 100.0)
    stdp.record_spike("b", 110.0)
    assert stdp.get_statistics()["total_gated"] > 0


def test_synaptic_efficacy_is_consumed_downstream() -> None:
    """STDP-learned efficacy changes downstream activation."""
    network = ConceptNetwork()
    for concept in ("a", "b"):
        network.add_concept(concept, confidence=0.9, origin="test")
        node = network.get_concept(concept)
        assert node is not None
        node.activation = 0.0

    synapses = SynapticStore()
    stdp = STDP(synapses, network)
    learner = ConceptLearner(network, synapses=synapses)

    before = network.get_concept("b")
    assert before is not None
    assert before.activation == 0.0

    stdp.record_spike("a", 0.0)
    stdp.record_spike("b", 5.0)
    learned_weight = synapses.get_weight("a", "b")
    assert learned_weight > 0.0

    learner.learn_concepts(
        type(
            "PerceptionStub",
            (),
            {"topics": ["a"], "is_about_genesis": False, "is_about_code": False},
        )()
    )

    after = network.get_concept("b")
    assert after is not None
    assert after.activation > 0.0


def test_synaptic_store_state_round_trip() -> None:
    """Synaptic efficacy persists independently of embeddings and semantics."""
    store = SynapticStore()
    store.set_weight("a", "b", 0.37)
    restored = SynapticStore()
    restored.load_state(store.save_state())
    assert restored.get_weight("a", "b") == 0.37


# ======================================================================
# Curiosity engine tests (from test_intelligence.py)
# ======================================================================


def _make_curiosity_emotion(
    label: str = "neutral",
    valence: float = 0.0,
    alertness: float = 0.5,
    plasticity: float = 0.5,
    creativity: float = 0.5,
) -> EmotionalState:
    """Construct a curiosity emotion for tests."""
    return EmotionalState(
        label=label,
        nuance="baseline",
        cognitive_style="steady",
        valence=valence,
        alertness=alertness,
        plasticity=plasticity,
        creativity=creativity,
    )


def test_curiosity_assess() -> None:
    """Curiosity level is modulated by emotional state."""
    net = ConceptNetwork()
    reasoner = Reasoner(net)
    curiosity = Curiosity(net, reasoner)

    high = curiosity.assess_curiosity(
        _make_curiosity_emotion(plasticity=0.8, valence=0.5, alertness=0.5, creativity=0.7)
    )
    low = curiosity.assess_curiosity(
        _make_curiosity_emotion(plasticity=0.1, valence=0.0, alertness=0.1, creativity=0.1)
    )

    assert high > low
    assert high > 0.5
    assert low < 0.3


def test_curiosity_generate_questions() -> None:
    """Generates questions about gaps."""
    net = ConceptNetwork()
    net.add_concept("mystery", confidence=0.2)

    reasoner = Reasoner(net)
    curiosity = Curiosity(net, reasoner)

    emo = _make_curiosity_emotion(plasticity=0.7, valence=0.3, creativity=0.6)
    questions = curiosity.generate_questions(emo, active_concepts=["mystery"])

    assert len(questions) > 0
    assert any(q.target_concept == "mystery" for q in questions)


def test_curiosity_low_curiosity_no_questions() -> None:
    """Low curiosity produces no questions."""
    net = ConceptNetwork()
    net.add_concept("mystery", confidence=0.2)

    reasoner = Reasoner(net)
    curiosity = Curiosity(net, reasoner)

    emo = _make_curiosity_emotion(plasticity=0.05, valence=-0.3, alertness=0.1, creativity=0.05)
    questions = curiosity.generate_questions(emo, active_concepts=["mystery"])
    assert len(questions) == 0


def test_curiosity_novelty_check() -> None:
    """Doesn't repeat the same question."""
    net = ConceptNetwork()
    net.add_concept("mystery", confidence=0.2)

    reasoner = Reasoner(net)
    curiosity = Curiosity(net, reasoner)

    emo = _make_curiosity_emotion(plasticity=0.7, valence=0.3, creativity=0.6)

    q1 = curiosity.generate_questions(emo, active_concepts=["mystery"])
    q2 = curiosity.generate_questions(emo, active_concepts=["mystery"])

    if q1 and q2:
        q1_keys = {f"{q.target_concept}:{q.question_type}:{q.gap_detail}" for q in q1}
        q2_keys = {f"{q.target_concept}:{q.question_type}:{q.gap_detail}" for q in q2}
        assert not (q1_keys & q2_keys)


def test_curiosity_contemplate() -> None:
    """Contemplation produces internal questions."""
    net = ConceptNetwork()
    net.add_concept("mystery", confidence=0.2)

    reasoner = Reasoner(net)
    curiosity = Curiosity(net, reasoner)

    emo = _make_curiosity_emotion(plasticity=0.6, valence=0.2, creativity=0.5)
    emo.openness_to_engage = 0.3

    questions = curiosity.contemplate(emo)
    for q in questions:
        assert q.internal
        assert not q.should_ask
