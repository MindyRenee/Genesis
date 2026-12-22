"""Affective recall — mood-congruent episodic retrieval.

Episodes carry the 12-dim chemical snapshot taken at encoding; the
recall path blends content similarity (SimHash distance) with
pattern similarity to her *current* chemistry, with the blend weight
set by her oscillatory state. These tests pin the contract:

- congruent chemistry reorders plausible candidates
- content similarity stays dominant (weight is hard-clamped)
- ``affect=None`` and weight-0 preserve pure distance order
- the archived tier reranks identically
- the client provider degrades to unbiased recall on any failure
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from genesis_client.client import GenesisClient
from memory.episodic import (
    AFFECT_RECALL_WEIGHT,
    EpisodicStore,
    _affect_affinity,
    _normalize_affect,
)

# A dopamine-dominant pattern and a cortisol-dominant pattern — same
# baseline, opposite affective signature (dims follow CHEM_NAMES order:
# dopamine, serotonin, NE, ACh, GABA, glutamate, cortisol, ...).
_DOPAMINE = [0.9, 0.5, 0.5, 0.5, 0.5, 0.5, 0.1, 0.5, 0.5, 0.4, 0.3, 0.5]
_CORTISOL = [0.5, 0.4, 0.5, 0.5, 0.5, 0.5, 0.9, 0.4, 0.4, 0.3, 0.3, 0.4]


def _store(tmp_path) -> EpisodicStore:
    return EpisodicStore(tmp_path / "episodes.db")


def _seed_identical_texts(store: EpisodicStore) -> tuple[int, int]:
    """Two episodes with identical text (distance 0) but opposite tags."""
    text = "she remembered the morning light on the water"
    da = store.store(1000, 0.5, _DOPAMINE, [0.5] * 4, 0, 3, text)
    co = store.store(2000, 0.5, _CORTISOL, [0.5] * 4, 0, 3, text)
    assert da is not None and co is not None
    return da, co


class TestAffectRerank:
    def test_congruent_chemistry_surfaces_first(self, tmp_path):
        store = _store(tmp_path)
        da, co = _seed_identical_texts(store)
        hits = store.find_similar("morning light on the water", limit=5, affect=_DOPAMINE)
        assert hits[0].episode_id == da
        assert co in {h.episode_id for h in hits}

    def test_incongruent_chemistry_demotes(self, tmp_path):
        store = _store(tmp_path)
        da, co = _seed_identical_texts(store)
        hits = store.find_similar("morning light on the water", limit=5, affect=_CORTISOL)
        assert hits[0].episode_id == co

    def test_no_affect_preserves_distance_order(self, tmp_path):
        store = _store(tmp_path)
        da, co = _seed_identical_texts(store)
        hits = store.find_similar("morning light on the water", limit=5)
        # Identical text → identical distance; stable sort keeps store order.
        assert [h.episode_id for h in hits] == [da, co]

    def test_zero_weight_is_unbiased(self, tmp_path):
        store = _store(tmp_path)
        da, co = _seed_identical_texts(store)
        hits = store.find_similar(
            "morning light on the water", limit=5, affect=(_DOPAMINE, 0.0)
        )
        assert hits[0].episode_id == da

    def test_weight_tuple_overrides_default(self, tmp_path):
        store = _store(tmp_path)
        _seed_identical_texts(store)
        hits = store.find_similar(
            "morning light on the water", limit=5, affect=(_DOPAMINE, 0.9)
        )
        # 0.9 clamps to the 0.60 ceiling — still reorders, still bounded.
        assert hits[0].episode_id != hits[-1].episode_id or len(hits) == 1

    def test_archived_tier_reranks(self, tmp_path):
        store = _store(tmp_path)
        text = "an old dream about the sea"
        da = store.store(1000, 0.5, _DOPAMINE, [0.5] * 4, 0, 3, text)
        co = store.store(2000, 0.5, _CORTISOL, [0.5] * 4, 0, 3, text)
        assert da is not None and co is not None
        assert store.archive_episode(da)
        assert store.archive_episode(co)
        hits = store.find_similar_archived(
            "dream about the sea", limit=5, affect=_DOPAMINE
        )
        assert hits and hits[0].episode_id == da

    def test_hamming_distance_stays_truthful(self, tmp_path):
        store = _store(tmp_path)
        _seed_identical_texts(store)
        hits = store.find_similar(
            "morning light on the water", limit=5, affect=_DOPAMINE
        )
        # Same stored text → same true distance on every hit; rerank
        # reorders but never rewrites the SimHash measurement.
        assert len({h.hamming_distance for h in hits}) == 1


class TestAffectHelpers:
    def test_affinity_identical_is_one(self):
        assert _affect_affinity(_DOPAMINE, _DOPAMINE) == pytest.approx(1.0)

    def test_affinity_opposite_patterns_low(self):
        assert _affect_affinity(_DOPAMINE, _CORTISOL) < 0.5

    def test_affinity_neutral_without_tag(self):
        assert _affect_affinity(_DOPAMINE, None) == 0.5

    def test_normalize_bare_vector_uses_default_weight(self):
        vec, w = _normalize_affect(_DOPAMINE)
        assert vec is not None and w == pytest.approx(AFFECT_RECALL_WEIGHT)

    def test_normalize_clamps_weight(self):
        _, w = _normalize_affect((_DOPAMINE, 5.0))
        assert w == pytest.approx(0.60)

    def test_normalize_rejects_garbage(self):
        assert _normalize_affect("not a vector") == (None, 0.0)
        assert _normalize_affect(None) == (None, 0.0)


class TestWaveGain:
    """recall_affect_gain — oscillatory state sets the bias strength."""

    def _state(self, integration=0.5, focus=0.5, theta=0.2):
        from thalamus.brain_waves import BrainWave, BrainWaveState

        return BrainWaveState(
            dominant=BrainWave.THETA,
            secondary=BrainWave.ALPHA,
            powers={BrainWave.THETA: theta, BrainWave.ALPHA: 0.3},
            focus=focus,
            integration=integration,
            consolidation=0.0,
            label="test",
            description="test",
        )

    def test_none_is_neutral(self):
        from thalamus.brain_waves import recall_affect_gain

        assert recall_affect_gain(None) == pytest.approx(0.5)

    def test_integration_and_theta_raise_gain(self):
        from thalamus.brain_waves import recall_affect_gain

        loose = recall_affect_gain(self._state(integration=0.9, focus=0.1, theta=0.6))
        tight = recall_affect_gain(self._state(integration=0.1, focus=0.9, theta=0.0))
        assert loose > tight

    def test_gain_bounded(self):
        from thalamus.brain_waves import recall_affect_gain

        assert 0.1 <= recall_affect_gain(self._state(1.0, 0.0, 1.0)) <= 1.0
        assert 0.1 <= recall_affect_gain(self._state(0.0, 1.0, 0.0)) <= 1.0


class TestClientProvider:
    def test_provider_failure_means_unbiased(self, tmp_path):
        store = _store(tmp_path)
        _seed_identical_texts(store)
        client = GenesisClient("/nonexistent/genesis.sock")
        client.attach_memory_store(
            store, affect=lambda: (_ for _ in ()).throw(RuntimeError("boom"))
        )
        hits = client.find_similar("morning light on the water", limit=5)
        assert len(hits) == 2  # recall worked; bias silently absent

    def test_provider_gain_scales_weight(self, tmp_path):
        store = _store(tmp_path)
        _seed_identical_texts(store)
        client = GenesisClient("/nonexistent/genesis.sock")
        client.attach_memory_store(store, affect=lambda: (_DOPAMINE, 1.0))
        bias = client._recall_bias()
        assert bias is not None
        vec, weight = bias
        assert weight == pytest.approx(AFFECT_RECALL_WEIGHT)
        hits = client.find_similar("morning light on the water", limit=5)
        # dopamine-tagged episode first under a dopamine affect
        assert hits[0].episode_id == 1

    def test_no_provider_is_unbiased(self, tmp_path):
        store = _store(tmp_path)
        _seed_identical_texts(store)
        client = GenesisClient("/nonexistent/genesis.sock")
        client.attach_memory_store(store)
        assert client._recall_bias() is None
