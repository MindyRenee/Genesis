"""Offline tests for Inner_World.memory.archive_memory — the cold-archive
recall tier. Fixture archives under a tmp data dir; no daemon."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from Inner_World.Python.memory.archive_memory import ArchiveMemory


def _fixture(root: Path) -> Path:
    arch = root / "archives"
    arch.mkdir(parents=True)
    np.savez(
        arch / "language_space.npz",
        keys=np.array(["word:genesis", "concept:genesis", "word:other", "edge:a:b"]),
        kinds=np.array(["word", "concept", "word", "edge"]),
        points=np.array(
            [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [9.0, 9.0, 9.0], [5.0, 5.0, 5.0]]
        ),
        salience=np.array([0.5, 0.9, 0.1, 0.2]),
        reach=np.array([1.0] * 4),
        plasticity=np.array([1.0] * 4),
        born_ms=np.array([100, 200, 300, 400]),
        access=np.array([0, 50, 9999, 3]),
        meta=np.array(["{}"] * 4),
        payload_blob=np.zeros(16, dtype=np.uint8),
        payload_off=np.array([0, 4, 8, 12]),
        payload_len=np.array([4, 4, 4, 4]),
        payload_shape=np.array([[1, 4]] * 4),
        payload_dtype=np.array(["u1"] * 4),
    )
    (arch / "cognitive_state.old.json.gz").write_bytes(
        gzip.compress(json.dumps({"version": 1, "self_model": {"a": 1}}).encode())
    )
    return arch


def test_unavailable_dir_is_empty(tmp_path: Path) -> None:
    am = ArchiveMemory(tmp_path / "missing")
    assert am.available is False
    assert am.search("anything") == []
    assert am.recall("word:x") is None
    assert am.snapshots() == []
    assert am.describe()["available"] is False


def test_search_ranks_real_matches_only(tmp_path: Path) -> None:
    _fixture(tmp_path)
    am = ArchiveMemory(tmp_path)
    hits = am.search("genesis", limit=5)
    keys = [h["key"] for h in hits]
    # 'word:other' has massive access count but zero token match —
    # priors must never let it surface.
    assert "word:other" not in keys
    assert keys[0] in {"word:genesis", "concept:genesis"}
    assert all(h["source"] == "language_space" for h in hits)


def test_search_no_match_returns_empty(tmp_path: Path) -> None:
    _fixture(tmp_path)
    am = ArchiveMemory(tmp_path)
    assert am.search("quokka") == []
    assert am.search("") == []


def test_recall_full_entry(tmp_path: Path) -> None:
    _fixture(tmp_path)
    am = ArchiveMemory(tmp_path)
    entry = am.recall("word:genesis")
    assert entry is not None
    assert entry["point"] == pytest.approx([0.0, 0.0, 0.0])
    assert entry["access"] == 0
    assert entry["payload"] is not None
    assert am.recall("nonexistent") is None


def test_nearest_by_key(tmp_path: Path) -> None:
    _fixture(tmp_path)
    am = ArchiveMemory(tmp_path)
    hits = am.nearest("word:genesis", k=2)
    assert hits[0]["key"] == "word:genesis"
    assert hits[0]["distance"] == pytest.approx(0.0)


def test_snapshots_and_state(tmp_path: Path) -> None:
    _fixture(tmp_path)
    am = ArchiveMemory(tmp_path)
    snaps = am.snapshots()
    assert len(snaps) == 1
    assert snaps[0]["rel"] == "cognitive_state.old.json.gz"
    state = am.state_snapshot("cognitive_state.old.json.gz")
    assert state is not None and state["version"] == 1
    assert am.state_snapshot("nope.json.gz") is None


def test_describe_counts(tmp_path: Path) -> None:
    _fixture(tmp_path)
    am = ArchiveMemory(tmp_path)
    d = am.describe()
    assert d["available"] is True
    assert d["language_space_keys"] == 4
    assert d["kinds"]["npz"] == 1
