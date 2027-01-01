"""Offline tests for infrastructure.archive_access — the cold-archive reader.

Builds tiny fixture archives under a tmp data dir and exercises the
inventory, JSON/JSONL, npz, and language-space query paths. No daemon.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from Self_World.Python.infrastructure import archive_access as aa


def _fixture_archives(root: Path) -> Path:
    arch = root / "archives"
    arch.mkdir(parents=True)
    (arch / "state.json.gz").write_bytes(
        gzip.compress(json.dumps({"version": 1, "self_model": {"x": 1}}).encode())
    )
    (arch / "edges.jsonl").write_text(
        '{"op": "add", "a": 1}\n{"op": "del", "a": 2}\nnot json\n{"op": "add", "a": 3}\n'
    )
    (arch / "plain.json").write_text(json.dumps({"hello": "world"}))
    np.savez(
        arch / "toy.npz",
        keys=np.array(["alpha", "beta", "alphabet"]),
        points=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.1, 0.0, 0.0]]),
        salience=np.array([0.5, 0.7, 0.9]),
        born_ms=np.array([1, 2, 3]),
        access=np.array([0, 4, 9]),
        meta=np.array(["{}", "{}", "{}"]),
        payload_blob=np.arange(12, dtype=np.uint8),
        payload_off=np.array([0, 4, 8]),
        payload_len=np.array([4, 4, 4]),
        payload_shape=np.array([[1, 4], [1, 4], [1, 4]]),
        payload_dtype=np.array(["u1", "u1", "u1"]),
    )
    return arch


def test_inventory_classifies(tmp_path: Path) -> None:
    _fixture_archives(tmp_path)
    entries = aa.inventory(tmp_path)
    kinds = {e.rel: e.kind for e in entries}
    assert kinds["state.json.gz"] == "json.gz"
    assert kinds["edges.jsonl"] == "jsonl"
    assert kinds["plain.json"] == "json"
    assert kinds["toy.npz"] == "npz"
    assert all(e.size >= 0 for e in entries)


def test_inventory_empty_dir(tmp_path: Path) -> None:
    assert aa.inventory(tmp_path) == []


def test_load_state_snapshot_and_summarize(tmp_path: Path) -> None:
    arch = _fixture_archives(tmp_path)
    state = aa.load_state_snapshot(arch / "state.json.gz")
    assert state["self_model"] == {"x": 1}
    summary = aa.summarize_state(state)
    assert summary["subsystem_count"] == 2
    assert summary["subsystems"]["self_model"]["keys"] == 1


def test_iter_jsonl_skips_bad_lines(tmp_path: Path) -> None:
    arch = _fixture_archives(tmp_path)
    recs = list(aa.iter_jsonl(arch / "edges.jsonl"))
    assert len(recs) == 3
    assert [r["op"] for r in recs] == ["add", "del", "add"]


def test_iter_edges_filter(tmp_path: Path) -> None:
    arch = _fixture_archives(tmp_path)
    adds = list(aa.iter_edges(arch / "edges.jsonl", op="add"))
    assert len(adds) == 2


def test_describe_npz(tmp_path: Path) -> None:
    arch = _fixture_archives(tmp_path)
    desc = aa.describe_npz(arch / "toy.npz")
    assert desc["arrays"]["keys"]["shape"] == [3]
    assert desc["arrays"]["points"]["shape"] == [3, 3]


def test_language_space_entry_and_search(tmp_path: Path) -> None:
    arch = _fixture_archives(tmp_path)
    hits = aa.language_space_search(arch / "toy.npz", "alph")
    assert {h["key"] for h in hits} == {"alpha", "alphabet"}
    entry = aa.language_space_entry(arch / "toy.npz", "beta")
    assert entry is not None
    assert entry["point"] == [1.0, 0.0, 0.0]
    assert entry["salience"] == pytest.approx(0.7)
    assert entry["access"] == 4
    assert aa.language_space_entry(arch / "toy.npz", "missing") is None


def test_language_space_nearest(tmp_path: Path) -> None:
    arch = _fixture_archives(tmp_path)
    near = aa.language_space_nearest(arch / "toy.npz", "alpha", k=2)
    assert near[0]["key"] == "alpha"
    assert near[0]["distance"] == pytest.approx(0.0)
    xyz = aa.language_space_nearest(arch / "toy.npz", (9.0, 9.0, 9.0), k=1)
    assert xyz[0]["key"] == "beta"


def test_manifold_summary(tmp_path: Path) -> None:
    arch = _fixture_archives(tmp_path)
    np.savez(
        arch / "manifold.npz",
        points=np.zeros((4, 4)),
        strand=np.array([0, 0, 1, 1], dtype=np.int8),
        scalars=np.array([0.5, 1.5]),
    )
    summary = aa.manifold_summary(arch / "manifold.npz")
    assert summary["points"] == [4, 4]
    assert summary["strand_count"] == 2
    assert summary["scalars"] == pytest.approx([0.5, 1.5])


def test_open_sqlite_ro(tmp_path: Path) -> None:
    import sqlite3

    (tmp_path / "archives").mkdir()
    db = tmp_path / "archives" / "snap.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE t (v TEXT)")
    conn.execute("INSERT INTO t VALUES ('fossil')")
    conn.commit()
    conn.close()
    ro = aa.open_sqlite_ro(db)
    assert ro.execute("SELECT v FROM t").fetchall() == [("fossil",)]
    with pytest.raises(sqlite3.OperationalError):
        ro.execute("INSERT INTO t VALUES ('x')")
    ro.close()
