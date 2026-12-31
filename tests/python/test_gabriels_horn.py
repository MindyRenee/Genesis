"""Gabriel's horn — the geometric episodic store.

The horns meet tip-to-tip at the origin (``x = 0``): encode-side
episodes drift toward it under consolidation momentum, pass through
the shared throat superposition — the compression event — and come to
rest on the mirror side.
"""

from __future__ import annotations

import itertools

import pytest

from Inner_World.Python.latent_spaces.gabriels_horn import GabrielHornMemory


def _store(horn: GabrielHornMemory, eid: int, text: str, salience: float = 0.5) -> None:
    horn.store_episode(
        eid,
        timestamp=0,
        text=text,
        salience=salience,
        emotional_tag=None,
        event_type=0,
        source_module=4,
    )


def test_fresh_episode_enters_at_mouth() -> None:
    horn = GabrielHornMemory(depth_scale=10.0)
    _store(horn, 1, "a fresh memory about the garden")
    coord = horn._coords[1]
    assert coord.horn == 0
    assert coord.x == pytest.approx(horn.mouth_x, rel=0.05)
    assert coord.r == pytest.approx(1.0, abs=0.1)
    assert horn._records[1].text == "a fresh memory about the garden"
    assert not horn._records[1].compressed


def test_consolidation_momentum_reaches_origin() -> None:
    """Drift is steady — episodes keep traveling, they don't stall."""
    horn = GabrielHornMemory(depth_scale=10.0)
    _store(horn, 1, "momentum check " + "word " * 50)
    xs = []
    for _ in range(20):
        horn.consolidate(decay=0.3)
        xs.append(horn._coords[1].x)
    # Strictly decreasing while on the encode side — momentum, not
    # the old (1-r) stall near the mouth.
    assert xs[-1] < xs[0]
    assert all(b < a for a, b in itertools.pairwise(xs))


def test_throat_crossing_compresses_once() -> None:
    horn = GabrielHornMemory(depth_scale=4.0, max_text_chars=512)
    long_text = "the memory of a long conversation " * 30
    _store(horn, 1, long_text, salience=0.5)
    full_len = len(horn._records[1].text)
    for _ in range(60):
        horn.consolidate(decay=0.3)
    coord = horn._coords[1]
    rec = horn._records[1]
    assert coord.horn == 1
    assert coord.x <= horn.junction_x
    assert rec.compressed
    # Payload truncated to the throat bandwidth budget — once.
    throat_budget = round(horn.max_text_chars * horn._radius(horn.junction_x))
    assert len(rec.text) <= max(8, throat_budget)
    assert len(rec.text) < full_len


def test_mirror_side_decompresses() -> None:
    """Past the origin the trace does not freeze — it keeps
    traveling outward on a positive curve (fast near the throat,
    asymptotic at the mirror bell) until |x| reaches mouth_x."""
    horn = GabrielHornMemory(depth_scale=4.0)
    _store(horn, 1, "resting memory " + "detail " * 30)
    for _ in range(60):
        horn.consolidate(decay=0.3)
    assert horn._coords[1].horn == 1
    xs = []
    for _ in range(200):
        horn.consolidate(decay=0.3)
        xs.append(horn._coords[1].x)
    # Monotonic outward travel (dir=+1 → toward −mouth_x), decelerating.
    diffs = [xs[i + 1] - xs[i] for i in range(len(xs) - 1)]
    assert all(d <= 1e-12 for d in diffs)
    assert any(d < -1e-9 for d in diffs)  # it actually moved
    # Positive curve: step sizes shrink as |x| → mouth_x.
    assert diffs[-1] > diffs[len(diffs) // 2]  # tail smaller than mid
    assert abs(horn._coords[1].x) <= horn.mouth_x + 1e-9
    assert horn._coords[1].horn == 1


def test_crossing_enters_throat_exactly_once() -> None:
    """Episodes pass the bottleneck a single time — the throat count
    is append-only history, and rest is permanent."""
    horn = GabrielHornMemory(depth_scale=4.0)
    _store(horn, 1, "once " + "through " * 40)
    for _ in range(60):
        horn.consolidate(decay=0.3)
    throat_total = sum(horn._junction_counts.values())
    assert throat_total == 1
    for _ in range(10):
        horn.consolidate(decay=0.3)
    assert sum(horn._junction_counts.values()) == throat_total
    assert horn._coords[1].horn == 1


def test_resting_episode_recallable_anytime() -> None:
    """At rest past the origin the episode is still fully recallable —
    rest is a position, not a retirement."""
    horn = GabrielHornMemory(depth_scale=4.0)
    _store(horn, 1, "resting but reachable " + "memory " * 40)
    for _ in range(60):
        horn.consolidate(decay=0.3)
    coord = horn._coords[1]
    assert coord.horn == 1 and coord.x <= horn.junction_x
    hits = horn.search("resting but reachable", limit=5)
    assert hits and hits[0]["episode_id"] == 1
    assert horn.recall(1) is not None


def test_crossing_binds_throat_and_trace() -> None:
    horn = GabrielHornMemory(depth_scale=4.0)
    _store(horn, 1, "throat memory " + "content " * 40)
    _store(horn, 2, "throat memory " + "content " * 40)
    for _ in range(60):
        horn.consolidate(decay=0.3)
    # Both episodes passed through the shared throat lattice.
    assert sum(horn._junction_counts.values()) == 2
    assert 1 in horn._throat_trace
    assert horn.junction_similarity(1) is not None


def test_save_load_roundtrip(tmp_path) -> None:
    horn = GabrielHornMemory(depth_scale=4.0)
    _store(horn, 1, "persist me " + "across " * 40)
    _store(horn, 2, "and me " + "restarts " * 40, salience=0.9)
    for _ in range(60):
        horn.consolidate(decay=0.3)
    path = tmp_path / "horn_memory.npz"
    horn.save(path)

    restored = GabrielHornMemory(depth_scale=4.0)
    assert restored.load(path) == 2
    for eid in (1, 2):
        assert restored._coords[eid].horn == horn._coords[eid].horn
        assert restored._records[eid].text == horn._records[eid].text
        assert restored._records[eid].compressed == horn._records[eid].compressed
    # Throat and traces rebuild deterministically.
    assert sum(restored._junction_counts.values()) == 2
    assert set(restored._throat_trace) == {1, 2}


def test_save_load_sqlite_roundtrip(tmp_path) -> None:
    horn = GabrielHornMemory(depth_scale=4.0)
    _store(horn, 1, "persist me " + "across " * 40)
    horn.store_episode(
        2,
        timestamp=0,
        text="and me " + "restarts " * 40,
        salience=0.9,
        emotional_tag=[0.5, -0.2],
    )
    for _ in range(60):
        horn.consolidate(decay=0.3)
    path = tmp_path / "horn_memory.sqlite"
    horn.save(path)

    restored = GabrielHornMemory(depth_scale=4.0)
    assert restored.load(path) == 2
    for eid in (1, 2):
        c, rc = restored._coords[eid], restored._records[eid]
        hc, hr = horn._coords[eid], horn._records[eid]
        assert (c.x, c.r, c.theta, c.shell, c.bucket, c.horn) == (
            hc.x,
            hc.r,
            hc.theta,
            hc.shell,
            hc.bucket,
            hc.horn,
        )
        assert (rc.text, rc.salience, rc.compressed) == (hr.text, hr.salience, hr.compressed)
        assert rc.emotional_tag == hr.emotional_tag
    assert sum(restored._junction_counts.values()) == sum(horn._junction_counts.values())
    assert set(restored._throat_trace) == set(horn._throat_trace)
    # Recall and search resolve identically off the sqlite store.
    assert restored.recall(1) is not None
    assert restored.search("persist", limit=1)[0]["episode_id"] == 1


def test_npz_to_sqlite_conversion_carries_everything(tmp_path) -> None:
    """Loading npz then saving sqlite must flush the whole store —
    dirty sets track the sqlite file, not the in-memory state."""
    horn = GabrielHornMemory(depth_scale=4.0)
    _store(horn, 1, "convert me " + "fully " * 40)
    _store(horn, 2, "and me too " + "please " * 40)
    npz_path = tmp_path / "horn_memory.npz"
    sqlite_path = tmp_path / "horn_memory.sqlite"
    horn.save(npz_path)

    converted = GabrielHornMemory(depth_scale=4.0)
    assert converted.load(npz_path) == 2
    converted.save(sqlite_path)

    restored = GabrielHornMemory(depth_scale=4.0)
    assert restored.load(sqlite_path) == 2
    assert set(restored._records) == {1, 2}
    assert set(restored._coords) == {1, 2}


def test_sqlite_save_is_incremental(tmp_path) -> None:
    """A quiet save writes no episode/coord rows — only meta."""
    import sqlite3

    horn = GabrielHornMemory(depth_scale=4.0)
    _store(horn, 1, "first memory about gardens")
    path = tmp_path / "horn_memory.sqlite"
    horn.save(path)
    horn.save(path)  # nothing changed since — must stay fast/correct

    con = sqlite3.connect(path)
    try:
        n_ep = con.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]
        n_co = con.execute("SELECT COUNT(*) FROM coords").fetchone()[0]
        n_f = con.execute("SELECT COUNT(*) FROM fields").fetchone()[0]
    finally:
        con.close()
    assert n_ep == 1 and n_co == 1 and n_f > 0

    # A new episode dirties exactly its own rows.
    _store(horn, 2, "second memory about engines")
    horn.save(path)
    con = sqlite3.connect(path)
    try:
        assert con.execute("SELECT COUNT(*) FROM episodes").fetchone()[0] == 2
        assert con.execute("SELECT COUNT(*) FROM coords").fetchone()[0] == 2
    finally:
        con.close()


def test_search_and_recall() -> None:
    horn = GabrielHornMemory(depth_scale=4.0)
    _store(horn, 1, "the garden had tomatoes and basil")
    _store(horn, 2, "the engine overheated during the long drive")
    hits = horn.search("cooking in the garden", limit=2)
    assert hits and hits[0]["episode_id"] == 1
    rec = horn.recall(2)
    assert rec is not None and rec["record"].text.startswith("the engine")
    assert horn.recall(999) is None
