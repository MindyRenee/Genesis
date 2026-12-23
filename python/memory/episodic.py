"""Episodic memory — the mind's own long-term store.

This is her actual brain's memory: a SQLite-backed episodic store that
lives in the mind process, replacing the daemon's ``LtmStore`` for every
mind-facing memory operation. The daemon keeps the STM ring buffer
(body working memory) and the neurochemistry; consolidation *decisions*
and all long-term storage happen here.

Semantics mirror ``src/store/ltm.rs`` exactly:

- 64-bit SimHash fingerprints (FNV-1a unigrams + bigrams) for
  associative matching; Hamming distance is the similarity metric.
- Flag bits: DELETED=1, META_MEMORY=2, ARCHIVED=4 — same values as
  ``IndexEntry`` so migrated rows carry their flags verbatim.
- Source modules {0, 5, 8, 9} are auto-marked meta-memory, matching
  ``LtmStore::store``.
- Archived episodes leave the active set but stay retrievable;
  unarchiving floors salience at ``RECONSOLIDATION_SALIENCE_FLOOR`` and
  re-appends to the activation order, exactly like ``unarchive``.
- "Recent" means most-recently *activated* (``active_seq``), not
  highest ID — revived memories rejoin at the tail, as in
  ``active_ids``.
"""

from __future__ import annotations

import json
import logging
import math
import sqlite3
import threading
from pathlib import Path
from typing import Any

from genesis_client.exceptions import EpisodeNotFound
from genesis_client.types import (
    EPISODE_FLAG_ARCHIVED,
    EPISODE_FLAG_DELETED,
    EPISODE_FLAG_META,
    ArchivedEpisode,
    Episode,
    RecentEpisode,
    SimilarEpisode,
)

logger = logging.getLogger(__name__)

# IndexEntry flag bits (mirror of src/store/ltm.rs).
FLAG_DELETED = EPISODE_FLAG_DELETED
FLAG_META = EPISODE_FLAG_META
FLAG_ARCHIVED = EPISODE_FLAG_ARCHIVED

# Source modules whose episodes are always meta-memories (internal
# bookkeeping), matching LtmStore::store / store_meta.
META_MODULES = frozenset({0, 5, 8, 9})

# Salience floor applied when an archived episode is revived —
# retrieval is what earns a memory its warmth.
RECONSOLIDATION_SALIENCE_FLOOR = 0.65

# Association threshold — memories within this many SimHash bits are
# "associated" (mirror of ASSOCIATION_THRESHOLD in ltm.rs).
ASSOCIATION_THRESHOLD = 20

_SCHEMA = """
CREATE TABLE IF NOT EXISTS episodes (
    episode_id   INTEGER PRIMARY KEY,
    timestamp    INTEGER NOT NULL,
    salience     REAL    NOT NULL,
    assoc_hash   INTEGER NOT NULL,
    compact_tag  TEXT    NOT NULL,
    full_tag     TEXT    NOT NULL,
    event_type   INTEGER NOT NULL,
    source_module INTEGER NOT NULL,
    text         TEXT    NOT NULL,
    flags        INTEGER NOT NULL DEFAULT 0,
    active_seq   INTEGER
);
CREATE INDEX IF NOT EXISTS idx_active_seq
    ON episodes(active_seq) WHERE active_seq IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_episode_ts ON episodes(timestamp);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""


def _finite_clamp(v: float, lo: float, hi: float) -> float:
    """Mirror of state::sanitize::finite_clamp — NaN/inf collapse to lo."""
    import math

    if not math.isfinite(v):
        return lo
    return max(lo, min(hi, v))


# ─── SimHash (exact port of src/store/ltm.rs) ──────────────────────

_FNV_OFFSET = 0xCBF29CE484222325
_FNV_PRIME = 0x100000001B3
_MASK64 = (1 << 64) - 1


def _fnv1a_lower(data: bytes) -> int:
    h = _FNV_OFFSET
    for b in data:
        if 0x41 <= b <= 0x5A:  # ASCII A-Z → a-z, matching to_ascii_lowercase
            b += 0x20
        h ^= b
        h = (h * _FNV_PRIME) & _MASK64
    return h


def _fnv1a_lower_bigram(a: bytes, b: bytes) -> int:
    h = _FNV_OFFSET
    for byte in a:
        if 0x41 <= byte <= 0x5A:
            byte += 0x20
        h ^= byte
        h = (h * _FNV_PRIME) & _MASK64
    h ^= 0x20  # b' '
    h = (h * _FNV_PRIME) & _MASK64
    for byte in b:
        if 0x41 <= byte <= 0x5A:
            byte += 0x20
        h ^= byte
        h = (h * _FNV_PRIME) & _MASK64
    return h


def _words(text: str) -> list[str]:
    """Split on non-alphanumeric, mirroring Rust's char::is_alphanumeric."""
    words: list[str] = []
    cur: list[str] = []
    for ch in text:
        if ch.isalnum():
            cur.append(ch)
        elif cur:
            words.append("".join(cur))
            cur = []
    if cur:
        words.append("".join(cur))
    return words


def simhash(text: str) -> int:
    """64-bit SimHash fingerprint — exact port of the Rust version."""
    counts = [0] * 64
    words = _words(text)
    for w in words:
        h = _fnv1a_lower(w.encode("utf-8"))
        for i in range(64):
            counts[i] += 1 if h & (1 << i) else -1
    for i in range(len(words) - 1):
        h = _fnv1a_lower_bigram(words[i].encode("utf-8"), words[i + 1].encode("utf-8"))
        for j in range(64):
            counts[j] += 1 if h & (1 << j) else -1
    result = 0
    for i, c in enumerate(counts):
        if c > 0:
            result |= 1 << i
    return result


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


# ─── Affective recall ─────────────────────────────────────────────
#
# Mood-congruent memory: the chemistry she is in now biases which of
# the plausible memories surfaces. Episodes carry the 12-dim chemical
# snapshot taken at encoding (``full_tag``); the caller supplies the
# current snapshot plus a weight. Content similarity stays dominant —
# affect reorders candidates, it never overrides relevance — so the
# blend weight is hard-clamped below.

#: Maximum share of the recall score affect may contribute. At 0.30 a
#: congruent memory can lift past a slightly-more-similar one, but a
#: memory about something else still loses to a genuinely closer hit.
AFFECT_RECALL_WEIGHT = 0.30
_AFFECT_MAX_WEIGHT = 0.60
_TAG_DIMS = 12


def _affect_affinity(vector: list[float], tag: list[float] | None) -> float:
    """Centered-cosine similarity between two chemical snapshots → [0,1].

    Centering matters: raw chemical levels share a common baseline, so
    uncentered cosine mostly measures "how activated was she", not
    "was this the same mood". The pattern — which chemicals sit above
    her own baseline — is the affective signature. Constant or empty
    vectors carry no pattern and score neutral.
    """
    if not tag:
        return 0.5
    n = min(len(vector), len(tag), _TAG_DIMS)
    if n == 0:
        return 0.5
    a, b = vector[:n], tag[:n]
    ma, mb = sum(a) / n, sum(b) / n
    num = da = db = 0.0
    for i in range(n):
        xa, xb = a[i] - ma, b[i] - mb
        num += xa * xb
        da += xa * xa
        db += xb * xb
    if da <= 0.0 or db <= 0.0:
        return 0.5
    cos = num / math.sqrt(da * db)
    return (max(-1.0, min(1.0, cos)) + 1.0) / 2.0


def _normalize_affect(
    affect: Any,
) -> tuple[list[float] | None, float]:
    """Accept ``(vector, weight)`` or a bare vector; returns (vec, w)."""
    if affect is None:
        return None, 0.0
    if isinstance(affect, tuple) and len(affect) == 2 and isinstance(affect[1], (int, float)):
        vector, weight = affect
    else:
        vector, weight = affect, AFFECT_RECALL_WEIGHT
    try:
        vec = [
            _finite_clamp(float(v), 0.0, 1.0)
            for v in (list(vector) + [0.5] * _TAG_DIMS)[:_TAG_DIMS]
        ]
    except (TypeError, ValueError):
        return None, 0.0
    return vec, _finite_clamp(float(weight), 0.0, _AFFECT_MAX_WEIGHT)


def _hash_to_i64(h: int) -> int:
    """Bijection u64 → i64 for SQLite's signed INTEGER column."""
    h &= _MASK64
    return h - (1 << 64) if h >= (1 << 63) else h


def _i64_to_u64(v: int) -> int:
    """Inverse of _hash_to_i64."""
    return (v + (1 << 64)) & _MASK64 if v < 0 else v & _MASK64


# ─── Compact emotional tag (port of consolidation.rs) ─────────────

# NeurochemicalId::default_baseline for the three v3 chemicals not in
# the 12-element tag.
_OREXIN_BASELINE = 0.30
_EPINEPHRINE_BASELINE = 0.15
_MELATONIN_BASELINE = 0.10
_CORTISOL_RESTING = 0.02
_CORTISOL_PEAK = 0.08
_AROUSAL_GAIN = 3.0


def _cortisol_stress_fraction(cort: float) -> float:
    return _finite_clamp(
        (cort - _CORTISOL_RESTING) / (_CORTISOL_PEAK - _CORTISOL_RESTING), 0.0, 1.0
    )


def compact_tag_from_12(tag: list[float] | tuple[float, ...]) -> list[float]:
    """[arousal, valence, cortisol, dopamine] — mirrors compute_compact_tag."""
    t = list(tag) + [0.0] * 12
    da, srt, ne, ach, gaba, glu = t[0], t[1], t[2], t[3], t[4], t[5]
    cort, oxy, end, hist, adn = t[6], t[7], t[8], t[9], t[10]

    cort_stress = _cortisol_stress_fraction(cort)
    arousal_promoters = (
        ne * 0.20
        + hist * 0.15
        + da * 0.15
        + ach * 0.15
        + _OREXIN_BASELINE * 0.20
        + _EPINEPHRINE_BASELINE * 0.10
    )
    sleep_promoters = gaba * 0.25 + adn * 0.65 + _MELATONIN_BASELINE * 0.35
    net_drive = arousal_promoters - sleep_promoters
    total_input = net_drive * _AROUSAL_GAIN
    if total_input > 20.0:
        arousal = 1.0
    elif total_input < -20.0:
        arousal = 0.0
    else:
        arousal = 1.0 / (1.0 + pow(2.718281828459045, -total_input))
    arousal = _finite_clamp(arousal, 0.0, 1.0)

    glu_excess = max(glu - 0.70, 0.0)
    valence = (
        da * 0.25
        + srt * 0.25
        + oxy * 0.10
        + end * 0.15
        + ne * 0.10
        - cort_stress * 0.35
        - glu_excess * 0.15
        + da * srt * 0.10
    )
    return [arousal, _finite_clamp(valence, -1.0, 1.0), cort, da]


# ─── The store ────────────────────────────────────────────────────


class EpisodicStore:
    """SQLite-backed episodic memory for the mind process.

    Thread-safe: all access serializes on an internal lock; SQLite runs
    in WAL mode so read-only clients (the CLI, tools) can open the same
    file concurrently.
    """

    def __init__(self, path: str | Path, *, capacity: int = 65536) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._capacity = capacity
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self._path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    # ── internal helpers ──────────────────────────────────────────

    def _next_id(self) -> int:
        row = self._conn.execute(
            "SELECT COALESCE(MAX(episode_id),0)+1 AS n FROM episodes"
        ).fetchone()
        return int(row["n"])

    def _next_seq(self) -> int:
        row = self._conn.execute(
            "SELECT COALESCE(MAX(active_seq),0)+1 AS n FROM episodes"
        ).fetchone()
        return int(row["n"])

    def _row_to_episode(self, row: sqlite3.Row) -> Episode:
        return Episode(
            episode_id=int(row["episode_id"]),
            timestamp=int(row["timestamp"]),
            salience=float(row["salience"]),
            association_hash=_i64_to_u64(int(row["assoc_hash"])),
            compact_emotional_tag=json.loads(row["compact_tag"]),
            full_emotional_tag=json.loads(row["full_tag"]),
            event_type=int(row["event_type"]),
            source_module=int(row["source_module"]),
            text=row["text"],
        )

    @staticmethod
    def _is_active(flags: int) -> bool:
        return not (flags & (FLAG_DELETED | FLAG_ARCHIVED))

    # ── writes ────────────────────────────────────────────────────

    def store(
        self,
        timestamp: int,
        salience: float,
        full_tag: list[float],
        compact_tag: list[float],
        event_type: int,
        source_module: int,
        text: str,
    ) -> int | None:
        """Store an episode. Returns the episode ID, or None on failure."""
        try:
            with self._lock:
                flags = FLAG_META if source_module in META_MODULES else 0
                eid = self._insert(
                    timestamp,
                    salience,
                    full_tag,
                    compact_tag,
                    event_type,
                    source_module,
                    text,
                    flags,
                )
                self._conn.commit()
                return eid
        except sqlite3.Error as e:
            logger.warning("episodic store failed: %s", e)
            return None

    def store_meta(
        self,
        timestamp: int,
        salience: float,
        full_tag: list[float],
        compact_tag: list[float],
        event_type: int,
        source_module: int,
        text: str,
    ) -> int | None:
        """Store a meta-memory (association trace / dream insight)."""
        try:
            with self._lock:
                eid = self._insert(
                    timestamp,
                    salience,
                    full_tag,
                    compact_tag,
                    event_type,
                    source_module,
                    text,
                    FLAG_META,
                )
                self._conn.commit()
                return eid
        except sqlite3.Error as e:
            logger.warning("episodic store_meta failed: %s", e)
            return None

    def _insert(
        self,
        timestamp: int,
        salience: float,
        full_tag: list[float],
        compact_tag: list[float],
        event_type: int,
        source_module: int,
        text: str,
        flags: int,
    ) -> int:
        sal = _finite_clamp(float(salience), 0.0, 1.0)
        tag = [_finite_clamp(float(v), 0.0, 1.0) for v in full_tag[:12]]
        tag += [0.0] * (12 - len(tag))
        ctag = [
            _finite_clamp(float(v), -1.0 if i == 1 else 0.0, 1.0)
            for i, v in enumerate(compact_tag[:4])
        ]
        ctag += [0.0] * (4 - len(ctag))
        eid = self._next_id()
        seq = self._next_seq()
        self._conn.execute(
            "INSERT INTO episodes (episode_id, timestamp, salience, assoc_hash,"
            " compact_tag, full_tag, event_type, source_module, text, flags, active_seq)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                eid,
                int(timestamp),
                sal,
                _hash_to_i64(simhash(text)),
                json.dumps(ctag),
                json.dumps(tag),
                int(event_type) & 0xFF,
                int(source_module) & 0xFF,
                text,
                flags,
                seq,
            ),
        )
        return eid

    # ── client-API-compatible writes ──────────────────────────────

    def store_episode(
        self,
        timestamp: int,
        event_type: int,
        source_module: int,
        salience: float,
        emotional_tag: list[float],
        text: str,
    ) -> int | None:
        """Drop-in replacement for GenesisClient.store_episode."""
        if len(emotional_tag) != 12:
            raise ValueError(f"emotional_tag must have 12 elements, got {len(emotional_tag)}")
        text_bytes = text.encode("utf-8")
        if len(text_bytes) > 0xFFFF:
            text_bytes = text_bytes[:0xFFFF].decode("utf-8", errors="ignore").encode("utf-8")
        tag = [_finite_clamp(float(v), 0.0, 1.0) for v in emotional_tag]
        return self.store(
            timestamp,
            salience,
            tag,
            compact_tag_from_12(tag),
            event_type,
            source_module,
            text_bytes.decode("utf-8"),
        )

    def store_meta_episode(
        self,
        timestamp: int,
        event_type: int,
        source_module: int,
        salience: float,
        emotional_tag: list[float],
        compact_tag: list[float],
        text: str,
    ) -> int | None:
        """store_meta with caller-facing (event, module, tag, compact) order."""
        tag = [_finite_clamp(float(v), 0.0, 1.0) for v in (list(emotional_tag) + [0.5] * 12)[:12]]
        ctag = [_finite_clamp(float(v), 0.0, 1.0) for v in (list(compact_tag) + [0.5] * 4)[:4]]
        return self.store_meta(
            timestamp,
            salience,
            tag,
            ctag,
            event_type,
            source_module,
            text,
        )

    # ── reads ─────────────────────────────────────────────────────

    def retrieve_episode(self, episode_id: int) -> Episode:
        """Drop-in replacement for GenesisClient.retrieve_episode."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM episodes WHERE episode_id=?", (episode_id,)
            ).fetchone()
        if row is None or (int(row["flags"]) & FLAG_DELETED):
            raise EpisodeNotFound(f"episode {episode_id} not found")
        return self._row_to_episode(row)

    def _similar_scan(
        self, query_hash: int, limit: int, archived: bool, affect: Any = None
    ) -> list[SimilarEpisode]:
        if archived:
            sql = (
                "SELECT episode_id, timestamp, salience, assoc_hash FROM episodes"
                " WHERE flags & ? = ? AND flags & ? = 0"
            )
            params: tuple = (FLAG_ARCHIVED, FLAG_ARCHIVED, FLAG_DELETED | FLAG_META)
        else:
            sql = (
                "SELECT episode_id, timestamp, salience, assoc_hash FROM episodes"
                " WHERE active_seq IS NOT NULL AND flags & ? = 0"
            )
            params = (FLAG_META,)
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        scored = [
            (
                int(r["episode_id"]),
                hamming_distance(query_hash, _i64_to_u64(int(r["assoc_hash"]))),
                int(r["timestamp"]),
                float(r["salience"]),
            )
            for r in rows
        ]
        scored.sort(key=lambda t: t[1])
        pool = scored[: max(limit * 4, 24)]
        if affect is not None and pool:
            reranked = self._affect_rerank(pool, affect)
            return [
                SimilarEpisode(episode_id=i, hamming_distance=d, timestamp=ts, salience=s)
                for _, d, i, ts, s in reranked[:limit]
            ]
        return [
            SimilarEpisode(episode_id=i, hamming_distance=d, timestamp=ts, salience=s)
            for i, d, ts, s in pool[:limit]
        ]

    def _affect_rerank(
        self, pool: list[tuple[int, int, int, float]], affect: Any
    ) -> list[tuple[float, int, int, int, float]]:
        """Reorder Hamming candidates by blended content+affect score.

        ``pool`` rows are ``(episode_id, distance, timestamp, salience)``
        sorted by distance. Returns ``(score, distance, id, ts, sal)``
        sorted by score desc, distance asc. ``hamming_distance`` on the
        results stays truthful — callers' association gates still see
        the real SimHash distance.
        """
        vector, weight = _normalize_affect(affect)
        if vector is None or weight <= 0.0:
            return [(1.0 - d / 64.0, d, i, ts, s) for i, d, ts, s in pool]
        ids = [i for i, _, _, _ in pool]
        marks = ",".join("?" * len(ids))
        with self._lock:
            rows = self._conn.execute(
                f"SELECT episode_id, full_tag FROM episodes WHERE episode_id IN ({marks})",
                ids,
            ).fetchall()
        tags = {int(r["episode_id"]): json.loads(r["full_tag"]) for r in rows}
        out = []
        for i, d, ts, s in pool:
            content = 1.0 - d / 64.0
            aff = _affect_affinity(vector, tags.get(i))
            out.append((content * (1.0 - weight) + aff * weight, d, i, ts, s))
        out.sort(key=lambda t: (-t[0], t[1]))
        return out

    def find_similar(
        self, query: str, limit: int = 10, *, affect: Any = None
    ) -> list[SimilarEpisode]:
        """Drop-in replacement for GenesisClient.find_similar.

        ``affect`` is ``(chemical_vector, weight)`` or a bare 12-dim
        chemical vector — the mood-congruence bias described at
        ``AFFECT_RECALL_WEIGHT``. Omit for pure content recall.
        """
        return self._similar_scan(simhash(query), limit, archived=False, affect=affect)

    def find_similar_archived(
        self, query: str, limit: int = 10, *, affect: Any = None
    ) -> list[SimilarEpisode]:
        """Drop-in replacement for GenesisClient.find_similar_archived.

        Same affective recall as ``find_similar`` — a memory worth
        reviving should surface under the mood it was laid down in.
        """
        return self._similar_scan(simhash(query), limit, archived=True, affect=affect)

    def get_recent_episodes(
        self, limit: int = 20, source_module: int | None = None
    ) -> list[RecentEpisode]:
        """Drop-in replacement for GenesisClient.get_recent_episodes."""
        limit = max(1, min(limit, 255))
        with self._lock:
            if source_module is None:
                rows = self._conn.execute(
                    "SELECT * FROM episodes WHERE active_seq IS NOT NULL"
                    " ORDER BY active_seq DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM episodes WHERE active_seq IS NOT NULL AND source_module=?"
                    " ORDER BY active_seq DESC LIMIT ?",
                    (source_module, limit),
                ).fetchall()
        return [
            RecentEpisode(
                episode_id=int(r["episode_id"]),
                timestamp=int(r["timestamp"]),
                salience=float(r["salience"]),
                event_type=int(r["event_type"]),
                source_module=int(r["source_module"]),
                text=r["text"],
            )
            for r in rows
        ]

    def search_episodes(self, limit: int = 1000, offset: int = 0) -> list[RecentEpisode]:
        """Drop-in replacement for GenesisClient.search_episodes.

        Pages active episodes in ascending episode-ID order — the same
        order the daemon's SEARCH_EPISODES returns, which sleep
        compression relies on for stable iteration. Paginates
        internally like the wire client (1000 rows per page).
        """
        out: list[RecentEpisode] = []
        while len(out) < limit:
            page_offset = offset + len(out)
            with self._lock:
                rows = self._conn.execute(
                    "SELECT * FROM episodes WHERE active_seq IS NOT NULL"
                    " ORDER BY episode_id ASC LIMIT 1000 OFFSET ?",
                    (page_offset,),
                ).fetchall()
            if not rows:
                break
            out.extend(
                RecentEpisode(
                    episode_id=int(r["episode_id"]),
                    timestamp=int(r["timestamp"]),
                    salience=float(r["salience"]),
                    event_type=int(r["event_type"]),
                    source_module=int(r["source_module"]),
                    text=r["text"],
                )
                for r in rows
            )
            if len(rows) < 1000:
                break
        return out[:limit]

    def search_archived(self, limit: int = 1000, offset: int = 0) -> list[ArchivedEpisode]:
        """Drop-in replacement for GenesisClient.search_archived.

        Paginates internally (1000 rows per page) like the wire client.
        """
        out: list[ArchivedEpisode] = []
        while len(out) < limit:
            page_offset = offset + len(out)
            with self._lock:
                rows = self._conn.execute(
                    "SELECT episode_id, timestamp, salience, flags, source_module, compact_tag"
                    " FROM episodes WHERE flags & ? != 0 AND flags & ? = 0"
                    " ORDER BY episode_id ASC LIMIT 1000 OFFSET ?",
                    (FLAG_ARCHIVED, FLAG_DELETED, page_offset),
                ).fetchall()
            if not rows:
                break
            out.extend(
                ArchivedEpisode(
                    episode_id=int(r["episode_id"]),
                    timestamp=int(r["timestamp"]),
                    salience=float(r["salience"]),
                    flags=int(r["flags"]),
                    source_module=int(r["source_module"]),
                    emotional_tag=tuple(json.loads(r["compact_tag"])),
                )
                for r in rows
            )
            if len(rows) < 1000:
                break
        return out[:limit]

    # ── lifecycle ops ─────────────────────────────────────────────

    def archive_episode(self, episode_id: int) -> bool:
        """Drop-in replacement for GenesisClient.archive_episode."""
        with self._lock:
            row = self._conn.execute(
                "SELECT flags FROM episodes WHERE episode_id=?", (episode_id,)
            ).fetchone()
            if row is None or (int(row["flags"]) & FLAG_DELETED):
                return False
            if int(row["flags"]) & FLAG_ARCHIVED:
                return True
            self._conn.execute(
                "UPDATE episodes SET flags = flags | ?, active_seq = NULL WHERE episode_id=?",
                (FLAG_ARCHIVED, episode_id),
            )
            self._conn.commit()
            return True

    def unarchive_episode(self, episode_id: int) -> bool:
        """Drop-in replacement for GenesisClient.unarchive_episode."""
        with self._lock:
            row = self._conn.execute(
                "SELECT flags, salience FROM episodes WHERE episode_id=?", (episode_id,)
            ).fetchone()
            if row is None or not (int(row["flags"]) & FLAG_ARCHIVED):
                return False
            if int(row["flags"]) & FLAG_DELETED:
                return False
            new_sal = max(float(row["salience"]), RECONSOLIDATION_SALIENCE_FLOOR)
            self._conn.execute(
                "UPDATE episodes SET flags = flags & ~?, salience=?, active_seq=?"
                " WHERE episode_id=?",
                (FLAG_ARCHIVED, new_sal, self._next_seq(), episode_id),
            )
            self._conn.commit()
            return True

    def delete_episode(self, episode_id: int) -> bool:
        """Drop-in replacement for GenesisClient.delete_episode."""
        with self._lock:
            row = self._conn.execute(
                "SELECT flags FROM episodes WHERE episode_id=?", (episode_id,)
            ).fetchone()
            if row is None or (int(row["flags"]) & FLAG_DELETED):
                return False
            self._conn.execute(
                "UPDATE episodes SET flags = flags | ?, active_seq = NULL WHERE episode_id=?",
                (FLAG_DELETED, episode_id),
            )
            self._conn.commit()
            return True

    # ── stats ─────────────────────────────────────────────────────

    def count(self) -> int:
        """Active episodes (non-deleted, non-archived) — matches ltm.count()."""
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS n FROM episodes WHERE flags & ? = 0 AND flags & ? = 0",
                (FLAG_DELETED, FLAG_ARCHIVED),
            ).fetchone()
        return int(row["n"])

    def count_archived(self, source_module: int | None = None) -> int:
        """Archived, non-deleted episodes — optionally one source module."""
        sql = "SELECT COUNT(*) AS n FROM episodes WHERE flags & ? != 0 AND flags & ? = 0"
        params: list[Any] = [FLAG_ARCHIVED, FLAG_DELETED]
        if source_module is not None:
            sql += " AND source_module = ?"
            params.append(source_module)
        with self._lock:
            row = self._conn.execute(sql, params).fetchone()
        return int(row["n"])

    def capacity(self) -> int:
        return self._capacity

    def memory_stats(self, stm_count: int) -> Any:
        """Composite MemoryStats: STM from the daemon, LTM from here."""
        from genesis_client.types import MemoryStats

        return MemoryStats(
            stm_count=stm_count,
            ltm_count=self.count(),
            ltm_capacity=self._capacity,
        )

    # ── association-engine accessors (mirror LtmStore) ────────────

    def active_episode_ids(self) -> list[int]:
        """Active IDs in activation order (the active_ids analogue)."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT episode_id FROM episodes WHERE active_seq IS NOT NULL"
                " ORDER BY active_seq ASC"
            ).fetchall()
        return [int(r["episode_id"]) for r in rows]

    def recent_episode_ids(self, limit: int) -> list[int]:
        """Most recently activated IDs, newest first."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT episode_id FROM episodes WHERE active_seq IS NOT NULL"
                " ORDER BY active_seq DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [int(r["episode_id"]) for r in rows]

    def active_entries(self) -> list[tuple[int, int]]:
        """(episode_id, assoc_hash) for every active entry, incl. meta."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT episode_id, assoc_hash FROM episodes"
                " WHERE active_seq IS NOT NULL ORDER BY active_seq ASC"
            ).fetchall()
        return [(int(r["episode_id"]), _i64_to_u64(int(r["assoc_hash"]))) for r in rows]

    def episode_hash(self, episode_id: int) -> int | None:
        """SimHash of an episode; None for unknown/deleted IDs."""
        with self._lock:
            row = self._conn.execute(
                "SELECT assoc_hash, flags FROM episodes WHERE episode_id=?", (episode_id,)
            ).fetchone()
        if row is None or (int(row["flags"]) & FLAG_DELETED):
            return None
        return _i64_to_u64(int(row["assoc_hash"]))

    def episode_text(self, episode_id: int) -> str | None:
        """Text of an episode, or None if unknown/deleted."""
        try:
            return self.retrieve_episode(episode_id).text
        except EpisodeNotFound:
            return None

    # ── migration import ──────────────────────────────────────────

    def import_row(self, row: dict[str, Any]) -> None:
        """Insert one exported episode verbatim (ids, flags, order).

        ``active_seq`` is normalized against the flag bits: archived
        and deleted rows never carry an activation slot, matching the
        daemon's invariant that only live episodes sit in ``active_ids``.
        """
        flags = int(row.get("flags", 0))
        active_seq = row.get("active_seq", -1)
        seq: int | None = None
        if int(active_seq) >= 0 and not (flags & (FLAG_ARCHIVED | FLAG_DELETED)):
            seq = int(active_seq)
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO episodes (episode_id, timestamp, salience,"
                " assoc_hash, compact_tag, full_tag, event_type, source_module,"
                " text, flags, active_seq) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (
                    int(row["id"]),
                    int(row["ts"]),
                    float(row["salience"]),
                    _hash_to_i64(int(row["assoc_hash"])),
                    json.dumps(row["compact"]),
                    json.dumps(row["full"]),
                    int(row["event_type"]),
                    int(row["source_module"]),
                    row["text"],
                    flags,
                    seq,
                ),
            )
            self._conn.commit()


# ─── Shared instance ───────────────────────────────────────────────

_STORES: dict[str, EpisodicStore] = {}
_STORES_LOCK = threading.Lock()


def get_store(data_dir: str | Path | None = None) -> EpisodicStore:
    """Process-wide EpisodicStore for the canonical data dir.

    Resolves ``GENESIS_DATA_DIR`` / ``~/.local/share/genesis`` via
    infrastructure.config — the same location the daemon uses.
    """
    if data_dir is None:
        from infrastructure.config import default_data_dir

        data_dir = default_data_dir()
    key = str(Path(data_dir).resolve())
    with _STORES_LOCK:
        store = _STORES.get(key)
        if store is None:
            store = EpisodicStore(Path(key) / "episodes.db")
            _STORES[key] = store
        return store
