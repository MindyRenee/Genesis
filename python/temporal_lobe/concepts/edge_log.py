"""Canonical edge log — the single source of truth for relationships.

The concept network's edge list is a fold over this log, not an
independently persisted structure. Everything else that looks like a
relationship store — the cognitive_state.json edge array, the archive
edge table, the holographic npz — is either a derived view of this
log or a separate tier (cold typed associations) with its own scope.

Semantics: append-only, last-write-wins per edge key.

- ``assert`` — upsert an edge. Carries absolute weight; re-asserting
  an existing edge records the new weight (reinforcement).
- ``retract`` — tombstone an edge. Fold drops it.
- ``snapshot`` — replace the entire fold base. Used by bulk rewrites
  (sleep compression) and by seeding an empty log from a live network.
  Everything before a snapshot line is dead history once compaction
  runs.

Compaction rewrites the file as a single snapshot line of the live
fold, then appends nothing else — history is a debugging aid, not a
requirement.

Derivability: edges whose content is a function of the embedding
geometry (untyped associations created by machine pipelines —
hub_attachment, semantic bridges, co-occurrence) are never logged.
They are recomputed at query time by the similarity provider. The
log holds only earned facts: typed relational claims and untyped
associations with asserted or observed provenance.

Decay is a fold-time policy (``decay_fn``), off by default — the log
stores raw earned weights and lets the reader price them.
"""

from __future__ import annotations

import json
import logging
import math
import os
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any, TextIO

from self.language_ingest import get_bytes, put_bytes
from self.language_space import LanguageSpace

from genesis_client.swallow import note_swallowed

from .types import Edge, RelationType

logger = logging.getLogger(__name__)


# Origins produced by machine pipelines — statistics materialized as
# edges. Combined with an untyped relation these edges carry no
# information the embedding field cannot recompute, so they are
# derivable and never enter the canonical log.
DERIVABLE_ORIGINS: frozenset[str] = frozenset(
    {
        "hub_attachment",
        "co_occurrence",
        "associative_bridge",
        "semantic_bridge",
        "semantic_connect",
        "semantic",
        "bridge_creation",
        "bridge",
        "global_connect",
        "dedupe",
        "inferred",
    }
)

# Relations that are pure geometry — a typed relation is always a
# factual claim (even a weakly provenanced one), but these three only
# assert "these are associated", which is exactly what similarity
# measures. With a derivable origin they are redundant storage.
GEOMETRIC_RELATIONS: frozenset[RelationType] = frozenset(
    {
        RelationType.RELATED_TO,
        RelationType.BRIDGES,
        RelationType.SIMILAR_TO,
    }
)

# Provenance tier for network-learned claims: origins of the form
# ``web:<domain>`` (e.g. ``web:en.wikipedia.org``) mark edges whose
# only evidence is fetched web content. They are canonical — a typed
# relation is a factual claim no matter who asserted it — but the
# prefix makes them quarantinable: recall and consolidation can price
# or exclude untrusted-source claims without touching taught
# (``stated``, ``cognition_lesson``), observed, or conversational
# knowledge. Teaching-protection and decay rules that match exact
# teaching origins never match this prefix.
WEB_ORIGIN_PREFIX = "web:"

# Cap on per-concept remembered web sources (see
# ``AutonomousLearner._record_web_source``): provenance must not
# become an unbounded growth channel.
WEB_SOURCES_CAP = 8


def web_origin(domain_or_url: str) -> str:
    """Canonical origin for a network-learned edge from a web domain.

    Accepts a bare domain (``en.wikipedia.org``) or a full URL and
    returns ``web:<domain>`` with the domain lowercased and any port,
    credentials, or path stripped. Unparseable input maps to
    ``web:unknown`` rather than raising — provenance must never break
    the learning pipeline.
    """
    raw = (domain_or_url or "").strip().lower()
    if "://" in raw:
        raw = raw.split("://", 1)[1]
    raw = raw.split("/")[0].split("?")[0].split("#")[0]
    if "@" in raw:
        raw = raw.rsplit("@", 1)[1]
    # Strip port (careful: IPv6 literals carry colons in brackets).
    if raw.startswith("["):
        raw = raw.split("]")[0] + "]" if "]" in raw else raw
    elif raw.count(":") == 1:
        raw = raw.split(":")[0]
    raw = raw.strip(".")
    if not raw or any(ch.isspace() for ch in raw):
        return f"{WEB_ORIGIN_PREFIX}unknown"
    return f"{WEB_ORIGIN_PREFIX}{raw}"


def is_web_origin(origin: str) -> bool:
    """True if this edge origin marks network-learned (untrusted-source) content."""
    return origin == "web" or origin.startswith(WEB_ORIGIN_PREFIX)


def web_domain_of(origin: str) -> str | None:
    """The source domain of a web origin, or None for non-web origins."""
    if origin == "web":
        return "unknown"
    if origin.startswith(WEB_ORIGIN_PREFIX):
        domain = origin[len(WEB_ORIGIN_PREFIX) :]
        return domain or "unknown"
    return None


def is_derivable_edge(relation: RelationType | str, origin: str) -> bool:
    """True if this edge is pipeline-generated geometry, not an earned fact.

    Derivable edges must never be persisted — they are recomputed at
    query time by the similarity provider. The rule is intentionally
    asymmetric:

    - Typed relations are always canonical: ``is_a``, ``causes``,
      ``calls`` are claims that similarity cannot reconstruct, no
      matter which pipeline produced them.
    - Untyped relations (``related_to``, ``bridges``, ``similar_to``)
      are derivable only with a KNOWN pipeline origin. Unlisted
      provenance defaults to canonical — a false positive costs
      decay bandwidth; a false negative loses an irrecoverable
      experiential binding (sleep-replay links, introspection
      associations, sensory co-activation).
    """
    rel_value = relation.value if isinstance(relation, RelationType) else relation
    if rel_value not in {r.value for r in GEOMETRIC_RELATIONS}:
        return False
    return origin in DERIVABLE_ORIGINS


def edge_key(source: str, target: str, relation: str) -> str:
    """Stable string key for an edge triple (used as fold map key)."""
    return f"{source}	{target}	{relation}"


class EdgeLog:
    """Append-only canonical store for concept-network edges.

    The log file is JSONL: one event per line. Append is O(1) and
    crash-safe (a torn last line is detected and skipped on fold).
    ``fold()`` replays the log into the live edge map; ``compact()``
    rewrites it as a single snapshot.

    Thread-safe: all mutating calls serialize on an internal lock.
    """

    def __init__(self, path: Path, decay_fn: Callable[[Edge, int], float] | None = None) -> None:
        self._path = Path(path)
        self._lock = threading.RLock()
        self._fh: TextIO | None = None
        # Fold-time decay policy: (edge, now_ms) -> effective weight.
        # None = raw earned weights (default). The mechanism lives
        # here so policy can be activated without touching callers.
        self._decay_fn = decay_fn
        self._open()

    @property
    def path(self) -> Path:
        return self._path

    @property
    def is_empty(self) -> bool:
        """True when the log holds no events.

        The file itself is created at open time (``a+``), so existence
        is meaningless — only a non-empty log is authoritative.
        """
        try:
            return self._path.stat().st_size == 0
        except OSError:
            return True

    def _open(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        # a+ so fold() can read from the start and append writes at end
        self._fh = open(self._path, "a+", encoding="utf-8")
        self._fh.seek(0, os.SEEK_END)
        if self._fh.tell():
            with open(self._path, "rb") as tail:
                tail.seek(-1, os.SEEK_END)
                if tail.read(1) != b"\n":
                    self._fh.write("\n")
                    self._fh.flush()

    def close(self) -> None:
        with self._lock:
            if self._fh is not None:
                self._fh.flush()
                os.fsync(self._fh.fileno())
                self._fh.close()
                self._fh = None

    def __enter__(self) -> EdgeLog:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ─── Writes ─────────────────────────────────────────────────

    def _write(self, event: dict[str, Any]) -> None:
        # Self-heal rather than assert. A handle can be present but
        # closed: `compact` closes it before `os.replace` so the new
        # file is the one we append to, and if the rename (or the
        # reopen that follows it) fails, `_fh` is left non-None and
        # closed. An `assert` would pass in that state and then raise
        # "I/O operation on closed file" from the write itself — and
        # `assert` is stripped entirely under `python -O`. Reopening
        # here keeps a single transient ENOSPC/EACCES from permanently
        # breaking all relationship learning.
        fh = self._fh
        if fh is None or fh.closed:
            self._open()
            fh = self._fh
            if fh is None:  # pragma: no cover - _open raises on failure
                raise OSError("edge log handle unavailable")
        fh.write(json.dumps(event, separators=(",", ":")) + "\n")

    def assert_edge(
        self,
        source: str,
        target: str,
        relation: RelationType,
        weight: float,
        origin: str,
        created_at: int,
    ) -> bool:
        """Append an assert event. Returns False if the edge is derivable.

        Derivable edges are rejected at the boundary — callers can
        pass every edge blindly and the log enforces the rule.
        """
        if is_derivable_edge(relation, origin):
            return False
        with self._lock:
            self._write(
                {
                    "op": "assert",
                    "source": source,
                    "target": target,
                    "relation": relation.value,
                    "weight": weight,
                    "origin": origin,
                    "created_at": created_at,
                }
            )
            if self._fh is not None:
                self._fh.flush()
        return True

    def retract_edge(
        self,
        source: str,
        target: str,
        relation: RelationType,
    ) -> None:
        """Append a tombstone for an edge triple."""
        with self._lock:
            self._write(
                {
                    "op": "retract",
                    "source": source,
                    "target": target,
                    "relation": relation.value,
                }
            )
            if self._fh is not None:
                self._fh.flush()

    def snapshot(self, edges: list[Edge]) -> None:
        """Append a full-state snapshot, resetting the fold base."""
        payload = [
            {
                "source": e.source,
                "target": e.target,
                "relation": e.relation.value,
                "weight": e.weight,
                "origin": e.origin,
                "created_at": e.created_at,
            }
            for e in edges
            if not is_derivable_edge(e.relation, e.origin)
        ]
        with self._lock:
            self._write({"op": "snapshot", "edges": payload})
            if self._fh is not None:
                self._fh.flush()
                os.fsync(self._fh.fileno())

    def sync(self) -> None:
        """Flush + fsync pending appends (called at save points)."""
        with self._lock:
            if self._fh is not None:
                self._fh.flush()
                os.fsync(self._fh.fileno())

    # ─── Reads ──────────────────────────────────────────────────

    def fold(self, now_ms: int = 0) -> dict[str, Edge]:
        """Replay the log into the live edge map (last write wins).

        Returns ``{key: Edge}`` for every live (non-retracted,
        non-derivable) edge. ``now_ms`` is passed to the decay policy
        when one is attached; weights are stored raw either way —
        decay, when enabled, prices at fold time rather than mutating
        history.
        """
        live: dict[str, Edge] = {}
        with self._lock:
            if self._fh is not None:
                self._fh.flush()
            try:
                with open(self._path, encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            ev = json.loads(line)
                        except json.JSONDecodeError:
                            continue  # torn tail from a crash — skip
                        self._apply(ev, live)
            except FileNotFoundError:
                return {}
        if self._decay_fn is not None and now_ms:
            for e in live.values():
                e.weight = max(0.0, min(1.0, self._decay_fn(e, now_ms)))
        return live

    @staticmethod
    def _apply(ev: dict[str, Any], live: dict[str, Edge]) -> None:
        # The log is a durable persistence boundary. Malformed but valid JSON
        # must be isolated to that event rather than crashing the restore.
        if not isinstance(ev, dict):
            return
        op = ev.get("op")
        if op == "snapshot":
            entries = ev.get("edges")
            if not isinstance(entries, list):
                return
            live.clear()
            for e in entries:
                if isinstance(e, dict):
                    EdgeLog._apply({**e, "op": "assert"}, live)
            return

        source = ev.get("source")
        target = ev.get("target")
        relation = ev.get("relation")
        if not isinstance(source, str) or not source:
            return
        if not isinstance(target, str) or not target:
            return
        if not isinstance(relation, str) or not relation:
            return
        key = edge_key(source, target, relation)
        if op == "assert":
            try:
                rel = RelationType(relation)
            except ValueError:
                return
            origin = ev.get("origin", "")
            if not isinstance(origin, str):
                return
            if is_derivable_edge(rel, origin):
                live.pop(key, None)
                return
            try:
                weight = float(ev.get("weight", 0.5))
                if not math.isfinite(weight):
                    return
                weight = max(0.0, min(1.0, weight))
                created_at = int(ev.get("created_at", 0))
            except (TypeError, ValueError, OverflowError):
                return
            existing = live.get(key)
            live[key] = Edge(
                source=source,
                target=target,
                relation=rel,
                weight=weight,
                created_at=created_at or (existing.created_at if existing else 0),
                origin=origin,
            )
        elif op == "retract":
            live.pop(key, None)

    def __len__(self) -> int:
        return len(self.fold())

    # ─── Compaction ─────────────────────────────────────────────

    def compact(self) -> int:
        """Rewrite the log as a single snapshot of the live fold.

        Returns the number of live edges written. Atomic via
        temp-file + rename; the fold is taken under the lock so no
        append can interleave mid-compaction.
        """
        with self._lock:
            if self._fh is not None:
                self._fh.flush()
            live = self.fold()
            edges = [
                {
                    "source": e.source,
                    "target": e.target,
                    "relation": e.relation.value,
                    "weight": e.weight,
                    "origin": e.origin,
                    "created_at": e.created_at,
                }
                for _, e in sorted(live.items())
            ]
            fd, tmp = tempfile.mkstemp(dir=self._path.parent, prefix="edge_log_", suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    payload = json.dumps({"op": "snapshot", "edges": edges}, separators=(",", ":"))
                    f.write(payload + "\n")
                    f.flush()
                    os.fsync(f.fileno())
                # Close before rename so the new file is the one we append to
                if self._fh is not None:
                    self._fh.close()
                os.replace(tmp, self._path)
                self._open()
            except Exception:
                try:
                    os.unlink(tmp)
                except OSError as cleanup_e:
                    note_swallowed(
                        "temporal_lobe.concepts.edge_log.compact",
                        cleanup_e,
                    )
                # Test for *closed*, not just None. The handle was
                # closed above before the rename, so on a rename
                # failure it is still a live reference to a closed file
                # and `is None` is False — leaving the log permanently
                # unable to accept a write. `_write` also self-heals,
                # but repair it here so `fold()` works too.
                if self._fh is None or self._fh.closed:
                    self._open()
                raise
        return len(edges)


def open_edge_log(
    data_dir: str | Path,
    decay_fn: Callable[[Edge, int], float] | None = None,
) -> EdgeLog | SpaceEdgeLog:
    """Open the canonical edge log — fed by the language latent space.

    The stream used to live in ``edge_log.jsonl``; its events now live
    inside the space's image (``language_space.npz``). The file-based
    ``EdgeLog`` class remains for tooling and tests that work on a
    path directly.
    """
    from self.language_space import open_language_space

    return SpaceEdgeLog(open_language_space(data_dir), decay_fn=decay_fn)


class SpaceEdgeLog:
    """The canonical edge log, living inside her language latent space.

    Same event-log semantics as ``EdgeLog`` — assert, retract,
    snapshot, fold — but the JSONL stream is a blob deposit in the
    ``LanguageSpace``, not a file. Events replay identically; the
    ``path`` property points at the space image so size-based
    compaction bookkeeping keeps working.
    """

    BOX = "edge_log.jsonl"

    def __init__(
        self,
        space: LanguageSpace,
        decay_fn: Callable[[Edge, int], float] | None = None,
    ) -> None:
        self._space = space
        self._lock = threading.RLock()
        self._decay_fn = decay_fn
        self._events: list[dict[str, Any]] = []
        # The serialized stream, maintained incrementally. Every write used
        # to re-dump all events — O(n) serialization per edge, quadratic over
        # a session. Appending the new event's bytes keeps _persist a copy.
        self._raw = bytearray()
        raw = get_bytes(space, self.BOX)
        if raw:
            for line in raw.decode("utf-8", errors="replace").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue  # torn tail from a crash — skip
                if isinstance(ev, dict):
                    self._events.append(ev)
                    self._raw += self._dump(ev)

    @staticmethod
    def _dump(event: dict[str, Any]) -> bytes:
        return json.dumps(event, separators=(",", ":")).encode("utf-8") + b"\n"

    @property
    def path(self) -> Path:
        img = self._space.image_path
        return Path(img) if img is not None else Path(os.devnull)

    @property
    def is_empty(self) -> bool:
        return not self._events

    def _persist(self) -> None:
        """Re-deposit the whole JSONL stream into the space."""
        put_bytes(self._space, self.BOX, bytes(self._raw))

    def close(self) -> None:
        with self._lock:
            self._persist()
            self._space.save()

    def __enter__(self) -> SpaceEdgeLog:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def assert_edge(
        self,
        source: str,
        target: str,
        relation: RelationType,
        weight: float,
        origin: str,
        created_at: int,
    ) -> bool:
        """Append an assert event. Returns False if the edge is derivable."""
        if is_derivable_edge(relation, origin):
            return False
        ev = {
            "op": "assert",
            "source": source,
            "target": target,
            "relation": relation.value,
            "weight": weight,
            "origin": origin,
            "created_at": created_at,
        }
        with self._lock:
            self._events.append(ev)
            self._raw += self._dump(ev)
            self._persist()
        return True

    def retract_edge(
        self,
        source: str,
        target: str,
        relation: RelationType,
    ) -> None:
        """Append a tombstone for an edge triple."""
        ev = {
            "op": "retract",
            "source": source,
            "target": target,
            "relation": relation.value,
        }
        with self._lock:
            self._events.append(ev)
            self._raw += self._dump(ev)
            self._persist()

    def snapshot(self, edges: list[Edge]) -> None:
        """Append a full-state snapshot, resetting the fold base."""
        payload = [
            {
                "source": e.source,
                "target": e.target,
                "relation": e.relation.value,
                "weight": e.weight,
                "origin": e.origin,
                "created_at": e.created_at,
            }
            for e in edges
            if not is_derivable_edge(e.relation, e.origin)
        ]
        ev = {"op": "snapshot", "edges": payload}
        with self._lock:
            self._events.append(ev)
            self._raw += self._dump(ev)
            self._persist()

    def sync(self) -> None:
        """Persist pending appends into the space image (save points)."""
        with self._lock:
            self._persist()
            self._space.save()

    def fold(self, now_ms: int = 0) -> dict[str, Edge]:
        """Replay the events into the live edge map (last write wins)."""
        live: dict[str, Edge] = {}
        with self._lock:
            for ev in self._events:
                EdgeLog._apply(ev, live)
        if self._decay_fn is not None and now_ms:
            for e in live.values():
                e.weight = max(0.0, min(1.0, self._decay_fn(e, now_ms)))
        return live

    def __len__(self) -> int:
        return len(self._events)

    def compact(self) -> int:
        """Rewrite the stream as a single snapshot. Returns bytes freed."""
        with self._lock:
            live = self.fold()
            payload = [
                {
                    "source": e.source,
                    "target": e.target,
                    "relation": e.relation.value,
                    "weight": e.weight,
                    "origin": e.origin,
                    "created_at": e.created_at,
                }
                for e in live.values()
                if not is_derivable_edge(e.relation, e.origin)
            ]
            before = len("\n".join(json.dumps(e, separators=(",", ":")) for e in self._events))
            ev = {"op": "snapshot", "edges": payload}
            self._events = [ev]
            self._raw = bytearray(self._dump(ev))
            self._persist()
            return before
