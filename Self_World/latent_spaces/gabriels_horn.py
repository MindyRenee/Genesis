"""Mirrored Gabriel's horn episodic memory — the horn IS the store.

## Modeling note

This is a **content-addressed holographic store**, not a biomimetic
claim. Real episodic memory is not a geometric funnel; the horn
geometry here is a compression scheme chosen for its math: a cone
``x >= 1`` with ``r(x) = 1/x`` has finite volume, so packing density
is bounded, and every geometric quantity that controls fidelity —
angular bucket count, superposition weight, retained payload — is a
function of the coordinate ``(x, r)`` alone. Compression is therefore
not a pass that runs over the store; it is what the geometry *is*.
Deep coordinates are low-bandwidth by construction.

## Geometry

Two mirrored horns join at the mouthpiece (the ``x = 1`` mouth,
``r = 1``, finest angular resolution). The **encode horn** (``horn=0``)
holds fresh episodes near the mouth; ``consolidate`` drifts them
deeper along ``x``. Episodes crossing ``junction_x`` pass through the
mouthpiece into the **mirror horn** (``horn=1``) — the crossing is the
compression event: the payload truncates to its ``r``-proportional
budget and the bucket lattice has already coarsened, so the episode
survives only as a denser superposed trace.

## What is stored

Each episode contributes ``r * (k_i ⊛ v_i)`` to one mouthpiece bucket,
where ``k_i`` is a bipolar key seeded by ``episode_id`` and ``v_i`` is
a deterministic content vector hashed from the episode text — so
unbinding a bucket with ``k_i`` recovers ``~r·v_i``, the episode's
content. The verbatim payload (text, tag, provenance) lives in
``_records``, retained to a budget proportional to ``r``: near the
mouth the full text survives, deep in the funnel only metadata and a
head fragment do. Similar texts hash into nearby angular sectors
(``theta`` is a phasor sum over token angles), so related episodes
superpose into each other — similarity compression for free.

## Fidelity budget (all geometric, no separate compressor)

- ``n_buckets ∝ r`` — deeper coordinates quantize angle more coarsely.
- contribution weight ``= r`` — deep episodes carry less signal.
- retained text ``∝ r`` — payload compression follows the radius.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["GabrielHornMemory", "HornCoordinate"]

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_TWO_PI = 2.0 * math.pi


@dataclass(frozen=True, slots=True)
class HornCoordinate:
    """Position of one episode inside the mirrored Gabriel's horn."""

    episode_id: int
    x: float
    r: float
    theta: float
    shell: int
    bucket: int
    horn: int = 0  # 0 = encode horn, 1 = mirror horn (past the junction)


@dataclass(slots=True)
class HornRecord:
    """The payload an episode retains at its current depth."""

    episode_id: int
    timestamp: int
    text: str
    salience: float
    emotional_tag: list[float] = field(default_factory=list)
    event_type: int = 0
    source_module: int = 0
    compressed: bool = False


class GabrielHornMemory:
    """Continuous multi-resolution horn store with superposed mouthpieces."""

    def __init__(
        self,
        *,
        dim: int = 2048,
        depth_scale: float = 10.0,
        salience_pull: float = 0.7,
        base_buckets: int = 64,
        min_buckets: int = 4,
        junction_x: float | None = None,
        max_text_chars: int = 4096,
    ) -> None:
        self.dim = int(dim)
        self.depth_scale = float(depth_scale)
        self.salience_pull = float(salience_pull)
        self.base_buckets = int(base_buckets)
        self.min_buckets = int(min_buckets)
        # Depth at which an episode crosses the mouthpiece into the
        # mirror horn. Default: mid-funnel — deep enough that only
        # established memories make the crossing.
        self.junction_x = (
            float(junction_x) if junction_x is not None else 1.0 + self.depth_scale * 0.5
        )
        self.max_text_chars = int(max_text_chars)
        self._buckets: dict[tuple[int, int, int], np.ndarray] = {}
        self._bucket_counts: dict[tuple[int, int, int], int] = {}
        self._coords: dict[int, HornCoordinate] = {}
        self._records: dict[int, HornRecord] = {}
        # Content vectors are deterministic from text, but recomputing
        # per search is wasteful — cache by (episode_id, text hash).
        self._vec_cache: dict[int, np.ndarray] = {}

    # ── geometry ────────────────────────────────────────────────────

    def _bucket_count(self, r: float) -> int:
        return max(self.min_buckets, round(self.base_buckets * r))

    def _place(
        self,
        episode_id: int,
        x: float,
        theta: float,
        *,
        horn: int,
    ) -> HornCoordinate:
        """Superpose an episode into its bucket and register the coordinate."""
        r = 1.0 / x
        shell = math.floor(x)
        n_buckets = self._bucket_count(r)
        angle = float(theta) % _TWO_PI
        bucket = int(angle / _TWO_PI * n_buckets) % n_buckets

        key = (horn, shell, bucket)
        vec = self._buckets.get(key)
        if vec is None:
            vec = np.zeros(self.dim, dtype=np.float32)
            self._buckets[key] = vec
            self._bucket_counts[key] = 0

        k = self._key_vector_for(episode_id)
        v = self._content_vector_for(episode_id)
        vec += np.float32(r) * (k * v)
        self._bucket_counts[key] += 1

        coord = HornCoordinate(
            episode_id=int(episode_id),
            x=float(x),
            r=float(r),
            theta=angle,
            shell=shell,
            bucket=bucket,
            horn=horn,
        )
        self._coords[coord.episode_id] = coord
        return coord

    # ── content vectors ─────────────────────────────────────────────

    @staticmethod
    def _tokens(text: str) -> list[str]:
        return _TOKEN_RE.findall(text.lower())

    def _content_vector(self, text: str) -> np.ndarray:
        """Deterministic content vector: hashed token counts, L2-normalized."""
        vec = np.zeros(self.dim, dtype=np.float32)
        for tok in self._tokens(text):
            h = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(h[:4], "little") % self.dim
            sign = 1.0 if h[4] & 1 else -1.0
            vec[idx] += sign
        n = float(np.linalg.norm(vec))
        if n > 0.0:
            vec /= n
        return vec

    def _content_vector_for(self, episode_id: int) -> np.ndarray:
        rec = self._records.get(episode_id)
        if rec is None:
            return np.zeros(self.dim, dtype=np.float32)
        cached = self._vec_cache.get(episode_id)
        if cached is not None:
            return cached
        vec = self._content_vector(rec.text)
        self._vec_cache[episode_id] = vec
        return vec

    def _theta_for(self, text: str) -> float:
        """Angular coordinate: phasor sum over token angles.

        Tokens each contribute a unit phasor at a hashed angle; the
        resultant angle places content-similar episodes in the same
        angular sector so they superpose into each other.
        """
        re_sum = 0.0
        im_sum = 0.0
        for tok in self._tokens(text):
            h = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            ang = (int.from_bytes(h[4:8], "little") % 100_000) / 100_000.0 * _TWO_PI
            re_sum += math.cos(ang)
            im_sum += math.sin(ang)
        if re_sum == 0.0 and im_sum == 0.0:
            return 0.0
        return math.atan2(im_sum, re_sum) % _TWO_PI

    # ── store / recall / search ─────────────────────────────────────

    def store_episode(
        self,
        episode_id: int,
        *,
        timestamp: int,
        text: str,
        salience: float,
        emotional_tag: list[float] | None = None,
        event_type: int = 0,
        source_module: int = 0,
    ) -> HornCoordinate:
        """Encode a new episode at the mouth of the encode horn.

        Fresh episodes enter at ``x = 1`` (``r = 1``, finest buckets,
        full payload retention). Depth accrues only through
        ``consolidate`` — geometry and sleep, never a clock.
        """
        ep_id = int(episode_id)
        text = (text or "")[: self.max_text_chars]
        theta = self._theta_for(text)
        # Salience pulls the entry slightly off the mouth — highly
        # salient episodes start deeper-resistant (x grows slower).
        eff_sal = max(0.0, min(1.0, float(salience)))
        x0 = 1.0 + self.depth_scale * 0.02 * (1.0 - self.salience_pull * eff_sal)
        self._records[ep_id] = HornRecord(
            episode_id=ep_id,
            timestamp=int(timestamp),
            text=text,
            salience=float(salience),
            emotional_tag=list(emotional_tag or []),
            event_type=int(event_type),
            source_module=int(source_module),
        )
        self._vec_cache.pop(ep_id, None)
        coord = self._place(ep_id, x0, theta, horn=0)
        return coord

    def encode(
        self,
        episode_id: int,
        age_norm: float,
        salience: float,
        theta: float,
        *,
        emotional_weight: float = 0.0,
        text: str = "",
    ) -> HornCoordinate:
        """Low-level encode used by ``store_episode`` and legacy callers."""
        age = max(0.0, min(1.0, float(age_norm)))
        sal = max(0.0, min(1.0, float(salience)))
        emo = max(0.0, min(1.0, float(emotional_weight)))
        eff_sal = max(sal, emo)
        x = 1.0 + self.depth_scale * age * (1.0 - self.salience_pull * eff_sal)
        ep_id = int(episode_id)
        if text and ep_id not in self._records:
            self._records[ep_id] = HornRecord(
                episode_id=ep_id,
                timestamp=0,
                text=text[: self.max_text_chars],
                salience=sal,
            )
        return self._place(ep_id, x, theta, horn=0)

    def recall(self, episode_id: int) -> dict[str, Any] | None:
        """Unbind an episode's bucket and return coordinate, similarity, record."""
        ep_id = int(episode_id)
        coord = self._coords.get(ep_id)
        if coord is None:
            return None
        sim = self.decode_similarity(ep_id)
        rec = self._records.get(ep_id)
        return {
            "episode_id": ep_id,
            "x": coord.x,
            "r": coord.r,
            "theta": coord.theta,
            "shell": coord.shell,
            "bucket": coord.bucket,
            "horn": coord.horn,
            "similarity": sim,
            "record": rec,
        }

    def search(self, query: str, *, limit: int = 5) -> list[dict[str, Any]]:
        """Rank stored episodes by content-vector cosine similarity."""
        q = (query or "").strip()
        if not q:
            return []
        qv = self._content_vector(q)
        qn = float(np.linalg.norm(qv))
        if qn == 0.0:
            return []
        hits: list[tuple[float, int]] = []
        for ep_id in self._records:
            v = self._content_vector_for(ep_id)
            denom = float(np.linalg.norm(v))
            if denom == 0.0:
                continue
            sim = float(np.dot(qv, v) / (qn * denom))
            hits.append((sim, ep_id))
        hits.sort(key=lambda t: (t[0], -t[1]), reverse=True)
        out = []
        for sim, ep_id in hits[: max(1, int(limit))]:
            coord = self._coords.get(ep_id)
            out.append(
                {
                    "episode_id": ep_id,
                    "similarity": sim,
                    "x": coord.x if coord is not None else None,
                    "r": coord.r if coord is not None else None,
                    "record": self._records.get(ep_id),
                }
            )
        return out

    def decode_similarity(self, episode_id: int) -> float | None:
        """Unbind an episode through the mirror horn; cosine vs its content vector."""
        coord = self._coords.get(int(episode_id))
        if coord is None:
            return None
        vec = self._buckets.get((coord.horn, coord.shell, coord.bucket))
        rec = self._records.get(int(episode_id))
        if vec is None or rec is None:
            return None
        k = self._key_vector_for(coord.episode_id)
        unbound = vec * k
        v = self._content_vector_for(coord.episode_id)
        denom = float(np.linalg.norm(unbound) * np.linalg.norm(v))
        if denom == 0.0:
            return 0.0
        return float(np.dot(unbound, v) / denom)

    def _key_vector_for(self, episode_id: int) -> np.ndarray:
        return (
            np.random.default_rng(int(episode_id))
            .choice((-1.0, 1.0), size=self.dim)
            .astype(np.float32)
        )

    # ── consolidation: the geometry compresses ──────────────────────

    def _retained_text(self, text: str, r: float) -> str:
        """Payload budget is the radius: r=1 keeps everything, r→0 keeps a stub."""
        budget = max(8, round(self.max_text_chars * min(1.0, max(0.0, r))))
        if len(text) <= budget:
            return text
        return text[: budget - 1] + "…"

    def consolidate(self, decay: float = 0.05) -> int:
        """Sleep consolidation: drift deeper; geometry does the compressing.

        Each step ``x += decay * (1 - r)`` — entries near the mouth barely
        move, deep entries asymptote. Re-bucketing at the new ``r``
        coarsens angular resolution; payloads truncate to their new
        ``r``-budget; episodes crossing ``junction_x`` flip into the
        mirror horn. Every fidelity loss is a function of ``(x, r)``.
        """
        step = max(0.0, float(decay))
        if step <= 0.0 or not self._coords:
            return 0
        old = list(self._coords.values())
        self._buckets.clear()
        self._bucket_counts.clear()
        self._coords.clear()
        self._vec_cache.clear()
        moved = 0
        for c in old:
            new_x = c.x + step * (1.0 - c.r)
            new_r = 1.0 / new_x
            horn = c.horn
            if horn == 0 and new_x >= self.junction_x:
                horn = 1
                moved += 1
            # Compress the payload first so the bucket encodes exactly
            # what the record retains — the superposition and the
            # payload describe the same compressed episode.
            rec = self._records.get(c.episode_id)
            if rec is not None:
                kept = self._retained_text(rec.text, new_r)
                if kept != rec.text:
                    rec.text = kept
                    rec.compressed = True
                    self._vec_cache.pop(c.episode_id, None)
            self._place(c.episode_id, new_x, c.theta, horn=horn)
        return len(old)

    # ── persistence ─────────────────────────────────────────────────

    def save(self, path: str | Path) -> None:
        """Persist the whole store: coordinates and retained payloads."""
        target = Path(path)
        payload = {
            "dim": self.dim,
            "depth_scale": self.depth_scale,
            "salience_pull": self.salience_pull,
            "base_buckets": self.base_buckets,
            "min_buckets": self.min_buckets,
            "junction_x": self.junction_x,
            "max_text_chars": self.max_text_chars,
            "coords": [
                [c.episode_id, c.x, c.r, c.theta, c.shell, c.bucket, c.horn]
                for c in self._coords.values()
            ],
            "records": [
                {
                    "episode_id": r.episode_id,
                    "timestamp": r.timestamp,
                    "text": r.text,
                    "salience": r.salience,
                    "emotional_tag": r.emotional_tag,
                    "event_type": r.event_type,
                    "source_module": r.source_module,
                    "compressed": r.compressed,
                }
                for r in self._records.values()
            ],
        }
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload))
        tmp.replace(target)

    def load(self, path: str | Path) -> int:
        """Restore the store and rebuild bucket superpositions."""
        target = Path(path)
        data = json.loads(target.read_text())
        self.dim = int(data["dim"])
        self.depth_scale = float(data["depth_scale"])
        self.salience_pull = float(data["salience_pull"])
        self.base_buckets = int(data["base_buckets"])
        self.min_buckets = int(data["min_buckets"])
        self.junction_x = float(data.get("junction_x", self.junction_x))
        self.max_text_chars = int(data.get("max_text_chars", self.max_text_chars))
        self._buckets.clear()
        self._bucket_counts.clear()
        self._coords.clear()
        self._records.clear()
        self._vec_cache.clear()
        for rec in data.get("records", []):
            self._records[int(rec["episode_id"])] = HornRecord(
                episode_id=int(rec["episode_id"]),
                timestamp=int(rec.get("timestamp", 0)),
                text=str(rec.get("text", "")),
                salience=float(rec.get("salience", 0.5)),
                emotional_tag=[float(v) for v in rec.get("emotional_tag", [])],
                event_type=int(rec.get("event_type", 0)),
                source_module=int(rec.get("source_module", 0)),
                compressed=bool(rec.get("compressed", False)),
            )
        for row in data.get("coords", []):
            ep_id = int(row[0])
            x, r, theta = float(row[1]), float(row[2]), float(row[3])
            shell, bucket = int(row[4]), int(row[5])
            horn = int(row[6]) if len(row) > 6 else 0
            # Rebuild the superposition at the stored coordinate —
            # _place would recompute shell/bucket from x, which can
            # drift from the persisted quantization, so write directly.
            key = (int(horn), int(shell), int(bucket))
            vec = self._buckets.get(key)
            if vec is None:
                vec = np.zeros(self.dim, dtype=np.float32)
                self._buckets[key] = vec
                self._bucket_counts[key] = 0
            k = self._key_vector_for(ep_id)
            v = self._content_vector_for(ep_id)
            vec += np.float32(float(r)) * (k * v)
            self._bucket_counts[key] += 1
            self._coords[ep_id] = HornCoordinate(
                episode_id=ep_id,
                x=float(x),
                r=float(r),
                theta=float(theta),
                shell=int(shell),
                bucket=int(bucket),
                horn=int(horn),
            )
        return len(self._coords)

    def stats(self) -> dict[str, float | int]:
        """Summary metrics for the horn store."""
        n = len(self._coords)
        b = len(self._buckets)
        avg_per_bucket = n / b if b else 0.0
        snr = math.sqrt(self.dim / avg_per_bucket) if avg_per_bucket > 0 else 0.0
        bucket_bytes = b * self.dim * 4
        coord_bytes = n * 24
        text_bytes = sum(len(r.text) for r in self._records.values())
        return {
            "episodes": n,
            "records": len(self._records),
            "buckets": b,
            "dim": self.dim,
            "avg_per_bucket": avg_per_bucket,
            "theoretical_snr": snr,
            "volume_two_horns": 2.0 * math.pi,
            "junction_x": self.junction_x,
            "compressed_records": sum(1 for r in self._records.values() if r.compressed),
            "text_bytes": text_bytes,
            "bucket_mb": bucket_bytes / (1024 * 1024),
            "coord_mb": coord_bytes / (1024 * 1024),
            "total_mb": (bucket_bytes + coord_bytes + text_bytes) / (1024 * 1024),
        }
