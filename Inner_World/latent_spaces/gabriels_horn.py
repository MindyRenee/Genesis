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

Two mirrored horns join **tip-to-tip at the origin** — the meeting
point is ``(0, 0)``, where ``x = 0``. ``x`` is a signed coordinate
along the horn axis:

- **Encode horn** (``horn=0``): ``x ∈ (0, mouth_x]``. Fresh episodes
  enter just inside the mouth (``x ≈ mouth_x``, ``r ≈ 1``, finest
  buckets, full payloads). ``consolidate`` drifts them toward the
  origin at a steady rate — momentum: once consolidating, an episode
  keeps traveling; salience only resists, it never stalls the drift.
- **The throat** (``x = 0``): the crossing. The payload truncates
  *once*, to the throat bandwidth ``r_j`` — the coarsest lattice the
  geometry admits, ``min_buckets`` — and the episode's ``k ⊛ v``
  superposes into the shared throat buckets: one lattice, no shells,
  because the junction is a point every memory must pass through.
  This is where superposition and compression are the same event.
- **Mirror horn** (``horn=1``): the compressed trace comes to rest.
  ``x`` freezes at the crossing overshoot — ``x < 0``, just past the
  meeting point — payload and bucket weight stay at throat fidelity.
  Remote memory does not geometrically fade; forgetting is a
  separate mechanism, not depth.

Radius is ``r = |x| / mouth_x`` floored at the throat bandwidth —
``r → 0`` at the origin, so every fidelity budget (bucket count,
superposition weight, retained payload) compresses toward its
minimum exactly where the horns meet.

## What is stored — Hilbert-space superposition

Every stored vector is a **quantum state**: a complex amplitude vector
``|v> = sum_n c_n |n>`` with ``c_n in CC`` and ``<v|v> = sum_n |c_n|^2
= 1``. Content vectors are L2-normalized complex amplitudes hashed
from episode text; keys are pure phases ``e^{i theta}`` — unit
modulus, so ``U_k = diag(k)`` is a **unitary operator**.

Binding is operator application: ``bind(k, v) = U_k |v> = k (*) v``
(elementwise phase multiplication). Unbinding is the adjoint:
``U_k^dagger |Psi> = conj(k) (*) Psi`` — an exact inverse for a lone
binding, and a projection onto the episode's component inside a
superposition.

A bucket holds the coherent superposition ``|Psi> = sum_j w_j U_{k_j}
|v_j>`` — amplitudes add, they do not average away. Readout is a
**measurement**: the Born rule ``p = |<v| U_k^dagger |Psi>|^2 /
||Psi||^2`` gives the probability that the bucket's state collapses
onto this episode's content state. Cross-talk from other superposed
episodes is interference — it degrades fidelity exactly as quantum
measurement noise does, and the degradation is what the throat's
compression *is*.

Similar texts hash into nearby angular sectors (``theta`` is a phasor
sum over token angles), so related episodes superpose into each other
— similarity compression for free.

## Fidelity budget (all geometric, no separate compressor)

- ``n_buckets ∝ r`` — deeper coordinates quantize angle more coarsely.
- contribution weight ``= r`` — deep episodes carry less signal.
- payload retention is a step at the throat: full text on the encode
  side, the ``r_j``-proportional budget once crossed — compression
  is the junction crossing, not a sweep over the store.
- the throat itself is a shared superposition surface: every crossing
  episode binds into the same ``r_j``-resolution lattice, so the
  center is literally where memories superpose.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable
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
        # Mouth position on each horn — where fresh episodes enter.
        self.mouth_x = self.depth_scale
        # The horns meet at the origin: ``x <= junction_x`` on the
        # encode side is the crossing. Default 0.0 — tip-to-tip at (0,0).
        self.junction_x = 0.0 if junction_x is None else float(junction_x)
        # Throat bandwidth floor — the coarsest lattice the geometry
        # admits, ``min_buckets`` angular sectors. Radius never goes
        # below this: the bottleneck is lossy but not annihilating.
        self._r_floor = self.min_buckets / self.base_buckets
        self.max_text_chars = int(max_text_chars)
        self._buckets: dict[tuple[int, int, int], np.ndarray] = {}
        self._bucket_counts: dict[tuple[int, int, int], int] = {}
        # The throat — the shared superposition surface at the junction.
        # One lattice at the junction radius' resolution; every episode
        # that crosses binds into it. Rebuildable from coordinates, so
        # it is not persisted separately.
        self._junction: dict[int, np.ndarray] = {}
        self._junction_counts: dict[int, int] = {}
        # Post-throat traces — the state the throat measurement left
        # behind for each episode. Frozen at the crossing: the lossy
        # identity is the memory now.
        self._throat_trace: dict[int, np.ndarray] = {}
        self._coords: dict[int, HornCoordinate] = {}
        self._records: dict[int, HornRecord] = {}
        # Content vectors are deterministic from text, but recomputing
        # per search is wasteful — cache by episode_id.
        self._vec_cache: dict[int, np.ndarray] = {}
        # Keys are deterministic phases from episode_id — cache them;
        # consolidate rebuilds every bucket each cycle.
        self._key_cache: dict[int, np.ndarray] = {}

    # ── geometry ────────────────────────────────────────────────────

    def _radius(self, x: float) -> float:
        """Effective radius at coordinate ``x`` — ``|x|/mouth``, floored
        at the throat bandwidth so the origin compresses but never
        annihilates."""
        return max(abs(float(x)) / self.mouth_x, self._r_floor)

    def _bucket_count(self, r: float) -> int:
        return max(self.min_buckets, round(self.base_buckets * r))

    def _place(
        self,
        episode_id: int,
        x: float,
        theta: float,
        *,
        horn: int,
        v_override: np.ndarray | None = None,
    ) -> HornCoordinate:
        """Superpose an episode into its bucket and register the coordinate."""
        r = self._radius(x)
        shell = math.floor(abs(x))
        n_buckets = self._bucket_count(r)
        angle = float(theta) % _TWO_PI
        bucket = int(angle / _TWO_PI * n_buckets) % n_buckets

        key = (horn, shell, bucket)
        vec = self._buckets.get(key)
        if vec is None:
            vec = np.zeros(self.dim, dtype=np.complex64)
            self._buckets[key] = vec
            self._bucket_counts[key] = 0

        k = self._key_vector_for(episode_id)
        v = v_override if v_override is not None else self._content_vector_for(episode_id)
        # U_k |v> = k (*) v — unitary binding into the superposition.
        vec += np.complex64(r) * (k * v)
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
        """Deterministic content state: complex amplitudes, L2-normalized.

        Each token contributes a unit phasor ``e^{i theta}`` at a hashed
        basis index — amplitudes add coherently, so repeated and related
        tokens interfere by phase before the state is normalized to
        ``<v|v> = 1``.
        """
        vec = np.zeros(self.dim, dtype=np.complex128)
        for tok in self._tokens(text):
            h = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(h[:4], "little") % self.dim
            ang = (int.from_bytes(h[4:8], "little") % 100_000) / 100_000.0 * _TWO_PI
            vec[idx] += np.exp(1j * ang)
        n = float(np.linalg.norm(vec))
        if n > 0.0:
            vec /= n
        return vec.astype(np.complex64)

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
        """Encode a new episode just inside the mouth of the encode horn.

        Fresh episodes enter at ``x ≈ mouth_x`` (``r ≈ 1``, finest
        buckets, full payload retention). Depth accrues only through
        ``consolidate`` — geometry and sleep, never a clock.
        """
        ep_id = int(episode_id)
        text = (text or "")[: self.max_text_chars]
        theta = self._theta_for(text)
        # Salience pulls the entry slightly off the mouth — highly
        # salient episodes start deeper-resistant (x shrinks slower).
        eff_sal = max(0.0, min(1.0, float(salience)))
        x0 = self.mouth_x * (1.0 - 0.02 * (1.0 - self.salience_pull * eff_sal))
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
        self._throat_trace.pop(ep_id, None)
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
        """Low-level encode used by ``store_episode`` and legacy callers.

        ``age_norm`` sweeps mouth → origin: 0 is the mouth, 1 is the
        throat, with salience holding the entry off the origin.
        """
        age = max(0.0, min(1.0, float(age_norm)))
        sal = max(0.0, min(1.0, float(salience)))
        emo = max(0.0, min(1.0, float(emotional_weight)))
        eff_sal = max(sal, emo)
        x = self.mouth_x * (1.0 - age * (1.0 - self.salience_pull * eff_sal))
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
        hits: list[tuple[float, int]] = []
        for ep_id in self._records:
            v = self._content_vector_for(ep_id)
            denom = float(np.linalg.norm(v))
            if denom == 0.0:
                continue
            # Fidelity between pure states: |<q|v>|^2.
            sim = float(abs(np.vdot(qv, v)) ** 2)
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

    @staticmethod
    def _born_probability(state: np.ndarray, bra: np.ndarray) -> float:
        """Born rule: ``p = |<bra|state>|^2 / (<state|state> <bra|bra>)``."""
        ns = float(np.vdot(state, state).real)
        nb = float(np.vdot(bra, bra).real)
        if ns == 0.0 or nb == 0.0:
            return 0.0
        amp = np.vdot(bra, state)
        return float(abs(amp) ** 2 / (ns * nb))

    def decode_similarity(self, episode_id: int) -> float | None:
        """Measure an episode through its bucket; Born probability of its content state."""
        coord = self._coords.get(int(episode_id))
        if coord is None:
            return None
        vec = self._buckets.get((coord.horn, coord.shell, coord.bucket))
        rec = self._records.get(int(episode_id))
        if vec is None or rec is None:
            return None
        post = self._unbind(vec, coord.episode_id)
        v = self._content_vector_for(coord.episode_id)
        return self._born_probability(post, v)

    def _key_vector_for(self, episode_id: int) -> np.ndarray:
        """Key operator: pure phases ``e^{i theta}`` per component.

        ``U_k = diag(k)`` is unitary because ``|k_j| = 1`` — the vector
        itself is not a state (``<k|k> = dim``); it is the diagonal of
        a unitary, which is why unbinding is exact.
        """
        ep_id = int(episode_id)
        cached = self._key_cache.get(ep_id)
        if cached is not None:
            return cached
        phases = (
            np.random.default_rng(ep_id).uniform(0.0, _TWO_PI, size=self.dim).astype(np.float64)
        )
        k = (np.cos(phases) + 1j * np.sin(phases)).astype(np.complex64)
        self._key_cache[ep_id] = k
        return k

    def _unbind(self, bucket_vec: np.ndarray, episode_id: int) -> np.ndarray:
        """Apply ``U_k^dagger`` — project the superposition onto this key."""
        return np.conj(self._key_vector_for(episode_id)) * bucket_vec

    # ── the throat: compression and superposition are one event ──────

    def _junction_bucket_count(self) -> int:
        return self._bucket_count(self._radius(self.junction_x))

    def _junction_bucket_for(self, theta: float) -> int:
        n = self._junction_bucket_count()
        angle = float(theta) % _TWO_PI
        return int(angle / _TWO_PI * n) % n

    def _junction_place(self, episode_id: int, theta: float) -> None:
        """Bind a crossing episode into the throat's shared lattice.

        The junction is a point — no shells, one angular lattice at the
        throat radius' resolution. Every episode that consolidates
        through the center superposes here; this surface is where the
        two horns' memories literally meet.
        """
        bucket = self._junction_bucket_for(theta)
        vec = self._junction.get(bucket)
        if vec is None:
            vec = np.zeros(self.dim, dtype=np.complex64)
            self._junction[bucket] = vec
            self._junction_counts[bucket] = 0
        k = self._key_vector_for(episode_id)
        v = self._content_vector_for(episode_id)
        vec += np.complex64(self._radius(self.junction_x)) * (k * v)
        self._junction_counts[bucket] += 1

    def _throat_read(self, episode_id: int, theta: float) -> np.ndarray | None:
        """Read back what the throat superposition preserved.

        The episode passed *through* the shared lattice — unbinding its
        key recovers ``r_j·v_i`` plus whatever cross-talk the other
        crossings left behind. What emerges on the mirror side is that
        degraded trace, normalized — the lossy identity is the memory.
        """
        bucket = self._junction_bucket_for(theta)
        vec = self._junction.get(bucket)
        if vec is None:
            return None
        # Measurement: U_k^dagger projects the throat state onto this
        # episode's key; the normalized post-measurement state is the
        # trace the mirror side inherits.
        unbound = self._unbind(vec, episode_id)
        n = float(np.linalg.norm(unbound))
        if n == 0.0:
            return None
        trace = (unbound / n).astype(np.complex64)
        self._throat_trace[int(episode_id)] = trace
        return trace

    def junction_similarity(self, episode_id: int) -> float | None:
        """Unbind an episode through the throat; cosine vs its content vector."""
        coord = self._coords.get(int(episode_id))
        if coord is None or coord.horn != 1:
            return None
        bucket = self._junction_bucket_for(coord.theta)
        vec = self._junction.get(bucket)
        rec = self._records.get(int(episode_id))
        if vec is None or rec is None:
            return None
        post = self._unbind(vec, coord.episode_id)
        v = self._content_vector_for(coord.episode_id)
        return self._born_probability(post, v)

    # ── consolidation: the geometry compresses ──────────────────────

    def _retained_text(self, text: str, r: float) -> str:
        """Payload budget is the radius: r=1 keeps everything, r→0 keeps a stub."""
        budget = max(8, round(self.max_text_chars * min(1.0, max(0.0, r))))
        if len(text) <= budget:
            return text
        return text[: budget - 1] + "…"

    def consolidate(
        self,
        decay: float = 0.05,
        should_stop: Callable[[], bool] | None = None,
    ) -> int:
        """Sleep consolidation: momentum inbound, rest beyond the origin.

        Encode-side episodes drift toward the origin at a steady
        ``decay`` scaled by salience resistance —
        ``dx = -decay * (1 - pull * salience)`` — so they keep traveling
        instead of stalling near the mouth. An episode that reaches
        ``x <= junction_x`` (the origin, where the horns meet) passes
        through the throat — its text truncates once to the throat
        bandwidth ``r_j`` and its trace binds into the shared junction
        lattice — then comes to rest on the mirror horn: ``x`` freezes
        at the crossing overshoot, payload and bucket weight stay at
        throat fidelity. Every fidelity loss is a function of
        ``(|x|, r, mouth_x)`` and happens at the center.

        ``should_stop`` is polled every few hundred episodes; when it
        reports True the pass abandons the remainder *safely* — each
        unprocessed episode is placed back at its original coordinate
        (mirror-side traces keep their throat read), so a stopped
        consolidation loses momentum, never episodes. The next sleep
        transition simply consolidates them then.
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
        for i, c in enumerate(old):
            rec = self._records.get(c.episode_id)
            if c.horn == 0:
                # Encode side: steady drift toward the origin —
                # momentum, not stalling. Salience resists but never
                # stops the travel.
                sal = rec.salience if rec is not None else 0.5
                new_x = c.x - step * (1.0 - self.salience_pull * sal)
                crossing = new_x <= self.junction_x
                horn = 1 if crossing else 0
            else:
                # Mirror side: rest — the compressed trace does not
                # drift; it froze at the crossing overshoot, just past
                # the meeting point.
                new_x = c.x
                horn = 1
                crossing = False
            v_override = None
            if crossing:
                moved += 1
                if rec is not None:
                    # The crossing is the compression — the episode
                    # just passed the bottleneck into the shared throat
                    # lattice at r_j bandwidth, so it is compressed
                    # whether or not its text exceeded the budget.
                    rec.compressed = True
                    kept = self._retained_text(rec.text, self._radius(self.junction_x))
                    if kept != rec.text:
                        rec.text = kept
                        self._vec_cache.pop(c.episode_id, None)
                    self._junction_place(c.episode_id, c.theta)
                    # And it passed *through* superposition: what the
                    # mirror side carries is the degraded trace the
                    # throat could still express, not the pristine
                    # content vector.
                    v_override = self._throat_read(c.episode_id, c.theta)
            elif horn == 1:
                # Resting trace — frozen at whatever the throat
                # preserved at the crossing.
                v_override = self._throat_trace.get(c.episode_id)
            self._place(c.episode_id, new_x, c.theta, horn=horn, v_override=v_override)
            if (
                should_stop is not None
                and (i & 0xFF) == 0xFF
                and should_stop()
            ):
                # Abandon the remainder — but never lose it: every
                # unprocessed episode goes back at its original
                # coordinate, mirror-side traces keeping their throat
                # read. Consolidation is opportunistic; the next
                # transition finishes what this one started.
                for rest in old[i + 1 :]:
                    rv = (
                        self._throat_trace.get(rest.episode_id)
                        if rest.horn == 1
                        else None
                    )
                    self._place(
                        rest.episode_id, rest.x, rest.theta, horn=rest.horn, v_override=rv
                    )
                return i + 1
        return len(old)

    # ── persistence ─────────────────────────────────────────────────

    @staticmethod
    def _bucket_key_encode(horn: int, shell: int, bucket: int) -> int:
        return horn * 1_000_000 + shell * 1_000 + bucket

    @staticmethod
    def _bucket_key_decode(code: int) -> tuple[int, int, int]:
        horn, rem = divmod(int(code), 1_000_000)
        shell, bucket = divmod(rem, 1_000)
        return horn, shell, bucket

    @staticmethod
    def _blob_offsets(texts: list[str]) -> np.ndarray:
        """Byte offsets (n+1) into the concatenated UTF-8 blob."""
        offs = np.zeros(len(texts) + 1, dtype=np.int64)
        pos = 0
        for i, t in enumerate(texts):
            pos += len(t.encode("utf-8"))
            offs[i + 1] = pos
        return offs

    @staticmethod
    def _blob_bytes(texts: list[str]) -> np.ndarray:
        return np.frombuffer("".join(texts).encode("utf-8"), dtype=np.uint8)

    @staticmethod
    def _emo_block(records: list[HornRecord]) -> np.ndarray:
        """(n,12) f32 emotional-tag block, zero-padded; counts in rec_emo_n."""
        block = np.zeros((len(records), 12), dtype=np.float32)
        for i, r in enumerate(records):
            tag = r.emotional_tag[:12]
            if tag:
                block[i, : len(tag)] = tag
        return block

    def save(self, path: str | Path) -> None:
        """Persist the store as ``.npz`` — coords, records, and the
        bucket/junction superpositions themselves.

        Vectors are *not* recomputed on load: the superposed bucket
        arrays are saved directly (they are few and small), coords and
        records restore the payloads, and mirror-side throat traces are
        re-measured from the junction lattice — so load is O(buckets),
        not O(episodes × tokenization).
        """
        target = Path(path)
        if target.suffix != ".npz":
            target = target.with_suffix(".npz")

        coords = list(self._coords.values())
        records = list(self._records.values())
        bk_keys = list(self._buckets)
        j_keys = list(self._junction)

        tmp = target.with_name(target.name + ".tmp")
        with tmp.open("wb") as fh:
            np.savez(
                fh,
                # scalar parameters
                dim=self.dim,
                depth_scale=self.depth_scale,
                salience_pull=self.salience_pull,
                base_buckets=self.base_buckets,
                min_buckets=self.min_buckets,
                junction_x=self.junction_x,
                max_text_chars=self.max_text_chars,
                mouth_x=self.mouth_x,
                # coordinates
                coord_id=np.array([c.episode_id for c in coords], dtype=np.int64),
                coord_x=np.array([c.x for c in coords], dtype=np.float64),
                coord_r=np.array([c.r for c in coords], dtype=np.float64),
                coord_theta=np.array([c.theta for c in coords], dtype=np.float64),
                coord_shell=np.array([c.shell for c in coords], dtype=np.int64),
                coord_bucket=np.array([c.bucket for c in coords], dtype=np.int64),
                coord_horn=np.array([c.horn for c in coords], dtype=np.int64),
                # records — text as one UTF-8 blob + offsets (a '<U'
                # array would pad every string to the longest one),
                # emotional tags as a padded (n,12) f32 block + counts.
                rec_id=np.array([r.episode_id for r in records], dtype=np.int64),
                rec_ts=np.array([r.timestamp for r in records], dtype=np.int64),
                rec_text_off=self._blob_offsets([r.text for r in records]),
                rec_text_blob=self._blob_bytes([r.text for r in records]),
                rec_sal=np.array([r.salience for r in records], dtype=np.float64),
                rec_emo=self._emo_block(records),
                rec_emo_n=np.array([len(r.emotional_tag) for r in records], dtype=np.uint8),
                rec_etype=np.array([r.event_type for r in records], dtype=np.int64),
                rec_smod=np.array([r.source_module for r in records], dtype=np.int64),
                rec_comp=np.array([r.compressed for r in records], dtype=bool),
                # superposed bucket states (complex64 amplitude vectors)
                bk_key=np.array([self._bucket_key_encode(*k) for k in bk_keys], dtype=np.int64),
                bk_val=np.stack([self._buckets[k] for k in bk_keys])
                if bk_keys
                else np.zeros((0, self.dim), dtype=np.complex64),
                bk_count=np.array([self._bucket_counts[k] for k in bk_keys], dtype=np.int64),
                # throat lattice
                j_key=np.array(j_keys, dtype=np.int64),
                j_val=np.stack([self._junction[k] for k in j_keys])
                if j_keys
                else np.zeros((0, self.dim), dtype=np.complex64),
                j_count=np.array([self._junction_counts[k] for k in j_keys], dtype=np.int64),
            )
        tmp.replace(target)

    def _load_npz(self, path: Path) -> int:
        data = np.load(path, allow_pickle=False)
        self.dim = int(data["dim"])
        self.depth_scale = float(data["depth_scale"])
        self.salience_pull = float(data["salience_pull"])
        self.base_buckets = int(data["base_buckets"])
        self.min_buckets = int(data["min_buckets"])
        self.junction_x = float(data["junction_x"])
        self.max_text_chars = int(data["max_text_chars"])
        self.mouth_x = float(data["mouth_x"])
        self._r_floor = self.min_buckets / self.base_buckets
        self._buckets.clear()
        self._bucket_counts.clear()
        self._junction.clear()
        self._junction_counts.clear()
        self._throat_trace.clear()
        self._coords.clear()
        self._records.clear()
        self._vec_cache.clear()
        self._key_cache.clear()

        blob = data["rec_text_blob"].tobytes()
        offs = data["rec_text_off"]
        emo_block = data["rec_emo"]
        emo_n = data["rec_emo_n"]
        for i, (eid, ts, sal, et, sm, comp) in enumerate(
            zip(
                data["rec_id"],
                data["rec_ts"],
                data["rec_sal"],
                data["rec_etype"],
                data["rec_smod"],
                data["rec_comp"],
                strict=True,
            )
        ):
            text = blob[int(offs[i]) : int(offs[i + 1])].decode("utf-8")
            n_emo = int(emo_n[i])
            self._records[int(eid)] = HornRecord(
                episode_id=int(eid),
                timestamp=int(ts),
                text=text,
                salience=float(sal),
                emotional_tag=[float(v) for v in emo_block[i, :n_emo]],
                event_type=int(et),
                source_module=int(sm),
                compressed=bool(comp),
            )

        for eid, x, r, th, sh, bk, hn in zip(
            data["coord_id"],
            data["coord_x"],
            data["coord_r"],
            data["coord_theta"],
            data["coord_shell"],
            data["coord_bucket"],
            data["coord_horn"],
            strict=True,
        ):
            self._coords[int(eid)] = HornCoordinate(
                episode_id=int(eid),
                x=float(x),
                r=float(r),
                theta=float(th),
                shell=int(sh),
                bucket=int(bk),
                horn=int(hn),
            )

        for code, vec, cnt in zip(data["bk_key"], data["bk_val"], data["bk_count"], strict=True):
            key = self._bucket_key_decode(int(code))
            self._buckets[key] = np.asarray(vec, dtype=np.complex64)
            self._bucket_counts[key] = int(cnt)
        for bk, vec, cnt in zip(data["j_key"], data["j_val"], data["j_count"], strict=True):
            self._junction[int(bk)] = np.asarray(vec, dtype=np.complex64)
            self._junction_counts[int(bk)] = int(cnt)

        # Re-measure mirror-side traces from the restored throat —
        # needs only keys + junction, no content vectors.
        for coord in self._coords.values():
            if coord.horn == 1:
                self._throat_read(coord.episode_id, coord.theta)
        return len(self._coords)

    def load(self, path: str | Path) -> int:
        """Restore the store. ``.npz`` is the current format; legacy
        ``.json`` saves still load (coords + records, buckets rebuilt)."""
        target = Path(path)
        with target.open("rb") as fh:
            magic = fh.read(4)
        if magic[:2] == b"PK":
            return self._load_npz(target)
        return self._load_json(target)

    def _load_json(self, target: Path) -> int:
        """Restore from a legacy JSON save (rebuilds buckets from coords)."""
        data = json.loads(target.read_text())
        self.dim = int(data["dim"])
        self.depth_scale = float(data["depth_scale"])
        self.salience_pull = float(data["salience_pull"])
        self.base_buckets = int(data["base_buckets"])
        self.min_buckets = int(data["min_buckets"])
        self.junction_x = float(data.get("junction_x", self.junction_x))
        self.max_text_chars = int(data.get("max_text_chars", self.max_text_chars))
        self.mouth_x = self.depth_scale
        self._r_floor = self.min_buckets / self.base_buckets
        self._buckets.clear()
        self._bucket_counts.clear()
        self._junction.clear()
        self._junction_counts.clear()
        self._throat_trace.clear()
        self._coords.clear()
        self._records.clear()
        self._vec_cache.clear()
        self._key_cache.clear()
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
        # Pass 1: coordinates and throat binds. Every mirror-horn
        # episode passed through the origin — bind them all into the
        # shared lattice *before* any readback so the interference
        # each trace emerges with is the full crossing set's.
        coords: list[HornCoordinate] = []
        for row in data.get("coords", []):
            ep_id = int(row[0])
            x, r, theta = float(row[1]), float(row[2]), float(row[3])
            shell, bucket = int(row[4]), int(row[5])
            horn = int(row[6]) if len(row) > 6 else 0
            coord = HornCoordinate(
                episode_id=ep_id,
                x=float(x),
                r=float(r),
                theta=float(theta),
                shell=int(shell),
                bucket=int(bucket),
                horn=int(horn),
            )
            coords.append(coord)
            self._coords[ep_id] = coord
            if int(horn) == 1:
                self._junction_place(ep_id, float(theta))
        # Pass 2: throat readbacks — the degraded traces the mirror
        # side actually carries.
        for coord in coords:
            if coord.horn == 1:
                self._throat_read(coord.episode_id, coord.theta)
        # Pass 3: rebuild the mouthpiece superpositions at the stored
        # quantization — encode side binds content vectors, mirror
        # side binds the post-throat traces.
        for coord in coords:
            key = (coord.horn, coord.shell, coord.bucket)
            vec = self._buckets.get(key)
            if vec is None:
                vec = np.zeros(self.dim, dtype=np.complex64)
                self._buckets[key] = vec
                self._bucket_counts[key] = 0
            k = self._key_vector_for(coord.episode_id)
            v = (
                self._throat_trace.get(coord.episode_id)
                if coord.horn == 1
                else self._content_vector_for(coord.episode_id)
            )
            if v is None:
                v = self._content_vector_for(coord.episode_id)
            vec += np.complex64(coord.r) * (k * v)
            self._bucket_counts[key] += 1
        return len(self._coords)

    def stats(self) -> dict[str, float | int]:
        """Summary metrics for the horn store."""
        n = len(self._coords)
        b = len(self._buckets)
        avg_per_bucket = n / b if b else 0.0
        snr = math.sqrt(self.dim / avg_per_bucket) if avg_per_bucket > 0 else 0.0
        bucket_bytes = b * self.dim * 8  # complex64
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
            "junction_buckets": len(self._junction),
            "junction_episodes": sum(self._junction_counts.values()),
            "compressed_records": sum(1 for r in self._records.values() if r.compressed),
            "text_bytes": text_bytes,
            "bucket_mb": bucket_bytes / (1024 * 1024),
            "coord_mb": coord_bytes / (1024 * 1024),
            "total_mb": (bucket_bytes + coord_bytes + text_bytes) / (1024 * 1024),
        }
