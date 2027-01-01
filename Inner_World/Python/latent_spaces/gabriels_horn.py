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

Two mirrored horns join **tip-to-tip** — the meeting point is
``junction_x`` (``0`` by default, the origin ``(0, 0)``). ``x`` is a
signed coordinate along the horn axis, measured from that throat:

- **Encode horn** (``horn=0``): ``x ∈ (junction_x, junction_x +
  mouth_x]``. Fresh episodes enter just inside the mouth
  (``|x − junction_x| ≈ mouth_x``, ``r ≈ 1``, finest buckets, full
  payloads). ``consolidate`` drifts them toward the throat at a
  steady rate — momentum: once consolidating, an episode keeps
  traveling; salience only resists, it never stalls the drift.
- **The throat** (``x = junction_x``): the crossing — and the *only*
  compression event. The payload truncates *once*, to the throat
  bandwidth ``r_j`` — the coarsest lattice the geometry admits,
  ``min_buckets`` — and the episode's propagated field superposes
  into the shared throat buckets: one lattice, no shells, because
  the junction is a point every memory must pass through.
  Superposition and compression are the same event, and it happens
  exactly once.
- **Mirror horn** (``horn=1``): the far side of the throat,
  ``|x − junction_x| ≤ mouth_x``. Decompression. The throat trace does
  not come to rest — it keeps traveling outward along the same axis
  at a rate proportional to the horn length remaining (a positive
  curve: fastest just past the junction where crosstalk is worst,
  asymptotic at the mirror bell), drifting into finer angular
  buckets while its field **back-propagates** — phase-conjugate
  inverse propagation that re-collimates the surviving band toward
  its mouth-plane state. Evanescent components pass with gain
  exactly 1: what diffracted away at the throat stays away.
  Nothing is deleted; fidelity is recovered, not restored.

Radius is ``r = |x − junction_x| / mouth_x`` floored at the throat
bandwidth — ``r → 0`` at the meeting point, so every fidelity budget
(bucket count, superposition weight, retained payload) compresses
toward its minimum exactly where the horns meet.

## What is stored — real optical propagation, not just superposition

Every stored vector is a **complex field** ``U(x, y)`` on a ``32×64``
plane (``dim = 2048`` samples), not an abstract amplitude list. The
content vector is reshaped into this plane and treated as an optical
field at the mouth. Each episode's field is then **propagated** to its
depth by the angular spectrum method — the exact scalar-diffraction
solution of the Helmholtz equation:

    U(z) = IFFT{ FFT{U(0)} · exp(i·k_z·z) },
    k_z = k·sqrt(1 − λ²(f_x² + f_y²))

with the square root taken on the complex branch (``Im k_z ≥ 0``), so
spatial frequencies above the propagating cutoff become **evanescent
waves** and decay as ``exp(−κz)``. Propagation distance is the horn
coordinate: ``z = mouth_x − x``, so ``z = 0`` at the mouth and
``z = mouth_x`` at the throat. The bandwidth floor is therefore not a
parameter — it is physics: by the time a field reaches the throat,
every spatial frequency above ``|f| ≈ 1/λ`` has diffracted away. What
survives is exactly the low-frequency lattice the throat admits.

Two holographic-multiplexing elements complete the optics:

- **Reference tilt** — ``theta`` imprints a linear phase ramp
  ``exp(i·2π(f_tx·x + f_ty·y))`` on the field, a plane wave at angle
  ``theta``. This is angular multiplexing: the same mechanism that
  stacks hundreds of holograms in a LiNbO₃ crystal, each readable only
  by its reference angle.
- **Binding key** — the per-episode phase vector ``k`` is applied as
  a phase mask *in the recording plane* (after propagation, since
  diffraction does not commute with elementwise phase). Each episode
  is then a uniquely coded wavefront on the bucket's superposition —
  coherent interference of propagated, angle-tagged fields.

Readout stays a measurement: unbinding applies ``U_k†`` to the bucket
state and the Born rule ``p = |<v|U_k†|Psi>|² / ||Psi||²`` scores the
surviving amplitude — the diffracted, attenuated, crosstalk-laced field
is what the geometry actually preserved.

## What is stored — Hilbert-space superposition (fallback)

For ``dim`` values without a near-square factorization the store falls
back to direct binding: ``|Psi> = sum_j w_j U_{k_j}|v_j>`` with no
propagation step.

Similar texts hash into nearby angular sectors (``theta`` is a phasor
sum over token angles), so related episodes superpose into each other
— similarity compression for free.

## Fidelity budget (all geometric, no separate compressor)

- ``n_buckets ∝ r`` — deeper coordinates quantize angle more coarsely.
- contribution weight ``= r`` — deep episodes carry less signal.
- **evanescent decay** — the field's spatial frequencies above the
  propagating cutoff attenuate as ``exp(−κz)`` with propagation
  distance ``z = mouth_x − x``; at the throat only the low-frequency
  skeleton survives. This is the bandwidth floor as physics, not a
  chosen constant.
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
import sqlite3
from array import array
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["ID_FLOOR", "GabrielHornMemory", "HornCoordinate"]


def _snapshot[T](fn: Callable[[], Iterable[T]], attempts: int = 8) -> list[T]:
    """Materialize a collection that other threads may be mutating.

    ``save`` runs on the autosave/shutdown thread while episodes are
    still being stored and placed; iterating a live set/dict view
    raises ``RuntimeError`` ("Set/dictionary changed size during
    iteration"). Bounded retry yields a consistent point-in-time
    copy. Mirrors the helper in ``memory.py``/``semantic.py``/
    ``persistence.py``.
    """
    for _ in range(attempts - 1):
        try:
            return list(fn())
        except RuntimeError:
            continue
    return list(fn())


_TOKEN_RE = re.compile(r"[a-z0-9]+")
_TWO_PI = 2.0 * math.pi
# Floor for horn-native episode ids — far above anything the daemon's
# episode counter or the import script's allocator will reach, so
# Python-allocated ids can never collide with daemon-assigned ones.
# Public: importers must allocate remapped ids from this same floor.
ID_FLOOR = 4_000_000_000_000
_ID_FLOOR = ID_FLOOR
# Content-vector cache bound — complex64 dim-vectors are ~16 KB each,
# so 65k entries ≈ 1 GB resident. Beyond the cap vectors are still
# computed per query, just not retained (FIFO eviction).
_VEC_CACHE_MAX = 1 << 16
# Key cache bound — same 16 KB per entry; keys are cheap to
# recompute (seeded RNG) and consolidate streams every episode once
# per pass, so a small cache serves repeated decode/recall lookups
# without the ~3 GB an unbounded cache would hold at corpus scale.
_KEY_CACHE_MAX = 1 << 13
# Token phasor cache bound — (index, angle) pairs are ~100 B each;
# 1M entries ≈ 100 MB, far above realistic vocabulary.
_TOKEN_CACHE_MAX = 1 << 20
# Episodes scored per matvec chunk during search — bounds the
# transient (chunk × dim) complex64 stack to ~64 MB.
_SEARCH_CHUNK = 4096

# ── optical propagation constants (angular spectrum method) ────────
# Wavelength in sample units. Evanescent cutoff: spatial frequencies
# with fx² + fy² > 1/λ² decay as exp(−κz). λ = 3 puts the cutoff at
# |f| ≈ 0.33 cycles/sample — the upper third of the Nyquist band is
# evanescent, so a field propagated the full mouth→throat distance
# keeps only its low-frequency skeleton. That skeleton IS the throat
# bandwidth floor, emerging from diffraction rather than a parameter.
_OPTICAL_LAMBDA = 3.0
# Reference tilt: theta maps to a transverse spatial frequency of at
# most this many cycles/sample — a plane wave at angle theta. Kept
# below the evanescent cutoff so the reference itself always
# propagates; this is the angular-multiplexing axis of real
# holographic storage.
_TILT_FREQ = 0.30
# Below this propagation distance the transfer function is
# numerically identity — skip the FFT pair entirely.
_Z_EPS = 0.05
_PROPAGATION_K = _TWO_PI / _OPTICAL_LAMBDA

# ── sqlite persistence ─────────────────────────────────────────────
# The live store format. Episodes and coordinates are rows — append-
# mostly data that grows with the corpus — while the superposed
# bucket/junction fields are a small geometry-bounded set of blobs
# (~64 buckets × dim × 8 B ≈ 1 MB at dim=2048). Saves are incremental:
# dirty-tracked rows upsert, fields rewrite only when placements
# touched them. WAL keeps readers unblocked during the write
# transaction; a crash can lose at most the uncommitted save, same
# durability boundary the npz format had.
#
# optics_version marks the field-superposition format: 2 = propagated
# fields with the legacy decimal bucket-key packing, 3 = same fields
# with bit-packed keys (see _bucket_key_encode). Files below 2 hold
# pre-optics superpositions and rebuild lazily on first use.
_OPTICS_VERSION = 3
_SQLITE_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS episodes (
    id INTEGER PRIMARY KEY,
    ts INTEGER NOT NULL,
    text TEXT NOT NULL,
    sal REAL NOT NULL,
    emo BLOB,
    etype INTEGER NOT NULL,
    smod INTEGER NOT NULL,
    comp INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_episodes_ts ON episodes(ts);
CREATE TABLE IF NOT EXISTS coords (
    id INTEGER PRIMARY KEY,
    x REAL NOT NULL,
    r REAL NOT NULL,
    theta REAL NOT NULL,
    shell INTEGER NOT NULL,
    bucket INTEGER NOT NULL,
    horn INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS fields (
    kind TEXT NOT NULL,
    fkey INTEGER NOT NULL,
    cnt INTEGER NOT NULL,
    vec BLOB NOT NULL,
    PRIMARY KEY (kind, fkey)
);
"""
_SQLITE_SCHEMA_VERSION = 1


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
        direction: int = 1,
    ) -> None:
        self.dim = int(dim)
        self.depth_scale = float(depth_scale)
        self.salience_pull = float(salience_pull)
        self.base_buckets = int(base_buckets)
        self.min_buckets = int(min_buckets)
        # Travel direction along the horn axis: +1 enters at the
        # +x bell and drifts toward the origin (the canonical horn);
        # −1 is the reflected store — entrance at the −x bell,
        # crossing at the same junction, resting at x > 0. The
        # geometry is |x|-symmetric, so the two directions are the
        # same memory read in mirror order.
        self._dir = 1 if int(direction) >= 0 else -1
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
        # per search is wasteful — cache by episode_id. Bounded: at
        # corpus scale an unbounded cache is ~1 GB per 65k episodes.
        self._vec_cache: dict[int, np.ndarray] = {}
        # Keys are deterministic phases from episode_id — cache them;
        # consolidate rebuilds every bucket each cycle.
        self._key_cache: dict[int, np.ndarray] = {}
        # Token → episode postings for candidate-pruned search. Built
        # lazily on first search; store_episode updates it
        # incrementally. consolidate() only ever truncates text, so a
        # stale posting list stays a safe superset — extra candidates
        # score low, matches are never missed.
        self._token_index: dict[str, array] | None = None
        # High-water mark for fresh_episode_id — lazily seeded from the
        # records themselves so the allocator survives restarts without
        # extra persisted state. Explicit store_episode ids at or above
        # the floor push it forward.
        self._alloc_floor: int | None = None
        # Optical propagation state — grids depend on dim, so they are
        # (re)built lazily by _ensure_optics and invalidated whenever
        # dim changes (constructor or npz/json load).
        self._optics_ready = False
        self._optics_on = False
        self._optics_dim = -1
        self._field_shape: tuple[int, int] | None = None
        self._gamma: np.ndarray | None = None
        self._rows: np.ndarray | None = None
        self._cols: np.ndarray | None = None
        # Token → (basis index, angle) phasor parameters. The corpus
        # vocabulary is bounded (~100k tokens), so hashing each unique
        # token once and reusing the pair turns per-episode vector
        # construction from O(tokens × hash) into O(tokens × lookup).
        # dim-dependent — cleared whenever dim changes on load.
        self._token_param_cache: dict[str, tuple[int, float]] = {}
        # Set when a legacy (pre-optics) npz was loaded: the bucket and
        # junction superpositions were discarded and must be rebuilt
        # in the propagated-field domain. Rebuild is O(episodes × FFT)
        # — minutes at corpus scale — so it runs lazily on the first
        # geometric operation, never at load or on the search path.
        self._optics_pending = False
        # Incremental-persistence dirty sets — what changed since the
        # last sqlite flush. _place_contrib marks every touched
        # coordinate and flags the optics; record mutations mark the
        # episode row. A quiet save writes only meta.
        self._dirty_records: set[int] = set()
        self._dirty_coords: set[int] = set()
        self._optics_dirty = False

    # ── geometry ────────────────────────────────────────────────────

    def _radius(self, x: float) -> float:
        """Effective radius at coordinate ``x`` — distance from the
        throat ``|x − junction_x|`` over ``mouth_x``, floored at the
        throat bandwidth so the junction compresses but never
        annihilates. Measuring from the junction (not the origin) is
        what makes ``junction_x ≠ 0`` a real meeting point: the
        coarsest lattice sits exactly where the horns join."""
        return max(abs(float(x) - self.junction_x) / self.mouth_x, self._r_floor)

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
        optics = self._ensure_optics()
        k = self._key_vector_for(episode_id)
        if v_override is not None:
            if horn == 1 and optics:
                # Mirror side: the throat trace back-propagates as the
                # episode travels outward — decompression. d is the
                # distance past the junction; at d = 0 (just crossed)
                # this is the bare trace, at the mirror bell the
                # surviving band has re-collimated toward its
                # mouth-plane state.
                d = abs(float(x) - self.junction_x)
                field = self._backpropagate_field(v_override, d) if d > _Z_EPS else v_override
                contrib = k * field
            else:
                contrib = k * v_override
        elif horn == 0 and optics:
            # Encode side: the field propagates from the mouth plane
            # toward the throat — z is distance traveled along the
            # axis, so it is mouth_x − dir·x (dir=−1 reflects the
            # store: entrance at the −x bell). Evanescent decay does
            # the fidelity budgeting — depth literally diffracts the
            # high spatial frequencies away.
            z = self._propagation_depth(x)
            contrib = self._optical_bound(episode_id, theta, z)
        else:
            # Fallback (non-factorable dim, or mirror side without a
            # throat trace): direct unitary binding, no propagation.
            contrib = k * self._content_vector_for(episode_id)
        return self._place_contrib(episode_id, x, theta, horn=horn, contrib=contrib)

    def _place_contrib(
        self,
        episode_id: int,
        x: float,
        theta: float,
        *,
        horn: int,
        contrib: np.ndarray,
    ) -> HornCoordinate:
        """Register a precomputed field contribution into the bucket
        lattice — the geometry half of ``_place``, split out so the
        batched rebuild can supply propagated fields directly."""
        r = self._radius(x)
        shell = math.floor(abs(float(x) - self.junction_x))
        n_buckets = self._bucket_count(r)
        angle = float(theta) % _TWO_PI
        bucket = int(angle / _TWO_PI * n_buckets) % n_buckets

        key = (horn, shell, bucket)
        vec = self._buckets.get(key)
        if vec is None:
            vec = np.zeros(self.dim, dtype=np.complex64)
            self._buckets[key] = vec
            self._bucket_counts[key] = 0

        vec += np.complex64(r) * contrib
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
        self._dirty_coords.add(coord.episode_id)
        self._optics_dirty = True
        return coord

    def _place_encode_batch(
        self,
        jobs: list[tuple[int, float, float]],
        *,
        chunk: int = 512,
    ) -> None:
        """Batched encode-side placement: stack mouth fields, one
        ``fft2``/``ifft2`` pair per chunk, per-episode propagation
        distances via the broadcast transfer function. Identical math
        to per-episode ``_place`` — the FFT calls are just amortized.
        ``jobs`` are ``(episode_id, x, theta)`` triples."""
        assert (
            self._field_shape is not None
            and self._gamma is not None
            and self._rows is not None
            and self._cols is not None
        )
        for i in range(0, len(jobs), chunk):
            part = jobs[i : i + chunk]
            # Mouth fields for the whole chunk at once: content vectors
            # stacked, tilt factorized into per-episode row/column
            # phasors — identical to _mouth_field per episode.
            vs = np.stack([self._content_vector_for(ep_id) for ep_id, _, _ in part])
            thetas = np.fromiter((th for _, _, th in part), dtype=np.float64, count=len(part))
            ftx = _TILT_FREQ * np.cos(thetas)
            fty = _TILT_FREQ * np.sin(thetas)
            row_ph = np.exp(2j * np.pi * fty[:, None] * self._rows.ravel()[None, :])
            col_ph = np.exp(2j * np.pi * ftx[:, None] * self._cols.ravel()[None, :])
            ny, nx = self._field_shape
            u0 = (vs.reshape(len(part), ny, nx) * (row_ph[:, :, None] * col_ph[:, None, :])).astype(
                np.complex128
            )
            specs = np.fft.fft2(u0)
            zs = np.array([self._propagation_depth(x) for _, x, _ in part])
            hz = np.exp(1j * _PROPAGATION_K * zs[:, None, None] * self._gamma[None, :, :])
            props = np.fft.ifft2(specs * hz).astype(np.complex64).reshape(len(part), -1)
            for j, (ep_id, x, theta) in enumerate(part):
                contrib = self._key_vector_for(ep_id) * props[j]
                self._place_contrib(ep_id, x, theta, horn=0, contrib=contrib)

    def _place_mirror_batch(
        self,
        jobs: list[tuple[int, float, float, np.ndarray]],
        *,
        chunk: int = 512,
    ) -> None:
        """Batched mirror-side placement: back-propagate each throat
        trace by its distance past the junction — the decompression
        step — then phase-code and register. ``jobs`` are
        ``(episode_id, x, theta, trace)``; identical math to the
        per-episode ``_place`` mirror path."""
        assert self._field_shape is not None and self._gamma is not None
        ny, nx = self._field_shape
        for i in range(0, len(jobs), chunk):
            part = jobs[i : i + chunk]
            traces = np.stack([t for *_, t in part]).astype(np.complex128)
            specs = np.fft.fft2(traces.reshape(len(part), ny, nx))
            ds = np.array([abs(x - self.junction_x) for _, x, _, _ in part])
            hz = np.exp(-1j * _PROPAGATION_K * ds[:, None, None] * self._gamma.real[None, :, :])
            props = np.fft.ifft2(specs * hz).astype(np.complex64).reshape(len(part), -1)
            for j, (ep_id, x, theta, _trace) in enumerate(part):
                contrib = self._key_vector_for(ep_id) * props[j]
                self._place_contrib(ep_id, x, theta, horn=1, contrib=contrib)

    # ── content vectors ─────────────────────────────────────────────

    @staticmethod
    def _tokens(text: str) -> list[str]:
        return _TOKEN_RE.findall(text.lower())

    def _token_params(self, tok: str) -> tuple[int, float]:
        """Cached ``(basis index, angle)`` for a token — one blake2b
        hash per unique token per process, reused across every vector
        that contains it."""
        p = self._token_param_cache.get(tok)
        if p is None:
            h = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            p = (
                int.from_bytes(h[:4], "little") % self.dim,
                (int.from_bytes(h[4:8], "little") % 100_000) / 100_000.0 * _TWO_PI,
            )
            if len(self._token_param_cache) >= _TOKEN_CACHE_MAX:
                self._token_param_cache.pop(next(iter(self._token_param_cache)), None)
            self._token_param_cache[tok] = p
        return p

    def _content_vector(self, text: str) -> np.ndarray:
        """Deterministic content state: complex amplitudes, L2-normalized.

        Each token contributes a unit phasor ``e^{i theta}`` at a hashed
        basis index — amplitudes add coherently, so repeated and related
        tokens interfere by phase before the state is normalized to
        ``<v|v> = 1``.
        """
        vec = np.zeros(self.dim, dtype=np.complex128)
        toks = self._tokens(text)
        if toks:
            pairs = [self._token_params(t) for t in toks]
            idx = np.fromiter((p[0] for p in pairs), dtype=np.int64, count=len(pairs))
            ang = np.fromiter((p[1] for p in pairs), dtype=np.float64, count=len(pairs))
            # add.at, not fancy += — duplicate basis indices must
            # accumulate, which buffered fancy-index assignment drops.
            np.add.at(vec, idx, np.exp(1j * ang))
        n = float(np.linalg.norm(vec))
        if n > 0.0:
            vec /= n
        return vec.astype(np.complex64)

    def _content_vector_for(self, episode_id: int) -> np.ndarray:
        rec = self._records.get(episode_id)
        if rec is None:
            return np.zeros(self.dim, dtype=np.complex64)
        cached = self._vec_cache.get(episode_id)
        if cached is not None:
            return cached
        vec = self._content_vector(rec.text)
        if len(self._vec_cache) >= _VEC_CACHE_MAX:
            # FIFO eviction — oldest insertion goes first.
            self._vec_cache.pop(next(iter(self._vec_cache)), None)
        self._vec_cache[episode_id] = vec
        return vec

    def _ensure_token_index(self) -> dict[str, array]:
        """Lazily build the token→episodes inverted index.

        One O(corpus) tokenization pass per process. Postings only
        need to be a *superset* of true matches — consolidation
        truncates text (tokens are only ever removed) and re-stores
        add their tokens incrementally — so staleness costs extra
        candidates, never recall.
        """
        if self._token_index is None:
            # array('q') postings — episode ids exceed int32 (ALLOC_BASE
            # imports), and packed int64s keep the index ~5x smaller
            # than Python-int lists at corpus scale.
            index: dict[str, array] = {}
            for ep_id, rec in self._records.items():
                for tok in set(self._tokens(rec.text)):
                    index.setdefault(tok, array("q")).append(ep_id)
            self._token_index = index
        return self._token_index

    def _theta_for(self, text: str) -> float:
        """Angular coordinate: phasor sum over token angles.

        Tokens each contribute a unit phasor at a hashed angle; the
        resultant angle places content-similar episodes in the same
        angular sector so they superpose into each other.
        """
        toks = self._tokens(text)
        if not toks:
            return 0.0
        ang = np.fromiter(
            (self._token_params(t)[1] for t in toks),
            dtype=np.float64,
            count=len(toks),
        )
        re_sum = float(np.cos(ang).sum())
        im_sum = float(np.sin(ang).sum())
        if re_sum == 0.0 and im_sum == 0.0:
            return 0.0
        return math.atan2(im_sum, re_sum) % _TWO_PI

    # ── optical propagation (angular spectrum method) ───────────────

    @staticmethod
    def _field_layout(dim: int) -> tuple[int, int] | None:
        """Near-square (rows, cols) factorization of ``dim`` for the
        field plane, or None when no reasonable factorization exists."""
        if dim < 64:
            return None
        best: tuple[int, int] | None = None
        for a in range(1, math.isqrt(dim) + 1):
            if dim % a == 0:
                b = dim // a
                if best is None or abs(a - b) < abs(best[0] - best[1]):
                    best = (a, b)
        # A factorization is only a field *plane* when it is roughly
        # square — (1, N) propagates along a single axis and silently
        # breaks the 2D diffraction model, so unbalanced dims take the
        # direct-binding fallback instead.
        if best is None or best[1] > 4 * best[0]:
            return None
        return best

    def _ensure_optics(self) -> bool:
        """Build the propagation grids for the current ``dim``.

        Returns True when the store propagates fields optically;
        False for dims without a usable field-plane factorization,
        where binding falls back to the direct ``k*v`` path.
        """
        if self._optics_ready and self._optics_dim == self.dim:
            return self._optics_on
        self._optics_dim = self.dim
        self._optics_ready = True
        self._optics_on = False
        layout = self._field_layout(self.dim)
        if layout is None:
            return False
        ny, nx = layout
        self._field_shape = (ny, nx)
        fx = np.fft.fftfreq(nx)  # cycles/sample along columns
        fy = np.fft.fftfreq(ny)  # cycles/sample along rows
        f2 = fy[:, None] ** 2 + fx[None, :] ** 2
        # gamma = k_z/k = sqrt(1 − λ²f²) on the complex branch.
        # np.sqrt's principal root has Im ≥ 0: propagating components
        # (positive real part) pick up phase exp(i·k·z·γ), evanescent
        # components (negative real part → +i·√|·|) pick up decay
        # exp(−k·z·κ). One expression covers both regimes — this is
        # the angular spectrum transfer function's exact square root.
        self._gamma = np.sqrt((1.0 - _OPTICAL_LAMBDA**2 * f2).astype(np.complex128))
        self._rows = np.arange(ny, dtype=np.float64)[:, None]
        self._cols = np.arange(nx, dtype=np.float64)[None, :]
        self._optics_on = True
        return True

    def _tilt_field(self, theta: float) -> np.ndarray:
        """Reference-wave tilt: a linear phase ramp across the field
        plane — a plane wave arriving at angle ``theta``. This is the
        angular-multiplexing axis: each episode's field carries its own
        illumination angle, exactly as angularly multiplexed holograms
        in a photorefractive crystal are separated by reference angle."""
        assert self._rows is not None and self._cols is not None
        ftx = _TILT_FREQ * math.cos(float(theta))
        fty = _TILT_FREQ * math.sin(float(theta))
        # exp(i(a+b)) = exp(ia)·exp(ib) — the 2D ramp factorizes into
        # a row phasor and a column phasor, so the tilt costs 96
        # exponentials instead of 2048 with bit-identical output.
        row_ph = np.exp(2j * np.pi * fty * self._rows.ravel())
        col_ph = np.exp(2j * np.pi * ftx * self._cols.ravel())
        return (row_ph[:, None] * col_ph[None, :]).astype(np.complex64)

    def _propagate(self, field: np.ndarray, z: float) -> np.ndarray:
        """Angular-spectrum propagation by distance ``z``.

        ``U(z) = IFFT{FFT{U(0)} · exp(i·k·z·γ)}`` where ``γ`` is the
        complex sqrt from ``_ensure_optics``. Evanescent spectral
        components decay exponentially with ``z`` — high spatial
        frequencies literally diffract away as the field travels
        toward the throat.
        """
        assert self._gamma is not None
        spec = np.fft.fft2(field)
        hz = np.exp(1j * _PROPAGATION_K * float(z) * self._gamma)
        return np.fft.ifft2(spec * hz)

    def _backpropagate(self, field: np.ndarray, d: float) -> np.ndarray:
        """Inverse propagation by distance ``d`` — the mirror horn's
        decompression step.

        Phase-conjugate propagation ``exp(−i·k·d·Re γ)`` undoes the
        diffractive phase accrued since the throat for every surviving
        (propagating) spectral component. Evanescent components have
        ``Re γ = 0``, so they pass with gain exactly 1: what diffracted
        away at the throat stays away — decomposition restores the
        surviving band, it does not amplify noise or pretend the
        evanescent field still exists.
        """
        assert self._gamma is not None
        spec = np.fft.fft2(field)
        hz = np.exp(-1j * _PROPAGATION_K * float(d) * self._gamma.real)
        return np.fft.ifft2(spec * hz)

    def _propagation_depth(self, x: float) -> float:
        """Effective propagation depth of a coordinate: distance from
        the nearest bell along the travel axis. Encode-side coords
        measure distance traveled from the entrance (0 at the mouth,
        ``mouth_x`` at the throat); mirror-side coords measure
        distance remaining to their own bell — the same quantity,
        because back-propagation by ``d`` is forward propagation to
        ``mouth_x − d``."""
        return max(0.0, self.mouth_x - abs(float(x) - self.junction_x))

    def _optical_bound(self, episode_id: int, theta: float, z: float) -> np.ndarray:
        """The episode's field as recorded at propagation distance
        ``z``: content × reference tilt propagated through free space,
        then phase-coded by the binding key *in the recording plane*.

        The key must be applied after propagation, not before:
        diffraction mixes spatial frequencies, so an elementwise phase
        mask at the mouth plane does not commute with propagation and
        ``conj(k)`` could never unbind the diffracted field. Applied at
        the bucket plane it is exact — each episode's contribution is
        ``k_j ⊙ P_z(v_j ⊙ tilt_j)``, and unbinding is the adjoint in the
        same plane, exactly as a phase mask on a holographic plate is
        read out by its conjugate."""
        assert self._field_shape is not None
        u0 = self._mouth_field(episode_id, theta)
        u = self._propagate(u0, z) if z > _Z_EPS else u0
        prop = np.asarray(u, dtype=np.complex64).reshape(-1)
        return self._key_vector_for(episode_id) * prop

    def _mouth_field(self, episode_id: int, theta: float) -> np.ndarray:
        """The episode's field at the mouth plane (z = 0): content
        state × reference tilt, reshaped to the (rows, cols) field
        grid. Shared by ``_optical_bound`` and the batched rebuild."""
        assert self._field_shape is not None
        v = self._content_vector_for(episode_id)
        tilt = self._tilt_field(theta).reshape(-1)
        return (v * tilt).reshape(self._field_shape)

    def _backpropagate_field(self, trace: np.ndarray, d: float) -> np.ndarray:
        """Back-propagate a flat throat-trace vector by mirror-horn
        distance ``d`` and return the decompressed field in bucket
        layout. See ``_backpropagate`` for the physics."""
        assert self._field_shape is not None
        u0 = np.asarray(trace, dtype=np.complex64).reshape(self._field_shape)
        u = self._backpropagate(u0.astype(np.complex128), d)
        return np.asarray(u, dtype=np.complex64).reshape(-1)

    def _optical_reference(self, episode_id: int, theta: float, z: float) -> np.ndarray:
        """The unbound reference field — content × tilt propagated to
        ``z`` — used as the measurement basis in decode/junction
        similarity so the Born score compares like with like."""
        assert self._field_shape is not None
        v = self._content_vector_for(episode_id)
        tilt = self._tilt_field(theta).reshape(-1)
        u0 = (v * tilt).reshape(self._field_shape)
        u = self._propagate(u0, z) if z > _Z_EPS else u0
        return np.asarray(u, dtype=np.complex64).reshape(-1)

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

        Fresh episodes enter at ``|x − junction_x| ≈ mouth_x``
        (``r ≈ 1``, finest buckets, full payload retention). Depth
        accrues only through ``consolidate`` — geometry and sleep,
        never a clock.
        """
        ep_id = int(episode_id)
        if ep_id < 0:
            # The binding key seeds PCG64 with the id — negative ids
            # have no key stream, and changing the seed formula would
            # invalidate every saved store's superpositions.
            raise ValueError(f"episode_id must be non-negative: {ep_id}")
        if ep_id in self._records:
            # Re-storing an id would leave the old coordinate's bucket
            # contribution behind as a ghost superposition — the bucket
            # lattice cannot subtract it cleanly. Ids are allocated by
            # fresh_episode_id(); an explicit collision is an error,
            # not a silent overwrite.
            raise ValueError(f"episode_id already stored: {ep_id}")
        text = (text or "")[: self.max_text_chars]
        theta = self._theta_for(text)
        # Salience pulls the entry slightly off the mouth — highly
        # salient episodes start deeper-resistant (x shrinks slower).
        # The mouth sits one horn-length past the throat: bells at
        # junction_x ± mouth_x, matching _propagation_depth's model.
        eff_sal = max(0.0, min(1.0, float(salience)))
        x0 = self.junction_x + self._dir * self.mouth_x * (
            1.0 - 0.02 * (1.0 - self.salience_pull * eff_sal)
        )
        self._records[ep_id] = HornRecord(
            episode_id=ep_id,
            timestamp=int(timestamp),
            text=text,
            salience=float(salience),
            emotional_tag=list(emotional_tag or []),
            event_type=int(event_type),
            source_module=int(source_module),
        )
        self._dirty_records.add(ep_id)
        self._vec_cache.pop(ep_id, None)
        self._throat_trace.pop(ep_id, None)
        if self._alloc_floor is not None and ep_id >= self._alloc_floor:
            self._alloc_floor = ep_id + 1
        if self._token_index is not None:
            for tok in set(self._tokens(text)):
                self._token_index.setdefault(tok, array("q")).append(ep_id)
        coord = self._place(ep_id, x0, theta, horn=0)
        return coord

    def fresh_episode_id(self) -> int:
        """Allocate a horn-native episode id above every existing one.

        Seeded from ``max(records) + 1`` — never below ``_ID_FLOOR``
        even when the store holds small imported daemon ids — so the
        sequence survives restarts through the persisted records
        themselves and can never re-enter the daemon's id namespace.
        """
        if self._alloc_floor is None:
            self._alloc_floor = max(_ID_FLOOR, max(self._records.keys(), default=0) + 1)
        eid = self._alloc_floor
        self._alloc_floor += 1
        return eid

    def has_episode(self, episode_id: int) -> bool:
        """Whether the store holds a record for this id."""
        return int(episode_id) in self._records

    def recent_episodes(
        self, limit: int = 20, source_module: int | None = None
    ) -> list[HornRecord]:
        """Most recent records first — the horn-side equivalent of the
        daemon's ``GET_RECENT_EPISODES`` listing."""
        recs = [
            r
            for r in self._records.values()
            if source_module is None or r.source_module == source_module
        ]
        recs.sort(key=lambda r: r.timestamp, reverse=True)
        return recs[: max(1, int(limit))]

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
        x = self.junction_x + self._dir * self.mouth_x * (
            1.0 - age * (1.0 - self.salience_pull * eff_sal)
        )
        ep_id = int(episode_id)
        if ep_id < 0:
            raise ValueError(f"episode_id must be non-negative: {ep_id}")
        if ep_id in self._coords:
            # Same ghost-superposition rule as store_episode: the
            # bucket lattice cannot subtract a prior contribution, so
            # re-encoding a placed coordinate is an error, not a
            # silent overwrite. A record without a coordinate is fair
            # game — that is how a coord-less legacy row gets placed.
            raise ValueError(f"episode_id already placed: {ep_id}")
        if text and ep_id not in self._records:
            stored = text[: self.max_text_chars]
            self._records[ep_id] = HornRecord(
                episode_id=ep_id,
                timestamp=0,
                text=stored,
                salience=sal,
            )
            self._dirty_records.add(ep_id)
            if self._token_index is not None:
                for tok in set(self._tokens(stored)):
                    self._token_index.setdefault(tok, array("q")).append(ep_id)
        if self._alloc_floor is not None and ep_id >= self._alloc_floor:
            # Same high-water rule as store_episode — a legacy encode
            # above the floor must not let fresh_episode_id reissue it.
            self._alloc_floor = ep_id + 1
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
        """Rank stored episodes by content-vector cosine similarity.

        Candidates are pruned by the token inverted index: the content
        vector is a sum of per-token phasors, so an episode sharing no
        token with the query scores at the noise floor — restricting
        scoring to the posting-list union is exact for practical
        purposes and turns an O(corpus) scan into O(candidates).
        """
        q = (query or "").strip()
        if not q:
            return []
        qv = self._content_vector(q)
        qtoks = set(self._tokens(q))
        hits: list[tuple[float, int]] = []
        if qtoks and self._records:
            index = self._ensure_token_index()
            cand: set[int] = set()
            for tok in qtoks:
                cand.update(index.get(tok, ()))
            # Chunked matvec — one stacked (chunk × dim) complex64
            # product per block beats a Python-level vdot per episode.
            cand_list = sorted(cand)
            conj_q = np.conj(qv)
            for i in range(0, len(cand_list), _SEARCH_CHUNK):
                chunk = cand_list[i : i + _SEARCH_CHUNK]
                vecs = np.stack([self._content_vector_for(e) for e in chunk])
                sims = np.abs(vecs @ conj_q) ** 2
                for j, ep_id in enumerate(chunk):
                    sim = float(sims[j])
                    if sim > 0.0:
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
        self._ensure_buckets_ready()
        vec = self._buckets.get((coord.horn, coord.shell, coord.bucket))
        rec = self._records.get(int(episode_id))
        if vec is None or rec is None:
            return None
        post = self._unbind(vec, coord.episode_id)
        if self._ensure_optics():
            # The bucket holds the episode's field propagated to its
            # coordinate depth — the measurement basis is the same
            # content × tilt propagated to the same distance, so the
            # Born score isolates diffraction loss and crosstalk
            # rather than a propagation mismatch. Mirror-side coords
            # sit just past the throat, which is exactly where their
            # traces were measured; dir·x is distance traveled.
            z = self._propagation_depth(coord.x)
            ref = self._optical_reference(coord.episode_id, coord.theta, z)
        else:
            ref = self._content_vector_for(coord.episode_id)
        return self._born_probability(post, ref)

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
        # PCG64 seeded directly — the identical stream default_rng
        # produces for an int seed, minus the SeedSequence wrapper.
        # exp(iθ) is the unit phasor itself: same key, one ufunc.
        phases = np.random.Generator(np.random.PCG64(ep_id)).uniform(0.0, _TWO_PI, size=self.dim)
        k = np.exp(1j * phases).astype(np.complex64)
        if len(self._key_cache) >= _KEY_CACHE_MAX:
            self._key_cache.pop(next(iter(self._key_cache)), None)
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
        if self._ensure_optics():
            # Crossing fields arrive at the throat having propagated
            # the full mouth→origin distance — maximum diffraction,
            # minimum surviving bandwidth. This is the r_j floor
            # emerging from physics rather than a chosen constant.
            z = self._propagation_depth(self.junction_x)
            contrib = self._optical_bound(episode_id, theta, z)
        else:
            contrib = self._key_vector_for(episode_id) * self._content_vector_for(episode_id)
        vec += np.complex64(self._radius(self.junction_x)) * contrib
        self._junction_counts[bucket] += 1
        self._optics_dirty = True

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
        self._ensure_buckets_ready()
        bucket = self._junction_bucket_for(coord.theta)
        vec = self._junction.get(bucket)
        rec = self._records.get(int(episode_id))
        if vec is None or rec is None:
            return None
        post = self._unbind(vec, coord.episode_id)
        if self._ensure_optics():
            # Throat traces are fields propagated the full
            # mouth→junction distance — compare against the same
            # propagation of the unbound reference.
            z = self._propagation_depth(self.junction_x)
            ref = self._optical_reference(coord.episode_id, coord.theta, z)
        else:
            ref = self._content_vector_for(coord.episode_id)
        return self._born_probability(post, ref)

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
        lattice — then keeps traveling outward on the mirror horn:
        decompression, not rest. Mirror drift runs at a rate
        proportional to the horn length remaining — a positive curve,
        fastest just past the junction where crosstalk is worst —
        while each placement back-propagates the trace toward its
        mouth-plane state and the growing radius refines the angular
        buckets. Every fidelity loss happens once, at the center;
        everything past it is recovery.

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
        # A legacy-loaded store has no superpositions yet — materialize
        # them before this pass clears and rebuilds the buckets, so
        # resting mirror-side traces exist for _place to re-bind.
        self._ensure_buckets_ready()
        old = list(self._coords.values())
        self._buckets.clear()
        self._bucket_counts.clear()
        self._coords.clear()
        # _vec_cache is NOT cleared: the only text mutation this pass
        # makes is the crossing truncation, which pops its own
        # episode's vector — every other cached vector is still exact.
        # Encode-side placements are deferred and flushed through the
        # batched propagator — mirror/crossing placements stay inline
        # because their throat reads must interleave with the junction
        # binds in pass order.
        encode_jobs: list[tuple[int, float, float]] = []
        mirror_jobs: list[tuple[int, float, float, np.ndarray]] = []
        optics = self._ensure_optics()
        for i, c in enumerate(old):
            rec = self._records.get(c.episode_id)
            if c.horn == 0:
                # Encode side: steady drift toward the junction —
                # momentum, not stalling. Salience resists but never
                # stops the travel. dir·step carries the direction:
                # +1 travels −x, −1 (the reflected store) travels +x.
                # Stored salience is evidence, not a clamp — bound it
                # here so an over-range record cannot reverse the drift.
                sal = rec.salience if rec is not None else 0.5
                sal = max(0.0, min(1.0, float(sal)))
                new_x = c.x - self._dir * step * (1.0 - self.salience_pull * sal)
                crossing = (new_x - self.junction_x) * self._dir <= 0.0
                horn = 1 if crossing else 0
            else:
                # Mirror side: decompression, not rest. The trace
                # keeps traveling outward along the same axis — the
                # journey is one continuous path through the throat —
                # at a rate proportional to the horn length remaining,
                # so recovery follows a positive curve: fastest just
                # past the junction where crosstalk is worst,
                # asymptotic at the mirror bell. Salience resists the
                # drift exactly as on the encode side — clamped the
                # same way so over-range evidence cannot invert it.
                sal = rec.salience if rec is not None else 0.5
                sal = max(0.0, min(1.0, float(sal)))
                remaining = max(0.0, self.mouth_x - abs(c.x - self.junction_x))
                rate = (1.0 - self.salience_pull * sal) * (remaining / self.mouth_x)
                new_x = c.x - self._dir * step * rate
                horn = 1
                crossing = False
            if horn == 1:
                # The mirror bell is the end of the horn:
                # |x − junction_x| ≤ mouth_x. A large decay can carry
                # a fresh crossing clear past it — r > 1 would grow
                # the bucket lattice past base_buckets, and
                # remaining = 0 would strand the episode there
                # forever. Out-of-range coords can also arrive from
                # saves written under the old origin-relative
                # geometry. Land at the bell, fully recovered.
                over = abs(new_x - self.junction_x) - self.mouth_x
                if over > 0.0:
                    new_x -= math.copysign(over, new_x - self.junction_x)
            v_override = None
            if crossing:
                if rec is not None:
                    # The crossing is the compression — the episode
                    # just passed the bottleneck into the shared throat
                    # lattice at r_j bandwidth, so it is compressed
                    # whether or not its text exceeded the budget.
                    rec.compressed = True
                    self._dirty_records.add(c.episode_id)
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
            if horn == 0 and optics:
                encode_jobs.append((c.episode_id, new_x, c.theta))
            elif horn == 1 and optics and v_override is not None:
                mirror_jobs.append((c.episode_id, new_x, c.theta, v_override))
            else:
                self._place(c.episode_id, new_x, c.theta, horn=horn, v_override=v_override)
            if should_stop is not None and (i & 0xFF) == 0xFF and should_stop():
                # Abandon the remainder — but never lose it: every
                # unprocessed episode goes back at its original
                # coordinate, mirror-side traces keeping their throat
                # read. Consolidation is opportunistic; the next
                # transition finishes what this one started.
                for rest in old[i + 1 :]:
                    rv = self._throat_trace.get(rest.episode_id) if rest.horn == 1 else None
                    if rest.horn == 0 and optics:
                        encode_jobs.append((rest.episode_id, rest.x, rest.theta))
                    elif rest.horn == 1 and optics and rv is not None:
                        mirror_jobs.append((rest.episode_id, rest.x, rest.theta, rv))
                    else:
                        self._place(
                            rest.episode_id,
                            rest.x,
                            rest.theta,
                            horn=rest.horn,
                            v_override=rv,
                        )
                self._place_encode_batch(encode_jobs)
                self._place_mirror_batch(mirror_jobs)
                return i + 1
        if encode_jobs:
            self._place_encode_batch(encode_jobs)
        if mirror_jobs:
            self._place_mirror_batch(mirror_jobs)
        return len(old)

    # ── persistence ─────────────────────────────────────────────────

    # Bucket keys pack (horn, shell, bucket) into one int for the
    # fields table / npz arrays. v3 uses bit fields — 22 bits each for
    # shell and bucket, horn in the high bits — collision-free for any
    # geometry the store can physically hold (4M angular buckets is
    # already ~64 GB of complex64; 4M unit shells is an absurd horn).
    # The v1/v2 decimal packing (horn·10⁶ + shell·10³ + bucket)
    # silently collided once shell ≥ 1000 or bucket ≥ 1000, folding
    # distinct mouthpieces into one superposition.
    _BUCKET_KEY_SHIFT = 22
    _BUCKET_KEY_MASK = (1 << _BUCKET_KEY_SHIFT) - 1

    @classmethod
    def _bucket_key_encode(cls, horn: int, shell: int, bucket: int) -> int:
        return (
            (int(horn) << (2 * cls._BUCKET_KEY_SHIFT))
            | (int(shell) << cls._BUCKET_KEY_SHIFT)
            | int(bucket)
        )

    @classmethod
    def _bucket_key_decode(cls, code: int, *, legacy: bool = False) -> tuple[int, int, int]:
        code = int(code)
        if legacy:
            horn, rem = divmod(code, 1_000_000)
            shell, bucket = divmod(rem, 1_000)
            return horn, shell, bucket
        return (
            code >> (2 * cls._BUCKET_KEY_SHIFT),
            (code >> cls._BUCKET_KEY_SHIFT) & cls._BUCKET_KEY_MASK,
            code & cls._BUCKET_KEY_MASK,
        )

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
    def _emo_block(records: list[HornRecord]) -> tuple[np.ndarray, np.ndarray]:
        """((n,W) f64 tag block, (n,) counts) — W is the widest tag in
        the store, floored at the canonical 12 so typical saves keep
        the same shape. The sqlite store keeps tags at full length;
        the npz must too or export is lossy. Counts are u16 — u8
        would wrap silently past 255."""
        width = max([12] + [len(r.emotional_tag) for r in records])
        block = np.zeros((len(records), width), dtype=np.float64)
        counts = np.zeros(len(records), dtype=np.uint16)
        for i, r in enumerate(records):
            tag = r.emotional_tag[:width]
            if tag:
                block[i, : len(tag)] = tag
            counts[i] = len(tag)
        return block, counts

    def save(self, path: str | Path) -> None:
        """Persist the store. ``.npz`` writes the legacy array dump;
        everything else writes the incremental sqlite store — the
        live format. Suffix dispatch keeps ``.npz`` usable for
        exports and the legacy roundtrip test."""
        target = Path(path)
        if target.suffix == ".npz":
            self._save_npz(target)
            return
        if target.suffix not in (".sqlite", ".sqlite3", ".db"):
            target = target.with_suffix(".sqlite")
        self._save_sqlite(target)

    def _save_sqlite(self, target: Path) -> None:
        """Incremental flush: upsert only rows dirtied since the last
        save, rewrite the geometry-bounded field blobs only when
        placements touched them. A quiet save is a handful of meta
        upserts — no O(store) rewrite."""
        target.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(target, timeout=30.0)
        # Point-in-time copies of the dirty sets and field keys — the
        # metronome keeps storing and placing episodes while this save
        # runs, and iterating a live set/dict raises RuntimeError.
        dirty_records = _snapshot(lambda: self._dirty_records)
        dirty_coords = _snapshot(lambda: self._dirty_coords)
        bucket_keys = _snapshot(lambda: self._buckets)
        junction_keys = _snapshot(lambda: self._junction)
        try:
            con.execute("PRAGMA journal_mode=WAL")
            con.execute("PRAGMA synchronous=FULL")
            con.execute("PRAGMA busy_timeout=30000")
            con.executescript(_SQLITE_SCHEMA)
            meta = {
                "schema_version": str(_SQLITE_SCHEMA_VERSION),
                "optics_version": str(_OPTICS_VERSION),
                "optics_pending": "1" if self._optics_pending else "0",
                "dim": str(self.dim),
                "depth_scale": repr(self.depth_scale),
                "salience_pull": repr(self.salience_pull),
                "base_buckets": str(self.base_buckets),
                "min_buckets": str(self.min_buckets),
                "junction_x": repr(self.junction_x),
                "max_text_chars": str(self.max_text_chars),
                "mouth_x": repr(self.mouth_x),
                "direction": str(self._dir),
            }
            with con:
                con.executemany(
                    "INSERT INTO meta(key, value) VALUES(?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                    meta.items(),
                )
                for eid in dirty_records:
                    rec = self._records.get(eid)
                    if rec is None:
                        continue
                    emo = (
                        np.asarray(rec.emotional_tag, dtype=np.float64).tobytes()
                        if rec.emotional_tag
                        else None
                    )
                    con.execute(
                        "INSERT INTO episodes"
                        "(id, ts, text, sal, emo, etype, smod, comp)"
                        " VALUES(?, ?, ?, ?, ?, ?, ?, ?) "
                        "ON CONFLICT(id) DO UPDATE SET"
                        " ts=excluded.ts, text=excluded.text, sal=excluded.sal,"
                        " emo=excluded.emo, etype=excluded.etype,"
                        " smod=excluded.smod, comp=excluded.comp",
                        (
                            eid,
                            rec.timestamp,
                            rec.text,
                            rec.salience,
                            emo,
                            rec.event_type,
                            rec.source_module,
                            1 if rec.compressed else 0,
                        ),
                    )
                for eid in dirty_coords:
                    coord = self._coords.get(eid)
                    if coord is None:
                        continue
                    con.execute(
                        "INSERT INTO coords"
                        "(id, x, r, theta, shell, bucket, horn)"
                        " VALUES(?, ?, ?, ?, ?, ?, ?) "
                        "ON CONFLICT(id) DO UPDATE SET"
                        " x=excluded.x, r=excluded.r, theta=excluded.theta,"
                        " shell=excluded.shell, bucket=excluded.bucket,"
                        " horn=excluded.horn",
                        (
                            eid,
                            coord.x,
                            coord.r,
                            coord.theta,
                            coord.shell,
                            coord.bucket,
                            coord.horn,
                        ),
                    )
                if self._optics_dirty and not self._optics_pending:
                    # Fields are geometry-bounded (shells × angular
                    # buckets per shell + the throat lattice) — a few
                    # MB at most — so a full rewrite beats tracking
                    # per-key dirt across a consolidate pass that
                    # touches every bucket anyway.
                    con.execute("DELETE FROM fields")
                    rows = [
                        (
                            "bucket",
                            self._bucket_key_encode(*k),
                            self._bucket_counts[k],
                            self._buckets[k].astype(np.complex64, copy=False).tobytes(),
                        )
                        for k in bucket_keys
                    ]
                    rows += [
                        (
                            "junction",
                            int(k),
                            self._junction_counts[k],
                            self._junction[k].astype(np.complex64, copy=False).tobytes(),
                        )
                        for k in junction_keys
                    ]
                    con.executemany(
                        "INSERT INTO fields(kind, fkey, cnt, vec) VALUES(?, ?, ?, ?)",
                        rows,
                    )
            # Bound the WAL between saves — the store is single-writer,
            # so a checkpoint on close keeps the directory clean.
            con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        finally:
            con.close()
        # Clear only the ids this save actually wrote — episodes stored
        # or placed mid-save must stay dirty for the next flush.
        self._dirty_records.difference_update(dirty_records)
        self._dirty_coords.difference_update(dirty_coords)
        self._optics_dirty = False

    def _save_npz(self, target: Path) -> None:
        """Persist the store as ``.npz`` — coords, records, and the
        bucket/junction superpositions themselves.

        Vectors are *not* recomputed on load: the superposed bucket
        arrays are saved directly (they are few and small), coords and
        records restore the payloads, and mirror-side throat traces are
        re-measured from the junction lattice — so load is O(buckets),
        not O(episodes × tokenization).
        """
        coords = _snapshot(lambda: self._coords.values())
        records = _snapshot(lambda: self._records.values())
        bk_keys = _snapshot(lambda: self._buckets)
        j_keys = _snapshot(lambda: self._junction)
        emo_block, emo_n = self._emo_block(records)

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
                # Format marker: 2 = bucket/junction vectors hold
                # optically propagated fields with mirror-side
                # back-propagation (decompression); 3 = same fields
                # with bit-packed bucket keys. Older files hold
                # pre-optics or decimal-packed superpositions and are
                # rebuilt/decoded accordingly on load.
                optics_version=np.array([_OPTICS_VERSION], dtype=np.int64),
                direction=np.array([self._dir], dtype=np.int64),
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
                # emotional tags as a padded (n,W) f64 block + counts.
                rec_id=np.array([r.episode_id for r in records], dtype=np.int64),
                rec_ts=np.array([r.timestamp for r in records], dtype=np.int64),
                rec_text_off=self._blob_offsets([r.text for r in records]),
                rec_text_blob=self._blob_bytes([r.text for r in records]),
                rec_sal=np.array([r.salience for r in records], dtype=np.float64),
                # f64 — same precision the sqlite store keeps; older
                # f32 blocks still decode (float() is dtype-agnostic).
                rec_emo=emo_block,
                rec_emo_n=emo_n,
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
        if "direction" in data.files:
            self._dir = 1 if int(data["direction"][0]) >= 0 else -1
        else:
            self._dir = 1
        self._r_floor = self.min_buckets / self.base_buckets
        # dim may differ from the constructor's — rebuild optics grids.
        self._optics_ready = False
        self._optics_pending = False
        self._reset_runtime_state()

        blob = data["rec_text_blob"].tobytes()
        offs = data["rec_text_off"]
        # Emotional tags postdate the earliest npz saves — a missing
        # block means "no tags", not a corrupt file.
        emo_block = data["rec_emo"] if "rec_emo" in data.files else None
        emo_n = data["rec_emo_n"] if "rec_emo_n" in data.files else None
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
            n_emo = int(emo_n[i]) if emo_n is not None else 0
            tag = (
                [float(v) for v in emo_block[i, :n_emo]]
                if emo_block is not None and n_emo > 0
                else []
            )
            self._records[int(eid)] = HornRecord(
                episode_id=int(eid),
                timestamp=int(ts),
                text=text,
                salience=float(sal),
                emotional_tag=tag,
                event_type=int(et),
                source_module=int(sm),
                compressed=bool(comp),
            )

        # coord_horn postdates the earliest saves too — absent means
        # every coordinate was encode-side.
        coord_horns = (
            data["coord_horn"]
            if "coord_horn" in data.files
            else np.zeros(len(data["coord_id"]), dtype=np.int64)
        )
        for eid, x, r, th, sh, bk, hn in zip(
            data["coord_id"],
            data["coord_x"],
            data["coord_r"],
            data["coord_theta"],
            data["coord_shell"],
            data["coord_bucket"],
            coord_horns,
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

        # Pre-v2 npz files hold superpositions from an older domain
        # (direct k*v binds, or frozen mirror traces without
        # back-propagation). Discard them and rebuild the
        # propagated-field superpositions from coords+records below.
        optics_version = int(data["optics_version"][0]) if "optics_version" in data.files else 0
        legacy_optics = optics_version < 2
        legacy_keys = optics_version < 3
        if not legacy_optics:
            for code, vec, cnt in zip(
                data["bk_key"], data["bk_val"], data["bk_count"], strict=True
            ):
                key = self._bucket_key_decode(int(code), legacy=legacy_keys)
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
        else:
            # Pre-optics superpositions were discarded above; the
            # propagated-field rebuild is deferred to the first
            # geometric operation via _ensure_buckets_ready — load and
            # search must not pay an O(episodes) FFT pass.
            self._optics_pending = True
        # Everything just loaded differs from any sqlite file on disk
        # — the dirty sets must reflect that or a format-converting
        # save would write meta only and lose the store.
        self._dirty_records.update(self._records)
        self._dirty_coords.update(self._coords)
        self._optics_dirty = True
        return len(self._coords)

    def _ensure_buckets_ready(self) -> None:
        """Rebuild bucket/junction superpositions after a legacy load.

        Same order as ``_load_json``: every mirror-side (crossed)
        episode binds into the throat lattice first so each trace
        emerges with the full crossing set's interference, then
        readback, then mouthpiece placement at each coordinate's
        propagation depth. Idempotent — the flag clears before the
        rebuild so nested ``_place`` calls cannot recurse.
        """
        if not self._optics_pending:
            return
        self._optics_pending = False
        self._buckets.clear()
        self._bucket_counts.clear()
        self._junction.clear()
        self._junction_counts.clear()
        self._throat_trace.clear()
        coords = list(self._coords.values())
        for coord in coords:
            if coord.horn == 1:
                self._junction_place(coord.episode_id, coord.theta)
        for coord in coords:
            if coord.horn == 1:
                self._throat_read(coord.episode_id, coord.theta)
        if self._ensure_optics():
            # Mirror side — throat traces back-propagated by their
            # distance past the junction (decompression), batched.
            mirror_jobs: list[tuple[int, float, float, np.ndarray]] = []
            for coord in coords:
                if coord.horn == 1:
                    v = self._throat_trace.get(coord.episode_id)
                    if v is not None:
                        mirror_jobs.append((coord.episode_id, coord.x, coord.theta, v))
                    else:
                        contrib = self._key_vector_for(coord.episode_id) * self._content_vector_for(
                            coord.episode_id
                        )
                        self._place_contrib(
                            coord.episode_id,
                            coord.x,
                            coord.theta,
                            horn=1,
                            contrib=contrib,
                        )
            if mirror_jobs:
                self._place_mirror_batch(mirror_jobs)
            # Encode side — batched angular-spectrum propagation:
            # one FFT pair per chunk instead of per episode.
            self._place_encode_batch([(c.episode_id, c.x, c.theta) for c in coords if c.horn == 0])
        else:
            for coord in coords:
                v_override = self._throat_trace.get(coord.episode_id) if coord.horn == 1 else None
                self._place(
                    coord.episode_id,
                    coord.x,
                    coord.theta,
                    horn=coord.horn,
                    v_override=v_override,
                )

    def load(self, path: str | Path) -> int:
        """Restore the store. Dispatch is by magic bytes, not suffix:
        sqlite is the live format, ``.npz`` and legacy ``.json`` still
        load (coords + records, buckets rebuilt where needed)."""
        target = Path(path)
        with target.open("rb") as fh:
            magic = fh.read(16)
        if magic[:2] == b"PK":
            return self._load_npz(target)
        if magic.startswith(b"SQLite format 3"):
            return self._load_sqlite(target)
        return self._load_json(target)

    def _reset_runtime_state(self) -> None:
        """Clear every in-memory structure before a load repopulates
        it — shared by all three format loaders."""
        self._buckets.clear()
        self._bucket_counts.clear()
        self._junction.clear()
        self._junction_counts.clear()
        self._throat_trace.clear()
        self._coords.clear()
        self._records.clear()
        self._vec_cache.clear()
        self._key_cache.clear()
        self._token_index = None
        self._token_param_cache.clear()
        self._alloc_floor = None
        self._dirty_records.clear()
        self._dirty_coords.clear()
        self._optics_dirty = False

    def _load_sqlite(self, target: Path) -> int:
        """Restore from the incremental sqlite store.

        Records and coordinates come back as rows; the field blobs
        restore the superposed bucket/junction states directly (same
        contract as the npz path — vectors are never recomputed).
        ``optics_pending`` in meta means the fields were never written
        (a legacy npz migration that hasn't rebuilt yet), so the
        propagated-field superpositions are rebuilt lazily on the
        first geometric operation exactly as a legacy npz would be.
        """
        con = sqlite3.connect(f"file:{target}?mode=ro", uri=True)
        try:
            meta = dict(con.execute("SELECT key, value FROM meta"))
            if not meta:
                return 0
            schema_version = int(meta.get("schema_version", "0"))
            if schema_version > _SQLITE_SCHEMA_VERSION:
                raise ValueError(
                    f"unsupported horn sqlite schema_version {schema_version} "
                    f"(this build reads up to {_SQLITE_SCHEMA_VERSION})"
                )
            self.dim = int(meta["dim"])
            self.depth_scale = float(meta["depth_scale"])
            self.salience_pull = float(meta["salience_pull"])
            self.base_buckets = int(meta["base_buckets"])
            self.min_buckets = int(meta["min_buckets"])
            self.junction_x = float(meta["junction_x"])
            self.max_text_chars = int(meta["max_text_chars"])
            self.mouth_x = float(meta["mouth_x"])
            self._dir = 1 if int(meta.get("direction", "1")) >= 0 else -1
            self._r_floor = self.min_buckets / self.base_buckets
            self._optics_ready = False
            self._optics_pending = False
            self._reset_runtime_state()

            for eid, ts, text, sal, emo, et, sm, comp in con.execute(
                "SELECT id, ts, text, sal, emo, etype, smod, comp FROM episodes"
            ):
                tag = [float(v) for v in np.frombuffer(emo, dtype="<f8")] if emo else []
                self._records[int(eid)] = HornRecord(
                    episode_id=int(eid),
                    timestamp=int(ts),
                    text=text,
                    salience=float(sal),
                    emotional_tag=tag,
                    event_type=int(et),
                    source_module=int(sm),
                    compressed=bool(comp),
                )

            for eid, x, r, th, sh, bk, hn in con.execute(
                "SELECT id, x, r, theta, shell, bucket, horn FROM coords"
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

            optics_version = int(meta.get("optics_version", "0"))
            legacy_optics = meta.get("optics_pending") == "1" or optics_version < 2
            legacy_keys = optics_version < 3
            if not legacy_optics:
                for kind, fkey, cnt, vec in con.execute("SELECT kind, fkey, cnt, vec FROM fields"):
                    arr = np.frombuffer(vec, dtype=np.complex64).copy()
                    if kind == "bucket":
                        bkey = self._bucket_key_decode(int(fkey), legacy=legacy_keys)
                        self._buckets[bkey] = arr
                        self._bucket_counts[bkey] = int(cnt)
                    elif kind == "junction":
                        self._junction[int(fkey)] = arr
                        self._junction_counts[int(fkey)] = int(cnt)
                    # Unknown kinds are skipped, not folded into the
                    # junction — a catch-all else would let a foreign
                    # row silently corrupt the throat lattice.
                # Re-measure mirror-side traces from the restored
                # throat — needs only keys + junction, no content
                # vectors (same contract as the npz path).
                for coord in self._coords.values():
                    if coord.horn == 1:
                        self._throat_read(coord.episode_id, coord.theta)
            else:
                self._optics_pending = True
            # Everything just loaded differs from any sqlite file on
            # disk — the dirty sets must reflect that or a
            # format-converting save would write meta only and lose
            # the store (same contract as the npz path).
            self._dirty_records.update(self._records)
            self._dirty_coords.update(self._coords)
            self._optics_dirty = True
            return len(self._coords)
        finally:
            con.close()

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
        self.mouth_x = float(data.get("mouth_x", self.depth_scale))
        self._dir = 1 if int(data.get("direction", 1)) >= 0 else -1
        self._r_floor = self.min_buckets / self.base_buckets
        self._optics_ready = False
        self._optics_pending = False
        self._reset_runtime_state()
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
        # quantization — _place handles the optical path (propagated
        # bound fields on the encode side, re-bound throat traces on
        # the mirror side).
        for coord in coords:
            v_override = self._throat_trace.get(coord.episode_id) if coord.horn == 1 else None
            self._place(
                coord.episode_id,
                coord.x,
                coord.theta,
                horn=coord.horn,
                v_override=v_override,
            )
        # Pass-3 placements marked coords/optics dirty already; the
        # records were populated directly and still need marking so a
        # sqlite save can't lose them.
        self._dirty_records.update(self._records)
        return len(self._coords)

    def stats(self) -> dict[str, float | int]:
        """Summary metrics for the horn store."""
        # Materialize the optics grids so the reported flag reflects
        # the store's capability, not whether a geometric op has run.
        self._ensure_optics()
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
            "optics": bool(self._optics_on),
            "optics_pending": bool(self._optics_pending),
            "junction_buckets": len(self._junction),
            "junction_episodes": sum(self._junction_counts.values()),
            "compressed_records": sum(1 for r in self._records.values() if r.compressed),
            "text_bytes": text_bytes,
            "bucket_mb": bucket_bytes / (1024 * 1024),
            "coord_mb": coord_bytes / (1024 * 1024),
            "total_mb": (bucket_bytes + coord_bytes + text_bytes) / (1024 * 1024),
        }
