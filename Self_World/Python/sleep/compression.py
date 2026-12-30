"""Algorithmic sleep compression — the compaction pass that keeps Genesis bounded.

## Modeling note

This module implements **memory compaction** — VQ codebook retraining,
edge migration into the holographic graph, and episode summarization —
inspired by but not equivalent to biological sleep consolidation.
Biological memory consolidation is selective replay and systems-level
transformation in which hippocampal episodic traces are gradually
integrated into neocortical semantic networks (Rasch & Born, 2013);
it is not destructive deletion. The "compact LTM" phase below deletes
raw episodes after extracting their semantic content, which is a
storage-management decision, not a model of memory transformation.
The synaptic-homeostasis renormalization is a weight-scaling operation
inspired by Tononi & Cirelli (2006), but it operates on graph edge
weights, not synaptic strengths. The biological language used below
("hippocampal → neocortical transfer," "synaptic reorganization")
marks analogies, not mechanistic claims.

This module implements the sleep compression algorithm that runs during
N3 slow-wave sleep. It is the third pillar of Genesis's bounded-growth
architecture, alongside vector quantization (VQ) and holographic
associative graphs.

# What sleep compression does

During wakefulness, Genesis accumulates:
- New concepts from learning and conversation
- New edges from frontal_lobe.reasoning and bridge creation
- New LTM episodes from every experience

Without compression, this growth is monotonic — it will eventually
exhaust disk and memory. Algorithmic sleep is the compaction pass that
keeps it bounded.

Three phases, mirroring biological sleep:

1. **Quantize** (hippocampal → neocortical transfer):
   Retrain the VQ codebook with current concept embeddings. Identify
   near-duplicate concepts (same prototype, tiny residual) as merge
   candidates. The codebook compresses the embedding space.

2. **Holographize** (synaptic reorganization):
   Migrate all auto-generated bridge edges into the holographic
   associative graph. Delete them from the explicit edge list. The
   explicit graph retains only "real" edges — stated, learned, inferred.
   The holographic graph handles fuzzy associations at fixed size.

3. **Compact LTM** (memory consolidation):
   Replay recent LTM episodes, extract their semantic content (concepts
   + associations), bind the associations into the holographic graph,
   and delete the raw episodes. Only high-salience episodes are retained
   verbatim. The episode's *meaning* persists in the compressed
   representation; the raw text is transient.

Synaptic homeostasis is *not* a phase of this pass: SHY
renormalisation is a continuous process that lives in the
``SynapticDownscaler`` on her inner-life loop — every N3 tick
downscales weights proportionally at a rate set by accumulated
synaptic load and the body's sleep pressure (Tononi & Cirelli:
discharge rate ∝ sleep pressure). The old lumped renormalisation
here — one multiplicative sweep per pass — was replaced by that
continuous model; what remains is the compression itself.

# Integration

This module's steps are queued by ``Mind._build_n3_work()`` after the
existing ``consolidate_during_sleep`` pass. It augments — does not
replace — the existing sleep consolidation.

# Neuroscience grounding

- **Replay & consolidation**: episodic memories (hippocampus) are
  replayed and transferred to semantic memory (neocortex). This is
  literally VQ codebook update — the day's episodes are compressed
  into prototypes and residuals. (McClelland et al., 1995)

- **Synaptic homeostasis**: synaptic weights that grew during the day
  are globally downscaled. This prevents saturation and keeps the
  system learnable. Modelled continuously by the
  ``SynapticDownscaler`` — proportional ``w −= rate·dt·w`` per N3
  tick, rate gated by synaptic load and the body's adenosine/sleep
  pressure — not by a pass here. (Tononi & Cirelli, 2006)

- **Memory pruning**: weak/noisy associations are eliminated. In the
  holographic model, this is denoising — the sleep replay process
  re-encodes the strongest associations and lets the weak noise decay.

It wakes up smaller than it went to sleep — not because it forgot,
but because it *compressed*.
"""

from __future__ import annotations

import copy
import logging
import math
import os
import re
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from Self_World.Python.genesis_client.types import EPISODE_FLAG_META as _EPISODE_FLAG_META
from Self_World.Python.temporal_lobe.concepts import HolographicGraph
from Self_World.Python.temporal_lobe.concepts.holographic import DEFAULT_BUCKETS
from Self_World.Python.temporal_lobe.concepts.vq_codebook import VQCodebook

__all__ = ["SleepCompressor"]

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from Self_World.Python.temporal_lobe.concepts import ConceptNetwork, EmbeddingStore


# ─── Constants ──────────────────────────────────────────────────

# VQ codebook size. 2K prototypes is sufficient for 10-20K concepts.
DEFAULT_VQ_K = 2048

# VQ training iterations.
DEFAULT_VQ_ITERS = 25

# LTM episode salience threshold for retention. Episodes above this
# salience are kept verbatim; lower-salience episodes are replayed and
# deleted after their semantic content is extracted.
DEFAULT_SALIENCE_THRESHOLD = 0.6

# Maximum LTM episodes to keep verbatim. Even high-salience episodes
# beyond this count are compacted.
DEFAULT_MAX_LTM_EPISODES = 500

# Maximum concepts to extract associations from per episode. Episodes
# that mention many concepts would generate excessive associations
# (most of which are noise — distant concepts that co-occur in a long
# text). Capping this mirrors biological memory consolidation: only
# the most salient features are consolidated, not every detail.
DEFAULT_MAX_CONCEPTS_PER_EPISODE = 20

# Merge threshold for VQ: concepts with reconstructed L2 distance
# below this are considered merge candidates.
DEFAULT_MERGE_THRESHOLD = 0.02

# LTM source module for dream insights (the daemon's Dreaming
# module). Dream episodes are not compaction fodder: they are
# internal cognitive events that exist to be surfaced by recency —
# wake residues, ``/sleep`` status, and dream notifications all read
# ``get_recent_episodes(source_module=9)``, which sees only the
# active list. Compaction extracts nothing from their
# ``[dream-insight]`` bookkeeping text, and archiving keeps the
# payload on disk anyway, so sweeping them buys nothing and costs
# the entire visible dream record. They sit outside the
# retain/compact economy entirely.
_DREAM_MODULE = 9

# Recency grace — episodes younger than this are exempt from
# compaction. Systems consolidation takes days, not hours:
# hippocampal dependence decays over ~weeks in mammals, and a memory
# that has not had nights to replay has not earned its neocortical
# form. Two days guarantees at least one full sleep cycle between
# encoding and eligibility.
DEFAULT_RECENT_GRACE_MS = 2 * 24 * 3600 * 1000

# Per-sweep archive budget. Forgetting is gradual, not a nightly
# cliff: at most this many episodes leave the active index per pass,
# taken from the weakest (lowest-salience) end. The retention bound
# is reached over consecutive nights instead of in a single sweep.
DEFAULT_MAX_ARCHIVE_PER_SWEEP = 1000

# Per-sweep release budget for the archived tier. True deletion is
# the terminal act of forgetting — substrate death, in engram terms —
# so a pass that somehow goes wrong can take at most this many
# episodes before the next night's verdict. The backlog drains over
# consecutive sleeps, not in one sweep.
DEFAULT_MAX_DELETE_PER_SWEEP = 5000

# Near-duplicate merge: flat-block (TF-IDF + GloVe) text similarity at
# which two concept names are the same idea under different surface
# forms ("rust lang" / "rust language"). Deliberately far above the
# link band — below it a match is a neighbor, not a twin.
DEFAULT_DEDUP_SIMILARITY = 0.92

# Per-night merge budget. Dedup is consolidation, not a sweep: a
# bounded number of the closest twins merge per pass and the backlog
# drains over consecutive sleeps.
DEFAULT_MAX_MERGES_PER_SWEEP = 64


class SleepCompressor:
    """Algorithmic sleep compression pass.

    Runs during N3 sleep to compress the concept network, migrate
    bridge edges to the holographic graph, and compact LTM episodes.
    This keeps Genesis's memory bounded across indefinite operation.

    The compressor is stateful — it holds references to the VQ codebook
    and holographic graph that persist across sleep cycles.
    """

    def __init__(
        self,
        data_dir: str,
        vq_k: int = DEFAULT_VQ_K,
        vq_iters: int = DEFAULT_VQ_ITERS,
        salience_threshold: float = DEFAULT_SALIENCE_THRESHOLD,
        max_ltm_episodes: int = DEFAULT_MAX_LTM_EPISODES,
        max_concepts_per_episode: int = DEFAULT_MAX_CONCEPTS_PER_EPISODE,
        merge_threshold: float = DEFAULT_MERGE_THRESHOLD,
        recent_grace_ms: int = DEFAULT_RECENT_GRACE_MS,
        max_archive_per_sweep: int = DEFAULT_MAX_ARCHIVE_PER_SWEEP,
        max_delete_per_sweep: int = DEFAULT_MAX_DELETE_PER_SWEEP,
        dedup_similarity: float = DEFAULT_DEDUP_SIMILARITY,
        max_merges_per_sweep: int = DEFAULT_MAX_MERGES_PER_SWEEP,
    ) -> None:
        """Initialize the sleep compressor with persistent components.

        Loads (or creates) the VQ codebook and holographic graph from
        ``data_dir``, and prepares the concept matcher for episode
        scanning. All parameters have module-level defaults tuned for
        long-running operation.
        """
        self.data_dir = data_dir
        # Clamp the tuning knobs: a zero archive budget must mean
        # "defer everything" (the [-0:] slice would take the whole
        # list instead), negatives produce backwards slices, and an
        # absurd vq_iters would build a steps list too large to hold.
        self.vq_k = max(2, vq_k)
        self.vq_iters = max(1, min(vq_iters, 1000))
        self.salience_threshold = (
            salience_threshold
            if isinstance(salience_threshold, (int, float)) and math.isfinite(salience_threshold)
            else DEFAULT_SALIENCE_THRESHOLD
        )
        self.max_ltm_episodes = max(0, max_ltm_episodes)
        self.max_concepts_per_episode = max(0, max_concepts_per_episode)
        self.merge_threshold = (
            merge_threshold
            if isinstance(merge_threshold, (int, float)) and math.isfinite(merge_threshold)
            else DEFAULT_MERGE_THRESHOLD
        )
        self.recent_grace_ms = max(0, recent_grace_ms)
        self.max_archive_per_sweep = max(0, max_archive_per_sweep)
        self.max_delete_per_sweep = max(0, max_delete_per_sweep)
        self.dedup_similarity = (
            dedup_similarity
            if isinstance(dedup_similarity, (int, float)) and math.isfinite(dedup_similarity)
            else DEFAULT_DEDUP_SIMILARITY
        )
        self.max_merges_per_sweep = max(0, max_merges_per_sweep)

        # Persistent components
        self.vq_codebook = VQCodebook(k=vq_k)
        self.holographic_graph = HolographicGraph()

        # Paths
        self._vq_path = os.path.join(data_dir, "vq_codebook.npz")
        self._hgraph_path = os.path.join(data_dir, "holographic_graph.npz")

        # Load existing state if available
        self._load()

    # ─── Public API ─────────────────────────────────────────────

    def compress(
        self,
        network: ConceptNetwork,
        embeddings: EmbeddingStore | None = None,
        ltm_client: Any = None,
        consolidation_intensity: float = 0.5,
        release_fn: Callable[[object], bool] | None = None,
    ) -> dict[str, int | float | str]:
        """Run the full sleep compression pass in one call.

        The whole step list pumped end-to-end — kept for callers that
        genuinely want a monolithic pass (tests, maintenance). The
        sleep loop uses :meth:`compress_steps` instead so the work is
        spread across the stage.

        Args:
            network: The concept network to compress.
            embeddings: The embedding store (for VQ training). If None,
                VQ training is skipped.
            ltm_client: An LTM client for episode compaction. If None,
                LTM compaction is skipped. Expected to have methods
                ``search_episodes(limit, offset)`` and
                ``archive_episode(episode_id)``.
            consolidation_intensity: Retained for API compatibility;
                consolidation gating now lives in the sleep loop's
                chemistry, not in this pass.
            release_fn: The memory system's own verdict on whether an
                archived engram is still alive — ``True`` releases it
                to real deletion. ``None`` disables the prune step:
                the compressor archives but never forgets on its own.

        Returns:
            Dict with compression statistics.

        Atomicity: The edge list is snapshotted before any mutations
        and restored if a step fails — but that covers ``network.edges``
        only. Concept merges from the dedup phase, episodes already
        archived, and holographic bindings are *not* rolled back (each
        is individually durable or idempotent). This whole-pass form is
        for tests and maintenance; the sleep loop's per-step
        :meth:`compress_steps` path is the production route.
        """
        stats: dict[str, int | float | str] = {}
        t0 = time.time()

        edge_snapshot = [copy.copy(e) for e in network.edges]

        try:
            for _name, step in self.compress_steps(
                network, embeddings, ltm_client, release_fn=release_fn
            ):
                out = step()
                if isinstance(out, dict):
                    stats.update(out)
        except Exception as e:  # noqa: BLE001
            # Restore the edge snapshot — the explicit edge list is
            # unchanged. The holographic graph may have received some
            # additive associations (idempotent), dedup merges and
            # archived episodes are not rolled back — see the
            # docstring.
            network.replace_edges(edge_snapshot)
            logger.warning(
                "Sleep compression failed, network restored: %s",
                e,
            )
            stats["error"] = str(e)
            stats["elapsed_s"] = time.time() - t0
            return stats

        stats["elapsed_s"] = time.time() - t0
        logger.info("Sleep compression complete: %s", stats)
        return stats

    def compress_steps(
        self,
        network: ConceptNetwork,
        embeddings: EmbeddingStore | None = None,
        ltm_client: Any = None,
        release_fn: Callable[[object], bool] | None = None,
    ) -> list[tuple[str, Callable[[], dict[str, int | float]]]]:
        """The compression pass as discrete safe steps.

        She runs one step per sleep tick, so the pass is spread
        through the stage like real consolidation — thousands of
        ripples, not one dump. Each step is self-committing:

        - **quantize** — one k-means iteration per step via
          :meth:`VQCodebook.fit_steps`; the codebook converges across
          the stage instead of blocking in a single fit.
        - **holographize+save** — migrates bridge edges into the
          holographic graph and persists it in the same step, so a
          mid-queue exit never leaves migrated edges unsaved.
        - **compact_ltm** — archives episodes one at a time; each
          archived episode is already durable.
        - **prune_ltm** — releases archived engrams the memory system
          itself reports dead. Runs only when a ``release_fn`` is
          supplied: forgetting is her verdict, not the compressor's.
        - **forget_ltm** — the body's own sweep: releases episodes
          whose retrieval traces have decayed past the reach of any
          cue, then physically compacts the store so the bytes are
          actually reclaimed. Follows prune_ltm so a single
          compaction clears both verdicts' dead.
        - **save** — VQ codebook + holographic graph, plus the
          periodic holographic rebuild.

        Steps not yet run when the stage ends simply wait — nothing
        half-committed needs rolling back.
        """
        steps: list[tuple[str, Callable[[], dict[str, int | float]]]] = []

        if embeddings is not None:
            steps.extend(self._quantize_steps(embeddings))
            steps.append(
                ("dedup", lambda: self._phase_dedup(network, embeddings)),
            )

        def _holographize() -> dict[str, int | float]:
            stats = self._phase_holographize(network)
            # Save in the same step: migrated bridge edges are gone
            # from the explicit network the moment _phase_holographize
            # returns — persisting here keeps a mid-queue exit lossless.
            self._save()
            return stats

        steps.append(("holographize", _holographize))

        if ltm_client is not None:
            steps.append(("compact_ltm", lambda: self._phase_compact_ltm(network, ltm_client)))
            if release_fn is not None:
                steps.append(
                    (
                        "prune_ltm",
                        lambda: self._phase_prune_ltm(ltm_client, release_fn),
                    )
                )
                steps.append(
                    (
                        "forget_ltm",
                        lambda: self._phase_forget_ltm(ltm_client),
                    )
                )

        def _save_step() -> dict[str, int | float]:
            hg_stats = self._maybe_rebuild_holographic_graph(network)
            self._save()
            hg_stats["saved"] = 1
            return hg_stats

        steps.append(("save", _save_step))
        return steps

    def _quantize_steps(
        self,
        embeddings: EmbeddingStore,
    ) -> list[tuple[str, Callable[[], dict[str, int | float]]]]:
        """VQ training as one-Lloyd-iteration steps + a merge scan."""
        matrix, names = embeddings.get_concept_matrix()
        if matrix is None or len(names) == 0:
            return [("quantize", lambda: {"vq_trained": 0, "merge_candidates": 0})]

        gen = self.vq_codebook.fit_steps(matrix, names, iters=self.vq_iters, seed=42)
        holder: dict[str, object] = {"stats": None}

        def _pump() -> dict[str, int | float]:
            if holder["stats"] is not None:
                return {"vq_done": 1}
            try:
                return {"vq_iter": float(next(gen)["iter"])}
            except StopIteration as done:
                raw = dict(done.value or {})
                stats: dict[str, int | float] = {
                    "vq_trained": 1,
                    "vq_reconstruction_error": raw.get("final_error", 0.0),
                    "vq_relative_reconstruction_error": raw.get("relative_error", 0.0),
                    "vq_reconstruction_cosine": raw.get("cosine", 0.0),
                    "vq_residual_saturation": raw.get("saturation", 0.0),
                    "vq_compression_ratio": self.vq_codebook.compression_ratio(),
                }
                holder["stats"] = stats
                return stats

        steps: list[tuple[str, Callable[[], dict[str, int | float]]]] = [
            ("quantize", _pump) for _ in range(self.vq_iters)
        ]

        def _merge_count() -> dict[str, int | float]:
            # Ensure training finished even if convergence yielded
            # fewer steps than `iters` — pump any remainder.
            while holder["stats"] is None:
                _pump()
            n = self.vq_codebook.count_merge_candidates(threshold=self.merge_threshold)
            if n:
                examples = self.vq_codebook.find_merge_candidates(
                    threshold=self.merge_threshold, limit=3
                )
                logger.info(
                    "VQ found %d merge candidates (threshold=%.3f), e.g. %s",
                    n,
                    self.merge_threshold,
                    ", ".join(f"{a}~{b}" for a, b, _ in examples),
                )
            return {"merge_candidates": n}

        steps.append(("merge_candidates", _merge_count))
        return steps

    def _phase_dedup(
        self,
        network: ConceptNetwork,
        embeddings: EmbeddingStore,
    ) -> dict[str, int | float]:
        """Merge near-duplicate concepts — one idea learned under two
        surface forms.

        The VQ merge scan only counts cluster-mates (concepts sharing
        a prototype ≈ sharing a codebook cell — cousins, not twins),
        so merging there would collapse distinct concepts. Real
        duplicates separate at full resolution: ``find_similar_to_text``
        over the flat (TF-IDF + GloVe) block at a high threshold.
        Merges are bounded per night — consolidation is gradual, and a
        bad threshold can cost at most the sweep budget before the
        next night's verdict.
        """
        merged = 0
        scanned = 0
        seen: set[frozenset[str]] = set()
        for name in network.concept_ids:
            if merged >= self.max_merges_per_sweep:
                break
            scanned += 1
            try:
                similar = embeddings.find_similar_to_text(
                    name,
                    k=1,
                    threshold=self.dedup_similarity,
                    exclude=name,
                )
            except Exception:  # noqa: BLE001
                continue
            if not similar:
                continue
            twin = similar[0][0]
            if twin == name:
                continue
            pair = frozenset({name, twin})
            if pair in seen:
                continue
            seen.add(pair)
            survivor = self._pick_merge_survivor(network, name, twin)
            if survivor is None:
                continue
            winner, loser = survivor
            if network.merge_concepts(winner, loser):
                merged += 1
        return {"dedup_scanned": scanned, "dedup_merged": merged}

    @staticmethod
    def _pick_merge_survivor(
        network: ConceptNetwork,
        a: str,
        b: str,
    ) -> tuple[str, str] | None:
        """Choose which of a twin pair survives the merge.

        The concept with the richer neighborhood wins — its edges are
        the learned structure the merge exists to preserve. Confidence
        breaks ties, then the shorter surface form, which is usually
        the more canonical phrasing.
        """
        ca = network.get_concept(a)
        cb = network.get_concept(b)
        if ca is None or cb is None:
            return None
        ea = len(network.get_edges(a, "both"))
        eb = len(network.get_edges(b, "both"))
        if ea != eb:
            return (a, b) if ea > eb else (b, a)
        if ca.confidence != cb.confidence:
            return (a, b) if ca.confidence > cb.confidence else (b, a)
        return (a, b) if len(a.split()) <= len(b.split()) else (b, a)

    def _maybe_rebuild_holographic_graph(self, network: ConceptNetwork) -> dict[str, float]:
        """Periodically rebuild the holographic graph from its journal
        to clear accumulated additive-superposition noise.

        The holographic graph uses circular convolution binding, and
        repeated ``add`` calls accumulate interference — duplicates
        reinforce in memory and journal evictions leave ghost bindings.
        Rebuilding from the journal every ~10 compression passes
        re-encodes the clean, deduplicated association set and restores
        SNR. The journal is the rebuild source because holographic
        memory cannot enumerate its contents, and materialized bridge
        edges in ``network.edges`` are nearly always absent — the old
        scan rebuilt from an empty list every time, so the memory only
        ever grew. ``network`` is retained for signature compatibility.
        """
        stats: dict[str, float] = {}
        self._compress_cycle = getattr(self, "_compress_cycle", 0) + 1
        journal_size = self.holographic_graph.distinct_edges
        # Saturation trigger: raw writes beyond 2× the journal's own
        # size are duplicate/ghost bindings drowning its signal. Tying
        # this to journal_cap (49,152 → 98,304 writes) let a 7,312-edge
        # journal accumulate 58,048 writes, a 7.9× duplicate load.
        saturated = journal_size > 0 and self.holographic_graph.bindings_written > journal_size * 2
        if (
            self._compress_cycle % 10 == 0 or saturated
        ) and self.holographic_graph.bindings_written > 0:
            try:
                # Do NOT rebuild from an empty journal — the guard
                # checks the holographic graph's *pre-rebuild* edge
                # count, and a journalless legacy load would pass it
                # and then clear() would destroy the store.
                rebuilt = self.holographic_graph.rebuild_from_journal()
                if rebuilt == 0:
                    logger.debug(
                        "Skipping holographic rebuild at cycle %d: "
                        "journal is empty (pre-journal state or nothing "
                        "bound yet). Graph left intact.",
                        self._compress_cycle,
                    )
                    return stats
                stats["hg_rebuilt"] = 1.0
                stats["hg_distinct_edges"] = float(rebuilt)
                stats["hg_snr_estimate"] = self.holographic_graph.snr_estimate
                # Fidelity check — holographic recall is approximate;
                # measure whether a sample of journaled associations
                # survives the encode/unbind transform after rebuild.
                journal = getattr(self.holographic_graph, "_journal", None) or {}
                if journal:
                    sample = [(s, r, t, w) for (s, r, t), w in list(journal.items())[:200]]
                    fidelity = self.holographic_graph.association_fidelity(sample, top_k=10)
                    stats["hg_recall_at_k"] = fidelity.get("recall_at_k", 0.0)
                    stats["hg_mrr"] = fidelity.get("mean_reciprocal_rank", 0.0)
                logger.info(
                    "Rebuilt holographic graph from %d journaled edges (cycle %d, snr ~%.2f)",
                    rebuilt,
                    self._compress_cycle,
                    self.holographic_graph.snr_estimate,
                )
            except Exception as e:  # noqa: BLE001
                logger.debug(f"sleep.compression._maybe_rebuild_holographic_graph: {e!r}")
        return stats

    # ─── Phase 2: Holographize ──────────────────────────────────

    def _phase_holographize(
        self,
        network: ConceptNetwork,
    ) -> dict[str, int | float]:
        """Migrate bridge edges to holographic graph."""
        from Self_World.Python.temporal_lobe.concepts import _BRIDGE_ORIGINS

        bridge_edges: list[tuple[str, str, str, float]] = []
        kept_edges: list = []

        for edge in network.edges:
            if edge.origin in _BRIDGE_ORIGINS:
                rel = edge.relation.value if hasattr(edge.relation, "value") else str(edge.relation)
                bridge_edges.append(
                    (
                        edge.source,
                        rel,
                        edge.target,
                        edge.weight,
                    )
                )
            else:
                kept_edges.append(edge)

        # Add bridge edges to holographic graph
        self.holographic_graph.add_edges(bridge_edges)

        # Remove bridge edges from the explicit graph
        network.replace_edges(kept_edges)

        logger.info(
            "Holographize: migrated %d bridge edges, %d explicit edges remain",
            len(bridge_edges),
            len(kept_edges),
        )

        return {
            "bridges_migrated": len(bridge_edges),
            "explicit_edges_remaining": len(kept_edges),
            "holographic_edges": self.holographic_graph.edge_count,
            "holographic_bindings": self.holographic_graph.bindings_written,
        }

    # ─── Phase 3: Compact LTM ───────────────────────────────────

    @staticmethod
    def _build_concept_matcher(network: ConceptNetwork) -> Callable[[str], list[str]]:
        """Build a compiled regex that finds concept IDs in text.

        Returns a callable ``pattern(text) -> list[str]`` that finds
        all concept IDs mentioned in the given text. This replaces the
        old O(N) per-episode loop with a single O(T) regex scan.

        Concept IDs use underscores as word separators. We match both
        the underscore form and the space-separated form, with word
        boundaries to avoid false positives (e.g. "cat" matching
        "category"). Short concept IDs (≤2 chars) are skipped to
        avoid noise.
        """
        # Build alternation of escaped concept name patterns.
        # Sort by length descending so longer names match first
        # (e.g. "long_term_memory" before "long").
        names: list[str] = []
        for cid in network.concept_ids:
            if len(cid) <= 2:
                continue
            names.append(cid)
        names.sort(key=len, reverse=True)

        if not names:
            # No concepts to match — return a no-op matcher
            def _no_match(text: str) -> list[str]:
                """Return no matches when the network has no concepts."""
                return []

            return _no_match

        # Build a regex alternation. For each concept ID, match either
        # the underscore form or the space-separated form, with word
        # boundaries. We use a single alternation pattern for
        # efficiency — the regex engine compiles it into a trie.
        alternatives: list[str] = []
        for cid in names:
            escaped = re.escape(cid)
            space_form = re.escape(cid.replace("_", " "))
            alternatives.append(escaped)
            if space_form != escaped:
                alternatives.append(space_form)

        # Use word boundaries. For multi-word forms, \b applies at
        # the start and end of the full alternative.
        pattern_str = r"\b(?:" + "|".join(alternatives) + r")\b"
        try:
            compiled = re.compile(pattern_str, re.IGNORECASE)
        except re.error:
            # If the pattern is too complex or has an error, fall
            # back to a simple per-episode scan. This should never
            # happen with re.escape'd inputs, but we guard anyway.
            logger.warning("Concept matcher regex failed, using fallback")
            lower_names = [(cid, cid.replace("_", " ").lower()) for cid in names]

            def _fallback_match(text: str) -> list[str]:
                """Match concepts via substring scan when regex compilation fails."""
                text_lower = text.lower()
                return [cid for cid, lower_name in lower_names if lower_name in text_lower]

            return _fallback_match

        def _regex_match(text: str) -> list[str]:
            """Match concepts in text using the compiled regex, preserving order.

            Finds all matches and maps them back to concept IDs. The
            regex matches either the underscore form or the space form
            — results are normalized back to the underscore form.
            """
            seen: list[str] = []
            seen_set: set[str] = set()
            for m in compiled.finditer(text):
                matched = m.group()
                # Normalize: space form → underscore form
                cid = matched.lower().replace(" ", "_")
                if network.has_concept(cid) and cid not in seen_set:
                    seen_set.add(cid)
                    seen.append(cid)
            return seen

        return _regex_match

    def _phase_compact_ltm(
        self,
        network: ConceptNetwork,
        ltm_client: Any,
    ) -> dict[str, int | float]:
        """Replay and compact LTM episodes.

        For each episode below the salience threshold:
        1. Extract concepts mentioned in the episode text
        2. Create associations between co-occurring concepts
        3. Bind the associations into the holographic graph
        4. Delete the raw episode

        High-salience episodes are retained verbatim (up to max_ltm_episodes).

        Dream-insight episodes (``_DREAM_MODULE``) are neither retained
        nor compacted — they bypass this phase untouched. See the
        constant for why.

        Paginates through all LTM episodes — the daemon caps each page
        at 1000 regardless of the requested limit, so we page through
        with increasing offsets until a page comes back short. Without
        pagination, only the first 1000 episodes would ever be compacted
        and the LTM would grow unboundedly past that point.
        """
        stats: dict[str, int | float] = {
            "ltm_replayed": 0,
            "ltm_archived": 0,
            "ltm_archive_failed": 0,
            "ltm_retained": 0,
            "ltm_associations_extracted": 0,
            "ltm_total_seen": 0,
            "ltm_dreams_preserved": 0,
            "ltm_recent_protected": 0,
            "ltm_deferred": 0,
        }

        # A dead control channel cannot archive. search_episodes rides
        # the read channel and may still succeed, so without this check
        # the pass commits extracted associations while every archive
        # call raises ConnectionError — a half-committed sweep reported
        # as success. Skip cleanly instead; the next pass retries.
        if not getattr(ltm_client, "is_connected", True):
            logger.warning("LTM compaction skipped: client not connected")
            stats["ltm_skipped"] = 1
            return stats

        # Paginate through all LTM episodes. The daemon caps each page
        # at 1000 (ipc.rs: limit.min(1000)), so we must issue repeated
        # calls with increasing offsets. We fetch all pages before
        # processing because the retain/compact decision depends on
        # global salience ranking — a low-salience episode on page 1
        # might rank higher than one on page 5.
        episodes = self._paginate_ltm_episodes(ltm_client)

        if not episodes:
            return stats

        stats["ltm_total_seen"] = len(episodes)

        # Dream insights are preserved, not compacted — see
        # _DREAM_MODULE. Excluded before salience ranking so they
        # neither consume retention slots nor reach the archive step.
        episodes = [e for e in episodes if getattr(e, "source_module", None) != _DREAM_MODULE]
        stats["ltm_dreams_preserved"] = stats["ltm_total_seen"] - len(episodes)

        compactable, part_stats = self._partition_ltm_episodes(episodes)
        stats.update(part_stats)

        associations_extracted = self._compact_episodes(compactable, network, ltm_client, stats)
        stats["ltm_associations_extracted"] = associations_extracted

        logger.info(
            "LTM compaction: seen %d, replayed %d, archived %d, "
            "archive_failed %d, retained %d, dreams preserved %d, "
            "recent protected %d, deferred %d, "
            "extracted %d associations",
            stats["ltm_total_seen"],
            stats["ltm_replayed"],
            stats["ltm_archived"],
            stats["ltm_archive_failed"],
            stats["ltm_retained"],
            stats["ltm_dreams_preserved"],
            stats["ltm_recent_protected"],
            stats["ltm_deferred"],
            associations_extracted,
        )

        return stats

    def _partition_ltm_episodes(self, episodes: list) -> tuple[list, dict[str, int]]:
        """Split episodes into the retain set and this sweep's
        compaction candidates.

        Returns ``(compactable, stats)`` — the episodes to compact
        this pass, plus the ``ltm_retained`` /
        ``ltm_recent_protected`` / ``ltm_deferred`` counters.
        """
        stats = {"ltm_retained": 0, "ltm_recent_protected": 0, "ltm_deferred": 0}

        # Sort by salience descending. Coerce through a helper: a
        # None/NaN salience would make sorted() raise (None vs float)
        # or scramble the ranking, and the same value feeds the
        # association weight downstream.
        episodes_sorted = sorted(
            episodes,
            key=lambda e: self._episode_salience(e),
            reverse=True,
        )

        # Retain high-salience episodes verbatim, capped at
        # max_ltm_episodes. Retention is salience-based, not
        # rank-based: episodes below the threshold are compacted
        # even when they'd rank inside the cap, and episodes at or
        # above the threshold are compacted when they fall beyond it.
        retained = [
            e for e in episodes_sorted if self._episode_salience(e) >= self.salience_threshold
        ][: self.max_ltm_episodes]
        stats["ltm_retained"] = len(retained)
        retained_ids = {id(e) for e in retained}

        # Compact everything not retained — low-salience episodes and
        # high-salience overflow alike.
        to_compact = [e for e in episodes_sorted if id(e) not in retained_ids]

        # Recency grace: a memory too young to have consolidated is
        # not compaction fodder. Episodes with no timestamp are treated
        # as old (grace protects what is provably recent, nothing else);
        # unparseable timestamps read as infinitely old — same policy.
        now_ms = int(time.time() * 1000)
        compactable = [
            e for e in to_compact if self._episode_age_ms(e, now_ms) >= self.recent_grace_ms
        ]
        stats["ltm_recent_protected"] = len(to_compact) - len(compactable)

        # Per-sweep budget: retirements come off the weakest (lowest-
        # salience) end of the sorted list; the rest defer to the next
        # pass. Bounded growth, gradual forgetting. A zero budget must
        # defer everything — `compactable[-0:]` would return the whole
        # list, not none.
        return self._apply_archive_budget(compactable, stats)

    @staticmethod
    def _episode_salience(episode: object) -> float:
        """Episode salience as a finite float in [0, 1]."""
        try:
            value = float(getattr(episode, "salience", 0.0) or 0.0)
        except (TypeError, ValueError):
            return 0.0
        if not math.isfinite(value):
            return 0.0
        return min(1.0, max(0.0, value))

    @staticmethod
    def _episode_age_ms(episode: object, now_ms: int) -> float:
        """Episode age in ms; missing/unparseable timestamps read as
        infinitely old (grace protects only provably recent episodes)."""
        try:
            ts = float(getattr(episode, "timestamp", 0) or 0)
        except (TypeError, ValueError):
            return float("inf")
        if not math.isfinite(ts):
            return float("inf")
        return now_ms - ts

    def _apply_archive_budget(
        self,
        compactable: list,
        stats: dict[str, int],
    ) -> tuple[list, dict[str, int]]:
        """Take this sweep's archive budget off the weakest end."""
        if self.max_archive_per_sweep == 0:
            stats["ltm_deferred"] = len(compactable)
            return [], stats
        if len(compactable) > self.max_archive_per_sweep:
            stats["ltm_deferred"] = len(compactable) - self.max_archive_per_sweep
            compactable = compactable[-self.max_archive_per_sweep :]
        return compactable, stats

    def _compact_episodes(
        self,
        to_compact: list,
        network: ConceptNetwork,
        ltm_client: Any,
        stats: dict[str, int | float],
    ) -> int:
        """Replay each non-retained episode and return the number of
        associations extracted into the concept network."""
        # Build a compiled regex for concept matching once, rather
        # than iterating every concept for every episode. The old
        # approach was O(N×M) — 7.5M substring searches for 15K
        # concepts × 500 episodes. A compiled regex alternation scans
        # the text in a single pass per episode, making it O(M×T)
        # where T is the average text length.
        #
        # Concept IDs use underscores as word separators (e.g.
        # "long_term_memory"). We match the underscore form and the
        # space-separated form, with word boundaries to avoid
        # false positives (e.g. "cat" matching "category").
        concept_pattern = self._build_concept_matcher(network)

        associations_extracted = 0
        for episode in to_compact:
            associations_extracted += self._compact_episode(
                episode,
                concept_pattern,
                ltm_client,
                stats,
            )
        return associations_extracted

    def _paginate_ltm_episodes(
        self,
        ltm_client: Any,
    ) -> list:
        """Fetch all LTM episodes via pagination.

        The daemon caps each page at 1000 (ipc.rs: limit.min(1000)),
        so we must issue repeated calls with increasing offsets.
        Returns all episodes fetched, or an empty list on failure.
        """
        PAGE_SIZE = 1000
        # Hard page cap. If the daemon ever ignores `offset` and keeps
        # returning a full first page, `len(page) == PAGE_SIZE` stays
        # true forever — an unbounded fetch loop inside the sleep
        # stage. 1000 pages is ~1M episodes, far past any real store.
        MAX_PAGES = 1000
        episodes: list = []
        offset = 0
        try:
            for _page in range(MAX_PAGES):
                page = ltm_client.search_episodes(
                    limit=PAGE_SIZE,
                    offset=offset,
                )
                if not page:
                    break
                episodes.extend(page)
                if len(page) < PAGE_SIZE:
                    break  # partial page → end of active set
                offset += PAGE_SIZE
            else:
                logger.warning(
                    "LTM pagination hit %d-page cap; store may be "
                    "larger than expected or offset is being ignored",
                    MAX_PAGES,
                )
        except AttributeError as e:
            logger.warning("LTM compaction skipped: %s", e)
            return []
        except OSError as e:
            if not episodes:
                logger.warning("LTM compaction skipped: %s", e)
                return []
            logger.warning(
                "LTM compaction partial: fetched %d episodes before %s",
                len(episodes),
                e,
            )
        return episodes

    def _compact_episode(
        self,
        episode,
        concept_pattern,
        ltm_client: Any,
        stats: dict[str, int | float],
    ) -> int:
        """Extract associations from one episode and archive it.

        Every episode handed here is compacted — the retention
        decision is made by the caller (top salient episodes within
        the cap are kept verbatim and never reach this method).
        High-salience episodes beyond the cap are still compacted:
        their associations carry proportionally more weight via the
        ``salience * 0.5`` scaling.

        Returns the number of associations extracted.
        """
        salience = self._episode_salience(episode)
        text = getattr(episode, "text", "")
        if not isinstance(text, str) or not text:
            return 0

        mentioned = concept_pattern(text)
        if len(mentioned) > self.max_concepts_per_episode:
            mentioned = mentioned[: self.max_concepts_per_episode]

        associations = 0
        for i in range(len(mentioned)):
            for j in range(i + 1, min(i + 5, len(mentioned))):
                a, b = mentioned[i], mentioned[j]
                if a != b:
                    weight = salience * 0.5
                    self.holographic_graph.add(a, "related_to", b, weight)
                    associations += 1

        try:
            episode_id = getattr(episode, "episode_id", None)
            if episode_id is not None and ltm_client.archive_episode(episode_id):
                stats["ltm_archived"] += 1
        except AttributeError as e:
            logger.debug(f"sleep.compression._compact_episode: {e!r}")
        except OSError as e:
            stats["ltm_archive_failed"] += 1
            logger.debug(f"sleep.compression._compact_episode: {e!r}")
        except Exception as e:  # noqa: BLE001 - one bad episode must not
            # abort the sweep: an unhandled error here used to kill
            # compaction for every remaining episode in the pass.
            stats["ltm_archive_failed"] += 1
            logger.debug(f"sleep.compression._compact_episode: {e!r}")

        stats["ltm_replayed"] += 1
        return associations

    def _phase_prune_ltm(
        self,
        ltm_client: Any,
        release_fn: Callable[[object], bool],
    ) -> dict[str, int | float]:
        """Release archived engrams the memory system reports dead.

        The terminal tier of forgetting: active → archived → deleted.
        Enumerates the cold store as metadata (id, timestamp, salience,
        flags, source, emotional tag — the release verdict needs the
        bookkeeping, never the payload), asks her own retention model
        for a verdict on each entry, and deletes the dead ones —
        oldest first, bounded per sweep.

        Two eligibility floors are the compressor's own, not the
        model's:

        - **Meta-memories are never release candidates.** They are
          the extracted semantic residue — the cortical copy whose
          existence is what makes the hippocampal verbatim redundant.
          Deleting them would erase the gist that justifies the
          forgetting.
        - **Dreams are never release candidates.** They sit outside
          the retain/compact economy entirely (``_DREAM_MODULE``);
          archiving one was already a policy violation, and deleting
          it compounds the mistake instead of fixing it.
        """
        stats: dict[str, int | float] = {
            "ltm_archived_seen": 0,
            "ltm_meta_skipped": 0,
            "ltm_dreams_skipped": 0,
            "ltm_pruned": 0,
            "ltm_prune_failed": 0,
            "ltm_release_deferred": 0,
        }

        if not getattr(ltm_client, "is_connected", True):
            logger.warning("LTM prune skipped: client not connected")
            stats["ltm_prune_skipped"] = 1
            return stats

        search_archived = getattr(ltm_client, "search_archived", None)
        delete_episode = getattr(ltm_client, "delete_episode", None)
        if search_archived is None or delete_episode is None:
            logger.warning("LTM prune skipped: client lacks archived-tier ops")
            stats["ltm_prune_skipped"] = 1
            return stats

        try:
            entries = search_archived(limit=0xFFFFFFFF)
        except OSError as e:
            logger.warning("LTM prune skipped: %s", e)
            stats["ltm_prune_skipped"] = 1
            return stats

        stats["ltm_archived_seen"] = len(entries)

        candidates = []
        for entry in entries:
            # Off-tier or tombstoned entries are not release candidates.
            if not getattr(entry, "is_archived", True):
                continue
            if getattr(entry, "is_deleted", False):
                continue
            is_meta = getattr(entry, "is_meta", None)
            if is_meta is None:
                is_meta = bool(getattr(entry, "flags", 0) & _EPISODE_FLAG_META)
            if is_meta:
                stats["ltm_meta_skipped"] += 1
                continue
            if getattr(entry, "source_module", None) == _DREAM_MODULE:
                stats["ltm_dreams_skipped"] += 1
                continue
            try:
                if release_fn(entry):
                    candidates.append(entry.episode_id)
            except Exception as e:  # noqa: BLE001 - one bad verdict
                # must not abort the sweep: an unexpected error in the
                # retention model would otherwise cost every remaining
                # candidate its release check this pass.
                logger.debug(f"sleep.compression._phase_prune_ltm: {e!r}")

        if len(candidates) > self.max_delete_per_sweep:
            stats["ltm_release_deferred"] = len(candidates) - self.max_delete_per_sweep
            # Entries arrive oldest-first; the budget takes the
            # longest-dead end of the list.
            candidates = candidates[: self.max_delete_per_sweep]

        for episode_id in candidates:
            try:
                if delete_episode(episode_id):
                    stats["ltm_pruned"] += 1
                else:
                    stats["ltm_prune_failed"] += 1
            except Exception as e:  # noqa: BLE001 - same rule as
                # _compact_episode: one bad delete must not strand
                # every candidate queued behind it.
                stats["ltm_prune_failed"] += 1
                logger.debug(f"sleep.compression._phase_prune_ltm: {e!r}")

        logger.info(
            "LTM prune: seen %d archived, pruned %d, failed %d, "
            "meta skipped %d, dreams skipped %d, deferred %d",
            stats["ltm_archived_seen"],
            stats["ltm_pruned"],
            stats["ltm_prune_failed"],
            stats["ltm_meta_skipped"],
            stats["ltm_dreams_skipped"],
            stats["ltm_release_deferred"],
        )
        return stats

    def _phase_forget_ltm(
        self,
        ltm_client: Any,
    ) -> dict[str, int | float]:
        """The body's sweep — physical forgetting and the disk reclaim.

        Where prune_ltm executes the mind's own retention verdict on
        the archived tier, this asks the body to do the parallel work:
        release every episode whose retrieval trace has decayed past
        the reach of any cue (the power-law model in the daemon's
        store), then physically compact the LTM files so the space is
        actually freed. One compaction clears both verdicts' dead —
        the mind's soft deletes and the body's faded — because the
        rewrite drops every deleted-flagged row regardless of which
        model tagged it.

        Runs directly after prune_ltm within the same release gate:
        when no ``release_fn`` was supplied the whole terminal tier is
        off, body and mind alike.
        """
        stats: dict[str, int | float] = {
            "ltm_forgotten": 0,
            "ltm_bytes_reclaimed": 0,
        }

        if not getattr(ltm_client, "is_connected", True):
            logger.warning("LTM forget skipped: client not connected")
            stats["ltm_forget_skipped"] = 1
            return stats

        forget_faded = getattr(ltm_client, "forget_faded", None)
        if forget_faded is None:
            logger.warning("LTM forget skipped: client lacks the sweep op")
            stats["ltm_forget_skipped"] = 1
            return stats

        try:
            report = forget_faded(dry_run=False)
        except OSError as e:
            logger.warning("LTM forget failed: %s", e)
            stats["ltm_forget_failed"] = 1
            return stats

        stats["ltm_forgotten"] = getattr(report, "episodes", 0)
        stats["ltm_bytes_reclaimed"] = getattr(report, "bytes", 0)

        logger.info(
            "LTM forget: %d episodes released, %d bytes reclaimed",
            stats["ltm_forgotten"],
            stats["ltm_bytes_reclaimed"],
        )
        return stats

    # ─── Persistence ────────────────────────────────────────────

    def _save(self) -> None:
        """Save VQ codebook and holographic graph to disk."""
        try:
            if self.vq_codebook.is_trained:
                self.vq_codebook.save(self._vq_path)
            self.holographic_graph.save(self._hgraph_path)
        except OSError as e:
            logger.warning("Failed to save sleep compression state: %s", e)

    def _load(self) -> None:
        """Load VQ codebook and holographic graph from disk."""
        vq_loaded = self.vq_codebook.load(self._vq_path)
        hg_loaded = self.holographic_graph.load(self._hgraph_path)
        if vq_loaded:
            s = self.vq_codebook.stats()
            logger.info(
                "Loaded VQ codebook: %d concepts in %d prototypes (%.1fx, %d-dim), "
                "%.1f%% signal preserved (cosine %.3f, MSE %.1e, %.1f%% residual saturation)",
                int(s["n_concepts"]),
                int(s["k"]),
                s["compression_ratio"],
                int(s["dim"]),
                s["reconstruction_quality"] * 100.0,
                s["reconstruction_cosine"],
                s["reconstruction_error"],
                s["residual_saturation_fraction"] * 100.0,
            )
        if hg_loaded:
            # A file saved under an older bucket count keeps that count
            # on load. Re-encode it under the current default so hub
            # concepts stop colliding with their bucket-mates. The
            # journal is the clean source, so this also clears any
            # duplicate bindings the file accumulated.
            if self.holographic_graph.distinct_edges and (
                self.holographic_graph.n_buckets != DEFAULT_BUCKETS
            ):
                old_buckets = self.holographic_graph.n_buckets
                self.holographic_graph.n_buckets = DEFAULT_BUCKETS
                rebuilt = self.holographic_graph.rebuild_from_journal()
                logger.info(
                    "Migrated holographic graph from %d to %d buckets; rebuilt %d journaled edges",
                    old_buckets,
                    DEFAULT_BUCKETS,
                    rebuilt,
                )
            logger.info("Loaded holographic graph: %s", self.holographic_graph.stats())
