"""Concept archive — long-term spill/recall to cold storage."""

from __future__ import annotations

import logging
import sqlite3
from typing import TYPE_CHECKING, Any

from .classify import _column_of
from .edge_log import is_derivable_edge
from .types import Concept, ConceptCategory, ConceptModality, Edge, RelationType

logger = logging.getLogger(__name__)


def _note_archive_error(site: str, e: BaseException) -> None:
    """Report an archive fault, deferring the transient degrades.

    "database is locked" (WAL writer contention) and "Cannot operate
    on a closed database" (connection closed during shutdown while a
    reader was mid-flight) are temporary-unavailability states, not
    faults — the operation can simply happen later. Everything else
    still counts.
    """
    if isinstance(e, sqlite3.Error) and ("locked" in str(e) or "closed" in str(e)):
        logger.debug("archive temporarily unavailable at %s — deferred", site)
        return
    logger.debug(f"{site}: {e!r}")


class ArchivalMixin:
    """Mixin for :class:`ConceptNetwork` — see module docstring."""

    if TYPE_CHECKING:
        # Attributes and cross-mixin methods are provided by the
        # composed class (see the package's core module). The edge
        # containers are declared here because this mixin reassigns
        # them (``self._edges = [e for e in self._edges …]``) — without
        # a declared type mypy cannot infer the self-referential
        # comprehension.
        _edges: list[Edge]
        _edge_index: dict[str, list[Edge]]
        _reverse_index: dict[str, list[Edge]]
        _edge_key_index: dict[tuple[str, str, RelationType], Edge]

        def __getattr__(self, name: str) -> Any: ...

    def attach_archive(self, archive: Any) -> None:
        """Attach a long-term memory archive to this network.

        Once attached, dormant concepts are spilled to the archive
        instead of being pruned. Spilled concepts can be recalled
        transparently via ``_resolve`` / ``get_concept``.

        Args:
            archive: A ``ConceptArchive`` instance.
        """
        self._archive = archive

    def purge_archived_concepts(self, concept_ids: list[str]) -> int:
        """Permanently remove selected concepts from long-term archive."""
        if self._archive is None or not concept_ids:
            return 0
        try:
            return self._archive.remove_concepts_batch(concept_ids)
        except (sqlite3.Error, RuntimeError) as e:
            logger.debug("archive concept purge failed: %s", e)
            return 0

    def has_concept_anywhere(self, cid: str) -> bool:
        """Check if a concept ID exists in working memory OR the archive.

        Unlike :meth:`has_concept` (which only checks working memory),
        this also checks the long-term archive — but WITHOUT recalling
        the concept. Use this when you need to know if a concept is
        known anywhere in the system without the side effect of
        pulling it back into working memory.
        """
        if cid in self._concepts:
            return True
        if self._archive is None:
            return False
        try:
            return self._archive.has_concept(cid)
        except (sqlite3.Error, RuntimeError) as e:
            _note_archive_error(
                "temporal_lobe.concepts.archival.has_concept_anywhere",
                e,
            )
            return False

    @property
    def all_concept_ids(self) -> list[str]:
        """All concept IDs across working memory AND the archive.

        Unlike :attr:`concept_ids` (working memory only), this
        includes dormant concepts spilled to the long-term archive.
        Useful for diagnostics, deduplication checks, and any code
        that needs the complete set of known concepts.
        """
        # Snapshotted first: the learner adds to `_concepts`
        # concurrently, and iterating it live raises "dictionary
        # changed size during iteration". `set(d.keys())` iterates the
        # live view just the same, so the list() is load-bearing.
        working = list(self._concepts.keys())
        ids = set(working)
        if self._archive is not None:
            try:
                ids.update(self._archive.get_all_ids())
            except (sqlite3.Error, RuntimeError) as e:
                _note_archive_error(
                    "temporal_lobe.concepts.archival.all_concept_ids",
                    e,
                )
        return list(ids)

    def restore_archive_to_working_memory(self) -> int:
        """Recall ALL archived concepts back into working memory.

        Migrates every concept from the long-term archive back into
        the in-memory network. This is the inverse of
        :meth:`spill_dormant` — it loads the entire archive into RAM.

        Use this when you need the full concept network in working
        memory (e.g., before a bulk analysis pass, or to reset the
        working/archive split). After this call, the archive will be
        empty and all concepts will be in working memory.

        Returns:
            The number of concepts recalled from the archive.
        """
        if self._archive is None:
            return 0
        try:
            all_concepts = self._archive.get_all_concepts()
        except (sqlite3.Error, RuntimeError) as e:
            logger.warning(f"archive restore failed: {e}")
            return 0
        if not all_concepts:
            return 0
        recalled = 0
        for concept_id, concept_data in all_concepts:
            # Skip concepts already in working memory (e.g. recalled
            # by a concurrent thread between get_all_concepts and here).
            if concept_id in self._concepts:
                continue
            concept = self._dict_to_concept(concept_data)
            self._concepts[concept.id] = concept
            self._add_alias(concept.id, concept.id)
            for alias in concept.aliases:
                self._add_alias(alias, concept.id)
            for col in concept.columns or {_column_of(concept.origin, concept.id)}:
                self._column_index.setdefault(col, set()).add(concept.id)
            # Recall archived edges for this concept.
            try:
                archived_edges = self._archive.recall_edges(concept.id)
            except (sqlite3.Error, RuntimeError) as e:
                _note_archive_error(
                    "temporal_lobe.concepts.archival.restore_archive_to_working_memory",
                    e,
                )
                archived_edges = []
            for e_data in archived_edges:
                try:
                    relation = RelationType(e_data["relation"])
                except ValueError:
                    continue
                key = (e_data["source"], e_data["target"], relation)
                if key in self._edge_key_index:
                    continue
                # A live edge log never materializes derivable edges —
                # they are recomputed by the similarity provider.
                if self._edge_log is not None and is_derivable_edge(relation, e_data["origin"]):
                    continue
                edge = Edge(
                    source=e_data["source"],
                    target=e_data["target"],
                    relation=relation,
                    weight=e_data["weight"],
                    created_at=e_data["created_at"],
                    origin=e_data["origin"],
                )
                self._edges.append(edge)
                self._edge_index.setdefault(edge.source, []).append(edge)
                self._reverse_index.setdefault(edge.target, []).append(edge)
                self._edge_key_index[key] = edge
                if self._edge_log is not None:
                    self._edge_log.assert_edge(
                        edge.source,
                        edge.target,
                        edge.relation,
                        edge.weight,
                        edge.origin,
                        edge.created_at,
                    )
            # Remove from the archive (concept + aliases).
            try:
                self._archive.recall_concept(concept_id)
            except (sqlite3.Error, RuntimeError) as e:
                _note_archive_error(
                    "temporal_lobe.concepts.archival.restore_archive_to_working_memory",
                    e,
                )
            recalled += 1
        # Invalidate caches
        self._concept_ids_cache: list[str] | None = None
        self._world_concept_ids_cache: list[str] | None = None
        self._quality_concept_ids_cache: list[str] | None = None
        self._search_index: dict[str, set[str]] | None = None
        if recalled > 0:
            logger.info(
                "Restored %d concepts from archive to working memory (working: %d, archive: %d)",
                recalled,
                len(self._concepts),
                self.archive_size,
            )
        return recalled

    def dedupe_archive(self) -> int:
        """Drop archive rows for concepts present in working memory.

        The archive's invariant is "dormant concepts live here instead
        of working memory." That invariant breaks when a save file
        written before a spill (autosave cadence, or a SIGKILL between
        spill and save) is restored: the concept re-enters working
        memory via the scratch-network transplant, which bypasses
        ``add_concept``'s archive check, and the stale archive row is
        never cleaned because every lookup finds the hot concept first.

        Call after state restore. Working memory always wins — the
        archived copy is by definition older. Returns the number of
        stale rows removed.
        """
        if self._archive is None:
            return 0
        try:
            archived_ids = self._archive.get_all_ids()
            dupes = [cid for cid in archived_ids if cid in self._concepts]
            if not dupes:
                return 0
            removed = self._archive.remove_concepts_batch(dupes)
        except (sqlite3.Error, RuntimeError) as e:
            _note_archive_error(
                "temporal_lobe.concepts.archival.dedupe_archive",
                e,
            )
            return 0
        if removed > 0:
            logger.info(
                "Deduped %d stale archive rows duplicated in working memory (archive: %d)",
                removed,
                self.archive_size,
            )
        return removed

    def _archive_spilled_edges(self, to_spill: set[str]) -> bool:
        """Archive edges involving spilled concepts.

        Edges stay in working memory too (for fast traversal), but the
        archive copy survives if the working-memory edge is later pruned.
        """
        spilled: list[Edge] = []
        edge_dicts: list[dict[str, Any]] = []
        for edge in self._edges:
            # A live edge log never stores derivable edges anywhere —
            # not in the archive either; the similarity provider
            # recomputes them on demand.
            if self._edge_log is not None and is_derivable_edge(edge.relation, edge.origin):
                continue
            if edge.source in to_spill or edge.target in to_spill:
                spilled.append(edge)
                edge_dicts.append(
                    {
                        "source": edge.source,
                        "target": edge.target,
                        "relation": edge.relation.value,
                        "weight": edge.weight,
                        "created_at": edge.created_at,
                        "origin": edge.origin,
                    }
                )
        if edge_dicts:
            try:
                self._archive.archive_edges_batch(edge_dicts)
            except (sqlite3.Error, RuntimeError) as e:
                _note_archive_error(
                    "temporal_lobe.concepts.archival._archive_spilled_edges",
                    e,
                )
                return False
            # Retract from the canonical log. The archive now holds a
            # durable copy, and `persistence._restore_edges` drops
            # edges whose concept is absent, so the JSON and the log
            # have to agree or the divergence is permanent and
            # self-reinforcing: the log would still assert the edges,
            # `replace_contents` would let the log fold overwrite the
            # pruned fold, and the next `sync_edge_log` snapshot would
            # re-promote them to canonical — anchoring them to
            # concepts that no longer exist. `remove_edge` cannot do
            # this for us because it resolves both endpoints by name and
            # the concept has already been popped.
            #
            # `retract_edge` takes a RelationType, not the serialized
            # string the archive row stores; passing the string raises
            # AttributeError on `relation.value`, which escapes the
            # narrow handler below and aborts the whole spill *after*
            # the concepts were committed — leaving working memory
            # untrimmed and every later attempt to repeat the crash.
            if self._edge_log is not None:
                for edge in spilled:
                    try:
                        self._edge_log.retract_edge(
                            edge.source,
                            edge.target,
                            edge.relation,
                        )
                    except (OSError, ValueError) as e:
                        logger.warning(
                            f"edge log retraction during spill failed for "
                            f"{edge.source}->{edge.target}: {e}"
                        )
        return True

    def _remove_spilled_from_working_memory(self, to_spill: set[str]) -> None:
        """Remove spilled concepts from working memory (concepts + aliases)."""
        for cid in to_spill:
            self._concepts.pop(cid, None)
            # Remove this concept's aliases from the alias map
            keys_to_clean: list[str] = []
            for k, cids in list(self._alias_map.items()):
                if cid in cids:
                    cids.remove(cid)
                    if not cids:
                        keys_to_clean.append(k)
            for k in keys_to_clean:
                self._alias_map.pop(k, None)
            # Remove from column index. Snapshotted: a concurrent
            # add_concept may add a column key.
            for col_cids in list(self._column_index.values()):
                col_cids.discard(cid)

        # Invalidate caches
        self._concept_ids_cache = None
        self._world_concept_ids_cache = None
        self._quality_concept_ids_cache = None
        self._search_index = None

    def spill_dormant(
        self,
        activation_threshold: float = 0.01,
        protected_origins: frozenset[str] | None = None,
        max_in_memory: int = 15000,
    ) -> int:
        """Spill dormant concepts from working memory to the long-term archive.

        A concept is spillable if ALL of:
        - activation < ``activation_threshold`` (dormant — not recently used)
        - origin not in ``protected_origins`` (structural seeds are kept)
        - review_count == 0 (never reviewed via spaced repetition)

        Concepts are spilled in ascending order of activation (most
        dormant first) until the in-memory network is at or below
        ``max_in_memory`` concepts.

        Edges involving spilled concepts are also archived in the
        ``archived_edges`` table. They stay in working memory too
        (for fast traversal by hot concepts), but the archive copy
        survives if the working-memory edge is later pruned during
        sleep consolidation or edge cleanup.

        Returns the number of concepts spilled. Returns 0 if no
        archive is attached, or if working memory is already within
        budget.

        "Under budget" and "nothing was dormant" both return 0, so this
        logs which one applied at DEBUG. Without that, a caller reading
        only the return value cannot distinguish healthy idleness from a
        spill that silently does nothing — which is how "archived is
        zero" read as a fact about the system rather than a symptom.
        """
        if self._archive is None:
            logger.debug("spill_dormant: no archive attached")
            return 0

        # The spill protected set is smaller than _PROTECTED_ORIGINS
        # (which protects taught knowledge from edge pruning). For
        # spilling, we only protect structural seeds — identity,
        # introspection, etc. Dormant "learned" concepts (the bulk of
        # autonomous learner output) SHOULD be spilled, not kept in
        # working memory forever.
        if protected_origins is None:
            protected_origins = frozenset(
                {
                    "identity",
                    "introspection",
                    "foundational",
                    "seeded",
                    "structural",
                }
            )

        # Under the cap, so there is nothing to spill. Archiving is a
        # memory-pressure valve, not a dormancy sweep: activation alone
        # never triggers it.
        if len(self._concepts) <= max_in_memory:
            logger.debug(
                "spill_dormant: %d concepts is within the %d budget",
                len(self._concepts),
                max_in_memory,
            )
            return 0

        to_spill = self._spill_candidates(activation_threshold, protected_origins, max_in_memory)
        if not to_spill:
            return 0
        return self._commit_spill(to_spill)

    def _spill_candidates(
        self,
        activation_threshold: float,
        protected_origins: frozenset[str],
        max_in_memory: int,
    ) -> set[str]:
        """The dormant, unprotected, never-reviewed concept ids to
        spill — most dormant first, enough to reach the memory budget."""
        spillable: list[tuple[float, str]] = []
        for cid, concept in list(self._concepts.items()):
            if concept.origin in protected_origins:
                continue
            activation = concept.activation or 0.0
            if activation >= activation_threshold:
                continue
            if concept.review_count > 0:
                continue
            spillable.append((activation, cid))

        # Sort by activation ascending (most dormant first)
        spillable.sort(key=lambda x: x[0])

        # How many to spill
        n_to_spill = min(len(spillable), len(self._concepts) - max_in_memory)
        if n_to_spill <= 0:
            logger.debug(
                "spill_dormant: %d concepts over the %d budget but none "
                "are dormant (activation < %.3f, never reviewed, origin "
                "not protected); working memory cannot be trimmed",
                len(self._concepts),
                max_in_memory,
                activation_threshold,
            )
            return set()
        return {cid for _, cid in spillable[:n_to_spill]}

    def _commit_spill(self, to_spill: set[str]) -> int:
        """Serialize, archive, and evict the chosen concepts — in that
        order, so a failed archive write leaves working memory intact
        rather than silently pruning knowledge."""
        before = len(self._concepts)

        # Serialize and archive in batch
        items: list[tuple[str, dict[str, Any], set[str]]] = []
        for cid in to_spill:
            c: Concept | None = self._concepts.get(cid)
            if c is None:
                continue
            concept_data = self._concept_to_dict(c)
            aliases = set(c.aliases)
            items.append((cid, concept_data, aliases))

        try:
            spilled = self._archive.archive_concepts_batch(items)
        except (sqlite3.Error, RuntimeError) as e:
            logger.warning(f"archive batch spill failed: {e}")
            spilled = 0

        if spilled <= 0:
            return spilled

        to_spill = {cid for cid, _, _ in items}
        # Archive edges involving spilled concepts.
        if not self._archive_spilled_edges(to_spill):
            return 0
        # Remove from working memory (concepts + aliases + edges).
        # Only reached when the batch COMMIT succeeded —
        # archive_concepts_batch is transactional, so spilled > 0
        # means every item is on disk. If the archive write failed,
        # the concepts must stay in working memory: removing them
        # here would silently revert the spill to destructive
        # pruning and lose the knowledge entirely.
        #
        # The edges MUST leave ``_edges`` with the concepts. The edge
        # log is canonical: ``_archive_spilled_edges`` already wrote
        # the archive copy and retracted them from the log, so an
        # edge left in ``_edges`` is a fold/log divergence that the
        # next ``sync_edge_log`` snapshot re-asserts — resurrecting
        # the retraction and anchoring the edge to a concept that no
        # longer exists. The archive's ``edges`` table is the cold
        # copy; recall restores it when the concept returns.
        spilled_edges = [e for e in self._edges if e.source in to_spill or e.target in to_spill]
        self._edges = [
            e for e in self._edges if e.source not in to_spill and e.target not in to_spill
        ]
        if spilled_edges:
            self._edge_index = {}
            self._reverse_index = {}
            self._edge_key_index = {}
            for edge in self._edges:
                self._edge_index.setdefault(edge.source, []).append(edge)
                self._reverse_index.setdefault(edge.target, []).append(edge)
                self._edge_key_index[(edge.source, edge.target, edge.relation)] = edge
        self._remove_spilled_from_working_memory(to_spill)
        try:
            archive_count = self._archive.count()
        except (sqlite3.Error, RuntimeError):
            archive_count = -1

        # Verify the spill actually happened rather than trusting the
        # batch count. A spill that reports success but leaves
        # working memory untouched is the failure mode that hid here
        # for as long as the archive existed: the concepts were
        # written, an exception during edge archiving aborted the
        # trim, the caller caught it, and the next run repeated it.
        # Working memory then stayed over budget indefinitely while
        # everything reported "archived" — so assert the observable
        # effect instead of inferring it.
        #
        # The check must be per-concept, not a size delta: other
        # threads keep learning while the archive transaction and the
        # edge sweep run, so ``len(_concepts)`` can meet or exceed
        # ``before`` even when every spilled id was evicted. Comparing
        # totals reported a healthy spill as a bug.
        after = len(self._concepts)
        still_resident = [cid for cid in to_spill if cid in self._concepts]
        if still_resident:
            logger.error(
                "Spill reported %d concepts archived but %d remain in "
                "working memory (was %d, now %d; still resident: %s). "
                "The concepts are on disk but still resident; the next "
                "spill will treat them as spillable again. This is a "
                "bug in _remove_spilled_from_working_memory.",
                spilled,
                len(still_resident),
                before,
                after,
                ", ".join(sorted(still_resident)[:5]),
            )
        logger.info(
            "Spilled %d dormant concepts to archive (working: %d, archive: %d)",
            spilled,
            len(self._concepts),
            archive_count,
        )

        return spilled

    def merge_concepts(self, winner: str, loser: str) -> bool:
        """Merge two concepts into one, preserving everything learned.

        Near-duplicate concepts — one idea learned under two surface
        forms ("rust language" / "rust lang") — split each other's
        neighborhood: edges accumulate on both, embeddings dilute, and
        every sweep treats them as distinct. This consolidates the
        loser into the winner:

        1. The loser and its edges are archived first — archive-backed
           forgetting, never deletion.
        2. Its edges retarget onto the winner; winner↔loser edges
           become self-loops and drop; genuine overlaps strengthen
           through ``add_edge``'s dedup.
        3. The loser's names (its canonical id and aliases) absorb
           into the winner so every learned surface form still
           resolves.
        4. Confidence takes the max; missing winner properties fill
           from the loser.

        Returns False when either name fails to resolve to a live
        concept, when both resolve to the same node, or when no
        archive is attached — merging without one would be outright
        deletion, and this system archives, it never silently drops
        knowledge.
        """
        win = self._resolve(winner)
        lose = self._resolve(loser)
        if not win or not lose or win == lose:
            return False
        win_c = self._concepts.get(win)
        lose_c = self._concepts.get(lose)
        if win_c is None or lose_c is None or self._archive is None:
            return False

        # Snapshot the loser's neighborhood before anything moves.
        loser_edges = [e for e in self._edges if e.source == lose or e.target == lose]

        # Archive first — the loser's record and the structure it
        # carried survive even as working memory reorganizes around
        # the winner. A failed archive write aborts the merge rather
        # than degrading it into deletion.
        try:
            archived = self._archive.archive_concept(
                lose, self._concept_to_dict(lose_c), set(lose_c.aliases) | {lose}
            )
        except (sqlite3.Error, RuntimeError) as e:
            logger.warning("merge_concepts could not archive %s: %s", lose, e)
            return False
        if archived <= 0:
            return False
        if not self._archive_spilled_edges({lose}):
            return False

        # Evict the loser and its stale edges in one pass; the archived
        # copies just written are preserved.
        self.remove_concepts_batch({lose}, preserve_archived_edges=True)

        # Retarget the loser's neighborhood onto the winner. Edges that
        # ran winner↔loser become self-loops and are dropped; add_edge
        # dedups and strengthens genuine overlaps.
        for edge in loser_edges:
            new_src = win if edge.source == lose else edge.source
            new_tgt = win if edge.target == lose else edge.target
            if new_src == new_tgt:
                continue
            self.add_edge(new_src, new_tgt, edge.relation, weight=edge.weight, origin=edge.origin)

        # Absorb the loser's names — the merged surface form still
        # resolves to the winner, which is the point of the merge.
        for alias in set(lose_c.aliases) | {lose}:
            win_c.aliases.add(alias)
            self._add_alias(alias, win)

        # The winner keeps the stronger record: confidence is the max,
        # and missing properties fill in from the loser so a definition
        # it alone carried is not lost to the merge.
        win_c.confidence = max(win_c.confidence, lose_c.confidence)
        for key, value in lose_c.properties.items():
            win_c.properties.setdefault(key, value)

        return True

    def _concept_to_dict(self, concept: Concept) -> dict[str, Any]:
        """Serialize a Concept to a dict for archiving."""
        return {
            "id": concept.id,
            "aliases": list(concept.aliases),
            "activation": concept.activation,
            "confidence": concept.confidence,
            "origin": concept.origin,
            "columns": list(concept.columns) if concept.columns else [],
            "created_at": concept.created_at,
            "review_count": concept.review_count,
            "last_reviewed": concept.last_reviewed,
            "properties": concept.properties,
            "category": concept.category.value,
            "is_animacy_detected": concept.is_animacy_detected,
            "modality": concept.modality.value,
            "is_semantic_hub": concept.is_semantic_hub,
        }

    def _dict_to_concept(self, data: dict[str, Any]) -> Concept:
        """Deserialize a dict back into a Concept."""
        try:
            category = ConceptCategory(data.get("category", "unknown"))
        except ValueError:
            category = ConceptCategory.UNKNOWN
        try:
            modality = ConceptModality(data.get("modality", "unknown"))
        except ValueError:
            modality = ConceptModality.UNKNOWN
        return Concept(
            id=data["id"],
            aliases=set(data.get("aliases") or []),
            activation=data.get("activation") or 0.0,
            confidence=data["confidence"] if data.get("confidence") is not None else 0.5,
            origin=data.get("origin") or "conversation",
            columns=set(data.get("columns") or []),
            created_at=data.get("created_at") or 0,
            review_count=data.get("review_count") or 0,
            last_reviewed=data.get("last_reviewed") or 0,
            properties=data.get("properties") or {},
            category=category,
            is_animacy_detected=data.get("is_animacy_detected") or False,
            modality=modality,
            is_semantic_hub=bool(data.get("is_semantic_hub", False)),
        )

    def _recall_from_archive_by_id(self, concept_id: str) -> Concept | None:
        """Recall a concept from the archive by canonical ID.

        Restores the concept to working memory (``_concepts``,
        ``_alias_map``, ``_column_index``). Also restores any
        archived edges involving this concept that are no longer in
        working memory (e.g. they were pruned during sleep while the
        concept was archived). Edges that are still live in working
        memory are left untouched — the live edge wins.

        Returns the restored Concept, or None if not in the archive
        or if the archive is temporarily unavailable.
        """
        if self._archive is None:
            return None
        try:
            data = self._archive.recall_concept(concept_id)
        except (sqlite3.OperationalError, sqlite3.ProgrammingError) as e:
            # "database is locked" and "closed database" are the
            # documented temporary-unavailability degrades — a
            # concurrent writer holds the WAL lock, or the archive
            # closed during shutdown; the recall can simply happen
            # later. Not faults; other sqlite errors still count.
            if "locked" in str(e) or "closed" in str(e):
                logger.debug("archive unavailable during recall of %s — deferred", concept_id)
            else:
                _note_archive_error(
                    "temporal_lobe.concepts.archival._recall_from_archive_by_id",
                    e,
                )
            return None
        except (sqlite3.Error, RuntimeError) as e:
            _note_archive_error(
                "temporal_lobe.concepts.archival._recall_from_archive_by_id",
                e,
            )
            return None
        if data is None:
            return None
        concept = self._dict_to_concept(data)
        self._concepts[concept.id] = concept
        # Restore aliases
        self._add_alias(concept.id, concept.id)
        for alias in concept.aliases:
            self._add_alias(alias, concept.id)
        # Restore column index
        for col in concept.columns or {_column_of(concept.origin, concept.id)}:
            self._column_index.setdefault(col, set()).add(concept.id)

        # Restore archived edges that are no longer in working memory.
        # Edges that survived in working memory are left untouched.
        try:
            archived_edges = self._archive.recall_edges(concept.id)
        except (sqlite3.OperationalError, sqlite3.ProgrammingError) as e:
            if "locked" not in str(e) and "closed" not in str(e):
                _note_archive_error(
                    "temporal_lobe.concepts.archival._recall_from_archive_by_id",
                    e,
                )
            archived_edges = []
        except (sqlite3.Error, RuntimeError) as e:
            _note_archive_error(
                "temporal_lobe.concepts.archival._recall_from_archive_by_id",
                e,
            )
            archived_edges = []
        for e_data in archived_edges:
            try:
                relation = RelationType(e_data["relation"])
            except ValueError:
                continue  # unknown relation type
            key = (e_data["source"], e_data["target"], relation)
            if key in self._edge_key_index:
                continue  # live edge exists — skip
            # A live edge log never materializes derivable edges.
            if self._edge_log is not None and is_derivable_edge(relation, e_data["origin"]):
                continue
            edge = Edge(
                source=e_data["source"],
                target=e_data["target"],
                relation=relation,
                weight=e_data["weight"],
                created_at=e_data["created_at"],
                origin=e_data["origin"],
            )
            self._edges.append(edge)
            self._edge_index.setdefault(edge.source, []).append(edge)
            self._reverse_index.setdefault(edge.target, []).append(edge)
            self._edge_key_index[key] = edge
            if self._edge_log is not None:
                self._edge_log.assert_edge(
                    edge.source,
                    edge.target,
                    edge.relation,
                    edge.weight,
                    edge.origin,
                    edge.created_at,
                )

        # Invalidate caches
        self._concept_ids_cache = None
        self._world_concept_ids_cache = None
        self._quality_concept_ids_cache = None
        self._search_index = None
        return concept

    def _recall_from_archive_by_alias(self, alias: str) -> str | None:
        """Recall a concept from the archive by alias.

        Looks up the alias in the archive, recalls the best matching
        concept, and returns its canonical ID. Returns None if no
        matching concept is in the archive or if the archive is
        temporarily unavailable (e.g. connection closed during
        shutdown). Archive errors are non-fatal — a failed recall
        just means the concept isn't available, not that the entire
        cognitive pipeline should crash.

        If multiple concepts match (polysemy), each is tried in order
        until one is successfully recalled. This handles the case
        where an earlier match has orphaned aliases (concept deleted
        but alias row remains from a crash mid-recall).
        """
        if self._archive is None:
            return None
        try:
            concept_ids = self._archive.find_by_alias(alias)
        except (sqlite3.Error, RuntimeError) as e:
            if "locked" not in str(e) and "closed" not in str(e):
                _note_archive_error(
                    "temporal_lobe.concepts.archival._recall_from_archive_by_alias",
                    e,
                )
            return None
        if not concept_ids:
            return None
        # Try each matching concept ID in order. If the first has
        # orphaned aliases (concept deleted but alias row remains),
        # fall through to the next match.
        for concept_id in concept_ids:
            concept = self._recall_from_archive_by_id(concept_id)
            if concept is not None:
                return concept.id
        return None
