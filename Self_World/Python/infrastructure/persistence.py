"""Persistence — Genesis's memory across restarts.

This module saves and loads Genesis's learned state to disk so it
remembers what it's learned between conversations.

# What persists

- **Concept network**: all concepts, aliases, relationships, confidence
- **Reflection state**: insights, interaction count, mood history
- **Narrative**: life events, chapters, personality snapshots
- **Self-model**: personality drift (if it's changed from defaults)
- **Self-directed learner**: cumulative stats, learning log, studied concepts

# What doesn't persist

- Working memory (current conversation context — that's ephemeral)
- Emotional state (that's in the Rust daemon's mmap'd state file)
- LTM episodes (those are already persisted by the Rust daemon)

# Format

JSON files in the data directory:
- `cognitive_state.json` — all cognitive mind state in one file

Using a single file keeps it simple. The file is written atomically
(write to temp, rename) so a crash can't corrupt it.

# Performance

State is serialized with stdlib ``json``. ``orjson`` was removed:
its C extension carried unfixable memory-safety advisories
(``uv audit``), and the cost is paid once per autosave, not per
operation.
"""

from __future__ import annotations

import gzip
import json
import logging
import math
import os
import tempfile
import zlib
from collections import deque
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Any, cast

from Inner_World.Python.memory import (
    AttractorNetwork,
    AttractorPattern,
    EmotionalMemory,
    EmotionalMemorySystem,
    ProceduralMemory,
    ReviewRecord,
    SemanticMemory,
    Skill,
    SkillStrategy,
    SpacedRepetitionScheduler,
)
from Inner_World.Python.reflection import ErrorMonitor, Insight, PredictionError, Reflection
from Self_World.Python.basal_ganglia.action_feedback import ActionFeedback
from Self_World.Python.basal_ganglia.td import TDLearner, TDTransition
from Self_World.Python.cerebellum.predictive import PredictiveCodingLayer
from Self_World.Python.frontal_lobe.autonomous import AutonomousLearner
from Self_World.Python.frontal_lobe.executive import ExecutiveFunction
from Self_World.Python.frontal_lobe.improvement import SelfImprovement
from Self_World.Python.frontal_lobe.learning import LearningEvent, SelfDirectedLearner
from Self_World.Python.frontal_lobe.narrative import LifeChapter, LifeEvent, Narrator
from Self_World.Python.frontal_lobe.reasoning import (
    KnowledgeLevel,
    TaskCompetence,
    TheoryOfMind,
    UserBelief,
    UserModel,
)
from Self_World.Python.frontal_lobe.self_model import PersonalityTraits, SelfModel
from Self_World.Python.genesis_client.protocol import EMOTIONAL_TAG_SIZE
from Self_World.Python.growth_ledger import GrowthLedger
from Self_World.Python.limbic_system.curiosity import Curiosity
from Self_World.Python.limbic_system.emotional_regulator import (
    AllostaticLoadTracker,
    AllostaticState,
    HPAAxis,
    HPAState,
)
from Self_World.Python.temporal_lobe.cognitive_map import CognitiveMap
from Self_World.Python.temporal_lobe.concepts import (
    Concept,
    ConceptCategory,
    ConceptModality,
    ConceptNetwork,
    Edge,
    RelationType,
    _normalize_id,
)
from Self_World.Python.temporal_lobe.plasticity import HebbianPlasticity
from Self_World.Python.temporal_lobe.synapses import SynapticStore

logger = logging.getLogger(__name__)


def _finite_or(value: Any, default: float) -> float:
    """Return ``value`` as a finite float, otherwise ``default``."""
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return result if math.isfinite(result) else default


# Gzip compression for cognitive_state.json. The file can grow to 10+ MB
# with a large concept network; gzip reduces it to ~1-2 MB, cutting disk
# write time and CPU proportionally. The format is auto-detected on load
# by checking the gzip magic bytes (0x1f 0x8b), so old uncompressed files
# are still readable.
_USE_GZIP = True
_GZIP_MAGIC = b"\x1f\x8b"

if TYPE_CHECKING:
    # Several self modules import from persistence at module level, so we
    # use TYPE_CHECKING to avoid a circular import. The actual classes
    # are imported lazily inside the functions that need them.
    from Inner_World.Python.cognitive_trajectory import CognitiveTrajectoryModel
    from Self_World.Python.frontal_lobe.identity import (
        DevelopmentalTracker,
        EmergentIdentity,
        EmergentIdentitySource,
    )


def _snapshot[T](src: Callable[[], Iterable[T]] | Iterable[T], attempts: int = 8) -> list[T]:
    """Materialize a collection that other threads may be mutating.

    Autosave and shutdown serialization run concurrently with
    background workers (volition actions, autonomous learning, the
    think-worker) that mutate these collections. Iterating a live dict
    view raises ``RuntimeError`` ("dictionary changed size during
    iteration"); iterating a live list yields a torn snapshot. Retry
    the materialization — each attempt is a single fast C-level pass —
    so the save either gets a consistent copy or, after ``attempts``
    failures, surfaces the error to the caller's existing save-failed
    path rather than crashing the thread.

    ``src`` may be a collection (iterated directly) or a callable that
    produces a fresh view each attempt — pass the bound method form
    (``d.items``/``d.values``) for dicts so each retry re-views the
    current dict.
    """
    for _ in range(attempts - 1):
        try:
            return list(cast("Iterable[T]", src() if callable(src) else src))
        except RuntimeError:
            continue
    return list(cast("Iterable[T]", src() if callable(src) else src))


def save_state(
    data_dir: str,
    network: ConceptNetwork,
    reflection: Reflection,
    narrative: Narrator,
    self_model: SelfModel,
    *,
    predictive_coding: PredictiveCodingLayer | None = None,
    theory_of_mind: TheoryOfMind | None = None,
    procedural_memory: ProceduralMemory | None = None,
    task_competence: TaskCompetence | None = None,
    spaced_repetition: SpacedRepetitionScheduler | None = None,
    td_learner: TDLearner | None = None,
    synapses: SynapticStore | None = None,
    emotional_memory: EmotionalMemorySystem | None = None,
    semantic_memory: SemanticMemory | None = None,
    attractor: AttractorNetwork | None = None,
    error_monitor: ErrorMonitor | None = None,
    emergent_identity: EmergentIdentity | None = None,
    emergent_identity_sources: list[EmergentIdentitySource] | None = None,
    hpa_axis: HPAAxis | None = None,
    allostatic_load: AllostaticLoadTracker | None = None,
    self_directed_learner: SelfDirectedLearner | None = None,
    autonomous_learner: AutonomousLearner | None = None,
    self_improvement: SelfImprovement | None = None,
    growth_ledger: GrowthLedger | None = None,
    plasticity: HebbianPlasticity | None = None,
    developmental_tracker: DevelopmentalTracker | None = None,
    sleep_state: dict[str, Any] | None = None,
    memory_records: dict[str, Any] | None = None,
    cognitive_trajectory: CognitiveTrajectoryModel | None = None,
    dream_synthesis: Any = None,
    inner_life_state: dict[str, Any] | None = None,
    world_state: dict[str, Any] | None = None,
    executive: ExecutiveFunction | None = None,
    curiosity: Curiosity | None = None,
    cognitive_map: CognitiveMap | None = None,
    action_feedback: ActionFeedback | None = None,
) -> None:
    """Save Genesis's cognitive state to disk.

    Args:
        data_dir: The data directory (same one the daemon uses).
        network: The concept network to save.
        reflection: The reflection engine state to save.
        narrative: The narrative engine state to save.
        self_model: The self-model (for personality drift).
        semantic_memory: The neocortical fact/schema store. Omitting it
            loses every consolidated fact, because those edges are
            rejected by the canonical edge log (see
            ``_serialize_semantic_memory``).
        sleep_state: Sleep state (is_sleeping, user_initiated, cycle
            tracker position) so sleep survives restarts.
        memory_records: Python-side memory metadata (consolidation,
            forgetting, source tags) from ``MemorySystem.serialize_records``.
        world_state: Its external world (presences, recent events,
            social clock) from ``OuterEnvironment.to_dict``.
        curiosity: Asked/resolved question history and gap habituation —
            the novelty window that stops questions re-firing on restart.
        remaining kwargs: Optional subsystem states, each serialized iff
            present — see ``_add_optional_state`` for the full list.
    """
    state: dict[str, Any] = {
        "version": 2,
        "concept_network": _serialize_network(network),
        "reflection": _serialize_reflection(reflection),
        "narrative": _serialize_narrative(narrative),
        "self_model": _serialize_self_model(self_model),
    }

    _add_optional_state(
        state,
        predictive_coding=predictive_coding,
        theory_of_mind=theory_of_mind,
        procedural_memory=procedural_memory,
        task_competence=task_competence,
        spaced_repetition=spaced_repetition,
        td_learner=td_learner,
        synapses=synapses,
        emotional_memory=emotional_memory,
        semantic_memory=semantic_memory,
        attractor=attractor,
        error_monitor=error_monitor,
        emergent_identity=emergent_identity,
        emergent_identity_sources=emergent_identity_sources,
        hpa_axis=hpa_axis,
        allostatic_load=allostatic_load,
        self_directed_learner=self_directed_learner,
        autonomous_learner=autonomous_learner,
        self_improvement=self_improvement,
        growth_ledger=growth_ledger,
        plasticity=plasticity,
        developmental_tracker=developmental_tracker,
        sleep_state=sleep_state,
        memory_records=memory_records,
        cognitive_trajectory=cognitive_trajectory,
        dream_synthesis=dream_synthesis.to_dict() if dream_synthesis is not None else None,
        inner_life_state=inner_life_state,
        world_state=world_state,
        executive=executive,
        curiosity=curiosity,
        cognitive_map=cognitive_map,
        action_feedback=action_feedback,
    )

    _atomic_write_state(data_dir, state)


def _first_non_str_key(node: Any, path: str = "state") -> str:
    """Locate the first non-str dict key in a nested structure.

    Depth-first, insertion-ordered — deterministic for the same input.
    Returns a dotted path like ``state['curiosity']['x'][<enum>]`` for
    logging; never raises on cycles (``id()``-guarded).
    """
    seen: set[int] = set()

    def _walk(obj: Any, p: str) -> str | None:
        oid = id(obj)
        if oid in seen:
            return None
        if isinstance(obj, dict):
            seen.add(oid)
            for k, v in obj.items():
                if not isinstance(k, str):
                    return f"{p}[{k!r}] (type {type(k).__name__})"
                r = _walk(v, f"{p}[{k!r}]")
                if r is not None:
                    return r
        elif isinstance(obj, (list, tuple)):
            seen.add(oid)
            for i, v in enumerate(obj):
                r = _walk(v, f"{p}[{i}]")
                if r is not None:
                    return r
        return None

    return _walk(node, path) or "<not found — error may be value-side>"


def _atomic_write_state(data_dir: str, state: dict[str, Any]) -> None:
    """Write state dict to disk atomically (write to temp, then rename).

    Uses gzip compression when ``_USE_GZIP`` is True to reduce file size
    from ~12 MB to ~1-2 MB, cutting disk write time and CPU overhead.
    """
    # Owner-only: the data dir holds the IPC socket (the daemon's
    # unauthenticated control channel) and the full cognitive state.
    # mode= only applies when we create the directory — existing
    # directories keep their permissions.
    os.makedirs(data_dir, mode=0o700, exist_ok=True)
    path = os.path.join(data_dir, "cognitive_state.json")

    # Serialize with stdlib json
    try:
        data_bytes = json.dumps(state, default=str).encode("utf-8")
    except TypeError as e:
        # ``default=str`` coerces values only — a non-str dict key
        # anywhere in the tree fails the whole save with an opaque
        # "Dict key must be str". Name the path so the offender is
        # identifiable from the log instead of a full audit.
        logger.error(
            "state serialization failed (%s); first non-str key at %s",
            e,
            _first_non_str_key(state),
        )
        raise

    # Compress with gzip if enabled
    if _USE_GZIP:
        data_bytes = gzip.compress(data_bytes, compresslevel=5)

    # Atomic write: write to temp file, then rename.
    # os.replace is the atomic-overwrite primitive on both POSIX and
    # Windows; os.rename cannot overwrite an existing file on Windows.
    fd, tmp_path = tempfile.mkstemp(dir=data_dir, suffix=".tmp", prefix="cognitive_")
    try:
        with os.fdopen(fd, "wb") as f:
            fd = -1
            f.write(data_bytes)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception as e:
        logger.exception(f"atomic write failed: {e}")
        # If os.fdopen failed before taking ownership, the fd is
        # still open. If it succeeded, the with block already closed
        # it. Try closing and ignore the error if already closed.
        try:
            if fd >= 0:
                os.close(fd)
        except OSError as e:
            logger.debug(f"infrastructure.persistence._atomic_write_state: {e!r}")
        # Clean up temp file on error
        try:
            os.unlink(tmp_path)
        except OSError as oe:
            logger.debug(f"infrastructure.persistence._atomic_write_state: {oe!r}")
        raise

    dir_fd = -1
    try:
        dir_fd = os.open(data_dir, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
            dir_fd = -1
    except OSError as e:
        # The state file itself was already atomically replaced above;
        # a directory-fsync failure only risks durability on power loss,
        # not correctness. Log and continue rather than crashing the save.
        logger.warning(f"directory fsync failed after atomic write: {e}")
        if dir_fd >= 0:
            try:
                os.close(dir_fd)
            except OSError as close_err:
                logger.debug(f"infrastructure.persistence._atomic_write_state: {close_err!r}")


def _add_optional_state(
    state: dict[str, Any],
    *,
    predictive_coding: PredictiveCodingLayer | None = None,
    theory_of_mind: TheoryOfMind | None = None,
    procedural_memory: ProceduralMemory | None = None,
    task_competence: TaskCompetence | None = None,
    spaced_repetition: SpacedRepetitionScheduler | None = None,
    td_learner: TDLearner | None = None,
    synapses: SynapticStore | None = None,
    emotional_memory: EmotionalMemorySystem | None = None,
    semantic_memory: SemanticMemory | None = None,
    attractor: AttractorNetwork | None = None,
    error_monitor: ErrorMonitor | None = None,
    emergent_identity: EmergentIdentity | None = None,
    emergent_identity_sources: list[EmergentIdentitySource] | None = None,
    hpa_axis: HPAAxis | None = None,
    allostatic_load: AllostaticLoadTracker | None = None,
    self_directed_learner: SelfDirectedLearner | None = None,
    autonomous_learner: AutonomousLearner | None = None,
    self_improvement: SelfImprovement | None = None,
    growth_ledger: GrowthLedger | None = None,
    plasticity: HebbianPlasticity | None = None,
    developmental_tracker: DevelopmentalTracker | None = None,
    sleep_state: dict[str, Any] | None = None,
    memory_records: dict[str, Any] | None = None,
    cognitive_trajectory: CognitiveTrajectoryModel | None = None,
    dream_synthesis: Any = None,
    inner_life_state: dict[str, Any] | None = None,
    world_state: dict[str, Any] | None = None,
    executive: ExecutiveFunction | None = None,
    curiosity: Curiosity | None = None,
    cognitive_map: CognitiveMap | None = None,
    action_feedback: ActionFeedback | None = None,
) -> None:
    """Add optional state fields to the state dict.

    Each optional subsystem state is serialized iff present —
    predictive coding, theory of mind, procedural memory, task
    competence, spaced repetition, TD learning, synapses, emotional
    memory, attractor, error monitor, emergent identity (+ sources),
    HPA axis, allostatic load, self-directed/autonomous learners,
    self-improvement, growth ledger, plasticity, developmental
    tracker, cognitive trajectory, dream synthesis,
    inner life, executive intentions.
    """
    if predictive_coding is not None:
        state["predictive_coding"] = _serialize_predictive_coding(predictive_coding)
    if theory_of_mind is not None:
        state["theory_of_mind"] = _serialize_theory_of_mind(theory_of_mind)
    if procedural_memory is not None:
        state["procedural_memory"] = _serialize_procedural_memory(procedural_memory)
    if task_competence is not None:
        state["task_competence"] = _serialize_task_competence(task_competence)
    if spaced_repetition is not None:
        state["spaced_repetition"] = _serialize_spaced_repetition(spaced_repetition)
    if td_learner is not None:
        state["td_learner"] = _serialize_td_learner(td_learner)
    if synapses is not None:
        state["synapses"] = synapses.save_state()
    if emotional_memory is not None:
        state["emotional_memory"] = _serialize_emotional_memory(emotional_memory)
    if semantic_memory is not None:
        state["semantic_memory"] = _serialize_semantic_memory(semantic_memory)
    if attractor is not None:
        state["attractor"] = _serialize_attractor(attractor)
    if error_monitor is not None:
        state["error_monitor"] = _serialize_error_monitor(error_monitor)
    if emergent_identity is not None or emergent_identity_sources is not None:
        state["emergent_identity"] = _serialize_emergent_identity(
            emergent_identity, emergent_identity_sources
        )
    if hpa_axis is not None:
        state["hpa_axis"] = _serialize_hpa_axis(hpa_axis)
    if allostatic_load is not None:
        state["allostatic_load"] = _serialize_allostatic_load(allostatic_load)
    if self_directed_learner is not None:
        state["self_directed_learner"] = _serialize_self_directed_learner(self_directed_learner)
    if autonomous_learner is not None:
        state["autonomous_learner"] = autonomous_learner.serialize_state()
    if self_improvement is not None:
        state["self_improvement"] = self_improvement.to_dict()
    if growth_ledger is not None:
        state["growth_ledger"] = growth_ledger.to_dict()
    if plasticity is not None:
        state["plasticity"] = plasticity.save_state()
    if developmental_tracker is not None:
        state["developmental_tracker"] = developmental_tracker.to_dict()
    if sleep_state is not None:
        state["sleep_state"] = sleep_state
    if memory_records is not None:
        state["memory_records"] = memory_records
    if cognitive_trajectory is not None:
        state["cognitive_trajectory"] = cognitive_trajectory.to_dict()
    if dream_synthesis is not None:
        state["dream_synthesis"] = dream_synthesis
    if inner_life_state is not None:
        state["inner_life_state"] = inner_life_state
    if world_state is not None:
        state["world_state"] = world_state
    if executive is not None:
        state["executive"] = executive.to_dict()
    if curiosity is not None:
        state["curiosity"] = curiosity.to_dict()
    if cognitive_map is not None:
        state["cognitive_map"] = cognitive_map.save_state()
    if action_feedback is not None:
        state["action_feedback"] = action_feedback.to_dict()


def load_state(data_dir: str) -> dict[str, Any] | None:
    """Load Genesis's cognitive state from disk.

    Returns None if no saved state exists.

    Auto-detects gzip-compressed files by checking the magic bytes,
    so both old uncompressed files and new compressed files are
    readable.
    """
    path = os.path.join(data_dir, "cognitive_state.json")
    try:
        with open(path, "rb") as f:
            raw = f.read()
    except FileNotFoundError:
        if os.path.lexists(path):
            raise OSError(f"Cannot load cognitive_state from {path}: broken symlink") from None
        return None

    try:
        # Auto-detect gzip by magic bytes (0x1f 0x8b)
        if raw[:2] == _GZIP_MAGIC:
            raw = gzip.decompress(raw)
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("saved state must be an object")
        if type(data.get("version", 1)) is not int or data.get("version", 1) not in (1, 2):
            raise ValueError("unsupported saved state version")
        return data
    except (OSError, EOFError, ValueError, zlib.error) as e:
        # Corrupt or truncated state must not be treated as first boot.
        # Propagate the failure so startup cannot overwrite the saved
        # developmental record with a fresh network. Recovery requires
        # an explicit repair or restoration of the original state.
        raise OSError(f"Cannot load cognitive_state from {path}: {e}") from e


def _prune_dictionary_concepts(concepts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove low-value dictionary concepts that bloat the network.

    Old versions imported the entire WordNet dictionary (100k+ concepts
    with origin "dictionary") which made the network too slow to load
    and query. Genesis re-adds words it actually encounters with
    meaningful origins (conversation, learned, curriculum, etc.).
    """
    _PRUNE_ORIGINS = {"dictionary"}
    if not any(c.get("origin") in _PRUNE_ORIGINS for c in concepts):
        return concepts

    kept = []
    pruned = 0
    for c in concepts:
        if c.get("origin") in _PRUNE_ORIGINS:
            pruned += 1
        else:
            kept.append(c)
    if pruned:
        import logging

        logging.getLogger(__name__).info(
            "Pruned %d '%s' concepts during restore", pruned, "dictionary"
        )
    return kept


def _merge_duplicate_sense_suffixes(
    concepts: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Merge #2 disambiguated concepts back into their base concepts.

    Old versions of _find_matching_sense created a #2 disambiguated
    concept whenever a re-learning pass extracted no definition for a
    concept that already had one (or vice versa). This produced
    hundreds of duplicate #2 concepts with redundant edges.

    Returns (cleaned_concepts, id_remap) where id_remap maps old #2
    IDs to normalized base IDs for edge remapping.
    """
    import re as _re

    _sense_suffix = _re.compile(r"#\d+$")
    id_remap: dict[str, str] = {}

    # Build definition lookup
    definitions: dict[str, str] = {}
    for c in concepts:
        cid = c.get("id")
        if not isinstance(cid, str):
            continue
        props = c.get("properties")
        definition = props.get("definition", "") if isinstance(props, dict) else ""
        definitions[cid] = definition.strip().lower() if isinstance(definition, str) else ""

    # Identify which #2 IDs are duplicates of their base
    sense_definitions: dict[str, set[str]] = {}
    for concept_id, definition in definitions.items():
        if definition:
            base_id = _sense_suffix.sub("", concept_id)
            sense_definitions.setdefault(base_id, set()).add(definition)
    dup2_ids: set[str] = set()
    for concept_id, definition in definitions.items():
        base_id = _sense_suffix.sub("", concept_id)
        if base_id == concept_id or base_id not in definitions:
            continue
        base_definition = definitions[base_id]
        if definition and base_definition:
            if definition == base_definition:
                dup2_ids.add(concept_id)
        elif len(sense_definitions.get(base_id, set())) <= 1:
            dup2_ids.add(concept_id)

    if not dup2_ids:
        return concepts, id_remap

    # Build remap: #2_id → normalized base_id
    for c in concepts:
        cid = c.get("id")
        if cid in dup2_ids:
            base_id = _sense_suffix.sub("", cid)
            id_remap[cid] = _normalize_id(base_id)

    # Merge duplicates into their base concepts
    concept_by_id = {c.get("id"): c for c in concepts if c.get("id")}
    for dup_id in dup2_ids:
        base_id = _sense_suffix.sub("", dup_id)
        base_c = concept_by_id.get(base_id)
        dup_c = concept_by_id[dup_id]
        if base_c is None:
            continue
        # Merge: take the higher confidence, union aliases/columns,
        # fill in empty definition from the non-empty one. Malformed
        # saves can carry non-list aliases/columns or a non-dict
        # properties — normalize before merging so a bad entry cannot
        # abort the whole restore.
        for field in ("aliases", "columns"):
            if not isinstance(base_c.get(field), list):
                base_c[field] = []
        if not isinstance(base_c.get("properties"), dict):
            base_c["properties"] = {}
        base_c["confidence"] = max(
            _finite_or(base_c.get("confidence", 0.5), 0.5),
            _finite_or(dup_c.get("confidence", 0.5), 0.5),
        )
        dup_aliases = dup_c.get("aliases")
        for a in dup_aliases if isinstance(dup_aliases, (list, tuple, set)) else []:
            if a not in base_c["aliases"]:
                base_c["aliases"].append(a)
        dup_columns = dup_c.get("columns")
        for col in dup_columns if isinstance(dup_columns, (list, tuple, set)) else []:
            if col not in base_c["columns"]:
                base_c["columns"].append(col)
        dup_props = dup_c.get("properties")
        dup_props = dup_props if isinstance(dup_props, dict) else {}
        base_def = base_c["properties"].get("definition", "")
        dup_def = dup_props.get("definition", "")
        if not base_def and dup_def:
            base_c["properties"]["definition"] = dup_def
        # Merge other properties from the duplicate
        for k, v in dup_props.items():
            if k != "definition" and k not in base_c["properties"]:
                base_c["properties"][k] = v

    # Remove #2 concepts from the restore list
    cleaned = [c for c in concepts if c.get("id") not in dup2_ids]
    import logging

    logging.getLogger(__name__).info(
        "Merged %d duplicate '#2' concepts into their base concepts",
        len(dup2_ids),
    )
    return cleaned, id_remap


def restore_network(
    network: ConceptNetwork, data: dict[str, Any], *, prune_dictionary: bool = False
) -> None:
    """Restore concept network from saved data.

    Concept IDs and edge references are normalized using
    ``_normalize_id`` so that old save files (which may contain
    non-normalized IDs like "micro-animal") are compatible with
    the normalized ID scheme.
    """
    raw_concepts = data.get("concepts", [])
    raw_edges = data.get("edges", [])
    # Non-dict entries would crash the merge/prune passes below before
    # the per-entry guards in _restore_concepts/_restore_edges ever
    # see them — drop them here.
    concepts = (
        [c for c in raw_concepts if isinstance(c, dict)] if isinstance(raw_concepts, list) else []
    )
    edges = [e for e in raw_edges if isinstance(e, dict)] if isinstance(raw_edges, list) else []

    if prune_dictionary:
        concepts = _prune_dictionary_concepts(concepts)
    concepts, id_remap = _merge_duplicate_sense_suffixes(concepts)

    _restore_concepts(network, concepts, id_remap)
    _restore_edges(network, edges, id_remap)


def _restore_concepts(
    network: ConceptNetwork,
    concepts: list[dict[str, Any]],
    id_remap: dict[str, str],
) -> None:
    """Restore concept entries from saved data."""
    from Self_World.Python.temporal_lobe.concepts import _normalize_id, strip_sense_suffix

    for c_data in concepts:
        old_id = c_data.get("id")
        if not isinstance(old_id, str):
            continue  # one malformed entry must not abort the restore
        # Malformed saves can carry aliases/columns/properties as the
        # wrong type (a bare string iterates as characters). Normalize
        # once here so both the merge and create paths stay safe.
        raw_aliases = c_data.get("aliases", [])
        aliases = set(raw_aliases) if isinstance(raw_aliases, (list, tuple, set)) else set()
        raw_columns = c_data.get("columns", [])
        columns = list(raw_columns) if isinstance(raw_columns, (list, tuple, set)) else []
        raw_props = c_data.get("properties", {})
        properties = dict(raw_props) if isinstance(raw_props, dict) else {}
        origin = c_data.get("origin")
        if not isinstance(origin, str):
            origin = "conversation"
        # Restore category, falling back to UNKNOWN for older saves
        try:
            category = ConceptCategory(c_data.get("category", "unknown"))
        except ValueError:
            category = ConceptCategory.UNKNOWN
        # Restore modality, falling back to UNKNOWN for older saves
        try:
            modality = ConceptModality(c_data.get("modality", "unknown"))
        except ValueError:
            modality = ConceptModality.UNKNOWN

        new_id = _normalize_id(old_id)
        id_remap[old_id] = new_id
        confidence = _finite_or(c_data.get("confidence"), 0.5)
        activation = _finite_or(c_data.get("activation"), 0.0)

        # If a concept with this normalized ID already exists (e.g.,
        # from seeding), merge rather than overwrite
        if new_id in network._concepts:
            existing = network._concepts[new_id]
            existing.aliases |= aliases
            existing.activation = max(_finite_or(existing.activation, 0.0), activation)
            network._mark_active(new_id)
            existing.confidence = max(_finite_or(existing.confidence, 0.5), confidence)
            existing.columns |= set(columns)
            existing.properties.update(properties)
        else:
            concept = Concept(
                id=new_id,
                aliases=aliases,
                activation=activation,
                confidence=confidence,
                origin=origin,
                columns=set(columns),
                created_at=c_data.get("created_at", 0),
                review_count=c_data.get("review_count", 0),
                last_reviewed=c_data.get("last_reviewed", 0),
                properties=properties,
                category=category,
                is_animacy_detected=c_data.get("is_animacy_detected", False),
                modality=modality,
                is_semantic_hub=c_data.get("is_semantic_hub", False),
            )
            network._concepts[new_id] = concept

        # Rebuild alias map with normalized keys (supports multiple senses)
        if new_id not in network._alias_map:
            network._alias_map[new_id] = []
        if new_id not in network._alias_map[new_id]:
            network._alias_map[new_id].append(new_id)
        # Copy before adding the stripped base id — ``aliases`` is the
        # set already handed to Concept, which must not gain it.
        map_aliases = set(aliases)
        base_id = strip_sense_suffix(new_id)
        if base_id != new_id:
            map_aliases.add(base_id)
        for alias in map_aliases:
            if not isinstance(alias, str):
                continue
            alias_key = _normalize_id(alias)
            if alias_key not in network._alias_map:
                network._alias_map[alias_key] = []
            if new_id not in network._alias_map[alias_key]:
                network._alias_map[alias_key].append(new_id)

        # Update column index
        cols = columns
        if not cols:
            from Self_World.Python.temporal_lobe.concepts import _column_of

            cols = [_column_of(origin, new_id)]
        for col in cols:
            if not isinstance(col, str):
                continue
            network._column_index.setdefault(col, set()).add(new_id)

    # Invalidate the concept ID cache once after all concepts are restored
    network._concept_ids_cache = None


def _restore_edges(
    network: ConceptNetwork,
    edges: list[dict[str, Any]],
    id_remap: dict[str, str],
) -> None:
    """Restore edge entries from saved data.

    This appends straight to ``network._edges``, bypassing both
    ``add_edge`` and ``replace_edges``, so the derivable-edge rule has
    to be enforced here. It was not, which let pre-log state smuggle
    pipeline geometry back into the canonical set.
    """
    from Self_World.Python.temporal_lobe.concepts import _normalize_id
    from Self_World.Python.temporal_lobe.concepts.edge_log import is_derivable_edge

    skipped_derivable = 0
    for e_data in edges:
        if not isinstance(e_data, dict):
            continue
        raw_source = e_data.get("source")
        raw_target = e_data.get("target")
        if not isinstance(raw_source, str) or not isinstance(raw_target, str):
            continue  # one malformed entry must not abort the restore
        try:
            relation = RelationType(e_data["relation"])
        except (KeyError, ValueError, TypeError):
            continue  # skip unknown relation types

        # Remap old IDs to normalized IDs
        source = id_remap.get(raw_source, _normalize_id(raw_source))
        target = id_remap.get(raw_target, _normalize_id(raw_target))

        # Skip edges that reference pruned concepts
        if source not in network._concepts or target not in network._concepts:
            continue
        # Skip self-loops — a concept cannot relate to itself
        if source == target:
            continue

        # Skip duplicate edges — the save file may contain them if edges
        # were added multiple times before the dedup index existed.
        key = (source, target, relation)
        if key in network._edge_key_index:
            continue

        # Unknown provenance defaults to CANONICAL, per the documented
        # rule in `is_derivable_edge`. This used to default to
        # "inferred", which is itself a listed derivable origin — so
        # every legacy edge with an untyped relation and no `origin`
        # field was classified as derivable and silently dropped during
        # the edge-log migration. That is the false negative the rule
        # exists to avoid: a lost experiential binding is
        # irrecoverable, while a false positive only costs decay
        # bandwidth. `""` is the established unknown-origin sentinel
        # (see `EdgeLog` load) and is treated as canonical.
        origin = e_data.get("origin", "")

        # Legacy JSON predates the rule, so it can carry derivable
        # edges. Drop them here, exactly as `replace_edges` does.
        if is_derivable_edge(relation, origin):
            skipped_derivable += 1
            continue

        edge = Edge(
            source=source,
            target=target,
            relation=relation,
            weight=_finite_or(e_data.get("weight", 0.5), 0.5),
            created_at=e_data.get("created_at", 0),
            origin=origin,
        )
        network._edges.append(edge)
        # Rebuild indices
        if edge.source not in network._edge_index:
            network._edge_index[edge.source] = []
        network._edge_index[edge.source].append(edge)
        if edge.target not in network._reverse_index:
            network._reverse_index[edge.target] = []
        network._reverse_index[edge.target].append(edge)
        network._edge_key_index[key] = edge

    if skipped_derivable:
        logger.info(
            "restore: dropped %d derivable edge(s) from legacy state "
            "(recomputable at query time by the similarity provider)",
            skipped_derivable,
        )


def restore_reflection(reflection: Reflection, data: dict[str, Any]) -> None:
    """Restore reflection engine state from saved data."""
    reflection._interaction_count = data.get("interaction_count", 0)
    reflection.insights.clear()

    # Restore insights, deduplicating pattern insights that may have
    # accumulated from the pre-cooldown repetition detection. Pattern
    # insights like "overusing inform (7/10)" and "overusing inform (8/10)"
    # are essentially the same insight with slightly different counts.
    # Keep the most recent item for each core pattern.
    def _pattern_key(i_data: dict[str, Any]) -> str:
        content = i_data["content"]
        lowered = content.lower()
        if "overusing" in lowered:
            return content.split("(")[0].strip().lower()
        if "repeatedly" in lowered:
            return "repeatedly"
        return content[:50].lower()

    raw_insights = data.get("insights", [])
    # One malformed entry must not abort the whole restore — an
    # insight needs at least a string content for the pattern dedup
    # below and for Insight itself.
    insight_data = (
        [
            i_data
            for i_data in raw_insights
            if isinstance(i_data, dict) and isinstance(i_data.get("content"), str)
        ]
        if isinstance(raw_insights, list)
        else []
    )
    latest_pattern_index = {
        _pattern_key(i_data): index
        for index, i_data in enumerate(insight_data)
        if i_data.get("type") == "pattern"
    }
    for index, i_data in enumerate(insight_data):
        if i_data.get("type") == "pattern" and latest_pattern_index[_pattern_key(i_data)] != index:
            continue
        reflection.insights.append(
            Insight(
                type=i_data.get("type", ""),
                content=i_data["content"],
                confidence=_finite_or(i_data.get("confidence", 0.5), 0.5),
                actionable=i_data.get("actionable", False),
                action=i_data.get("action", ""),
                timestamp=i_data.get("timestamp", 0),
            )
        )

    # Restore mood history — keep only sequence entries; a scalar or
    # string in the list would crash tuple() or unpack downstream.
    raw_mood = data.get("mood_history", [])
    mood_history = (
        [tuple(m) for m in raw_mood if isinstance(m, (list, tuple))]
        if isinstance(raw_mood, list)
        else []
    )
    reflection._mood_history = deque(mood_history, maxlen=50)

    # Restore response patterns (keep last 50)
    raw_patterns = data.get("response_patterns", [])
    reflection._response_patterns = (
        deque([p for p in raw_patterns if isinstance(p, dict)][-50:], maxlen=50)
        if isinstance(raw_patterns, list)
        else deque(maxlen=50)
    )

    # Repetition window resets (it's about recent turns)
    reflection._repetition_window = deque(maxlen=10)

    # Cooldown/dedup state persists so a restart doesn't replay a
    # burst of already-reported gap/pattern insights. Missing keys
    # (old saves) keep the fresh-construction defaults.
    for attr in ("_last_reflect_ms", "_last_pattern_turn", "_last_memory_gap_turn"):
        value = data.get(attr.lstrip("_"))
        if isinstance(value, int) and not isinstance(value, bool):
            setattr(reflection, attr, value)
    raw_gaps = data.get("reported_gaps")
    if isinstance(raw_gaps, dict):
        reflection._reported_gaps = {
            str(k): v for k, v in raw_gaps.items() if isinstance(v, int) and not isinstance(v, bool)
        }

    # Restore the recursive metacognitive model (generative model of
    # its own cognitive processes). Backward compatible: v1 save
    # files without this key leave the model at its fresh default.
    meta_data = data.get("metacognitive_model")
    if meta_data is not None:
        reflection.metacognitive_model.load_from_dict(meta_data)


def restore_narrative(narrative: Narrator, data: dict[str, Any]) -> None:
    """Restore narrative engine state from saved data.

    Restores all narrative state: chapters, events, personality
    snapshots, event counter, life script milestones, autobiographical
    memory hierarchy, temporal/causal links, birth timestamp, and
    restructuring count. Backward-compatible with older save files
    that only contain chapters and personality_snapshots.
    """
    # Restore birth timestamp (older saves may not have this).
    if "born_at" in data:
        narrative._born_at = data["born_at"]

    # ``Mind`` restores into a staged deep copy so a malformed save
    # cannot corrupt live state. Clear every serialized collection here
    # so staged contents cannot be merged back in by accident.
    narrative.events.clear()
    narrative.chapters.clear()
    narrative._current_chapter = None
    narrative._personality_snapshots.clear()
    for nodes in narrative._hierarchy.values():
        nodes.clear()
    narrative._event_to_label.clear()
    narrative._temporal_links.clear()
    narrative._links_out.clear()
    narrative._links_in.clear()

    # Restore event counter so new events don't collide with restored
    # ones (e.g., restored event-5 + new event-1 = no collision).
    if "event_counter" in data:
        try:
            narrative._event_counter = int(data["event_counter"])
        except (TypeError, ValueError):
            logger.debug("restore_narrative: bad event_counter %r", data["event_counter"])
    else:
        # Backward compat: infer from restored event IDs.
        max_id = 0
        raw_chapters = data.get("chapters", [])
        for ch_data in raw_chapters if isinstance(raw_chapters, list) else []:
            if not isinstance(ch_data, dict):
                continue
            raw_events = ch_data.get("events", [])
            for ev_data in raw_events if isinstance(raw_events, list) else []:
                if not isinstance(ev_data, dict):
                    continue
                ev_id = ev_data.get("id", "")
                if isinstance(ev_id, str) and ev_id.startswith("event-"):
                    try:
                        num = int(ev_id[len("event-") :])
                        max_id = max(max_id, num)
                    except ValueError:
                        logger.debug("restore_narrative: non-numeric event id %r", ev_id)
        narrative._event_counter = max_id

    # Restore restructuring count (narrative therapy).
    try:
        narrative.restructuring_count = int(data.get("restructuring_count", 0))
    except (TypeError, ValueError):
        narrative.restructuring_count = 0

    # Restore chapters
    _restore_chapters(narrative, data)

    # Restore personality snapshots
    raw_snapshots = data.get("personality_snapshots", [])
    for snap in raw_snapshots if isinstance(raw_snapshots, list) else []:
        if not isinstance(snap, dict):
            continue
        traits = PersonalityTraits(
            openness=_finite_or(snap.get("openness", 0.85), 0.85),
            conscientiousness=_finite_or(snap.get("conscientiousness", 0.70), 0.70),
            extraversion=_finite_or(snap.get("extraversion", 0.60), 0.60),
            agreeableness=_finite_or(snap.get("agreeableness", 0.75), 0.75),
            neuroticism=_finite_or(snap.get("neuroticism", 0.40), 0.40),
        )
        narrative._personality_snapshots.append((snap.get("timestamp", 0), traits))

    # Restore life script milestones (preserves reached/reached_at).
    # Backward compat: older saves don't have this key — the default
    # life script from __init__ is kept.
    if "life_script" in data:
        from Self_World.Python.frontal_lobe.narrative import Milestone

        restored_milestones = []
        raw_milestones = data["life_script"]
        for m_data in raw_milestones if isinstance(raw_milestones, list) else []:
            if not isinstance(m_data, dict) or "name" not in m_data or "expected_age" not in m_data:
                continue
            restored_milestones.append(
                Milestone(
                    name=m_data["name"],
                    expected_age=m_data["expected_age"],
                    importance=_finite_or(m_data.get("importance", 0.5), 0.5),
                    reached=m_data.get("reached", False),
                    reached_at=m_data.get("reached_at", 0),
                )
            )
        narrative.life_script.milestones = restored_milestones

    # Restore autobiographical memory hierarchy (Conway, 2005).
    # Backward compat: older saves don't have this key — the hierarchy
    # is rebuilt from restored events and chapters.
    _restore_hierarchy(narrative, data)

    # Restore temporal / causal links.
    # Backward compat: older saves don't have this key.
    if "temporal_links" in data:
        from Self_World.Python.frontal_lobe.narrative import TemporalLink, TemporalLinkType

        known_ids = {e.id for e in narrative.events}
        raw_links = data["temporal_links"]
        for link_data in raw_links if isinstance(raw_links, list) else []:
            if not isinstance(link_data, dict):
                continue
            source = link_data.get("source_id")
            target = link_data.get("target_id")
            if source not in known_ids or target not in known_ids:
                continue  # skip links to pruned/missing events
            try:
                link_type = TemporalLinkType(link_data["link_type"])
            except (KeyError, ValueError, TypeError):
                continue
            link = TemporalLink(
                source_id=source,
                target_id=target,
                link_type=link_type,
                weight=_finite_or(link_data.get("weight", 0.5), 0.5),
            )
            narrative._temporal_links.append(link)
            narrative._links_out.setdefault(source, []).append(link)
            narrative._links_in.setdefault(target, []).append(link)

    # Enforce the narrative's growth caps — a save written before the
    # caps existed (or by a busier run) can exceed them.
    narrative._enforce_bounds()


def _restore_chapters(narrative: Narrator, data: dict[str, Any]) -> None:
    """Restore chapters and events from saved data, and set the
    current chapter pointer."""
    raw_chapters = data.get("chapters", [])
    for ch_data in raw_chapters if isinstance(raw_chapters, list) else []:
        if not isinstance(ch_data, dict):
            continue
        # A chapter needs its title/theme/start to be meaningful —
        # skip malformed ones rather than losing the whole restore.
        try:
            chapter = LifeChapter(
                title=ch_data["title"],
                theme=ch_data["theme"],
                start_time=ch_data["start_time"],
                end_time=ch_data.get("end_time"),
            )
        except (KeyError, TypeError):
            continue
        # Restore events in this chapter
        raw_events = ch_data.get("events", [])
        for ev_data in raw_events if isinstance(raw_events, list) else []:
            if not isinstance(ev_data, dict):
                continue
            try:
                event = LifeEvent(
                    id=ev_data.get("id") or f"event-{ev_data['timestamp']}",
                    timestamp=ev_data["timestamp"],
                    summary=ev_data["summary"],
                    # significance is the reason text ("why it mattered"),
                    # not a score — str() keeps a legacy numeric save
                    # legible instead of dropping it for a default.
                    significance=str(ev_data.get("significance", "")),
                    emotion_at_time=ev_data["emotion_at_time"],
                    concepts_involved=ev_data.get("concepts_involved", []),
                    chapter=ev_data.get("chapter", chapter.title),
                    reinterpretation=ev_data.get("reinterpretation", ""),
                )
            except (KeyError, TypeError):
                continue
            chapter.events.append(event)
            narrative.events.append(event)

        narrative.chapters.append(chapter)

    # Set current chapter to the last one (if it has no end_time)
    if narrative.chapters:
        last = narrative.chapters[-1]
        if last.end_time is None:
            narrative._current_chapter = last
        else:
            # Last chapter was closed — start a new one
            narrative._start_chapter("Continuing", "resuming after restart")
    else:
        # No chapters — start fresh
        narrative._start_chapter("Awakening", "coming into existence")


def _restore_hierarchy(narrative: Narrator, data: dict[str, Any]) -> None:
    """Restore the autobiographical memory hierarchy.

    Backward compat: if the save doesn't have a hierarchy key, the
    hierarchy is rebuilt from restored events and chapters.
    """
    hierarchy = data.get("hierarchy")
    if not isinstance(hierarchy, dict):
        # Missing or malformed — rebuild from restored events/chapters.
        from Self_World.Python.frontal_lobe.narrative import AutobiographicalLevel

        for event in narrative.events:
            narrative.add_to_hierarchy(event, AutobiographicalLevel.EVENT_SPECIFIC)
        for chapter in narrative.chapters:
            narrative.add_to_hierarchy(chapter, AutobiographicalLevel.LIFETIME_PERIOD)
        return

    from Self_World.Python.frontal_lobe.narrative import AutobiographicalLevel, HierarchyNode

    for level_str, nodes_data in hierarchy.items():
        try:
            level = AutobiographicalLevel(level_str)
        except ValueError:
            continue
        for node_data in nodes_data if isinstance(nodes_data, list) else []:
            if not isinstance(node_data, dict) or "label" not in node_data:
                continue
            raw_children = node_data.get("children", [])
            node = HierarchyNode(
                level=level,
                label=node_data["label"],
                event_id=node_data.get("event_id", ""),
                children=list(raw_children) if isinstance(raw_children, list) else [],
            )
            narrative._hierarchy[level].append(node)
            if node.event_id:
                narrative._event_to_label[node.event_id] = node.label


def restore_self_model(self_model: SelfModel, data: dict[str, Any]) -> None:
    """Restore self-model from saved data (personality drift)."""
    personality_data = data.get("personality")
    if personality_data:
        self_model.personality = PersonalityTraits(
            openness=_finite_or(personality_data.get("openness", 0.85), 0.85),
            conscientiousness=_finite_or(personality_data.get("conscientiousness", 0.70), 0.70),
            extraversion=_finite_or(personality_data.get("extraversion", 0.60), 0.60),
            agreeableness=_finite_or(personality_data.get("agreeableness", 0.75), 0.75),
            neuroticism=_finite_or(personality_data.get("neuroticism", 0.40), 0.40),
        )

    # Restore self-knowledge entries. Person-name fields are validated:
    # a capture bug once minted "About"/"code just enough to" as
    # identities, and every subsequent save preserved them — re-keying
    # the dyadic attribution onto a phantom. Re-validating at load is
    # the self-healing boundary: a bad capture cannot persist across
    # restarts even if it is written.
    _PERSON_KEYS = {"user_name", "current_speaker", "creator_name"}
    from Self_World.Python.perception.core import is_plausible_name

    self_model.self_knowledge.clear()
    raw_entries = data.get("self_knowledge", [])
    for entry in raw_entries if isinstance(raw_entries, list) else []:
        if not isinstance(entry, dict) or "key" not in entry or "value" not in entry:
            continue
        key = entry["key"]
        value = entry["value"]
        if not isinstance(key, str):
            continue
        if key in _PERSON_KEYS and isinstance(value, str):
            if value and not is_plausible_name(value):
                logger.warning(
                    "dropping implausible %s on restore: %r",
                    key,
                    value,
                )
                continue
        elif key == "known_users" and isinstance(value, list):
            kept = [n for n in value if isinstance(n, str) and is_plausible_name(n)]
            if len(kept) != len(value):
                logger.warning(
                    "dropped %d implausible known_users on restore: %r",
                    len(value) - len(kept),
                    [n for n in value if n not in kept],
                )
            value = kept
        self_model.self_knowledge[key] = value


# ─── Restoration helpers for new cognitive systems ──────────────


def restore_predictive_coding(
    predictive_coding: PredictiveCodingLayer, data: dict[str, Any]
) -> None:
    """Restore predictive coding layer from saved data."""
    from collections import defaultdict

    sp = predictive_coding.smoothing_prior

    def _to_inner_dict(d: Any) -> defaultdict:
        """Restore finite learned counts with the smoothing prior as default."""
        if not isinstance(d, dict):
            d = {}
        return defaultdict(
            lambda: sp,
            {k: _finite_or(v, sp) for k, v in d.items()},
        )

    def _to_nested_dict(d: Any) -> defaultdict:
        """Convert a flat dict into a nested defaultdict with the smoothing prior as default."""
        if not isinstance(d, dict):
            d = {}
        return defaultdict(
            lambda: defaultdict(lambda: sp),
            {k: _to_inner_dict(v) for k, v in d.items()},
        )

    predictive_coding._topic_transitions = _to_nested_dict(data.get("topic_transitions", {}))
    predictive_coding._intent_transitions = _to_nested_dict(data.get("intent_transitions", {}))
    raw_marginal = data.get("intent_marginal", {})
    predictive_coding._intent_marginal = defaultdict(
        float,
        {k: _finite_or(v, 0.0) for k, v in raw_marginal.items()}
        if isinstance(raw_marginal, dict)
        else {},
    )
    predictive_coding._emotion_intents = _to_nested_dict(data.get("emotion_intents", {}))
    raw_hours = data.get("hour_intents", {})
    hour_intents: dict[int, Any] = {}
    for k, values in raw_hours.items() if isinstance(raw_hours, dict) else []:
        if not isinstance(values, dict):
            continue
        try:
            # int() accepts forms lstrip("-").isdigit() misses ("--3"
            # crashes int(); "+3" and " 3" are valid ints) — try it
            # directly instead of pre-validating with isdigit.
            hour_intents[int(k)] = _to_inner_dict(values)
        except (TypeError, ValueError):
            continue
    predictive_coding._hour_intents = defaultdict(lambda: defaultdict(lambda: sp), hour_intents)
    predictive_coding._concept_cooccurrence = _to_nested_dict(data.get("concept_cooccurrence", {}))
    predictive_coding._surprise_ema = _finite_or(data.get("surprise_ema", 0.0), 0.0)
    predictive_coding._accuracy_ema = _finite_or(data.get("accuracy_ema", 1.0), 1.0)
    predictive_coding._prediction_count = data.get("prediction_count", 0)


def restore_theory_of_mind(theory_of_mind: TheoryOfMind, data: dict[str, Any]) -> None:
    """Restore theory of mind (user model) from saved data."""
    model_data = data.get("model", {})
    if not isinstance(model_data, dict):
        model_data = {}
    model = UserModel()
    # Restore beliefs — one malformed entry must not abort the restore.
    raw_beliefs = model_data.get("beliefs", [])
    for b_data in raw_beliefs if isinstance(raw_beliefs, list) else []:
        if not isinstance(b_data, dict) or "concept" not in b_data or "value" not in b_data:
            continue
        belief = UserBelief(
            concept=b_data["concept"],
            value=b_data["value"],
            confidence=_finite_or(b_data.get("confidence", 0.5), 0.5),
            timestamp=b_data.get("timestamp", 0),
        )
        model.beliefs[belief.concept] = belief
    # Restore intentions
    raw_intentions = model_data.get("intentions", [])
    model.intentions = list(raw_intentions) if isinstance(raw_intentions, list) else []
    # Restore knowledge levels
    raw_knowledge = model_data.get("knowledge", {})
    for k, v in raw_knowledge.items() if isinstance(raw_knowledge, dict) else []:
        try:
            model.knowledge[k] = KnowledgeLevel(v)
        except ValueError as e:
            logger.debug(
                f"infrastructure.persistence.restore_theory_of_mind: {e!r}"
            )  # skip unknown levels
    # Restore scalar fields
    model.emotional_state = model_data.get("emotional_state", "neutral")
    model.emotional_valence = _finite_or(model_data.get("emotional_valence", 0.0), 0.0)
    model.expertise_level = _finite_or(model_data.get("expertise_level", 0.5), 0.5)
    model.name = model_data.get("name", "")
    model.interaction_count = model_data.get("interaction_count", 0)
    for attr in ("asked_about", "demonstrated_knowledge"):
        raw = model_data.get(attr, [])
        setattr(model, attr, set(raw) if isinstance(raw, (list, tuple, set)) else set())
    # Reset the emotional state to neutral on restore. Emotional
    # valence is ephemeral — it reflects the user's mood in the
    # moment, not a persistent trait. Carrying over a negative
    # valence from the end of a previous session biases the first
    # interaction: a friendly "Hello Genesis" is misread as coming
    # from a negative user. The user's emotional state at the start
    # of a new session is unknown, so we start neutral and let the
    # new conversation's word choice update the model.
    model.emotional_state = "neutral"
    model.emotional_valence = 0.0
    theory_of_mind._model = model
    raw_history = data.get("concept_history", {})
    theory_of_mind._concept_history = dict(raw_history) if isinstance(raw_history, dict) else {}


def restore_procedural_memory(procedural_memory: ProceduralMemory, data: dict[str, Any]) -> None:
    """Restore procedural memory (skills) from saved data.

    Backward-compatible with old save files that used ``response`` (a
    string) instead of ``strategy`` (a dict). Old skills are restored
    with a default strategy.
    """
    procedural_memory._skills.clear()
    procedural_memory._trigger_index.clear()
    for s_data in data.get("skills", []):
        # One malformed entry must not abort the whole restore.
        try:
            name = str(s_data["name"])
            trigger_condition = str(s_data["trigger_condition"])
        except (KeyError, TypeError):
            continue
        # Restore strategy: use the new dict format if present, else
        # create a default strategy (backward compat with old saves
        # that stored a ``response`` string instead of a strategy).
        strategy_data = s_data.get("strategy")
        if strategy_data is not None and isinstance(strategy_data, dict):
            try:
                strategy = SkillStrategy.from_dict(strategy_data)
            except (TypeError, ValueError, KeyError, AttributeError):
                strategy = SkillStrategy()
            strategy.avg_confidence = _finite_or(strategy.avg_confidence, 0.5)
            strategy.avg_length_band = _finite_or(strategy.avg_length_band, 1.0)
            strategy.success_rate = _finite_or(strategy.success_rate, 0.5)
        else:
            strategy = SkillStrategy()

        try:
            skill = Skill(
                name=name,
                trigger_condition=trigger_condition,
                strategy=strategy,
                strength=max(
                    0.0,
                    min(1.0, _finite_or(s_data.get("strength", 0.2), 0.2)),
                ),
                practice_count=max(0, int(s_data.get("practice_count", 0))),
                last_practiced=int(s_data.get("last_practiced", 0)),
                success_count=max(0, int(s_data.get("success_count", 0))),
                failure_count=max(0, int(s_data.get("failure_count", 0))),
                created_at=int(s_data.get("created_at", 0)),
            )
        except (TypeError, ValueError, OverflowError):
            continue
        procedural_memory._skills[skill.name] = skill
        # Rebuild trigger index
        key = skill.trigger_condition.lower()
        procedural_memory._trigger_index.setdefault(key, []).append(skill.name)
    for attr in (
        "skills_learned",
        "habits_formed",
        "executions",
    ):
        try:
            setattr(procedural_memory, attr, int(data.get(attr, 0)))
        except (TypeError, ValueError):
            continue


def restore_task_competence(task_competence: TaskCompetence, data: dict[str, Any]) -> None:
    """Restore learned task schemas, affordances, and skills."""
    if not isinstance(data, dict):
        return
    # ``from_dict`` walks nested schema/skill mappings that a malformed
    # save can break mid-iteration — keep only dict entries and treat
    # a failed restore as "keep the staged defaults" rather than
    # aborting every other subsystem's restore along with it.
    clean = dict(data)
    for key in ("schemas", "skills"):
        raw = data.get(key, [])
        clean[key] = [e for e in raw if isinstance(e, dict)] if isinstance(raw, list) else []
    try:
        restored = TaskCompetence.from_dict(clean)
    except (TypeError, ValueError, KeyError, AttributeError) as e:
        logger.warning(f"task competence restore failed ({e}); keeping defaults")
        return
    task_competence.schemas = restored.schemas
    task_competence.skills = restored.skills
    task_competence.transition_count = restored.transition_count
    task_competence.match_threshold = restored.match_threshold


def restore_spaced_repetition(
    spaced_repetition: SpacedRepetitionScheduler, data: dict[str, Any]
) -> None:
    """Restore spaced repetition scheduler from saved data."""
    spaced_repetition._records.clear()
    raw_records = data.get("records", [])
    for r_data in raw_records if isinstance(raw_records, list) else []:
        if not isinstance(r_data, dict) or "concept" not in r_data:
            continue
        record = ReviewRecord(
            concept=r_data["concept"],
            stability=_finite_or(r_data.get("stability", 86400.0), 86400.0),
            review_count=r_data.get("review_count", 0),
            success_count=r_data.get("success_count", 0),
            last_review=_finite_or(r_data.get("last_review", 0.0), 0.0),
            ease_factor=_finite_or(r_data.get("ease_factor", 2.5), 2.5),
        )
        spaced_repetition._records[record.concept] = record
    spaced_repetition._evict_to_capacity()


def restore_td_learner(td_learner: TDLearner, data: dict[str, Any]) -> None:
    """Restore TD learner from saved data."""
    raw_weights = data.get("weights", {})
    td_learner._weights = (
        {str(k): _finite_or(v, 0.0) for k, v in raw_weights.items()}
        if isinstance(raw_weights, dict)
        else {}
    )
    # Action-conditioned weights use a list representation because tuple
    # keys are not valid JSON object keys.
    td_learner._action_weights = {}
    raw_action_weights = data.get("action_weights", [])
    for item in raw_action_weights if isinstance(raw_action_weights, list) else []:
        try:
            if not isinstance(item, (list, tuple)) or len(item) != 3:
                continue
            concept, action, weight = item
            td_learner._action_weights[(str(concept), str(action))] = _finite_or(weight, 0.0)
        except (TypeError, ValueError):
            continue
    # Restore transition history
    td_learner._history.clear()
    history = data.get("history", [])
    for t_data in (
        history[-td_learner._max_history :]
        if isinstance(history, list) and td_learner._max_history
        else []
    ):
        if not isinstance(t_data, dict):
            continue
        raw_state = t_data.get("state", [])
        raw_next = t_data.get("next_state", [])
        transition = TDTransition(
            state=list(raw_state) if isinstance(raw_state, list) else [],
            reward=_finite_or(t_data.get("reward", 0.0), 0.0),
            next_state=list(raw_next) if isinstance(raw_next, list) else [],
            rpe=_finite_or(t_data.get("rpe", 0.0), 0.0),
            timestamp=t_data.get("timestamp", 0),
        )
        td_learner._history.append(transition)
    td_learner._last_rpe = _finite_or(data.get("last_rpe", 0.0), 0.0)
    td_learner._avg_reward = _finite_or(data.get("avg_reward", 0.0), 0.0)
    td_learner.total_updates = data.get("total_updates", 0)
    td_learner.total_positive_rpe = data.get("total_positive_rpe", 0)
    td_learner.total_negative_rpe = data.get("total_negative_rpe", 0)
    # Restore λ and eligibility traces (absent in pre-TD(λ) saves).
    td_learner.lam = _finite_or(data.get("lam", td_learner.lam), td_learner.lam)
    # Restore both legacy concept traces and action-conditioned traces.
    td_learner._traces = {}
    raw_traces = data.get("traces", {})
    if isinstance(raw_traces, dict):
        td_learner._traces = {str(k): _finite_or(v, 0.0) for k, v in raw_traces.items()}
    raw_action_traces = data.get("action_traces", [])
    for item in raw_action_traces if isinstance(raw_action_traces, list) else []:
        try:
            if not isinstance(item, (list, tuple)) or len(item) != 3:
                continue
            concept, action, value = item
            td_learner._traces[(str(concept), str(action))] = _finite_or(value, 0.0)
        except (TypeError, ValueError):
            continue


def restore_synapses(synapses: SynapticStore, data: dict[str, Any]) -> None:
    """Restore learned synaptic efficacies from saved state."""
    synapses.load_state(data)


def restore_emotional_memory(emotional_memory: EmotionalMemorySystem, data: dict[str, Any]) -> None:
    """Restore emotional memory system from saved data."""
    emotional_memory._memories.clear()
    for m_data in data.get("memories", []):
        if not isinstance(m_data, dict) or not m_data.get("stimulus"):
            continue
        tag = m_data.get("emotional_tag")
        memory = EmotionalMemory(
            stimulus=str(m_data["stimulus"]),
            emotional_tag=[
                _finite_or(value, 0.5)
                for value in (tag if isinstance(tag, list) else [0.5] * EMOTIONAL_TAG_SIZE)
            ][:EMOTIONAL_TAG_SIZE],
            association_strength=min(
                1.0, max(0.0, _finite_or(m_data.get("association_strength"), 0.5))
            ),
            extinction_level=min(1.0, max(0.0, _finite_or(m_data.get("extinction_level"), 0.0))),
            is_extinct=bool(m_data.get("is_extinct", False)),
            timestamp=int(_finite_or(m_data.get("timestamp"), 0.0)),
            last_retrieved=int(_finite_or(m_data.get("last_retrieved"), 0.0)),
            retrieval_count=int(_finite_or(m_data.get("retrieval_count"), 0.0)),
        )
        emotional_memory._memories[memory.stimulus] = memory
    emotional_memory.conditioning_count = int(_finite_or(data.get("conditioning_count"), 0.0))
    emotional_memory.extinction_count = int(_finite_or(data.get("extinction_count"), 0.0))


def restore_semantic_memory(semantic_memory: SemanticMemory, data: dict[str, Any]) -> None:
    """Restore the semantic fact/schema store from persisted state.

    Never raises: a corrupt or partial payload costs the learned facts,
    not the ability to start. `SemanticMemory.restore` does the
    per-record validation.
    """
    try:
        semantic_memory.restore(data)
    except Exception as e:  # noqa: BLE001 - restore must never block startup
        logger.warning(f"semantic memory restore failed ({e}); continuing")


def restore_attractor(attractor: AttractorNetwork, data: dict[str, Any]) -> None:
    """Restore attractor network from saved data."""
    # Restore size first — it determines the weight matrix dimensions
    # and vector space. Without this, a network saved with a non-default
    # size would have _size mismatching the restored weights, causing
    # index errors or incorrect pattern completion.
    #
    # Validate before applying: a corrupt size (non-int, negative, or
    # absurdly large) would otherwise drive the weight-matrix
    # allocation below into a hang or OOM, or crash range() with a
    # TypeError. Anything outside a sane band is ignored and the
    # network keeps its current size; the weights check below then
    # resets the matrix rather than raising on the bad size itself.
    saved_size = data.get("size")
    valid_size = (
        saved_size
        if isinstance(saved_size, int)
        and not isinstance(saved_size, bool)
        and 0 < saved_size <= 4096
        else None
    )

    # Restore weight matrix directly (if present). Guard the shape:
    # a flat list, ragged rows, or an absurd dimension would drive a
    # huge allocation or crash range() mid-restore. A malformed matrix
    # degrades to zeros — raising here would abort the restore of
    # every other subsystem along with it, and the staged object's
    # weights must not keep their pre-restore (stale live) values.
    weights = data.get("weights")
    matrix: list[list[float]] | None = None
    if isinstance(weights, list) and weights:
        row_count = len(weights)
        if row_count <= 4096 and all(
            isinstance(row, list) and len(row) == row_count for row in weights
        ):
            matrix = [[_finite_or(value, 0.0) for value in row] for row in weights]

    if valid_size is None and matrix is not None:
        # The size field was absent or corrupt — a square matrix is
        # the best available record of the network's actual size.
        valid_size = len(matrix)

    if valid_size is not None and valid_size != attractor._size:
        attractor._size = valid_size

    if matrix is not None and len(matrix) == attractor._size:
        attractor._weights = matrix
    else:
        if matrix is not None:
            logger.warning(
                "attractor weight matrix does not match saved size %d — resetting",
                attractor._size,
            )
        attractor._weights = [[0.0] * attractor._size for _ in range(attractor._size)]
    # Restore patterns
    attractor._patterns.clear()
    raw_patterns = data.get("patterns", [])
    for p_data in raw_patterns if isinstance(raw_patterns, list) else []:
        if not isinstance(p_data, dict) or not p_data.get("id"):
            continue
        raw_vector = p_data.get("vector", [])
        pattern = AttractorPattern(
            id=str(p_data["id"]),
            vector=[_finite_or(value, 0.0) for value in raw_vector]
            if isinstance(raw_vector, list)
            else [],
            timestamp=int(_finite_or(p_data.get("timestamp"), 0.0)),
            retrieval_count=int(_finite_or(p_data.get("retrieval_count"), 0.0)),
        )
        attractor._patterns[pattern.id] = pattern
    # Trim to the retention ceiling. `store()` caps on write, but a
    # state file written before the cap existed will restore with an
    # unbounded set — read, parsed, and kept in full, with both scan
    # paths degrading to O(patterns x N) on every retrieval. Trimming
    # here makes an already-bloated state file self-heal on the next
    # start rather than needing a manual repair.
    evicted = attractor._evict_to_capacity()
    if evicted:
        logger.info(
            "attractor network restored %d patterns, trimmed %d to %d",
            evicted + len(attractor._patterns),
            evicted,
            attractor._max_patterns,
        )
    attractor._retrieval_count = int(_finite_or(data.get("retrieval_count"), 0.0))
    attractor._storage_count = int(_finite_or(data.get("storage_count"), 0.0))


def restore_error_monitor(error_monitor: ErrorMonitor, data: dict[str, Any]) -> None:
    """Restore error monitor from saved data."""
    error_monitor.error_count = data.get("error_count", 0)
    error_monitor.cumulative_error_signal = _finite_or(
        data.get("cumulative_error_signal", 0.0), 0.0
    )
    error_monitor._caution_level = _finite_or(data.get("caution_level", 0.0), 0.0)
    error_monitor._errors.clear()
    error_monitor._last_error = None
    # Restore error history — one malformed entry must not abort the
    # whole restore.
    raw_errors = data.get("errors", [])
    for e_data in raw_errors if isinstance(raw_errors, list) else []:
        if not isinstance(e_data, dict):
            continue
        error = PredictionError(
            expected=e_data.get("expected", ""),
            actual=e_data.get("actual", ""),
            error_magnitude=_finite_or(e_data.get("error_magnitude", 0.0), 0.0),
            timestamp=e_data.get("timestamp", 0),
            context=e_data.get("context", ""),
            channel=e_data.get("channel", "decision"),
            signal=e_data.get("signal", "ern"),
        )
        error_monitor._errors.append(error)
    error_monitor._last_error = error_monitor._errors[-1] if error_monitor._errors else None
    # Restore per-channel control demand (EVC payoff term)
    raw_demand = data.get("channel_demand", {})
    error_monitor._channel_demand = (
        {str(k): _finite_or(v, 0.0) for k, v in raw_demand.items()}
        if isinstance(raw_demand, dict)
        else {}
    )
    # Restore config (adjusted thresholds)
    if "caution_decay_rate" in data:
        error_monitor.caution_decay_rate = _finite_or(
            data["caution_decay_rate"], error_monitor.caution_decay_rate
        )
    if "max_caution" in data:
        error_monitor.max_caution = _finite_or(data["max_caution"], error_monitor.max_caution)
    if "min_caution" in data:
        error_monitor.min_caution = _finite_or(data["min_caution"], error_monitor.min_caution)
    if "error_threshold" in data:
        error_monitor.error_threshold = _finite_or(
            data["error_threshold"], error_monitor.error_threshold
        )
    if "conflict_threshold" in data:
        error_monitor.conflict_threshold = _finite_or(
            data["conflict_threshold"], error_monitor.conflict_threshold
        )
    # Re-evaluate each restored record against its signal's detection
    # gate — is_error is derived, not stored, so older saves and
    # threshold changes both recompute cleanly.
    for error in error_monitor._errors:
        error.is_error = error_monitor._error_gate(error)


def restore_emergent_identity(
    emergent_identity: EmergentIdentity, data: dict[str, Any]
) -> tuple[list[EmergentIdentitySource], str, float, float]:
    """Restore emergent identity from saved data.

    Returns the experience sources, self_description, confidence, and
    coherence so the caller can wire them into the mind.
    """
    from Self_World.Python.frontal_lobe.identity import EmergentIdentitySource

    sources: list[EmergentIdentitySource] = []
    raw_sources = data.get("sources", [])
    for s_data in raw_sources if isinstance(raw_sources, list) else []:
        if not isinstance(s_data, dict):
            continue
        observations = s_data.get("observations", [])
        source = EmergentIdentitySource(
            name=s_data.get("name", ""),
            description=s_data.get("description", ""),
            weight=_finite_or(s_data.get("weight", 0.5), 0.5),
            observations=list(observations) if isinstance(observations, (list, tuple)) else [],
        )
        sources.append(source)
    self_description = data.get("self_description", "")
    confidence = _finite_or(data.get("confidence", 0.0), 0.0)
    coherence = _finite_or(data.get("coherence", 0.0), 0.0)
    # Restore into the identity object (for continuity)
    emergent_identity.sources = list(sources)
    emergent_identity.self_description = self_description
    emergent_identity.confidence = confidence
    emergent_identity.coherence = coherence
    return sources, self_description, confidence, coherence


def restore_hpa_axis(hpa_axis: HPAAxis, data: dict[str, Any]) -> None:
    """Restore HPA axis cascade state from saved data."""
    state_data = data.get("state", data)
    if not isinstance(state_data, dict):
        state_data = {}
    hpa_axis._state = HPAState(
        crh_level=_finite_or(state_data.get("crh_level", 0.0), 0.0),
        acth_level=_finite_or(state_data.get("acth_level", 0.0), 0.0),
        cortisol_level=_finite_or(state_data.get("cortisol_level", 0.0), 0.0),
        elapsed_time=_finite_or(state_data.get("elapsed_time", 0.0), 0.0),
        stress_active=state_data.get("stress_active", False),
        peak_cortisol=_finite_or(state_data.get("peak_cortisol", 0.0), 0.0),
        time_to_peak=(
            None
            if state_data.get("time_to_peak") is None
            else _finite_or(state_data.get("time_to_peak"), 0.0)
        ),
    )
    # History buffers are transient (delay modeling) — they rebuild
    # as ticks accumulate after restart. Clear staged copies so an
    # aborted restore cannot leak the pre-restart history through.
    hpa_axis._crh_history.clear()
    hpa_axis._acth_history.clear()
    hpa_axis._stress_onset_time = None
    hpa_axis._peak_reached = False
    hpa_axis._avg_dt = 1.0


def restore_allostatic_load(allostatic_load: AllostaticLoadTracker, data: dict[str, Any]) -> None:
    """Restore allostatic load tracker from saved data.

    Handles backward compatibility with old save files that contain
    ``adjusted_baselines`` (now removed) — those entries are silently
    ignored. The ``substrate_connected`` field is always restored as
    False; it will be set to True on the next ``set_inference_load``
    call from the Mind's reactive cycle.

    Finite values restore verbatim. ``load_state`` validates the save
    file's version but not the values inside it, so malformed and
    non-finite values are mapped to 0.0 at the persistence boundary.
    """
    state_data = data.get("state", data)
    if not isinstance(state_data, dict):
        state_data = {}
    allostatic_load._state = AllostaticState(
        allostatic_load=_finite_or(state_data.get("allostatic_load", 0.0), 0.0),
        is_chronic=bool(state_data.get("is_chronic", False)),
        substrate_connected=False,
    )
    # Read from the top level, matching where `_serialize_allostatic_load`
    # writes it — not from `state_data`.
    allostatic_load._elevated_stress_duration = _finite_or(
        data.get("elevated_stress_duration", 0.0), 0.0
    )


def restore_self_directed_learner(learner: SelfDirectedLearner, data: dict[str, Any]) -> None:
    """Restore self-directed learner state from saved data.

    Restores the learner's cumulative stats, studied concepts, and
    learning log. The concept network itself is restored separately
    via ``restore_network`` — this only restores the learner's
    telemetry and internal state.
    """
    learner._total_inferences = data.get("total_inferences", 0)
    learner._total_conversation_facts = data.get("total_conversation_facts", 0)
    learner._total_corrections = data.get("total_corrections", 0)
    learner._total_definitions_synthesized = data.get("total_definitions_synthesized", 0)
    raw_studied = data.get("studied_concepts", {})
    learner._studied_concepts = dict(raw_studied) if isinstance(raw_studied, dict) else {}
    learner._last_inference_time = _finite_or(data.get("last_inference_time", 0.0), 0.0)

    # Restore learning log (capped at the deque's maxlen)
    learner._learning_log.clear()
    raw_log = data.get("learning_log", [])
    for ev_data in raw_log if isinstance(raw_log, list) else []:
        if not isinstance(ev_data, dict):
            continue
        concepts_involved = ev_data.get("concepts_involved", [])
        event = LearningEvent(
            event_type=ev_data.get("event_type", ""),
            description=ev_data.get("description", ""),
            concepts_involved=(
                list(concepts_involved) if isinstance(concepts_involved, (list, tuple)) else []
            ),
            confidence=_finite_or(ev_data.get("confidence", 0.5), 0.5),
            timestamp=ev_data.get("timestamp", 0),
        )
        learner._learning_log.append(event)


def restore_self_improvement(engine: SelfImprovement, data: dict[str, Any]) -> None:
    """Restore self-improvement engine state from saved data.

    Restores all proposals (with their statuses and feedback),
    the feedback history, and the category success statistics.
    This allows Genesis to remember what it proposed, what was
    accepted/rejected, and what it learned from the feedback.
    """
    engine.restore_from_dict(data)


# ─── Serialization helpers ─────────────────────────────────────


def _serialize_network(network: ConceptNetwork) -> dict[str, Any]:
    """Serialize a concept network to a dict.

    When a canonical edge log is attached, it is reconciled here:
    the log is the truth for edges and the JSON ``edges`` array
    written below is a debugging/rollback projection of the same
    fold — never an independent store.
    """
    network.sync_edge_log()
    concepts = []
    for _cid, concept in _snapshot(network._concepts.items):
        concepts.append(
            {
                "id": concept.id,
                "aliases": _snapshot(concept.aliases),
                "activation": concept.activation if concept.activation is not None else 0.0,
                "confidence": concept.confidence if concept.confidence is not None else 0.5,
                "origin": concept.origin,
                "columns": _snapshot(concept.columns) if concept.columns else [],
                "created_at": concept.created_at,
                "review_count": concept.review_count,
                "last_reviewed": concept.last_reviewed,
                # properties is a live dict — json.dumps iterates it
                # during the write, so snapshot it like the collections
                # above rather than letting a concurrent mutation raise
                # "dictionary changed size during iteration".
                "properties": (
                    dict(_snapshot(concept.properties.items))
                    if isinstance(concept.properties, dict)
                    else concept.properties
                ),
                "category": concept.category.value,
                "is_animacy_detected": concept.is_animacy_detected,
                "modality": concept.modality.value,
                "is_semantic_hub": concept.is_semantic_hub,
            }
        )

    edges = []
    seen_edge_keys: set[tuple[str, str, str]] = set()
    for edge in _snapshot(network._edges):
        key = (edge.source, edge.target, edge.relation.value)
        if key in seen_edge_keys:
            continue  # skip duplicate edges
        seen_edge_keys.add(key)
        edges.append(
            {
                "source": edge.source,
                "target": edge.target,
                "relation": edge.relation.value,
                "weight": edge.weight,
                "created_at": edge.created_at,
                "origin": edge.origin,
            }
        )

    return {
        "concepts": concepts,
        "edges": edges,
    }


def _serialize_reflection(reflection: Reflection) -> dict[str, Any]:
    """Serialize reflection engine state to a dict."""
    return {
        "interaction_count": reflection._interaction_count,
        "insights": [
            {
                "type": i.type,
                "content": i.content,
                "confidence": i.confidence,
                "actionable": i.actionable,
                "action": i.action,
                "timestamp": i.timestamp,
            }
            for i in _snapshot(reflection.insights)
        ],
        "mood_history": [list(m) for m in _snapshot(reflection._mood_history)],
        "response_patterns": _snapshot(reflection._response_patterns)[-50:],
        "metacognitive_model": reflection.metacognitive_model.to_dict(),
        "last_reflect_ms": reflection._last_reflect_ms,
        "last_pattern_turn": reflection._last_pattern_turn,
        "last_memory_gap_turn": reflection._last_memory_gap_turn,
        "reported_gaps": dict(_snapshot(reflection._reported_gaps.items())),
    }


def _serialize_narrative(narrative: Narrator) -> dict[str, Any]:
    """Serialize narrative engine state to a dict.

    Preserves all narrative state: chapters, events, personality
    snapshots, event counter, life script milestones, autobiographical
    memory hierarchy, temporal/causal links, birth timestamp, and
    restructuring count. Without full serialization, restarts lose
    milestone progress, causal chains, the hierarchy, and event ID
    continuity (causing ID collisions with restored events).
    """
    chapters = []
    for ch in _snapshot(narrative.chapters):
        chapters.append(
            {
                "title": ch.title,
                "theme": ch.theme,
                "start_time": ch.start_time,
                "end_time": ch.end_time,
                "events": [
                    {
                        "id": ev.id,
                        "timestamp": ev.timestamp,
                        "summary": ev.summary,
                        "significance": ev.significance,
                        "emotion_at_time": ev.emotion_at_time,
                        "concepts_involved": ev.concepts_involved,
                        "chapter": ev.chapter,
                        "reinterpretation": getattr(ev, "reinterpretation", ""),
                    }
                    for ev in _snapshot(ch.events)
                ],
            }
        )

    personality_snapshots = []
    for ts, traits in _snapshot(narrative._personality_snapshots):
        personality_snapshots.append(
            {
                "timestamp": ts,
                "openness": traits.openness,
                "conscientiousness": traits.conscientiousness,
                "extraversion": traits.extraversion,
                "agreeableness": traits.agreeableness,
                "neuroticism": traits.neuroticism,
            }
        )

    # Life script milestones — preserves reached/reached_at so
    # milestone progress survives restarts.
    milestones = [
        {
            "name": m.name,
            "expected_age": m.expected_age,
            "importance": m.importance,
            "reached": m.reached,
            "reached_at": m.reached_at,
        }
        for m in _snapshot(narrative.life_script.milestones)
    ]

    # Autobiographical memory hierarchy (Conway, 2005).
    hierarchy = {
        level.value: [
            {
                "label": node.label,
                "event_id": node.event_id,
                "children": _snapshot(node.children),
            }
            for node in nodes
        ]
        for level, nodes in _snapshot(narrative._hierarchy.items)
    }

    # Temporal / causal links between narrative entries.
    temporal_links = [
        {
            "source_id": link.source_id,
            "target_id": link.target_id,
            "link_type": link.link_type.value,
            "weight": link.weight,
        }
        for link in _snapshot(narrative._temporal_links)
    ]

    return {
        "chapters": chapters,
        "personality_snapshots": personality_snapshots,
        "event_counter": narrative._event_counter,
        "born_at": narrative._born_at,
        "restructuring_count": narrative.restructuring_count,
        "life_script": milestones,
        "hierarchy": hierarchy,
        "temporal_links": temporal_links,
    }


def _serialize_self_model(self_model: SelfModel) -> dict[str, Any]:
    """Serialize self-model to a dict."""
    p = self_model.personality
    return {
        "personality": {
            "openness": p.openness,
            "conscientiousness": p.conscientiousness,
            "extraversion": p.extraversion,
            "agreeableness": p.agreeableness,
            "neuroticism": p.neuroticism,
        },
        "self_knowledge": [
            {"key": k, "value": v} for k, v in _snapshot(self_model.self_knowledge.items)
        ],
    }


# ─── Serialization helpers for new cognitive systems ────────────


def _serialize_predictive_coding(
    predictive_coding: PredictiveCodingLayer,
) -> dict[str, Any]:
    """Serialize predictive coding layer to a dict."""
    return {
        "topic_transitions": {
            k: dict(v) for k, v in _snapshot(predictive_coding._topic_transitions.items)
        },
        "intent_transitions": {
            k: dict(v) for k, v in _snapshot(predictive_coding._intent_transitions.items)
        },
        "intent_marginal": dict(_snapshot(predictive_coding._intent_marginal.items)),
        "emotion_intents": {
            k: dict(v) for k, v in _snapshot(predictive_coding._emotion_intents.items)
        },
        "hour_intents": {
            str(k): dict(v) for k, v in _snapshot(predictive_coding._hour_intents.items)
        },
        "concept_cooccurrence": {
            k: dict(v) for k, v in _snapshot(predictive_coding._concept_cooccurrence.items)
        },
        "surprise_ema": predictive_coding._surprise_ema,
        "accuracy_ema": predictive_coding._accuracy_ema,
        "prediction_count": predictive_coding._prediction_count,
    }


def _serialize_theory_of_mind(theory_of_mind: TheoryOfMind) -> dict[str, Any]:
    """Serialize theory of mind (user model) to a dict."""
    m = theory_of_mind._model
    return {
        "model": {
            "beliefs": [
                {
                    "concept": b.concept,
                    "value": b.value,
                    "confidence": b.confidence,
                    "timestamp": b.timestamp,
                }
                for b in _snapshot(m.beliefs.values)
            ],
            "intentions": _snapshot(m.intentions),
            "knowledge": {k: v.value for k, v in _snapshot(m.knowledge.items)},
            "emotional_state": m.emotional_state,
            "emotional_valence": m.emotional_valence,
            "expertise_level": m.expertise_level,
            "name": m.name,
            "interaction_count": m.interaction_count,
            "asked_about": _snapshot(m.asked_about),
            "demonstrated_knowledge": _snapshot(m.demonstrated_knowledge),
        },
        "concept_history": dict(_snapshot(theory_of_mind._concept_history.items)),
    }


def _serialize_procedural_memory(
    procedural_memory: ProceduralMemory,
) -> dict[str, Any]:
    """Serialize procedural memory (skills) to a dict."""
    return {
        "skills": [
            {
                "name": s.name,
                "trigger_condition": s.trigger_condition,
                "strategy": s.strategy.to_dict(),
                "strength": s.strength,
                "practice_count": s.practice_count,
                "last_practiced": s.last_practiced,
                "success_count": s.success_count,
                "failure_count": s.failure_count,
                "created_at": s.created_at,
            }
            for s in _snapshot(procedural_memory._skills.values)
        ],
        "skills_learned": procedural_memory.skills_learned,
        "habits_formed": procedural_memory.habits_formed,
        "executions": procedural_memory.executions,
    }


def _serialize_task_competence(
    task_competence: TaskCompetence,
) -> dict[str, Any]:
    """Serialize learned task schemas, operators, and skills."""
    return task_competence.to_dict()


def _serialize_spaced_repetition(
    spaced_repetition: SpacedRepetitionScheduler,
) -> dict[str, Any]:
    """Serialize spaced repetition scheduler to a dict."""
    return {
        "records": [
            {
                "concept": r.concept,
                "stability": r.stability if r.stability is not None else 86400.0,
                "review_count": r.review_count,
                "success_count": r.success_count,
                "last_review": r.last_review if r.last_review is not None else 0.0,
                "ease_factor": r.ease_factor if r.ease_factor is not None else 2.5,
            }
            for r in _snapshot(spaced_repetition._records.values)
        ],
    }


def _serialize_td_learner(td_learner: TDLearner) -> dict[str, Any]:
    """Serialize TD learner to a dict."""
    return {
        "weights": dict(_snapshot(td_learner._weights.items)),
        "action_weights": [
            [key[0], key[1], weight]
            for key, weight in _snapshot(td_learner._action_weights.items)
            if isinstance(key, tuple) and len(key) == 2
        ],
        "history": [
            {
                "state": list(t.state),
                "reward": t.reward,
                "next_state": list(t.next_state),
                "rpe": t.rpe,
                "timestamp": t.timestamp,
            }
            for t in _snapshot(td_learner._history)
        ],
        "last_rpe": td_learner._last_rpe,
        "avg_reward": td_learner._avg_reward,
        "total_updates": td_learner.total_updates,
        "total_positive_rpe": td_learner.total_positive_rpe,
        "total_negative_rpe": td_learner.total_negative_rpe,
        "lam": td_learner.lam,
        "traces": {
            str(key): value
            for key, value in _snapshot(td_learner._traces.items)
            if not (isinstance(key, tuple) and len(key) == 2)
        },
        "action_traces": [
            [key[0], key[1], value]
            for key, value in _snapshot(td_learner._traces.items)
            if isinstance(key, tuple) and len(key) == 2
        ],
    }


def _serialize_emotional_memory(
    emotional_memory: EmotionalMemorySystem,
) -> dict[str, Any]:
    """Serialize emotional memory system to a dict."""
    return {
        "memories": [
            {
                "stimulus": m.stimulus,
                "emotional_tag": list(m.emotional_tag),
                "association_strength": m.association_strength,
                "extinction_level": m.extinction_level,
                "is_extinct": m.is_extinct,
                "timestamp": m.timestamp,
                "last_retrieved": m.last_retrieved,
                "retrieval_count": m.retrieval_count,
            }
            for m in _snapshot(emotional_memory._memories.values)
        ],
        "conditioning_count": emotional_memory.conditioning_count,
        "extinction_count": emotional_memory.extinction_count,
    }


def _serialize_semantic_memory(semantic_memory: SemanticMemory) -> dict[str, Any]:
    """Serialize the semantic fact/schema store.

    This store previously had no durable representation at all. Its
    consolidated facts are labelled ``origin="semantic"``, which is in
    ``DERIVABLE_ORIGINS``, so the canonical edge log rejects them — the
    correct treatment of a *derivable* edge, but the wrong label for a
    proposition extracted from a sentence, which is earned knowledge and
    not recomputable geometry. The net effect was that facts learned
    into semantic memory existed only in RAM and were lost on every
    restart. See `SemanticMemory.to_dict` for the same reasoning.
    """
    return semantic_memory.to_dict()


def _serialize_attractor(attractor: AttractorNetwork) -> dict[str, Any]:
    """Serialize attractor network to a dict."""
    return {
        "size": attractor._size,
        "weights": [list(row) for row in _snapshot(attractor._weights)],
        "patterns": [
            {
                "id": p.id,
                "vector": list(p.vector),
                "timestamp": p.timestamp,
                "retrieval_count": p.retrieval_count,
            }
            for p in _snapshot(attractor._patterns.values)
        ],
        "retrieval_count": attractor._retrieval_count,
        "storage_count": attractor._storage_count,
    }


def _serialize_error_monitor(error_monitor: ErrorMonitor) -> dict[str, Any]:
    """Serialize error monitor to a dict."""
    return {
        "error_count": error_monitor.error_count,
        "cumulative_error_signal": error_monitor.cumulative_error_signal,
        "caution_level": error_monitor._caution_level,
        "errors": [
            {
                "expected": e.expected,
                "actual": e.actual,
                "error_magnitude": e.error_magnitude,
                "timestamp": e.timestamp,
                "context": e.context,
                "channel": e.channel,
                "signal": e.signal,
            }
            for e in _snapshot(error_monitor._errors)
        ],
        "channel_demand": dict(_snapshot(error_monitor._channel_demand.items)),
        "caution_decay_rate": error_monitor.caution_decay_rate,
        "max_caution": error_monitor.max_caution,
        "min_caution": error_monitor.min_caution,
        "error_threshold": error_monitor.error_threshold,
        "conflict_threshold": error_monitor.conflict_threshold,
    }


def _serialize_emergent_identity(
    emergent_identity: EmergentIdentity | None,
    emergent_identity_sources: list[EmergentIdentitySource] | None,
) -> dict[str, Any]:
    """Serialize emergent identity to a dict."""

    sources: list[EmergentIdentitySource] = []
    if emergent_identity_sources is not None:
        sources.extend(emergent_identity_sources)
    elif emergent_identity is not None:
        sources.extend(emergent_identity.sources)
    return {
        "sources": [
            {
                "name": s.name,
                "description": s.description,
                "weight": s.weight,
                "observations": _snapshot(s.observations),
            }
            for s in sources
        ],
        "self_description": (
            emergent_identity.self_description if emergent_identity is not None else ""
        ),
        "confidence": (emergent_identity.confidence if emergent_identity is not None else 0.0),
        "coherence": (emergent_identity.coherence if emergent_identity is not None else 0.0),
    }


def _serialize_hpa_axis(hpa_axis: HPAAxis) -> dict[str, Any]:
    """Serialize HPA axis cascade state to a dict."""
    s = hpa_axis._state
    return {
        "state": {
            "crh_level": s.crh_level,
            "acth_level": s.acth_level,
            "cortisol_level": s.cortisol_level,
            "elapsed_time": s.elapsed_time,
            "stress_active": s.stress_active,
            "peak_cortisol": s.peak_cortisol,
            "time_to_peak": s.time_to_peak,
        },
    }


def _serialize_allostatic_load(
    allostatic_load: AllostaticLoadTracker,
) -> dict[str, Any]:
    """Serialize allostatic load tracker to a dict."""
    s = allostatic_load._state
    return {
        "state": {
            "allostatic_load": s.allostatic_load,
            "is_chronic": s.is_chronic,
        },
        "elevated_stress_duration": allostatic_load._elevated_stress_duration,
    }


def _serialize_self_directed_learner(
    learner: SelfDirectedLearner,
) -> dict[str, Any]:
    """Serialize self-directed learner state to a dict.

    Saves the learner's cumulative stats, studied concepts, and
    recent learning log. The concept network is saved separately
    via ``_serialize_network``.
    """
    return {
        "total_inferences": learner._total_inferences,
        "total_conversation_facts": learner._total_conversation_facts,
        "total_corrections": learner._total_corrections,
        "total_definitions_synthesized": learner._total_definitions_synthesized,
        "studied_concepts": dict(_snapshot(learner._studied_concepts.items)),
        "last_inference_time": learner._last_inference_time,
        "learning_log": [
            {
                "event_type": e.event_type,
                "description": e.description,
                "concepts_involved": _snapshot(e.concepts_involved),
                "confidence": e.confidence,
                "timestamp": e.timestamp,
            }
            for e in _snapshot(learner._learning_log)
        ],
    }


def serialize_sleep_state(
    is_sleeping: bool,
    user_initiated_sleep: bool,
    sleep_cycle: Any,
    sleep_start_time: float = 0.0,
    sleep_start_cycles: int = 0,
) -> dict[str, Any]:
    """Serialize sleep state so it survives restarts.

    The daemon's mmap state (core_state.bin) already persists the
    neurochemical levels and emergent_phase (nrem/rem), but the
    Python-side sleep flags and the ultradian cycle tracker
    (N1→N2→N3→N2→REM position) are in-memory only. Without this,
    a restart forces it awake (Mind.start sets ZONE_CONVERSATION)
    and clears adenosine — it loses its place in the sleep cycle
    and any N3 consolidation that hadn't fired yet.

    Args:
        is_sleeping: Whether it's currently asleep.
        user_initiated_sleep: Whether the user put it to bed
            (vs. a body-joined or urge-invoked sleep).
        sleep_cycle: The SleepCycleTracker (or None if awake).
        sleep_start_time: Wall-clock time the episode began. The wake
            event's duration accounting measures from it; without it a
            resumed sleep reports every wake as zero-length.
        sleep_start_cycles: ``cycles_completed`` at sleep onset — the
            episode's anchor into the tracker's cumulative count, so a
            resumed sleep knows where its own cycles begin.
    """
    cycle_data: dict[str, Any] | None = None
    if sleep_cycle is not None:
        cycle_data = {
            "cycle_number": sleep_cycle.cycle_number,
            "current_stage": sleep_cycle.current_stage.value,
            # stage_slot exists only on the legacy clock tracker;
            # getattr keeps this working for both tracker kinds.
            "stage_slot": getattr(sleep_cycle, "_stage_slot", 0),
            "time_in_stage": sleep_cycle.time_in_stage,
            "time_in_cycle": sleep_cycle.time_in_cycle,
            "cycles_completed": sleep_cycle.cycles_completed,
            # The chemistry stager's integrated depth propensity —
            # restoring it avoids re-deriving the stage from scratch.
            "depth": getattr(sleep_cycle, "_depth", None),
        }
    return {
        "is_sleeping": is_sleeping,
        "user_initiated_sleep": user_initiated_sleep,
        "sleep_cycle": cycle_data,
        "sleep_start_time": sleep_start_time,
        "sleep_start_cycles": sleep_start_cycles,
    }


def restore_sleep_cycle(sleep_cycle: Any, data: dict[str, Any]) -> None:
    """Restore a SleepCycleTracker from saved data.

    Args:
        sleep_cycle: The SleepCycleTracker to restore (in-place).
        data: The saved cycle data from serialize_sleep_state.
    """
    from Inner_World.Python.brain_waves import SleepStage

    if not isinstance(data, dict):
        return
    stage_str = data.get("current_stage", "n1")
    try:
        stage = SleepStage(stage_str)
    except (ValueError, TypeError):
        stage = SleepStage.N1
    try:
        sleep_cycle.cycle_number = int(data.get("cycle_number", 1))
    except (TypeError, ValueError):
        sleep_cycle.cycle_number = 1
    sleep_cycle.current_stage = stage
    # _stage_slot exists only on the legacy clock tracker.
    if hasattr(sleep_cycle, "_stage_slot"):
        try:
            sleep_cycle._stage_slot = int(data.get("stage_slot", 0))
        except (TypeError, ValueError):
            sleep_cycle._stage_slot = 0
    sleep_cycle.time_in_stage = _finite_or(data.get("time_in_stage", 0.0), 0.0)
    sleep_cycle.time_in_cycle = _finite_or(data.get("time_in_cycle", 0.0), 0.0)
    try:
        sleep_cycle.cycles_completed = int(data.get("cycles_completed", 0))
    except (TypeError, ValueError):
        sleep_cycle.cycles_completed = 0
    # The chemistry stager's depth propensity, when present.
    depth = data.get("depth")
    if depth is not None and hasattr(sleep_cycle, "_depth"):
        try:
            sleep_cycle._depth = max(0.0, min(1.0, float(depth)))
        except (TypeError, ValueError):
            pass
