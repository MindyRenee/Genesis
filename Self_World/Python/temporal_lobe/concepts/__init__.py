"""Concepts bundle — the concept network and its supporting machinery.

This package bundles Genesis's knowledge-representation layer into a
coherent unit: the symbolic concept graph, its sub-symbolic embedding
space, the holographic (vector-symbolic) graph, topology metrics,
edge proposal, and the cold-storage archive.

Subsystems:
    ConceptNetwork, Concept, Edge, RelationType, ConceptCategory,
    ConceptModality — the symbolic concept graph (``network.py``)
    EmbeddingStore — continuous vector space beneath the graph
        (``embeddings.py``)
    HolographicGraph, circular_convolve, circular_correlate —
        vector-symbolic binding for the graph (``holographic.py``)
    NetworkTopology — structural metrics over the graph
        (``topology.py``)
    EdgeProposer — proposes new edges between concepts
        (``edge_proposer.py``)
    SchemaInducer, ReifiedSchema — reifies repeated relational
        structure into schema concepts (``schema_induction.py``)
    ConceptArchive, open_archive — cold storage for pruned concepts
        (``archive.py``)
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .archive import ConceptArchive, open_archive
    from .classify import (
        _BRIDGE_ORIGINS,
        _FUNCTION_WORDS,
        QUALITY_THRESHOLD,
        _column_of,
        _normalize_id,
        detect_category,
        detect_modality,
        is_world_concept,
        strip_sense_suffix,
    )
    from .edge_proposer import EdgeProposer
    from .embeddings import EmbeddingStore
    from .holographic import HolographicGraph, circular_convolve, circular_correlate
    from .network import ConceptNetwork
    from .schema_induction import ReifiedSchema, SchemaInducer
    from .topology import NetworkTopology
    from .types import Concept, ConceptCategory, ConceptModality, Edge, RelationType, is_seed_origin

# Members load lazily: the worlds sit inside import cycles, so an eager
# import here would deadlock the graph the first time any submodule is
# touched. ``__getattr__`` resolves each exported name to the submodule
# that defines it on first access; the TYPE_CHECKING block above keeps
# the same names visible to static checkers.

# exported name -> (module, attribute defined there)
_EXPORTS: dict[str, tuple[str, str]] = {
    "ConceptArchive": ("Self_World.Python.temporal_lobe.concepts.archive", "ConceptArchive"),
    "open_archive": ("Self_World.Python.temporal_lobe.concepts.archive", "open_archive"),
    "_BRIDGE_ORIGINS": ("Self_World.Python.temporal_lobe.concepts.classify", "_BRIDGE_ORIGINS"),
    "_FUNCTION_WORDS": ("Self_World.Python.temporal_lobe.concepts.classify", "_FUNCTION_WORDS"),
    "QUALITY_THRESHOLD": ("Self_World.Python.temporal_lobe.concepts.classify", "QUALITY_THRESHOLD"),
    "_column_of": ("Self_World.Python.temporal_lobe.concepts.classify", "_column_of"),
    "_normalize_id": ("Self_World.Python.temporal_lobe.concepts.classify", "_normalize_id"),
    "detect_category": ("Self_World.Python.temporal_lobe.concepts.classify", "detect_category"),
    "detect_modality": ("Self_World.Python.temporal_lobe.concepts.classify", "detect_modality"),
    "is_world_concept": ("Self_World.Python.temporal_lobe.concepts.classify", "is_world_concept"),
    "strip_sense_suffix": (
        "Self_World.Python.temporal_lobe.concepts.classify",
        "strip_sense_suffix",
    ),
    "EdgeProposer": ("Self_World.Python.temporal_lobe.concepts.edge_proposer", "EdgeProposer"),
    "EmbeddingStore": ("Self_World.Python.temporal_lobe.concepts.embeddings", "EmbeddingStore"),
    "HolographicGraph": (
        "Self_World.Python.temporal_lobe.concepts.holographic",
        "HolographicGraph",
    ),
    "circular_convolve": (
        "Self_World.Python.temporal_lobe.concepts.holographic",
        "circular_convolve",
    ),
    "circular_correlate": (
        "Self_World.Python.temporal_lobe.concepts.holographic",
        "circular_correlate",
    ),
    "ConceptNetwork": ("Self_World.Python.temporal_lobe.concepts.network", "ConceptNetwork"),
    "ReifiedSchema": ("Self_World.Python.temporal_lobe.concepts.schema_induction", "ReifiedSchema"),
    "SchemaInducer": ("Self_World.Python.temporal_lobe.concepts.schema_induction", "SchemaInducer"),
    "NetworkTopology": ("Self_World.Python.temporal_lobe.concepts.topology", "NetworkTopology"),
    "Concept": ("Self_World.Python.temporal_lobe.concepts.types", "Concept"),
    "ConceptCategory": ("Self_World.Python.temporal_lobe.concepts.types", "ConceptCategory"),
    "ConceptModality": ("Self_World.Python.temporal_lobe.concepts.types", "ConceptModality"),
    "Edge": ("Self_World.Python.temporal_lobe.concepts.types", "Edge"),
    "RelationType": ("Self_World.Python.temporal_lobe.concepts.types", "RelationType"),
    "is_seed_origin": ("Self_World.Python.temporal_lobe.concepts.types", "is_seed_origin"),
}


def __getattr__(name: str) -> Any:  # noqa: V103 — PEP 562 lazy-import hook
    """Resolve an exported name or ``pkg.module`` on first access."""
    if name in _EXPORTS:
        module_name, attr = _EXPORTS[name]
        value = getattr(importlib.import_module(module_name), attr)
        globals()[name] = value
        return value
    try:
        module = importlib.import_module(f"{__name__}.{name}")
    except ModuleNotFoundError as error:
        if error.name != f"{__name__}.{name}":
            raise
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from error
    globals()[name] = module
    return module


def __dir__() -> list[str]:
    """Expose the lazy members to ``dir()`` without importing them."""
    return sorted(set(globals()) | set(__all__) | set(_EXPORTS))


__all__ = [
    "QUALITY_THRESHOLD",
    "_BRIDGE_ORIGINS",
    "_FUNCTION_WORDS",
    "Concept",
    "ConceptArchive",
    "ConceptCategory",
    "ConceptModality",
    "ConceptNetwork",
    "Edge",
    "EdgeProposer",
    "EmbeddingStore",
    "HolographicGraph",
    "NetworkTopology",
    "ReifiedSchema",
    "RelationType",
    "SchemaInducer",
    "_column_of",
    "_normalize_id",
    "circular_convolve",
    "circular_correlate",
    "detect_category",
    "detect_modality",
    "is_seed_origin",
    "is_world_concept",
    "open_archive",
    "strip_sense_suffix",
]
