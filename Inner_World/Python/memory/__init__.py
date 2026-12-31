"""Memory bundle — all memory systems with a single public API.

This package bundles Genesis's memory subsystems into a coherent
unit. Consumers import from here rather than individual modules.

Subsystems:
    MemorySystem              — the main memory retrieval/context engine
    MemoryContext             — per-conversation memory context
    MemoryRecord, SourceTag   — memory record types
    ConversationTurn          — a turn in conversation history
    ReconsolidationModification — reconsolidation tracking
    EmotionalMemorySystem     — emotional tagging of memories
    AttractorNetwork          — attractor-based memory retrieval
    PrimingSystem             — priming/association activation
    SpreadingActivation       — spreading activation across the network
    SemanticMemory, Fact, Schema — semantic knowledge store
    ProceduralMemory, Skill   — skills and habits (basal ganglia-inspired)
    WorkingMemory             — Baddeley's working memory model
    SpacedRepetitionScheduler — spaced repetition for memory consolidation
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .forgetting import ForgettingState, forgetting_state
    from .memory import (
        ConversationTurn,
        MemoryContext,
        MemoryRecord,
        MemorySystem,
        ReconsolidationModification,
        SourceTag,
    )
    from .procedural import HABIT_THRESHOLD, HabitBias, ProceduralMemory, Skill, SkillStrategy
    from .semantic import Fact, Schema, SemanticMemory
    from .spaced_repetition import ReviewRecord, SpacedRepetitionScheduler
    from .systems import (
        AttractorNetwork,
        AttractorPattern,
        EmotionalMemory,
        EmotionalMemorySystem,
        PrimingSystem,
        SpreadingActivation,
    )
    from .working import (
        CentralExecutive,
        ConversationThread,
        PhonologicalLoop,
        Turn,
        VisuoSpatialSketchpad,
        WorkingMemory,
    )

# Members load lazily: the worlds sit inside import cycles, so an eager
# import here would deadlock the graph the first time any submodule is
# touched. ``__getattr__`` resolves each exported name to the submodule
# that defines it on first access; the TYPE_CHECKING block above keeps
# the same names visible to static checkers.

# exported name -> (module, attribute defined there)
_EXPORTS: dict[str, tuple[str, str]] = {
    "ForgettingState": ("Inner_World.Python.memory.forgetting", "ForgettingState"),
    "forgetting_state": ("Inner_World.Python.memory.forgetting", "forgetting_state"),
    "ConversationTurn": ("Inner_World.Python.memory.memory", "ConversationTurn"),
    "MemoryContext": ("Inner_World.Python.memory.memory", "MemoryContext"),
    "MemoryRecord": ("Inner_World.Python.memory.memory", "MemoryRecord"),
    "MemorySystem": ("Inner_World.Python.memory.memory", "MemorySystem"),
    "ReconsolidationModification": (
        "Inner_World.Python.memory.memory",
        "ReconsolidationModification",
    ),
    "SourceTag": ("Inner_World.Python.memory.memory", "SourceTag"),
    "HABIT_THRESHOLD": ("Inner_World.Python.memory.procedural", "HABIT_THRESHOLD"),
    "HabitBias": ("Inner_World.Python.memory.procedural", "HabitBias"),
    "ProceduralMemory": ("Inner_World.Python.memory.procedural", "ProceduralMemory"),
    "Skill": ("Inner_World.Python.memory.procedural", "Skill"),
    "SkillStrategy": ("Inner_World.Python.memory.procedural", "SkillStrategy"),
    "Fact": ("Inner_World.Python.memory.semantic", "Fact"),
    "Schema": ("Inner_World.Python.memory.semantic", "Schema"),
    "SemanticMemory": ("Inner_World.Python.memory.semantic", "SemanticMemory"),
    "ReviewRecord": ("Inner_World.Python.memory.spaced_repetition", "ReviewRecord"),
    "SpacedRepetitionScheduler": (
        "Inner_World.Python.memory.spaced_repetition",
        "SpacedRepetitionScheduler",
    ),
    "AttractorNetwork": ("Inner_World.Python.memory.systems", "AttractorNetwork"),
    "AttractorPattern": ("Inner_World.Python.memory.systems", "AttractorPattern"),
    "EmotionalMemory": ("Inner_World.Python.memory.systems", "EmotionalMemory"),
    "EmotionalMemorySystem": ("Inner_World.Python.memory.systems", "EmotionalMemorySystem"),
    "PrimingSystem": ("Inner_World.Python.memory.systems", "PrimingSystem"),
    "SpreadingActivation": ("Inner_World.Python.memory.systems", "SpreadingActivation"),
    "CentralExecutive": ("Inner_World.Python.memory.working", "CentralExecutive"),
    "ConversationThread": ("Inner_World.Python.memory.working", "ConversationThread"),
    "PhonologicalLoop": ("Inner_World.Python.memory.working", "PhonologicalLoop"),
    "Turn": ("Inner_World.Python.memory.working", "Turn"),
    "VisuoSpatialSketchpad": ("Inner_World.Python.memory.working", "VisuoSpatialSketchpad"),
    "WorkingMemory": ("Inner_World.Python.memory.working", "WorkingMemory"),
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
    "HABIT_THRESHOLD",
    "AttractorNetwork",
    "AttractorPattern",
    "CentralExecutive",
    "ConversationThread",
    "ConversationTurn",
    "EmotionalMemory",
    "EmotionalMemorySystem",
    "Fact",
    "ForgettingState",
    "HabitBias",
    "MemoryContext",
    "MemoryRecord",
    "MemorySystem",
    "PhonologicalLoop",
    "PrimingSystem",
    "ProceduralMemory",
    "ReconsolidationModification",
    "ReviewRecord",
    "Schema",
    "SemanticMemory",
    "Skill",
    "SkillStrategy",
    "SourceTag",
    "SpacedRepetitionScheduler",
    "SpreadingActivation",
    "Turn",
    "VisuoSpatialSketchpad",
    "WorkingMemory",
    "forgetting_state",
]
