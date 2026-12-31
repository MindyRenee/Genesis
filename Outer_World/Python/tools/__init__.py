"""Tools bundle — the capabilities Genesis can invoke.

This package bundles the tool framework and Genesis's concrete
capabilities into a coherent unit. A tool is a callable capability
it can decide to invoke: narrow, inspectable, and safe.

Subsystems:
    Tool, ToolRegistry, ToolResult, get_tools — the tool framework
        itself (``framework.py``)
    source_registry — trusted-source registry and query APIs
    explorer — filesystem exploration for self-directed learning
    code_learner — introspection over its own codebase
    code_analysis — scoped structural analysis: call graphs, cyclomatic
        complexity, and change-impact surfaces for Python source
The Rust body (``Outer_World.Rust.src.tools``) holds the retrieval math:
a BM25-scored capability registry — which tool fits an intent is an
information-retrieval problem.
Mirror map — ``Outer_World.Rust.src.tools``:
    ``registry.rs``  ↔ ``framework.py``    (BM25 capability retrieval)
    ``learner.rs``   ↔ ``code_learner.py`` (SM-2 spaced repetition,
                                             Ebbinghaus retention)
    — no counterpart: ``source_registry.py``, ``explorer.py``,
      ``code_analysis.py``, ``charter.py`` (I/O, AST, caching)

"""
# Rust mirror: ``Outer_World.Rust.src.tools`` holds the structural
# and mathematical body (registry, spaced repetition); this package
# holds the written description.

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .framework import Tool, ToolRegistry, ToolResult, get_tools

# Members load lazily: the worlds sit inside import cycles, so an eager
# import here would deadlock the graph the first time any submodule is
# touched. ``__getattr__`` resolves each exported name to the submodule
# that defines it on first access; the TYPE_CHECKING block above keeps
# the same names visible to static checkers.

# exported name -> (module, attribute defined there)
_EXPORTS: dict[str, tuple[str, str]] = {
    "Tool": ("Outer_World.Python.tools.framework", "Tool"),
    "ToolRegistry": ("Outer_World.Python.tools.framework", "ToolRegistry"),
    "ToolResult": ("Outer_World.Python.tools.framework", "ToolResult"),
    "get_tools": ("Outer_World.Python.tools.framework", "get_tools"),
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
    "Tool",
    "ToolRegistry",
    "ToolResult",
    "get_tools",
]
