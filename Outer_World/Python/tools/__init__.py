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
"""
# Rust mirror: ``Outer_World.Rust.src.tools`` holds the structural
# and mathematical body; this package holds the written description.

from __future__ import annotations

from .framework import Tool, ToolRegistry, ToolResult, get_tools

__all__ = [
    "Tool",
    "ToolRegistry",
    "ToolResult",
    "get_tools",
]
