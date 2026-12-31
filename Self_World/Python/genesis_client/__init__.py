"""Genesis client library — the cognitive mind's bridge to the subcognitive.

This package provides a Python client for communicating with the Genesis
subcognitive daemon over a Unix domain socket. It implements the binary
IPC protocol defined in the Rust crate's `daemon::ipc` module.

# Quick start

    import os
    from genesis_client import GenesisClient

    # The daemon's socket lives in the data dir (default: ~/.local/share/genesis/)
    with GenesisClient(os.path.expanduser("~/.local/share/genesis/genesis.sock")) as client:
        summary = client.get_neuro_summary()
        print(f"Genesis is feeling: {summary.phase_name}")
        print(f"  arousal: {summary.arousal:.2f}")
        print(f"  valence: {summary.valence:.2f}")

# Public API

The top-level package re-exports the two symbols most callers need:
``GenesisClient`` (the client class) and ``NeuroSummary`` (the most
commonly read return type). For everything else — protocol constants,
wire types, exceptions — import directly from the relevant submodule:

    from genesis_client.protocol import PHASE_FLOW, CHEM_DOPAMINE
    from genesis_client.types import InferenceSummary, Episode
    from genesis_client.exceptions import EpisodeNotFound
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .client import GenesisClient
    from .types import NeuroSummary

# Members load lazily: the worlds sit inside import cycles, so an eager
# import here would deadlock the graph the first time any submodule is
# touched. ``__getattr__`` resolves each exported name to the submodule
# that defines it on first access; the TYPE_CHECKING block above keeps
# the same names visible to static checkers.

# exported name -> (module, attribute defined there)
_EXPORTS: dict[str, tuple[str, str]] = {
    "GenesisClient": ("Self_World.Python.genesis_client.client", "GenesisClient"),
    "NeuroSummary": ("Self_World.Python.genesis_client.types", "NeuroSummary"),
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
    "GenesisClient",
    "NeuroSummary",
]
