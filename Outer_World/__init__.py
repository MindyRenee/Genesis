"""Outer_World — the physical environment outside the organism.

The workstation and its instruments, the games and places, the
discord transports, the tools, the art, and the model of the person
she shares it with. The physical self lives in ``Self_World``; the
non-physical phenomena live in ``Inner_World``. See
``Outer_World.Python`` for the full inventory — this package is the
world root, ``Python`` its implementation language tree (``Rust``
holds the compiled mirror).
"""

from __future__ import annotations

import importlib
from types import ModuleType

# Lazy for the same reason as the world packages below: the import
# graph cycles through the three worlds, so nothing binds until asked.


def __getattr__(name: str) -> ModuleType:  # noqa: V103 — PEP 562 lazy-import hook
    """Resolve ``World.Python`` on first access."""
    if name in __all__:
        module = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Expose the lazy members to ``dir()`` without importing them."""
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "Python",
]
