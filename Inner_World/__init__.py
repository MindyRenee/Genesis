"""Inner_World — the mind's non-physical inner world.

The phenomena the organism undergoes — brain waves, dreams, thoughts,
the instruments that carry its field outward. The physical self lives
in ``Self_World``; the environment outside lives in ``Outer_World``.
See ``Inner_World.Python`` for the full inventory — this package is
the world root, ``Python`` its implementation language tree.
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
