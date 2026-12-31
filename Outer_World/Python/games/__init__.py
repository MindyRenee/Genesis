"""Games — a place in her outer world where games are offered.

This is a video game. It is not real and it is just for fun. She is
safe. The rules: she can't know the instructions; she must explore,
remember, and solve how to get out and win each level, and carry what
she learned from each level to the next.

- ``arcade.Arcade`` — the place itself: it offers games, and when she
  chooses to play, every board arrives through ``OuterEnvironment.perceive``
  and every move through ``OuterEnvironment.it_acted``, so play reaches her
  memory, cognition, emotion, learning, brain waves, chemistry and
  telemetry through the same paths as the rest of her world.
- ``official.OfficialGames`` — the doorway to the official ARC-AGI-3
  API (https://three.arcprize.org, ``ARC_API_KEY``).
- ``arena.ArenaGames`` — the local Kaggle Game Arena shelf (chess,
  checkers, connect four…) on the same ``pyspiel`` substrate the
  arena harness evaluates on; ``CombinedGames`` lets one arcade
  offer both catalogues.
- ``sight`` — ways to see a board: text, picture, change, objects.
- ``memory.GameMemory`` — what she remembers of each game, carried
  from level to level and across sessions.
The Rust body (``Outer_World.Rust.src.games``) holds the search: negamax
with alpha-beta pruning over game trees, and A* over implicit state
spaces.
Mirror map — ``Outer_World.Rust.src.games``:
    ``tree.rs``      ↔ ``arena.py``        (game-tree structure)
    ``search.rs``    ↔ ``arena.py``        (negamax, alpha-beta, A*)
    ``memory.rs``    ↔ ``memory.py``       (TD(0) learning, paths)
    ``sight.rs``     ↔ ``sight.py``        (palette, diff, shapes, sig)
    ``arcade.rs``    ↔ ``arcade.py``,
                      ``official.py``      (offer ranking, moves, reward)
    — no counterpart: session transports

"""
# Rust mirror: ``Outer_World.Rust.src.games`` holds the structural
# and mathematical body (search, memory, sight, the arcade's
# choices); this package holds the written description.

from __future__ import annotations

import importlib
from types import ModuleType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from . import arcade, arena, memory, official, sight

# Members load lazily: the worlds sit inside import cycles, so an eager
# import here would deadlock the graph the first time any submodule is
# touched. ``pkg.module`` binds the real submodule on first access.


def __getattr__(name: str) -> ModuleType:  # noqa: V103 — PEP 562 lazy-import hook
    """Resolve ``pkg.module`` on first access."""
    if name in __all__:
        module = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Expose the lazy members to ``dir()`` without importing them."""
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "arcade",
    "arena",
    "memory",
    "official",
    "sight",
]
