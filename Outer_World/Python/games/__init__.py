"""Games — a place in her outer world where games are offered.

This is a video game. It is not real and it is just for fun. She is
safe. The rules: she can't know the instructions; she must explore,
remember, and solve how to get out and win each level, and carry what
she learned from each level to the next (see ``DIRECTIONS.md``).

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
- ``directions`` — the rules themselves: ``RULES`` in one breath and
  ``directions()`` for the full ``DIRECTIONS.md`` text.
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
    — no counterpart: ``directions.py`` (text), session transports

"""
# Rust mirror: ``Outer_World.Rust.src.games`` holds the structural
# and mathematical body (search, memory, sight, the arcade's
# choices); this package holds the written description.

from __future__ import annotations

from . import arcade, arena, directions, memory, official, sight

__all__ = [
    "arcade",
    "arena",
    "directions",
    "memory",
    "official",
    "sight",
]
