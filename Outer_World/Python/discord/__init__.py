"""Discord — her public place and its transports in the outer world.

A Discord channel is a place in the world, not a part of the mind:
the public gathers there, she posts there, and when a bot token
exists she can hear it. The modules split along that boundary —
the page and its lifecycle here, the transports and the board it
carries:

    - ``channel`` — the page itself: lifecycle, the ear, and the
      door inbound speech comes through.
    - ``feed`` — the outbound transport: ``DiscordFeed`` posting,
      ``FeedLogHandler``, ``StderrTee`` session mirroring.
    - ``board`` — the live instrument card on her page: daemon
      vitals and runtime facts, posted as one honest view.
    - ``guide`` — the "what am I looking at" card: who she is, how
      to talk to her, and a legend for every row the board shows.
The Rust body (``Outer_World.Rust.src.discord``) holds the numbers: snowflake
ID arithmetic, token-bucket rate physics with jittered backoff, and
channel-tree topology.
Mirror map — ``Outer_World.Rust.src.discord``:
    ``snowflake.rs``  ↔ ``channel.py``     (ID arithmetic)
    ``ratelimit.rs`` ↔ ``feed.py``         (bucket physics, backoff)
    ``channels.rs``  ↔ ``channel.py``      (channel-tree topology)
    ``board.rs``     ↔ ``board.py``        (line packing, number formats)
    — no counterpart: ``feed.py`` transport, ``guide.py`` (HTTP/text)

"""
# Rust mirror: ``Outer_World.Rust.src.discord`` holds the structural
# and mathematical body (identity arithmetic, rate physics, channel
# topology, board layout); this package holds the written description.

from __future__ import annotations

import importlib
from types import ModuleType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from . import board, channel, feed, guide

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
    "board",
    "channel",
    "feed",
    "guide",
]
