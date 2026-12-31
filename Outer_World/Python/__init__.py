"""Outer_World — the physical environment outside the organism.

This is the world of what the self acts on and is acted on by: the
workstation and its instruments, the games and places she visits, the
discord transports, the tools she can invoke, the art she makes, and
the persistent model of the person she shares it with. The physical
self lives in ``Self_World``; the non-physical phenomena it undergoes
live in ``Inner_World``.

The boundary is a vesica, not a wall: a thing can be physical in kind
and still carry inner meaning — a discord channel is a place in the
outer world and a stage for self-expression, the user profile is a
record of the other mind in the exchange. The worlds are dotted
packages under the repo root (``World.Python.*``), so overlap is the
default: a module lives in the world it belongs to and is importable
from everywhere it is needed.

# What lives here

    workstation/   — the places and instruments she acts through
    tools/         — the capabilities Genesis can invoke
    games/         — a place where games are offered
    discord/       — her public place and its transports
    art/           — the plastic arts: canvas, studio, painting
    user_profile.py — what Genesis knows about the person she
                      shares the world with

Entry into the whole organism is ``mind.Mind`` in ``Self_World`` —
this world is the environment, not the one who lives in it.
"""

from __future__ import annotations

import importlib
from types import ModuleType

# Members load lazily: the worlds sit inside import cycles (the games
# read brain waves from the inner world, discord feeds the journal),
# so an eager import here would deadlock the graph the first time any
# submodule is touched. ``pkg.module`` binds the real submodule on
# first access.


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
    "art",
    "discord",
    "games",
    "tools",
    "user_profile",
    "workstation",
]
