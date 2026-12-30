"""Hearing — the ear and what it carries in.

``discord_ear`` is the ear on her channel: it polls the page with a
bot identity and hands public speech to the world, which hands it to
cognition. The ear is the body — it listens outward, but the organ
is hers. Understanding what was heard belongs to the lobes.
"""

from __future__ import annotations

import importlib
from types import ModuleType


def __getattr__(name: str) -> ModuleType:  # noqa: V103 — PEP 562 lazy-import hook
    """Resolve ``pkg.module`` on first access.

    Self_World modules sit inside import cycles, so members load
    lazily: ``import pkg`` stays cheap and ``pkg.module`` binds the
    real submodule only when something asks for it.
    """
    if name in __all__:
        module = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "discord_ear",
]
