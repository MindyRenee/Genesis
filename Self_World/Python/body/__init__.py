"""Body — the organs that reach the world.

The lobes above process what arrives; the organs here are what it
arrives *through*. Each sense lives in its own folder:

    hearing/    the ear — the listener that hears the public on her
                Discord page.

The nerves carry signal in, the lobes do
the seeing and the understanding.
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
    "hearing",
]
