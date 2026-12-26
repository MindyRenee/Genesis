"""Infrastructure — persistence, records, and support utilities.

Modules that provide storage, configuration, reporting, and reference
services to the whole system but are not brain anatomy. These live
outside the lobe packages (frontal_lobe, parietal_lobe, temporal_lobe,
vision) and the subcortical packages (brainstem, limbic_system,
thalamus, cerebellum, basal_ganglia).

    persistence.py           State save/restore across restarts.
    config.py                Runtime configuration for the mind.
    narrative.py             The self-story over time.
    notifications.py         Subcognitive -> cognitive notification queue.
    net.py                   Bounded HTTP plumbing (body + transports).
    vq_codebook.py           Compression of the concept embedding space.
    wordnet_dictionary.py    Lexical-semantic reference.
    _npz_io.py               Atomic, pickle-free .npz artifact writes.

The world-facing records — ``journal.py`` and ``growth_ledger.py``
(Self_World) and ``user_profile.py`` (Outer_World) — live at
their worlds' roots as top-level modules, not inside this package.
"""

from __future__ import annotations

import importlib
from types import ModuleType


def __getattr__(name: str) -> ModuleType:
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
    "_npz_io",
    "config",
    "cpufreq",
    "image_utils",
    "maintenance_policy",
    "narrative",
    "net",
    "notifications",
    "paths",
    "persistence",
    "pulse",
    "text",
    "vq_codebook",
    "wordnet_dictionary",
]
