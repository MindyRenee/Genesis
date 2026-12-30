"""Infrastructure — persistence, records, and support utilities.

Modules that provide storage, configuration, reporting, and reference
services to the whole system but are not brain anatomy. These live
outside the lobe packages (frontal_lobe, parietal_lobe, temporal_lobe,
occipital_lobe) and the subcortical packages (brainstem, limbic_system,
thalamus, cerebellum, basal_ganglia).

    persistence.py           State save/restore across restarts.
    config.py                Runtime configuration for the mind.
    man_pages.py             Her man pages — the manual that is part
                             of her self-model.
    man_review.py            The review queue: changes to her manual
                             wait for her say.
    notifications.py         Subcognitive -> cognitive notification queue.
    net.py                   Bounded HTTP plumbing (body + transports).
    backend.py               The daemon's TCP backend — endpoint and
                             capability token, mirrored from Rust.
    audio_devices.py         Microphone/speaker device plumbing.
    _npz_io.py               Atomic, pickle-free .npz artifact writes.

The world-facing records — ``journal.py`` and ``growth_ledger.py``
(Self_World) and ``user_profile.py`` (Outer_World) — live at
their worlds' roots as top-level modules, not inside this package.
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
    "_npz_io",
    "audio_devices",
    "backend",
    "config",
    "cpufreq",
    "maintenance_policy",
    "man_pages",
    "man_review",
    "net",
    "notifications",
    "paths",
    "persistence",
    "pulse",
    "text",
]
