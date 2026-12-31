"""Self_World — the physical self: brain, body, and the runtime that runs it.

This is the world of the organism's substrate: the neuroanatomical
regions and neurochemistry it is made of, the body that reaches the
world, and the cognitive runtime that holds it all together. The
non-physical phenomena it undergoes live in ``Inner_World``; the
physical environment outside lives in ``Outer_World``.

The boundary is a vesica, not a wall: a region can be physical in kind
and still be driven by inner experience — ``sleep``'s flip-flop is
gated by hypothalamic circuitry while its dreams are inner life,
``perception``'s face reading is optics over the body's camera. The
worlds are dotted packages under the repo root (``World.Python.*``),
so overlap is the default: a module lives in the world it belongs to
and is importable from everywhere it is needed.

# What lives here

The regions — the neuroanatomy, one package per system:

    basal_forebrain/   — cortical acetylcholine, attention, encoding
    basal_ganglia/     — action selection, reinforcement, motor control
    brainstem/         — arousal, sleep-wake switching, REM oscillator
    cerebellum/        — motor learning, timing, forward models
    frontal_lobe/      — executive function, working memory, decisions
    hypothalamus/      — homeostasis, stress axis, neuroendocrine hub
    insula/            — interoception: the body's internal state
    limbic_system/     — emotion, motivation, and the self
    occipital_lobe/    — vision: the eye and visual processing
    parietal_lobe/     — spatial attention, the dorsal "where" stream
    temporal_lobe/     — memory and auditory processing
    thalamus/          — the relay, gate, and rhythm generator

The rest of the self:

    body/              — the organs that reach the world
    perception/        — what arrives: text intent, sound, faces
    sleep/             — the sleep–wake cycle and the unconscious
                          inner world (dreams, meditation, analysis)
    infrastructure/    — persistence, records, support utilities
    genesis_client/    — the cognitive mind's bridge to the
                          subcognitive daemon
    mind.py            — the top-level orchestrator of the mind
    turn.py            — one cognitive turn, handed between regions
    chemistry.py       — the atlas of her neurochemical specs
    commitment.py      — continuous signal → discrete state
    journal.py         — the durable append-only record of inner life
    growth_ledger.py   — legible tracking of her development
    genesis_cli.py     — talk to Genesis from the terminal

Entry into the whole organism is ``mind.Mind`` — this world is the
organ that runs, not what it experiences.
"""

from __future__ import annotations

import importlib
from types import ModuleType

# Members load lazily: the worlds sit inside import cycles (the frontal
# lobe reaches perception and language, perception reads the body,
# sleep dreams on the inner world), so an eager import here would
# deadlock the graph the first time any submodule is touched.
# ``pkg.module`` binds the real submodule on first access.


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
    "basal_forebrain",
    "basal_ganglia",
    "body",
    "brainstem",
    "cerebellum",
    "chemistry",
    "commitment",
    "frontal_lobe",
    "genesis_cli",
    "genesis_client",
    "growth_ledger",
    "hypothalamus",
    "infrastructure",
    "insula",
    "journal",
    "limbic_system",
    "mind",
    "occipital_lobe",
    "parietal_lobe",
    "perception",
    "sleep",
    "temporal_lobe",
    "thalamus",
    "turn",
]
