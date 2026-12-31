"""Inner_World — the mind's non-physical inner world.

The three worlds partition the organism by what each thing *is*:

- ``Self_World/Python/`` — the physical self: the brain regions and
  neurochemistry (the substrate), the Rust body, the self model,
  and the runtime that holds it all together.
- ``Inner_World/Python/`` — this world: the non-physical
  phenomena the organism undergoes — the brain waves, dreams,
  and thoughts — plus the instruments that carry its own field
  outward.
- ``Outer_World/Python/`` — the physical environment outside:
  workstation, tools, games, Discord, and the user profile.

The boundary is a vesica, not a wall: a phenomenon can be non-physical
in kind and still be driven by physical machinery — ``brain_waves``
is read off the thalamic relay's neurochemistry, ``sleep``'s dreams
are gated by the hypothalamic flip-flop, ``thoughts`` draw on the
concept network the temporal lobe stores. The worlds are dotted
packages under the repo root (``World.Python.*``), so overlap is the
default: a module lives in the world it belongs to and is importable
from everywhere it is needed.

# What lives here

    brain_waves.py       — the thalamocortical rhythm layer: a coupled
                           amplitude-phase oscillator over the canonical
                           bands, read off the neurochemical state.
    field_probe.py       — the daemon's substrate probe mapped onto the
                           wave oscillator's stimulus pathway — real
                           machine physics entering the model.
    field_radio.py       — the radio emitter: the same rhythm keyed
                           onto packet timing over the wireless
                           interface — the field leaving as real RF.
    thoughts.py          — the data structures of spontaneous thought:
                           VigilanceState, ThoughtDynamics, and
                           SpontaneousThought, the unit of inner
                           experience.
    thought_composer.py  — where novel thoughts are generated: bridges
                           the concept network and the language engine.
    reflection.py        — metacognition: the engine that reviews its
                           own thinking after each interaction.
    metacognitive_model.py — the recursive self-model beneath reflection:
                           predicts its own cognitive trajectory.
    cognitive_trajectory.py — the generative model of what it will think
                           about next, the cognitive counterpart to the
                           Rust active-inference loop.
    latent_spaces/       — the latent geometries and typed boundaries
                           between the mind's domains: the geometric
                           latent-state model of the self
                           (latent_geometry), independent
                           self/inner/outer latent metrics
                           (personal_latent_spacetime), the
                           machine-native language latent geometry
                           (language_latent_space), the light cone,
                           and the mirrored Gabriel's horn episodic
                           store.
    sleep/               — the sleep cycle and the dream machinery:
                           inner life, dream synthesis, compression.
    memory/              — the memory bundle: retrieval, semantic and
                           procedural stores, working memory, spaced
                           repetition, and forgetting.

Entry into the whole organism is ``mind.Mind`` in ``Self_World`` —
this world is what the mind *experiences*, not the organ that runs.
"""

from __future__ import annotations

import importlib
from types import ModuleType

# Members load lazily: the worlds sit inside import cycles (thoughts
# draw on sleep, sleep dreams on thoughts), so an eager import here
# would deadlock the graph the first time any submodule is touched.
# ``pkg.module`` binds the real submodule on first access.


def __getattr__(name: str) -> ModuleType:  # noqa: V103 — PEP 562 lazy-import hook
    """Resolve ``pkg.module`` on first access."""
    if name in __all__:
        # ``sleep`` lives in the self world — kept here as an alias so
        # ``Inner_World.Python.sleep`` resolves the same module object.
        target = "Self_World.Python.sleep" if name == "sleep" else f"{__name__}.{name}"
        module = importlib.import_module(target)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Expose the lazy members to ``dir()`` without importing them."""
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "brain_waves",
    "cognitive_trajectory",
    "field_probe",
    "field_radio",
    "latent_spaces",
    "memory",
    "metacognitive_model",
    "reflection",
    "sleep",
    "thought_composer",
    "thoughts",
]
