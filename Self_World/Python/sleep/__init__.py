"""Sleep —

The domains split around the unconsciousness: the body's brainstem
circuitry decides *when* sleep happens (the VLPO/orexin flip-flop,
the REM oscillator, in ``Self_World/Rust/sleep/``), and the self's side of the
sleep–wake cycle — engaging the flip-flop, tracking the phase, the
stage-gated consolidation work — lives in ``sleep.wake_cycle``. What
remains here is the inner world of it: the phenomena that unfold
while waking cognition is down or quieted.

    - ``meditation`` — the quiet sit: an inner-world pause of
      learning and thought while the chemistry is actively calmed.
    - ``dream_residues`` — the mind-side lift of what dreaming leaves
      behind: episode ids and concept names queued as residues on
      waking.
    - ``dream_synthesis`` — dreaming: recombining stored traces into
      candidate insights and validating them on wake.
    - ``inner_life`` — the spontaneous-thought stream that continues
      unattended while consciousness is offline.
    - ``psychoanalysis`` — the analytic engine: the unconscious that
      keeps working while she rests, projected into the inner life.
    - ``inner_world`` — the experiential latent space the sleeping
      mind moves through: the E-domain state dreams are woven in.
    - ``compression`` — the algorithmic sleep-compaction pass: VQ
      codebook retraining, edge migration into the holographic
      graph, episode summarization, synaptic homeostasis.
"""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from . import (
        compression,
        dream_residues,
        dream_synthesis,
        inner_life,
        inner_world,
        meditation,
        psychoanalysis,
        wake_cycle,
    )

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
    "compression",
    "dream_residues",
    "dream_synthesis",
    "inner_life",
    "inner_world",
    "meditation",
    "psychoanalysis",
    "wake_cycle",
]
