"""Sleep — the inner world's side of being under.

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
