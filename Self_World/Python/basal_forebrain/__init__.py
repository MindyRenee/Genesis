"""Basal forebrain — cortical acetylcholine, attention, and encoding.

════════════════════════════════════════════════════════════════════════
ANATOMY AND FUNCTION
════════════════════════════════════════════════════════════════════════

The basal forebrain lies ventral to the striatum and anterior to the
hypothalamus. It holds the major cholinergic projection to the cortex
and the hippocampus. In the nomenclature of Mesulam and colleagues,
Ch1 and Ch2 (medial septum and vertical diagonal band) supply the
hippocampal complex, Ch3 (horizontal diagonal band) supplies the
olfactory bulb, and Ch4 (nucleus basalis of Meynert) supplies the
neocortex and amygdala. The brainstem's pedunculopontine and
laterodorsal nuclei (Ch5, Ch6) project mainly to the thalamus, not the
cortex, so they belong to ``brainstem``, not here.

Acetylcholine from this region controls cortical arousal, attention,
and the encoding of new memories.

The region is also a sleep-wake structure, not only a cholinergic
one. The basal forebrain holds three intermingled populations —
wake-promoting cholinergic and parvalbumin GABAergic neurons,
glutamatergic arousal neurons, and sleep-promoting GABAergic
(somatostatin+) neurons — and it is the best-characterized site
where the homeostatic sleep-pressure signal acts.

════════════════════════════════════════════════════════════════════════
MATHEMATICAL FOUNDATION: ADENOSINE AS PROCESS S
════════════════════════════════════════════════════════════════════════

In the two-process model (Borbély, 1982; documented under
``hypothalamus/`` where the circadian half lives), homeostatic
pressure S accumulates during wake and dissipates during sleep.
Genesis implements both directions as exponentials toward
asymptotes (Daan, Beersma & Borbély, 1984):

    S(t+dt) = U − exp(−r′·dt)·(U − S(t))   (awake, U = 0.95)
    S(t+dt) = L + exp(−dt/χ_s)·(S(t) − L)  (asleep, L = 0.20, χ_s = 4.2 h)

The molecular correlate of the wake side is adenosine, the ATP
byproduct. Extracellular adenosine in the basal forebrain rises with
time spent awake and falls during sleep (Porkka-Heiskanen et al.,
Science 1997); blocking its reuptake mimics sleep deprivation, and
blocking A1 receptors in the cholinergic basal forebrain blunts the
recovery-sleep response (Strecker et al., J. Neurosci. 2000;
Basheer et al., 2004). The mechanism is A1-mediated inhibition of
the region's wake-active neurons — the sleep signal literally
silences the arousal output that this same region produces.

The honest caveat, kept current as of December 2026: lesioning the
basal-forebrain cholinergic neurons abolishes the local adenosine
rise but does NOT abolish sleep drive (Blanco-Centurion et al.,
J. Neurosci. 2006), and conditional A1R knockouts retain much of
the rebound response (Bjorness et al., 2009). Adenosine is now
understood to accumulate across cortex and basal forebrain as a
distributed, largely astrocytic signal — the basal forebrain is the
canonical measurement site, not the sole locus. What this region
owns is the site-of-action role, not an exclusivity claim.

In Genesis: ``adenosine.py`` in this package is the chemical
descriptor, synchronized with ``Self_World/Rust/state/neurochemical.rs`` (the
18-chemical state vector) and ``Self_World/Rust/state/basal_forebrain.rs`` (the
A1 site-of-action mechanism — the math lives on the Rust side, the
words here). The daemon integrates its level with wake time, gated
by the sleep-wake network's stage; the phase classifier reads it for
Drowsy, and the A1 mechanism reads it to suppress this region's ACh.
Sleep *onset* itself is the network's LC firing below 4 Hz —
adenosine is the pressure signal, not the gate. The mind's voluntary
half is the self-sleep urge floor
(``SLEEP_URGE_ADENOSINE_FLOOR`` in ``brainstem/thresholds.py``,
consumed by ``basal_ganglia/volition.py``).


════════════════════════════════════════════════════════════════════════
MATHEMATICAL FOUNDATION: ACETYLCHOLINE AS UNCERTAINTY SIGNAL
════════════════════════════════════════════════════════════════════════

Yu & Dayan (2005, Neuron, "Uncertainty, neuromodulation, and
attention") separate two kinds of uncertainty. Expected uncertainty is
the known unreliability of prior knowledge in a stable environment, and
they propose acetylcholine as its signal. Unexpected uncertainty is a
change in the environment, and they propose norepinephrine as its
signal. Acetylcholine therefore sets how strongly a learner relies on
its prior against new evidence. The descriptor in
``acetylcholine.py`` covers the attention and encoding roles
described in its own module docstring; its parameters are synchronized
with ``Self_World/Rust/state/neurochemical.rs`` and ``Self_World/Rust/state/basal_forebrain.rs``
(the region's release equation, A1 inhibition, and uncertainty drive).

════════════════════════════════════════════════════════════════════════
HOMES
════════════════════════════════════════════════════════════════════════

Cortical and hippocampal acetylcholine (the chemical itself is shared
state in ``Self_World/Rust/state/neurochemical.rs``; ``brainstem`` owns the
PPT/LDT Ch5/Ch6 nuclei that feed the thalamic branch):
the acetylcholine system.

The homeostatic sleep signal (homed here alone): adenosine, the
process-S correlate whose best-characterized site of action is this
region's wake-active neurons.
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
    "acetylcholine",
    "adenosine",
]
