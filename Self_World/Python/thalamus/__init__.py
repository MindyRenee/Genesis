"""Thalamus — the relay, gate, and rhythm generator of the brain.

════════════════════════════════════════════════════════════════════════
ANATOMY AND FUNCTION
════════════════════════════════════════════════════════════════════════

The thalamus relays many ascending sensory and motor pathways and
participates in cortical communication. It is not the route of all
cortico-cortical traffic or all ascending arousal input. Through the
thalamic reticular nucleus (TRN) it gates relay activity. Thalamocortical
loops generate sleep spindles and interact with cortical slow waves
and alpha rhythms; cortical and hippocampal rhythms are not generated
exclusively by the thalamus.

Key structures:
    - Relay nuclei (LGN, MGN, VPL, pulvinar) — thalamocortical (TC)
      projection neurons carrying driver signals to cortex.
    - Thalamic reticular nucleus (TRN) — a thin GABAergic shell
      surrounding the relay. Every thalamocortical and
      corticothalamic axon gives collaterals to TRN; TRN's only
      output is inhibition back onto TC relay cells.
    - Higher-order nuclei (pulvinar, mediodorsal) — relay
      cortico-cortical communication rather than sensory input.

Key functions:
    - Relay (first-order: driver input -> cortex; higher-order:
      cortico-thalamo-cortical loops — Sherman & Guillery)
    - Attentional gating (TRN selects which channels reach cortex)
    - Rhythm generation (spindles, slow oscillations, alpha)
    - Cognitive broadcast (thalamocortical ignition — the workspace
      relay)
    - Sleep-state implementation (the TC membrane voltage is set by
      brainstem neuromodulators; below threshold the loop spindles)


════════════════════════════════════════════════════════════════════════
MATHEMATICAL FOUNDATION: TRN ATTENTIONAL GATING
════════════════════════════════════════════════════════════════════════

Crick's "searchlight hypothesis" (1984) proposed the TRN as the
substrate of selective attention: because TRN neurons are inhibitory
and topographically organized, they can selectively suppress
thalamic relay channels — an inhibitory spotlight.

The circuit motif:

    cortex  ──(glutamate, collaterals)──>  TRN
    TC cell ──(glutamate, collaterals)──>  TRN
    TRN     ──(GABA)──────────────────>  TC cell

Both forward (TC->TRN) and feedback (cortex->TRN) excitation
converge on the same inhibitory neurons, so gating is competitive:
channels that drive TRN hardest suppress their neighbors.

Computational findings (Halassa lab; Schmitt et al., Nature 2017;
bioRxiv 2020.09.16.300749):
    - Top-down (prefrontal) input onto TRN regulates thalamic GAIN
      more effectively than direct input onto TC cells — attention
      works by biasing the gate, not the relay.
    - TC cells lack recurrent excitation, which makes top-down and
      bottom-up signals separable in the response geometry — the
      gate can tell "cortex asked for this" from "the world sent
      this."
    - Amygdala -> TRN projection (John et al., PLOS Comp. Biol.
      2016, "Emotional Gatekeeper"): affective salience gets a
      private line to the attention gate — emotionally charged
      input can seize or suppress channels.

Rate-model form (linear-threshold mesoscale model, Nozari et al.,
arXiv:2201.00850): each subnetwork's activity obeys

    τ dx/dt = -x + [ W x + u ]+      (linear-threshold dynamics)

and selective inhibition/recruitment is provably achievable by
feedback+feedforward control through the thalamic node — the
relay is a control point, not a wire.


════════════════════════════════════════════════════════════════════════
MATHEMATICAL FOUNDATION: SLEEP SPINDLES AND K-COMPLEXES
════════════════════════════════════════════════════════════════════════

When the brainstem withdraws arousal drive (see ``brainstem/``), TC
membrane voltage hyperpolarizes and the thalamic circuit flips into
oscillation:

    RE (reticular) burst
        -> GABA_A/GABA_B IPSPs in TC relay cells
        -> hyperpolarization DEINACTIVATES the low-threshold
           T-type Ca2+ current I_T
        -> post-inhibitory rebound: TC cells fire a burst
        -> TC burst re-excites RE
        -> repeat at 12-15 Hz, amplitude waxing then waning

That is a sleep spindle — the signature of N2 sleep, generated
entirely by the RE<->TC loop (Destexhe, Contreras & Steriade).
Conductance-based models implement it with Hodgkin-Huxley kinetics:
I_RE = I_Na + I_K + I_KL + I_T; the T-current is the pacemaker.

K-complexes: Mak-McClure et al. (PLOS Comp. Biol. 2015) showed in a
conductance-based thalamocortical model that KCs are cortical
downstates produced by *disruption* of thalamic spindling — a focal
prefrontal depolarization recruits RE, depolarization inactivates
I_T, spindling collapses, TC drive to cortex drops abruptly, and
cortex falls silent. The same mechanism is evoked by sensory stimuli
during sleep — which is why a sound in the night can produce a
K-complex rather than waking.

Slow oscillation / spindle coupling: cross-frequency models (PLOS
Comp. Biol. 2022; Frontiers 2022) show cortical DOWN states open a
"window of opportunity" in which the thalamic node spindles, and
spindles can trigger DOWN->UP transitions — the mechanism that
nests spindles inside slow waves during memory consolidation.


════════════════════════════════════════════════════════════════════════
RELAY MODES: DRIVER AND MODULATOR
════════════════════════════════════════════════════════════════════════

Sherman & Guillery's classification:
    - First-order relays receive subcortical *driver* input:
      retina -> LGN -> V1; auditory brainstem -> inferior colliculus
      -> MGN -> A1.
    - Higher-order relays receive cortical layer-5 *driver* input
      for cortex -> thalamus -> cortex communication. Layer-6
      corticothalamic feedback is modulatory. Direct corticocortical
      pathways coexist with these transthalamic pathways.

Cognitive broadcast: in Global Neuronal Workspace terms, ignition
of a representation involves widespread thalamocortical
recruitment — the higher-order nuclei are the physical fan-out of
the workspace broadcast.


════════════════════════════════════════════════════════════════════════
ANATOMICAL BOUNDARIES
════════════════════════════════════════════════════════════════════════

    - Brainstem (``brainstem/``): the ARAS sets TC membrane voltage
      and thereby the relay/oscillate mode switch. PGO waves are
      generated in the pons and RELAYED through the relay (LGN)
      to occipital cortex.
    - Occipital subsystem: LGN -> V1 is the canonical first-order relay.
    - Parietal subsystem: attention.py's top-down biasing is the cortical
      command; the TRN is its thalamic effector.
    - Frontal subsystem: the workspace broadcast is prefrontal-driven but
      physically relayed through higher-order thalamic nuclei.
    - Temporal subsystem: MGN -> A1 auditory relay; anterior thalamic
      nuclei participate in the Papez memory circuit. Mediodorsal
      thalamus participates in distinct prefrontal and limbic loops.


════════════════════════════════════════════════════════════════════════
MODULE ORGANIZATION
════════════════════════════════════════════════════════════════════════

The relay's functions are implemented by modules in this package and
by multi-subsystem modules in the sleep package / other regions:

    from brain_waves import BrainWave, BrainWaveState

Modules:

    (thalamus/) brain_waves.py — the thalamocortical rhythm layer

    BrainWave, BrainWaveState, assess_brain_waves
        A modeled whole-brain band model, not a thalamic source
        model. Sigma spindles are thalamocortical; cortical slow waves
        and hippocampal theta/gamma coupling have distinct generators.
    GammaSynchrony, compute_gamma_synchrony
        Gamma binding — thalamocortical coherence during attended
        processing.
    ThetaGammaCoupling, compute_theta_gamma_coupling
        Cross-frequency coupling — memory encoding rhythm.
    SleepStageSignature
        The spectral fingerprint used to classify the sleep stages
        the brainstem switches between.

    (sleep package — thalamocortical events)

    SleepSpindle
        The RE<->TC rebound loop event — N2 signature, memory
        consolidation window.
    KComplex
        The cortically-induced spindling disruption — the isolated
        downstate that protects sleep.

    (frontal_lobe/) global_workspace.py — the broadcast relay

    GlobalWorkspace, WorkspaceItem, WorkspaceModule
        Dehaene's workspace — the higher-order thalamic nuclei are
        the physical fan-out of ignition. Also used by
        frontal_lobe (the PFC is the primary broadcaster; the
        relay is the wire).

Referenced but homed elsewhere:

    (parietal_lobe/) attention.py
        The parietal-prefrontal attention system. The TRN gating it
        exercises is documented here; the module itself is
        homed in parietal_lobe.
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
    "events",
    "relay",
]
