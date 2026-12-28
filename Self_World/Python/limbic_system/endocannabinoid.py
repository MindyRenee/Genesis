"""Endocannabinoid — retrograde signaling; activity-dependent synthesis.

════════════════════════════════════════════════════════════════════════
BIOLOGY
════════════════════════════════════════════════════════════════════════

Origin:
    Postsynaptic neurons — endocannabinoids are synthesized on
    demand by postsynaptic neurons when strongly activated by
    glutamate (excitation) or GABA (inhibition).

Projections:
    Retrograde — eCB travels from postsynaptic to presynaptic
    terminals, where it binds CB1 receptors to suppress
    neurotransmitter release. This is the canonical retrograde
    signaling mechanism (Kano et al., 2009).

Receptors:
    CB1 — Gi-coupled, abundant on presynaptic terminals.
        Primary central receptor.
    CB2 — immune system, less central.

No subtype differentiation modeled (default_receptor_subtypes = [1.0, 1.0]).


════════════════════════════════════════════════════════════════════════
DEFAULT BASELINE
════════════════════════════════════════════════════════════════════════

    baseline = 0.25

On-demand synthesis. eCB is produced when needed, not stored.
The baseline reflects tonic retrograde signaling.


════════════════════════════════════════════════════════════════════════
RECEPTOR ADAPTATION MULTIPLIER
════════════════════════════════════════════════════════════════════════

    multiplier = 1.0

CB1/CB2 receptor adaptation runs at the baseline reference rate
(same as glutamate's AMPA/NMDA). Retrograde CB1 signaling is
regulated mainly through on-demand ligand availability rather
than receptor trafficking.


════════════════════════════════════════════════════════════════════════
COUPLING: HOW OTHERS AFFECT ENDOCANNABINOID (matrix row 12)
════════════════════════════════════════════════════════════════════════

Index order: DA, SRT, NE, ACh, GABA, GLU, CORT, OXY, END, HIST,
ADN, BDNF, ECB, VP, CRH, OX, EPI, MEL

    Endocannabinoids are synthesized on demand from postsynaptic activity.
    DA (reward), GABA/GLU (neural activity), cortisol (stress
    dampening), and OX (Gq/11-coupled orexin receptors; Haj-Dahmane &
    Shen, 2005) all stimulate ECB release.

    DA   -> ECB: +0.10  (weak volume transmission.)
    GABA -> ECB: +0.10  (weak volume transmission.)
    GLU  -> ECB: +0.10  (weak volume transmission.)
    CORT -> ECB: +0.10  (rapid non-genomic HPA feedback; Evanson et al., 2010.)
    OX   -> ECB: +0.10  (orexin Gq/11-driven release; Haj-Dahmane & Shen, 2005.)
    SRT  -> ECB: 0.00   (no direct coupling)
    NE   -> ECB: 0.00   (no direct coupling)
    ACh  -> ECB: 0.00   (no direct coupling)
    OXY  -> ECB: 0.00   (no direct coupling)
    END  -> ECB: 0.00   (no direct coupling)
    HIST -> ECB: 0.00   (no direct coupling)
    ADN  -> ECB: 0.00   (no direct coupling)
    BDNF -> ECB: 0.00   (no direct coupling)
    VP   -> ECB: 0.00   (no direct coupling)
    CRH  -> ECB: 0.00   (no direct coupling)
    EPI  -> ECB: 0.00   (no direct coupling)
    MEL  -> ECB: 0.00   (no direct coupling)

════════════════════════════════════════════════════════════════════════
COUPLING: HOW ENDOCANNABINOID AFFECTS OTHERS (matrix column 12)
════════════════════════════════════════════════════════════════════════

    ECB -> DA :  +0.10  (weak volume transmission.)
    ECB -> SRT:  +0.10  (CB1 activation in dorsal raphe enhances 5-HT firing;
                         Gobbi et al., 2005; Haj-Dahmane & Shen, 2011.)
    ECB -> GABA:  -0.10  (depolarization-induced suppression of inhibition (DSI) and eCB-LTD.)
    ECB -> GLU:  -0.10  (depolarization-induced suppression of excitation (DSE) and eCB-LTD.)
    ECB -> CORT:  -0.10  (stress dampening — ECB suppresses cortisol.)
    ECB -> CRH:  -0.10  (stress reduction — ECB suppresses CRH.)
    ECB -> OX :  -0.10  (stress reduction — ECB suppresses orexin.)
    ECB -> NE :  0.00   (no direct coupling)
    ECB -> ACh:  0.00   (no direct coupling)
    ECB -> OXY:  0.00   (no direct coupling)
    ECB -> END:  0.00   (no direct coupling)
    ECB -> HIST:  0.00   (no direct coupling)
    ECB -> ADN:  0.00   (no direct coupling)
    ECB -> BDNF:  0.00   (no direct coupling)
    ECB -> VP :  0.00   (no direct coupling)
    ECB -> EPI:  0.00   (no direct coupling)
    ECB -> MEL:  0.00   (no direct coupling)

════════════════════════════════════════════════════════════════════════
SPECIAL DYNAMICS
════════════════════════════════════════════════════════════════════════

Activity-dependent synthesis:
    Endocannabinoids are synthesized on demand by postsynaptic
    neurons when strongly activated by glutamate (excitation) or
    GABA (inhibition). This is the canonical trigger for retrograde
    endocannabinoid signaling (Kano et al., 2009), providing a fast,
    local negative feedback that dampens both excitatory and
    inhibitory input.

    activity = eff_glu + eff_gaba
    synthesis = activity * ecb_activity_coupling * dt
    level += synthesis

    where ecb_activity_coupling = 0.01 (default)

    A highly active cortex can push eCB ~50% above its homeostatic
    baseline through retrograde feedback, producing a mild negative-
    feedback brake on excitation/inhibition.


════════════════════════════════════════════════════════════════════════
MATHEMATICAL FORMULAS
════════════════════════════════════════════════════════════════════════

Homeostatic force, effective level, coupling force, vesicular pool,
tonic/phasic, receptor adaptation, baseline adaptation: same
general formulas as dopamine.py.

Activity-dependent synthesis:
    activity = eff_glu + eff_gaba
    synthesis = activity * ecb_activity_coupling * dt
    level += synthesis
    where ecb_activity_coupling = 0.01 (default)


════════════════════════════════════════════════════════════════════════
CIRCADIAN MODULATION
════════════════════════════════════════════════════════════════════════

    modifier = 1.0 (no circadian modulation)


════════════════════════════════════════════════════════════════════════
BRAIN WAVE COUPLING
════════════════════════════════════════════════════════════════════════

    Endocannabinoid -> theta (relaxation, retrograde feedback)


════════════════════════════════════════════════════════════════════════
ROLE IN EMERGENT PHASES
════════════════════════════════════════════════════════════════════════

No direct role in emergent phase computation. eCB's role is
modulatory — it provides retrograde feedback that stabilizes
neural activity, indirectly supporting all phases.


════════════════════════════════════════════════════════════════════════
APPLICATION IN GENESIS
════════════════════════════════════════════════════════════════════════

There is no per-chemical impulse clamp: ``neuro_impulse`` delivers
the magnitude the sender asks for (attenuated by the vesicular
release pool, clipped only by the level velocity limit and the
global [0, 1] level clamp). Endocannabinoid is not one of the
hypothalamic peptides, so the wave→chemical transduction channel
does not drive it.

Python modules that send eCB impulses:
    - limbic_system/emotional_regulator.py: +0.02 when body
      temperature is falling (temp_trend < −0.15, a settling
      signal); +0.03·scale in the calming cascade
    - Self_World/Rust/state/neurochemical.rs: on-demand synthesis coupled to
      neural activity (activity_coupling = 0.01) — the retrograde
      feedback the origin field describes

Python modules that read eCB:
    - limbic_system/emotion.py: maps to EmotionalState (all 18
      chemicals feed the state vector)
    - limbic_system/emotional_regulator.py: homeostatic regulation
    - Inner_World/Python/brain_waves.py: theta-band gain
      (_ECB_THETA_GAIN = 0.5 above baseline; eCB is not part of
      the gamma E/I computation)
    - Self_World/Rust/state/neurochemical.rs: coupling matrix, activity-dependent
      synthesis, and the vesicular/impulse pathway

Typical impulse scenarios:
    - Cooling body: +0.02 (emotional_regulator)
    - Calming cascade: +0.03·scale (emotional_regulator)
"""

from __future__ import annotations

from dataclasses import dataclass

from Self_World.Python.genesis_client.protocol import CHEM_ENDOCANNABINOID

__all__ = ["CHEM_ENDOCANNABINOID", "Endocannabinoid"]


@dataclass(frozen=True, slots=True)
class Endocannabinoid:
    """Endocannabinoid — retrograde signaling; activity-dependent synthesis.

    Level is fractional receptor occupancy on the
    physiological band ≈0.02–0.91 — never a normalized 0–1
    fraction.

    All values synchronized with Self_World/Rust/neurochemical/endocannabinoid.rs
    (this chemical's math — occupancy, concentration, physiological
    bounds) and Self_World/Rust/state/neurochemical.rs (the shared
    dynamics).
    """

    index: int = CHEM_ENDOCANNABINOID
    name: str = "endocannabinoid"
    baseline: float = 0.25
    receptor_adaptation_multiplier: float = 1.0
    receptor_subtypes: tuple[str, str] = ("CB1", "CB2")
    receptor_subtype_balance: tuple[float, float] = (1.0, 1.0)
    origin: tuple[str, ...] = ("postsynaptic neurons (on-demand)",)
    projections: tuple[str, ...] = ("retrograde (postsynaptic -> presynaptic)",)
    receptors: tuple[str, ...] = ("CB1", "CB2")
    circadian_modifier: str = "1.0 (no circadian modulation)"
    role: str = "retrograde signaling, DSI/DSE, activity feedback"
    activity_coupling: float = 0.01
