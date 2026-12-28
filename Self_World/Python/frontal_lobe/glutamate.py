"""Glutamate — primary excitatory neurotransmitter; drives cortical activity.

════════════════════════════════════════════════════════════════════════
BIOLOGY
════════════════════════════════════════════════════════════════════════

Origin:
    Cortical pyramidal neurons (ubiquitous)
    Thalamic relay neurons

Projections:
    Throughout the brain. Glutamate is the brain's main excitatory
    neurotransmitter, present in the majority of all synapses.

Receptors:
    NMDA — voltage-gated, Ca2+ permeable, slow. Key for LTP/LTD.
        Blocked by Mg2+ at rest, requires depolarization to open.
    AMPA — fast Na+/K+ channel, primary EPSC.
    Kainate — fast, less common.
    Metabotropic (mGluR1-8) — Gq/Gi-coupled, modulatory.

No subtype differentiation modeled (default_receptor_subtypes = [1.0, 1.0]).


════════════════════════════════════════════════════════════════════════
DEFAULT BASELINE
════════════════════════════════════════════════════════════════════════

    baseline = 0.60

~2 µM extracellular. Main excitatory transmitter, highest
concentration. The GLU/GABA balance is the primary E/I axis.


════════════════════════════════════════════════════════════════════════
RECEPTOR ADAPTATION MULTIPLIER
════════════════════════════════════════════════════════════════════════

    multiplier = 1.0

Glutamate receptors are the baseline reference for adaptation rate.


════════════════════════════════════════════════════════════════════════
COUPLING: HOW OTHERS AFFECT GLUTAMATE (matrix row 5)
════════════════════════════════════════════════════════════════════════

Index order: DA, SRT, NE, ACh, GABA, GLU, CORT, OXY, END, HIST,
ADN, BDNF, ECB, VP, CRH, OX, EPI, MEL

    DA   -> GLU: +0.10  (weak volume transmission.)
    SRT  -> GLU: -0.10  (weak volume transmission.)
    NE   -> GLU: +0.10  (weak volume transmission.)
    ACh  -> GLU: +0.10  (weak volume transmission.)
    GABA -> GLU: -0.30  (THE primary inhibitory brake. Strongest
                        coupling in the matrix. GABA is the brain's
                        main mechanism for controlling glutamatergic
                        excitation. Glutamate is ~1000x more
                        concentrated than monoamines.)
    OXY  -> GLU: -0.10  (weak volume transmission.)
    END  -> GLU: -0.10  (weak volume transmission.)
    HIST -> GLU: +0.10  (weak volume transmission.)
    BDNF -> GLU: +0.10  (weak volume transmission.)
    ECB  -> GLU: -0.10  (weak volume transmission.)
    OX   -> GLU: +0.10  (weak volume transmission.)
    EPI  -> GLU: +0.10  (weak volume transmission.)
    MEL  -> GLU: -0.10  (weak volume transmission.)
    CORT -> GLU: 0.00   (no direct coupling)
    ADN  -> GLU: 0.00   (no direct coupling)
    VP   -> GLU: 0.00   (no direct coupling)
    CRH  -> GLU: 0.00   (no direct coupling)

════════════════════════════════════════════════════════════════════════
COUPLING: HOW GLUTAMATE AFFECTS OTHERS (matrix column 5)
════════════════════════════════════════════════════════════════════════

    GLU -> DA :  +0.10  (VTA glutamate input drives DA.)
    GLU -> SRT:  +0.10  (weak volume transmission.)
    GLU -> NE :  +0.10  (weak volume transmission.)
    GLU -> ACh:  +0.10  (weak volume transmission.)
    GLU -> GABA:  +0.10  (activity-driven feedback inhibition — when
    GLU rises, it drives GABAergic interneurons to fire, providing automatic gain control.
                         This is the core E/I balance mechanism.)
    GLU -> END:  -0.10  (weak volume transmission.)
    GLU -> HIST:  +0.10  (weak volume transmission.)
    GLU -> BDNF:  +0.10  (trophic support.)
    GLU -> ECB:  +0.10  (neural activity stimulates eCB synthesis.)
    GLU -> OX :  +0.10  (weak volume transmission.)
    GLU -> EPI:  +0.10  (weak volume transmission.)
    GLU -> CORT:  0.00   (no direct coupling)
    GLU -> OXY:  0.00   (no direct coupling)
    GLU -> ADN:  0.00   (no direct coupling)
    GLU -> VP :  0.00   (no direct coupling)
    GLU -> CRH:  0.00   (no direct coupling)
    GLU -> MEL:  0.00   (no direct coupling)

════════════════════════════════════════════════════════════════════════
SPECIAL DYNAMICS
════════════════════════════════════════════════════════════════════════

GABA disinhibition target:
    When GABA is very high (>0.8) AND ACh is high (>0.6), GABA
    interneurons inhibit other GABA interneurons, disinhibiting
    glutamate. Glutamate is the target of this disinhibition.

    if gaba_eff > 0.8 and ach_eff > 0.6:
        disinhibition = (gaba_eff - 0.8) * (ach_eff - 0.6) * 0.5
        glutamate_level += disinhibition * dt

Endocannabinoid synthesis trigger:
    Glutamate activity drives endocannabinoid synthesis. eCB is
    produced on demand by postsynaptic neurons when strongly
    activated by glutamate (excitation) or GABA (inhibition).

    activity = eff_glu + eff_gaba
    synthesis = activity * ecb_activity_coupling * dt

EAAT uptake (astrocytic clearance):
    Astrocytic EAAT1/2 transport clears >90% of released glutamate
    from the extracellular space (Danbolt 2001), keeping ambient
    concentrations tightly clamped. Applied to the EXCESS above the
    homeostatic baseline only — the homeostatic pull already encodes
    the glutamate–glutamine cycle's resynthesis at rest, so
    degrading the absolute level would double-count clearance.

    glu_excess = max(0, level - homeostatic_baseline)
    decay_factor = (1 - GLUTAMATE_EAAT_RATE)^dt_scale   # 0.02
    level -= glu_excess * (1 - decay_factor)

GAD drain (GABA precursor consumption):
    GABA is synthesized stoichiometrically from glutamate by
    glutamic acid decarboxylase — GAD67 constitutively (~90% of
    basal synthesis), GAD65 activity-dependently at terminals
    (Soghomonian & Martin 1998). A GABA pool driven above baseline
    therefore draws ambient glutamate down. The gate is GABA's
    EFFECTIVE level (receptor-weighted signaling), not the raw
    pool — desensitized overproduction does not drain glutamate.

    gaba_excess = max(0, eff_gaba - gaba_baseline)
    level -= GLUTAMATE_GAD_RATE * gaba_excess * dt   # 0.10


════════════════════════════════════════════════════════════════════════
MATHEMATICAL FORMULAS
════════════════════════════════════════════════════════════════════════

Homeostatic force, effective level, coupling force, vesicular pool,
tonic/phasic, receptor adaptation, baseline adaptation: same
general formulas as dopamine.py.

EAAT uptake (excess-only, per tick):
    glu_excess = max(0, level - homeostatic_baseline)
    level -= glu_excess * (1 - (1 - GLUTAMATE_EAAT_RATE)^dt_scale)
    where GLUTAMATE_EAAT_RATE = 0.02

GAD drain (GABA-synthesis demand):
    gaba_excess = max(0, eff_gaba - gaba_baseline)
    level -= GLUTAMATE_GAD_RATE * gaba_excess * dt
    where GLUTAMATE_GAD_RATE = 0.10


════════════════════════════════════════════════════════════════════════
CIRCADIAN MODULATION
════════════════════════════════════════════════════════════════════════

    modifier = 1.0 (no circadian modulation)


════════════════════════════════════════════════════════════════════════
BRAIN WAVE COUPLING
════════════════════════════════════════════════════════════════════════

    Glutamate -> gamma (active cortical processing)
    High GLU + high ACh -> gamma (attention)


════════════════════════════════════════════════════════════════════════
ROLE IN EMERGENT PHASES
════════════════════════════════════════════════════════════════════════

Valence equation:
    valence = DA*0.25 + SRT*0.25 + OXY*0.10 + END*0.15 + NE*0.10
            - CORT*0.35 - glu_excess*0.15 + DA*SRT*0.10
    where glu_excess = max(0, GLU - 0.70)
    (glutamate excess > 0.70 contributes -0.15 — models
    excitotoxicity-adjacent agitation from excess excitatory drive)


════════════════════════════════════════════════════════════════════════
APPLICATION IN GENESIS
════════════════════════════════════════════════════════════════════════

There is no per-chemical impulse clamp: ``neuro_impulse`` delivers
the magnitude the sender asks for (attenuated by the vesicular
release pool, clipped only by the level velocity limit and the
global [0, 1] level clamp). Glutamate is not one of the
hypothalamic peptides, so the wave→chemical transduction channel
does not drive it.

Python modules that send glutamate impulses:
    - limbic_system/emotional_regulator.py: −0.04 calming
      overstimulation (positive-valence high arousal — top-down
      executive calming), −0.02·scale in the calming cascade

Python modules that read glutamate:
    - limbic_system/emotion.py: maps to EmotionalState (glu_excess
      > 0.70 contributes −0.15 valence — the excitotoxicity-
      adjacent agitation term)
    - limbic_system/emotional_regulator.py: homeostatic regulation,
      _EXCITED_ARM arousal composite
    - Inner_World/Python/brain_waves.py: glutamate level feeds the gamma
      band E/I computation (excitatory drive term)
    - Self_World/Python/sleep/inner_life.py: carried in the emotional tag
      vector
    - Self_World/Rust/state/neurochemical.rs: valence/arousal equations, GABA
      disinhibition coupling (high GABA + high ACh → small positive
      GLU coupling), coupling matrix

Typical impulse scenarios:
    - Calming overstimulation: −0.04 (emotional_regulator)
    - Calming cascade: −0.02·scale (emotional_regulator)
"""

from __future__ import annotations

from dataclasses import dataclass

from Self_World.Python.genesis_client.protocol import CHEM_GLUTAMATE

__all__ = ["CHEM_GLUTAMATE", "Glutamate"]


@dataclass(frozen=True, slots=True)
class Glutamate:
    """Glutamate — primary excitatory neurotransmitter.

    Level is fractional receptor occupancy on the
    physiological band ≈0.09–0.75 — even suppressed, residual excitatory tone remains — never a normalized 0–1
    fraction.

    All values synchronized with Self_World/Rust/neurochemical/glutamate.rs
    (this chemical's math — occupancy, concentration, physiological
    bounds) and Self_World/Rust/state/neurochemical.rs (the shared
    dynamics).
    """

    index: int = CHEM_GLUTAMATE
    name: str = "glutamate"
    baseline: float = 0.60
    receptor_adaptation_multiplier: float = 1.0
    receptor_subtypes: tuple[str, str] = ("NMDA", "AMPA")
    receptor_subtype_balance: tuple[float, float] = (1.0, 1.0)
    origin: tuple[str, ...] = ("cortical pyramidal neurons", "relay")
    projections: tuple[str, ...] = ("throughout brain",)
    receptors: tuple[str, ...] = ("NMDA", "AMPA", "kainate", "mGluR1-8")
    circadian_modifier: str = "1.0 (no circadian modulation)"
    role: str = "primary excitation, E/I balance, cortical activity"
