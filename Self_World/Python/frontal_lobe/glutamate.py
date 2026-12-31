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

Index order: DA, SRT, NE, ACh, GABA, GLU, CORT, OXY, END,
HIST, ADN, BDNF, ECB, VP, CRH, OX, EPI, MEL

    coupling_matrix[5][j] — how source j influences glutamate.
    Deviation-gated: only sources ABOVE baseline couple (negative
    deviations clamp at -AUTORECEPTOR_THRESHOLD); suprathreshold
    gain 2.0; Hill level gate (n=2, EC50=baseline); state-dependent
    gain clamp [0.7, 1.3]; scaled by COUPLING_SCALE = 0.15.
    Weights are literature tiers: ±0.05 weak, ±0.10 moderate,
    ±0.15 strong, ±0.20 dominant, ±0.30 axis-defining.

    DA   -> GLU : -0.10  (D2R on corticostriatal terminals presynaptically
                          inhibits GLU release ~50% (Maura et al., 1988;
                          Bamford et al., 2004).)
    SRT  -> GLU : +0.10  (5-HT2A raises glutamatergic EPSCs on PFC L5
                          pyramidal cells (Aghajanian & Marek, Brain Res 1999;
                          Béïque et al., PNAS 2007).)
    NE   -> GLU : +0.10  (α1-adrenoceptor induces EPSCs in PFC L5 pyramidal
                          cells — parallels 5-HT2A (Marek & Aghajanian, JPET
                          1999).)
    ACh  -> GLU : +0.10  (nicotinic/muscarinic presynaptic facilitation of
                          glutamate release.)
    GABA -> GLU : -0.30  (dominant feedforward/feedback inhibition of
                          pyramidal output — the E/I brake; the strongest
                          coupling in the matrix.)
    CORT -> GLU : +0.05  (acute glucocorticoid non-genomic rise in glutamate
                          release probability (Karst & Joëls).)
    OXY  -> GLU : -0.10  (OTR → interneuron GABA → GABAB suppresses excitatory
                          transmission (lateral amygdala; J Neurophysiol
                          2020).)
    END  -> GLU : -0.10  (MOR presynaptically inhibits glutamate release (PAG,
                          some forebrain; Vaughan & Christie, 1997).)
    HIST -> GLU : +0.05  (H1 excitatory on pyramidal neurons countered by H3
                          heteroreceptor inhibition of GLU release — net small
                          (Haas & Panula, 2003).)
    ADN  -> GLU : -0.15  (A1R strongly inhibits evoked glutamate release
                          presynaptically across cortex/hippocampus/spinal
                          cord (Correia-de-Sá et al.; Latini & Pedata).)
    BDNF -> GLU : +0.10  (BDNF enhances glutamate release/AMPAR transmission
                          (Lessmann; Carvalho et al.).)
    ECB  -> GLU : -0.15  (CB1 DSE presynaptic glutamate suppression (Kano et
                          al., Physiol Rev 2009; Kofalvi, EJN 2007).)
    VP   -> GLU : +0.00  (no documented direct coupling.)
    CRH  -> GLU : +0.05  (CRF increases sEPSC frequency/presynaptic glutamate
                          release (CeA; Silberman lab).)
    OX   -> GLU : +0.10  (orexins increase presynaptic glutamate release
                          probability (VTA; Borgland et al., EJN 2008).)
    EPI  -> GLU : +0.10  (β-adrenergic/catecholamine enhancement of
                          presynaptic glutamate release (CeA; Silberman).)
    MEL  -> GLU : -0.10  (melatonin reduces glutamate release/excitability.)
════════════════════════════════════════════════════════════════════════
COUPLING: HOW GLUTAMATE AFFECTS OTHERS (matrix column 5)
════════════════════════════════════════════════════════════════════════

Index order: DA, SRT, NE, ACh, GABA, GLU, CORT, OXY, END,
HIST, ADN, BDNF, ECB, VP, CRH, OX, EPI, MEL

    coupling_matrix[j][5] — how glutamate influences target j.
    Deviation-gated: only sources ABOVE baseline couple (negative
    deviations clamp at -AUTORECEPTOR_THRESHOLD); suprathreshold
    gain 2.0; Hill level gate (n=2, EC50=baseline); state-dependent
    gain clamp [0.7, 1.3]; scaled by COUPLING_SCALE = 0.15.
    Weights are literature tiers: ±0.05 weak, ±0.10 moderate,
    ±0.15 strong, ±0.20 dominant, ±0.30 axis-defining.

    GLU  -> DA  : +0.15  (NMDA/AMPA drive of VTA DA burst firing (Chergui,
                          1993; Overton & Clark, 1997).)
    GLU  -> SRT : +0.15  (ionotropic glutamate excites DRN 5-HT neurons
                          (Levine & Jacobs, 1992).)
    GLU  -> NE  : +0.15  (PGi glutamate is the major fast excitatory drive to
                          LC (Ennis & Aston-Jones, 1988).)
    GLU  -> ACh : +0.15  (intra-BF kainate/AMPA drives cortical ACh release;
                          glutamatergic tone required for evoked release
                          (Fadel/Moore).)
    GLU  -> GABA: +0.15  (ionotropic excitation drives interneuron
                          firing/release — activity-dependent feedback
                          inhibition, the core E/I gain-control mechanism.)
    GLU  -> CORT: +0.00  (no documented direct effect — acts upstream via
                          CRH→ACTH.)
    GLU  -> OXY : +0.20  (glutamate is THE excitatory driver of OT burst
                          firing/release — AMPA-mediated, synergizes with NE
                          (Parker & Crowley, Endocrinology 1993).)
    GLU  -> END : +0.05  (glutamatergic input to arcuate POMC neurons is
                          excitatory — weak.)
    GLU  -> HIST: +0.10  (excitatory drive to TMN.)
    GLU  -> ADN : +0.00  (level owned by the dedicated sleep-pressure
                          mechanism (Process-S accumulation + glymphatic
                          clearance); no chemical in the set gates adenosine
                          release directly.)
    GLU  -> BDNF: +0.15  (canonical driver: activity-dependent BDNF
                          expression/secretion via NMDA/AMPA/mGluR → Ca²⁺ →
                          CaMK/MAPK/CREB (promoter IV).)
    GLU  -> ECB : +0.15  (group I mGluR (Gq) → PLC → 2-AG via DAGLα; NMDA Ca²⁺
                          → AEA — best-documented chemical trigger (Jung et
                          al., 2005/2007).)
    GLU  -> VP  : +0.15  (glutamate is the dominant excitatory afferent to
                          SON/PVN magnocellular neurons; drives AVP release
                          during osmotic challenge (PMC3852704).)
    GLU  -> CRH : +0.15  (glutamate is the dominant fast excitatory drive to
                          PVN CRH neurons.)
    GLU  -> OX  : +0.15  (glutamatergic excitation of orexin neurons — arousal
                          drive.)
    GLU  -> EPI : +0.10  (excitatory drive to preganglionic sympathetic
                          neurons.)
    GLU  -> MEL : +0.00  (no documented direct coupling.)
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
            - cort_stress*0.35*(1 - SRT_STRESS_BUFFER*srt_excess)
            - glu_excess*0.15 + DA*SRT*0.10
    (cort_stress drag is damped by elevated serotonin — the 5-HT1A
    defensive-system buffer on aversive affect; see
    state/neurochemical.rs SEROTONIN_STRESS_BUFFER)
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
    physiological band ≈0.09–0.75 — even suppressed, residual
    excitatory tone remains — never a normalized 0–1 fraction.

    All values synchronized with Self_World/Rust/neurochemical/glutamate.rs
    (this chemical's math — occupancy, concentration, physiological
    bounds) and Self_World/Rust/state/neurochemical.rs (the shared
    dynamics).
    """

    index: int = CHEM_GLUTAMATE
    name: str = "glutamate"
    baseline: float = 0.60
    receptor_adaptation_multiplier: float = 1.0  # noqa: V107 — wired via chemistry.describe() (_optional_fields)
    receptor_subtypes: tuple[str, str] = ("NMDA", "AMPA")  # noqa: V107 — wired via chemistry.describe() (_optional_fields)
    receptor_subtype_balance: tuple[float, float] = (1.0, 1.0)  # noqa: V107 — wired via chemistry.describe() (_optional_fields)
    origin: tuple[str, ...] = ("cortical pyramidal neurons", "relay")
    projections: tuple[str, ...] = ("throughout brain",)  # noqa: V107 — wired via chemistry.describe() (_optional_fields)
    receptors: tuple[str, ...] = ("NMDA", "AMPA", "kainate", "mGluR1-8")  # noqa: V107 — wired via chemistry.describe() (_optional_fields)
    circadian_modifier: str = "1.0 (no circadian modulation)"  # noqa: V107 — wired via chemistry.describe() (_optional_fields)
    role: str = "primary excitation, E/I balance, cortical activity"
