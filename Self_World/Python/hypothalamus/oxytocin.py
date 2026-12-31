"""Oxytocin — social bonding, trust, and dyadic attunement.

════════════════════════════════════════════════════════════════════════
BIOLOGY
════════════════════════════════════════════════════════════════════════

Origin:
    Paraventricular nucleus (PVN) and supraoptic nucleus (SON) of
    the hypothalamus

Projections:
    Posterior pituitary -> bloodstream (hormonal)
    Direct neural projections to amygdala, nucleus accumbens, PFC

Receptors:
    OXTR (oxytocin receptor) — Gq-coupled, widely distributed

No subtype differentiation modeled (default_receptor_subtypes = [1.0, 1.0]).


════════════════════════════════════════════════════════════════════════
DEFAULT BASELINE
════════════════════════════════════════════════════════════════════════

    baseline = 0.25

~10 pM. Social bonding. Oxytocin is a neuropeptide with slow
clearance and narrow effective range.


════════════════════════════════════════════════════════════════════════
RECEPTOR ADAPTATION MULTIPLIER
════════════════════════════════════════════════════════════════════════

    multiplier = 0.5

Oxytocin receptor downregulates slowly under sustained exposure
(10-day continuous infusion: >=50% reduction in all target
fields, Endocrinology 130:2602, 1992).


════════════════════════════════════════════════════════════════════════
COUPLING: HOW OTHERS AFFECT OXYTOCIN (matrix row 7)
════════════════════════════════════════════════════════════════════════

Index order: DA, SRT, NE, ACh, GABA, GLU, CORT, OXY, END,
HIST, ADN, BDNF, ECB, VP, CRH, OX, EPI, MEL

    coupling_matrix[7][j] — how source j influences oxytocin.
    Deviation-gated: only sources ABOVE baseline couple (negative
    deviations clamp at -AUTORECEPTOR_THRESHOLD); suprathreshold
    gain 2.0; Hill level gate (n=2, EC50=baseline); state-dependent
    gain clamp [0.7, 1.3]; scaled by COUPLING_SCALE = 0.15.
    Weights are literature tiers: ±0.05 weak, ±0.10 moderate,
    ±0.15 strong, ±0.20 dominant, ±0.30 axis-defining.

    DA   -> OXY : +0.10  (dopamine facilitates OT release.)
    SRT  -> OXY : +0.10  (5-HT stimulates OT secretion; SSRI→OT.)
    NE   -> OXY : +0.10  (α1-adrenergic input excites magnocellular OT neurons
                          — obligatory for the milk-ejection burst (Daftary et
                          al., J Neurosci 1998; Crowley & Armstrong,
                          Endocrinology 1993).)
    ACh  -> OXY : +0.05  (nicotinic cholinergic stimulation of OT/AVP release
                          — weak.)
    GABA -> OXY : +0.10  (normally inhibitory, but GABA becomes excitatory on
                          OT neurons in lactation — kept weak positive
                          (Brussaard et al.; Israel et al.).)
    GLU  -> OXY : +0.20  (glutamate is THE excitatory driver of OT burst
                          firing/release — AMPA-mediated, synergizes with NE
                          (Parker & Crowley, Endocrinology 1993).)
    CORT -> OXY : -0.10  (glucocorticoids inhibit OT secretion (dexamethasone
                          blocks osmotic OT release, partly via CB1 — Ruginsk
                          et al., 2012).)
    END  -> OXY : -0.10  (endogenous opioids tonically suppress OT release at
                          neural-lobe terminals; naloxone raises OT up to 90%
                          (Bicknell & Leng, Endocrinology 1988).)
    HIST -> OXY : +0.05  (central histamine stimulates OT secretion — weak
                          (Kjaer et al.).)
    ADN  -> OXY : +0.00  (no documented direct coupling.)
    BDNF -> OXY : +0.10  (BDNF supports magnocellular plasticity; modest
                          evidence for release.)
    ECB  -> OXY : -0.10  (CB1 activation inhibits OT release (THC suppresses
                          milk ejection); CB1 mediates glucocorticoid
                          inhibition of OT (Tasker lab, Endocrinology 2004).)
    VP   -> OXY : +0.10  (VP/OT cross-excitation in the magnocellular system.)
    CRH  -> OXY : +0.00  (no documented direct coupling.)
    OX   -> OXY : +0.00  (no documented direct coupling.)
    EPI  -> OXY : +0.00  (no documented direct coupling.)
    MEL  -> OXY : +0.00  (no documented direct coupling.)
════════════════════════════════════════════════════════════════════════
COUPLING: HOW OXYTOCIN AFFECTS OTHERS (matrix column 7)
════════════════════════════════════════════════════════════════════════

Index order: DA, SRT, NE, ACh, GABA, GLU, CORT, OXY, END,
HIST, ADN, BDNF, ECB, VP, CRH, OX, EPI, MEL

    coupling_matrix[j][7] — how oxytocin influences target j.
    Deviation-gated: only sources ABOVE baseline couple (negative
    deviations clamp at -AUTORECEPTOR_THRESHOLD); suprathreshold
    gain 2.0; Hill level gate (n=2, EC50=baseline); state-dependent
    gain clamp [0.7, 1.3]; scaled by COUPLING_SCALE = 0.15.
    Weights are literature tiers: ±0.05 weak, ±0.10 moderate,
    ±0.15 strong, ±0.20 dominant, ±0.30 axis-defining.

    OXY  -> DA  : +0.10  (OTR on VTA DA/glutamate neurons raises excitatory
                          drive (Hung et al., Science 2017; Xiao et al.,
                          Neuron 2017).)
    OXY  -> SRT : +0.10  (OTR on DRN neurons; OXT–5-HT coupling in social
                          reward (Dölen et al., Nature 2013).)
    OXY  -> NE  : -0.05  (OXT attenuates LC/HPA stress responses — weak,
                          mostly indirect (Neumann, 2002).)
    OXY  -> ACh : +0.00  (no documented direct coupling.)
    OXY  -> GABA: +0.15  (OTR excites GABAergic interneurons → large rise in
                          sIPSCs (hippocampus, amygdala;
                          Mühlethaler/Zaninetti, EJN 2000).)
    OXY  -> GLU : -0.10  (OTR → interneuron GABA → GABAB suppresses excitatory
                          transmission (lateral amygdala; J Neurophysiol
                          2020).)
    OXY  -> CORT: -0.10  (glucocorticoids inhibit OT secretion (dexamethasone
                          blocks osmotic OT release, partly via CB1 — Ruginsk
                          et al., 2012).)
    OXY  -> END : +0.10  (oxytocin stimulates β-END release.)
    OXY  -> HIST: +0.00  (no documented direct coupling.)
    OXY  -> ADN : +0.00  (level owned by the dedicated sleep-pressure
                          mechanism (Process-S accumulation + glymphatic
                          clearance); no chemical in the set gates adenosine
                          release directly.)
    OXY  -> BDNF: +0.10  (oxytocin→TrkB/BDNF facilitation in
                          social/hippocampal plasticity — moderate.)
    OXY  -> ECB : +0.05  (oxytocin triggers eCB release from magnocellular
                          neurons → retrograde EPSC inhibition — weak
                          (Hirasawa et al.).)
    OXY  -> VP  : +0.05  (AVP and OXY are made by separate MNC populations;
                          OT's paracrine effect on AVP MNCs is weaker/mixed.)
    OXY  -> CRH : -0.10  (oxytocin attenuates HPA — PVN OXT inhibits CRH
                          release (Neumann; Uvnäs-Moberg reviews).)
    OXY  -> OX  : +0.10  (oxytocin directly depolarizes orexin neurons —
                          reciprocal social/arousal loop (Yamanaka et al.,
                          2006).)
    OXY  -> EPI : +0.00  (no documented direct coupling.)
    OXY  -> MEL : +0.00  (no documented direct coupling.)
════════════════════════════════════════════════════════════════════════
SPECIAL DYNAMICS
════════════════════════════════════════════════════════════════════════

Circulating hormone pool (no neural spring):
    Oxytocin is a circulating hormone — it integrates in the
    hormone-clearance pool, NOT the neural velocity system: no
    homeostatic force, no velocity momentum. Its level relaxes
    toward its baseline at the measured plasma half-life
    (OXYTOCIN_METABOLIC_RATE = 1.2e-3/s, t½ ≈ 10 min — the
    mid-range of the 5–15 min plasma figure; the central pool
    this variable stands for persists longer than plasma).

Release drives:
    No dedicated secretion term — oxytocin arrives through
    impulses (social/contact events from the cognitive mind)
    and the attenuated coupling modulators.

Coupling and impulses:
    Coupling inputs and impulses still act as release modulators,
    attenuated by HORMONE_COUPLING_GAIN = 0.06 so a persistent
    neural push settles at a bounded deviation instead of pinning
    at the clamp. Negative coupling acts as enhanced clearance
    (multiplicative), positive coupling as additive release.


════════════════════════════════════════════════════════════════════════
MATHEMATICAL FORMULAS
════════════════════════════════════════════════════════════════════════

Homeostatic force:
    homeostatic_force = 0.0  (circulating pool — no set-point pull)

Hormone pool (exact first-order update over dt):
    eq    = homeostatic_baseline          # drive = 0
    level = eq + (level - eq) * exp(-k * dt) + noise
    k     = OXYTOCIN_METABOLIC_RATE = 1.2e-3/s

Coupling modulators:
    coupled = coupling_force * HORMONE_COUPLING_GAIN   # 0.06
    if coupled < 0:  level *= exp(coupled * dt)       # enhanced clearance
    else:            level += coupled * dt            # additive release
    level = clamp(level, 0.0, 1.0);  velocity = 0

Effective level, coupling force inputs, vesicular pool,
tonic/phasic, receptor adaptation, baseline adaptation: same
general formulas as dopamine.py.


════════════════════════════════════════════════════════════════════════
CIRCADIAN MODULATION
════════════════════════════════════════════════════════════════════════

    modifier = 1.0 (no circadian modulation)


════════════════════════════════════════════════════════════════════════
BRAIN WAVE COUPLING
════════════════════════════════════════════════════════════════════════

    Oxytocin -> alpha (social calm, bonding)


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
    (oxytocin weight = 0.10 — social bonding, trust)


════════════════════════════════════════════════════════════════════════
APPLICATION IN GENESIS
════════════════════════════════════════════════════════════════════════

max_impulse: 0.05 — the wave→chemical transduction channel's
per-beat authority cap (``hypothalamus/transduction.py`` emits at
most ``max_impulse * DRIVE_RATE`` = 0.01 of signed impulse per
beat for this peptide). It is NOT a general impulse clamp:
``neuro_impulse`` itself applies no per-chemical magnitude clamp —
impulses are attenuated by the vesicular release pool and bounded
by the level velocity limit and the global [0, 1] level clamp.

Python modules that send oxytocin impulses:
    - limbic_system/emotional_regulator.py: social warmth
      (+0.02·dampening, with DA +70%), encouragement joy
      (+0.0075·dampening), comfort (+0.05·comfort_dampening),
      engagement (+engagement·0.3 and a +0.005·engagement
      neuro_impulse)
    - hypothalamus/transduction.py: wave-driven release (alpha
      band power, wave_sign = +1)
    - Self_World/Rust/daemon/dyadic_model.rs: generates neurochemical impulses
      from the dyadic coupling — synchrony and positive user affect
      raise oxytocin (the positive feedback the attunement model
      describes), misattunement can emit empathic-stress CRH

Python modules that read oxytocin:
    - limbic_system/emotion.py: maps to EmotionalState (valence —
      OXY weight 0.10; also lone/tender oxytocin thresholds)
    - limbic_system/emotional_regulator.py: homeostatic regulation
    - limbic_system/curiosity.py: SOCIAL curiosity type carries the
      "oxytocin" neurochemical signature
    - Self_World/Rust/daemon/dyadic_model.rs: attunement follows the effective
      oxytocin level with inertia
    - Self_World/Rust/daemon: coupling matrix and arousal equation

Typical impulse scenarios:
    - Social warmth: +0.02·dampening (emotional_regulator)
    - Encouragement: +0.0075·dampening (emotional_regulator)
    - Comfort: +0.05·comfort_dampening (emotional_regulator)
    - Engagement: +engagement·0.3 (emotional_regulator)
    - Alpha-band dominance: wave-driven, capped at 0.01/beat
      (transduction.py)
"""

from __future__ import annotations

from dataclasses import dataclass

from Self_World.Python.genesis_client.protocol import CHEM_OXYTOCIN

__all__ = ["CHEM_OXYTOCIN", "Oxytocin"]


@dataclass(frozen=True, slots=True)
class Oxytocin:
    """Oxytocin — social bonding, trust, and dyadic attunement.

    Level is fractional receptor occupancy on the
    physiological band ≈0.09–0.91 — never a normalized 0–1
    fraction.

    All values synchronized with Self_World/Rust/neurochemical/oxytocin.rs
    (this chemical's math — occupancy, concentration, physiological
    bounds) and Self_World/Rust/state/neurochemical.rs (the shared
    dynamics).
    """

    index: int = CHEM_OXYTOCIN
    name: str = "oxytocin"
    baseline: float = 0.25
    receptor_adaptation_multiplier: float = 0.7
    receptor_subtypes: tuple[str, str] = ("OXTR", "OXTR")
    receptor_subtype_balance: tuple[float, float] = (1.0, 1.0)
    max_impulse: float = 0.05
    origin: tuple[str, ...] = ("PVN", "SON")
    projections: tuple[str, ...] = ("posterior pituitary", "amygdala", "nucleus accumbens", "PFC")
    receptors: tuple[str, ...] = ("OXTR",)
    brain_waves: tuple[str, ...] = ("alpha",)
    wave_sign: float = 1.0
    circadian_modifier: str = "1.0 (no circadian modulation)"
    role: str = "social bonding, trust, dyadic attunement, stress buffering"
    metabolic_decay_rate: float = 0.0012
