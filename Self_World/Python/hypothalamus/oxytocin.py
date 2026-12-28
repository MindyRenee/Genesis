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

Index order: DA, SRT, NE, ACh, GABA, GLU, CORT, OXY, END, HIST,
ADN, BDNF, ECB, VP, CRH, OX, EPI, MEL

    DA   -> OXY: +0.10  (weak volume transmission.)
    SRT  -> OXY: +0.10  (weak volume transmission.)
    NE   -> OXY: -0.10  (weak volume transmission.)
    GABA -> OXY: +0.10  (weak volume transmission.)
    CORT -> OXY: -0.10  (stress suppresses social bonding.)
    END  -> OXY: +0.10  (opioid-oxytocin interaction (weak to prevent mutual collapse feedback
                        loop).)
    BDNF -> OXY: +0.10  (weak volume transmission.)
    VP   -> OXY: +0.10  (reciprocal social neuropeptide interaction.)
    ACh  -> OXY: 0.00   (no direct coupling)
    GLU  -> OXY: 0.00   (no direct coupling)
    HIST -> OXY: 0.00   (no direct coupling)
    ADN  -> OXY: 0.00   (no direct coupling)
    ECB  -> OXY: 0.00   (no direct coupling)
    CRH  -> OXY: 0.00   (no direct coupling)
    OX   -> OXY: 0.00   (no direct coupling)
    EPI  -> OXY: 0.00   (no direct coupling)
    MEL  -> OXY: 0.00   (no direct coupling)

════════════════════════════════════════════════════════════════════════
COUPLING: HOW OXYTOCIN AFFECTS OTHERS (matrix column 7)
════════════════════════════════════════════════════════════════════════

    OXY -> DA :  +0.10  (weak volume transmission.)
    OXY -> SRT:  +0.10  (weak volume transmission.)
    OXY -> NE :  -0.10  (social bonding calms noradrenergic arousal.)
    OXY -> GABA:  +0.10  (weak volume transmission.)
    OXY -> GLU:  -0.10  (weak volume transmission.)
    OXY -> CORT:  -0.10  (oxytocin suppresses cortisol — social stress buffering.)
    OXY -> END:  +0.10  (opioid-oxytocin interaction (weak).)
    OXY -> BDNF:  +0.10  (trophic support.)
    OXY -> VP :  +0.10  (reciprocal social neuropeptide bonding.)
    OXY -> CRH:  -0.10  (oxytocin suppresses CRH.)
    OXY -> ACh:  0.00   (no direct coupling)
    OXY -> HIST:  0.00   (no direct coupling)
    OXY -> ADN:  0.00   (no direct coupling)
    OXY -> ECB:  0.00   (no direct coupling)
    OXY -> OX :  0.00   (no direct coupling)
    OXY -> EPI:  0.00   (no direct coupling)
    OXY -> MEL:  0.00   (no direct coupling)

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
            - CORT*0.35 - glu_excess*0.15 + DA*SRT*0.10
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
