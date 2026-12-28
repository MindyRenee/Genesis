"""Vasopressin — social bonding, aggression, and water retention.

════════════════════════════════════════════════════════════════════════
BIOLOGY
════════════════════════════════════════════════════════════════════════

Origin:
    Paraventricular nucleus (PVN) and supraoptic nucleus (SON) of
    the hypothalamus

Projections:
    Posterior pituitary -> bloodstream (hormonal, antidiuretic)
    Direct neural projections to amygdala, septum, autonomics

Receptors:
    V1a — Gq-coupled, central (social behavior, aggression)
    V1b — Gq-coupled, pituitary (ACTH release)
    V2 — Gs-coupled, renal (water retention)

No subtype differentiation modeled (default_receptor_subtypes = [1.0, 1.0]).


════════════════════════════════════════════════════════════════════════
DEFAULT BASELINE
════════════════════════════════════════════════════════════════════════

    baseline = 0.20

Low tonic peptide. Vasopressin is a neuropeptide with slow
clearance and narrow effective range.


════════════════════════════════════════════════════════════════════════
RECEPTOR ADAPTATION MULTIPLIER
════════════════════════════════════════════════════════════════════════

    multiplier = 0.5

Vasopressin receptors adapt slowly — neuropeptide receptors have
slow turnover.


════════════════════════════════════════════════════════════════════════
COUPLING: HOW OTHERS AFFECT VASOPRESSIN (matrix row 13)
════════════════════════════════════════════════════════════════════════

Index order: DA, SRT, NE, ACh, GABA, GLU, CORT, OXY, END, HIST,
ADN, BDNF, ECB, VP, CRH, OX, EPI, MEL

    DA   -> VP : +0.10  (weak volume transmission.)
    CORT -> VP : +0.10  (stress activates vasopressin (HPA co-activation).)
    OXY  -> VP : +0.10  (reciprocal social neuropeptide bonding.)
    EPI  -> VP : +0.10  (sympathetic co-activation.)
    SRT  -> VP : 0.00   (no direct coupling)
    NE   -> VP : 0.00   (no direct coupling)
    ACh  -> VP : 0.00   (no direct coupling)
    GABA -> VP : 0.00   (no direct coupling)
    GLU  -> VP : 0.00   (no direct coupling)
    END  -> VP : 0.00   (no direct coupling)
    HIST -> VP : 0.00   (no direct coupling)
    ADN  -> VP : 0.00   (no direct coupling)
    BDNF -> VP : 0.00   (no direct coupling)
    ECB  -> VP : 0.00   (no direct coupling)
    CRH  -> VP : 0.00   (no direct coupling)
    OX   -> VP : 0.00   (no direct coupling)
    MEL  -> VP : 0.00   (no direct coupling)

════════════════════════════════════════════════════════════════════════
COUPLING: HOW VASOPRESSIN AFFECTS OTHERS (matrix column 13)
════════════════════════════════════════════════════════════════════════

    VP  -> OXY:  +0.10  (reciprocal social neuropeptide bonding.)
    VP  -> OX :  +0.10  (weak volume transmission.)
    VP  -> EPI:  +0.10  (sympathetic co-activation.)
    VP  -> DA :  0.00   (no direct coupling)
    VP  -> SRT:  0.00   (no direct coupling)
    VP  -> NE :  0.00   (no direct coupling)
    VP  -> ACh:  0.00   (no direct coupling)
    VP  -> GABA:  0.00   (no direct coupling)
    VP  -> GLU:  0.00   (no direct coupling)
    VP  -> CORT:  0.00   (no direct coupling)
    VP  -> END:  0.00   (no direct coupling)
    VP  -> HIST:  0.00   (no direct coupling)
    VP  -> ADN:  0.00   (no direct coupling)
    VP  -> BDNF:  0.00   (no direct coupling)
    VP  -> ECB:  0.00   (no direct coupling)
    VP  -> CRH:  0.00   (no direct coupling)
    VP  -> MEL:  0.00   (no direct coupling)

════════════════════════════════════════════════════════════════════════
SPECIAL DYNAMICS
════════════════════════════════════════════════════════════════════════

Circulating hormone pool (no neural spring):
    Vasopressin is a circulating hormone — it integrates in the
    hormone-clearance pool, NOT the neural velocity system: no
    homeostatic force, no velocity momentum. Its level relaxes
    toward its baseline at the measured plasma half-life
    (VASOPRESSIN_METABOLIC_RATE = 7.7e-4/s, t½ ≈ 15 min —
    hepatic/renal vasopressinase degradation, half-life 10–35 min
    in plasma).

CRH co-secretion drive:
    Parvocellular PVN neurons projecting to the median eminence
    co-release AVP with CRH into the hypophyseal portal blood
    during stress (Endotext; Antoni 1993):

        drive = VASOPRESSIN_CRH_DRIVE * crh_eff   (= 5e-4 * crh)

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
    eq    = homeostatic_baseline + drive / k
    level = eq + (level - eq) * exp(-k * dt) + noise
    k     = VASOPRESSIN_METABOLIC_RATE = 7.7e-4/s
    drive = VASOPRESSIN_CRH_DRIVE * crh_eff   # 5e-4 * crh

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

    Vasopressin -> alpha (social vigilance, territorial behavior)


════════════════════════════════════════════════════════════════════════
ROLE IN EMERGENT PHASES
════════════════════════════════════════════════════════════════════════

No direct role in emergent phase computation. Vasopressin's role
is social and modulatory.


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

Python modules that send vasopressin impulses:
    - hypothalamus/transduction.py: wave-driven release (alpha
      band power, wave_sign = +1) — the only current driver; the
      chemical is scaffolded for future social behavior modeling

Python modules that read vasopressin:
    - limbic_system/emotion.py: maps to EmotionalState (all 18
      chemicals feed the state vector)
    - limbic_system/emotional_regulator.py: homeostatic regulation
    - Self_World/Rust/state/neurochemical.rs: circulating-pool metabolic decay
      (VASOPRESSIN_METABOLIC_RATE), coupling matrix

Typical impulse scenarios:
    - Alpha-band dominance: wave-driven, capped at 0.01/beat
      (transduction.py)
    - (No direct behavioral impulses yet — scaffolded for future
      use)
"""

from __future__ import annotations

from dataclasses import dataclass

from Self_World.Python.genesis_client.protocol import CHEM_VASOPRESSIN

__all__ = ["CHEM_VASOPRESSIN", "Vasopressin"]


@dataclass(frozen=True, slots=True)
class Vasopressin:
    """Vasopressin — social bonding, aggression, and water retention.

    Level is fractional receptor occupancy on the
    physiological band ≈0.09–0.86 — never a normalized 0–1
    fraction.

    All values synchronized with Self_World/Rust/neurochemical/vasopressin.rs
    (this chemical's math — occupancy, concentration, physiological
    bounds) and Self_World/Rust/state/neurochemical.rs (the shared
    dynamics).
    """

    index: int = CHEM_VASOPRESSIN
    name: str = "vasopressin"
    baseline: float = 0.20
    receptor_adaptation_multiplier: float = 0.6
    receptor_subtypes: tuple[str, str] = ("V1a", "V1b")
    receptor_subtype_balance: tuple[float, float] = (1.0, 1.0)
    max_impulse: float = 0.05
    origin: tuple[str, ...] = ("PVN", "SON")
    projections: tuple[str, ...] = ("posterior pituitary", "amygdala", "septum", "autonomics")
    receptors: tuple[str, ...] = ("V1a", "V1b", "V2")
    brain_waves: tuple[str, ...] = ("alpha",)
    wave_sign: float = 1.0
    circadian_modifier: str = "1.0 (no circadian modulation)"
    role: str = "social bonding, aggression, water retention, pair bonding"
    metabolic_decay_rate: float = 0.00077
