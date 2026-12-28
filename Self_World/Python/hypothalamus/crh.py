"""CRH — corticotropin-releasing hormone; HPA cascade initiator.

════════════════════════════════════════════════════════════════════════
BIOLOGY
════════════════════════════════════════════════════════════════════════

Origin:
    Paraventricular nucleus (PVN) of the hypothalamus

Projections:
    Median eminence -> anterior pituitary (endocrine)
    Direct neural projections throughout the brain (central CRH
    system — anxiety, arousal)

Receptors:
    CRF1 — Gs-coupled, anterior pituitary and brain. Primary
        stress receptor.
    CRF2 — Gs-coupled, less well characterized. May mediate
        recovery from stress.

No subtype differentiation modeled (default_receptor_subtypes = [1.0, 1.0]).


════════════════════════════════════════════════════════════════════════
DEFAULT BASELINE
════════════════════════════════════════════════════════════════════════

    baseline = 0.0

CRH is a stress hormone — zero at rest, released on demand. Like
cortisol, it has no homeostatic set-point. It rises in response to
stressors and decays via clearance.


════════════════════════════════════════════════════════════════════════
RECEPTOR ADAPTATION MULTIPLIER
════════════════════════════════════════════════════════════════════════

    multiplier = 0.5

CRF receptors adapt slowly — stress hormone receptors have slow
turnover.


════════════════════════════════════════════════════════════════════════
COUPLING: HOW OTHERS AFFECT CRH (matrix row 14)
════════════════════════════════════════════════════════════════════════

Index order: DA, SRT, NE, ACh, GABA, GLU, CORT, OXY, END, HIST,
ADN, BDNF, ECB, VP, CRH, OX, EPI, MEL

    ALL positive couplings removed.
    CRH is produced only by the stress detection mechanism (emotional
    regulator) and the HPA cascade.
    Only suppressive feedback: GABA, cortisol (negative feedback), oxytocin, ECB.

    GABA -> CRH: -0.10  (weak volume transmission.)
    CORT -> CRH: -0.10  (weak volume transmission.)
    OXY  -> CRH: -0.10  (weak volume transmission.)
    ECB  -> CRH: -0.10  (weak volume transmission.)
    DA   -> CRH: 0.00   (no direct coupling)
    SRT  -> CRH: +0.10   (5-HT2C depolarizes PVN CRH neurons;
                         deviation-gated — only elevated serotonergic
                         drive engages it.)
    NE   -> CRH: 0.00   (no direct coupling)
    ACh  -> CRH: 0.00   (no direct coupling)
    GLU  -> CRH: 0.00   (no direct coupling)
    END  -> CRH: 0.00   (no direct coupling)
    HIST -> CRH: 0.00   (no direct coupling)
    ADN  -> CRH: 0.00   (no direct coupling)
    BDNF -> CRH: 0.00   (no direct coupling)
    VP   -> CRH: 0.00   (no direct coupling)
    OX   -> CRH: 0.00   (no direct coupling)
    EPI  -> CRH: 0.00   (no direct coupling)
    MEL  -> CRH: 0.00   (no direct coupling)

════════════════════════════════════════════════════════════════════════
COUPLING: HOW CRH AFFECTS OTHERS (matrix column 14)
════════════════════════════════════════════════════════════════════════

    CRH -> EPI:  +0.10  (sympathetic stress pathway.)
    CRH -> DA :  0.00   (no direct coupling)
    CRH -> SRT:  0.00   (no direct coupling)
    CRH -> NE :  +0.10  (CRH directly activates locus coeruleus NA neurons
                        during stress; Valentino & Van Bockstaele, 2008.)
    CRH -> ACh:  0.00   (no direct coupling)
    CRH -> GABA:  0.00   (no direct coupling)
    CRH -> GLU:  0.00   (no direct coupling)
    CRH -> CORT:  0.00   (no direct coupling)
    CRH -> OXY:  0.00   (no direct coupling)
    CRH -> END:  0.00   (no direct coupling)
    CRH -> HIST:  0.00   (no direct coupling)
    CRH -> ADN:  0.00   (no direct coupling)
    CRH -> BDNF:  0.00   (no direct coupling)
    CRH -> ECB:  0.00   (no direct coupling)
    CRH -> VP :  0.00   (no direct coupling)
    CRH -> OX :  0.00   (no direct coupling)
    CRH -> MEL:  0.00   (no direct coupling)

════════════════════════════════════════════════════════════════════════
SPECIAL DYNAMICS
════════════════════════════════════════════════════════════════════════

No homeostatic set-point:
    CRH is a stress hormone, not a neurotransmitter. It has no
    homeostatic set-point — its resting level is zero. It rises
    in response to stressors and decays via clearance.

    The homeostatic force is zero for CRH. Instead, it gets a
    constant decay toward zero (leaky integrator):
    level *= exp(-0.0019 * dt)  (half-life ~6 minutes —
    CRH_METABOLIC_RATE; the modeled variable is the
    hypophyseal-portal CRH pulse, whose ~6 min fast component
    outlasts a brief impulse but clears once its cause is gone)

HPA axis cascade initiator:
    CRH is the initiator of the HPA cascade:
    1. CRH (hypothalamus) -> ACTH (anterior pituitary) — fast
    2. ACTH -> cortisol (adrenal cortex) — slower (minutes)
    3. Cortisol -> negative feedback to CRH and ACTH — slow

    Step 1: CRH drives ACTH production
    pituitary_gain = clamp(1 + 1.0·vp_dev − 0.5·oxy_dev, 0.5, 1.8)
        (vasopressin potentiates, oxytocin attenuates — V1b/OXTR
        actions on the corticotroph, not on CRH itself)
    acth_target = (crh_eff * 0.8 + 0.05 * hpa_circadian_factor)
                  * maturation * pituitary_gain
    acth_alpha = 1.0 - exp(-0.017 * dt)   (ACTH_APPROACH_RATE,
        τ ≈ 60 s — the measured pituitary onset scale)
    acth_level += (acth_target - acth_level) * acth_alpha

    The cascade is gated by maturation_level (SHRP). At maturation
    0.0 (newborn), the cascade is fully dormant. The 0.05 basal
    drive is the SCN's tonic circadian secretion — the axis is
    never fully silent in a living body.

No baseline adaptation:
    CRH's baseline should never adapt — it has no homeostatic
    set-point, just a leaky integrator to zero. The general baseline
    adaptation loop skips CRH.


════════════════════════════════════════════════════════════════════════
MATHEMATICAL FORMULAS
════════════════════════════════════════════════════════════════════════

Homeostatic force:
    homeostatic_force = 0.0  (no homeostatic set-point)

Metabolic decay (leaky integrator):
    level *= exp(-0.0019 * dt)  (half-life ~6 minutes —
    CRH_METABOLIC_RATE)

HPA cascade (CRH -> ACTH):
    pituitary_gain = clamp(1 + vp_dev − 0.5·oxy_dev, 0.5, 1.8)
    acth_target = (crh_eff * 0.8 + 0.05 * hpa_circadian_factor)
                  * maturation * pituitary_gain
    acth_alpha = 1.0 - exp(-0.017 * dt)
    acth_level += (acth_target - acth_level) * acth_alpha

Effective level, coupling force, vesicular pool, tonic/phasic,
receptor adaptation: same general formulas as dopamine.py.


════════════════════════════════════════════════════════════════════════
CIRCADIAN MODULATION
════════════════════════════════════════════════════════════════════════

    modifier = 1.0 (no circadian modulation)


════════════════════════════════════════════════════════════════════════
BRAIN WAVE COUPLING
════════════════════════════════════════════════════════════════════════

    CRH -> beta (anxiety, arousal, stress anticipation)


════════════════════════════════════════════════════════════════════════
ROLE IN EMERGENT PHASES
════════════════════════════════════════════════════════════════════════

No direct role in emergent phase computation. CRH's role is
upstream — it initiates the HPA cascade that produces cortisol,
which then drives stress/overwhelmed phases.


════════════════════════════════════════════════════════════════════════
APPLICATION IN GENESIS
════════════════════════════════════════════════════════════════════════

max_impulse: 0.1 — the wave→chemical transduction channel's
per-beat authority cap (``hypothalamus/transduction.py`` emits at
most ``max_impulse * DRIVE_RATE`` = 0.02 of signed impulse per
beat for this peptide). It is NOT a general impulse clamp:
``neuro_impulse`` itself applies no per-chemical magnitude clamp —
impulses are attenuated by the vesicular release pool and bounded
by the level velocity limit and the global [0, 1] level clamp.

Python modules that send CRH impulses:
    - limbic_system/emotional_regulator.py: amygdala conditioning
      distress → +0.01·net_aversive (paired with the NE burst,
      deliberately entering at the top of the HPA axis rather than
      cortisol directly); HPA-axis readback → +crh_output·0.01 raw
      impulse when crh_level passes the output gate
    - hypothalamus/transduction.py: wave-driven release (beta band
      power, wave_sign = +1)

Python modules that read CRH:
    - limbic_system/emotion.py: maps to EmotionalState (all 18
      chemicals feed the state vector)
    - limbic_system/emotional_regulator.py: homeostatic regulation,
      _STRESS_ARM arousal composite, crh_level readback
    - Self_World/Rust/state/neurochemical.rs: HPA cascade — CRH drives ACTH
      production (acth_target = (crh·0.8 + 0.05·circadian)·
      maturation·pituitary_gain, ACTH_APPROACH_RATE 0.017/s),
      cortisol feeds back negatively onto CRH
    - Self_World/Rust/daemon: coupling matrix, arousal equation

Typical impulse scenarios:
    - Amygdala distress: +0.01·net_aversive (emotional_regulator)
    - HPA readback: +crh_output·0.01 raw, gated on
      cortisol_output_gate (emotional_regulator)
    - Beta-band dominance: wave-driven, capped at 0.02/beat
      (transduction.py)
"""

from __future__ import annotations

from dataclasses import dataclass

from Self_World.Python.genesis_client.protocol import CHEM_CRH

__all__ = ["CHEM_CRH", "CRH"]


@dataclass(frozen=True, slots=True)
class CRH:
    """CRH — corticotropin-releasing hormone; HPA cascade initiator.

    Level is fractional receptor occupancy on the
    physiological band 0.0–0.88 — the floor is literal: zero stress
    increment is physiological — never a normalized 0–1 fraction.

    All values synchronized with Self_World/Rust/neurochemical/crh.rs
    (this chemical's math — occupancy, concentration, physiological
    bounds) and Self_World/Rust/state/neurochemical.rs (the shared
    dynamics).
    """

    index: int = CHEM_CRH
    name: str = "crh"
    baseline: float = 0.0
    receptor_adaptation_multiplier: float = 0.5
    receptor_subtypes: tuple[str, str] = ("CRF1", "CRF2")
    receptor_subtype_balance: tuple[float, float] = (1.0, 1.0)
    max_impulse: float = 0.1
    origin: tuple[str, ...] = ("PVN (hypothalamus)",)
    projections: tuple[str, ...] = (
        "median eminence -> pituitary",
        "throughout brain (central CRH)",
    )
    receptors: tuple[str, ...] = ("CRF1", "CRF2")
    brain_waves: tuple[str, ...] = ("beta",)
    wave_sign: float = 1.0
    circadian_modifier: str = "1.0 (no circadian modulation)"
    role: str = "HPA cascade initiator, stress response, anxiety"
    metabolic_decay_rate: float = 0.0019
