"""Endorphin — euphoria, pleasure, and runner's high.

════════════════════════════════════════════════════════════════════════
BIOLOGY
════════════════════════════════════════════════════════════════════════

Origin:
    Hypothalamus (arcuate nucleus)
    Pituitary gland

Projections:
    Throughout the brain via volume transmission. Endorphins are
    endogenous opioid peptides that act on the same receptors as
    morphine.

Receptors:
    Mu-opioid receptor (MOR) — Gi-coupled, analgesia, euphoria.
        Primary target of beta-endorphin.
    Delta-opioid receptor (DOR) — Gi-coupled, analgesia.
    Kappa-opioid receptor (KOR) — Gi-coupled, dysphoria, stress.

No subtype differentiation modeled (default_receptor_subtypes = [1.0, 1.0]).


════════════════════════════════════════════════════════════════════════
DEFAULT BASELINE
════════════════════════════════════════════════════════════════════════

    baseline = 0.25

~5-15 fmol/mL. Pleasure/pain modulation. Very low tonic levels;
released in bursts during exercise, social bonding, and pain.


════════════════════════════════════════════════════════════════════════
RECEPTOR ADAPTATION MULTIPLIER
════════════════════════════════════════════════════════════════════════

    multiplier = 0.7

MOR downregulates slowly under sustained agonist exposure (chronic
morphine: "small reduction in total receptor number" — the 70-80%
loss is functional desensitization, not density, Chen et al., PNAS
1989).


════════════════════════════════════════════════════════════════════════
COUPLING: HOW OTHERS AFFECT ENDORPHIN (matrix row 8)
════════════════════════════════════════════════════════════════════════

Index order: DA, SRT, NE, ACh, GABA, GLU, CORT, OXY, END, HIST,
ADN, BDNF, ECB, VP, CRH, OX, EPI, MEL

    DA   -> END: +0.10  (weak volume transmission.)
    SRT  -> END: +0.10  (weak volume transmission.)
    NE   -> END: -0.10  (weak volume transmission.)
    GABA -> END: +0.10  (relaxation promotes endorphin.)
    GLU  -> END: -0.10  (excitatory drive reduces endorphin.)
    CORT -> END: -0.10  (stress suppresses endogenous opioids.)
    OXY  -> END: +0.10  (opioid-oxytocin interaction (weak).)
    BDNF -> END: +0.10  (weak volume transmission.)
    ACh  -> END: 0.00   (no direct coupling)
    HIST -> END: 0.00   (no direct coupling)
    ADN  -> END: 0.00   (no direct coupling)
    ECB  -> END: 0.00   (no direct coupling)
    VP   -> END: 0.00   (no direct coupling)
    CRH  -> END: 0.00   (no direct coupling)
    OX   -> END: 0.00   (no direct coupling)
    EPI  -> END: 0.00   (no direct coupling)
    MEL  -> END: 0.00   (no direct coupling)

════════════════════════════════════════════════════════════════════════
COUPLING: HOW ENDORPHIN AFFECTS OTHERS (matrix column 8)
════════════════════════════════════════════════════════════════════════

    END -> DA :  +0.10  (endorphin disinhibition of DA — mu-opioid
    -> GABA interneuron -> DA disinhibition. Strongest positive
    coupling for DA, appropriate for runner's high.)
    END -> SRT:  +0.10  (weak volume transmission.)
    END -> NE :  -0.10  (endorphin calming effect.)
    END -> GABA:  +0.10  (endorphin promotes GABA — analgesic relaxation.)
    END -> GLU:  -0.10  (excitatory drive reduces endorphin.)
    END -> CORT:  -0.10  (endorphin suppresses cortisol — stress analgesia.)
    END -> OXY:  +0.10  (opioid-oxytocin interaction (weak).)
    END -> HIST:  -0.10  (weak volume transmission.)
    END -> BDNF:  +0.10  (trophic support.)
    END -> ACh:  0.00   (no direct coupling)
    END -> ADN:  0.00   (no direct coupling)
    END -> ECB:  0.00   (no direct coupling)
    END -> VP :  0.00   (no direct coupling)
    END -> CRH:  0.00   (no direct coupling)
    END -> OX :  0.00   (no direct coupling)
    END -> EPI:  0.00   (no direct coupling)
    END -> MEL:  0.00   (no direct coupling)

════════════════════════════════════════════════════════════════════════
SPECIAL DYNAMICS
════════════════════════════════════════════════════════════════════════

Circulating hormone pool (no neural spring):
    Endorphin is a circulating hormone — it integrates in the
    hormone-clearance pool, NOT the neural velocity system: no
    homeostatic force, no velocity momentum. Its level relaxes
    toward its baseline at the measured plasma half-life
    (ENDORPHIN_METABOLIC_RATE = 5.8e-4/s, t½ ≈ 20 min — the
    dominant functional component of the triple-exponential
    β-endorphin disappearance curve, Reid et al. 1981).

ACTH co-release drive:
    β-endorphin is cleaved from proopiomelanocortin (POMC) in
    anterior-pituitary corticotrophs and released equimolarly with
    ACTH under every secretagogue tested (Guillemin et al.,
    Science 1977; Allen & Herbert, PNAS 1978). The pituitary's
    ACTH level is therefore the release drive:

        drive = ENDORPHIN_POMC_DRIVE * acth_level   (= 1e-3 * acth)

    SHRP maturation gating propagates for free — an immature
    axis cannot co-release endorphin either.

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
    k     = ENDORPHIN_METABOLIC_RATE = 5.8e-4/s
    drive = ENDORPHIN_POMC_DRIVE * acth_level   # 1e-3 * acth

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

    Endorphin -> alpha/theta (pleasure, relaxation)


════════════════════════════════════════════════════════════════════════
ROLE IN EMERGENT PHASES
════════════════════════════════════════════════════════════════════════

Valence equation:
    valence = DA*0.25 + SRT*0.25 + OXY*0.10 + END*0.15 + NE*0.10
            - CORT*0.35 - glu_excess*0.15 + DA*SRT*0.10
    (endorphin weight = 0.15 — euphoria, pleasure)


════════════════════════════════════════════════════════════════════════
APPLICATION IN GENESIS
════════════════════════════════════════════════════════════════════════

There is no per-chemical impulse clamp: ``neuro_impulse`` delivers
the magnitude the sender asks for (attenuated by the vesicular
release pool, clipped only by the level velocity limit and the
global [0, 1] level clamp). Endorphin is not one of the
hypothalamic peptides, so the wave→chemical transduction channel
does not drive it.

Python modules that send endorphin impulses:
    - limbic_system/emotional_regulator.py: satisfaction, comfort
    - Outer_World/Python/games/arcade.py: +0.05 on game win, +0.03 on
      score milestones

Python modules that read endorphin:
    - limbic_system/emotion.py: maps to EmotionalState (valence,
      pleasure — END weight 0.15)
    - limbic_system/emotional_regulator.py: homeostatic regulation
    - Self_World/Rust/daemon: coupling matrix and arousal equation

Typical impulse scenarios:
    - Satisfaction: +satisfaction (emotional_regulator)
    - Comfort: +0.015·comfort_dampening (emotional_regulator)
    - Game win: +0.05; score milestone: +0.03
      (Outer_World/Python/games/arcade.py)
"""

from __future__ import annotations

from dataclasses import dataclass

from Self_World.Python.genesis_client.protocol import CHEM_ENDORPHIN

__all__ = ["CHEM_ENDORPHIN", "Endorphin"]


@dataclass(frozen=True, slots=True)
class Endorphin:
    """Endorphin — euphoria, pleasure, and runner's high.

    Level is fractional receptor occupancy on the
    physiological band ≈0.05–0.95 — never a normalized 0–1
    fraction.

    All values synchronized with Self_World/Rust/neurochemical/endorphin.rs
    (this chemical's math — occupancy, concentration, physiological
    bounds) and Self_World/Rust/state/neurochemical.rs (the shared
    dynamics).
    """

    index: int = CHEM_ENDORPHIN
    name: str = "endorphin"
    baseline: float = 0.25
    receptor_adaptation_multiplier: float = 0.9
    receptor_subtypes: tuple[str, str] = ("MOR", "DOR")
    receptor_subtype_balance: tuple[float, float] = (1.0, 1.0)
    origin: tuple[str, ...] = ("hypothalamus (arcuate)", "pituitary")
    projections: tuple[str, ...] = ("throughout brain (volume transmission)",)
    receptors: tuple[str, ...] = ("MOR", "DOR", "KOR")
    circadian_modifier: str = "1.0 (no circadian modulation)"
    role: str = "euphoria, pleasure, pain modulation, runner's high"
    metabolic_decay_rate: float = 0.00058
