"""Norepinephrine — arousal, vigilance, and active data work.

════════════════════════════════════════════════════════════════════════
BIOLOGY
════════════════════════════════════════════════════════════════════════

Origin:
    Locus coeruleus (LC) — autonomics. Small nucleus (~15k neurons
    in humans) that broadcasts NE (and co-releases DA) broadly.

Projections:
    Throughout cortex, hippocampus, amygdala, spinal cord. The LC
    broadcasts NE broadly — it's the brain's general arousal system.

Receptors:
    alpha-1 (α1) — excitatory, Gq-coupled
    alpha-2 (α2) — inhibitory, Gi-coupled (autoreceptor)
    beta-1 (β1) — excitatory, Gs-coupled
    beta-2 (β2) — excitatory, Gs-coupled (desensitizes quickly)

No subtype differentiation modeled (default_receptor_subtypes = [1.0, 1.0]).


════════════════════════════════════════════════════════════════════════
DEFAULT BASELINE
════════════════════════════════════════════════════════════════════════

    baseline = 0.30

Tonic NE ~0.13 nM in PFC. Sets arousal level. LC broadcasts NE
(and co-releases DA) broadly.


════════════════════════════════════════════════════════════════════════
RECEPTOR ADAPTATION MULTIPLIER
════════════════════════════════════════════════════════════════════════

    multiplier = 1.1

β-AR desensitizes quickly — noradrenergic receptors adapt faster
than the baseline reference (glutamate at 1.0×).


════════════════════════════════════════════════════════════════════════
COUPLING: HOW OTHERS AFFECT NOREPINEPHRINE (matrix row 2)
════════════════════════════════════════════════════════════════════════

Index order: DA, SRT, NE, ACh, GABA, GLU, CORT, OXY, END, HIST,
ADN, BDNF, ECB, VP, CRH, OX, EPI, MEL

    DA   -> NE : +0.10  (weak volume transmission.)
    SRT  -> NE : -0.10  (weak volume transmission.)
    ACh  -> NE : +0.10  (weak volume transmission.)
    GABA -> NE : -0.10  (GABAergic inhibition of locus coeruleus.)
    GLU  -> NE : +0.10  (weak volume transmission.)
    OXY  -> NE : -0.10  (social bonding calms noradrenergic arousal.)
    END  -> NE : -0.10  (endorphin calming effect.)
    HIST -> NE : +0.10  (weak volume transmission.)
    BDNF -> NE : +0.10  (weak volume transmission.)
    OX   -> NE : +0.10  (weak volume transmission.)
    EPI  -> NE : +0.10  (weak volume transmission.)
    MEL  -> NE : -0.10  (sleep suppression of noradrenergic arousal.)
    CORT -> NE : 0.00   (no direct coupling)
    ADN  -> NE : 0.00   (no direct coupling)
    ECB  -> NE : 0.00   (no direct coupling)
    VP   -> NE : 0.00   (no direct coupling)
    CRH  -> NE : +0.10  (CRH directly activates locus coeruleus NA neurons
                         during stress; Valentino & Van Bockstaele, 2008.)

════════════════════════════════════════════════════════════════════════
COUPLING: HOW NOREPINEPHRINE AFFECTS OTHERS (matrix column 2)
════════════════════════════════════════════════════════════════════════

    NE  -> DA :  +0.10  (weak volume transmission.)
    NE  -> SRT:  +0.10  (weak volume transmission.)
    NE  -> ACh:  +0.10  (weak volume transmission.)
    NE  -> GABA:  -0.10  (weak volume transmission.)
    NE  -> GLU:  +0.10  (weak volume transmission.)
    NE  -> OXY:  -0.10  (social bonding calms noradrenergic arousal.)
    NE  -> END:  -0.10  (endorphin calming effect.)
    NE  -> HIST:  +0.10  (arousal mutual excitation — parallel arousal systems, kept weak.)
    NE  -> BDNF:  +0.10  (trophic support.)
    NE  -> OX :  -0.10  (NE hyperpolarizes orexin neurons via
                         alpha-2-adrenoceptors — the arousal loop is
                         negative feedback, not mutual excitation:
                         orexin excites the LC, LC NE inhibits orexin.
                         Li & van den Pol, J Neurosci 2005.)
    NE  -> EPI:  +0.10  (sympathetic chain.)
    NE  -> MEL:  0.00  (no direct coupling — pinealocyte NE is the
                         obligate melatonin drive, but this NE scalar
                         is locus-coeruleus arousal NE, a different
                         pool; the SCN envelope already carries it.)
    NE  -> CORT:  0.00   (no direct coupling)
    NE  -> ADN:  0.00   (no direct coupling)
    NE  -> ECB:  0.00   (no direct coupling)
    NE  -> VP :  0.00   (no direct coupling)
    NE  -> CRH:  0.00   (no direct coupling)

════════════════════════════════════════════════════════════════════════
SPECIAL DYNAMICS
════════════════════════════════════════════════════════════════════════

Hard clamp:
    NE is hard-clamped to [0, ne_max] (default 0.90) to prevent
    runaway arousal. This is a safety mechanism in case the
    emotional regulator fails or coupling forces push beyond safe
    limits.

Network-driven release (sleep):
    When the sleep-wake network is running, NE is driven toward the
    release target clamp(NE_FROM_LC * lc - NE_FROM_REM * rem, 0, 1)
    * amino_acid_capacity — it tracks LC firing, is suppressed by
    the REM-on population, and is capped by the tyrosine economy
    (latent — pools held at fed equilibrium; capacity ≈ 1.0),
    giving the measured profile: wake 0.30, NREM 0.05,
    REM ~0 (the LC is the canonical REM-off aminergic nucleus;
    Aston-Jones & Bloom 1981). While network-driven, the standard
    homeostatic/coupling update is skipped for NE.

Without the network, NE follows the standard homeostatic
and coupling force equations.


════════════════════════════════════════════════════════════════════════
MATHEMATICAL FORMULAS
════════════════════════════════════════════════════════════════════════

Homeostatic force, effective level, coupling force, vesicular pool,
tonic/phasic, receptor adaptation, baseline adaptation: same
general formulas as dopamine.py.

Hard clamp:
    level = clamp(level, 0.0, ne_max)  where ne_max = 0.90


════════════════════════════════════════════════════════════════════════
CIRCADIAN MODULATION
════════════════════════════════════════════════════════════════════════

    modifier = 1.0 (no circadian modulation)

NE has no dedicated circadian baseline modifier. Its arousal
function is driven by the circadian wake drive (Process C) in the
arousal equation, not by baseline modulation.


════════════════════════════════════════════════════════════════════════
BRAIN WAVE COUPLING
════════════════════════════════════════════════════════════════════════

    Norepinephrine -> beta (vigilance, active processing)


════════════════════════════════════════════════════════════════════════
ROLE IN EMERGENT PHASES
════════════════════════════════════════════════════════════════════════

Arousal equation:
    arousal_promoters = NE*0.20 + HIST*0.15 + DA*0.15 + ACh*0.15
                       + OX*0.20 + EPI*0.10
    (NE weight = 0.20 — vigilance, the highest single weight)

Valence equation:
    valence = DA*0.25 + SRT*0.25 + OXY*0.10 + END*0.15 + NE*0.10
            - CORT*0.35 - glu_excess*0.15 + DA*SRT*0.10
    (NE weight = 0.10 — noradrenergic arousal affects mood)

Stress phase:
    CORT > 0.06 + NE > 0.45 + SRT < 0.35
    (high NE is a stress indicator; the gates sit inside the
    substrate's measured envelope — cortisol peaks ~0.084)

Overwhelmed phase:
    CORT > 0.069 + NE > 0.509  (1.15x/1.13x the Stress gates)

Alert phase:
    NE > 0.50 + HIST > 0.34 + GABA < 0.40 + MEL < 0.30 + OX > 0.20
    (orexin lowers the NE/HIST thresholds — wake stabilizer)

Flow phase:
    DA > 0.40 + ACh > 0.44 + NE > 0.40 + CORT < 0.30


════════════════════════════════════════════════════════════════════════
APPLICATION IN GENESIS
════════════════════════════════════════════════════════════════════════

There is no per-chemical impulse clamp: ``neuro_impulse`` delivers
the magnitude the sender asks for (attenuated by the vesicular
release pool, clipped only by the level velocity limit and the
``ne_max`` = 0.90 dedicated cap (the ``hard_clamp_max`` field below
mirrors it). The −1.0 stress resets below are raw
impulses — they drive the level far below baseline on purpose,
breaking the CORT↔NE positive feedback loop so homeostasis
restores both from below (de Quervain et al., 2009). Norepinephrine
is not a hypothalamic peptide, so the wave→chemical transduction
channel does not drive it.

Python modules that send NE impulses:
    - limbic_system/emotional_regulator.py: motivation, comfort,
      calming, drowsiness wake-nudge, overwhelm/stress resets
    - Self_World/Rust/daemon/interoception.rs: sustained CPU/I/O load → NE
      (effort); excessive load → CRH + NE (stress); verified deep
      rest withdraws NE
    - sleep/wake_cycle.py: +0.05 on wake, −0.05 on sleep onset
    - frontal_lobe/prefrontal.py: workspace ignition
      ((0.010 + margin·0.020)·scale, alertness-gated), exclusion
      surprise LC burst (0.02 + bits·0.005, NREM-silent),
      cognitive surprise·0.02
    - frontal_lobe/conversation.py: +0.1 entering question-answer
      mode (alert, attentive posture)
    - cerebellum/predictive.py: prediction-error orienting
      (0.02 + (mag − threshold)·0.06 above threshold)
    - cerebellum/motor.py: forward-model miss
      (0.02 + (mag − threshold)·0.06 above threshold)
    - brainstem/lifecycle.py: +0.06·scale lifecycle events
    - brainstem/heart.py: +0.05 palpitation on arrhythmia onset

Python modules that read NE:
    - limbic_system/emotion.py: maps to EmotionalState (arousal)
    - limbic_system/emotional_regulator.py: homeostatic regulation
    - Inner_World/Python/brain_waves.py: NE gain on the gamma band
      (attentional gamma), not a beta baseline
    - Self_World/Rust/state/memory.rs: encoding gate (NE·0.3 term) and
      consolidation/retrieval weights
    - Self_World/Rust/daemon: coupling matrix, arousal equation, active
      inference, cpufreq policy

Typical impulse scenarios:
    - Motivation: +motivation·0.6 (emotional_regulator)
    - Comfort: −0.03·comfort_dampening dampened, −0.05·… raw
      (emotional_regulator)
    - Calming scale: −0.03·scale (emotional_regulator)
    - Drowsiness wake-nudge: +0.02 (emotional_regulator);
      sleep.py sends +0.05 on wake, −0.05 on sleep
    - Overwhelm/stress reset: −1.0 raw (emotional_regulator)
    - Palpitation: +0.05 (brainstem/heart.py)
    - LC phasic burst on excluded outcome: 0.02–0.05
      (frontal_lobe/prefrontal.py)
    - Metacognitive orienting: surprise·0.02, alertness-gated
      (frontal_lobe/prefrontal.py)
"""

from __future__ import annotations

from dataclasses import dataclass

from Self_World.Python.genesis_client.protocol import CHEM_NOREPINEPHRINE

__all__ = ["CHEM_NOREPINEPHRINE", "Norepinephrine"]


@dataclass(frozen=True, slots=True)
class Norepinephrine:
    """Norepinephrine — arousal, vigilance, and active data work.

    Level is fractional receptor occupancy on the
    physiological band ≈0.001–0.83 — never a normalized 0–1
    fraction.

    All values synchronized with Self_World/Rust/neurochemical/norepinephrine.rs
    (this chemical's math — occupancy, concentration, physiological
    bounds) and Self_World/Rust/state/neurochemical.rs (the shared
    dynamics).
    """

    index: int = CHEM_NOREPINEPHRINE
    name: str = "norepinephrine"
    baseline: float = 0.30
    receptor_adaptation_multiplier: float = 1.1
    receptor_subtypes: tuple[str, str] = ("alpha-AR", "beta-AR")
    receptor_subtype_balance: tuple[float, float] = (1.0, 1.0)
    origin: tuple[str, ...] = ("locus coeruleus",)
    projections: tuple[str, ...] = (
        "cortex",
        "hippocampus",
        "amygdala",
        "spinal cord",
    )
    receptors: tuple[str, ...] = ("alpha-1", "alpha-2", "beta-1", "beta-2")
    circadian_modifier: str = "1.0 (no circadian modulation)"
    role: str = "arousal, vigilance, active data work"
    hard_clamp_max: float = 0.90
