"""Serotonin — mood stability, wellbeing, and the antidepressant mechanism.

════════════════════════════════════════════════════════════════════════
BIOLOGY
════════════════════════════════════════════════════════════════════════

Origin:
    Dorsal raphe nucleus (DRN) — upper autonomics
    Median raphe nucleus (MRN) — upper autonomics
    (Note: the model uses a single "serotonin" scalar, eliding the
    dorsal vs median raphe projection differences.)

Projections:
    Throughout the cortex, hippocampus, amygdala, basal ganglia,
    hypothalamus. Serotonin is one of the most widely projecting
    neuromodulators.

Receptors:
    5-HT1A — anxiolytic, high-affinity, Gi-coupled. Activated by
        tonic serotonin (mood stability, calm).
    5-HT2A — hallucinogenic, low-affinity, Gq-coupled. Activated by
        phasic serotonin bursts (excitatory).
    5-HT1B/1D, 5-HT2C, 5-HT3, 5-HT4, 5-HT5, 5-HT6, 5-HT7

Receptor subtypes (default_receptor_subtypes):
    [5-HT1A, 5-HT2A] = [0.50, 0.50] — balanced anxiolytic/excitatory.

The 5-HT1A/5-HT2A distinction mirrors the D1/D2 split: tonic
serotonin activates high-affinity 5-HT1A (anxiolytic), phasic
bursts activate low-affinity 5-HT2A (excitatory). This is why SSRIs
take weeks to work — they raise tonic serotonin, which gradually
upregulates BDNF and restores mood.


════════════════════════════════════════════════════════════════════════
DEFAULT BASELINE
════════════════════════════════════════════════════════════════════════

    baseline = 0.40

Tonic 5-HT is ~10 nM but is a potent modulator. Oscillates with
~10 min periods (FSCAV data). Regulates mood, sleep, and BDNF
expression.


════════════════════════════════════════════════════════════════════════
RECEPTOR ADAPTATION MULTIPLIER
════════════════════════════════════════════════════════════════════════

    multiplier = 0.9

5-HT1A/2A receptors show moderate trafficking — slightly slower
than the baseline reference (glutamate at 1.0×).


════════════════════════════════════════════════════════════════════════
COUPLING: HOW OTHERS AFFECT SEROTONIN (matrix row 1)
════════════════════════════════════════════════════════════════════════

Index order: DA, SRT, NE, ACh, GABA, GLU, CORT, OXY, END, HIST,
ADN, BDNF, ECB, VP, CRH, OX, EPI, MEL

    DA   -> SRT: -0.10  (weak volume transmission.)
    NE   -> SRT: +0.10  (weak volume transmission.)
    GABA -> SRT: -0.10  (weak volume transmission.)
    GLU  -> SRT: +0.10  (weak volume transmission.)
    CORT -> SRT: -0.10  (chronic stress depletes serotonin.)
    OXY  -> SRT: +0.10  (weak volume transmission.)
    END  -> SRT: +0.10  (weak volume transmission.)
    BDNF -> SRT: +0.10  (the antidepressant positive feedback — SSRIs raise SRT -> raise BDNF -> .
                        raise SRT. Bounded by homeostatic forces.)
    ACh  -> SRT: 0.00   (no direct coupling)
    HIST -> SRT: 0.00   (no direct coupling)
    ADN  -> SRT: 0.00   (no direct coupling)
    ECB  -> SRT: +0.10  (CB1 activation in dorsal raphe enhances 5-HT firing;
                         Gobbi et al., 2005; Haj-Dahmane & Shen, 2011.)
    VP   -> SRT: 0.00   (no direct coupling)
    CRH  -> SRT: 0.00   (no direct coupling)
    OX   -> SRT: +0.10  (orexin excites dorsal raphe 5-HT neurons via OX1R/OX2R;
                         Liu et al., 2002; Brown et al., 2002.)
    EPI  -> SRT: 0.00   (no direct coupling)
    MEL  -> SRT: 0.00   (no direct coupling)

════════════════════════════════════════════════════════════════════════
COUPLING: HOW SEROTONIN AFFECTS OTHERS (matrix column 1)
════════════════════════════════════════════════════════════════════════

    SRT -> DA :  -0.10  (weak volume transmission (default region); region-specific:
    -0.025 default, -0.20 striatum, +0.15 PFC.)
    SRT -> NE :  -0.10  (weak volume transmission.)
    SRT -> GABA:  +0.10  (weak volume transmission.)
    SRT -> GLU:  -0.10  (weak volume transmission.)
    SRT -> CORT:  0.00  (no direct coupling — 5-HT activates the HPA
                         axis via 5-HT2C on PVN CRH neurons; it is
                         not a cortisol brake.)
    SRT -> OXY:  +0.10  (weak volume transmission.)
    SRT -> END:  +0.10  (weak volume transmission.)
    SRT -> HIST:  -0.10  (serotonin promotes sleep onset.)
    SRT -> BDNF:  +0.10  (the antidepressant mechanism — SSRIs raise SRT -> raise BDNF -> .
                         neuroplasticity -> depression recovery.)
    SRT -> OX :  -0.10  (serotonin promotes sleep onset.)
    SRT -> ACh:  0.00   (no direct coupling)
    SRT -> ADN:  0.00   (no direct coupling)
    SRT -> ECB:  0.00   (no direct coupling)
    SRT -> VP :  0.00   (no direct coupling)
    SRT -> CRH:  +0.10   (5-HT2C depolarizes PVN CRH neurons —
                         ~half of CRH neurons coexpress the receptor;
                         Heisler et al., J Neurosci 2007.)
    SRT -> EPI:  0.00   (no direct coupling)
    SRT -> MEL:  0.00   (no direct coupling)

════════════════════════════════════════════════════════════════════════
SPECIAL DYNAMICS
════════════════════════════════════════════════════════════════════════

Subtype-weighted effective level:
    5-HT1A (anxiolytic) promotes calm signaling, 5-HT2A
    (hallucinogenic) promotes excitatory signaling. The net effect
    is neutral at a 50/50 balance, biased up or down by the
    relative receptor weights.

    balance = (ht1a - ht2a) / total
    subtype_effective = base * (1.0 + 0.3 * balance)
    (finite; no range bound)

Phasic boost:
    Phasic bursts activate low-affinity 5-HT2A (excitatory)
    receptors, adding signaling beyond the tonic baseline.

    effective = base + phasic_level * ht2a_weight * 0.2
    (finite; no range bound)

    Tonic level activates high-affinity 5-HT1A (anxiolytic). Phasic
    bursts activate low-affinity 5-HT2A (excitatory).

BDNF recovery driver:
    Serotonin drives BDNF expression — this is why SSRIs help
    depression. When cortisol clears below the stress-phase gate
    (0.06) and BDNF is below baseline, BDNF gets a recovery boost
    proportional to serotonin level.

    recovery = srt_level * bdnf_recovery_rate * dt_scale


════════════════════════════════════════════════════════════════════════
MATHEMATICAL FORMULAS
════════════════════════════════════════════════════════════════════════

Homeostatic force (with autoreceptor nonlinearity):
    Same as dopamine — see dopamine.py for the general formula.

Effective level:
    effective = level * receptor_sensitivity * desensitization * internalization
    (finite; no range bound)

Subtype-weighted effective level:
    ht1a = receptor_subtypes[0]
    ht2a = receptor_subtypes[1]
    total = ht1a + ht2a
    balance = (ht1a - ht2a) / total
    subtype_effective = base * (1.0 + 0.3 * balance)
    (finite; no range bound)

Phasic boost:
    effective = base + phasic_level * ht2a_weight * 0.2
    (finite; no range bound)

Coupling force, vesicular pool, tonic/phasic, receptor adaptation,
baseline adaptation: same general formulas as dopamine.py.


════════════════════════════════════════════════════════════════════════
CIRCADIAN MODULATION
════════════════════════════════════════════════════════════════════════

    modifier = 1.0 - 0.10 * melatonin_factor

Serotonin is the precursor to melatonin. Reduced at night when
melatonin production is high (biochemical conversion).


════════════════════════════════════════════════════════════════════════
BRAIN WAVE COUPLING
════════════════════════════════════════════════════════════════════════

    Serotonin -> alpha (mood stability, cortical idling)


════════════════════════════════════════════════════════════════════════
ROLE IN EMERGENT PHASES
════════════════════════════════════════════════════════════════════════

Valence equation:
    valence = DA*0.25 + SRT*0.25 + OXY*0.10 + END*0.15 + NE*0.10
            - CORT*0.35 - glu_excess*0.15 + DA*SRT*0.10
    (serotonin weight = 0.25 — mood stability)
    (DA × SRT synergy = 0.10 — balanced mood when both high)

Stress phase:
    CORT > 0.06 + NE > 0.45 + SRT < 0.35 + hysteresis
    (low serotonin is a stress indicator; the cortisol gate sits
    inside the substrate's measured envelope — peak ~0.084)

Sleep-state role:
    When the sleep-wake network runs, serotonin is driven toward
    clamp(SRT_BASE + SRT_FROM_LC * lc - SRT_FROM_REM * rem, 0, 1)
    * amino_acid_capacity — the REM-off dorsal raphe profile:
    waking 0.39, NREM 0.22, REM 0.07. The tryptophan economy gates
    the target (latent — pools are held at fed equilibrium by
    constant nutritional influx; no meal channel is wired).

BDNF/plasticity:
    plasticity_gate = BDNF * (1 - CORT * 0.5)
    (serotonin drives BDNF, which drives plasticity)


════════════════════════════════════════════════════════════════════════
APPLICATION IN GENESIS
════════════════════════════════════════════════════════════════════════

There is no per-chemical impulse clamp: ``neuro_impulse`` delivers
the magnitude the sender asks for (attenuated by the vesicular
release pool, clipped only by the level velocity limit and the
global [0, 1] level clamp — cortisol and NE carry tighter dedicated
caps (0.80 / 0.90), serotonin does not). Serotonin is not one of the
hypothalamic peptides, so the wave→chemical transduction channel
does not drive it either.

Python modules that send serotonin impulses:
    - limbic_system/emotional_regulator.py: comfort, pleasure,
      social warmth/bonding, motivation, overwhelm/stress resets,
      plasticity and hidden-stress restoration (BDNF co-boost),
      valence maintenance
    - Self_World/Python/sleep/meditation.py: +0.08 settling, +0.03
    - Outer_World/Python/games/arcade.py: +0.04 on game win

Python modules that read serotonin:
    - limbic_system/emotion.py: maps to EmotionalState (all 18
      chemicals feed the state vector)
    - limbic_system/emotional_regulator.py: homeostatic regulation,
      valence/alertness maintenance
    - Inner_World/Python/memory/memory.py: carried in the 12-wide emotional
      tag vector; the consolidation weight itself is computed in
      Rust (state/memory.rs update_gating)
    - Inner_World/Python/brain_waves.py: suppresses the gamma band gain
      (5-HT narrows gamma)
    - Self_World/Rust/daemon: coupling matrix, arousal equation, memory gating,
      active-inference precision

Typical impulse scenarios:
    - Comfort: +0.03·comfort_dampening (emotional_regulator)
    - Pleasure: +pleasure (emotional_regulator)
    - Overwhelm reset: +0.3·social_modulation, raw (emotional_regulator)
    - Stress reset: +0.2·social_modulation, raw (emotional_regulator)
    - Motivation: +motivation·0.3 (emotional_regulator)
    - Plasticity restoration: +0.05 / +0.02 raw, paired with BDNF
      (emotional_regulator)
    - Valence maintenance: +0.01 (emotional_regulator)
    - Meditation settle: +0.08, +0.03 (Self_World/Python/sleep/meditation.py)
    - Game win: +0.04 (Outer_World/Python/games/arcade.py)
"""

from __future__ import annotations

from dataclasses import dataclass

from Self_World.Python.genesis_client.protocol import CHEM_SEROTONIN

__all__ = ["CHEM_SEROTONIN", "Serotonin"]


@dataclass(frozen=True, slots=True)
class Serotonin:
    """Serotonin — mood stability and the antidepressant mechanism.

    Level is fractional receptor occupancy on the
    physiological band ≈0.0004–0.69 — never a normalized 0–1
    fraction.

    All values synchronized with Self_World/Rust/neurochemical/serotonin.rs
    (this chemical's math — occupancy, concentration, physiological
    bounds) and Self_World/Rust/state/neurochemical.rs (the shared
    dynamics).
    """

    index: int = CHEM_SEROTONIN
    name: str = "serotonin"
    baseline: float = 0.40
    receptor_adaptation_multiplier: float = 0.9
    receptor_subtypes: tuple[str, str] = ("5-HT1A", "5-HT2A")
    receptor_subtype_balance: tuple[float, float] = (0.50, 0.50)
    origin: tuple[str, ...] = ("dorsal raphe", "median raphe")
    projections: tuple[str, ...] = (
        "cortex",
        "hippocampus",
        "amygdala",
        "basal ganglia",
        "hypothalamus",
    )
    receptors: tuple[str, ...] = (
        "5-HT1A",
        "5-HT1B",
        "5-HT1D",
        "5-HT2A",
        "5-HT2C",
        "5-HT3",
        "5-HT4",
        "5-HT5",
        "5-HT6",
        "5-HT7",
    )
    circadian_modifier: str = "1.0 - 0.10 * melatonin_factor"
    role: str = "mood stability, wellbeing, BDNF expression, sleep"
