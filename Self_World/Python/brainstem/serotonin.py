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

Index order: DA, SRT, NE, ACh, GABA, GLU, CORT, OXY, END,
HIST, ADN, BDNF, ECB, VP, CRH, OX, EPI, MEL

    coupling_matrix[1][j] — how source j influences serotonin.
    Deviation-gated: only sources ABOVE baseline couple (negative
    deviations clamp at -AUTORECEPTOR_THRESHOLD); suprathreshold
    gain 2.0; Hill level gate (n=2, EC50=baseline); state-dependent
    gain clamp [0.7, 1.3]; scaled by COUPLING_SCALE = 0.15.
    Weights are literature tiers: ±0.05 weak, ±0.10 moderate,
    ±0.15 strong, ±0.20 dominant, ±0.30 axis-defining.

    DA   -> SRT : -0.10  (D2 receptors on DRN neurons inhibit serotonergic
                          firing (Aman et al., 2007).)
    NE   -> SRT : +0.15  (α1-adrenoceptors provide obligatory tonic excitatory
                          drive to DRN 5-HT neurons (Brown et al., J Neurosci
                          2002; Baraban & Aghajanian, 1980).)
    ACh  -> SRT : +0.05  (nAChR activation increases 5-HT release; muscarinic
                          effects mixed — weak net positive (Li et al., 1998).)
    GABA -> SRT : -0.15  (DRN GABA interneurons + GABA-A on 5-HT neurons —
                          major inhibitory input (Tao & Auerbach, 2000).)
    GLU  -> SRT : +0.15  (ionotropic glutamate excites DRN 5-HT neurons
                          (Levine & Jacobs, 1992).)
    CORT -> SRT : -0.10  (GR activation reduces 5-HT release/turnover acutely
                          (Chaouloff, 1993).)
    OXY  -> SRT : +0.10  (OTR on DRN neurons; OXT–5-HT coupling in social
                          reward (Dölen et al., Nature 2013).)
    END  -> SRT : +0.10  (MOR disinhibits DRN via GABA interneurons; morphine
                          raises 5-HT release (Tao & Auerbach, 1995).)
    HIST -> SRT : +0.10  (H1-mediated direct excitation of DRN 5-HT neurons
                          (Brown et al., J Neurosci 2002).)
    ADN  -> SRT : -0.05  (A1-mediated inhibition of 5-HT release/firing — weak
                          (Adell & Artigas).)
    BDNF -> SRT : +0.10  (TrkB trophic support of 5-HT neurons; raises 5-HT
                          turnover (Siuciak et al., 1996).)
    ECB  -> SRT : +0.05  (low-dose cannabinoids raise DRN firing via
                          glutamatergic disinhibition; CB1 can inhibit release
                          — net weak positive (Bambico et al., J Neurosci
                          2007).)
    VP   -> SRT : +0.00  (no documented direct coupling.)
    CRH  -> SRT : -0.10  (CRF (esp. CRF1) inhibits DRN 5-HT firing/release at
                          low dose (Kirby et al., 2000; Price et al., 2002).)
    OX   -> SRT : +0.15  (direct OX2R/OX1R excitation of DRN 5-HT neurons
                          (Brown, J Neurosci 2002; Liu, J Neurosci 2002).)
    EPI  -> SRT : +0.00  (no documented direct coupling.)
    MEL  -> SRT : -0.05  (MT1/MT2 in raphe weakly reduce 5-HT turnover —
                          weak/indirect.)
════════════════════════════════════════════════════════════════════════
COUPLING: HOW SEROTONIN AFFECTS OTHERS (matrix column 1)
════════════════════════════════════════════════════════════════════════

Index order: DA, SRT, NE, ACh, GABA, GLU, CORT, OXY, END,
HIST, ADN, BDNF, ECB, VP, CRH, OX, EPI, MEL

    coupling_matrix[j][1] — how serotonin influences target j.
    Deviation-gated: only sources ABOVE baseline couple (negative
    deviations clamp at -AUTORECEPTOR_THRESHOLD); suprathreshold
    gain 2.0; Hill level gate (n=2, EC50=baseline); state-dependent
    gain clamp [0.7, 1.3]; scaled by COUPLING_SCALE = 0.15.
    Weights are literature tiers: ±0.05 weak, ±0.10 moderate,
    ±0.15 strong, ±0.20 dominant, ±0.30 axis-defining.

    SRT  -> DA  : -0.15  (5-HT2C tonic inhibition of accumbal/striatal DA
                          release (De Deurwaerdère et al., J Neurosci 2004);
                          matrix value inert — region override applies.)
    SRT  -> NE  : -0.10  (5-HT inhibits LC via 5-HT1A — net inhibitory tone
                          (Aston-Jones et al., 1991).)
    SRT  -> ACh : -0.05  (presynaptic 5-HT1B/5-HT3 inhibit striatal/cortical
                          ACh release; 5-HT2A facilitates — net weak negative
                          (Gillet et al., 1985; Jackson et al., 1988).)
    SRT  -> GABA: +0.10  (5-HT excites cortical interneurons (5-HT2A/5-HT3)
                          raising GABA release; inhibits VLPO sleep GABA
                          neurons — region-dependent, net weak positive.)
    SRT  -> GLU : +0.10  (5-HT2A raises glutamatergic EPSCs on PFC L5
                          pyramidal cells (Aghajanian & Marek, Brain Res 1999;
                          Béïque et al., PNAS 2007).)
    SRT  -> CORT: +0.00  (no documented direct effect — acts upstream via
                          CRH→ACTH.)
    SRT  -> OXY : +0.10  (5-HT stimulates OT secretion; SSRI→OT.)
    SRT  -> END : +0.10  (5-HT stimulates β-END release.)
    SRT  -> HIST: -0.10  (5-HT restrains TMN firing.)
    SRT  -> ADN : +0.00  (level owned by the dedicated sleep-pressure
                          mechanism (Process-S accumulation + glymphatic
                          clearance); no chemical in the set gates adenosine
                          release directly.)
    SRT  -> BDNF: +0.10  (antidepressants/5-HT upregulate BDNF via CREB;
                          fluoxetine effect abolished by CREB ablation
                          (PMC9698349).)
    SRT  -> ECB : +0.00  (no documented direct coupling.)
    SRT  -> VP  : +0.10  (5-HT increases AVP mRNA in PVN and plasma AVP —
                          mediates the vasopressin stress response (Jørgensen
                          et al., J Neuroendocrinol 2003; Vacher et al., J
                          Neurosci 2002).)
    SRT  -> CRH : +0.10  (serotonin depolarizes PVN CRH neurons via 5-HT2C —
                          ~half of CRH neurons coexpress the receptor; 5-HT2C
                          knockout blunts 5-HT-evoked CRH/corticosterone
                          release (Heisler et al., J Neurosci 2007); 5-HT1A/2A
                          agonists raise corticosterone, as do SSRIs acutely.)
    SRT  -> OX  : -0.10  (serotonin inhibits orexin neurons via 5-HT1A —
                          promotes sleep onset (Muraki et al., 2004).)
    SRT  -> EPI : -0.05  (5-HT inhibits adrenal medullary catecholamine
                          release via 5-HT1 — weak inhibitory.)
    SRT  -> MEL : +0.00  (no documented direct coupling.)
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
            - cort_stress*0.35*(1 - SRT_STRESS_BUFFER*srt_excess)
            - glu_excess*0.15 + DA*SRT*0.10
    (cort_stress drag is damped by elevated serotonin — the 5-HT1A
    defensive-system buffer on aversive affect; see
    state/neurochemical.rs SEROTONIN_STRESS_BUFFER)
    (serotonin weight = 0.25 — mood stability)
    (DA × SRT synergy = 0.10 — balanced mood when both high)

Stress phase:
    CORT > 0.06 + NE > 0.45 + SRT < 0.35 + hysteresis
    (low serotonin is a stress indicator; the cortisol gate sits
    inside the substrate's measured envelope — peak ~0.084)

Sleep-state role:
    When the sleep-wake network runs, serotonin is driven toward
    clamp(SRT_BASE + SRT_FROM_LC * lc - SRT_FROM_REM * rem, 0, 1)
    — the REM-off dorsal raphe profile:
    waking 0.39, NREM 0.22, REM 0.07.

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

    # Every field below is read literally by chemistry.describe()
    # (Self_World/Python/chemistry.py) for the status/self-inquiry atlas.
    index: int = CHEM_SEROTONIN  # noqa: V107
    name: str = "serotonin"  # noqa: V107
    baseline: float = 0.40  # noqa: V107
    receptor_adaptation_multiplier: float = 0.9  # noqa: V107
    receptor_subtypes: tuple[str, str] = ("5-HT1A", "5-HT2A")  # noqa: V107
    receptor_subtype_balance: tuple[float, float] = (0.50, 0.50)  # noqa: V107
    origin: tuple[str, ...] = ("dorsal raphe", "median raphe")  # noqa: V107
    projections: tuple[str, ...] = (  # noqa: V107
        "cortex",
        "hippocampus",
        "amygdala",
        "basal ganglia",
        "hypothalamus",
    )
    receptors: tuple[str, ...] = (  # noqa: V107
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
    circadian_modifier: str = "1.0 - 0.10 * melatonin_factor"  # noqa: V107
    role: str = "mood stability, wellbeing, BDNF expression, sleep"  # noqa: V107
