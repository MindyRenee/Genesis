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

Index order: DA, SRT, NE, ACh, GABA, GLU, CORT, OXY, END,
HIST, ADN, BDNF, ECB, VP, CRH, OX, EPI, MEL

    coupling_matrix[2][j] — how source j influences norepinephrine.
    Deviation-gated: only sources ABOVE baseline couple (negative
    deviations clamp at -AUTORECEPTOR_THRESHOLD); suprathreshold
    gain 2.0; Hill level gate (n=2, EC50=baseline); state-dependent
    gain clamp [0.7, 1.3]; scaled by COUPLING_SCALE = 0.15.
    Weights are literature tiers: ±0.05 weak, ±0.10 moderate,
    ±0.15 strong, ±0.20 dominant, ±0.30 axis-defining.

    DA   -> NE  : -0.10  (D2 autoreceptors on LC inhibit firing/release
                          (Aghajanian & Bunney, 1977).)
    SRT  -> NE  : -0.10  (5-HT inhibits LC via 5-HT1A — net inhibitory tone
                          (Aston-Jones et al., 1991).)
    ACh  -> NE  : +0.10  (nAChR excites LC neurons (Engberg & Svensson, 1980).)
    GABA -> NE  : -0.20  (dense GABAergic inhibition of LC (PGi) — dominant
                          inhibitory input (Aston-Jones et al., 2004).)
    GLU  -> NE  : +0.15  (PGi glutamate is the major fast excitatory drive to
                          LC (Ennis & Aston-Jones, 1988).)
    CORT -> NE  : +0.05  (GR induces TH/PNMT, sustaining LC output during
                          stress (Makino et al., 2002) — weak.)
    OXY  -> NE  : -0.05  (OXT attenuates LC/HPA stress responses — weak,
                          mostly indirect (Neumann, 2002).)
    END  -> NE  : -0.20  (MOR densely expressed on LC noradrenergic dendrites;
                          β-endorphin directly inhibits NE release — canonical
                          (Van Bockstaele, J Neurosci 1996; Bird & Kuhar,
                          1977).)
    HIST -> NE  : +0.10  (histamine excites LC via H1 postsynaptic (arousal);
                          H3 presynaptic inhibition counteracts — net modest
                          excitation (Korotkova, 2005).)
    ADN  -> NE  : -0.10  (A1 presynaptic inhibition of NE release — classic
                          heteroreceptor.)
    BDNF -> NE  : +0.10  (TrkB trophic maintenance of LC neurons (Matsumoto et
                          al.).)
    ECB  -> NE  : -0.10  (CB1 presynaptic inhibition of NE release (Schlicker
                          & Kathmann, 2001).)
    VP   -> NE  : +0.05  (AVP excites LC / synergizes with CRH in the stress
                          axis — weak.)
    CRH  -> NE  : +0.15  (CRH is the dominant excitatory peptidergic input to
                          LC via CRH1 — direct depolarization (Valentino,
                          Brain Res 1983; Curtis et al., JPET 1997).)
    OX   -> NE  : +0.15  (OX1R directly excites LC — densest orexin projection
                          target (Hagan et al., 1999; Horvath, 1999).)
    EPI  -> NE  : +0.05  (adrenal EPI feeds arousal indirectly via
                          vagal/NTS→LC — weak.)
    MEL  -> NE  : -0.10  (melatonin reduces LC firing/NE release.)
════════════════════════════════════════════════════════════════════════
COUPLING: HOW NOREPINEPHRINE AFFECTS OTHERS (matrix column 2)
════════════════════════════════════════════════════════════════════════

Index order: DA, SRT, NE, ACh, GABA, GLU, CORT, OXY, END,
HIST, ADN, BDNF, ECB, VP, CRH, OX, EPI, MEL

    coupling_matrix[j][2] — how norepinephrine influences target j.
    Deviation-gated: only sources ABOVE baseline couple (negative
    deviations clamp at -AUTORECEPTOR_THRESHOLD); suprathreshold
    gain 2.0; Hill level gate (n=2, EC50=baseline); state-dependent
    gain clamp [0.7, 1.3]; scaled by COUPLING_SCALE = 0.15.
    Weights are literature tiers: ±0.05 weak, ±0.10 moderate,
    ±0.15 strong, ±0.20 dominant, ±0.30 axis-defining.

    NE   -> DA  : +0.10  (α1-adrenoceptor excitation of VTA DA neurons
                          (Grenhoff & Svensson, 1993).)
    NE   -> SRT : +0.15  (α1-adrenoceptors provide obligatory tonic excitatory
                          drive to DRN 5-HT neurons (Brown et al., J Neurosci
                          2002; Baraban & Aghajanian, 1980).)
    NE   -> ACh : +0.10  (α1-adrenoceptor excites BF cholinergic neurons (Fort
                          et al., 1995; Tzavara et al., Mol Psychiatry 2006).)
    NE   -> GABA: -0.10  (presynaptic α2 inhibits GABA release; NA inhibits
                          VLPO/BF sleep-promoting GABA neurons (Matsuo et al.,
                          J Neurophysiol 2003).)
    NE   -> GLU : +0.10  (α1-adrenoceptor induces EPSCs in PFC L5 pyramidal
                          cells — parallels 5-HT2A (Marek & Aghajanian, JPET
                          1999).)
    NE   -> CORT: +0.00  (no documented direct effect — acts upstream via
                          CRH→ACTH.)
    NE   -> OXY : +0.10  (α1-adrenergic input excites magnocellular OT neurons
                          — obligatory for the milk-ejection burst (Daftary et
                          al., J Neurosci 1998; Crowley & Armstrong,
                          Endocrinology 1993).)
    NE   -> END : +0.05  (β-adrenergic agonists stimulate β-END secretion from
                          melanotrophs — isoprenaline-stimulated release
                          canonical (Stack & Surprenant, J Physiol 1991) —
                          weak.)
    NE   -> HIST: +0.10  (α1-adrenergic excitation of TMN neurons.)
    NE   -> ADN : +0.00  (level owned by the dedicated sleep-pressure
                          mechanism (Process-S accumulation + glymphatic
                          clearance); no chemical in the set gates adenosine
                          release directly.)
    NE   -> BDNF: +0.10  (desipramine (NRI) increases BDNF mRNA in
                          cortex/hippocampus, reversing corticosterone
                          suppression (PMC1513636).)
    NE   -> ECB : +0.10  (α1-adrenergic (Gq) receptors elevate 2-AG (Turu et
                          al., 2009).)
    NE   -> VP  : +0.10  (NE/EPI icv stimulate AVP release (partly via
                          histaminergic intermediates) — classic AVP drive
                          (Endocrinology 140:3713, 1999).)
    NE   -> CRH : +0.15  (α1-adrenergic excitation of PVN CRH neurons —
                          canonical stress drive (Daftary et al., J Neurosci
                          1998).)
    NE   -> OX  : -0.15  (α2-adrenoceptor hyperpolarization of orexin neurons
                          (Li & van den Pol, J Neurosci 2005).)
    NE   -> EPI : +0.10  (sympathetic chain.)
    NE   -> MEL : +0.00  (no documented direct coupling.)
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
    — it tracks LC firing and is suppressed by
    the REM-on population, giving the measured profile: wake 0.30,
    NREM 0.05,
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
            - cort_stress*0.35*(1 - SRT_STRESS_BUFFER*srt_excess)
            - glu_excess*0.15 + DA*SRT*0.10
    (cort_stress drag is damped by elevated serotonin — the 5-HT1A
    defensive-system buffer on aversive affect; see
    state/neurochemical.rs SEROTONIN_STRESS_BUFFER)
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
    - frontal_lobe/prefrontal.py: attended-content NE tagging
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

    # Every field below is read literally by chemistry.describe()
    # (Self_World/Python/chemistry.py) for the status/self-inquiry atlas.
    index: int = CHEM_NOREPINEPHRINE  # noqa: V107
    name: str = "norepinephrine"  # noqa: V107
    baseline: float = 0.30  # noqa: V107
    receptor_adaptation_multiplier: float = 1.1  # noqa: V107
    receptor_subtypes: tuple[str, str] = ("alpha-AR", "beta-AR")  # noqa: V107
    receptor_subtype_balance: tuple[float, float] = (1.0, 1.0)  # noqa: V107
    origin: tuple[str, ...] = ("locus coeruleus",)  # noqa: V107
    projections: tuple[str, ...] = (  # noqa: V107
        "cortex",
        "hippocampus",
        "amygdala",
        "spinal cord",
    )
    receptors: tuple[str, ...] = ("alpha-1", "alpha-2", "beta-1", "beta-2")  # noqa: V107
    circadian_modifier: str = "1.0 (no circadian modulation)"  # noqa: V107
    role: str = "arousal, vigilance, active data work"  # noqa: V107
    hard_clamp_max: float = 0.90  # noqa: V107
