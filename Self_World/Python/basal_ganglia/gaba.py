"""GABA — primary inhibitory neurotransmitter; calms glutamate.

════════════════════════════════════════════════════════════════════════
BIOLOGY
════════════════════════════════════════════════════════════════════════

Origin:
    Inhibitory interneurons (ubiquitous throughout the brain)
    VLPO (ventrolateral preoptic nucleus) — sleep-promoting GABA
    neurons

Projections:
    Throughout the brain. GABA is the brain's main inhibitory
    neurotransmitter, present in ~25-40% of all synapses.

Receptors:
    GABA-A — ionotropic, Cl- channel, fast inhibition. Target of
        benzodiazepines (allosteric modulation).
    GABA-B — metabotropic, Gi-coupled, slow inhibition.

No subtype differentiation modeled (default_receptor_subtypes = [1.0, 1.0]).


════════════════════════════════════════════════════════════════════════
DEFAULT BASELINE
════════════════════════════════════════════════════════════════════════

    baseline = 0.50

~200 nM extracellular. Main inhibitory transmitter. Always active.
The GLU/GABA balance is the primary E/I (excitation/inhibition) axis.


════════════════════════════════════════════════════════════════════════
RECEPTOR ADAPTATION MULTIPLIER
════════════════════════════════════════════════════════════════════════

    multiplier = 0.9

GABA-A receptor turnover is moderate — slightly slower than the
baseline reference (glutamate at 1.0×).


════════════════════════════════════════════════════════════════════════
COUPLING: HOW OTHERS AFFECT GABA (matrix row 4)
════════════════════════════════════════════════════════════════════════

Index order: DA, SRT, NE, ACh, GABA, GLU, CORT, OXY, END,
HIST, ADN, BDNF, ECB, VP, CRH, OX, EPI, MEL

    coupling_matrix[4][j] — how source j influences gaba.
    Deviation-gated: only sources ABOVE baseline couple (negative
    deviations clamp at -AUTORECEPTOR_THRESHOLD); suprathreshold
    gain 2.0; Hill level gate (n=2, EC50=baseline); state-dependent
    gain clamp [0.7, 1.3]; scaled by COUPLING_SCALE = 0.15.
    Weights are literature tiers: ±0.05 weak, ±0.10 moderate,
    ±0.15 strong, ±0.20 dominant, ±0.30 axis-defining.

    DA   -> GABA: -0.10  (D2 presynaptic inhibition of GABA release
                          (striatum); D1 facilitation in some circuits — net
                          negative (Pisani et al., J Neurosci 2000).)
    SRT  -> GABA: +0.10  (5-HT excites cortical interneurons (5-HT2A/5-HT3)
                          raising GABA release; inhibits VLPO sleep GABA
                          neurons — region-dependent, net weak positive.)
    NE   -> GABA: -0.10  (presynaptic α2 inhibits GABA release; NA inhibits
                          VLPO/BF sleep-promoting GABA neurons (Matsuo et al.,
                          J Neurophysiol 2003).)
    ACh  -> GABA: +0.10  (α4β2* nAChRs tonically drive GABA release in
                          cortex/striatum/hippocampus (McClure-Begley et al.;
                          Alkondon & Albuquerque, 2008).)
    GLU  -> GABA: +0.15  (ionotropic excitation drives interneuron
                          firing/release — activity-dependent feedback
                          inhibition, the core E/I gain-control mechanism.)
    CORT -> GABA: -0.10  (chronic glucocorticoids suppress GABAergic tone
                          (acute effects variable).)
    OXY  -> GABA: +0.15  (OTR excites GABAergic interneurons → large rise in
                          sIPSCs (hippocampus, amygdala;
                          Mühlethaler/Zaninetti, EJN 2000).)
    END  -> GABA: -0.15  (β-endorphin/MOR presynaptically inhibits GABA
                          release — the classic disinhibition mechanism
                          (Vaughan & Christie, Nature 1997; Capogna et al., J
                          Physiol 1993).)
    HIST -> GABA: -0.10  (H3 heteroreceptors inhibit GABA release (H1
                          excitation of some GABA neurons counteracts — Haas &
                          Panula, 2003).)
    ADN  -> GABA: -0.05  (A1 presynaptically inhibits GABA release; A2A
                          excites VLPO GABA neurons — net weak negative
                          (Arrigoni/Chamberlin).)
    BDNF -> GABA: +0.10  (BDNF supports interneuron maturation/GABA release
                          (Henneberger/Rutherford).)
    ECB  -> GABA: -0.15  (CB1-mediated DSI — presynaptic GABA suppression is
                          the best-known ECB effect (Kano et al., Physiol Rev
                          2009).)
    VP   -> GABA: +0.05  (AVP modulates/increases GABA release (SON, amygdala)
                          — weak.)
    CRH  -> GABA: +0.10  (CRF increases mIPSC frequency/GABA release via CRFR1
                          in CeA (Roberto et al., Biol Psychiatry 2010).)
    OX   -> GABA: -0.05  (orexin excites wake-active BF GABA neurons but can
                          raise GABA release elsewhere — net weak negative vs
                          sleep-promoting GABA.)
    EPI  -> GABA: -0.10  (adrenergic presynaptic suppression, paralleling NE.)
    MEL  -> GABA: +0.10  (melatonin potentiates GABAergic transmission.)
════════════════════════════════════════════════════════════════════════
COUPLING: HOW GABA AFFECTS OTHERS (matrix column 4)
════════════════════════════════════════════════════════════════════════

Index order: DA, SRT, NE, ACh, GABA, GLU, CORT, OXY, END,
HIST, ADN, BDNF, ECB, VP, CRH, OX, EPI, MEL

    coupling_matrix[j][4] — how gaba influences target j.
    Deviation-gated: only sources ABOVE baseline couple (negative
    deviations clamp at -AUTORECEPTOR_THRESHOLD); suprathreshold
    gain 2.0; Hill level gate (n=2, EC50=baseline); state-dependent
    gain clamp [0.7, 1.3]; scaled by COUPLING_SCALE = 0.15.
    Weights are literature tiers: ±0.05 weak, ±0.10 moderate,
    ±0.15 strong, ±0.20 dominant, ±0.30 axis-defining.

    GABA -> DA  : -0.20  (VTA GABA interneurons + striatal GABA-A — dominant
                          inhibitory input (Johnson & North, 1992).)
    GABA -> SRT : -0.15  (DRN GABA interneurons + GABA-A on 5-HT neurons —
                          major inhibitory input (Tao & Auerbach, 2000).)
    GABA -> NE  : -0.20  (dense GABAergic inhibition of LC (PGi) — dominant
                          inhibitory input (Aston-Jones et al., 2004).)
    GABA -> ACh : -0.10  (GABAergic inhibition of BF cholinergic neurons;
                          GABA-A on cholinergic terminals (Beani et al., JPET
                          1986).)
    GABA -> GLU : -0.30  (dominant feedforward/feedback inhibition of
                          pyramidal output — the E/I brake; the strongest
                          coupling in the matrix.)
    GABA -> CORT: -0.15  (tonic GABAergic inhibition of PVN CRH neurons; GABA
                          antagonists raise corticosterone (Endocrinology
                          118:360, 1986).)
    GABA -> OXY : +0.10  (normally inhibitory, but GABA becomes excitatory on
                          OT neurons in lactation — kept weak positive
                          (Brussaard et al.; Israel et al.).)
    GABA -> END : -0.10  (GABAergic mechanisms inhibit resting and
                          stress-stimulated β-END; bicuculline raises,
                          muscimol blocks (Petraglia et al., Endocrinology
                          1986).)
    GABA -> HIST: -0.15  (GABAergic VLPO/galanin input is the principal
                          off-switch for TMN during sleep (Sherin et al.,
                          Science 1996).)
    GABA -> ADN : +0.00  (level owned by the dedicated sleep-pressure
                          mechanism (Process-S accumulation + glymphatic
                          clearance); no chemical in the set gates adenosine
                          release directly.)
    GABA -> BDNF: -0.05  (adult GABA is inhibitory → reduces
                          activity-dependent BDNF; the depolarizing-GABA→BDNF
                          pathway exists only in development (Berninger et
                          al., Development 1995).)
    GABA -> ECB : -0.05  (GABA hyperpolarizes the postsynaptic cell → lowers
                          Ca²⁺ → less eCB synthesis — net weak negative.)
    GABA -> VP  : -0.15  (GABA-A/GABA-B inhibition of vasopressin MNCs;
                          mediates baroreceptor suppression; preferentially
                          inhibits AVP vs OT neurons (Li & Stern, J
                          Neuroendocrinol 2004).)
    GABA -> CRH : -0.15  (tonic GABAergic inhibition of PVN CRH neurons; GABA
                          antagonists raise corticosterone (Endocrinology
                          118:360, 1986).)
    GABA -> OX  : -0.15  (VLPO sleep-promoting GABA/galanin neurons are the
                          principal inhibitory input — the sleep switch (Saper
                          et al.).)
    GABA -> EPI : -0.10  (inhibition of sympathoadrenal drive.)
    GABA -> MEL : -0.10  (functional GABA-A receptors on pinealocytes inhibit
                          melatonin synthesis.)
════════════════════════════════════════════════════════════════════════
SPECIAL DYNAMICS
════════════════════════════════════════════════════════════════════════

Allosteric modulation (GABA-A):
    When gaba_a_allosteric > 0, GABA's effective level is multiplied
    by (1 + allosteric * 0.5). This models benzodiazepine-like
    enhancement of GABA-A sensitivity.

    effective = base * (1 + gaba_a_allosteric * 0.5)
    (non-finite results fall back to base — there is NO range clamp)

    This field is reserved for future IPC-driven pharmacological
    modulation. It is not currently driven by any daemon dynamics —
    the Python cognitive mind boosts GABA directly via impulses
    instead.

Network-driven release (sleep):
    GABA is one of six network-driven chemicals. When the sleep-wake
    network is running, the generic loop skips it and GABA relaxes
    toward a target composed from the network's populations:

        gaba_target = GABA_BASE + GABA_FROM_VLPO * vlpo * (1 - rem)
                      - GABA_FROM_REM * rem

    The VLPO (ventrolateral preoptic) population drives GABA up in
    NREM; the REM-on population suppresses it — the sleep-promoting
    half of the flip-flop this chemical feeds.

GABA disinhibition:
    When GABA is very high (>0.8) AND ACh is high (>0.6), GABA
    interneurons inhibit other GABA interneurons, disinhibiting
    glutamate. Paradoxically, very high GABA can promote excitatory
    transmission through disinhibition circuits.

    if gaba_eff > 0.8 and ach_eff > 0.6:
        disinhibition = (gaba_eff - 0.8) * (ach_eff - 0.6) * 0.5
        glutamate_level += disinhibition * dt


════════════════════════════════════════════════════════════════════════
MATHEMATICAL FORMULAS
════════════════════════════════════════════════════════════════════════

Homeostatic force, coupling force, vesicular pool, tonic/phasic,
receptor adaptation, baseline adaptation: same general formulas as
dopamine.py.

Effective level (with allosteric modulation):
    base = subtype_effective_level()
    effective = base * (1 + gaba_a_allosteric * 0.5)
    (non-finite results fall back to base — no range clamp)

GABA disinhibition:
    if gaba_eff > 0.8 and ach_eff > 0.6:
        disinhibition = (gaba_eff - 0.8) * (ach_eff - 0.6) * 0.5
        glutamate_level += disinhibition * dt


════════════════════════════════════════════════════════════════════════
CIRCADIAN MODULATION
════════════════════════════════════════════════════════════════════════

    modifier = 1.0 (no circadian modulation)

GABA has no dedicated circadian baseline modifier. Its sleep-
promoting function is driven by the arousal equation (sleep
promoter weight 0.25) and the VLPO inhibition of orexin.


════════════════════════════════════════════════════════════════════════
BRAIN WAVE COUPLING
════════════════════════════════════════════════════════════════════════

No direct GABA -> alpha/beta coupling exists. GABA reaches the
oscillators two real ways: (1) Inner_World/Python/brain_waves.py reads the
GABA level into the gamma band's E/I computation
(sqrt(GLUTAMATE·GABA) — inhibitory drive on gamma), and (2) the
sleep_promoters equation (GABA·0.25 weight) lets GABAergic tone
push the arousal/sleep balance toward the NREM architecture that
generates alpha/delta.


════════════════════════════════════════════════════════════════════════
ROLE IN EMERGENT PHASES
════════════════════════════════════════════════════════════════════════

Arousal equation (sleep promoter):
    sleep_promoters = GABA*0.25 + ADN*0.65 + MEL*0.35
    (GABA weight = 0.25 — primary inhibitory. Toned down from 0.30
    because GABA's baseline (0.50) is high even during wakefulness;
    at 0.30 the sleep promoters exceeded the arousal promoters at
    baseline, making the Wilson-Cowan equilibrium dip too low at
    night.)

Alert phase:
    GABA < 0.40 + hysteresis (low GABA required for alertness)


════════════════════════════════════════════════════════════════════════
APPLICATION IN GENESIS
════════════════════════════════════════════════════════════════════════

No magnitude clamp:
    Impulses carry no per-chemical magnitude cap — the substrate
    bounds impulse *velocity* (±1) and sanitizes the level, but the
    delivered dose itself is unclamped.

Python modules that send GABA impulses:
    - emotional_regulator.py: calming, comfort, stress reduction,
      sleep preparation, social bonding, overwhelm/anxiolytic paths

Python modules that read GABA:
    - emotion.py: maps to EmotionalState (arousal reduction)
    - emotional_regulator.py: homeostatic regulation
    - Inner_World/Python/brain_waves.py: GABA level feeds the gamma band
      E/I computation (inhibitory drive term, sqrt(GLU·GABA))

Typical impulse scenarios (emotional_regulator.py):
    - Anxious / interoceptive stress: +0.03
    - Overstimulated calming: +0.04
    - Comfort: +0.04 * comfort_dampening
    - Stress reset (stressed label): +0.3 * social_modulation
      (raw impulse — the "calming myself" branch; the bonded-response
      path sends oxytocin + dopamine only, no GABA)
    - Overwhelm reset: +0.5 * social_modulation
    - Hidden-stress self-regulation: +0.10 (raw impulse)
    - Sleep onset (sleep/wake_cycle.py): +0.10
"""

from __future__ import annotations

from dataclasses import dataclass

from Self_World.Python.genesis_client.protocol import CHEM_GABA

__all__ = ["CHEM_GABA", "GABA"]


@dataclass(frozen=True, slots=True)
class GABA:
    """GABA — primary inhibitory neurotransmitter.

    Level is fractional receptor occupancy on the
    physiological band ≈0.05–0.80 — even maximal disinhibition keeps
    residual inhibition — never a normalized 0–1 fraction.

    All values synchronized with Self_World/Rust/neurochemical/gaba.rs
    (this chemical's math — occupancy, concentration, physiological
    bounds) and Self_World/Rust/state/neurochemical.rs (the shared
    dynamics).
    """

    # Every field below is read literally by chemistry.describe()
    # (Self_World/Python/chemistry.py) for the status/self-inquiry atlas.
    index: int = CHEM_GABA  # noqa: V107
    name: str = "gaba"  # noqa: V107
    baseline: float = 0.50  # noqa: V107
    receptor_adaptation_multiplier: float = 0.9  # noqa: V107
    receptor_subtypes: tuple[str, str] = ("GABA-A", "GABA-B")  # noqa: V107
    receptor_subtype_balance: tuple[float, float] = (1.0, 1.0)  # noqa: V107
    origin: tuple[str, ...] = ("inhibitory interneurons", "VLPO")  # noqa: V107
    projections: tuple[str, ...] = ("throughout brain",)  # noqa: V107
    receptors: tuple[str, ...] = ("GABA-A", "GABA-B")  # noqa: V107
    circadian_modifier: str = "1.0 (no circadian modulation)"  # noqa: V107
    role: str = "primary inhibition, E/I balance, anxiety reduction, sleep"  # noqa: V107
