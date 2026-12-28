"""Histamine — wakefulness promotion and arousal maintenance.

════════════════════════════════════════════════════════════════════════
BIOLOGY
════════════════════════════════════════════════════════════════════════

Origin:
    Tuberomammillary nucleus (TMN) — posterior hypothalamus

Projections:
    Throughout the brain. Histamine is one of the key wake-
    promoting neuromodulators, alongside orexin and NE.

Receptors:
    H1 — Gq-coupled, excitatory. Target of antihistamines
        (drowsiness side effect).
    H2 — Gs-coupled, excitatory.
    H3 — Gi-coupled, autoreceptor (inhibitory).
    H4 — immune system, not central.

No subtype differentiation modeled (default_receptor_subtypes = [1.0, 1.0]).


════════════════════════════════════════════════════════════════════════
DEFAULT BASELINE
════════════════════════════════════════════════════════════════════════

    baseline = 0.30

Low nM. Wake promotion. Histamine is high during wakefulness and
low during sleep.


════════════════════════════════════════════════════════════════════════
RECEPTOR ADAPTATION MULTIPLIER
════════════════════════════════════════════════════════════════════════

    multiplier = 1.0

Histamine receptors adapt at the baseline reference rate.


════════════════════════════════════════════════════════════════════════
COUPLING: HOW OTHERS AFFECT HISTAMINE (matrix row 9)
════════════════════════════════════════════════════════════════════════

Index order: DA, SRT, NE, ACh, GABA, GLU, CORT, OXY, END,
HIST, ADN, BDNF, ECB, VP, CRH, OX, EPI, MEL

    coupling_matrix[9][j] — how source j influences histamine.
    Deviation-gated: only sources ABOVE baseline couple (negative
    deviations clamp at -AUTORECEPTOR_THRESHOLD); suprathreshold
    gain 2.0; Hill level gate (n=2, EC50=baseline); state-dependent
    gain clamp [0.7, 1.3]; scaled by COUPLING_SCALE = 0.15.
    Weights are literature tiers: ±0.05 weak, ±0.10 moderate,
    ±0.15 strong, ±0.20 dominant, ±0.30 axis-defining.

    DA   -> HIST: +0.05  (weak/modulatory.)
    SRT  -> HIST: -0.10  (5-HT restrains TMN firing.)
    NE   -> HIST: +0.10  (α1-adrenergic excitation of TMN neurons.)
    ACh  -> HIST: +0.10  (cholinergic excitation of wake-active TMN.)
    GABA -> HIST: -0.15  (GABAergic VLPO/galanin input is the principal
                          off-switch for TMN during sleep (Sherin et al.,
                          Science 1996).)
    GLU  -> HIST: +0.10  (excitatory drive to TMN.)
    CORT -> HIST: -0.05  (glucocorticoids suppress histamine synthesis/release
                          — weak-moderate.)
    OXY  -> HIST: +0.00  (no documented direct coupling.)
    END  -> HIST: -0.05  (opioid sedation correlates with reduced
                          histaminergic tone — weak.)
    ADN  -> HIST: -0.15  (A1R on TMN histaminergic neurons suppresses
                          histamine release and promotes NREM sleep; caffeine
                          works partly here (Oishi et al., PNAS 2008).)
    BDNF -> HIST: +0.00  (no documented direct coupling.)
    ECB  -> HIST: +0.05  (CB1 agonists increase TMN histamine release —
                          demonstrated (Cenni et al., EJN 2006) — weak.)
    VP   -> HIST: +0.00  (no documented direct coupling.)
    CRH  -> HIST: +0.05  (stress/CRH raises brain histamine release —
                          weak-moderate.)
    OX   -> HIST: +0.20  (direct OX2R excitation of TMN is the canonical
                          orexin→arousal pathway; OX2R rescue in TMN rescues
                          wakefulness (Eriksson et al., EJN 2001; Yamanaka et
                          al., 2002; Mochizuki et al., PNAS 2011).)
    EPI  -> HIST: +0.00  (no documented direct coupling.)
    MEL  -> HIST: -0.10  (melatonin suppresses histaminergic wake drive.)
════════════════════════════════════════════════════════════════════════
COUPLING: HOW HISTAMINE AFFECTS OTHERS (matrix column 9)
════════════════════════════════════════════════════════════════════════

Index order: DA, SRT, NE, ACh, GABA, GLU, CORT, OXY, END,
HIST, ADN, BDNF, ECB, VP, CRH, OX, EPI, MEL

    coupling_matrix[j][9] — how histamine influences target j.
    Deviation-gated: only sources ABOVE baseline couple (negative
    deviations clamp at -AUTORECEPTOR_THRESHOLD); suprathreshold
    gain 2.0; Hill level gate (n=2, EC50=baseline); state-dependent
    gain clamp [0.7, 1.3]; scaled by COUPLING_SCALE = 0.15.
    Weights are literature tiers: ±0.05 weak, ±0.10 moderate,
    ±0.15 strong, ±0.20 dominant, ±0.30 axis-defining.

    HIST -> DA  : -0.10  (H3 heteroreceptors presynaptically inhibit striatal
                          DA release (Schlicker et al., J Neural Transm 1993).)
    HIST -> SRT : +0.10  (H1-mediated direct excitation of DRN 5-HT neurons
                          (Brown et al., J Neurosci 2002).)
    HIST -> NE  : +0.10  (histamine excites LC via H1 postsynaptic (arousal);
                          H3 presynaptic inhibition counteracts — net modest
                          excitation (Korotkova, 2005).)
    HIST -> ACh : +0.10  (H1R excites BF cholinergic neurons; TMN stimulation
                          raises cortical ACh (Haas & Panula, Physiol Rev
                          2003).)
    HIST -> GABA: -0.10  (H3 heteroreceptors inhibit GABA release (H1
                          excitation of some GABA neurons counteracts — Haas &
                          Panula, 2003).)
    HIST -> GLU : +0.05  (H1 excitatory on pyramidal neurons countered by H3
                          heteroreceptor inhibition of GLU release — net small
                          (Haas & Panula, 2003).)
    HIST -> CORT: +0.00  (no documented direct effect.)
    HIST -> OXY : +0.05  (central histamine stimulates OT secretion — weak
                          (Kjaer et al.).)
    HIST -> END : +0.05  (histamine stimulates ACTH/β-END secretion — weak
                          (Kjaer et al.).)
    HIST -> ADN : +0.00  (level owned by the dedicated sleep-pressure
                          mechanism (Process-S accumulation + glymphatic
                          clearance); no chemical in the set gates adenosine
                          release directly.)
    HIST -> BDNF: +0.00  (no documented direct coupling.)
    HIST -> ECB : +0.00  (no documented direct coupling.)
    HIST -> VP  : +0.15  (histamine (H1+H2) stimulates AVP secretion;
                          dehydration-induced AVP release depends on
                          hypothalamic histaminergic neurons (Endocrinology
                          1994).)
    HIST -> CRH : +0.10  (histamine (H1) stimulates ACTH/corticosterone via
                          PVN — moderate (Kjaer et al.).)
    HIST -> OX  : +0.00  (no documented direct coupling.)
    HIST -> EPI : +0.05  (histamine stimulates catecholamine release — weak.)
    HIST -> MEL : +0.00  (no documented direct coupling.)
════════════════════════════════════════════════════════════════════════
SPECIAL DYNAMICS
════════════════════════════════════════════════════════════════════════

Wake-dependence:
    Histamine's level is network-driven — each tick it relaxes
    toward ``HIST_FROM_LC * wake_excess * amino_acid_capacity``,
    where wake_excess = clamp((lc - LC_SLEEP_FLOOR) /
    (LC_WAKE - LC_SLEEP_FLOOR), 0, 1) normalizes LC firing to its
    wake band (LC_SLEEP_FLOOR = 0.15, LC_WAKE = 0.963) — the LC
    wake population's histaminergic tone, near-silent in NREM and
    REM, ~0.31 while waking, and scaled by the histidine economy
    (latent — pools held at fed equilibrium; capacity ≈ 1.0).
    When orexin falls below baseline the LC wake side itself
    weakens in sleep_network.rs, so histamine's release target
    drops with it — the stabilizer loss propagates through the
    network, not through a dedicated force.


════════════════════════════════════════════════════════════════════════
MATHEMATICAL FORMULAS
════════════════════════════════════════════════════════════════════════

Homeostatic force, effective level, coupling force, vesicular pool,
tonic/phasic, receptor adaptation, baseline adaptation: same
general formulas as dopamine.py.


════════════════════════════════════════════════════════════════════════
CIRCADIAN MODULATION
════════════════════════════════════════════════════════════════════════

    modifier = 1.0 + 0.20 * sin(2π * (phase - 0.25)) * (1.0 - 0.7 * melatonin_level)

Daytime elevation: promotes wakefulness, peaking around noon.
Melatonin attenuates the circadian wake drive by up to 70% at
night — melatonin "acts at the SCN to attenuate the
wake-promoting signal of the circadian clock" (Liu et al. 1997);
its sleep effect is mostly circadian, not homeostatic-pressure
relief (Arbon et al. 2015 via Zisapel 2018).


════════════════════════════════════════════════════════════════════════
BRAIN WAVE COUPLING
════════════════════════════════════════════════════════════════════════

    Histamine -> beta (wakefulness, cortical arousal)


════════════════════════════════════════════════════════════════════════
ROLE IN EMERGENT PHASES
════════════════════════════════════════════════════════════════════════

Arousal equation:
    arousal_promoters = NE*0.20 + HIST*0.15 + DA*0.15 + ACh*0.15
                       + OX*0.20 + EPI*0.10
    (histamine weight = 0.15 — wake maintenance)

Sleep state:
    The chemistry-side histamine sleep gate (HIST < 0.25) is retired:
    the sleep-wake network owns the stages, and histamine is driven
    by the network (HIST_FROM_LC * wake_excess * capacity) —
    near-silent in NREM and REM, ~0.31 in waking.

Alert phase:
    NE > 0.50 (enter) / 0.47 (stay) + HIST > 0.34 (enter) / 0.32
    (stay) + GABA < 0.40 + MEL < 0.30 (enter) / 0.40+h (stay)
    + OX > 0.20 (enter) / 0.15 (stay), with the orexin
    bonus lowering the NE/HIST thresholds.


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

Python modules that send histamine impulses:
    - limbic_system/emotional_regulator.py: +0.04 drowsiness
      wake-nudge (with ACh +0.06, NE +0.02); −0.02 calming
      overstimulation; −0.02·scale calming cascade
    - sleep/wake_cycle.py: +0.10 on wake, −0.10 on sleep onset
    - hypothalamus/transduction.py: wave-driven release (beta band
      power, wave_sign = +1)
    - Self_World/Rust/state/neurochemical.rs: network-driven release
      (HIST_FROM_LC · lc) — near-silent in NREM and REM, ~0.30 in
      waking

Python modules that read histamine:
    - limbic_system/emotion.py: maps to EmotionalState (arousal —
      HIST weight 0.15)
    - limbic_system/emotional_regulator.py: homeostatic regulation,
      _EXCITED_ARM arousal composite
    - Self_World/Rust/state/neurochemical.rs: alert-phase gates (HIST > 0.34
      enter / 0.32 stay), arousal equation
    - eval/drift.py: circadian-drift check on the histamine
      baseline

Typical impulse scenarios:
    - Drowsiness wake-nudge: +0.04 (emotional_regulator)
    - Calming overstimulation: −0.02 (emotional_regulator)
    - Calming cascade: −0.02·scale (emotional_regulator)
    - Wake/sleep transitions: ±0.10 (sleep/wake_cycle.py)
"""

from __future__ import annotations

from dataclasses import dataclass

from Self_World.Python.genesis_client.protocol import CHEM_HISTAMINE

__all__ = ["CHEM_HISTAMINE", "Histamine"]


@dataclass(frozen=True, slots=True)
class Histamine:
    """Histamine — wakefulness promotion and arousal maintenance.

    Level is fractional receptor occupancy on the
    physiological band ≈0.03–0.77 — never a normalized 0–1
    fraction.

    All values synchronized with Self_World/Rust/neurochemical/histamine.rs
    (this chemical's math — occupancy, concentration, physiological
    bounds) and Self_World/Rust/state/neurochemical.rs (the shared
    dynamics).
    """

    index: int = CHEM_HISTAMINE
    name: str = "histamine"
    baseline: float = 0.30
    receptor_adaptation_multiplier: float = 1.0
    receptor_subtypes: tuple[str, str] = ("H1", "H2")
    receptor_subtype_balance: tuple[float, float] = (1.0, 1.0)
    max_impulse: float = 0.1
    origin: tuple[str, ...] = ("tuberomammillary nucleus",)
    projections: tuple[str, ...] = ("throughout brain",)
    receptors: tuple[str, ...] = ("H1", "H2", "H3")
    brain_waves: tuple[str, ...] = ("beta",)
    wave_sign: float = 1.0
    circadian_modifier: str = (
        "1.0 + 0.20 * sin(2π * (phase - 0.25)) * (1.0 - 0.7 * melatonin_level)"
    )
    role: str = "wakefulness, arousal maintenance"
