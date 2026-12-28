"""Orexin — wake stabilization; bistable flip-flop stabilizer.

════════════════════════════════════════════════════════════════════════
BIOLOGY
════════════════════════════════════════════════════════════════════════

Origin:
    Lateral hypothalamus (LHA), perifornical area, posterior
    hypothalamus. A small, specific population of orexin neurons
    (~70k in humans).

Projections:
    Throughout the brain, with especially dense projections to
    monoaminergic neurons (locus coeruleus, raphe, TMN, VTA).

Receptors:
    OX1R (HCRTR1) — Gq-coupled, excitatory. Higher affinity for
        orexin-A. Both OX1R and OX2R are excitatory (Gq/11-coupled)
        and cause strong depolarization via non-selective cation
        channels and K+ channel inhibition (Sakurai & Mieda, 2011).
    OX2R (HCRTR2) — Gq-coupled, excitatory. Equal affinity for
        orexin-A and orexin-B. OX2R has the more pivotal wake-
        promoting role (OX2R knockout mice exhibit disrupted
        wakefulness; Mochizuki et al., J. Neurosci. 2011).

Both receptor subtypes are excitatory — the "OX1R excitatory,
OX2R wake-promoting" labels in the model are a simplification.
Both promote wakefulness; OX2R has the larger contribution.

Receptor subtypes (default_receptor_subtypes):
    [OX1R, OX2R] = [0.50, 0.50] — balanced at birth.


════════════════════════════════════════════════════════════════════════
DEFAULT BASELINE
════════════════════════════════════════════════════════════════════════

    baseline = 0.30

Picomolar. Wake stabilization. Orexin is the key stabilizer of the
sleep-wake flip-flop — it excites histamine and NE to maintain
wakefulness. Its loss destabilizes the flip-flop: the wake side
loses its stabilizer.


════════════════════════════════════════════════════════════════════════
RECEPTOR ADAPTATION MULTIPLIER
════════════════════════════════════════════════════════════════════════

    multiplier = 0.9

Orexin receptor trafficking is moderate — slightly slower than the
baseline reference (glutamate at 1.0×).


════════════════════════════════════════════════════════════════════════
COUPLING: HOW OTHERS AFFECT OREXIN (matrix row 15)
════════════════════════════════════════════════════════════════════════

Index order: DA, SRT, NE, ACh, GABA, GLU, CORT, OXY, END, HIST,
ADN, BDNF, ECB, VP, CRH, OX, EPI, MEL

    SRT  -> OX : -0.10  (serotonin promotes sleep onset.)
    NE   -> OX : -0.10  (alpha-2-adrenoceptor hyperpolarization —
                         the catecholamines inhibit orexin neurons;
                         Li & van den Pol, J Neurosci 2005.)
    ACh  -> OX : +0.10  (weak volume transmission.)
    GABA -> OX : -0.10  (VLPO sleep-promoting neurons inhibit orexin.)
    GLU  -> OX : +0.10  (weak volume transmission.)
    HIST -> OX : 0.00  (no measurable effect — orexin excites the
                        TMN via OX2R, not the reverse.)
    ADN  -> OX : -0.10  (sleep pressure inhibits orexin (the sleep switch).)
    ECB  -> OX : -0.10  (stress reduction.)
    VP   -> OX : +0.10  (weak volume transmission.)
    EPI  -> OX : -0.10  (alpha-2-adrenoceptor hyperpolarization —
                         adrenaline inhibits orexin neurons like NE/DA.)
    MEL  -> OX : -0.10  (melatonin pushes the sleep-wake switch toward sleep.)
    DA   -> OX : -0.10   (dopamine does not directly promote orexin
    — the DA->OX->DA positive feedback loop caused runaway
    overstimulation. Orexin is driven by metabolic state, not reward.)
    CORT -> OX : 0.00   (no direct coupling)
    OXY  -> OX : 0.00   (no direct coupling)
    END  -> OX : 0.00   (no direct coupling)
    BDNF -> OX : 0.00   (no direct coupling)
    CRH  -> OX : 0.00   (no direct coupling)

════════════════════════════════════════════════════════════════════════
COUPLING: HOW OREXIN AFFECTS OTHERS (matrix column 15)
════════════════════════════════════════════════════════════════════════

    OX  -> DA :  +0.10  (weak volume transmission.)
    OX  -> NE :  +0.10  (orexin excites the locus coeruleus — the
                         return NE->OX leg is alpha-2 inhibition, so
                         the loop is negative feedback, not mutual
                         excitation.)
    OX  -> ACh:  +0.10  (orexin-driven cortical activation.)
    OX  -> GABA:  -0.10  (weak volume transmission.)
    OX  -> GLU:  +0.10  (weak volume transmission.)
    OX  -> HIST:  +0.10  (orexin excites histamine — wake-stabilization circuit.)
    OX  -> ADN:  0.00   (no direct coupling — adenosine is a metabolic
                        byproduct of neural activity; orexin-driven
                        arousal *builds* it, it does not suppress it.
                        Orexin counteracts adenosine's *effect* at the
                        receiving arousal neurons — the flip-flop fight
                        is downstream, not on the metabolite.)
    OX  -> EPI:  +0.10  (sympathetic activation.)
    OX  -> MEL:  -0.10  (melatonin pushes the sleep-wake switch toward sleep (reciprocal: OX
                        suppresses MEL).)
    OX  -> SRT:  +0.10  (orexin excites dorsal raphe 5-HT neurons via OX1R/OX2R;
                        Liu et al., 2002; Brown et al., 2002.)
    OX  -> CORT:  0.00   (no direct coupling)
    OX  -> OXY:  0.00   (no direct coupling)
    OX  -> END:  0.00   (no direct coupling)
    OX  -> BDNF:  0.00   (no direct coupling)
    OX  -> ECB:  +0.10  (orexin Gq/11-coupled receptors trigger eCB release;
                        Haj-Dahmane & Shen, 2005.)
    OX  -> VP :  0.00   (no direct coupling)
    OX  -> CRH:  0.00   (no direct coupling)

════════════════════════════════════════════════════════════════════════
SPECIAL DYNAMICS
════════════════════════════════════════════════════════════════════════

Network-driven release:
    Orexin is not impulse-driven the way the monoamines are — the
    sleep-wake network owns its level. Each tick it relaxes toward
    ``OX_FROM_LC * wake_excess``, where wake_excess =
    clamp((lc - LC_SLEEP_FLOOR) / (LC_WAKE - LC_SLEEP_FLOOR), 0, 1)
    — the locus-coeruleus wake population's orexinergic tone
    normalized to its wake band: high while the LC runs,
    near-silent in NREM and REM.

Loss-of-stabilizer dynamics:
    Below its 0.30 resting baseline, orexin weakens the LC wake
    side of the flip-flop in sleep_network.rs (GOXIN_LC) *and*
    releases the VLPO sleep side (GOX_VLPO — orexin inhibits the
    sleep population directly, De Luca et al. 2022). The wake
    population's hold shrinks while sleep's grip strengthens, so
    the system can fold toward sleep without the usual
    sleep-pressure buildup. This is the same stabilizer physics,
    not a separate mechanism.


════════════════════════════════════════════════════════════════════════
MATHEMATICAL FORMULAS
════════════════════════════════════════════════════════════════════════

Homeostatic force, effective level, coupling force, vesicular pool,
tonic/phasic, receptor adaptation, baseline adaptation, and the
network-driven release target: same general formulas as
dopamine.py.


════════════════════════════════════════════════════════════════════════
CIRCADIAN MODULATION
════════════════════════════════════════════════════════════════════════

    modifier = 1.0 (no circadian modulation)

Orexin's circadian behavior is driven by the arousal equation and
sleep pressure, not by baseline modulation.


════════════════════════════════════════════════════════════════════════
BRAIN WAVE COUPLING
════════════════════════════════════════════════════════════════════════

    Orexin -> beta (wakefulness, arousal stabilization)


════════════════════════════════════════════════════════════════════════
ROLE IN EMERGENT PHASES
════════════════════════════════════════════════════════════════════════

Arousal equation:
    arousal_promoters = NE*0.20 + HIST*0.15 + DA*0.15 + ACh*0.15
                       + OX*0.20 + EPI*0.10
    (orexin weight = 0.20 — major arousal stabilizer, tied with NE
    for the highest weight)

Sleep-state role:
    The chemistry-side sleep gate orexin used to modulate (the
    adenosine/histamine barrier for entering NREM) is retired: the
    sleep-wake network owns the stages, and orexin is driven by the
    network (OX_FROM_LC * lc) — high while the LC runs, near-silent
    in sleep. Below-baseline orexin weakens the LC wake side and
    disinhibits VLPO in the sleep network, and relaxes the Alert
    gates.

Alert phase:
    OX > 0.20 (enter) / 0.15 (stay) required for alertness; orexin
    also lowers the NE/HIST enter thresholds (wake stabilizer)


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

Python modules that send orexin impulses:
    - limbic_system/emotional_regulator.py: −0.02 calming
      overstimulation (with GABA/GLU/NE/HIST reductions — channeling
      arousal, not suppressing affect); −0.02·scale calming
      cascade
    - sleep/wake_cycle.py: +0.10 on wake, −0.10 on sleep onset
    - hypothalamus/transduction.py: wave-driven release (beta band
      power, wave_sign = +1)
    - Self_World/Rust/state/neurochemical.rs: network-driven release
      (OX_FROM_LC · lc) — the LC wake population's orexinergic
      tone

Python modules that read orexin:
    - limbic_system/emotion.py: maps to EmotionalState (arousal —
      OX weight 0.20, tied-largest arousal promoter)
    - limbic_system/emotional_regulator.py: homeostatic regulation,
      _EXCITED_ARM arousal composite
    - Self_World/Rust/state/sleep_network.rs: stabilizer inputs to the
      flip-flop — below-baseline orexin weakens the LC wake side
      (GOXIN_LC) and releases the VLPO sleep side (GOX_VLPO), the
      loss-of-stabilizer signature
    - Self_World/Rust/state/neurochemical.rs: consolidation gate
      (orexin·0.20 term), coupling matrix, arousal equation
    - eval/baseline.py: expected-level drift check

Typical impulse scenarios:
    - Calming overstimulation: −0.02 (emotional_regulator)
    - Calming cascade: −0.02·scale (emotional_regulator)
    - Wake/sleep transitions: ±0.10 (sleep/wake_cycle.py)
    - Beta-band dominance: wave-driven, capped at 0.02/beat
      (transduction.py)
"""

from __future__ import annotations

from dataclasses import dataclass

from Self_World.Python.genesis_client.protocol import CHEM_OREXIN

__all__ = ["CHEM_OREXIN", "Orexin"]


@dataclass(frozen=True, slots=True)
class Orexin:
    """Orexin — wake stabilization; bistable flip-flop stabilizer.

    Level is fractional receptor occupancy on the
    physiological band ≈0.20–0.71 — a stabilizer, not an on/off switch — never a normalized 0–1
    fraction.

    All values synchronized with Self_World/Rust/neurochemical/orexin.rs
    (this chemical's math — occupancy, concentration, physiological
    bounds) and Self_World/Rust/state/neurochemical.rs (the shared
    dynamics).
    """

    index: int = CHEM_OREXIN
    name: str = "orexin"
    baseline: float = 0.30
    receptor_adaptation_multiplier: float = 0.9
    receptor_subtypes: tuple[str, str] = ("OX1R", "OX2R")
    receptor_subtype_balance: tuple[float, float] = (0.50, 0.50)
    max_impulse: float = 0.1
    origin: tuple[str, ...] = ("lateral hypothalamus", "perifornical area")
    projections: tuple[str, ...] = ("locus coeruleus", "raphe", "TMN", "VTA", "throughout brain")
    receptors: tuple[str, ...] = ("OX1R", "OX2R")
    brain_waves: tuple[str, ...] = ("beta",)
    wave_sign: float = 1.0
    circadian_modifier: str = "1.0 (no circadian modulation)"
    role: str = "wake stabilization, flip-flop stabilizer"
