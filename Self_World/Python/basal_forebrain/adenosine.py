"""Adenosine — sleep pressure; ATP metabolism byproduct.

════════════════════════════════════════════════════════════════════════
BIOLOGY
════════════════════════════════════════════════════════════════════════

Origin:
    Throughout the brain — adenosine is a byproduct of ATP
    metabolism. It accumulates in the extracellular space during
    wakefulness as neurons consume ATP.

Projections:
    Volume transmission throughout the brain. Acts on A1 and A2A
    receptors to promote sleep.

Receptors:
    A1 — Gi-coupled, inhibitory. Widely distributed. Adenosine
        binding to A1 inhibits excitatory neurotransmission.
    A2A — Gs-coupled, excitatory on sleep-promoting neurons.

No subtype differentiation modeled (default_receptor_subtypes = [1.0, 1.0]).
Adenosine's only receptor-level action in the substrate is the A1
site-of-action mechanism in ``Self_World/Rust/state/basal_forebrain.rs``
(``a1_occupancy`` / ``a1_suppression`` on basal-forebrain ACh), not a
subtype balance.


════════════════════════════════════════════════════════════════════════
DEFAULT BASELINE
════════════════════════════════════════════════════════════════════════

    baseline = 0.20

~30 nM at rest. Sleep pressure. Adenosine accumulates during
wakefulness and is cleared by the glymphatic system during sleep.


════════════════════════════════════════════════════════════════════════
RECEPTOR ADAPTATION MULTIPLIER
════════════════════════════════════════════════════════════════════════

    multiplier = 0.3

The somnogenic receptor is A1, which resists downregulation — A1Rs
are not readily phosphorylated and internalize slowly (half-life of
several hours), where A2A/A2B downregulate in under an hour
(Klaasse et al., 2008). The slow multiplier keeps effective adenosine
from collapsing under chronic sleep pressure.


════════════════════════════════════════════════════════════════════════
COUPLING: HOW OTHERS AFFECT ADENOSINE (matrix row 10)
════════════════════════════════════════════════════════════════════════

Index order: DA, SRT, NE, ACh, GABA, GLU, CORT, OXY, END,
HIST, ADN, BDNF, ECB, VP, CRH, OX, EPI, MEL

    coupling_matrix[10][j] — how source j influences adenosine.
    Deviation-gated: only sources ABOVE baseline couple (negative
    deviations clamp at -AUTORECEPTOR_THRESHOLD); suprathreshold
    gain 2.0; Hill level gate (n=2, EC50=baseline); state-dependent
    gain clamp [0.7, 1.3]; scaled by COUPLING_SCALE = 0.15.
    Weights are literature tiers: ±0.05 weak, ±0.10 moderate,
    ±0.15 strong, ±0.20 dominant, ±0.30 axis-defining.

    DA   -> ADN : +0.00  (level owned by the dedicated sleep-pressure
                          mechanism (Process-S accumulation + glymphatic
                          clearance); no chemical in the set gates adenosine
                          release directly.)
    SRT  -> ADN : +0.00  (level owned by the dedicated sleep-pressure
                          mechanism (Process-S accumulation + glymphatic
                          clearance); no chemical in the set gates adenosine
                          release directly.)
    NE   -> ADN : +0.00  (level owned by the dedicated sleep-pressure
                          mechanism (Process-S accumulation + glymphatic
                          clearance); no chemical in the set gates adenosine
                          release directly.)
    ACh  -> ADN : +0.00  (level owned by the dedicated sleep-pressure
                          mechanism (Process-S accumulation + glymphatic
                          clearance); no chemical in the set gates adenosine
                          release directly.)
    GABA -> ADN : +0.00  (level owned by the dedicated sleep-pressure
                          mechanism (Process-S accumulation + glymphatic
                          clearance); no chemical in the set gates adenosine
                          release directly.)
    GLU  -> ADN : +0.00  (level owned by the dedicated sleep-pressure
                          mechanism (Process-S accumulation + glymphatic
                          clearance); no chemical in the set gates adenosine
                          release directly.)
    CORT -> ADN : +0.00  (level owned by the dedicated sleep-pressure
                          mechanism (Process-S accumulation + glymphatic
                          clearance); no chemical in the set gates adenosine
                          release directly.)
    OXY  -> ADN : +0.00  (level owned by the dedicated sleep-pressure
                          mechanism (Process-S accumulation + glymphatic
                          clearance); no chemical in the set gates adenosine
                          release directly.)
    END  -> ADN : +0.00  (level owned by the dedicated sleep-pressure
                          mechanism (Process-S accumulation + glymphatic
                          clearance); no chemical in the set gates adenosine
                          release directly.)
    HIST -> ADN : +0.00  (level owned by the dedicated sleep-pressure
                          mechanism (Process-S accumulation + glymphatic
                          clearance); no chemical in the set gates adenosine
                          release directly.)
    BDNF -> ADN : +0.00  (level owned by the dedicated sleep-pressure
                          mechanism (Process-S accumulation + glymphatic
                          clearance); no chemical in the set gates adenosine
                          release directly.)
    ECB  -> ADN : +0.00  (level owned by the dedicated sleep-pressure
                          mechanism (Process-S accumulation + glymphatic
                          clearance); no chemical in the set gates adenosine
                          release directly.)
    VP   -> ADN : +0.00  (level owned by the dedicated sleep-pressure
                          mechanism (Process-S accumulation + glymphatic
                          clearance); no chemical in the set gates adenosine
                          release directly.)
    CRH  -> ADN : +0.00  (level owned by the dedicated sleep-pressure
                          mechanism (Process-S accumulation + glymphatic
                          clearance); no chemical in the set gates adenosine
                          release directly.)
    OX   -> ADN : +0.00  (level owned by the dedicated sleep-pressure
                          mechanism (Process-S accumulation + glymphatic
                          clearance); no chemical in the set gates adenosine
                          release directly.)
    EPI  -> ADN : +0.00  (level owned by the dedicated sleep-pressure
                          mechanism (Process-S accumulation + glymphatic
                          clearance); no chemical in the set gates adenosine
                          release directly.)
    MEL  -> ADN : +0.00  (level owned by the dedicated sleep-pressure
                          mechanism (Process-S accumulation + glymphatic
                          clearance); no chemical in the set gates adenosine
                          release directly.)
════════════════════════════════════════════════════════════════════════
COUPLING: HOW ADENOSINE AFFECTS OTHERS (matrix column 10)
════════════════════════════════════════════════════════════════════════

Index order: DA, SRT, NE, ACh, GABA, GLU, CORT, OXY, END,
HIST, ADN, BDNF, ECB, VP, CRH, OX, EPI, MEL

    coupling_matrix[j][10] — how adenosine influences target j.
    Deviation-gated: only sources ABOVE baseline couple (negative
    deviations clamp at -AUTORECEPTOR_THRESHOLD); suprathreshold
    gain 2.0; Hill level gate (n=2, EC50=baseline); state-dependent
    gain clamp [0.7, 1.3]; scaled by COUPLING_SCALE = 0.15.
    Weights are literature tiers: ±0.05 weak, ±0.10 moderate,
    ±0.15 strong, ±0.20 dominant, ±0.30 axis-defining.

    ADN  -> DA  : -0.15  (A1R plus the striatal A2A–D2 heteromer — A2A
                          activation lowers D2 affinity/efficacy; the
                          interaction caffeine blocks (Ferré et al., PNAS
                          2015); A1R suppresses evoked DA release (Quarta,
                          2004).)
    ADN  -> SRT : -0.05  (A1-mediated inhibition of 5-HT release/firing — weak
                          (Adell & Artigas).)
    ADN  -> NE  : -0.10  (A1 presynaptic inhibition of NE release — classic
                          heteroreceptor.)
    ADN  -> ACh : -0.15  (A1R inhibits evoked cortical/striatal ACh release in
                          vivo — mimicked by CPA, blocked by DPCPX (Materi,
                          Rasmusson & Semba, Neuroscience 2000).)
    ADN  -> GABA: -0.05  (A1 presynaptically inhibits GABA release; A2A
                          excites VLPO GABA neurons — net weak negative
                          (Arrigoni/Chamberlin).)
    ADN  -> GLU : -0.15  (A1R strongly inhibits evoked glutamate release
                          presynaptically across cortex/hippocampus/spinal
                          cord (Correia-de-Sá et al.; Latini & Pedata).)
    ADN  -> CORT: -0.05  (adenosine antagonist caffeine raises cortisol →
                          endogenous adenosine mildly restrains the axis —
                          weak.)
    ADN  -> OXY : +0.00  (no documented direct coupling.)
    ADN  -> END : +0.00  (no documented direct coupling.)
    ADN  -> HIST: -0.15  (A1R on TMN histaminergic neurons suppresses
                          histamine release and promotes NREM sleep; caffeine
                          works partly here (Oishi et al., PNAS 2008).)
    ADN  -> BDNF: +0.00  (no documented direct coupling.)
    ADN  -> ECB : +0.00  (no documented direct coupling.)
    ADN  -> VP  : +0.00  (no documented direct coupling.)
    ADN  -> CRH : -0.05  (A1 agonist abolishes CRH release in vitro — weak
                          inhibitory tone.)
    ADN  -> OX  : -0.10  (adenosine inhibits orexin neurons via A1 — the sleep
                          switch (Liu & Gao, 2007).)
    ADN  -> EPI : -0.10  (A2b/A1 adenosine inhibits adrenal medullary
                          catecholamine release.)
    ADN  -> MEL : +0.00  (no documented direct coupling.)
════════════════════════════════════════════════════════════════════════
SPECIAL DYNAMICS
════════════════════════════════════════════════════════════════════════

Sleep pressure mechanism (Process S):
    Adenosine has its own dedicated sleep-pressure mechanism that
    directly manages its level. The homeostatic force is SKIPPED
    for adenosine — it would fight the accumulation/clearance.

    During WAKEFULNESS (and Drowsy):
        Adenosine accumulates as a saturating exponential toward
        an upper asymptote (Process S, Daan et al., 1984):

        S(t+dt) = U - exp(-r' * dt_hours) * (U - S(t))

        where:
            U = 0.95 (upper asymptote)
            r' = adenosine_accumulation_rate * activity_factor * drowsy_factor
            activity_factor = 1 + adenosine_activity_coupling * arousal
            drowsy_factor = 0.5 if Drowsy else 1.0
            dt_hours = dt_scale * DT / 3600

        Biological default: r' = 0.055/h (τ = 18.2 hours), derived
        from EEG slow-wave activity buildup during wakefulness.

    During SLEEP (NREM/REM — the network's stage, or the mind's
    Sleeping zone):
        The glymphatic system clears adenosine toward its lower
        asymptote exponentially (Daan, Beersma & Borbély, 1984):

        S(t+dt) = L + exp(-dt_hours / chi_s) * (S(t) - L)

        where:
            L = 0.20 (lower asymptote, the resting baseline)
            chi_s = 4.2 h — the clearance time constant fitted from
                    the exponential decline of EEG slow-wave activity
                    across baseline and post-deprivation sleep

        The earlier linear decrement is retired: it made the two
        directions asymmetric and could not reach the cholinergic
        rebound the REM stage needs (REM occupancy measured 0%).
        Exponential clearance crosses 0.90 → 0.65 in ~1.9 h, inside
        the first NREM bouts.

    The main loop SKIPS adenosine during sleep (continue) so the
    homeostatic/coupling forces don't crash the level to the
    resting baseline (0.20) in seconds, overriding the slow
    (hours-timescale) glymphatic clearance.

Sleep onset is network-owned:
    There is no adenosine exhaustion override. Sleep onset and the
    NREM/REM stages are decided by the sourced sleep-wake network
    (ModelDB 244485) in the Rust substrate — LC firing below 4 Hz is
    sleep onset — and injected into the phase. Adenosine is the
    homeostatic pressure *signal* the mind reads for voluntary sleep
    and drowsiness, not the body's sleep gate.

No baseline adaptation:
    Adenosine has its own dedicated sleep-pressure mechanism that
    directly manages its level. The general baseline adaptation
    would fight with that mechanism, so it is skipped.


════════════════════════════════════════════════════════════════════════
MATHEMATICAL FORMULAS
════════════════════════════════════════════════════════════════════════

Homeostatic force:
    homeostatic_force = 0.0  (skipped — dedicated mechanism)

Sleep pressure (wakefulness — saturating exponential):
    S(t+dt) = U - exp(-r' * dt_hours) * (U - S(t))
    where:
        U = 0.95
        r' = accumulation_rate * (1 + activity_coupling * arousal) * drowsy_factor
        drowsy_factor = 0.5 if Drowsy else 1.0
        dt_hours = dt_scale * DT / 3600

Glymphatic clearance (sleep):
    S(t+dt) = L + exp(-dt_hours / chi_s) * (S(t) - L)
    where:
        L = 0.20, chi_s = 4.2 h

Effective level, coupling force, vesicular pool, tonic/phasic,
receptor adaptation: same general formulas as dopamine.py.


════════════════════════════════════════════════════════════════════════
CIRCADIAN MODULATION
════════════════════════════════════════════════════════════════════════

    modifier = 1.0 (no circadian modulation)

Adenosine's circadian behavior is driven by the sleep pressure
mechanism (accumulation during wakefulness, clearance during
sleep), not by baseline modulation.


════════════════════════════════════════════════════════════════════════
BRAIN WAVE COUPLING
════════════════════════════════════════════════════════════════════════

No direct adenosine -> band coupling exists. Adenosine reaches the
oscillators through Process S: sleep_network.rs maps the level to
the homeostat drive (h_from_adenosine — rising pressure above the
0.20 resting baseline), and the sleep architecture that homeostat
selects is what produces delta/theta dominance. The per-band
chemical gains in Inner_World/Python/brain_waves.py do not read adenosine.


════════════════════════════════════════════════════════════════════════
ROLE IN EMERGENT PHASES
════════════════════════════════════════════════════════════════════════

Arousal equation (sleep promoter):
    sleep_promoters = GABA*0.25 + ADN*0.65 + MEL*0.35
    (adenosine weight = 0.65 — the primary homeostatic sleep drive,
    weighted more than GABA because adenosine is the primary
    homeostatic sleep drive)

Sleep stages (NREM/REM):
    Owned by the Rust sleep-wake network, not this layer. The
    chemistry-side adenosine/histamine sleep gates are retired;
    the network's LC firing below 4 Hz is sleep onset.

    The adenosine signal still blends effective (receptor-mediated)
    and raw (metabolic) levels for the *waking* classifier:
    adn = adn_eff * 0.5 + adn_raw * 0.5

    so high metabolic pressure gates Drowsy even when receptor
    sensitivity is at floor.

Drowsy phase:
    (adn > 0.50 enter / 0.40 stay) AND (arousal < 0.52 enter /
    0.56 stay) — OR arousal < 0.35 enter / 0.40 stay on its own
    (the N1 path: arousal is the wake systems' own readout, so a
    readout that low IS drowsiness and needs no adenosine
    corroboration). The arousal gates sit in the measured void of
    the wakeful distribution (DROWSY_AROUSAL_GATE/STAY,
    N1_AROUSAL_GATE/STAY in neurochemical.rs); the earlier 0.30/0.46
    pair was below the reachable wakeful envelope and could never
    be entered.


════════════════════════════════════════════════════════════════════════
APPLICATION IN GENESIS
════════════════════════════════════════════════════════════════════════

No magnitude clamp:
    Impulses carry no per-chemical magnitude cap — the substrate
    bounds impulse *velocity* (±1) and sanitizes the level, but the
    delivered dose itself is unclamped. The only adenosine-specific
    rule is one-way: negative impulses are dropped (see below).

One-way rule:
    Process S only moves down through sleep. `apply_impulse`
    ignores negative adenosine impulses: external events may add
    metabolic load, but clearance belongs to the dedicated mechanism
    (glymphatic during sleep, offline rest). Fighting drowsiness is
    done on the alerting transmitters (ACh, histamine, NE), never by
    editing the homeostat — a periodic drain cannot distinguish
    coupling drift from genuine wake-time accumulation, and at any
    plausible cadence it outruns the ~0.055/h accumulation rate by
    orders of magnitude, pinning pressure at the floor (every NREM
    episode staged N1).

Python modules that send adenosine impulses:
    - brainstem/metronome.py: metabolic work load (positive)

Python modules that read adenosine:
    - emotion.py: maps to EmotionalState (drowsiness)
    - emotional_regulator.py: homeostatic regulation
    - sleep/ (Python): sleep pressure, sleep timing

Typical impulse scenarios:
    - Sustained compute: +0.00015/work-second (heartbeat)
"""

from __future__ import annotations

from dataclasses import dataclass

from Self_World.Python.genesis_client.protocol import CHEM_ADENOSINE

__all__ = ["CHEM_ADENOSINE", "Adenosine"]


@dataclass(frozen=True, slots=True)
class Adenosine:
    """Adenosine — sleep pressure; ATP metabolism byproduct.

    Level is fractional receptor occupancy on the
    physiological band ≈0.09–0.95 — never a normalized 0–1
    fraction.

    All values synchronized with Self_World/Rust/neurochemical/adenosine.rs
    (this chemical's math — occupancy, concentration, physiological
    bounds) and Self_World/Rust/state/neurochemical.rs (the shared
    dynamics), plus the region mechanism in
    Self_World/Rust/state/basal_forebrain.rs (the A1 site-of-action mechanism —
    math on the Rust side, words here).
    """

    # Every field below is read literally by chemistry.describe()
    # (Self_World/Python/chemistry.py) for the status/self-inquiry atlas.
    index: int = CHEM_ADENOSINE  # noqa: V107
    name: str = "adenosine"  # noqa: V107
    baseline: float = 0.20  # noqa: V107
    receptor_adaptation_multiplier: float = 0.3  # noqa: V107
    receptor_subtypes: tuple[str, str] = ("A1", "A2A")  # noqa: V107
    receptor_subtype_balance: tuple[float, float] = (1.0, 1.0)  # noqa: V107
    origin: tuple[str, ...] = ("throughout brain (ATP byproduct)",)  # noqa: V107
    projections: tuple[str, ...] = ("throughout brain (volume transmission)",)  # noqa: V107
    receptors: tuple[str, ...] = ("A1", "A2A")  # noqa: V107
    circadian_modifier: str = "1.0 (no circadian modulation)"  # noqa: V107
    role: str = "sleep pressure, Process S, glymphatic clearance"  # noqa: V107
    accumulation_rate: float = 0.055  # noqa: V107 — per hour (biological default, tau = 18.2 h)
    clearance_tau_hours: float = 4.2  # noqa: V107 — chi_s, Daan/Beersma/Borbély 1984
    activity_coupling: float = 0.5  # noqa: V107
    upper_asymptote: float = 0.95  # noqa: V107
    lower_asymptote: float = 0.20  # noqa: V107
