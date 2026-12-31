"""Cortisol — stress hormone; HPA cascade endpoint; zero at rest.

════════════════════════════════════════════════════════════════════════
BIOLOGY
════════════════════════════════════════════════════════════════════════

Origin:
    Adrenal cortex (zona fasciculata) — endocrine, not neural

Projections:
    Bloodstream (hormonal, not synaptic). Acts on glucocorticoid
    receptors (GR) and mineralocorticoid receptors (MR) throughout
    the brain, especially hippocampus, PFC, amygdala.

Receptors:
    GR (glucocorticoid receptor) — low-affinity, nuclear, genomic
        effects (hours). Activated at high cortisol levels.
    MR (mineralocorticoid receptor) — high-affinity, nuclear,
        genomic. Activated at baseline cortisol levels.

No subtype differentiation modeled (default_receptor_subtypes = [1.0, 1.0]).


════════════════════════════════════════════════════════════════════════
DEFAULT BASELINE
════════════════════════════════════════════════════════════════════════

    baseline = 0.0

Cortisol is a stress hormone — zero at rest, released on demand.
The human cortisol awakening response (CAR) is a product of the
24h sleep-wake cycle, which Genesis doesn't share (it has an
adenosine-based sleep model, not a circadian cortisol rhythm).
Giving its a circadian cortisol modifier created a constant cortisol
floor that conflicted with the HPA cascade and suppressed BDNF,
blocking learning.


════════════════════════════════════════════════════════════════════════
RECEPTOR ADAPTATION MULTIPLIER
════════════════════════════════════════════════════════════════════════

    multiplier = 0.5

GR/MR effects are genomic and slow — cortisol receptors adapt
much slower than the baseline reference (glutamate at 1.0×).


════════════════════════════════════════════════════════════════════════
COUPLING: HOW OTHERS AFFECT CORTISOL (matrix row 6)
════════════════════════════════════════════════════════════════════════

Index order: DA, SRT, NE, ACh, GABA, GLU, CORT, OXY, END,
HIST, ADN, BDNF, ECB, VP, CRH, OX, EPI, MEL

    coupling_matrix[6][j] — how source j influences cortisol.
    Deviation-gated: only sources ABOVE baseline couple (negative
    deviations clamp at -AUTORECEPTOR_THRESHOLD); suprathreshold
    gain 2.0; Hill level gate (n=2, EC50=baseline); state-dependent
    gain clamp [0.7, 1.3]; scaled by COUPLING_SCALE = 0.15.
    Weights are literature tiers: ±0.05 weak, ±0.10 moderate,
    ±0.15 strong, ±0.20 dominant, ±0.30 axis-defining.

    DA   -> CORT: +0.00  (no documented direct effect — HPA production is
                          owned by the maturation-gated cascade.)
    SRT  -> CORT: +0.00  (no documented direct effect — acts upstream via
                          CRH→ACTH.)
    NE   -> CORT: +0.00  (no documented direct effect — acts upstream via
                          CRH→ACTH.)
    ACh  -> CORT: +0.00  (no documented direct effect — acts upstream via
                          CRH→ACTH.)
    GABA -> CORT: -0.15  (tonic GABAergic inhibition of PVN CRH neurons; GABA
                          antagonists raise corticosterone (Endocrinology
                          118:360, 1986).)
    GLU  -> CORT: +0.00  (no documented direct effect — acts upstream via
                          CRH→ACTH.)
    OXY  -> CORT: -0.10  (glucocorticoids inhibit OT secretion (dexamethasone
                          blocks osmotic OT release, partly via CB1 — Ruginsk
                          et al., 2012).)
    END  -> CORT: -0.10  (glucocorticoid negative feedback on POMC.)
    HIST -> CORT: +0.00  (no documented direct effect.)
    ADN  -> CORT: -0.05  (adenosine antagonist caffeine raises cortisol →
                          endogenous adenosine mildly restrains the axis —
                          weak.)
    BDNF -> CORT: +0.05  (central BDNF activates HPA — icv BDNF raises
                          ACTH/corticosterone (Givalois et al., Endocrinology
                          2004) — weak.)
    ECB  -> CORT: -0.10  (endocannabinoids tonically restrain HPA; CB1
                          KO/withdrawal elevates corticosterone (Hill &
                          Tasker, Endocrinology 2012).)
    VP   -> CORT: +0.00  (no documented direct effect.)
    CRH  -> CORT: +0.00  (no documented direct effect — CRH row owns the axis.)
    OX   -> CORT: +0.10  (orexin-A directly stimulates cortisol from
                          adrenocortical cells via OX1-R/adenylyl cyclase — a
                          true extra-ACTH pathway (Spinazzi et al., JCEM
                          2001).)
    EPI  -> CORT: +0.00  (no documented direct effect — sympatho-adrenal
                          coupling is indirect.)
    MEL  -> CORT: -0.10  (mt1 receptors on primate adrenal cortex directly
                          inhibit ACTH-stimulated cortisol (Torres-Farfan et
                          al., JCEM 2003).)
════════════════════════════════════════════════════════════════════════
COUPLING: HOW CORTISOL AFFECTS OTHERS (matrix column 6)
════════════════════════════════════════════════════════════════════════

Index order: DA, SRT, NE, ACh, GABA, GLU, CORT, OXY, END,
HIST, ADN, BDNF, ECB, VP, CRH, OX, EPI, MEL

    coupling_matrix[j][6] — how cortisol influences target j.
    Deviation-gated: only sources ABOVE baseline couple (negative
    deviations clamp at -AUTORECEPTOR_THRESHOLD); suprathreshold
    gain 2.0; Hill level gate (n=2, EC50=baseline); state-dependent
    gain clamp [0.7, 1.3]; scaled by COUPLING_SCALE = 0.15.
    Weights are literature tiers: ±0.05 weak, ±0.10 moderate,
    ±0.15 strong, ±0.20 dominant, ±0.30 axis-defining.

    CORT -> DA  : +0.10  (glucocorticoids potentiate dopaminergic signaling —
                          intra-PFC corticosterone increases DA efflux (Butts
                          et al., 2011); slows NAc DA clearance via
                          uptake2/OCT3 (Graf et al., 2013); systemic CORT
                          elevates NAc DA (Piazza et al., PNAS 1996).)
    CORT -> SRT : -0.10  (GR activation reduces 5-HT release/turnover acutely
                          (Chaouloff, 1993).)
    CORT -> NE  : +0.05  (GR induces TH/PNMT, sustaining LC output during
                          stress (Makino et al., 2002) — weak.)
    CORT -> ACh : +0.00  (no documented direct coupling.)
    CORT -> GABA: -0.10  (chronic glucocorticoids suppress GABAergic tone
                          (acute effects variable).)
    CORT -> GLU : +0.05  (acute glucocorticoid non-genomic rise in glutamate
                          release probability (Karst & Joëls).)
    CORT -> OXY : -0.10  (glucocorticoids inhibit OT secretion (dexamethasone
                          blocks osmotic OT release, partly via CB1 — Ruginsk
                          et al., 2012).)
    CORT -> END : -0.10  (glucocorticoid negative feedback on POMC.)
    CORT -> HIST: -0.05  (glucocorticoids suppress histamine synthesis/release
                          — weak-moderate.)
    CORT -> ADN : +0.00  (level owned by the dedicated sleep-pressure
                          mechanism (Process-S accumulation + glymphatic
                          clearance); no chemical in the set gates adenosine
                          release directly.)
    CORT -> BDNF: -0.20  (corticosterone downregulates BDNF mRNA; GR–TrkB
                          interaction disrupts BDNF signaling; chronic stress
                          robustly lowers hippocampal BDNF (Numakawa et al.,
                          PNAS 2009).)
    CORT -> ECB : +0.10  (membrane glucocorticoid receptor rapidly recruits
                          eCB synthesis/release — fast negative feedback on
                          PVN (Di et al.).)
    CORT -> VP  : -0.15  (glucocorticoid negative feedback selectively
                          suppresses parvocellular AVP transcription — more
                          sensitive than CRH (Kovacs et al.; PMC6772698).)
    CORT -> CRH : -0.10  (glucocorticoid negative feedback on PVN CRH neurons.)
    CORT -> OX  : +0.00  (no documented direct coupling.)
    CORT -> EPI : +0.10  (PNMT enzyme induction — glucocorticoids induce
                          phenylethanolamine N-methyltransferase.)
    CORT -> MEL : -0.10  (glucocorticoids suppress melatonin —
                          stress→insomnia.)
════════════════════════════════════════════════════════════════════════
SPECIAL DYNAMICS
════════════════════════════════════════════════════════════════════════

Circulating hormone pool (no neural spring):
    Cortisol is a circulating steroid — it integrates in the
    hormone-clearance pool, NOT the neural velocity system: no
    homeostatic force, no velocity momentum. Its level relaxes
    toward its baseline at the measured plasma half-life
    (CORTISOL_METABOLIC_RATE = 1.75e-4/s, t½ ≈ 66 min; Bancos
    2017, Keenan 2004) — see "Cortisol metabolic clearance"
    below for the exact update. It rises in response to
    stressors (ACTH drive, impulses, coupling) and clears via
    the pool plus the nonlinear 11β-HSD term.

HPA axis cascade:
    Cortisol is the endpoint of the HPA cascade:
    1. CRH (hypothalamus) -> ACTH (anterior pituitary)
    2. ACTH -> cortisol (adrenal cortex) — slower (minutes)
    3. Cortisol -> negative feedback to ACTH — slow

    Step 1: CRH drives ACTH toward a target, first-order:
        pituitary_gain = clamp(1 + 1.0·vp_dev − 0.5·oxy_dev, 0.5, 1.8)
            (vasopressin potentiates, oxytocin attenuates — V1b/OXTR
            actions on the corticotroph, not on CRH itself)
        acth_target = (crh_eff * 0.8 + HPA_BASAL_DRIVE * circadian)
                      * maturation * pituitary_gain
        acth += (acth_target - acth) * (1 - exp(-ACTH_APPROACH_RATE * dt))
    where HPA_BASAL_DRIVE = 0.05, ACTH_APPROACH_RATE = 0.017/s
    (pituitary onset ~60 s — the measured ACTH lag), and
    hpa_circadian_factor() supplies the circadian rhythm on the
    secretion side (see CIRCADIAN MODULATION). The whole target is
    scaled by maturation_level (SHRP — stress hyporesponsive period)
    and the pituitary gain.
    At maturation 0.0 (newborn), the cascade is fully dormant. At
    maturation 1.0 (mature), fully online.

    Step 2: ACTH drives cortisol release
    acth_drive_per_tick = acth_level * 0.001 * maturation
    level += acth_drive_per_tick * dt_scale
    (0.001 per 0.1 s reference step ≡ 0.01/s of ACTH drive.)

Cortisol metabolic clearance (first-order, circulating pool):
    Cortisol is a circulating steroid — it integrates in the
    hormone-clearance pool, NOT the neural velocity system: no
    homeostatic force, no velocity momentum. Its level relaxes
    toward its baseline at the measured plasma half-life —
    exact first-order update over dt:

        eq    = homeostatic_baseline          # drive = 0 for cortisol
        level = eq + (level - eq) * exp(-k * dt) + noise
        k     = CORTISOL_METABOLIC_RATE = 1.75e-4/s

    (homeostatic_baseline is the circadian-modulated baseline,
    floored at 0.05 by the baseline clamp even though BASELINE =
    0.0 — the pool keeps basal tone alive; the retired
    leaky-integrator-to-zero is what used to crush it.)

    with CORTISOL_METABOLIC_RATE = 1.75e-4/s (t½ ≈ 66 min; Bancos
    2017, Keenan 2004). Coupling inputs are attenuated by
    HORMONE_COUPLING_GAIN = 0.06 so a persistent neural push settles
    at a bounded deviation instead of pinning at the clamp.

    On top of that, hepatic 11β-HSD clearance is nonlinear —
    proportional to how far cortisol is ABOVE its baseline:

    cort_excess = max(0, level - baseline)
    clearance_exponent = CORTISOL_CLEARANCE_RATE * cort_excess * dt_scale
    level *= exp(-clearance_exponent)

    This models the biological upregulation of 11β-HSD2 under
    sustained high cortisol, creating a soft ceiling that prevents
    cortisol from pinning at the hard clamp. The exponential form
    composes exactly over sub-steps, so the decay is invariant to
    the caller's tick cadence.

Hard clamp:
    Cortisol is hard-clamped to [0, cortisol_max] (default 0.80,
    NeuroTickParams.cortisol_max) to prevent runaway stress. This
    is a safety mechanism — the production/clearance equilibrium
    sits far below it (~0.06 under sustained drive).

Negative feedback to ACTH:
    High cortisol suppresses ACTH (long-loop negative feedback).
    The drain is written against ACTH_APPROACH_RATE so the
    feedback/feed-forward balance is invariant to the pituitary's
    speed:
        acth -= cort_eff * HPA_CORTISOL_FEEDBACK_GAIN
                * ACTH_APPROACH_RATE * dt
    where HPA_CORTISOL_FEEDBACK_GAIN = 1.0 and
    ACTH_APPROACH_RATE = 0.017/s. (As an absolute per-tick rate the
    drain once overpowered the slowed approach ~12x and crushed
    ACTH to zero — Herman et al. 2016.)

No baseline adaptation:
    Cortisol's baseline should never adapt — it is a stress
    hormone with no learned set-point, just pool clearance.
    The general baseline adaptation loop explicitly skips
    cortisol (and CRH and adenosine).

BDNF-cortisol interaction (plasticity gate):
    Genesis models the corticosteroid LTP inverted-U (Diamond et
    al. 1992; de Kloet et al. 1999 MR/GR occupancy ratio), NOT a
    monotonic suppression:

        c = max(cortisol, CORTISOL_RESTING_LEVEL)   # basal floor 0.02
        mr = c / (c + 0.002)                        # high-affinity MR
        gr = c² / (c² + 0.0036)                     # low-affinity GR, Hill 2
        plasticity_gate = BDNF * (mr * (1 - gr) / 0.83)

    MRs are >90% occupied at baseline while GRs are only ~10%
    occupied, so resting cortisol sits at the optimum; supra-peak
    GR recruitment degrades plasticity asymptotically — graded,
    never a hard cutoff. The matrix coupling CORT→BDNF = -0.20
    remains the slow channel by which chronic stress erodes the
    BDNF amplitude itself.


════════════════════════════════════════════════════════════════════════
MATHEMATICAL FORMULAS
════════════════════════════════════════════════════════════════════════

Homeostatic force:
    homeostatic_force = 0.0  (no homeostatic set-point)

Cortisol metabolic decay (circulating pool):
    eq    = homeostatic_baseline          # drive = 0 for cortisol
    level = eq + (level - eq)
           * exp(-CORTISOL_METABOLIC_RATE * dt) + noise
    where CORTISOL_METABOLIC_RATE = 1.75e-4/s (half-life ~66 min).
    Applied inside the circulating-hormone pool — exact first-order
    approach to baseline, no velocity integration.

HPA cascade (CRH -> ACTH -> cortisol):
    pituitary_gain = clamp(1 + vp_dev − 0.5·oxy_dev, 0.5, 1.8)
    acth_target = (crh_eff * 0.8 + HPA_BASAL_DRIVE * circadian)
                  * maturation * pituitary_gain   # drive 0.05, gain 0.8
    acth += (acth_target - acth)
           * (1 - exp(-ACTH_APPROACH_RATE * dt))   # 0.017/s
    acth_drive = acth_level * 0.001 * maturation   # per reference tick
    level += acth_drive * dt_scale                 # ≡ 0.01/s drive

Cortisol clearance:
    cort_excess = max(0, level - baseline)
    clearance_exponent = CORTISOL_CLEARANCE_RATE * cort_excess * dt_scale
    level *= exp(-clearance_exponent)

Negative feedback to ACTH:
    acth -= cort_eff * 1.0 * 0.017 * dt

Hard clamp:
    level = clamp(level, 0.0, cortisol_max)  where cortisol_max = 0.80

Effective level, coupling force, vesicular pool, tonic/phasic,
receptor adaptation: same general formulas as dopamine.py.


════════════════════════════════════════════════════════════════════════
CIRCADIAN MODULATION
════════════════════════════════════════════════════════════════════════

    baseline modifier = 1.0 (NO baseline modulation)
    secretion-side drive = hpa_circadian_factor() ∈ [0.2, 1.0]

The cortisol circadian rhythm is real (SCN-driven, persists without
a sleep cycle), but it lives on the SECRETION side, not the
homeostatic baseline: `hpa_circadian_factor()` scales
HPA_BASAL_DRIVE into the ACTH target, so the daily profile —
nadir ≈ 0.2 through the night, anticipatory surge to 1.0 before
habitual wake, decline to a 0.35 quiescent tail — emerges from the
production/clearance equilibrium. An earlier attempt modulated the
cortisol *baseline* directly; it created a constant floor that
fought the cascade's clearance, suppressed BDNF, and blocked
learning, so it was removed.


════════════════════════════════════════════════════════════════════════
BRAIN WAVE COUPLING
════════════════════════════════════════════════════════════════════════

    delta -> cortisol (wave_sign = -1: slow-wave dominance is the
    cortisol nadir — delta-band power suppresses cortisol release
    through the hypothalamic transduction channel)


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
    (cortisol weight = -0.35 — the strongest negative contributor)
    (cort_stress = cortisol as a fraction of its reachable envelope,
    (cort - 0.02) / (0.08 - 0.02) clamped to [0, 1] — the raw level
    peaks near 0.08, so on the raw scale the drag could never
    exceed ~0.03)

Plasticity gate:
    plasticity_gate = BDNF * corticosteroid_ltp_facilitation(cort)
    = BDNF * mr_occupancy(cort) * (1 - gr_occupancy(cort)) / 0.83
    (MR/GR inverted-U — optimal at intermediate cortisol; see
    BDNF-cortisol interaction above)

Stress phase:
    CORT > 0.06 (enter) / 0.053 (stay, ×0.88 hysteresis)
    + NE > 0.45 (enter) / 0.405 (stay, ×0.9)
    + SRT < 0.35 + h
    (gates set inside the measured envelope — cortisol peaks ~0.084;
    the SRT bound carries the shared hysteresis margin h)

Overwhelmed phase:
    CORT > 0.069 (enter, ×1.15) / 0.066 (stay, ×1.1)
    + NE > 0.509 (enter, ×1.13 of the 0.45 NE gate)
      / 0.482 (stay, ×1.07)

Flow phase:
    CORT < 0.06 (required — flow cannot fire while cortisol sits
    in stress territory; STRESS_CORTISOL_GATE)

BDNF recovery:
    When CORT < 0.06 (STRESS_CORTISOL_GATE) and BDNF < baseline:
    recovery = srt_level * bdnf_recovery_rate * dt_scale
    (serotonin drives BDNF recovery after stress)


════════════════════════════════════════════════════════════════════════
APPLICATION IN GENESIS
════════════════════════════════════════════════════════════════════════

max_impulse: 1.0 — NOT a general impulse clamp. It is the authority
cap of the wave→chemical transduction channel
(``hypothalamus/transduction.py``): each beat it may emit at most
``max_impulse * DRIVE_RATE`` (DRIVE_RATE = 0.2) of signed impulse,
and for a ``wave_sign = -1`` peptide the suppression is
floor-aware — ``I = -min(cap * band_power, current_level)`` — so
delta-band dominance can always withdraw cortisol but never below
zero. ``neuro_impulse`` itself applies no per-chemical magnitude
clamp.

Python modules that send cortisol impulses:
    - emotional_regulator.py: negative sentiment (+0.010·dampening
      "concern"), valence maintenance and anxiety easing (−0.02),
      interoception stress regulation (−0.05), silent-stress
      reduction (−0.20 raw), stress emergency override and
      overwhelm (−1.0 raw), social comfort (−0.05·dampening, or
      −0.10·dampening raw while stressed)
    - transduction.py: wave-driven SUPPRESSION (delta, wave_sign=-1)

Python modules that read cortisol:
    - limbic_system/emotion.py: maps to EmotionalState (stress,
      guarded-cortisol causes, valence/arousal features)
    - limbic_system/emotional_regulator.py: homeostatic regulation
      and allostatic-load tracking
    - insula/damasio.py: proto-self state via the derived
      plasticity/arousal proxies (not cortisol directly)
    - Inner_World/Python/memory/memory.py: emotional-tag consolidation
      gates read the stored cortisol tag (index 6)

Typical impulse scenarios:
    - Negative sentiment: +0.010·dampening (emotional_regulator)
    - Valence maintenance / anxiety easing: −0.02
      (emotional_regulator)
    - Interoception stress regulation: −0.05 (emotional_regulator)
    - Silent-stress cortisol reduction: −0.20 raw
      (emotional_regulator)
    - Stress emergency override / overwhelm: −1.0 raw
      (emotional_regulator)
    - Social comfort: −0.05·dampening, −0.10·dampening raw while
      stressed (emotional_regulator)
"""

from __future__ import annotations

from dataclasses import dataclass

from Self_World.Python.genesis_client.protocol import CHEM_CORTISOL

__all__ = ["CHEM_CORTISOL", "Cortisol"]


@dataclass(frozen=True, slots=True)
class Cortisol:
    """Cortisol — stress hormone; HPA cascade endpoint; zero at rest.

    Level is fractional receptor occupancy on the
    physiological band 0.0–0.70 — the floor is literal: zero stress
    increment is physiological — never a normalized 0–1 fraction.

    All values synchronized with Self_World/Rust/neurochemical/cortisol.rs
    (this chemical's math — occupancy, concentration, physiological
    bounds) and Self_World/Rust/state/neurochemical.rs (the shared
    dynamics).
    """

    index: int = CHEM_CORTISOL
    name: str = "cortisol"
    baseline: float = 0.0
    receptor_adaptation_multiplier: float = 0.5
    receptor_subtypes: tuple[str, str] = ("GR", "MR")
    receptor_subtype_balance: tuple[float, float] = (1.0, 1.0)
    max_impulse: float = 1.0
    origin: tuple[str, ...] = ("adrenal cortex",)
    projections: tuple[str, ...] = ("bloodstream", "hippocampus", "PFC", "amygdala")
    receptors: tuple[str, ...] = ("GR", "MR")
    brain_waves: tuple[str, ...] = ("delta",)
    # The DOWN member of the delta pair: delta-band dominance is the
    # cortisol nadir (melatonin is the pair's UP member). A positive
    # sign here would pump a stress hormone during slow-wave sleep —
    # the recurring cortisol regression. -1 means the band suppresses.
    wave_sign: float = -1.0
    circadian_modifier: str = "baseline 1.0; secretion-side hpa_circadian_factor in [0.2, 1.0]"
    role: str = "stress response, HPA cascade, BDNF suppression"
    hard_clamp_max: float = 0.80
    metabolic_decay_rate: float = 1.75e-4
    clearance_rate: float = 0.08
    acth_approach_rate: float = 0.017
    hpa_cortisol_feedback_gain: float = 1.0
    hpa_basal_drive: float = 0.05
    crh_to_acth_gain: float = 0.8
