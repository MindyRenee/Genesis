"""BDNF — brain-derived neurotrophic factor; plasticity gate.

════════════════════════════════════════════════════════════════════════
BIOLOGY
════════════════════════════════════════════════════════════════════════

Origin:
    Throughout the brain — BDNF is expressed by neurons broadly,
    with high levels in hippocampus, cortex, and amygdala.

Projections:
    Local paracrine/autocrine signaling. BDNF is a neurotrophin,
    not a neurotransmitter — it acts on TrkB receptors to promote
    synaptic plasticity, neurogenesis, and neuronal survival.

Receptors:
    TrkB — receptor tyrosine kinase, primary BDNF receptor.
    p75NTR — pan-neurotrophin receptor, modulatory.

No subtype differentiation modeled (default_receptor_subtypes = [1.0, 1.0]).


════════════════════════════════════════════════════════════════════════
DEFAULT BASELINE
════════════════════════════════════════════════════════════════════════

    baseline = 0.45

Constitutive neurotrophin. BDNF is always present at a moderate
level to support baseline plasticity. Chronic stress (cortisol)
suppresses it below baseline, blocking learning.


════════════════════════════════════════════════════════════════════════
RECEPTOR ADAPTATION MULTIPLIER
════════════════════════════════════════════════════════════════════════

    multiplier = 0.3

TrkB receptor turnover is slow — neurotrophin receptors adapt
much slower than the baseline reference (glutamate at 1.0×).


════════════════════════════════════════════════════════════════════════
COUPLING: HOW OTHERS AFFECT BDNF (matrix row 11)
════════════════════════════════════════════════════════════════════════

Index order: DA, SRT, NE, ACh, GABA, GLU, CORT, OXY, END,
HIST, ADN, BDNF, ECB, VP, CRH, OX, EPI, MEL

    coupling_matrix[11][j] — how source j influences bdnf.
    Deviation-gated: only sources ABOVE baseline couple (negative
    deviations clamp at -AUTORECEPTOR_THRESHOLD); suprathreshold
    gain 2.0; Hill level gate (n=2, EC50=baseline); state-dependent
    gain clamp [0.7, 1.3]; scaled by COUPLING_SCALE = 0.15.
    Weights are literature tiers: ±0.05 weak, ±0.10 moderate,
    ±0.15 strong, ±0.20 dominant, ±0.30 axis-defining.

    DA   -> BDNF: +0.10  (activity/D1-Ca²⁺-CREB coupling — weaker direct
                          evidence than GLU/5-HT but reasonable.)
    SRT  -> BDNF: +0.10  (antidepressants/5-HT upregulate BDNF via CREB;
                          fluoxetine effect abolished by CREB ablation
                          (PMC9698349).)
    NE   -> BDNF: +0.10  (desipramine (NRI) increases BDNF mRNA in
                          cortex/hippocampus, reversing corticosterone
                          suppression (PMC1513636).)
    ACh  -> BDNF: +0.10  (muscarinic Gq → Ca²⁺/CREB; cholinergic enhancement
                          of BDNF documented in hippocampal plasticity.)
    GABA -> BDNF: -0.05  (adult GABA is inhibitory → reduces
                          activity-dependent BDNF; the depolarizing-GABA→BDNF
                          pathway exists only in development (Berninger et
                          al., Development 1995).)
    GLU  -> BDNF: +0.15  (canonical driver: activity-dependent BDNF
                          expression/secretion via NMDA/AMPA/mGluR → Ca²⁺ →
                          CaMK/MAPK/CREB (promoter IV).)
    CORT -> BDNF: -0.20  (corticosterone downregulates BDNF mRNA; GR–TrkB
                          interaction disrupts BDNF signaling; chronic stress
                          robustly lowers hippocampal BDNF (Numakawa et al.,
                          PNAS 2009).)
    OXY  -> BDNF: +0.10  (oxytocin→TrkB/BDNF facilitation in
                          social/hippocampal plasticity — moderate.)
    END  -> BDNF: +0.05  (β-endorphin/exercise-opioid pathway correlates with
                          BDNF — weak/indirect.)
    HIST -> BDNF: +0.00  (no documented direct coupling.)
    ADN  -> BDNF: +0.00  (no documented direct coupling.)
    ECB  -> BDNF: +0.00  (no documented direct coupling.)
    VP   -> BDNF: +0.00  (no documented direct coupling.)
    CRH  -> BDNF: +0.00  (no documented direct coupling.)
    OX   -> BDNF: +0.00  (no documented direct coupling.)
    EPI  -> BDNF: +0.00  (no documented direct coupling.)
    MEL  -> BDNF: +0.05  (melatonin restores hippocampal BDNF and reverses
                          sleep-deprivation loss (Zhang et al.; PMC4992538).)
════════════════════════════════════════════════════════════════════════
COUPLING: HOW BDNF AFFECTS OTHERS (matrix column 11)
════════════════════════════════════════════════════════════════════════

Index order: DA, SRT, NE, ACh, GABA, GLU, CORT, OXY, END,
HIST, ADN, BDNF, ECB, VP, CRH, OX, EPI, MEL

    coupling_matrix[j][11] — how bdnf influences target j.
    Deviation-gated: only sources ABOVE baseline couple (negative
    deviations clamp at -AUTORECEPTOR_THRESHOLD); suprathreshold
    gain 2.0; Hill level gate (n=2, EC50=baseline); state-dependent
    gain clamp [0.7, 1.3]; scaled by COUPLING_SCALE = 0.15.
    Weights are literature tiers: ±0.05 weak, ±0.10 moderate,
    ±0.15 strong, ±0.20 dominant, ±0.30 axis-defining.

    BDNF -> DA  : +0.10  (TrkB in VTA enhances DA neuron function/release
                          (Goggi et al., 2003).)
    BDNF -> SRT : +0.10  (TrkB trophic support of 5-HT neurons; raises 5-HT
                          turnover (Siuciak et al., 1996).)
    BDNF -> NE  : +0.10  (TrkB trophic maintenance of LC neurons (Matsumoto et
                          al.).)
    BDNF -> ACh : +0.10  (BDNF supports BF cholinergic neuron
                          survival/function; acute facilitatory modulation.)
    BDNF -> GABA: +0.10  (BDNF supports interneuron maturation/GABA release
                          (Henneberger/Rutherford).)
    BDNF -> GLU : +0.10  (BDNF enhances glutamate release/AMPAR transmission
                          (Lessmann; Carvalho et al.).)
    BDNF -> CORT: +0.05  (central BDNF activates HPA — icv BDNF raises
                          ACTH/corticosterone (Givalois et al., Endocrinology
                          2004) — weak.)
    BDNF -> OXY : +0.10  (BDNF supports magnocellular plasticity; modest
                          evidence for release.)
    BDNF -> END : +0.05  (β-endorphin/exercise-opioid pathway correlates with
                          BDNF — weak/indirect.)
    BDNF -> HIST: +0.00  (no documented direct coupling.)
    BDNF -> ADN : +0.00  (level owned by the dedicated sleep-pressure
                          mechanism (Process-S accumulation + glymphatic
                          clearance); no chemical in the set gates adenosine
                          release directly.)
    BDNF -> ECB : +0.00  (no documented direct coupling.)
    BDNF -> VP  : +0.00  (no documented direct coupling.)
    BDNF -> CRH : +0.00  (no documented direct coupling.)
    BDNF -> OX  : +0.00  (no documented direct coupling.)
    BDNF -> EPI : +0.00  (no documented direct coupling.)
    BDNF -> MEL : +0.00  (no documented direct coupling.)
════════════════════════════════════════════════════════════════════════
SPECIAL DYNAMICS
════════════════════════════════════════════════════════════════════════

BDNF recovery after stress:
    When cortisol has cleared below the stress-phase gate (0.06 —
    stress is over) and BDNF is still below its baseline (depleted
    by chronic stress), BDNF gets a recovery boost proportional to
    the serotonin level. Serotonin drives BDNF expression — this is
    why SSRIs help depression (increasing serotonin promotes BDNF
    recovery).

    if cort_level < 0.06 and bdnf_level < bdnf_baseline:
        recovery = srt_level * bdnf_recovery_rate * dt_scale
        bdnf_level += recovery

    This captures the neurobiological basis of stress recovery:
    after chronic stress depletes BDNF (via cortisol suppression),
    the recovery is driven by serotonin signaling, not just passive
    homeostatic drift.


════════════════════════════════════════════════════════════════════════
MATHEMATICAL FORMULAS
════════════════════════════════════════════════════════════════════════

Homeostatic force, effective level, coupling force, vesicular pool,
tonic/phasic, receptor adaptation, baseline adaptation: same
general formulas as dopamine.py.

BDNF recovery after stress:
    if cort_level < 0.06 and bdnf_level < bdnf_baseline:
        recovery = srt_level * bdnf_recovery_rate * dt_scale
        bdnf_level += recovery
    where bdnf_recovery_rate = 0.001 (NeuroTickParams default;
    the vector's schema-reserved field carries 0.005)


════════════════════════════════════════════════════════════════════════
CIRCADIAN MODULATION
════════════════════════════════════════════════════════════════════════

    modifier = 1.0 (no circadian modulation)


════════════════════════════════════════════════════════════════════════
BRAIN WAVE COUPLING
════════════════════════════════════════════════════════════════════════

No direct BDNF -> band coupling exists. BDNF reaches the oscillators
only through plasticity_gate -> the NeuroSummary plasticity term ->
the gamma target (high plasticity supports integration), so
neurotrophic tone supports gamma indirectly. The per-band chemical
gains in Inner_World/Python/brain_waves.py do not read BDNF.


════════════════════════════════════════════════════════════════════════
ROLE IN EMERGENT PHASES
════════════════════════════════════════════════════════════════════════

Plasticity gate:
    plasticity_gate = bdnf_eff * corticosteroid_ltp_facilitation(cort)

    The cortisol term is the MR/GR inverted-U (Diamond et al., 1992;
    de Kloet et al., 1999), not a linear suppression:

        mr = c / (c + 0.002)                     (MR occupancy, c = max(cort, 0.02))
        gr = c² / (c² + 0.0036)                  (GR occupancy, Hill n = 2)
        facilitation = mr * (1 - gr) / 0.83      (normalized to ~1 at optimum)

    Resting cortisol sits at the optimum — mineralocorticoid receptors
    saturated, glucocorticoid receptors only ~10% occupied. Supra-peak
    GR recruitment degrades plasticity asymptotically, never a hard
    cutoff. (The older BDNF * (1 - CORT * 0.5) form was retired: it
    could not express the inverted-U and misread the cortisol scale.)

Metaplasticity gating:
    The coupling matrix self-modifies only when plasticity_gate >
    0.1. Chronic stress (high cortisol) suppresses BDNF, which
    suppresses plasticity_gate, which suppresses metaplasticity —
    a protective mechanism that prevents stress from permanently
    rewiring the brain.


════════════════════════════════════════════════════════════════════════
APPLICATION IN GENESIS
════════════════════════════════════════════════════════════════════════

No magnitude clamp:
    Impulses carry no per-chemical magnitude cap — the substrate
    sanitizes the magnitude (NaN -> 0), bounds impulse *velocity*
    (±1), attenuates positive doses by the vesicular pool
    (delivered = magnitude * pool, pool in [0, 1]), and sanitizes
    the level; the dose itself is uncapped.

Python modules that send BDNF impulses:
    - limbic_system/emotional_regulator.py only: plasticity
      maintenance (+0.10 low / +0.04 moderate), hidden-stress
      correction (+0.08), overwhelm (+0.2 * social_modulation),
      stress recovery (+0.15 * social_modulation), sleep support
      (+0.02) — all raw or dampened impulses

Python modules that read BDNF:
    - limbic_system/emotion.py: plasticity_gate -> EmotionalState
      .plasticity
    - limbic_system/emotional_regulator.py: homeostatic regulation
      off emotion.plasticity
    - frontal_lobe/prefrontal.py: emotion.plasticity gates behavior
    - Inner_World/Python/memory/working.py + memory.py: plasticity term
      in capacity gating; BDNF rides the emotional tag vector
    - Self_World/sleep/inner_life.py: "bdnf" in the neuromodulatory
      self-model names

Rust-side consumers (Self_World/Rust/):
    - state/neurochemical.rs: plasticity_gate = bdnf_eff *
      corticosteroid_ltp_facilitation(cort)
    - state/memory.rs update_gating: BDNF recovery boost after
      stress clears (srt_level * bdnf_recovery_rate * dt)
    - daemon/consolidation.rs + state/core_state.rs: emotional tag
      and snapshot carry BDNF

Typical impulse scenarios (emotional_regulator.py):
    - Low plasticity: +0.10 BDNF + 0.05 SRT (raw impulse)
    - Moderate plasticity: +0.04 BDNF + 0.02 SRT (raw impulse)
    - Hidden stress (neutral valence, high cortisol): +0.08 BDNF
      alongside cortisol -0.20 (raw impulse)
    - Overwhelmed: +0.2 * social_modulation (raw impulse)
    - Stressed: +0.15 * social_modulation (raw impulse)
    - Sleeping: +0.02 (dampened impulse)
"""

from __future__ import annotations

from dataclasses import dataclass

from Self_World.Python.genesis_client.protocol import CHEM_BDNF

__all__ = ["BDNF", "CHEM_BDNF"]


@dataclass(frozen=True, slots=True)
class BDNF:
    """BDNF — brain-derived neurotrophic factor; plasticity gate.

    Level is fractional receptor occupancy on the
    physiological band ≈0.25–0.77 — never a normalized 0–1
    fraction.

    All values synchronized with Self_World/Rust/neurochemical/bdnf.rs
    (this chemical's math — occupancy, concentration, physiological
    bounds) and Self_World/Rust/state/neurochemical.rs (the shared
    dynamics).
    """

    index: int = CHEM_BDNF
    name: str = "bdnf"
    baseline: float = 0.45
    receptor_adaptation_multiplier: float = 0.3
    receptor_subtypes: tuple[str, str] = ("TrkB", "p75NTR")
    receptor_subtype_balance: tuple[float, float] = (1.0, 1.0)
    origin: tuple[str, ...] = ("throughout brain", "hippocampus", "cortex", "amygdala")
    projections: tuple[str, ...] = ("local paracrine/autocrine",)
    receptors: tuple[str, ...] = ("TrkB", "p75NTR")
    circadian_modifier: str = "1.0 (no circadian modulation)"
    role: str = "plasticity gate, neurogenesis, synaptic strengthening"
    recovery_rate: float = 0.001
