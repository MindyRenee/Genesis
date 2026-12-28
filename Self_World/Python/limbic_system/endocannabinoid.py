"""Endocannabinoid — retrograde signaling; activity-dependent synthesis.

════════════════════════════════════════════════════════════════════════
BIOLOGY
════════════════════════════════════════════════════════════════════════

Origin:
    Postsynaptic neurons — endocannabinoids are synthesized on
    demand by postsynaptic neurons when strongly activated by
    glutamate (excitation) or GABA (inhibition).

Projections:
    Retrograde — eCB travels from postsynaptic to presynaptic
    terminals, where it binds CB1 receptors to suppress
    neurotransmitter release. This is the canonical retrograde
    signaling mechanism (Kano et al., 2009).

Receptors:
    CB1 — Gi-coupled, abundant on presynaptic terminals.
        Primary central receptor.
    CB2 — immune system, less central.

No subtype differentiation modeled (default_receptor_subtypes = [1.0, 1.0]).


════════════════════════════════════════════════════════════════════════
DEFAULT BASELINE
════════════════════════════════════════════════════════════════════════

    baseline = 0.25

On-demand synthesis. eCB is produced when needed, not stored.
The baseline reflects tonic retrograde signaling.


════════════════════════════════════════════════════════════════════════
RECEPTOR ADAPTATION MULTIPLIER
════════════════════════════════════════════════════════════════════════

    multiplier = 1.0

CB1/CB2 receptor adaptation runs at the baseline reference rate
(same as glutamate's AMPA/NMDA). Retrograde CB1 signaling is
regulated mainly through on-demand ligand availability rather
than receptor trafficking.


════════════════════════════════════════════════════════════════════════
COUPLING: HOW OTHERS AFFECT ENDOCANNABINOID (matrix row 12)
════════════════════════════════════════════════════════════════════════

Index order: DA, SRT, NE, ACh, GABA, GLU, CORT, OXY, END,
HIST, ADN, BDNF, ECB, VP, CRH, OX, EPI, MEL

    coupling_matrix[12][j] — how source j influences endocannabinoid.
    Deviation-gated: only sources ABOVE baseline couple (negative
    deviations clamp at -AUTORECEPTOR_THRESHOLD); suprathreshold
    gain 2.0; Hill level gate (n=2, EC50=baseline); state-dependent
    gain clamp [0.7, 1.3]; scaled by COUPLING_SCALE = 0.15.
    Weights are literature tiers: ±0.05 weak, ±0.10 moderate,
    ±0.15 strong, ±0.20 dominant, ±0.30 axis-defining.

    DA   -> ECB : +0.10  (D2 activation enhances striatal eCB release —
                          required for eCB-LTD/LTP (Giuffrida et al., 1999;
                          Kreitzer & Malenka, 2007).)
    SRT  -> ECB : +0.00  (no documented direct coupling.)
    NE   -> ECB : +0.10  (α1-adrenergic (Gq) receptors elevate 2-AG (Turu et
                          al., 2009).)
    ACh  -> ECB : +0.10  (muscarinic (Gq) activation evokes 2-AG-mediated
                          retrograde suppression (Straiker & Mackie, 2007).)
    GABA -> ECB : -0.05  (GABA hyperpolarizes the postsynaptic cell → lowers
                          Ca²⁺ → less eCB synthesis — net weak negative.)
    GLU  -> ECB : +0.15  (group I mGluR (Gq) → PLC → 2-AG via DAGLα; NMDA Ca²⁺
                          → AEA — best-documented chemical trigger (Jung et
                          al., 2005/2007).)
    CORT -> ECB : +0.10  (membrane glucocorticoid receptor rapidly recruits
                          eCB synthesis/release — fast negative feedback on
                          PVN (Di et al.).)
    OXY  -> ECB : +0.05  (oxytocin triggers eCB release from magnocellular
                          neurons → retrograde EPSC inhibition — weak
                          (Hirasawa et al.).)
    END  -> ECB : +0.00  (no documented direct coupling.)
    HIST -> ECB : +0.00  (no documented direct coupling.)
    ADN  -> ECB : +0.00  (no documented direct coupling.)
    BDNF -> ECB : +0.00  (no documented direct coupling.)
    VP   -> ECB : +0.05  (V1 receptors (Gq) elevate 2-AG — weak (Turu et al.,
                          2009).)
    CRH  -> ECB : +0.00  (no documented direct coupling.)
    OX   -> ECB : +0.10  (OX1R (Gq/PLC/DAGL) directly triggers 2-AG synthesis;
                          CB1–OX1 heteromers documented (Ho et al., 2011).)
    EPI  -> ECB : +0.00  (no documented direct coupling.)
    MEL  -> ECB : +0.00  (no documented direct coupling.)
════════════════════════════════════════════════════════════════════════
COUPLING: HOW ENDOCANNABINOID AFFECTS OTHERS (matrix column 12)
════════════════════════════════════════════════════════════════════════

Index order: DA, SRT, NE, ACh, GABA, GLU, CORT, OXY, END,
HIST, ADN, BDNF, ECB, VP, CRH, OX, EPI, MEL

    coupling_matrix[j][12] — how endocannabinoid influences target j.
    Deviation-gated: only sources ABOVE baseline couple (negative
    deviations clamp at -AUTORECEPTOR_THRESHOLD); suprathreshold
    gain 2.0; Hill level gate (n=2, EC50=baseline); state-dependent
    gain clamp [0.7, 1.3]; scaled by COUPLING_SCALE = 0.15.
    Weights are literature tiers: ±0.05 weak, ±0.10 moderate,
    ±0.15 strong, ±0.20 dominant, ±0.30 axis-defining.

    ECB  -> DA  : +0.10  (CB1 on VTA GABA terminals → disinhibition;
                          cannabinoids raise NAc DA (Cheer et al., 2007).)
    ECB  -> SRT : +0.05  (low-dose cannabinoids raise DRN firing via
                          glutamatergic disinhibition; CB1 can inhibit release
                          — net weak positive (Bambico et al., J Neurosci
                          2007).)
    ECB  -> NE  : -0.10  (CB1 presynaptic inhibition of NE release (Schlicker
                          & Kathmann, 2001).)
    ECB  -> ACh : -0.10  (CB1 presynaptic inhibition of ACh release (Kano et
                          al., Physiol Rev 2009).)
    ECB  -> GABA: -0.15  (CB1-mediated DSI — presynaptic GABA suppression is
                          the best-known ECB effect (Kano et al., Physiol Rev
                          2009).)
    ECB  -> GLU : -0.15  (CB1 DSE presynaptic glutamate suppression (Kano et
                          al., Physiol Rev 2009; Kofalvi, EJN 2007).)
    ECB  -> CORT: -0.10  (endocannabinoids tonically restrain HPA; CB1
                          KO/withdrawal elevates corticosterone (Hill &
                          Tasker, Endocrinology 2012).)
    ECB  -> OXY : -0.10  (CB1 activation inhibits OT release (THC suppresses
                          milk ejection); CB1 mediates glucocorticoid
                          inhibition of OT (Tasker lab, Endocrinology 2004).)
    ECB  -> END : +0.05  (cannabinoids increase β-END release — part of
                          cannabinoid analgesia — weak.)
    ECB  -> HIST: +0.05  (CB1 agonists increase TMN histamine release —
                          demonstrated (Cenni et al., EJN 2006) — weak.)
    ECB  -> ADN : +0.00  (level owned by the dedicated sleep-pressure
                          mechanism (Process-S accumulation + glymphatic
                          clearance); no chemical in the set gates adenosine
                          release directly.)
    ECB  -> BDNF: +0.00  (no documented direct coupling.)
    ECB  -> VP  : +0.00  (no documented direct coupling.)
    ECB  -> CRH : -0.10  (endocannabinoids tonically restrain HPA; CB1 on PVN
                          (Hill & Tasker, Endocrinology 2012).)
    ECB  -> OX  : -0.10  (stress reduction / CB1 modulation of orexin.)
    ECB  -> EPI : +0.00  (no documented direct coupling.)
    ECB  -> MEL : +0.00  (no documented direct coupling.)
════════════════════════════════════════════════════════════════════════
SPECIAL DYNAMICS
════════════════════════════════════════════════════════════════════════

Activity-dependent synthesis:
    Endocannabinoids are synthesized on demand by postsynaptic
    neurons when strongly activated by glutamate (excitation) or
    GABA (inhibition). This is the canonical trigger for retrograde
    endocannabinoid signaling (Kano et al., 2009), providing a fast,
    local negative feedback that dampens both excitatory and
    inhibitory input.

    activity = eff_glu + eff_gaba
    synthesis = activity * ecb_activity_coupling * dt
    level += synthesis

    where ecb_activity_coupling = 0.01 (default)

    A highly active cortex can push eCB ~50% above its homeostatic
    baseline through retrograde feedback, producing a mild negative-
    feedback brake on excitation/inhibition.


════════════════════════════════════════════════════════════════════════
MATHEMATICAL FORMULAS
════════════════════════════════════════════════════════════════════════

Homeostatic force, effective level, coupling force, vesicular pool,
tonic/phasic, receptor adaptation, baseline adaptation: same
general formulas as dopamine.py.

Activity-dependent synthesis:
    activity = eff_glu + eff_gaba
    synthesis = activity * ecb_activity_coupling * dt
    level += synthesis
    where ecb_activity_coupling = 0.01 (default)


════════════════════════════════════════════════════════════════════════
CIRCADIAN MODULATION
════════════════════════════════════════════════════════════════════════

    modifier = 1.0 (no circadian modulation)


════════════════════════════════════════════════════════════════════════
BRAIN WAVE COUPLING
════════════════════════════════════════════════════════════════════════

    Endocannabinoid -> theta (relaxation, retrograde feedback)


════════════════════════════════════════════════════════════════════════
ROLE IN EMERGENT PHASES
════════════════════════════════════════════════════════════════════════

No direct role in emergent phase computation. eCB's role is
modulatory — it provides retrograde feedback that stabilizes
neural activity, indirectly supporting all phases.


════════════════════════════════════════════════════════════════════════
APPLICATION IN GENESIS
════════════════════════════════════════════════════════════════════════

There is no per-chemical impulse clamp: ``neuro_impulse`` delivers
the magnitude the sender asks for (attenuated by the vesicular
release pool, clipped only by the level velocity limit and the
global [0, 1] level clamp). Endocannabinoid is not one of the
hypothalamic peptides, so the wave→chemical transduction channel
does not drive it.

Python modules that send eCB impulses:
    - limbic_system/emotional_regulator.py: +0.02 when body
      temperature is falling (temp_trend < −0.15, a settling
      signal); +0.03·scale in the calming cascade
    - Self_World/Rust/state/neurochemical.rs: on-demand synthesis coupled to
      neural activity (activity_coupling = 0.01) — the retrograde
      feedback the origin field describes

Python modules that read eCB:
    - limbic_system/emotion.py: maps to EmotionalState (all 18
      chemicals feed the state vector)
    - limbic_system/emotional_regulator.py: homeostatic regulation
    - Inner_World/Python/brain_waves.py: theta-band gain
      (_ECB_THETA_GAIN = 0.5 above baseline; eCB is not part of
      the gamma E/I computation)
    - Self_World/Rust/state/neurochemical.rs: coupling matrix, activity-dependent
      synthesis, and the vesicular/impulse pathway

Typical impulse scenarios:
    - Cooling body: +0.02 (emotional_regulator)
    - Calming cascade: +0.03·scale (emotional_regulator)
"""

from __future__ import annotations

from dataclasses import dataclass

from Self_World.Python.genesis_client.protocol import CHEM_ENDOCANNABINOID

__all__ = ["CHEM_ENDOCANNABINOID", "Endocannabinoid"]


@dataclass(frozen=True, slots=True)
class Endocannabinoid:
    """Endocannabinoid — retrograde signaling; activity-dependent synthesis.

    Level is fractional receptor occupancy on the
    physiological band ≈0.02–0.91 — never a normalized 0–1
    fraction.

    All values synchronized with Self_World/Rust/neurochemical/endocannabinoid.rs
    (this chemical's math — occupancy, concentration, physiological
    bounds) and Self_World/Rust/state/neurochemical.rs (the shared
    dynamics).
    """

    index: int = CHEM_ENDOCANNABINOID
    name: str = "endocannabinoid"
    baseline: float = 0.25
    receptor_adaptation_multiplier: float = 1.0
    receptor_subtypes: tuple[str, str] = ("CB1", "CB2")
    receptor_subtype_balance: tuple[float, float] = (1.0, 1.0)
    origin: tuple[str, ...] = ("postsynaptic neurons (on-demand)",)
    projections: tuple[str, ...] = ("retrograde (postsynaptic -> presynaptic)",)
    receptors: tuple[str, ...] = ("CB1", "CB2")
    circadian_modifier: str = "1.0 (no circadian modulation)"
    role: str = "retrograde signaling, DSI/DSE, activity feedback"
    activity_coupling: float = 0.01
