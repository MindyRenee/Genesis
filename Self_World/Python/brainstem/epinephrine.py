"""Epinephrine — fast stress arousal; sympathetic chain.

════════════════════════════════════════════════════════════════════════
BIOLOGY
════════════════════════════════════════════════════════════════════════

Origin:
    Adrenal medulla — endocrine, released into bloodstream in
    response to sympathetic nervous system activation.
    (Note: central epinephrine neurons are sparse; most central
    "epinephrine-like" effects are from norepinephrine. The model
    treats epinephrine as the peripheral/sympathetic component.)

Projections:
    Bloodstream (hormonal). Acts on alpha-AR and beta-AR throughout
    the body and brain.

Receptors:
    alpha-1 (α1) — excitatory, Gq-coupled
    alpha-2 (α2) — inhibitory, Gi-coupled (autoreceptor)
    beta-1 (β1) — excitatory, Gs-coupled (heart)
    beta-2 (β2) — excitatory, Gs-coupled (lungs, smooth muscle)

No subtype differentiation modeled (default_receptor_subtypes = [1.0, 1.0]).


════════════════════════════════════════════════════════════════════════
DEFAULT BASELINE
════════════════════════════════════════════════════════════════════════

    baseline = 0.15

Very low unless stressed. Epinephrine is a fast stress arousal
hormone — released in "fight or flight" responses.


════════════════════════════════════════════════════════════════════════
RECEPTOR ADAPTATION MULTIPLIER
════════════════════════════════════════════════════════════════════════

    multiplier = 1.1

β-AR desensitizes quickly — adrenergic receptors adapt faster
than the baseline reference (glutamate at 1.0×).


════════════════════════════════════════════════════════════════════════
COUPLING: HOW OTHERS AFFECT EPINEPHRINE (matrix row 16)
════════════════════════════════════════════════════════════════════════

Index order: DA, SRT, NE, ACh, GABA, GLU, CORT, OXY, END, HIST,
ADN, BDNF, ECB, VP, CRH, OX, EPI, MEL

    NE   -> EPI: +0.10  (sympathetic chain.)
    ACh  -> EPI: +0.10  (preganglionic cholinergic stimulation of adrenal medulla — the strongest
                        coupling for EPI.)
    GABA -> EPI: -0.10  (weak volume transmission.)
    GLU  -> EPI: +0.10  (weak volume transmission.)
    CORT -> EPI: +0.10  (PNMT enzyme induction.)
    VP   -> EPI: +0.10  (weak volume transmission.)
    CRH  -> EPI: +0.10  (sympathetic stress pathway.)
    OX   -> EPI: +0.10  (sympathetic activation.)
    DA   -> EPI: 0.00   (no direct coupling)
    SRT  -> EPI: 0.00   (no direct coupling)
    OXY  -> EPI: 0.00   (no direct coupling)
    END  -> EPI: 0.00   (no direct coupling)
    HIST -> EPI: 0.00   (no direct coupling)
    ADN  -> EPI: 0.00   (no direct coupling)
    BDNF -> EPI: 0.00   (no direct coupling)
    ECB  -> EPI: 0.00   (no direct coupling)
    MEL  -> EPI: 0.00   (no direct coupling)

════════════════════════════════════════════════════════════════════════
COUPLING: HOW EPINEPHRINE AFFECTS OTHERS (matrix column 16)
════════════════════════════════════════════════════════════════════════

    EPI -> NE :  +0.10  (sympathetic chain.)
    EPI -> GABA:  -0.10  (weak volume transmission.)
    EPI -> GLU:  +0.10  (weak volume transmission.)
    EPI -> VP :  +0.10  (sympathetic co-activation.)
    EPI -> OX :  -0.10  (alpha-2-adrenoceptor hyperpolarization —
                         adrenaline inhibits orexin neurons like NE/DA.)
    EPI -> DA :  0.00   (no direct coupling)
    EPI -> SRT:  0.00   (no direct coupling)
    EPI -> ACh:  0.00   (no direct coupling)
    EPI -> CORT:  0.00   (no direct coupling)
    EPI -> OXY:  0.00   (no direct coupling)
    EPI -> END:  0.00   (no direct coupling)
    EPI -> HIST:  0.00   (no direct coupling)
    EPI -> ADN:  0.00   (no direct coupling)
    EPI -> BDNF:  0.00   (no direct coupling)
    EPI -> ECB:  0.00   (no direct coupling)
    EPI -> CRH:  0.00   (no direct coupling)
    EPI -> MEL:  0.00   (no direct coupling)

════════════════════════════════════════════════════════════════════════
SPECIAL DYNAMICS
════════════════════════════════════════════════════════════════════════

Circulating hormone pool (no neural spring):
    Epinephrine is a circulating hormone — it integrates in the
    hormone-clearance pool, NOT the neural velocity system: no
    homeostatic force, no velocity momentum. Its level relaxes
    toward its baseline at the measured plasma half-life
    (EPINEPHRINE_METABOLIC_RATE = 4.6e-3/s, t½ ≈ 2.5 min —
    hepatic COMT/MAO clearance; adrenaline elevations outlast
    their cause by only a few minutes).

Release drives:
    No dedicated secretion term — adrenaline arrives through
    impulses and the attenuated coupling modulators. The matrix
    carries the sympathetic chain: NE, ACh, GLU, VAS, CRH and OX
    inputs are excitatory, GABA inhibitory, and CORT→EPI models
    PNMT induction (glucocorticoids upregulate the enzyme that
    converts norepinephrine to epinephrine in the adrenal
    medulla).

Precursor gating (latent):
    Epinephrine is tyrosine-gated — the deepest link in the
    TYR → DA → NE → EPI cascade, so capacities multiply along
    the chain (state/amino_acids.rs). In practice the gate
    never engages: the amino-acid pools are held at fed
    equilibrium by a constant nutritional influx and no meal
    channel is wired (nutrient_intake has no callers), so
    capacity stays ≈ 1.0 and the pool's homeostatic_baseline
    is unscaled.

Coupling and impulses:
    Coupling inputs and impulses still act as release modulators,
    attenuated by HORMONE_COUPLING_GAIN = 0.06 so a persistent
    neural push settles at a bounded deviation instead of pinning
    at the clamp. Negative coupling acts as enhanced clearance
    (multiplicative), positive coupling as additive release.


════════════════════════════════════════════════════════════════════════
MATHEMATICAL FORMULAS
════════════════════════════════════════════════════════════════════════

Homeostatic force:
    homeostatic_force = 0.0  (circulating pool — no set-point pull)

Hormone pool (exact first-order update over dt):
    eq    = homeostatic_baseline          # drive = 0
    level = eq + (level - eq) * exp(-k * dt) + noise
    k     = EPINEPHRINE_METABOLIC_RATE = 4.6e-3/s

Coupling modulators:
    coupled = coupling_force * HORMONE_COUPLING_GAIN   # 0.06
    if coupled < 0:  level *= exp(coupled * dt)       # enhanced clearance
    else:            level += coupled * dt            # additive release
    level = clamp(level, 0.0, 1.0);  velocity = 0

Effective level, coupling force inputs, vesicular pool,
tonic/phasic, receptor adaptation, baseline adaptation: same
general formulas as dopamine.py.


════════════════════════════════════════════════════════════════════════
CIRCADIAN MODULATION
════════════════════════════════════════════════════════════════════════

    modifier = 1.0 (no circadian modulation)


════════════════════════════════════════════════════════════════════════
BRAIN WAVE COUPLING
════════════════════════════════════════════════════════════════════════

    Epinephrine -> beta (fast stress arousal, sympathetic activation)


════════════════════════════════════════════════════════════════════════
ROLE IN EMERGENT PHASES
════════════════════════════════════════════════════════════════════════

Arousal equation:
    arousal_promoters = NE*0.20 + HIST*0.15 + DA*0.15 + ACh*0.15
                       + OX*0.20 + EPI*0.10
    (epinephrine weight = 0.10 — fast stress arousal)


════════════════════════════════════════════════════════════════════════
APPLICATION IN GENESIS
════════════════════════════════════════════════════════════════════════

There is no per-chemical impulse clamp: ``neuro_impulse`` delivers
the magnitude the sender asks for (attenuated by the vesicular
release pool, clipped only by the level velocity limit and the
global [0, 1] level clamp — cortisol and NE carry tighter dedicated
caps (0.80 / 0.90), epinephrine does not). Epinephrine is not a
hypothalamic peptide, so the wave→chemical transduction channel
does not drive it.

Python modules that send epinephrine impulses:
    - brainstem/lifecycle.py: +0.05·scale on lifecycle events
    - brainstem/heart.py: +0.05 palpitation alongside the NE
      palpitation on arrhythmia onset
    - (Otherwise driven through the coupling matrix — NE, ACh, and
      CRH excite it — plus its circulating-pool metabolic decay,
      EPINEPHRINE_METABOLIC_RATE = 4.6e-3/s)

Python modules that read epinephrine:
    - limbic_system/emotion.py: maps to EmotionalState (all 18
      chemicals feed the state vector; EPI weight 0.10 in arousal)
    - limbic_system/emotional_regulator.py: homeostatic regulation
    - Self_World/Rust/daemon/consolidation.rs: consolidation gate (epi·0.10
      term in the arousal-weighted sum)

Typical impulse scenarios:
    - Lifecycle event: +0.05·scale (brainstem/lifecycle.py)
    - Palpitation: +0.05 (brainstem/heart.py)
"""

from __future__ import annotations

from dataclasses import dataclass

from Self_World.Python.genesis_client.protocol import CHEM_EPINEPHRINE

__all__ = ["CHEM_EPINEPHRINE", "Epinephrine"]


@dataclass(frozen=True, slots=True)
class Epinephrine:
    """Epinephrine — fast stress arousal; sympathetic chain.

    Level is fractional receptor occupancy on the
    physiological band ≈0.02–0.80 — never a normalized 0–1
    fraction.

    All values synchronized with Self_World/Rust/neurochemical/epinephrine.rs
    (this chemical's math — occupancy, concentration, physiological
    bounds) and Self_World/Rust/state/neurochemical.rs (the shared
    dynamics).
    """

    index: int = CHEM_EPINEPHRINE
    name: str = "epinephrine"
    baseline: float = 0.15
    receptor_adaptation_multiplier: float = 1.1
    receptor_subtypes: tuple[str, str] = ("alpha-AR", "beta-AR")
    receptor_subtype_balance: tuple[float, float] = (0.5, 0.5)
    origin: tuple[str, ...] = ("adrenal medulla",)
    projections: tuple[str, ...] = ("bloodstream",)
    receptors: tuple[str, ...] = ("alpha-1", "alpha-2", "beta-1", "beta-2")
    circadian_modifier: str = "1.0 (no circadian modulation)"
    role: str = "fast stress arousal, sympathetic activation, fight-or-flight"
    metabolic_decay_rate: float = 0.0046
