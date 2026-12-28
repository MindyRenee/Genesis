"""Dopamine — reward prediction error, motivation, and the Go/NoGo pathway.

════════════════════════════════════════════════════════════════════════
BIOLOGY
════════════════════════════════════════════════════════════════════════

Origin:
    Ventral tegmental area (VTA) — reward/motivation pathway
    Substantia nigra pars compacta (SNc) — motor pathway

Projections:
    Mesolimbic:    VTA -> nucleus accumbens (reward, motivation)
    Mesocortical:  VTA -> prefrontal cortex (cognitive control)
    Nigrostriatal: SNc -> dorsal striatum (motor control, habits)

Receptors:
    D1 family (D1, D5) — excitatory, Gs-coupled, Go pathway (direct,
        facilitative). Activation facilitates action.
    D2 family (D2, D3, D4) — inhibitory, Gi-coupled, NoGo pathway
        (indirect, suppressive). Activation suppresses action.

Receptor subtypes (default_receptor_subtypes):
    [D1, D2] = [0.50, 0.50] — balanced Go/NoGo at birth.

The D1/D2 distinction is critical: the same dopamine concentration
produces opposite effects depending on which receptor it binds to.
D1 activation facilitates action (Go); D2 activation suppresses
action (NoGo). This is the basal ganglia's action selection mechanism.


════════════════════════════════════════════════════════════════════════
DEFAULT BASELINE
════════════════════════════════════════════════════════════════════════

    baseline = 0.35

Tonic DA extracellular concentration ~90 nM (ACS Omega 2024), but varies
by region (PFC ~10-20 nM historically reported). The baseline reflects
tonic firing rate (~4 Hz average) not absolute concentration. Phasic
bursts are large and activate low-affinity D1 receptors.


════════════════════════════════════════════════════════════════════════
RECEPTOR ADAPTATION MULTIPLIER
════════════════════════════════════════════════════════════════════════

    multiplier = 1.2

D2/D3 receptors traffic rapidly. Dopaminergic receptors adapt
faster than the baseline reference (glutamate at 1.0×).


════════════════════════════════════════════════════════════════════════
COUPLING: HOW OTHERS AFFECT DOPAMINE (matrix row 0)
════════════════════════════════════════════════════════════════════════

Index order: DA, SRT, NE, ACh, GABA, GLU, CORT, OXY, END, HIST,
ADN, BDNF, ECB, VP, CRH, OX, EPI, MEL

    Diffuse tier is ±0.10 throughout (the matrix-wide volume-
    transmission strength — see the coupling matrix header in
    neurochemical.rs). Two entries are NOT diffuse:

    END  -> DA : +0.10  (endorphin disinhibition of DA — mu-opioid
    -> GABA interneuron -> DA disinhibition. The documented strong
    positive coupling for DA, appropriate for runner's high.)
    GABA -> DA : -0.10  (GABAergic inhibition of VTA DA neurons.)
    CORT -> DA : +0.10  (glucocorticoids potentiate dopaminergic
    signaling — intra-PFC corticosterone increases DA efflux
    (Butts et al., 2011); slows NAc DA clearance via uptake2/OCT3
    (Graf et al., 2013); systemic CORT elevates NAc DA
    (Piazza et al., PNAS 1996).)
    ADN  -> DA : -0.10  (strital A2A–D2 receptor heteromer —
    adenosine A2A activation lowers D2 affinity/efficacy; the
    interaction caffeine blocks. Ferré et al., PNAS 2015.)
    SRT  -> DA : -0.10  (matrix value — ALWAYS overridden by the
    region-specific path below; see SPECIAL DYNAMICS.)
    MEL  -> DA : -0.10  (sleep suppression of dopaminergic arousal.)
    NE   -> DA : +0.10  (weak volume transmission.)
    ACh  -> DA : +0.10  (co-fluctuation at ~2 Hz, Howe et al., 2023.)
    GLU  -> DA : +0.10  (weak volume transmission.)
    OXY  -> DA : +0.10  (weak volume transmission.)
    HIST -> DA : +0.10  (weak volume transmission.)
    BDNF -> DA : +0.10  (weak volume transmission.)
    ECB  -> DA : +0.10  (weak volume transmission.)
    OX   -> DA : +0.10  (weak volume transmission.)
    VP   -> DA : 0.00   (no direct coupling)
    CRH  -> DA : 0.00   (no direct coupling)
    EPI  -> DA : 0.00   (no direct coupling)

════════════════════════════════════════════════════════════════════════
COUPLING: HOW DOPAMINE AFFECTS OTHERS (matrix column 0)
════════════════════════════════════════════════════════════════════════

    DA  -> SRT:  -0.10  (weak volume transmission.)
    DA  -> NE :  +0.10  (weak volume transmission.)
    DA  -> ACh:  +0.10  (co-fluctuation at ~2 Hz (Howe et al., 2023).)
    DA  -> GABA:  -0.10  (weak volume transmission.)
    DA  -> GLU:  +0.10  (weak volume transmission.)
    DA  -> OXY:  +0.10  (weak volume transmission.)
    DA  -> END:  +0.10  (weak volume transmission.)
    DA  -> HIST:  +0.10  (weak volume transmission.)
    DA  -> BDNF:  +0.10  (trophic support.)
    DA  -> ECB:  +0.10  (reward-driven eCB synthesis.)
    DA  -> VP :  +0.10  (weak volume transmission.)
    DA  -> CORT:  0.00   (no direct coupling — CORT is produced only
                         by the HPA cascade)
    DA  -> ADN:  0.00   (no direct coupling)
    DA  -> CRH:  0.00   (no direct coupling)
    DA  -> OX :  -0.10  (catecholamines HYPERPOLARIZE orexin
                         neurons via α2-adrenoceptors — the arousal
                         loop is negative feedback (Li & van den Pol,
                         J Neurosci 2005; Yamanaka et al., 2006))
    DA  -> EPI:  0.00   (no direct coupling)
    DA  -> MEL:  0.00   (no direct coupling)

════════════════════════════════════════════════════════════════════════
SPECIAL DYNAMICS
════════════════════════════════════════════════════════════════════════

Subtype-weighted effective level:
    Dopamine's coupling to other chemicals uses its D1/D2 receptor
    subtype-weighted effective level. When D1 dominates, dopamine's
    coupling to arousal chemicals (NE, ACh, GLU) is amplified; when
    D2 dominates, dopamine's coupling to inhibitory chemicals (GABA)
    is amplified instead. The same dopamine concentration produces
    different coupling depending on receptor state.

    subtype_effective_level = base * (d1 - d2) / total * 2.0 + base
    (finite; no range bound)

Phasic boost:
    Phasic bursts activate low-affinity D1 (excitatory) receptors,
    adding signaling beyond the tonic baseline.

    effective = base + phasic_level * d1_weight * 0.3
    (finite; no range bound)

    Tonic level activates high-affinity D2 receptors (mood
    maintenance). Phasic bursts activate low-affinity D1 receptors
    (reward signaling).

Region-specific SRT->DA coupling override:
    The matrix's SRT->DA entry is ALWAYS overridden by the
    region-specific path (the matrix value is inert for this pair):
    - Default region:  -0.025  (average of striatum and PFC paths)
    - Striatum:        -0.20   (5-HT2A, inhibitory)
    - PFC:             +0.15   (5-HT1A, facilitatory)
    NOTE: ``active_region`` has no callers today — the vector sits
    at Default (-0.025) permanently.


════════════════════════════════════════════════════════════════════════
MATHEMATICAL FORMULAS
════════════════════════════════════════════════════════════════════════

Homeostatic force (with autoreceptor nonlinearity):

    deviation = homeostatic_baseline - level
    abs_dev = |deviation|
    excess = max(0, abs_dev - AUTORECEPTOR_THRESHOLD)
    nonlinear_factor = 1 + AUTORECEPTOR_GAIN * excess^2
    homeostatic_force = deviation * homeostatic_rate * nonlinear_factor

    where homeostatic_baseline = circadian_baseline *
        amino_acid_capacity. Dopamine is tyrosine-gated, but the
        gate is latent: amino_acid pools are held at their fed
        equilibrium by a constant nutritional influx (no meal
        channel is wired — nutrient_intake has no callers), so
        capacity stays ≈ 1.0 unless synthesis drains ever
        outpace supply.

    where:
        AUTORECEPTOR_THRESHOLD = 0.15
        AUTORECEPTOR_GAIN = 200.0
        homeostatic_rate = 0.04 (default)

    Calibration:
    - At deviation 0.10: factor = 1.0 (purely linear)
    - At deviation 0.20: factor = 1.5 (mild correction)
    - At deviation 0.30: factor = 5.5 (moderate)
    - At deviation 0.50: factor = 25.5 (strong)

Effective level:

    effective = level * receptor_sensitivity * desensitization * internalization
    (finite; no range bound)

Subtype-weighted effective level:

    d1 = receptor_subtypes[0]
    d2 = receptor_subtypes[1]
    total = d1 + d2
    subtype_effective = base * (d1 - d2) / total * 2.0 + base
    (finite; no range bound)

Phasic boost:

    effective = base + phasic_level * d1_weight * 0.3
    (finite; no range bound)

Coupling force (sum over all chemicals j != i):

    deviation_j = max(-AUTORECEPTOR_THRESHOLD, eff_j - baseline_j)
    if deviation_j > 0:
        deviation_j *= (1 + SUPRATHRESHOLD_COUPLING_GAIN * deviation_j)
        # suprathreshold recruitment — elevated sources couple
        # superlinearly (volume transmission engages past the
        # synaptic envelope); SUPRATHRESHOLD_COUPLING_GAIN = 2.0
    if j_baseline > 0.01:
        level_gate_j = eff_j^2 / (j_baseline^2 + eff_j^2)
    else:
        level_gate_j = 1.0    (Hill, n=2, EC50 = j_baseline;
                              ungated chemicals bypass the gate)
    coupling_gain_j = bounded(1 + 0.3 * tanh(self_dev * raw_dev_j),
                              0.7, 1.3)
        # self_dev = eff_i - baseline_i (effective level);
        # raw_dev_j = eff_j - baseline_j BEFORE the deviation cap
        # and suprathreshold scaling — the gain reads the raw
        # co-deviation, not the gated coupling input
    coupling_val   = matrix[i][j], EXCEPT (i,j) == (DA, SRT) which
        uses the region-specific override above
    coupling_force = sum_j  coupling_val * deviation_j * level_gate_j * coupling_gain_j
    coupling_force *= coupling_scale  (COUPLING_SCALE = 0.15)

    For j == DA, eff_j is the SUBTYPE-WEIGHTED effective level
    (see SPECIAL DYNAMICS), not the plain effective level.

Vesicular pool:
    On impulse: pool -= delivered * 0.3, where delivered =
        magnitude * pool_factor (depletion is charged on what the
        pool could actually release, not the requested dose —
        VESICULAR_DEPLETION = 0.3)
    Per tick:   pool += (1 - pool) * 0.001 * dt_scale  (synthesis)
                pool += level * 0.0005 * dt_scale  (reuptake)

Tonic/phasic:
    phasic *= exp(-dt / 1.5s)  (PHASIC_DECAY_TAU_SECS = 1.5 — FSCV
        phasic transients decay with τ ≈ 1.4–1.7 s, Courtney &
        Ford 2014; halves in ~1 s)
    tonic += (level - tonic) * 0.002 * dt_scale  (slow, ~50 sec)

Receptor adaptation (rates relative to chem_adapt_rate =
    adaptation_rate * receptor_adaptation_multiplier, ordered
    fastest→slowest matching the biological cascade):
    desensitization: 5.0× rate (fastest — phosphorylation/arrestin
        uncoupling, minutes), floor 0.2
    internalization: 1.0× rate (intermediate — endocytosis,
        tens of minutes), floor 0.45
    sensitivity:     downreg 0.2× / upreg 0.06× rate (slowest —
        density/expression, hours–days), floor 0.5
    All three have sleep resensitization + receptor turnover
    (RECEPTOR_TURNOVER_RATE, ordered desens 5× → intern 1× →
    sens 0.2×).

Baseline adaptation:
    baseline += (level - baseline) * rate + (genetic - baseline) * rate
    (rate = baseline_adaptation_rate * dt_scale)


════════════════════════════════════════════════════════════════════════
CIRCADIAN MODULATION
════════════════════════════════════════════════════════════════════════

    modifier = 1.0 + 0.15 * sin(2π * (phase - 0.25))

Daytime elevation: slightly higher during the day, peaking around
noon (phase 0.5).


════════════════════════════════════════════════════════════════════════
BRAIN WAVE COUPLING
════════════════════════════════════════════════════════════════════════

Tonic dopamine has no direct -> band coupling. The one real
dopaminergic oscillator term is phasic: Inner_World/Python/brain_waves.py
reads summary.dopamine_phasic (not the tonic level) as a broadband
gamma gain (_PHASIC_DA_GAMMA_GAIN = 0.5, elevating gamma for
minutes after a reward signal). There is no dopamine -> theta
term and no dopamine+ACh -> gamma interaction term.


════════════════════════════════════════════════════════════════════════
ROLE IN EMERGENT PHASES
════════════════════════════════════════════════════════════════════════

Arousal equation:
    arousal_promoters = NE*0.20 + HIST*0.15 + DA*0.15 + ACh*0.15
                       + OX*0.20 + EPI*0.10
    (dopamine weight = 0.15 — reward-driven alertness)

Valence equation:
    valence = DA*0.25 + SRT*0.25 + OXY*0.10 + END*0.15 + NE*0.10
            - cort_stress*0.35 - glu_excess*0.15 + DA*SRT*0.10
    (dopamine weight = 0.25 — reward/wanting)
    (DA × SRT synergy = 0.10 — balanced mood when both high)
    (cort_stress = cortisol expressed as a fraction of its reachable
    envelope, (cort - 0.02) / (0.08 - 0.02) normalized to [0, 1] —
    the raw level peaks near 0.08 and could never move valence on
    the [0, 1] scale the coefficient was written for)

Flow phase:
    DA > 0.40 (enter) / 0.352 (stay) + ACh > 0.44 + NE > 0.40
    + CORT < 0.06 (STRESS_CORTISOL_GATE — flow excludes stress)


════════════════════════════════════════════════════════════════════════
APPLICATION IN GENESIS
════════════════════════════════════════════════════════════════════════

Impulse magnitude: no fixed limit

Python modules that send dopamine impulses:
    - limbic_system/emotional_regulator.py: reward, motivation, novelty,
      engagement, pleasure, joy, social warmth
    - basal_ganglia/td.py + consumers (autonomous.py, prefrontal.py,
      memory_store.py): reward prediction error via get_dopamine_signal()
    - vision.py: recognition/salience reward
    - parietal_lobe/agency.py, cerebellum/predictive.py,
      frontal_lobe/autonomous.py, sleep/wake_cycle.py: domain events

Python modules that read dopamine:
    - limbic_system/emotion.py: maps to EmotionalState (valence, arousal)
    - limbic_system/emotional_regulator.py: homeostatic regulation
    - insula/damasio.py: proto-self state
    - Inner_World/Python/memory/memory.py: encoding weight, capture gate
    - Inner_World/Python/brain_waves.py: phasic DA -> gamma gain

Typical impulse scenarios:
    - Recognition reward: +0.02..0.04 (vision.py)
    - Reward prediction error: proportional to RPE (basal_ganglia/td.py)
    - Social warmth: +warmth * 0.7 (emotional_regulator)
    - Curiosity/novelty: +novelty (emotional_regulator)
    - Pleasure: +pleasure (emotional_regulator)
"""

from __future__ import annotations

from dataclasses import dataclass

from Self_World.Python.genesis_client.protocol import CHEM_DOPAMINE

__all__ = ["CHEM_DOPAMINE", "Dopamine"]


@dataclass(frozen=True, slots=True)
class Dopamine:
    """Dopamine — reward prediction error and motivation.

    Level is fractional receptor occupancy on the
    physiological band ≈0.0009–0.64 — never a normalized 0–1
    fraction.

    All values synchronized with Self_World/Rust/neurochemical/dopamine.rs
    (this chemical's math — occupancy, concentration, physiological
    bounds) and Self_World/Rust/state/neurochemical.rs (the shared
    dynamics).
    """

    index: int = CHEM_DOPAMINE
    name: str = "dopamine"
    baseline: float = 0.35
    receptor_adaptation_multiplier: float = 1.2
    receptor_subtypes: tuple[str, str] = ("D1", "D2")
    receptor_subtype_balance: tuple[float, float] = (0.50, 0.50)
    origin: tuple[str, ...] = ("VTA", "SNc")
    projections: tuple[str, ...] = (
        "nucleus accumbens",
        "prefrontal cortex",
        "dorsal striatum",
    )
    receptors: tuple[str, ...] = ("D1", "D2", "D3", "D4", "D5")
    circadian_modifier: str = "1.0 + 0.15 * sin(2π * (phase - 0.25))"
    role: str = "reward prediction error, motivation, motor control"
