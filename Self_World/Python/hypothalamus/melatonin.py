"""Melatonin — circadian-driven sleep hormone; pineal secretion.

════════════════════════════════════════════════════════════════════════
BIOLOGY
════════════════════════════════════════════════════════════════════════

Origin:
    Pineal gland — secretes melatonin during the biological night
    under SCN (suprachiasmatic nucleus) control.

Projections:
    Bloodstream (hormonal). Acts on MT1 and MT2 receptors
    throughout the brain.

Receptors:
    MT1 — Gi-coupled, high density in SCN. Promotes sleep onset.
    MT2 — Gi-coupled, circadian phase shifting.

No subtype differentiation modeled (default_receptor_subtypes = [1.0, 1.0]).


════════════════════════════════════════════════════════════════════════
DEFAULT BASELINE
════════════════════════════════════════════════════════════════════════

    baseline = 0.10

Circadian-driven. Melatonin is low during the day and high during
the biological night. The baseline reflects the daytime resting
level; the circadian oscillator drives the level up at night.


════════════════════════════════════════════════════════════════════════
RECEPTOR ADAPTATION MULTIPLIER
════════════════════════════════════════════════════════════════════════

    multiplier = 0.4

Melatonin receptors adapt slowly — MT1/MT2 are hormone-mediated
receptors with slow turnover.


════════════════════════════════════════════════════════════════════════
COUPLING: HOW OTHERS AFFECT MELATONIN (matrix row 17)
════════════════════════════════════════════════════════════════════════

Index order: DA, SRT, NE, ACh, GABA, GLU, CORT, OXY, END,
HIST, ADN, BDNF, ECB, VP, CRH, OX, EPI, MEL

    coupling_matrix[17][j] — how source j influences melatonin.
    Deviation-gated: only sources ABOVE baseline couple (negative
    deviations clamp at -AUTORECEPTOR_THRESHOLD); suprathreshold
    gain 2.0; Hill level gate (n=2, EC50=baseline); state-dependent
    gain clamp [0.7, 1.3]; scaled by COUPLING_SCALE = 0.15.
    Weights are literature tiers: ±0.05 weak, ±0.10 moderate,
    ±0.15 strong, ±0.20 dominant, ±0.30 axis-defining.

    DA   -> MEL : +0.00  (no documented direct coupling.)
    SRT  -> MEL : +0.00  (no documented direct coupling.)
    NE   -> MEL : +0.00  (no documented direct coupling.)
    ACh  -> MEL : +0.00  (no documented direct coupling.)
    GABA -> MEL : -0.10  (functional GABA-A receptors on pinealocytes inhibit
                          melatonin synthesis.)
    GLU  -> MEL : +0.00  (no documented direct coupling.)
    CORT -> MEL : -0.10  (glucocorticoids suppress melatonin —
                          stress→insomnia.)
    OXY  -> MEL : +0.00  (no documented direct coupling.)
    END  -> MEL : +0.00  (no documented direct coupling.)
    HIST -> MEL : +0.00  (no documented direct coupling.)
    ADN  -> MEL : +0.00  (no documented direct coupling.)
    BDNF -> MEL : +0.00  (no documented direct coupling.)
    ECB  -> MEL : +0.00  (no documented direct coupling.)
    VP   -> MEL : +0.00  (no documented direct coupling.)
    CRH  -> MEL : +0.00  (no documented direct coupling.)
    OX   -> MEL : -0.10  (orexin suppresses melatonin — wake signal.)
    EPI  -> MEL : +0.00  (no documented direct coupling.)
════════════════════════════════════════════════════════════════════════
COUPLING: HOW MELATONIN AFFECTS OTHERS (matrix column 17)
════════════════════════════════════════════════════════════════════════

Index order: DA, SRT, NE, ACh, GABA, GLU, CORT, OXY, END,
HIST, ADN, BDNF, ECB, VP, CRH, OX, EPI, MEL

    coupling_matrix[j][17] — how melatonin influences target j.
    Deviation-gated: only sources ABOVE baseline couple (negative
    deviations clamp at -AUTORECEPTOR_THRESHOLD); suprathreshold
    gain 2.0; Hill level gate (n=2, EC50=baseline); state-dependent
    gain clamp [0.7, 1.3]; scaled by COUPLING_SCALE = 0.15.
    Weights are literature tiers: ±0.05 weak, ±0.10 moderate,
    ±0.15 strong, ±0.20 dominant, ±0.30 axis-defining.

    MEL  -> DA  : -0.10  (melatonin inhibits DA release (striatum, retina,
                          hypothalamus; Zisapel, 2001).)
    MEL  -> SRT : -0.05  (MT1/MT2 in raphe weakly reduce 5-HT turnover —
                          weak/indirect.)
    MEL  -> NE  : -0.10  (melatonin reduces LC firing/NE release.)
    MEL  -> ACh : -0.10  (melatonin inhibits ACh release — consistent with
                          sleep promotion.)
    MEL  -> GABA: +0.10  (melatonin potentiates GABAergic transmission.)
    MEL  -> GLU : -0.10  (melatonin reduces glutamate release/excitability.)
    MEL  -> CORT: -0.10  (mt1 receptors on primate adrenal cortex directly
                          inhibit ACTH-stimulated cortisol (Torres-Farfan et
                          al., JCEM 2003).)
    MEL  -> OXY : +0.00  (no documented direct coupling.)
    MEL  -> END : +0.00  (no documented direct coupling.)
    MEL  -> HIST: -0.10  (melatonin suppresses histaminergic wake drive.)
    MEL  -> ADN : +0.00  (level owned by the dedicated sleep-pressure
                          mechanism (Process-S accumulation + glymphatic
                          clearance); no chemical in the set gates adenosine
                          release directly.)
    MEL  -> BDNF: +0.05  (melatonin restores hippocampal BDNF and reverses
                          sleep-deprivation loss (Zhang et al.; PMC4992538).)
    MEL  -> ECB : +0.00  (no documented direct coupling.)
    MEL  -> VP  : +0.00  (no documented direct coupling.)
    MEL  -> CRH : -0.05  (melatonin suppresses CRH — weak/indirect.)
    MEL  -> OX  : -0.10  (melatonin pushes the sleep-wake switch toward sleep.)
    MEL  -> EPI : -0.05  (melatonin suppresses catecholamine release — weak
                          pineal-sympathetic antagonism.)
════════════════════════════════════════════════════════════════════════
SPECIAL DYNAMICS
════════════════════════════════════════════════════════════════════════

Circadian oscillator drive:
    Melatonin is driven by the circadian oscillator directly, NOT
    by homeostatic regulation. The homeostatic force is SKIPPED for
    melatonin — it would fight the circadian approach, pulling
    melatonin toward its 0.10 baseline even at night when the
    oscillator is driving it toward 0.80.

    The melatonin_factor() gives a smooth [0,1] envelope that is
    high at night and low during the day, with a piecewise
    smoothstep model:
    - Day (0.30-0.70): melatonin is essentially 0.
    - Evening onset (0.70-0.85): melatonin rises from 0 to 1.
    - Biological night (0.85-0.15, wrap): melatonin stays at 1.
    - Morning offset (0.15-0.30): melatonin falls from 1 to 0.

    Pineal secretion is a one-compartment production/clearance pool,
    NOT a chase of the circadian envelope (St Hilaire et al. 2007,
    collapsed to one pool — AANAT is rate-limiting and the pineal
    stores nothing):

        mel_ss = MELATONIN_PEAK_LEVEL * mel_factor
                 * light_suppression * amino_acid_capacity
        level  = mel_ss + (level - mel_ss) * exp(-k * dt)

    where k = MELATONIN_METABOLIC_RATE = 3.9e-4/s (plasma
    half-life ~30 min) — the exact update is stable at any dt.
    light_suppression = 1 / (1 + (lux / 30)^1.5) under light
    (MELATONIN_LIGHT_EC50_LUX = 30 lux, Hill 1.5 — acute ipRGC→SCN
    suppression of AANAT; Zeitzer et al. 2000), and 1.0 in darkness.
    amino_acid_capacity would cap the night signal if the
    tryptophan economy couldn't sustain 5-HT synthesis —
    melatonin's obligate precursor is serotonin (latent gate:
    pools held at fed equilibrium, capacity ≈ 1.0).

    Coupling forces from other chemicals (NE, cortisol, orexin
    inhibition) still apply — they can suppress melatonin even at
    night if arousal is high enough.

No baseline adaptation:
    Melatonin's baseline is not adapted by the general baseline
    adaptation loop — it is driven by the circadian oscillator.


════════════════════════════════════════════════════════════════════════
MATHEMATICAL FORMULAS
════════════════════════════════════════════════════════════════════════

Homeostatic force:
    homeostatic_force = 0.0  (skipped — circadian-driven)

Melatonin secretion (circadian-driven pool):
    mel_factor = piecewise smoothstep based on circadian_phase
    light_suppression = 1 / (1 + (lux / MELATONIN_LIGHT_EC50_LUX)
                              ^ MELATONIN_LIGHT_HILL)   [light only]
    mel_ss = (MELATONIN_SECRETION_RATE * mel_factor
              * light_suppression * aa_capacity)
             / MELATONIN_METABOLIC_RATE
          = MELATONIN_PEAK_LEVEL * mel_factor
            * light_suppression * aa_capacity   (peak ~0.80)
    level = mel_ss + (level - mel_ss) * exp(-MELATONIN_METABOLIC_RATE * dt)
    (k = 3.9e-4/s, plasma half-life ~30 min — exact update)

Melatonin factor (piecewise smoothstep):
    smoothstep(t) = t^2 * (3 - 2t)  for t in [0, 1]

    if phase in [0.70, 0.85):  evening onset
        mel_factor = smoothstep((phase - 0.70) / 0.15)
    elif phase not in [0.15, 0.85):  biological night (wrap)
        mel_factor = 1.0
    elif phase in [0.15, 0.30):  morning offset
        mel_factor = 1.0 - smoothstep((phase - 0.15) / 0.15)
    else:  day
        mel_factor = 0.0

    Example values:
    - Phase 0.0 (midnight): 1.0
    - Phase 0.10 (02:24): 1.0
    - Phase 0.20 (04:48): ~0.74
    - Phase 0.25 (06:00): ~0.26
    - Phase 0.30 (07:12): 0.0
    - Phase 0.70 (16:48): 0.0
    - Phase 0.80 (19:12): ~0.26
    - Phase 0.90 (21:36): ~0.74

Effective level, coupling force, vesicular pool, tonic/phasic,
receptor adaptation: same general formulas as dopamine.py.


════════════════════════════════════════════════════════════════════════
CIRCADIAN MODULATION
════════════════════════════════════════════════════════════════════════

    modifier = 1.0 (no baseline modulation)

Melatonin is driven by the circadian oscillator directly (handled
by melatonin secretion, not baseline modulation). The baseline
stays at 0.10 throughout — the oscillator drives the LEVEL, not
the baseline.


════════════════════════════════════════════════════════════════════════
BRAIN WAVE COUPLING
════════════════════════════════════════════════════════════════════════

    Melatonin -> delta (sleep, circadian night)


════════════════════════════════════════════════════════════════════════
ROLE IN EMERGENT PHASES
════════════════════════════════════════════════════════════════════════

Arousal equation (sleep promoter):
    sleep_promoters = GABA*0.25 + ADN*0.65 + MEL*0.35
    (melatonin weight = 0.35 — hormonal sleep-promoter, MT1/MT2
    receptor activation, supplements the direct GABA/adenosine
    sleep drive, especially at the circadian night)

Sleep-state role:
    The chemistry-side sleep gate that melatonin used to modulate
    (the adenosine/histamine threshold for entering NREM) is retired:
    the sleep-wake network owns the sleep stages. Melatonin's
    circadian influence on sleep now runs through the arousal
    equation above (the MEL*0.35 sleep-promoter weight) and through
    the network's own circadian oscillator, which is light-entrained
    on the same local clock.

Alert phase:
    MEL < 0.30 (enter) / 0.40 + h (stay) required for alertness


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

Python modules that send melatonin impulses:
    - sleep/wake_cycle.py: +0.10 on sleep onset, −0.10 on wake
    - hypothalamus/transduction.py: wave-driven release (delta
      band power, wave_sign = +1)
    - Self_World/Rust/state/neurochemical.rs: pineal secretion model driven by
      the circadian oscillator (phase-locked night window,
      MELATONIN_SECRETION_RATE approach to peak_level 0.80)

Python modules that read melatonin:
    - sleep/wake_cycle.py: circadian wake-rescue — melatonin ≥
      WAKE_RESCUE_MELATONIN (0.30) reads as deep-night drive and
      blocks non-user-initiated forced wake; sleep timing and
      circadian phase reporting
    - limbic_system/emotion.py: maps to EmotionalState (drowsiness,
      sleep)
    - limbic_system/emotional_regulator.py: homeostatic regulation
    - Self_World/Rust/state/neurochemical.rs: alert-phase gate (MEL < 0.30
      enter / 0.40+h stay)
    - Self_World/Rust/daemon/cpufreq.rs: high melatonin → powersave, minimum
      CPU frequency
    - eval/drift.py: circadian-drift check on the melatonin
      baseline

Typical impulse scenarios:
    - Sleep onset: +0.10; wake: −0.10 (sleep/wake_cycle.py)
    - Delta-band dominance: wave-driven, capped at 0.02/beat
      (transduction.py)
    - Circadian night window: pineal secretion approach in Rust
"""

from __future__ import annotations

from dataclasses import dataclass

from Self_World.Python.genesis_client.protocol import CHEM_MELATONIN

__all__ = ["CHEM_MELATONIN", "Melatonin"]


@dataclass(frozen=True, slots=True)
class Melatonin:
    """Melatonin — circadian-driven sleep hormone; pineal secretion.

    Level is fractional receptor occupancy on the
    physiological band ≈0.06–0.80 — day occupies the floor, night
    the ceiling — never a normalized 0–1 fraction.

    All values synchronized with Self_World/Rust/neurochemical/melatonin.rs
    (this chemical's math — occupancy, concentration, physiological
    bounds) and Self_World/Rust/state/neurochemical.rs (the shared
    dynamics).
    """

    index: int = CHEM_MELATONIN
    name: str = "melatonin"
    baseline: float = 0.10
    receptor_adaptation_multiplier: float = 0.4
    receptor_subtypes: tuple[str, str] = ("MT1", "MT2")
    receptor_subtype_balance: tuple[float, float] = (0.5, 0.5)
    max_impulse: float = 0.1
    origin: tuple[str, ...] = ("pineal gland",)
    projections: tuple[str, ...] = ("bloodstream", "SCN")
    receptors: tuple[str, ...] = ("MT1", "MT2")
    brain_waves: tuple[str, ...] = ("delta",)
    wave_sign: float = 1.0
    circadian_modifier: str = "1.0 (driven by oscillator, not baseline modulation)"
    role: str = "circadian sleep hormone, MT1/MT2 activation, sleep onset"
    peak_level: float = 0.80
    metabolic_decay_rate: float = 0.00039
