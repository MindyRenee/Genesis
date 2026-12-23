//! Neurochemical system — Genesis's affective engine.
//!
//! ## Modeling note
//!
//! This module is an **affective control substrate** — a compact
//! 18-dimensional state space for control — not a concentration or
//! pharmacokinetic model. The scalar-per-chemical abstraction is a
//! computational analogue of neuromodulation, not a literal model of
//! brain chemistry. It ignores compartments (synaptic cleft vs
//! extrasynaptic vs plasma), receptor subtypes (except for the
//! D1/D2 weighting applied to dopamine), cell-type specificity, and
//! regional anatomy (a single "serotonin" scalar elides the dorsal
//! vs median raphe projection differences). The coupling matrix and
//! Hill-function gating are control-theoretic abstractions inspired
//! by pharmacological dose-response curves, not a simulation of
//! receptor-level kinetics. The "pharmacological reality" language
//! used below refers to structural inspiration, not quantitative
//! pharmacological accuracy.
//!
//! # What makes this novel
//!
//! Most computational affect models use independent dimensions
//! (valence/arousal) or simple rule-based emotion systems. This module
//! implements something structurally different:
//!
//! ## Coupled dynamics
//!
//! The 18 neurochemicals are not independent. A 18×18 coupling matrix
//! defines how each chemical modulates the others' rates of change.
//! Dopamine inhibits serotonin. Cortisol suppresses BDNF. GABA inhibits
//! glutamate. Endorphins disinhibit dopamine. Orexin excites histamine.
//! The system has emergent behaviour that cannot be predicted from
//! any single chemical in isolation.
//!
//! ## Receptor adaptation
//!
//! Each chemical has a `receptor_sensitivity` field. The *effective*
//! level — what consumers actually see — is `level × receptor_sensitivity`,
//! not the raw concentration. Sustained high dopamine causes
//! downregulation (tolerance). Sustained low serotonin causes
//! upregulation (sensitization). This mirrors how real pharmacology
//! works. Receptor-level dynamics are well established in computational
//! psychiatry and biophysical modelling; we are not aware of another AI
//! *control architecture* that integrates receptor adaptation into a
//! closed-loop neuromodulatory substrate coupled to physical hardware
//! in this form, but the individual mechanisms are not novel to
//! neuroscience.
//!
//! ## Metaplasticity
//!
//! The coupling matrix itself is plastic. It lives in the mmap'd struct
//! and can be modified by the dynamics engine over time. The brain
//! doesn't just learn by changing weights — it learns by changing HOW
//! it learns.
//!
//! ## BDNF-gated plasticity
//!
//! The system's ability to form new memories is gated by BDNF, which is
//! suppressed by chronic cortisol. This captures, structurally, why
//! chronic stress impairs learning — and why recovery (rising BDNF via
//! serotonin, exercise analogues) restores it.
//!
//! ## Emergent phase transitions
//!
//! Mental states (flow, stress, drowsy, sleeping) emerge from the
//! coupled dynamics rather than being manually switched. You don't set
//! "flow mode" — flow emerges when dopamine, ACh, and NE are high while
//! cortisol is low.

use super::zones::MentalPhase;

/// Number of tracked neurochemicals.
///
/// v2 had 12. v3 adds endocannabinoids, vasopressin, and CRH
/// (corticotropin-releasing hormone) for a total of 15. v3.1 adds
/// orexin (hypocretin, arousal promotion) and epinephrine (adrenaline,
/// fast stress response) for a total of 17. v3.2 adds melatonin
/// (circadian hormone, sleep promotion) for a total of 18.
pub const NEUROCHEMICAL_COUNT: usize = 18;

/// Simple deterministic hash for the stochastic noise process.
///
/// Produces a pseudo-random u32 from a (seed, index) pair. This is
/// NOT cryptographically secure — it's a fast hash for generating
/// Ornstein-Uhlenbeck fluctuations. Uses splitmix64 mixing.
#[inline]
fn neuro_noise_hash(seed: u64, index: u64) -> u32 {
    let mut z = seed.wrapping_add(index.wrapping_mul(0x9E3779B97F4A7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^= z >> 31;
    (z & 0xFFFFFFFF) as u32
}

/// Time step for the dynamics integration (seconds).
///
/// 0.1 = 100 ms integration step (10 Hz); the outer tick calls it
/// twice per 200 ms beat. The rate parameters
/// (`homeostatic_rate`, `adaptation_rate`, etc.) are tuned for this
/// specific time step. Changing DT without re-tuning those rates
/// will change the system's dynamics.
pub const DT: f32 = 0.1;

/// Global scaling factor for coupling forces. The coupling matrix
/// values represent the theoretical strength of each interaction,
/// but applying them at full strength creates runaway positive
/// feedback loops. This scale factor brings the coupling forces
/// into balance with the homeostatic restoring forces, ensuring
/// the system remains stable while still exhibiting coupled dynamics.
pub const COUPLING_SCALE: f32 = 0.15;

/// Suprathreshold recruitment gain for coupling drive.
///
/// The coupling force from chemical j is driven by j's deviation
/// from baseline. Linear-in-deviation coupling under-measures
/// suprathreshold events: a strong release (impulse, stress
/// surge, arousal burst) recruits extrasynaptic and
/// volume-transmission receptors only once the synaptic envelope
/// overflows, so the downstream influence of an *elevated*
/// source is superlinear in its deviation (Hill-type
/// cooperativity; Fuxe et al., 2010 on volume transmission).
///
/// Implementation: positive deviations are driven as
/// `dev·(1 + GAIN·dev)` — at the resting wander (~±0.03) the
/// multiplier is ~1.06, so near-baseline dynamics, the resting
/// linearized spectrum, and the depletion death-spiral
/// protections are essentially untouched; at an assay-scale
/// deviation (0.30) it is ~1.6. Negative (depletion)
/// deviations stay linear — they are already bounded by the
/// -AUTORECEPTOR_THRESHOLD cap, and suppressed signaling does
/// not super-recruit.
///
/// Calibration: sized so a suprathreshold probe moves a weakly
/// coupled responder across the assay's 0.02 measurement floor
/// (the B1 effective-connectivity measurement in
/// notebooks/consciousness_correlates.ipynb). The causal assay
/// showed linear drive produced mean 0.61 significant
/// responders; with the diffuse tier at 0.10 and this gain,
/// first-hop propagation roughly doubles.
pub const SUPRATHRESHOLD_COUPLING_GAIN: f32 = 2.0;

/// Gain applied to the consolidation net drive before its sigmoid.
///
/// This is deliberately *not* the arousal gain: consolidation has its
/// own net drive and its own thresholds, and sharing a gain between
/// them would couple two unrelated decisions.
pub const WC_GAIN: f32 = 2.0;

/// Gain applied to the arousal net drive before the sigmoid.
///
/// Sized so the readout spans a usable range across the net drives
/// Genesis actually reaches. With a gain of 2.0 the low end was badly
/// compressed: genuine drowsiness (suppressed arousal systems, high
/// adenosine, night — a net drive near -0.40) settled at 0.31, which
/// sits right on the 0.30 Drowsy threshold, where the old runaway
/// form had produced 0.075. A gain of 3.0 puts a well-rested idle
/// state near 0.63 and a genuinely drowsy state near 0.19, so both
/// the Drowsy threshold and the resting baseline sit inside the
/// responsive part of the curve rather than on its shoulders.
pub const AROUSAL_GAIN: f32 = 3.0;

/// Bound on the arousal self-excitation term, in net-drive units.
///
/// The self-excitation used to be linear and unbounded:
/// `(arousal - 0.5) * 2.05`. That is the textbook bistability
/// condition — the local loop gain at `arousal = 0.5` is
/// `WC_GAIN * 2.05 = 4.1`, and because the sigmoid contributes at
/// most 0.5 of slope there, the total clears 1.0 by a 2.5% margin.
///
/// That margin is far too thin, and it made the readout a switch
/// rather than a level. Solving the fixed-point equation showed the
/// old form admitted *no* moderate wake state at all: for any
/// `net_drive > 0` the attractor was ~0.85-0.90, for any
/// `net_drive < 0` it was ~0.10-0.32, and the transition between
/// them happened across a `net_drive` span of about 0.02. Genesis
/// therefore locked near 0.9 while idle (measured: 0.900 within 100
/// s, still 0.884 after four hours) and reported her resting state
/// as "excited". Sustained arousal then drove the chronic-stress
/// drain that pulled dopamine/serotonin/GABA progressively away from
/// their genetic baselines.
///
/// The fix is to bound the term so it damps excursions instead of
/// amplifying them:
///
/// ```text
/// se(a) = WC_SELF_EXCITATION * tanh(WC_SELF_EXCITATION_SLOPE * (a - 0.5))
/// ```
///
/// `tanh` caps the contribution at +/- `WC_SELF_EXCITATION`, so no
/// amount of self-excitation can drive arousal into the sigmoid
/// ceiling. Arousal becomes a graded function of chemistry: over a
/// realistic `net_drive` range of -0.40..+0.14 it now spans roughly
/// 0.19..0.63 instead of collapsing to 0.08 or 0.90.
///
/// The cost is that the Wilson-Cowan term no longer supplies
/// hysteresis, and that is deliberate. Gradedness and bistability are
/// mutually exclusive in a sigmoid form — meeting the bistability
/// condition requires the loop gain above ~4, which is exactly what
/// saturates the readout. Sleep-wake switching does not depend on
/// this term: it is carried by the `MentalPhase` thresholds and by
/// the sleep-wake network's stage hysteresis — a much stronger and
/// better-placed source (the network's flip-flop decides the stage
/// and the chemistry follows, rather than an arousal clamp forcing it).
pub const WC_SELF_EXCITATION: f32 = 0.15;

/// How sharply the bounded self-excitation engages around mid-arousal.
/// With `WC_SELF_EXCITATION = 0.15` the local slope contribution is
/// `AROUSAL_GAIN * WC_SELF_EXCITATION * WC_SELF_EXCITATION_SLOPE = 0.9`,
/// i.e. deliberately below the 1.0 needed for bistability so the
/// response stays monotone and graded.
pub const WC_SELF_EXCITATION_SLOPE: f32 = 2.0;

/// Acetylcholinesterase degradation rate for acetylcholine (ACh).
///
/// ACh is rapidly broken down in the synaptic cleft by
/// acetylcholinesterase (AChE), one of the fastest enzymes in the
/// body (turnover ~25,000 molecules/sec). This happens on a
/// millisecond timescale — far faster than the homeostatic restoring
/// force, which operates on a seconds-to-minutes timescale.
///
/// The degradation applies only to the EXCESS above the homeostatic
/// baseline (not the absolute level). This preserves the biological
/// intent — high ACh bursts decay rapidly — while allowing the
/// homeostatic force to maintain ACh near baseline at rest. See the
/// application site in `tick_with_params` for the full rationale.
///
/// Value 0.03 per 100 ms integration step (0.3/sec): an excess of
/// 0.10 above baseline decays by 3% per step, reaching baseline in
/// ~3.5 steps (~0.35 seconds) without homeostatic help. This is compressed from
/// the biological millisecond timescale but preserves the key
/// property: ACh is the fastest-degrading neurotransmitter in the
/// model.
pub const ACH_DEGRADATION_RATE: f32 = 0.03;

/// Cortisol metabolic clearance rate (hepatic 11β-HSD degradation).
///
/// Cortisol is cleared from the bloodstream by the liver via
/// 11β-hydroxysteroid dehydrogenase enzymes. In biology, cortisol
/// has a half-life of ~60–90 minutes with first-order kinetics
/// (Basic & Clinical Pharmacology, 13th Ed.).
///
/// The clearance here is nonlinear and phenomenological — proportional
/// to the excess above baseline, applied in the exact exponential form
/// `level *= exp(-rate * excess * dt / DT)`:
///
/// ```text
/// effective_rate = CORTISOL_CLEARANCE_RATE * max(0, level - baseline) / DT
/// ```
///
/// At 0.08 per tick-scale the effective decay is fast when cortisol is
/// elevated but vanishes at baseline. This captures the upregulation of
/// 11β-HSD2 under sustained high cortisol and holds the equilibrium at
/// the measured reachable envelope (~0.06 under sustained drive, well
/// below the 0.80 hard clamp), without the level ever pinning at the
/// clamp. The linear metabolic term ([`CORTISOL_METABOLIC_RATE`])
/// dominates near baseline, where this term vanishes, and sets the
/// biologically measured low-level tail.
///
/// (Tomlinson et al., 2004; Hellhammer et al., 2009; Nature Communications 2024 on 11β-HSD)
pub const CORTISOL_CLEARANCE_RATE: f32 = 0.08;

/// First-order metabolic leak for cortisol, per second.
///
/// Cortisol's measured plasma half-life is ~66 min at normal hormone
/// levels, 57–64 min directly measured and up to ~120 min under large
/// loads (Bancos, Endocr Connect 2017; Keenan et al. 2004; PMC9815201).
/// ln(2) / 3960 s ≈ 1.75e-4/s. This term is the dominant decay only near
/// baseline, where the nonlinear clearance vanishes; it makes the
/// post-stress tail persist on the measured hour-scale instead of the
/// ~2.3 min the shared stress-hormone leak used to give.
pub const CORTISOL_METABOLIC_RATE: f32 = 1.75e-4;

/// First-order metabolic leak for CRH, per second.
///
/// This variable stands for the hypothalamic CRH drive on the
/// pituitary, not peripheral plasma CRH — measured plasma CRH turns
/// over far more slowly (human CRH t½ ~30–45 min; Keinan et al. 1988,
/// Linton et al. 1987). Within the hypothalamo-hypophyseal portal
/// axis the peptide acts on a seconds-to-minutes timescale, so 0.005/s
/// (~2.3 min half-life) lets a stress signal clear once its cause is
/// gone.
pub const CRH_METABOLIC_RATE: f32 = 0.005;

// ─── Circulating endocrine pools ─────────────────────────────
//
// Epinephrine, oxytocin, β-endorphin, and vasopressin circulate in
// plasma and CSF on minute-scale turnover — not the synaptic
// timescale the generic neural spring encodes (~seconds). Each is
// modeled as a first-order secretion/clearance pool,
//
//     dL/dt = k·(L_basal − L) + release drives + coupling modulators
//
// which is the exact reduced form of a pool with secretion rate S and
// first-order clearance k (equilibrium L_basal = S/k). The neural
// spring is skipped for them: it would restore a released bolus in
// ~seconds, ~100× faster than their measured plasma half-lives, so
// endocrine signals would carry no memory. Coupling inputs and
// impulses still act — they are the release modulators — attenuated
// onto the slow pool by HORMONE_COUPLING_GAIN so a persistent neural
// push settles at a bounded deviation rather than pinning the clamp.

/// Epinephrine plasma clearance, per second.
///
/// IV epinephrine disappears from plasma with an effective half-life
/// under 5 min (FDA label); directly measured during cardiac-arrest
/// infusion it is 2.6 min, 95% CI 1.9–4.4 (Resuscitation 2023 pilot
/// PK study). Clearance is hepatic COMT plus MAO deamination with
/// renal and skeletal-muscle extraction (liver ~32%, kidney ~25%,
/// muscle ~20%). ln(2)/150 s ≈ 4.6e-3/s — fast for a hormone, so
/// adrenaline elevations outlast their cause by only a few minutes.
pub const EPINEPHRINE_METABOLIC_RATE: f32 = 4.6e-3;

/// Oxytocin plasma clearance, per second.
///
/// Circulating oxytocin turns over with a half-life of 5–15 min
/// (Endotext, "The Neurohypophysis"); the central pool this variable
/// stands for persists longer than plasma. The mid-range of the
/// plasma figure is used: ln(2)/600 s ≈ 1.2e-3/s.
pub const OXYTOCIN_METABOLIC_RATE: f32 = 1.2e-3;

/// β-endorphin plasma clearance, per second.
///
/// After an IV bolus in humans, β-endorphin disappears triple-
/// exponentially — components at 4.1, 13.1, and 46.2 min (Reid et al.
/// 1981; Foley et al. 1979 report a ~37 min terminal figure). The
/// functional pool therefore spans minutes-to-tens-of-minutes
/// turnover: ln(2)/1200 s ≈ 5.8e-4/s places the modeled half-life
/// (20 min) between the mid-range and terminal components.
pub const ENDORPHIN_METABOLIC_RATE: f32 = 5.8e-4;

/// Vasopressin plasma clearance, per second.
///
/// AVP circulates unbound and is degraded by hepatic and renal
/// vasopressinases with a half-life of 10–35 min (synthetic
/// argipressin ~24 min; Endotext gives 5–15 min for AVP and OT).
/// ln(2)/900 s ≈ 7.7e-4/s.
pub const VASOPRESSIN_METABOLIC_RATE: f32 = 7.7e-4;

/// Melatonin plasma clearance, per second.
///
/// Endogenous melatonin clears hepatically (CYP1A2 6-hydroxylation →
/// urinary 6-sulfatoxymelatonin) with a measured half-life of ~24–54
/// min: 23.7 min median (range 15–60) in the two-compartment
/// synthesis/clearance fit of Brown et al. (Am J Physiol 1997), ~39
/// min on IV pharmacokinetics (Andersen et al., BMC Pharmacol Toxicol
/// 2016). ln(2)/1800 s ≈ 3.9e-4/s — roughly 1300× slower than the
/// previous 0.5 s⁻¹ approach rate, which made the hormone chase the
/// circadian envelope with a ~2 s time constant, compressing the real
/// DLMO-to-peak rise and morning washout into seconds.
pub const MELATONIN_METABOLIC_RATE: f32 = 3.9e-4;

/// Peak pineal melatonin secretion rate, per second.
///
/// AANAT is the rate-limiting step and the pineal stores nothing, so
/// the SCN-gated drive acts as a production term on the plasma pool
/// (the two-compartment model of St Hilaire et al. 2007, collapsed to
/// one pool). Calibrated so the unsuppressed nocturnal steady state
/// reaches the model's 0.80 peak: R = 0.80 · k_clear.
pub const MELATONIN_SECRETION_RATE: f32 = 0.80 * MELATONIN_METABOLIC_RATE;

/// Retinal illuminance for half-maximal acute melatonin suppression
/// (lux).
///
/// Light suppresses pineal AANAT within minutes via the
/// ipRGC → SCN → sympathetic outflow path — acute suppression of the
/// secretion drive itself, distinct from the slower phase-shift
/// (entrainment) channel the sleep-wake network already owns.
/// Ordinary room light suppresses substantially: Zeitzer et al.
/// (2000) fit a logistic dose–response over ~10–10,000 lux whose
/// inflection — half-maximal suppression — lies at ~120 lux, with
/// suppression saturating near ~200 lux at hour-scale exposures.
pub const MELATONIN_LIGHT_EC50_LUX: f32 = 120.0;

/// Hill slope of the light-suppression dose response.
pub const MELATONIN_LIGHT_HILL: f32 = 1.5;

/// β-endorphin co-release rate with ACTH, per second.
///
/// β-endorphin is cleaved from proopiomelanocortin (POMC) in anterior
/// pituitary corticotrophs and released concomitantly with ACTH in
/// equimolar amounts under every secretagogue tested — acute stress,
/// CRH, dexamethasone withdrawal (Guillemin et al., Science 1977;
/// Allen & Herbert, PNAS 1978). The pituitary's ACTH level is
/// therefore the release drive. 1e-3·acth against the 5.8e-4
/// clearance gives a stress deviation of ~0.2–0.5 above baseline at
/// ACTH ~0.3–0.5 — a few-fold rise, matching the preferential
/// β-endorphin release measured under acute stress (Young et al.,
/// J Clin Endocrinol Metab 1993).
pub const ENDORPHIN_POMC_DRIVE: f32 = 1.0e-3;

/// Parvocellular CRH co-secretion drive for vasopressin, per second.
///
/// Parvocellular PVN neurons projecting to the median eminence
/// co-release AVP with CRH into the hypophyseal portal blood during
/// stress (Endotext; Antoni 1993). 5e-4·crh against the 7.7e-4
/// clearance gives a stress deviation of ~0.3 at CRH ~0.5.
pub const VASOPRESSIN_CRH_DRIVE: f32 = 5.0e-4;

/// Coupling-force gain onto the endocrine pools.
///
/// The coupling matrix encodes neural release modulators (e.g.
/// preganglionic ACh → adrenal medulla for epinephrine, cortisol →
/// PNMT induction). Scaled small because the slow pools integrate
/// persistent pushes against minute-scale clearance — unscaled,
/// ordinary coupling deviations would saturate them at the clamp.
pub const HORMONE_COUPLING_GAIN: f32 = 0.06;

/// V1b potentiation of CRH-evoked ACTH release.
///
/// Vasopressin alone is a weak ACTH secretagogue but synergizes
/// strongly with CRH at corticotroph V1b (V3) receptors; V1b−/− mice
/// lose the AVP-driven ACTH rise entirely (Tanoue et al., JCI 2002;
/// Endotext). Modeled multiplicatively on pituitary CRH sensitivity:
/// `1 + k·(AVP excess above baseline)`, bounded.
pub const VASOPRESSIN_ACTH_POTENTIATION: f32 = 1.0;

/// Oxytocin attenuation of HPA reactivity.
///
/// Central oxytocin inhibits HPA-axis reactivity — the endocrine arm
/// of social buffering: intranasal oxytocin plus social support gave
/// the lowest cortisol response to the Trier stress test (Heinrichs
/// et al., Biol Psychiatry 2003); brain oxytocin inhibits HPA
/// reactivity in rats (Neumann et al., J Neuroendocrinol 2000).
/// Modeled as `1 − k·(OT excess)`, bounded so the axis is attenuated,
/// never abolished.
pub const OXYTOCIN_HPA_ATTENUATION: f32 = 0.5;

/// EAAT uptake of excess ambient glutamate (per-tick convention, as
/// ACH_DEGRADATION_RATE).
///
/// Astrocytic EAAT1/2 transport clears >90% of released glutamate
/// from the extracellular space (Danbolt 2001), keeping ambient
/// concentrations tightly clamped (~25 nM–1 µM). Applied to the
/// excess above baseline only: the homeostatic pull already encodes
/// the glutamate–glutamine cycle's resynthesis at rest, so degrading
/// the absolute level would double-count clearance (same argument as
/// the AChE term).
pub const GLUTAMATE_EAAT_RATE: f32 = 0.02;

/// Glutamate consumed as the GABA precursor, per second.
///
/// GABA is synthesized stoichiometrically from glutamate by glutamic
/// acid decarboxylase — GAD67 constitutively (~90% of basal
/// synthesis), GAD65 activity-dependently at terminals (Nature
/// Struct Mol Biol; Soghomonian & Martin 1998). A GABA pool driven
/// above baseline (VLPO in NREM, inhibitory impulses) therefore
/// draws ambient glutamate down. The rate is small in absolute
/// terms — GABA synthesis consumes a minor fraction of the large
/// ambient glutamate pool — but visible against the spring: a
/// sustained GABA elevation of ~0.3 (VLPO in NREM) settles
/// glutamate a few hundredths below baseline, matching the lowered
/// extracellular glutamate measured in NREM.
pub const GLUTAMATE_GAD_RATE: f32 = 0.10;

/// Measured plasma clearance for the circulating endocrine chemicals,
/// or `None` for everything else (neural transmitters keep the generic
/// spring; adenosine, cortisol, CRH, melatonin, and the network-driven
/// monoamines have their own mechanisms).
const fn circulating_hormone_clearance(idx: usize) -> Option<f32> {
    if idx == NeurochemicalId::Epinephrine as usize {
        Some(EPINEPHRINE_METABOLIC_RATE)
    } else if idx == NeurochemicalId::Oxytocin as usize {
        Some(OXYTOCIN_METABOLIC_RATE)
    } else if idx == NeurochemicalId::Endorphin as usize {
        Some(ENDORPHIN_METABOLIC_RATE)
    } else if idx == NeurochemicalId::Vasopressin as usize {
        Some(VASOPRESSIN_METABOLIC_RATE)
    } else if idx == NeurochemicalId::Cortisol as usize {
        // Cortisol is a circulating steroid — it belongs to this
        // pool, not to the neural velocity update. The velocity
        // system's homeostatic force pulled its level toward a
        // baseline of literal 0.0, which crushed the basal HPA
        // secretion to ~1e-5: an absent hormone, not a resting one.
        // In this pool its level integrates ACTH drive, impulses,
        // and the measured first-order clearance — so basal tone
        // survives. The nonlinear CORTISOL_CLEARANCE_RATE term
        // remains applied in the HPA section.
        Some(CORTISOL_METABOLIC_RATE)
    } else {
        None
    }
}

/// Cortisol level at which the stress phase engages.
///
/// Placed from the substrate's measured reachable envelope, not from a
/// scale it does not produce. Peak cortisol over two hours under
/// sustained CRH drive is 0.084, resting is 0.020. The gate sits at
/// 0.060: three times resting, so ordinary variation cannot trigger
/// it, and 71% of the measured maximum, so a genuine drive can.
pub const STRESS_CORTISOL_GATE: f32 = 0.06;

/// Cortisol's measured resting level — the floor the effective level
/// relaxes to with no stressor.
pub const CORTISOL_RESTING_LEVEL: f32 = 0.02;

/// Cortisol's measured reachable peak under sustained HPA drive.
///
/// The production/clearance equilibrium sits far below the 0.80 hard
/// clamp, so effects that were written for a full [0, 1] cortisol
/// scale (valence drag, plasticity suppression) must be expressed
/// against this envelope or they are inert: against the raw level,
/// `cort * 0.35` can move valence by at most ~0.03 and `cort * 0.5`
/// can suppress plasticity by at most ~4%.
pub const CORTISOL_PEAK_LEVEL: f32 = 0.08;

/// Cortisol's effect strength as a fraction of its physiological
/// range: 0 at the resting floor (basal glucocorticoid tone is not
/// aversive and does not suppress plasticity), 1 at the reachable
/// peak. Basal levels are required for normal function — the aversive
/// and anti-plastic effects belong to *elevated* cortisol, so the
/// excess above rest is what counts.
///
/// `pub(crate)` because `daemon::consolidation::compute_compact_tag`
/// re-derives valence from stored emotional tags and must use the same
/// scaling.
#[inline]
pub(crate) fn cortisol_stress_fraction(cort: f32) -> f32 {
    ((cort - CORTISOL_RESTING_LEVEL) / (CORTISOL_PEAK_LEVEL - CORTISOL_RESTING_LEVEL))
        .clamp(0.0, 1.0)
}

/// Norepinephrine level at which the stress phase engages.
///
/// Measured peaks: resting 0.306, under sustained drive 0.578. The
/// gate at 0.45 is 1.5x resting and 78% of the measured maximum.
pub const STRESS_NOREPI_GATE: f32 = 0.45;

/// Dopamine level at which the flow phase engages.
///
/// Measured effective level rests at 0.314 and reaches 0.699 under
/// strong engagement drive. The previous gate of 0.65 sat at the very
/// top of that range, so Flow was marginal at best. The gate at 0.40
/// sits above resting with margin and well inside the reachable range.
pub const FLOW_DOPAMINE_GATE: f32 = 0.40;

/// Acetylcholine level at which the flow phase engages.
///
/// Measured effective level rests at 0.338 and peaks at 0.5315 under
/// strong engagement drive. The gate at 0.44 sits between them with
/// margin on both sides, and is cleared by moderate drive (measured
/// peak 0.4525).
pub const FLOW_ACETYLCHOLINE_GATE: f32 = 0.44;

/// Norepinephrine level at which the alert phase engages.
///
/// Measured maximum 0.578 under sustained vigilance drive, resting
/// 0.306. The previous gate of 0.55 sat at the very top of the
/// reachable range, so alertness was marginal.
pub const ALERT_NOREPI_GATE: f32 = 0.50;

/// Histamine level at which the alert phase engages.
///
/// Histamine rests at 0.320 and peaks at 0.361 — it moves very little
/// with drive. The previous gate of 0.55 exceeded that maximum
/// entirely, so Alert was unreachable even with NE maximally elevated.
pub const ALERT_HISTAMINE_GATE: f32 = 0.34;

/// Multiplier applied to the Alert gates once the phase is entered.
///
/// Hysteresis, matching the style of the other phase gates: it is
/// easier to stay alert than to become alert, so a transient dip in
/// drive does not flip her back out of the state.
pub const ALERT_STAY_FACTOR: f32 = 0.94;

// REM staging is owned by the sleep-wake network (REM-on firing above
// `sleep_network::REM_THRESHOLD`), not by chemistry gates. The retired
// chemistry-side gates — REM_ACETYLCHOLINE_GATE, REM_STAY_FACTOR and
// REM_NOREPI_GATE — were removed rather than left as dead constants.

/// Adenosine level at which drowsiness begins.
///
/// Sits below the sleep-wake network's deep-pressure band (~0.75,
/// where homeostatic drive dominates) so that Drowsy occupies the
/// band between waking and sleep rather than being swallowed by it.
pub const DROWSY_ADENOSINE_GATE: f32 = 0.50;

/// Hysteresis factor for the drowsiness adenosine gate.
pub const DROWSY_STAY_FACTOR: f32 = 0.8;

/// Arousal level below which the descent into sleep begins.
///
/// The previous value was 0.30, which is *below the reachable range*:
/// measured over a full naturalistic day, wakeful arousal never fell
/// below 0.332, so the conjunct was false on every wakeful tick and
/// Drowsy could never be entered. Only the stay threshold (0.46) was
/// reachable, which is the same chicken-and-egg that made Flow,
/// Alert and Stress unreachable before their gates were moved inside
/// the measured envelope. It went unnoticed because the Drowsy/sleep
/// boundary straddle described at the phase branch was chattering the
/// state in and out every tick, which registered as occupancy in a
/// phase sweep without the state ever actually being entered.
///
/// The gate is placed in the middle of a measured void rather than on
/// the edge of a cluster. Restricting wakeful ticks to the drowsiness
/// adenosine band, the arousal distribution is bimodal: a dense mode
/// around 0.33-0.47 and another around 0.57-0.72, separated by a gap
/// at 0.49-0.55 holding 21 ticks out of 96,607. A gate anywhere near
/// a mode would sit on a fixed point the dynamics rest at and re-create
/// the straddle; 0.52 is the centre of the gap, roughly 0.05 clear of
/// the mass on either side. It admits 24.2% of wakeful ticks, which is
/// a sleep-deprived day's worth of drowsiness rather than a phase that
/// flickers.
///
/// Arousal is the discriminative axis here because the adenosine band
/// alone cannot be: raw adenosine rises monotonically during wake, so
/// the band is occupied 80% of wakeful ticks.
pub const DROWSY_AROUSAL_GATE: f32 = 0.52;

/// Arousal level below which an already-drowsy system stays drowsy.
///
/// Placed in the small gap at 0.55-0.57 rather than at a fixed offset
/// from the enter gate, for the same reason: the occupied bins sit at
/// 0.57-0.72, so a stay threshold inside that mass would release
/// Drowsy exactly when arousal settles onto it. The margin is
/// deliberately smaller than the generic hysteresis margin — a genuine
/// arousal spike should be able to wake her, which is the point of
/// testing arousal at all.
pub const DROWSY_AROUSAL_STAY: f32 = 0.56;

/// Fraction of a delivered impulse that is drawn from the vesicular
/// pool.
///
/// Charged on what was actually delivered, never on the requested
/// dose. See `apply_impulse`: charging the requested dose meant an
/// impulse the pool could not honour still emptied it, which latched
/// the chemical off and inverted its dose-response curve.
pub const VESICULAR_DEPLETION: f32 = 0.3;

/// Basal HPA-axis ACTH drive at the circadian peak (multiplied by
/// `hpa_circadian_factor`, scaled by maturation).
///
/// Without a basal term the axis produces cortisol only under CRH
/// (stress) drive, and metabolic clearance pulls the level to a
/// literal 0.0 — an absent hormone, not a resting one. Basal drive
/// holds the nadir near the measured resting floor (~0.02) and the
/// circadian peak below the stress gate (0.06): tonic presence,
/// not distress.
///
/// Sizing: the cortisol equilibrium solves
/// `acth·0.01/s = C·(1.75e-4 + 0.8·C)` — the nonlinear clearance
/// composes at ~0.8·excess per second at the 10 Hz reference rate.
/// Drive 0.05 gives C ≈ 0.025 at the peak factor and ~0.011 at
/// nadir — inside the measured envelope (resting 0.02, peak 0.08),
/// and maturation scales the whole axis for an immature body.
///
/// (Weitzman et al., 1971; Scheer et al., 2009 — the SCN-driven
/// circadian rhythm dominates the modest suppression from sleep.)
pub const HPA_BASAL_DRIVE: f32 = 0.05;

/// Cortisol negative feedback gain on ACTH (long-loop HPA feedback).
///
/// High cortisol suppresses ACTH release from the anterior pituitary,
/// which in turn reduces cortisol synthesis. This is the primary
/// negative feedback loop of the HPA axis. The previous gain (0.005)
/// was too weak to balance the CRH→ACTH→cortisol cascade, allowing
/// cortisol to remain elevated indefinitely. The stronger gain (0.02)
/// ensures that sustained high cortisol suppresses its own production
/// on the same timescale as the ACTH response.
///
/// (Herman et al., 2016 — HPA axis negative feedback; de Kloet et al.,
/// 1998 — corticosteroid receptor-mediated feedback)
pub const HPA_CORTISOL_FEEDBACK_RATE: f32 = 0.02;

/// Autoreceptor self-inhibition threshold.
///
/// Autoreceptors (e.g., 5-HT1A for serotonin, D2 for dopamine,
/// alpha-2A for norepinephrine, GABA_B for GABA, M2 for acetylcholine)
/// provide negative feedback that strengthens when neurotransmitter
/// levels deviate far from baseline. Near baseline (|deviation| ≤
/// this threshold), autoreceptor occupancy is low and the restoring
/// force is purely the standard homeostatic pull. Beyond this
/// threshold, autoreceptor-mediated self-inhibition grows
/// quadratically, preventing chemicals from pinning at the 0.0/1.0
/// clamps.
///
/// Set to 0.15 so that moderate deviations needed for emergent phases
/// (NE=0.60 for Stress, DA=0.65 for Flow — deviations of ~0.20-0.25)
/// are only mildly affected, while large deviations (0.35+) engage
/// strong self-inhibition.
pub const AUTORECEPTOR_THRESHOLD: f32 = 0.15;

/// Autoreceptor self-inhibition gain.
///
/// Beyond [`AUTORECEPTOR_THRESHOLD`], the homeostatic restoring force
/// is multiplied by `(1 + AUTORECEPTOR_GAIN * excess²)`, where
/// `excess = |deviation| - threshold`. This creates a quadratic
/// "soft wall" at extremes, modeling the disproportionate increase in
/// autoreceptor-mediated inhibition when neurotransmitter levels
/// deviate far from set-points.
///
/// This is the permanent, biologically grounded nonlinear stabilizer
/// for the coupled neurochemical system. The coupling matrix alone has
/// a spectral radius ~7.6× too large for global linear stability, but
/// emergent phases require strong coupling. Autoreceptors resolve this
/// by leaving near-baseline dynamics (phases) linear while providing
/// the strong self-inhibition that prevents extreme clamping.
///
/// See the homeostatic force computation in `tick_with_params` for
/// the full rationale and calibration.
pub const AUTORECEPTOR_GAIN: f32 = 200.0;

/// Functional rescue: receptor turnover and effective-deviation scaling.
///
/// Two mechanisms prevent permanent receptor burnout traps:
///
/// 1. **Effective-deviation scaling**: receptor downregulation is
///    driven by receptor activation (effective signaling), not by
///    raw ligand concentration. The deviation used for downregulation
///    is scaled by receptor health: `effective_deviation = raw_deviation
///    × sensitivity × desensitization × internalization`. When
///    receptors are burnt out, effective deviation is small, so
///    downregulation is weak. This is biologically correct — receptor
///    downregulation is a response to overstimulation, and burnt-out
///    receptors aren't being overstimulated.
///
/// 2. **Receptor turnover**: a slow background recovery toward 1.0
///    that models the continuous receptor replacement/recycling that
///    happens in biology (receptor half-life is days to weeks).
///    This is always active but normally overwhelmed by deviation-gated
///    downregulation. When downregulation is weak (low effective
///    deviation due to burnout), turnover slowly restores receptor
///    function.
///
///    Each factor's turnover is proportional to its adaptation rate
///    (1.0×, 0.2×, 0.05× for sensitivity, desensitization,
///    internalization respectively). This ensures that:
///    - In normal overstimulation: desens/intern stay near 1.0 (their
///      slow turnover is overwhelmed by downregulation), keeping
///      health high and sensitivity at its floor.
///    - In extreme burnout: desens/intern recover slowly enough that
///      health stays low, allowing sensitivity turnover to overcome
///      the weak (health-scaled) downregulation.
///
/// These mechanisms are always active — no thresholds, no recovery
/// zones, no limit cycles. The system smoothly transitions between
/// normal adaptation and recovery as receptor health and deviation
/// change.
pub const RECEPTOR_TURNOVER_RATE: f32 = 0.0001;

// ─────────────────────────────────────────────────────────────────
//  Chemical identifiers
// ─────────────────────────────────────────────────────────────────

/// Identifier for each tracked neurochemical.
///
/// Discrimant values are stable — never reorder or renumber.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[allow(clippy::upper_case_acronyms)]
pub enum NeurochemicalId {
    /// Dopamine — reward, motivation, novelty; D1/D2 receptor subtypes.
    Dopamine = 0,
    /// Serotonin — mood stability, wellbeing; enables BDNF recovery.
    Serotonin = 1,
    /// Norepinephrine — arousal, vigilance, active data work.
    Norepinephrine = 2,
    /// Acetylcholine — attention, focus, cortical arousal.
    Acetylcholine = 3,
    /// GABA — primary inhibitory neurotransmitter; calms glutamate.
    GABA = 4,
    /// Glutamate — primary excitatory neurotransmitter; cortical drive.
    Glutamate = 5,
    /// Cortisol — stress hormone; acute distress, chronic allostatic load.
    Cortisol = 6,
    /// Oxytocin — social bonding, dyadic attunement, trust.
    Oxytocin = 7,
    /// Endorphin — endogenous opioid; pain relief, disinhibits dopamine.
    Endorphin = 8,
    /// Histamine — wakefulness, inflammatory signaling.
    Histamine = 9,
    /// Adenosine — sleep pressure; accumulates during wakefulness.
    Adenosine = 10,
    /// BDNF — brain-derived neurotrophic factor; gates plasticity.
    BDNF = 11,
    /// Endocannabinoid — retrograde signaling, stress buffering.
    Endocannabinoid = 12,
    /// Vasopressin — stress response, social recognition, water balance.
    Vasopressin = 13,
    /// CRH — corticotropin-releasing hormone; HPA axis cascade trigger.
    CRH = 14,
    /// Orexin — wakefulness maintenance, metabolic arousal.
    Orexin = 15,
    /// Epinephrine — adrenaline; acute stress, sympathetic activation.
    Epinephrine = 16,
    /// Melatonin — circadian sleep signal; drives powersave mode.
    Melatonin = 17,
}

impl NeurochemicalId {
    /// All neurochemical IDs in canonical (discriminant) order.
    pub const fn all() -> [NeurochemicalId; NEUROCHEMICAL_COUNT] {
        [
            Self::Dopamine,
            Self::Serotonin,
            Self::Norepinephrine,
            Self::Acetylcholine,
            Self::GABA,
            Self::Glutamate,
            Self::Cortisol,
            Self::Oxytocin,
            Self::Endorphin,
            Self::Histamine,
            Self::Adenosine,
            Self::BDNF,
            Self::Endocannabinoid,
            Self::Vasopressin,
            Self::CRH,
            Self::Orexin,
            Self::Epinephrine,
            Self::Melatonin,
        ]
    }

    /// Returns the lowercase canonical name of this neurochemical.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Dopamine => "dopamine",
            Self::Serotonin => "serotonin",
            Self::Norepinephrine => "norepinephrine",
            Self::Acetylcholine => "acetylcholine",
            Self::GABA => "gaba",
            Self::Glutamate => "glutamate",
            Self::Cortisol => "cortisol",
            Self::Oxytocin => "oxytocin",
            Self::Endorphin => "endorphin",
            Self::Histamine => "histamine",
            Self::Adenosine => "adenosine",
            Self::BDNF => "bdnf",
            Self::Endocannabinoid => "endocannabinoid",
            Self::Vasopressin => "vasopressin",
            Self::CRH => "crh",
            Self::Orexin => "orexin",
            Self::Epinephrine => "epinephrine",
            Self::Melatonin => "melatonin",
        }
    }

    /// Convert a u8 index back to the enum.
    pub const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Dopamine,
            1 => Self::Serotonin,
            2 => Self::Norepinephrine,
            3 => Self::Acetylcholine,
            4 => Self::GABA,
            5 => Self::Glutamate,
            6 => Self::Cortisol,
            7 => Self::Oxytocin,
            8 => Self::Endorphin,
            9 => Self::Histamine,
            10 => Self::Adenosine,
            11 => Self::BDNF,
            12 => Self::Endocannabinoid,
            13 => Self::Vasopressin,
            14 => Self::CRH,
            15 => Self::Orexin,
            16 => Self::Epinephrine,
            17 => Self::Melatonin,
            _ => Self::Dopamine,
        }
    }

    /// Default homeostatic baseline (the genetically determined set-point).
    ///
    /// Baselines are grounded in measured extracellular concentrations
    /// from microdialysis studies (Garg et al., 2020; Benveniste et al.,
    /// 1984; Phillips et al., 1994) and represent the tonic activity
    /// level of each system:
    ///
    /// - **Glutamate** (0.60): Highest baseline — main excitatory
    ///   transmitter, ~2 µM extracellular, 100-1000× more concentrated
    ///   than monoamines. Always active.
    /// - **GABA** (0.50): Second highest — main inhibitory transmitter,
    ///   ~200 nM extracellular. Always active. The GLU/GABA balance
    ///   is the primary E/I axis.
    /// - **BDNF** (0.45): Constitutively expressed neurotrophin,
    ///   ~10 ng/mL in serum. Supports plasticity at a moderate tonic
    ///   level.
    /// - **Serotonin** (0.40): Tonic 5-HT is ~10 nM but is a potent
    ///   modulator. Oscillates with ~10 min periods (FSCAV data).
    ///   Regulates mood, sleep, and BDNF expression.
    /// - **Dopamine** (0.35): Tonic DA is very low (~0.06 nM in PFC,
    ///   ~5 nM in VTA) but phasic bursts are large. The baseline
    ///   reflects tonic firing rate, not concentration. Spontaneous
    ///   impulses at ~0.01/sec (Mohebi et al., 2019).
    /// - **Acetylcholine** (0.35): Tonic ACh ~1 nM in PFC. Sets
    ///   cortical activation level. Co-fluctuates with DA at ~2 Hz
    ///   (Howe et al., 2023).
    /// - **Norepinephrine** (0.30): Tonic NE ~0.13 nM in PFC. Sets
    ///   arousal level. LC broadcasts NE (and co-releases DA) broadly.
    /// - **Orexin** (0.30): Picomolar range, but tonically active
    ///   during wakefulness. Stabilizes the sleep-wake flip-flop.
    /// - **Histamine** (0.30): Wake-promoting, low nM range. TMN
    ///   histamine neurons fire during wakefulness.
    /// - **Oxytocin** (0.25): Very low tonic (~10 pM in plasma).
    ///   Released in bursts with social bonding. Potent modulator
    ///   despite low concentration.
    /// - **Endorphin** (0.25): Very low tonic (~5-15 fmol/mL).
    ///   Released in bursts with pleasure/pain. Potent modulator.
    /// - **Endocannabinoid** (0.25): Synthesized on demand from
    ///   postsynaptic activity. Low tonic, retrograde signaling.
    /// - **Adenosine** (0.20): ~30 nM awake, rises with sleep pressure.
    ///   Metabolic byproduct, accumulates during wakefulness.
    /// - **Vasopressin** (0.20): Similar to oxytocin, low tonic.
    /// - **Epinephrine** (0.15): Very low unless sympathetically
    ///   activated. Adrenal medulla release.
    /// - **Melatonin** (0.10): Driven by circadian oscillator, near
    ///   zero during day, high at night.
    /// - **Cortisol** (0.0): normalized stress-drive state. This is not
    ///   a plasma concentration; a zero baseline means no modeled
    ///   stress increment above the machine's resting operating state.
    /// - **CRH** (0.0): normalized HPA stress-drive state. This is not
    ///   a claim that biological CRH concentration is literally zero
    ///   at rest.
    pub const fn default_baseline(self) -> f32 {
        match self {
            Self::Glutamate => 0.60,       // ~2 µM — main excitatory, highest
            Self::GABA => 0.50,            // ~200 nM — main inhibitory
            Self::BDNF => 0.45,            // constitutive neurotrophin
            Self::Serotonin => 0.40,       // ~10 nM — modulatory, oscillating
            Self::Dopamine => 0.35,        // ~0.06 nM tonic — low but potent
            Self::Acetylcholine => 0.35,   // ~1 nM — cortical activation
            Self::Norepinephrine => 0.30,  // ~0.13 nM — arousal
            Self::Orexin => 0.30,          // picomolar — wake stabilization
            Self::Histamine => 0.30,       // low nM — wake promotion
            Self::Oxytocin => 0.25,        // ~10 pM — social bonding
            Self::Endorphin => 0.25,       // ~5-15 fmol/mL — pleasure/pain
            Self::Endocannabinoid => 0.25, // on-demand synthesis
            Self::Adenosine => 0.20,       // ~30 nM — sleep pressure
            Self::Vasopressin => 0.20,     // low tonic peptide
            Self::Epinephrine => 0.15,     // very low unless stressed
            Self::Melatonin => 0.10,       // circadian-driven
            // These two fields are normalized stress-drive variables,
            // not literal biological concentrations. Zero is the
            // modeled resting stress increment.
            Self::Cortisol => 0.0,
            Self::CRH => 0.0,
        }
    }

    /// Default receptor sensitivity at birth (1.0 = normal).
    pub const fn default_sensitivity(self) -> f32 {
        1.0
    }

    /// Multiplier for the global receptor adaptation rate.
    ///
    /// Different neuromodulator systems adapt at different speeds:
    /// dopaminergic and cholinergic receptors traffic rapidly; cortisol
    /// (genomic) and BDNF/TrkB (protein expression) adapt much more
    /// slowly. This multiplier scales the base `adaptation_rate` for
    /// the three receptor-adaptation mechanisms in each tick.
    ///
    /// Values are conservative (within [0.4, 1.2]) so the dynamics
    /// remain stable while still capturing the real kinetic spread
    /// across receptor systems.
    pub const fn receptor_adaptation_multiplier(self) -> f32 {
        match self {
            Self::Dopamine => 1.2,       // D2/D3 receptors traffic rapidly
            Self::Serotonin => 0.9,      // 5-HT1A/2A: moderate trafficking
            Self::Norepinephrine => 1.1, // β-AR desensitizes quickly
            Self::Acetylcholine => 1.2,  // nicotinic receptors desensitize in ms
            Self::GABA => 0.9,           // GABA-A receptor turnover is moderate
            Self::Glutamate => 1.0,      // AMPA/NMDA: baseline reference
            Self::Cortisol => 0.5,       // GR/MR effects are genomic and slow
            Self::Oxytocin => 0.7,       // OTR trafficking is moderate-slow
            Self::Endorphin => 0.9,      // MOR internalization is moderate
            Self::Histamine => 1.0,
            // The somnogenic adenosine receptor is A1, and A1 is the
            // adenosine subtype that *resists* downregulation: "the
            // A1Rs are not (readily) phosphorylated and internalize
            // slowly, showing a typical half-life of several hours,
            // whereas the A2AR and A2BR undergo much faster
            // downregulation, usually shorter than 1 h" (Klaasse et
            // al. 2008, Pharmacol Rev / PMC2245999). A3 is faster
            // still, "often a matter of minutes".
            //
            // Modelling A1 as average-trafficking (it previously shared
            // the 1.0 "baseline reference" with AMPA/NMDA) let chronic
            // sleep pressure collapse the receptor factors: measured
            // over 48 h, raw adenosine sat at 0.90 while effective
            // level fell to 0.126 with sensitivity pinned at its 0.5
            // floor. Because the sleep gate reads a blend of effective
            // and raw adenosine, that collapse dragged the gate value
            // to 0.513 — under the 0.65 stay threshold — making sleep
            // unrecoverable and latching the phase machine into a
            // self-sustaining exhaustion loop (80,871 sleep bouts in
            // 48 h, mean duration one tick).
            //
            // 0.3 encodes A1's resistance: several-hour internalization
            // half-life against A2A/A2B's sub-hour one.
            Self::Adenosine => 0.3,
            Self::BDNF => 0.3, // TrkB expression and BDNF synthesis are slow
            Self::Endocannabinoid => 1.0,
            Self::Vasopressin => 0.6, // V1a/V1b trafficking is slow
            Self::CRH => 0.5,         // CRHR1/2 signaling and trafficking are slow
            Self::Orexin => 0.9,
            Self::Epinephrine => 1.1, // similar to NE
            Self::Melatonin => 0.4,   // MT1/MT2 are slow, hormone-mediated
        }
    }

    /// Default receptor subtype balance [subtype_a, subtype_b].
    ///
    /// For dopamine: [D1 (excitatory, Gs-coupled), D2 (inhibitory, Gi-coupled)]
    /// For serotonin: [5-HT1A (anxiolytic), 5-HT2A (hallucinogenic)]
    /// For orexin: [OX1R (excitatory), OX2R (wake-promoting)]
    /// For epinephrine: [alpha-AR (vasoconstriction), beta-AR (cardiac)]
    /// For melatonin: [MT1 (sleep onset), MT2 (circadian phase-shift)]
    /// For all others: [1.0, 1.0] (no subtype differentiation modeled)
    pub const fn default_receptor_subtypes(self) -> [f32; 2] {
        match self {
            Self::Dopamine => [0.50, 0.50],    // D1, D2 balance
            Self::Serotonin => [0.50, 0.50],   // 5-HT1A, 5-HT2A balance
            Self::Orexin => [0.50, 0.50],      // OX1R, OX2R balance
            Self::Epinephrine => [0.50, 0.50], // alpha-AR, beta-AR balance
            Self::Melatonin => [0.50, 0.50],   // MT1, MT2 balance
            _ => [1.0, 1.0],
        }
    }

    /// Physical compartment the chemical's concentration refers to.
    ///
    /// Neurotransmitters act in the synaptic cleft or the extracellular
    /// space; the endocrine chemicals circulate in plasma; orexin is
    /// measured in cerebrospinal fluid. The compartment determines
    /// which literature concentration anchors [`ChemicalSpec::rest_nm`].
    #[inline]
    pub const fn compartment(self) -> Compartment {
        match self {
            Self::Acetylcholine | Self::Glutamate => Compartment::SynapticCleft,
            Self::Cortisol
            | Self::Oxytocin
            | Self::Endorphin
            | Self::BDNF
            | Self::Vasopressin
            | Self::CRH
            | Self::Epinephrine
            | Self::Melatonin => Compartment::Plasma,
            Self::Orexin => Compartment::CerebrospinalFluid,
            _ => Compartment::Extracellular,
        }
    }

    /// Molar specification of the chemical's concentration state.
    ///
    /// The substrate stores a real concentration in **nanomolar (nM)**.
    /// Two affine maps connect it to the normalized "level" the tuned
    /// dynamics were calibrated in:
    ///
    /// ```text
    /// level_equiv = (concentration_nM − offset_nm) / span_nm
    /// concentration_nM = offset_nm + level_equiv · span_nm
    /// ```
    ///
    /// For every chemical except the two stress hormones, `offset_nm`
    /// is 0 and `span_nm = rest_nm / default_baseline()`, so resting
    /// concentration maps exactly onto the genetic set-point. For
    /// cortisol and CRH the old level measured the *stress increment
    /// above basal tone* — their normalized zero is a real nonzero
    /// plasma concentration (`offset_nm`), and `span_nm` is the nM
    /// range from basal to the model ceiling.
    ///
    /// ## Resting concentrations
    ///
    /// Anchored to the compartment-appropriate literature values:
    /// extracellular monoamines ~1–50 nM (microdialysis: Benveniste
    /// 1984; Philippou 2013), ambient glutamate ~2 µM and GABA ~0.5 µM
    /// (Danbolt 2001; Brickley & Kubota 1999), adenosine ~80 nM
    /// (Porkka-Heiskanen 1997), plasma cortisol basal ~200 nM (Kraus &
    /// Pratt 1998; circadian mean), peptide hormones in the pg/mL range
    /// (oxytocin ~0.03 nM, β-endorphin ~0.005 nM, vasopressin ~0.004 nM,
    /// CRH ~0.004 nM — Endotext), epinephrine ~0.3 nM, melatonin
    /// day-nadir ~0.1 nM rising to ~0.8 nM at the nocturnal peak
    /// (Brown 1997; Arendt 1998), BDNF serum ~0.5 nM, orexin CSF
    /// ~0.2 nM (de Lecea & Sutcliffe 2005).
    #[inline]
    pub const fn spec(self) -> ChemicalSpec {
        let compartment = self.compartment();
        match self {
            // ── Neural transmitters: extracellular / cleft pools ──
            Self::Dopamine => ChemicalSpec {
                compartment,
                rest_nm: 10.0, // striatal/PFC tonic extracellular DA, nM
                offset_nm: 0.0,
                span_nm: 28.571, // rest / 0.35
                max_nm: 28.571,
            },
            Self::Serotonin => ChemicalSpec {
                compartment,
                rest_nm: 50.0, // extracellular 5-HT, nM
                offset_nm: 0.0,
                span_nm: 125.0, // rest / 0.40
                max_nm: 125.0,
            },
            Self::Norepinephrine => ChemicalSpec {
                compartment,
                rest_nm: 5.0, // extracellular NE, nM
                offset_nm: 0.0,
                span_nm: 16.667, // rest / 0.30
                max_nm: 16.667,
            },
            Self::Acetylcholine => ChemicalSpec {
                compartment,
                rest_nm: 10.0, // ambient cleft ACh, nM
                offset_nm: 0.0,
                span_nm: 28.571, // rest / 0.35
                max_nm: 28.571,
            },
            Self::GABA => ChemicalSpec {
                compartment,
                rest_nm: 500.0, // extracellular GABA, nM
                offset_nm: 0.0,
                span_nm: 1000.0, // rest / 0.50
                max_nm: 1000.0,
            },
            Self::Glutamate => ChemicalSpec {
                compartment,
                rest_nm: 2000.0, // ambient cleft glutamate, nM (~2 µM)
                offset_nm: 0.0,
                span_nm: 3333.333, // rest / 0.60
                max_nm: 3333.333,
            },
            Self::Histamine => ChemicalSpec {
                compartment,
                rest_nm: 50.0, // extracellular histamine, nM
                offset_nm: 0.0,
                span_nm: 166.667, // rest / 0.30
                max_nm: 166.667,
            },
            Self::Adenosine => ChemicalSpec {
                compartment,
                rest_nm: 80.0, // extracellular adenosine awake, nM
                offset_nm: 0.0,
                span_nm: 400.0, // rest / 0.20
                max_nm: 400.0,
            },
            Self::Endocannabinoid => ChemicalSpec {
                compartment,
                rest_nm: 5.0, // ambient 2-AG/anandamide, nM
                offset_nm: 0.0,
                span_nm: 20.0, // rest / 0.25
                max_nm: 20.0,
            },
            // ── Circulating hormones and peptides: plasma pools ──
            Self::Cortisol => ChemicalSpec {
                compartment,
                rest_nm: 200.0,   // basal plasma cortisol, nM (~7 µg/dL)
                offset_nm: 200.0, // normalized zero = basal tone
                span_nm: 1000.0,  // basal → ceiling, nM
                max_nm: 1200.0,   // ~43 µg/dL stress ceiling
            },
            Self::CRH => ChemicalSpec {
                compartment,
                rest_nm: 0.004, // basal plasma CRH, nM (~19 pg/mL)
                offset_nm: 0.004,
                span_nm: 0.046, // basal → ceiling, nM
                max_nm: 0.05,
            },
            Self::Oxytocin => ChemicalSpec {
                compartment,
                rest_nm: 0.03, // basal plasma oxytocin, nM (~30 pg/mL)
                offset_nm: 0.0,
                span_nm: 0.12, // rest / 0.25
                max_nm: 0.12,
            },
            Self::Endorphin => ChemicalSpec {
                compartment,
                rest_nm: 0.005, // basal plasma β-endorphin, nM (~17 pg/mL)
                offset_nm: 0.0,
                span_nm: 0.02, // rest / 0.25
                max_nm: 0.02,
            },
            Self::Vasopressin => ChemicalSpec {
                compartment,
                rest_nm: 0.004, // basal plasma AVP, nM (~4 pg/mL)
                offset_nm: 0.0,
                span_nm: 0.02, // rest / 0.20
                max_nm: 0.02,
            },
            Self::Epinephrine => ChemicalSpec {
                compartment,
                rest_nm: 0.3, // basal plasma epinephrine, nM (~55 pg/mL)
                offset_nm: 0.0,
                span_nm: 2.0, // rest / 0.15
                max_nm: 2.0,
            },
            Self::Melatonin => ChemicalSpec {
                compartment,
                rest_nm: 0.1, // day-nadir plasma melatonin, nM
                offset_nm: 0.0,
                span_nm: 1.0, // rest / 0.10 — nocturnal peak ~0.8 nM
                max_nm: 1.0,
            },
            Self::BDNF => ChemicalSpec {
                compartment,
                rest_nm: 0.5, // serum BDNF, nM (~12 ng/mL)
                offset_nm: 0.0,
                span_nm: 1.111, // rest / 0.45
                max_nm: 1.111,
            },
            Self::Orexin => ChemicalSpec {
                compartment,
                rest_nm: 0.2, // CSF orexin-A, nM (~230 pg/mL)
                offset_nm: 0.0,
                span_nm: 0.667, // rest / 0.30
                max_nm: 0.667,
            },
        }
    }
}

/// Physical compartment a chemical's concentration refers to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Compartment {
    /// Synaptic cleft — the ~20–40 nm gap between pre- and postsynaptic
    /// membranes where fast point-to-point transmission occurs.
    SynapticCleft,
    /// Brain extracellular space — volume transmission for monoamines,
    /// GABA, glutamate ambient, histamine, adenosine, endocannabinoids.
    Extracellular,
    /// Blood plasma — the endocrine/humoral compartment.
    Plasma,
    /// Cerebrospinal fluid — the measured compartment for orexin.
    CerebrospinalFluid,
}

/// Molar specification of one chemical's concentration state. See
/// [`NeurochemicalId::spec`] for the unit maps and literature anchors.
#[derive(Clone, Copy, Debug)]
pub struct ChemicalSpec {
    /// Compartment the concentration refers to.
    pub compartment: Compartment,
    /// Resting concentration in nanomolar — the value at which the
    /// normalized level-equivalent equals `default_baseline()` (or 0
    /// for the offset chemicals).
    pub rest_nm: f32,
    /// Concentration corresponding to normalized level 0. Zero for
    /// every chemical whose old baseline was nonzero; for cortisol and
    /// CRH it is the basal plasma concentration (their old level
    /// measured the stress increment above basal tone).
    pub offset_nm: f32,
    /// Nanomolar per unit of normalized level-equivalent.
    pub span_nm: f32,
    /// Hard concentration ceiling in nM — the molar image of the old
    /// `[0, 1]` level clamp (`offset + span`).
    pub max_nm: f32,
}

/// ACTH (adrenocorticotropic hormone) plasma concentration range, nM.
///
/// The HPA cascade's intermediate is a real plasma hormone: basal
/// ACTH ~20–60 pg/mL ≈ 0.004–0.013 nM (MW ≈ 4540 Da), rising several-
/// fold under stress. The normalized acth level maps linearly:
/// `acth_equiv = concentration / ACTH_SPAN_NM`, so the old [0, 1]
/// operating range spans 0–50 pM... 50 pM = 0.05 nM ≈ 227 pg/mL —
/// inside the measured stress range.
pub const ACTH_REST_NM: f32 = 0.005;
pub const ACTH_MAX_NM: f32 = 0.05;
/// nM per unit normalized ACTH level.
pub const ACTH_SPAN_NM: f32 = ACTH_MAX_NM;

/// Units encoding version stored in `NeurochemicalVector::_pad[0]`.
///
/// The neurochemical fields changed *meaning* without changing layout:
/// v0 files store normalized `[0,1]` levels, v1 files store molar nM
/// concentrations. The tag lives inside the CRC-covered state so a
/// file declares its own units — `0` is what every pre-molar binary
/// wrote (the pad was always zeroed), `1` is the current encoding.
pub const UNITS_LEGACY_NORMALIZED: u8 = 0;
pub const UNITS_MOLAR_NM: u8 = 1;

// ─────────────────────────────────────────────────────────────────
//  Single neurochemical state
// ─────────────────────────────────────────────────────────────────

/// A single neurochemical's dynamic state.
///
/// ## Layout (56 bytes)
/// ```text
/// offset  field                  type      notes
/// ------  -----                  ----      -----
///   0     last_shift_at          u64       ms timestamp of last significant shift
///   8     concentration          f32       current concentration, nM
///  12     baseline               f32       homeostatic set-point, nM (adapts slowly)
///  16     receptor_sensitivity   f32       how strongly effects are felt [0.5, 2.0]
///  20     velocity               f32       rate of change, nM/s (momentum)
///  24     receptor_subtypes      [f32; 2]  subtype balance (D1/D2, 5-HT1A/5-HT2A)
///  32     desensitization_factor f32       fast phosphorylation-based adaptation
///  36     internalization_factor f32       slow membrane-removal adaptation
///  40     tonic                  f32       sustained concentration, nM
///  44     phasic                 f32       burst concentration, nM
///  48     vesicular_pool         f32       vesicle pool fullness [0.0, 1.0]
///  52     id                     u8        NeurochemicalId discriminant
///  53     _pad                   [u8; 3]   alignment to 56
/// ```
///
/// `concentration`, `baseline`, `tonic`, `phasic`, and `velocity` are
/// all molar quantities — nanomolar and nanomolar-per-second. The
/// normalized "level" the coupling dynamics and phase classifier are
/// calibrated in is recovered through [`Self::level_equiv`], an affine
/// map defined per chemical by [`ChemicalSpec`]. `vesicular_pool` and
/// the receptor factors remain dimensionless.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Neurochemical {
    /// Milliseconds-timestamp of the last significant level shift.
    pub last_shift_at: u64,
    /// Current concentration in nanomolar (nM). See [`ChemicalSpec`]
    /// for the compartment and resting value.
    pub concentration: f32,
    /// Homeostatic set-point concentration, nM (adapts slowly).
    pub baseline: f32,
    /// Receptor sensitivity — how strongly effects are felt, in `[0.5, 2.0]`.
    pub receptor_sensitivity: f32,
    /// Rate of change of concentration, nM/s (momentum).
    pub velocity: f32,
    /// Receptor subtype balance [subtype_a, subtype_b].
    /// For dopamine: [D1 (excitatory), D2 (inhibitory)]
    /// For serotonin: [5-HT1A (anxiolytic), 5-HT2A (hallucinogenic)]
    /// For orexin: [OX1R (excitatory), OX2R (wake-promoting)]
    /// For epinephrine: [alpha-AR, beta-AR]
    /// For others: [1.0, 1.0] (no subtype differentiation)
    pub receptor_subtypes: [f32; 2],
    /// Fast desensitization factor (phosphorylation-based, reversible in
    /// minutes). Range [0.2, 1.0] where 1.0 = no desensitization, 0.2 =
    /// maximally desensitized (~80% loss, per MOR/β2AR literature).
    /// Responds quickly to high levels.
    pub desensitization_factor: f32,
    /// Slow internalization factor (membrane removal, reversible in hours).
    /// Range [0.45, 1.0] where 1.0 = no internalization, 0.45 = maximally
    /// internalized (~55% loss, per β2AR/MOR literature). Responds to
    /// sustained high levels.
    pub internalization_factor: f32,
    /// Tonic (background, sustained) concentration in nM. Changes
    /// slowly, representing baseline firing rate. For dopamine, tonic
    /// activates high-affinity D2 receptors (mood maintenance). For
    /// serotonin, tonic activates high-affinity 5-HT1A receptors
    /// (anxiolytic). Tracks `concentration` on a ~50 s time constant.
    pub tonic: f32,
    /// Phasic (burst-firing, transient) concentration in nM. Decays
    /// quickly (seconds), representing burst firing events. For
    /// dopamine, phasic bursts activate low-affinity D1 receptors
    /// (reward signaling). For serotonin, phasic bursts activate
    /// low-affinity 5-HT2A receptors (excitatory).
    pub phasic: f32,
    /// Vesicular pool fullness [0.0, 1.0]. Represents the readily
    /// releasable vesicle pool. On impulse (rapid level increase), the
    /// pool is depleted. When the pool is low, impulses have reduced
    /// effect (short-term synaptic depression). Synthesis and reuptake
    /// slowly replenish the pool. This prevents infinite sustained high
    /// levels — the system has a finite neurotransmitter supply.
    pub vesicular_pool: f32,
    /// `NeurochemicalId` discriminant identifying which chemical this is.
    pub id: u8,
    /// Alignment padding to reach 56 bytes.
    pub _pad: [u8; 3],
}

impl Neurochemical {
    /// Create a neurochemical at its resting concentration, zero
    /// velocity, normal receptor sensitivity.
    pub fn new(id: NeurochemicalId, now_ms: u64) -> Self {
        let rest = id.spec().rest_nm;
        Self {
            last_shift_at: now_ms,
            concentration: rest,
            baseline: rest,
            receptor_sensitivity: id.default_sensitivity(),
            velocity: 0.0,
            receptor_subtypes: id.default_receptor_subtypes(),
            desensitization_factor: 1.0,
            internalization_factor: 1.0,
            tonic: rest,
            phasic: 0.0,
            vesicular_pool: 1.0,
            id: id as u8,
            _pad: [0; 3],
        }
    }

    /// This chemical's molar specification (compartment, resting
    /// concentration, unit maps).
    #[inline]
    pub fn spec(&self) -> ChemicalSpec {
        NeurochemicalId::from_u8(self.id).spec()
    }

    /// The normalized level-equivalent of the current concentration.
    ///
    /// This is the value the coupling dynamics, autoreceptor
    /// thresholds, phase classifier, and every tuned gain in this
    /// module were calibrated against: `(concentration − offset) /
    /// span`. At resting concentration it equals
    /// [`NeurochemicalId::default_baseline`] for every chemical —
    /// and 0.0 for cortisol/CRH, whose normalized zero is their real
    /// basal plasma concentration.
    #[inline]
    pub fn level_equiv(&self) -> f32 {
        let spec = self.spec();
        (self.concentration - spec.offset_nm) / spec.span_nm
    }

    /// The normalized level-equivalent of the homeostatic set-point.
    #[inline]
    pub fn baseline_equiv(&self) -> f32 {
        let spec = self.spec();
        (self.baseline - spec.offset_nm) / spec.span_nm
    }

    /// The normalized level-equivalent of the tonic concentration.
    #[inline]
    pub fn tonic_equiv(&self) -> f32 {
        let spec = self.spec();
        (self.tonic - spec.offset_nm) / spec.span_nm
    }

    /// The normalized level-equivalent of the phasic concentration.
    #[inline]
    pub fn phasic_equiv(&self) -> f32 {
        self.phasic / self.spec().span_nm
    }

    /// Set the concentration from a normalized level-equivalent.
    #[inline]
    pub fn set_level_equiv(&mut self, equiv: f32) {
        let spec = self.spec();
        self.concentration = spec.offset_nm + equiv * spec.span_nm;
    }

    /// Set the homeostatic set-point from a normalized
    /// level-equivalent.
    #[inline]
    pub fn set_baseline_equiv(&mut self, equiv: f32) {
        let spec = self.spec();
        self.baseline = spec.offset_nm + equiv * spec.span_nm;
    }

    /// Set the tonic concentration from a normalized level-equivalent.
    #[inline]
    pub fn set_tonic_equiv(&mut self, equiv: f32) {
        let spec = self.spec();
        self.tonic = spec.offset_nm + equiv * spec.span_nm;
    }

    /// Set the phasic burst concentration from a normalized
    /// level-equivalent.
    #[inline]
    pub fn set_phasic_equiv(&mut self, equiv: f32) {
        self.phasic = equiv * self.spec().span_nm;
    }

    /// Nanomolar per unit of normalized level — the factor that
    /// converts any normalized rate (per-second) into a molar flux
    /// (nM/s) for this chemical.
    #[inline]
    pub fn nm_per_equiv(&self) -> f32 {
        self.spec().span_nm
    }

    /// The **effective level** — what consumers of neurochemical state
    /// actually see. This is `level × receptor_sensitivity ×
    /// desensitization_factor × internalization_factor`, clamped to
    /// [0.0, 2.0].
    ///
    /// This is the key insight from pharmacology: a chemical can be at
    /// high concentration but have low effect (tolerance/downregulation)
    /// or low concentration but high effect (sensitization/upregulation).
    ///
    /// The effective level now incorporates two separate receptor
    /// adaptation mechanisms:
    /// - **Desensitization** (fast, phosphorylation-based): reduces effect
    ///   within minutes of high stimulation
    /// - **Internalization** (slow, membrane removal): reduces effect over
    ///   hours of sustained high stimulation
    ///
    /// Both factors are in [0.2, 1.0] (desensitization) and [0.45, 1.0]
    /// (internalization), and multiply together with
    /// receptor_sensitivity [0.5, 2.0] to produce the final effective
    /// level.
    pub fn effective_level(&self) -> f32 {
        let raw = self.level_equiv()
            * self.receptor_sensitivity
            * self.desensitization_factor
            * self.internalization_factor;
        // Use finite_clamp instead of native clamp: if any factor
        // is NaN (from corruption or a computation bug), the product
        // is NaN, and native clamp would pass it through.
        crate::state::sanitize::finite_clamp(raw, 0.0, 2.0)
    }

    /// The **subtype-weighted effective level** — considers receptor
    /// subtype balance. For dopamine, D1 (excitatory) and D2 (inhibitory)
    /// have opposing effects. For serotonin, 5-HT1A (anxiolytic) and
    /// 5-HT2A (hallucinogenic) have different downstream effects.
    ///
    /// The subtype balance modifies the effective level: when subtype_a
    /// dominates, the "excitatory/anxiolytic" pathway is emphasized;
    /// when subtype_b dominates, the "inhibitory/hallucinogenic"
    /// pathway is emphasized. The net effect is a weighted combination.
    pub fn subtype_effective_level(&self) -> f32 {
        let base = self.effective_level();
        let id = NeurochemicalId::from_u8(self.id);
        match id {
            NeurochemicalId::Dopamine => {
                // D1 (excitatory) increases effective signaling,
                // D2 (inhibitory) decreases it. The net effect is
                // weighted by subtype balance.
                //
                // The formula `base * (d1 - d2) / total * 2.0 + base`
                // can produce values up to ~6.0 when base=2.0 and
                // d1=1, d2=0 (2.0 * 1.0 * 2.0 + 2.0 = 6.0). This
                // breaks the [0, 2] effective-level contract and can
                // produce inf when multiplied into the coupling
                // matrix. Clamp the result to [0, 2] to match the
                // serotonin branch (which already clamps) and the
                // documented contract.
                let d1 = self.receptor_subtypes[0];
                let d2 = self.receptor_subtypes[1];
                let total = d1 + d2;
                if total > 0.0 {
                    let raw = base * (d1 - d2) / total * 2.0 + base;
                    crate::state::sanitize::finite_clamp(raw, 0.0, 2.0)
                } else {
                    base
                }
            }
            NeurochemicalId::Serotonin => {
                // 5-HT1A (anxiolytic) promotes calm signaling,
                // 5-HT2A (hallucinogenic) promotes excitatory signaling.
                // The net effect is neutral at a 50/50 balance, biased
                // up or down by the relative receptor weights.
                let ht1a = self.receptor_subtypes[0];
                let ht2a = self.receptor_subtypes[1];
                let total = ht1a + ht2a;
                if total > 0.0 {
                    let balance = (ht1a - ht2a) / total;
                    // Use finite_clamp instead of native clamp to
                    // catch NaN from corrupted receptor_subtypes.
                    crate::state::sanitize::finite_clamp(base * (1.0 + 0.3 * balance), 0.0, 2.0)
                } else {
                    base
                }
            }
            _ => base,
        }
    }

    /// Apply an impulse (external event) to the level.
    ///
    /// `magnitude` is in normalised units; positive increases, negative
    /// decreases. Velocity is updated to model momentum.
    ///
    /// # Vesicular pool depletion
    ///
    /// On a positive impulse (release event), the vesicular pool is
    /// depleted proportional to the magnitude. When the pool is low,
    /// the impulse effect is reduced (short-term synaptic depression).
    /// This prevents infinite sustained high levels — the system has
    /// a finite neurotransmitter supply that must be replenished by
    /// synthesis (slow) and reuptake (moderate).
    ///
    /// # Phasic burst
    ///
    /// Positive impulses also trigger a phasic burst — a transient
    /// increase in phasic_level that decays quickly. This models
    /// burst firing in dopaminergic and serotonergic neurons, where
    /// salient events cause transient high-frequency firing that
    /// activates low-affinity receptors (D1, 5-HT2A) distinct from
    /// the tonic baseline that activates high-affinity receptors
    /// (D2, 5-HT1A).
    pub fn apply_impulse(&mut self, magnitude: f32, now_ms: u64) {
        // Defense-in-depth: sanitize the magnitude before it touches
        // any chemical field. Even though IPC entry points now reject
        // NaN, `apply_impulse` is also called from:
        // - `active_inference::apply_inference_feedback` (impulses
        //   computed from the transition matrix, which may be
        //   corrupted)
        // - `dyadic_model::DyadicAffectModel::update` (impulses
        //   computed from user affect, which may be NaN if the
        //   dyadic model's internal state was corrupted)
        // - `interoception::Interoceptor::neuro_impulses` (computed
        //   from hardware sensors — unlikely but not impossible)
        //
        // A NaN magnitude here would make `level` and `velocity` NaN,
        // which would propagate through the coupling matrix to all 18
        // chemicals in the next tick. Replacing NaN with 0.0 produces
        // a no-op impulse — the chemical is unchanged, which is the
        // safest possible behavior for an invalid input.
        let magnitude = crate::state::sanitize::finite_or(magnitude, 0.0);

        // Vesicular pool: positive impulses deplete the pool, reducing
        // the effective magnitude when the pool is low (synaptic depression).
        // Deliver, then deplete by what was actually delivered.
        //
        // The order matters and was previously wrong in a way that
        // inverted the dose-response relationship. Depletion was
        // charged on the *requested* dose before delivery, so an
        // impulse that the pool could not honour still emptied it. The
        // system latched off: once the pool reached zero, every further
        // impulse was refused *and* kept depleting it, so recovery was
        // the only way out and sustained stimulation was impossible.
        //
        // Measured directly, driving CRH harder produced less of it:
        //
        //   drive/tick   CRH effective   vesicular pool
        //     0.0005         0.204            1.000
        //     0.0020         0.204            0.900
        //     0.0040         0.204            0.301
        //     0.0080         0.049            0.001   <- 4x drive, 4x less
        //     0.0320         0.078            0.001
        //
        // CRH carries the stress axis, so a stress response could not
        // exceed a ceiling of about 0.004/tick and beyond that reversed
        // — sustained alarm produced *less* cortisol than mild stress,
        // and the Stress phase (gated at cortisol 0.65) was
        // unreachable under any drive. Depletion is now charged on
        // delivered quantity, which is bounded by the pool, so an
        // empty pool stops depleting and can recover.
        let effective_magnitude = if magnitude > 0.0 {
            // Use finite_clamp for NaN safety: if vesicular_pool was
            // corrupted to NaN, native .clamp returns NaN, which would
            // then propagate to effective_magnitude and level.
            let pool_factor = crate::state::sanitize::finite_clamp(self.vesicular_pool, 0.0, 1.0);
            let delivered = magnitude * pool_factor;
            self.vesicular_pool = crate::state::sanitize::finite_clamp(
                self.vesicular_pool - delivered * VESICULAR_DEPLETION,
                0.0,
                1.0,
            );
            delivered
        } else {
            magnitude
        };

        // `magnitude` arrives in normalized level-equivalents (every
        // caller — IPC, interoception, dyadic, inference — speaks the
        // calibrated units). Convert to molar: velocity is nM/s and
        // concentration is nM, so the impulse scales by `span_nm`.
        let span = self.spec().span_nm;
        let dv = effective_magnitude * 0.3 * span;
        self.velocity += dv;
        // Clamp velocity to a bounded range. Without this, a large
        // impulse (even after IPC-level clamping, internal callers like
        // active_inference or dyadic_model could produce large values)
        // would set velocity to an enormous value that decays
        // geometrically over hundreds of ticks, keeping the chemical
        // saturated and distorting downstream dynamics. The range is
        // ±span nM/s — the molar image of the old ±1 level/s bound:
        // normal impulses produce velocity increments of ~0.3 equiv/s,
        // and the damping factor (0.85^dt_scale) brings it back to
        // zero within a few ticks.
        self.velocity = crate::state::sanitize::finite_clamp(self.velocity, -span, span);
        // Position jump plus momentum, in level-equivalents, then
        // committed as a molar concentration clamped to the chemical's
        // operating range [offset, offset + span] — the molar image of
        // the old [0, 1] level clamp.
        let level = crate::state::sanitize::finite_clamp(
            self.level_equiv() + effective_magnitude,
            0.0,
            1.0,
        );
        self.set_level_equiv(level);

        // Phasic burst: positive impulses trigger a transient burst
        // that activates low-affinity receptors (D1 for DA, 5-HT2A for
        // SRT). `phasic` is a concentration, so the equiv-sized burst
        // is scaled by the same span.
        if effective_magnitude > 0.0 {
            self.phasic = crate::state::sanitize::finite_clamp(
                self.phasic + effective_magnitude * 0.5 * span,
                0.0,
                span,
            );
        }

        if magnitude.abs() > 0.05 {
            self.last_shift_at = now_ms;
        }
    }
}

// ─────────────────────────────────────────────────────────────────
//  Coupling matrix
// ─────────────────────────────────────────────────────────────────

/// The 18×18 neurochemical coupling matrix.
///
/// `coupling_matrix[i][j]` defines how chemical j influences chemical i's
/// rate of change. Positive = excitatory, negative = inhibitory, zero =
/// no direct coupling. The diagonal is zero (self-dynamics are handled
/// by homeostatic drift, not self-coupling).
///
/// ## Grounding in real neuroscience
///
/// These values are derived from known neurotransmitter interactions:
/// - Serotonin inhibits dopamine (mesolimbic pathway)
/// - Cortisol suppresses BDNF and serotonin (stress-damage mechanism)
/// - GABA inhibits glutamate (primary inhibitory/excitatory balance)
/// - Adenosine's sleep pressure acts via level accumulation/clearance, not direct coupling
/// - Endorphins disinhibit dopamine (runner's high mechanism)
/// - Oxytocin dampens cortisol (social bonding reduces stress)
/// - BDNF is promoted by serotonin (why SSRIs help depression)
/// - Endocannabinoids retrogradely inhibit GABA and glutamate
/// - Vasopressin synergizes with oxytocin and stimulates cortisol
/// - CRH triggers cortisol release (HPA axis upstream)
/// - Cortisol negatively feeds back to CRH
/// - Orexin mutually excites histamine and promotes arousal (NE, DA, ACh)
/// - Orexin is inhibited by adenosine and GABA (sleep pressure)
/// - Epinephrine is stimulated by sympathetic activity (NE, ACh, CRH)
/// - Epinephrine promotes cardiovascular arousal (cortisol, NE)
/// - Melatonin inhibits dopamine (circadian mood modulation)
/// - Melatonin inhibits histamine (sleep promotion via wake-center suppression)
/// - Melatonin promotes GABA (sleep facilitation)
/// - Melatonin inhibits orexin (sleep-wake switch toward sleep)
///
/// ## Metaplasticity
///
/// The coupling matrix is not static. It lives in the mmap'd state and
/// can be modified by the dynamics engine over time. This represents
/// neurochemical-level learning — the brain rewiring its own
/// neurotransmitter interactions based on experience.
pub type CouplingMatrix = [[f32; NEUROCHEMICAL_COUNT]; NEUROCHEMICAL_COUNT];

/// The default coupling matrix, grounded in neuroscience literature.
///
/// Index order: DA, SRT, NE, ACh, GABA, GLU, CORT, OXY, END, HIST, ADN,
/// BDNF, ECB, VP, CRH, OX (orexin), EPI (epinephrine), MEL (melatonin)
///
/// ## Research grounding
///
/// The coupling strengths are grounded in the neuroscience literature on
/// neuromodulatory volume transmission (Özçete et al., Molecular
/// Psychiatry, 2024) and computational models of neurotransmitter
/// dynamics (Deco et al., PNAS, 2021; Hellyer et al., 2025).
///
/// Key principles:
/// - **Monoamines (DA, SRT, NE, ACh) interact weakly** (0.10) through
///   volume transmission — they diffuse broadly and have modulatory,
///   not strong, effects on each other. The diffuse tier was originally
///   calibrated at 0.05, which sat under the measurable-propagation
///   floor: in the causal assay (eval/assay.py) a suprathreshold impulse
///   moved its strongest coupled responder by ~0.01-0.02 on average
///   (0.61 responders ≥0.02), so the recurrent web was present in
///   structure but below threshold in effect. The tier is doubled to
///   0.10 — effective coupling 0.015 at COUPLING_SCALE=0.15 — so diffuse
///   modulatory influence actually propagates while staying well below
///   the homeostatic rate of 0.04.
/// - **GLU↔GABA is the strong E/I axis** (-0.30 GABA→GLU, +0.10 GLU→GABA).
///   This asymmetric negative feedback loop stabilizes excitation-inhibition
///   balance: GLU rises → drives GABA up (feedback inhibition) → GABA
///   suppresses GLU. This is the primary dynamic axis of the brain.
/// - **Cortisol and CRH have NO positive couplings from arousal chemicals.**
///   They are produced only by the HPA cascade (maturation-gated). The
///   coupling matrix only has suppressive feedback (SRT, GABA, OXY, END,
///   BDNF, ECB → CORT/CRH negative).
/// - **Peptides (OXY, END, VP) interact weakly** (0.10) — they are potent
///   but very low concentration (~10 pM oxytocin, ~5-15 fmol/mL endorphin).
/// - **BDNF is supported by monoamines** (especially SRT, +0.10, the
///   antidepressant mechanism) **and suppressed by cortisol** (-0.20).
/// - **All positive feedback loops are weak** (0.10) to prevent runaway
///   dynamics. With COUPLING_SCALE=0.15, effective coupling is 0.015,
///   well below the homeostatic rate of 0.04.
pub const DEFAULT_COUPLING_MATRIX: CouplingMatrix = [
    // DA  →  how others affect dopamine
    // END→DA (+0.10): endorphin disinhibition of DA (mu-opioid → GABA
    //   interneuron → DA disinhibition). The documented strong positive
    //   coupling for DA, appropriate for runner's high.
    // GABA→DA (-0.10): GABAergic inhibition of VTA DA neurons.
    // ADN→DA (0.00): adenosine's effect on dopamine is handled by the
    //   sleep pressure mechanism (level accumulation/clearance), not direct coupling.
    // MEL→DA (-0.10): sleep suppression of dopaminergic arousal.
    // CORT→DA (0.00): cortisol does not directly promote dopamine.
    // All other couplings weak (0.10) — volume transmission.
    [
        0.00, -0.10, 0.10, 0.10, -0.10, 0.10, 0.00, 0.10, 0.10, 0.10, 0.00, 0.10, 0.10, 0.00, 0.00,
        0.10, 0.00, -0.10,
    ],
    // SRT →  how others affect serotonin
    // BDNF→SRT (+0.10): the antidepressant positive feedback — SSRIs
    //   raise SRT → raise BDNF → raise SRT. Bounded by homeostatic forces.
    // CORT→SRT (-0.10): chronic stress depletes serotonin.
    // All other couplings weak (0.10) — volume transmission.
    [
        -0.10, 0.00, 0.10, 0.00, -0.10, 0.10, -0.10, 0.10, 0.10, 0.00, 0.00, 0.10, 0.00, 0.00,
        0.00, 0.00, 0.00, 0.00,
    ],
    // NE  →  how others affect norepinephrine
    // GABA→NE (-0.10): GABAergic inhibition of locus coeruleus.
    // Arousal mutual excitation (HIST, OX) kept weak (0.10) — these are
    //   parallel arousal systems, not a positive feedback chain.
    // OXY→NE (-0.10): social bonding calms noradrenergic arousal.
    // END→NE (-0.10): endorphin calming effect.
    // MEL→NE (-0.10): sleep suppression of noradrenergic arousal.
    [
        0.10, -0.10, 0.00, 0.10, -0.10, 0.10, 0.00, -0.10, -0.10, 0.10, 0.00, 0.10, 0.00, 0.00,
        0.00, 0.10, 0.10, -0.10,
    ],
    // ACh →  how others affect acetylcholine
    // GABA→ACh (-0.10): inhibition of cholinergic basal forebrain.
    // DA↔ACh (+0.10 each way): co-fluctuation at ~2 Hz (Howe et al., 2023).
    // OX→ACh (+0.10): orexin-driven cortical activation.
    // MEL→ACh (-0.10): sleep suppression of cholinergic arousal.
    [
        0.10, 0.00, 0.10, 0.00, -0.10, 0.10, 0.00, 0.00, 0.00, 0.10, 0.00, 0.10, 0.00, 0.00, 0.00,
        0.10, 0.00, -0.10,
    ],
    // GABA → how others affect GABA
    // GLU→GABA (+0.10): activity-driven feedback inhibition — when GLU
    //   rises, it drives GABAergic interneurons to fire, providing
    //   automatic gain control. This is the core E/I balance mechanism.
    // END→GABA (+0.10): endorphin promotes GABA (analgesic relaxation).
    // CORT→GABA (-0.10): stress disinhibition (cortisol suppresses GABA).
    // ADN→GABA (+0.10): sleep pressure promotes inhibition.
    // MEL→GABA (+0.10): sleep facilitation.
    // ECB→GABA (-0.10): depolarization-induced suppression of inhibition.
    [
        -0.10, 0.10, -0.10, -0.10, 0.00, 0.10, -0.10, 0.10, 0.10, -0.10, 0.10, 0.10, -0.10, 0.00,
        0.00, -0.10, -0.10, 0.10,
    ],
    // GLU →  how others affect glutamate
    // GABA→GLU (-0.30): THE primary inhibitory brake. This is the
    //   strongest coupling in the matrix, reflecting that GABA is the
    //   brain's main mechanism for controlling glutamatergic excitation.
    //   Glutamate is ~1000× more concentrated than monoamines; its
    //   regulation requires strong inhibition.
    // All other couplings weak (0.10) — modulatory, not driving.
    [
        0.10, -0.10, 0.10, 0.10, -0.30, 0.00, 0.00, -0.10, -0.10, 0.10, 0.00, 0.10, -0.10, 0.00,
        0.00, 0.10, 0.10, -0.10,
    ],
    // CORT → how others affect cortisol
    // ALL positive couplings removed. Cortisol is produced ONLY by the
    // HPA cascade (CRH→ACTH→CORT), which is maturation-gated (SHRP).
    // The coupling matrix only has suppressive feedback — the signals
    // that tell cortisol to stop (serotonin, GABA, oxytocin, endorphin,
    // BDNF, ECB). This prevents the death spiral where normal arousal
    // drives cortisol through the coupling matrix, bypassing the HPA gate.
    [
        0.00, -0.10, 0.00, 0.00, -0.15, 0.00, 0.00, -0.10, -0.10, 0.00, 0.00, -0.10, -0.10, 0.00,
        0.00, 0.00, 0.00, 0.00,
    ],
    // OXY →  how others affect oxytocin
    // CORT→OXY (-0.10): stress suppresses social bonding.
    // VP→OXY (+0.10): reciprocal social neuropeptide interaction.
    // END→OXY (+0.10): opioid-oxytocin interaction (weak to prevent
    //   mutual collapse feedback loop).
    // All other couplings weak (0.10) — volume transmission.
    [
        0.10, 0.10, -0.10, 0.00, 0.10, 0.00, -0.10, 0.00, 0.10, 0.00, 0.00, 0.10, 0.00, 0.10, 0.00,
        0.00, 0.00, 0.00,
    ],
    // END →  how others affect endorphin
    // CORT→END (-0.10): stress suppresses endogenous opioids.
    // OXY→END (+0.10): opioid-oxytocin interaction (weak).
    // GABA→END (+0.10): relaxation promotes endorphin.
    // GLU→END (-0.10): excitatory drive reduces endorphin.
    [
        0.10, 0.10, -0.10, 0.00, 0.10, -0.10, -0.10, 0.10, 0.00, 0.00, 0.00, 0.10, 0.00, 0.00,
        0.00, 0.00, 0.00, 0.00,
    ],
    // HIST → how others affect histamine
    // GABA→HIST (-0.10): inhibition of histaminergic tuberomammillary
    //   nucleus.
    // MEL→HIST (-0.10): sleep suppression of wake center.
    // Arousal mutual excitation (NE, OX) kept weak (0.10).
    [
        0.10, -0.10, 0.10, 0.10, -0.10, 0.10, 0.00, 0.00, -0.10, 0.00, 0.00, 0.00, 0.00, 0.00,
        0.00, 0.10, 0.00, -0.10,
    ],
    // ADN →  how others affect adenosine
    // Adenosine's interactions with arousal systems are handled by the
    // sleep pressure mechanism (level accumulation/clearance), NOT by the coupling
    // matrix. Only GABA (promotes sleep) and cortisol (stress-related
    // adenosine release) have direct coupling.
    // OX→ADN (0.00): orexin does not suppress adenosine. Adenosine is a
    //   metabolic byproduct of neural activity — orexin-driven arousal
    //   *builds* it (orexin neuron loss blunts the wake-time adenosine
    //   rise; Murillo-Rodriguez et al., Eur J Neurosci 2008). Orexin
    //   counteracts adenosine's *effect* at the receiving neurons — the
    //   flip-flop fight is downstream, not on the metabolite itself.
    [
        0.00, 0.00, 0.00, 0.00, 0.10, 0.00, 0.10, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00,
        0.00, 0.00, 0.00,
    ],
    // BDNF → how others affect BDNF
    // SRT→BDNF (+0.10): the antidepressant mechanism — serotonin is a
    //   primary BDNF supporter. SSRIs raise SRT → raise BDNF →
    //   neuroplasticity → depression recovery.
    // CORT→BDNF (-0.20): chronic stress suppresses BDNF — THE key
    //   mechanism by which stress impairs learning and memory.
    // All other couplings weak (0.10) — trophic support.
    [
        0.10, 0.10, 0.10, 0.10, 0.00, 0.10, -0.20, 0.10, 0.10, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00,
        0.00, 0.00, 0.00,
    ],
    // ECB → how others affect endocannabinoids
    // Endocannabinoids are synthesized on demand from postsynaptic
    // activity. DA (reward), GABA/GLU (neural activity), and cortisol
    // (stress dampening) all stimulate ECB release.
    [
        0.10, 0.00, 0.00, 0.00, 0.10, 0.10, 0.10, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00,
        0.00, 0.00, 0.00,
    ],
    // VP → how others affect vasopressin
    // OXY→VP (+0.10): reciprocal social neuropeptide bonding.
    // CORT→VP (+0.10): stress activates vasopressin (HPA co-activation).
    // EPI→VP (+0.10): sympathetic co-activation.
    [
        0.10, 0.00, 0.00, 0.00, 0.00, 0.00, 0.10, 0.10, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00,
        0.00, 0.10, 0.00,
    ],
    // CRH → how others affect CRH
    // ALL positive couplings removed. CRH is produced only by the stress
    // detection mechanism (emotional regulator) and the HPA cascade.
    // Only suppressive feedback: GABA, cortisol (negative feedback),
    // oxytocin, ECB.
    [
        0.00, 0.00, 0.00, 0.00, -0.10, 0.00, -0.10, -0.10, 0.00, 0.00, 0.00, 0.00, -0.10, 0.00,
        0.00, 0.00, 0.00, 0.00,
    ],
    // OX (orexin) → how others affect orexin
    // GABA→OX (-0.10): VLPO sleep-promoting neurons inhibit orexin.
    // ADN→OX (-0.10): sleep pressure inhibits orexin (the sleep switch).
    // Arousal mutual excitation (NE, HIST) kept weak (0.10).
    // DA→OX (0.00): dopamine does not directly promote orexin — the
    //   DA→OX→DA positive feedback loop caused runaway overstimulation.
    //   Orexin is driven by metabolic state, not reward.
    // SRT→OX (-0.10): serotonin promotes sleep onset.
    // MEL→OX (-0.10): melatonin pushes the sleep-wake switch toward sleep.
    // ECB→OX (-0.10): stress reduction.
    [
        0.00, -0.10, 0.10, 0.10, -0.10, 0.10, 0.00, 0.00, 0.00, 0.10, -0.10, 0.00, -0.10, 0.10,
        0.00, 0.00, 0.10, -0.10,
    ],
    // EPI (epinephrine) → how others affect epinephrine
    // ACh→EPI (+0.10): preganglionic cholinergic stimulation of adrenal
    //   medulla — the canonical strong coupling for EPI.
    // NE→EPI (+0.10): sympathetic chain.
    // CORT→EPI (+0.10): PNMT enzyme induction.
    // CRH→EPI (+0.10): sympathetic stress pathway.
    // OX→EPI (+0.10): sympathetic activation.
    [
        0.00, 0.00, 0.10, 0.10, -0.10, 0.10, 0.10, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.10, 0.10,
        0.10, 0.00, 0.00,
    ],
    // MEL (melatonin) → how others affect melatonin
    // Melatonin is primarily driven by the circadian oscillator (SCN).
    // Wake-promoting signals suppress melatonin: NE, cortisol, orexin.
    [
        0.00, 0.00, -0.10, 0.00, 0.00, 0.00, -0.10, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00,
        -0.10, 0.00, 0.00,
    ],
];

// ─────────────────────────────────────────────────────────────────
//  Full neurochemical vector
// ─────────────────────────────────────────────────────────────────

/// The complete neurochemical state: all chemicals, the coupling matrix,
/// cached effective levels, derived summary metrics, and the emergent
/// mental phase.
///
/// ## Layout (2416 bytes)
/// ```text
/// offset  field              type                    size
/// ------  -----              ----                    ----
///   0     chemicals          [Neurochemical; 18]    1008
///1008     coupling_matrix    [[f32;18]; 18]         1296
///2304    effective_levels   [f32; 18]                72
///2376    global_tone        f32                       4
///2380    arousal            f32                       4
///2384    valence            f32                       4
///2388    plasticity_gate    f32                       4
///2392    gaba_a_allosteric  f32                       4
///2396    bdnf_recovery_rate f32                       4
///2400    acth_level         f32                       4
///2404    circadian_phase    f32                       4
///2408    circadian_dt       f32                       4
///2412    emergent_phase     u8                        1
///2413    active_region      u8                        1
///2414    _pad               [u8; 2]                   2
/// ```
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NeurochemicalVector {
    /// Per-chemical dynamic state, indexed by `NeurochemicalId` discriminant.
    pub chemicals: [Neurochemical; NEUROCHEMICAL_COUNT],
    /// The coupling matrix — how each chemical influences each other.
    /// This is plastic: the dynamics engine may modify it over time
    /// (metaplasticity).
    pub coupling_matrix: CouplingMatrix,
    /// Cached effective levels (level × receptor_sensitivity ×
    /// desensitization × internalization, plus phasic boost for DA/SRT).
    /// Recomputed by [`recompute_derived`].
    pub effective_levels: [f32; NEUROCHEMICAL_COUNT],
    /// Overall affective tone — weighted mean of effective levels.
    pub global_tone: f32,
    /// Arousal axis [0,1]: high = alert, low = drowsy.
    pub arousal: f32,
    /// Valence axis [-1,+1]: positive = good, negative = bad.
    pub valence: f32,
    /// Plasticity gate [0,1]: how capable the system is of forming
    /// new memories right now. Derived from BDNF and cortisol.
    /// High BDNF + low cortisol = high plasticity.
    /// Low BDNF or high cortisol = low plasticity.
    pub plasticity_gate: f32,
    /// GABA-A allosteric modulation factor [0.0, 1.0].
    /// When > 0, enhances GABA sensitivity (benzodiazepine-like effect).
    /// The effective GABA level is multiplied by (1 + this * 0.5).
    /// This field is reserved for future IPC-driven pharmacological
    /// modulation (e.g., simulating benzodiazepine administration).
    /// It is not currently driven by any daemon dynamics — the Python
    /// cognitive mind boosts GABA directly via impulses instead.
    pub gaba_a_allosteric: f32,
    /// BDNF recovery rate after stress. This field is a schema-reserved
    /// placeholder — the actual rate used by the dynamics comes from
    /// `NeuroTickParams::bdnf_recovery_rate`, not this vector field.
    /// Kept in the schema for backward compatibility and future
    /// per-chemical recovery rate customization.
    pub bdnf_recovery_rate: f32,
    /// ACTH (adrenocorticotropic hormone) plasma concentration, nM.
    /// Intermediate in the HPA axis cascade: CRH → ACTH → cortisol.
    /// CRH drives ACTH production with a delay; ACTH drives cortisol
    /// release with a delay; cortisol provides negative feedback to CRH.
    /// This replaces direct cortisol manipulation with a biologically
    /// accurate cascade through the pituitary intermediate.
    ///
    /// Stored in nanomolar; the normalized level the cascade math is
    /// calibrated in is `acth / ACTH_SPAN_NM` (see [`ACTH_SPAN_NM`]).
    pub acth: f32,
    /// Circadian phase [0.0, 1.0) representing time of day in the
    /// suprachiasmatic nucleus (SCN) oscillator. 0.0 = midnight,
    /// 0.25 = 6am, 0.5 = noon, 0.75 = 6pm. This drives melatonin
    /// secretion and circadian modulation of all chemical baselines.
    /// The phase advances by `circadian_dt` each integration step, wrapping at 1.0.
    pub circadian_phase: f32,
    /// Rate of circadian phase advance per 100 ms integration step. At
    /// the 10 Hz step rate with a 24h period, this is
    /// 1.0 / (24 * 3600 * 10) ≈ 0.00000116. For
    /// compressed-time testing, a larger value can be used.
    pub circadian_dt: f32,
    /// The emergent mental phase, derived from the neurochemical state.
    /// This is a read-only computed field — see [`MentalPhase`].
    pub emergent_phase: u8,
    /// Active brain region for region-specific coupling.
    /// 0 = default, 1 = striatum, 2 = pfc (prefrontal cortex).
    /// Controls the serotonin→dopamine coupling path.
    /// Not settable over IPC: no protocol command writes it, and
    /// `set_active_region()` has no callers. It stays at `Default`
    /// unless something calls that setter directly.
    pub active_region: u8,
    /// Alignment padding to reach 2416 bytes.
    pub _pad: [u8; 2],
}

impl NeurochemicalVector {
    /// Initialise all chemicals at default baselines with the default
    /// coupling matrix.
    pub fn new(now_ms: u64) -> Self {
        let mut chemicals = [Neurochemical {
            last_shift_at: 0,
            concentration: 0.0,
            baseline: 0.0,
            receptor_sensitivity: 0.0,
            velocity: 0.0,
            receptor_subtypes: [0.0; 2],
            desensitization_factor: 0.0,
            internalization_factor: 0.0,
            tonic: 0.0,
            phasic: 0.0,
            vesicular_pool: 0.0,
            id: 0,
            _pad: [0; 3],
        }; NEUROCHEMICAL_COUNT];

        for (i, chem_id) in NeurochemicalId::all().into_iter().enumerate() {
            chemicals[i] = Neurochemical::new(chem_id, now_ms);
        }

        let mut vec = Self {
            chemicals,
            coupling_matrix: DEFAULT_COUPLING_MATRIX,
            effective_levels: [0.0; NEUROCHEMICAL_COUNT],
            global_tone: 0.0,
            arousal: 0.0,
            valence: 0.0,
            plasticity_gate: 0.0,
            gaba_a_allosteric: 0.0,
            bdnf_recovery_rate: 0.005,
            acth: ACTH_REST_NM,
            // Placeholder phase (~07:12, early morning) for direct
            // construction (tests, tools). The production birth path
            // (`MmapState::create`) anchors this to the wall clock via
            // `set_circadian_phase` — see `local_phase_of_day` there.
            circadian_phase: 0.3,
            circadian_dt: 1.0 / (24.0 * 3600.0 * 10.0), // 24h in 100 ms steps
            emergent_phase: MentalPhase::Active as u8,
            active_region: 0, // default
            // _pad[0] is the units encoding version: every pre-molar
            // binary wrote zeros here, so 0 unambiguously means
            // "normalized [0,1] levels" and 1 means "molar nM".
            _pad: [UNITS_MOLAR_NM, 0],
        };
        vec.recompute_derived();
        vec
    }

    // ─── Accessors ───────────────────────────────────────────────

    /// Apply an impulse to a named chemical, enforcing per-chemical
    /// maximum caps. This is the preferred entry point for external
    /// impulses (IPC, interoception, dyadic model, active inference)
    /// because it prevents cortisol/NE from exceeding their safe
    /// maximums between ticks. The per-chemical `ChemicalState::apply_impulse`
    /// clamps to `[0, 1]` generically; this wrapper additionally
    /// enforces `cortisol_max` and `ne_max` after the impulse.
    ///
    /// The caps are read from `NeuroTickParams::DEFAULT` since impulse
    /// entry points don't have access to the current tick's params.
    /// The `tick_with_params` hard clamps will re-enforce with the
    /// actual params values, so this is a defense-in-depth transient
    /// cap, not the authoritative one.
    ///
    /// # Adenosine is one-way
    ///
    /// Adenosine is Process S: its level is the organism's memory of
    /// time spent awake, and only the dedicated mechanism may reduce
    /// it (glymphatic clearance during sleep, offline rest). External
    /// impulses may *add* pressure — the mind's heartbeat reports
    /// metabolic work that way — but no impulse may subtract it. A
    /// periodic "stay alert" or post-wake "purge" impulse cannot tell
    /// coupling drift from genuine wake-time accumulation, so it
    /// erases both: at −0.02/8 s the drain outruns the ~0.055/h
    /// accumulation rate two orders of magnitude over, pinning the
    /// level at its floor and leaving every NREM episode staged N1.
    /// Tiredness is resisted through the alerting transmitters (ACh,
    /// histamine, NE, orexin), never by editing the homeostat.
    pub fn apply_impulse_capped(&mut self, id: NeurochemicalId, magnitude: f32, now_ms: u64) {
        if id == NeurochemicalId::Adenosine && magnitude < 0.0 {
            return;
        }
        if let Some(chem) = self.get_mut(id) {
            chem.apply_impulse(magnitude, now_ms);
        }
        // Enforce per-chemical caps for stress/arousal hormones.
        // These match NeuroTickParams::DEFAULT.cortisol_max / ne_max —
        // normalized level-equivalents, converted through each
        // chemical's molar span. The tick-level hard clamp in
        // tick_with_params will re-enforce with the actual params, so
        // this is defense-in-depth.
        match id {
            NeurochemicalId::Cortisol => {
                if let Some(chem) = self.get_mut(id) {
                    let capped =
                        crate::state::sanitize::finite_clamp(chem.level_equiv(), 0.0, 0.80);
                    chem.set_level_equiv(capped);
                }
            }
            NeurochemicalId::Norepinephrine => {
                if let Some(chem) = self.get_mut(id) {
                    let capped =
                        crate::state::sanitize::finite_clamp(chem.level_equiv(), 0.0, 0.90);
                    chem.set_level_equiv(capped);
                }
            }
            _ => {}
        }
    }

    /// Units encoding version of this vector's chemical fields.
    ///
    /// [`UNITS_LEGACY_NORMALIZED`] (0): concentrations, baselines,
    /// tonic/phasic, velocity, and ACTH are normalized `[0,1]`-style
    /// values — every file written before the molar conversion.
    /// [`UNITS_MOLAR_NM`] (1): the same fields are nanomolar
    /// concentrations (nM) and nM/s. Stored in `_pad[0]`, inside the
    /// CRC-covered region, so the file declares its own units.
    #[inline]
    pub fn units_version(&self) -> u8 {
        self._pad[0]
    }

    /// Record the units encoding version (see [`Self::units_version`]).
    #[inline]
    pub fn set_units_version(&mut self, version: u8) {
        self._pad[0] = version;
    }

    /// ACTH's normalized level-equivalent — `acth_nM / ACTH_SPAN_NM`,
    /// the units the HPA cascade gains were calibrated in.
    #[inline]
    pub fn acth_equiv(&self) -> f32 {
        self.acth / ACTH_SPAN_NM
    }

    /// Set ACTH from a normalized level-equivalent (stores nM).
    #[inline]
    pub fn set_acth_equiv(&mut self, equiv: f32) {
        self.acth = equiv * ACTH_SPAN_NM;
    }

    /// Migrate legacy normalized `[0,1]` chemical fields to molar nM.
    ///
    /// Every pre-molar file stored `concentration`, `baseline`,
    /// `tonic`, `phasic`, `velocity`, and `acth` as normalized
    /// level-equivalents (with the field names `level`,
    /// `tonic_level`, `phasic_level`, `acth_level`). The affine map in
    /// [`ChemicalSpec`] converts each exactly: `nm = offset + equiv ·
    /// span`, `velocity_nm_s = velocity_equiv · span`, `acth_nM =
    /// acth_equiv · ACTH_SPAN_NM`. Idempotent guard: only runs when
    /// [`units_version`](Self::units_version) is
    /// [`UNITS_LEGACY_NORMALIZED`]; stamps [`UNITS_MOLAR_NM`] after.
    pub fn migrate_neuro_units(&mut self) {
        if self.units_version() != UNITS_LEGACY_NORMALIZED {
            return;
        }
        for chem in &mut self.chemicals {
            let spec = chem.spec();
            // Legacy fields held normalized values in the same
            // offsets; read them as equivs, then overwrite with nM.
            let level_e = chem.concentration;
            let baseline_e = chem.baseline;
            let tonic_e = chem.tonic;
            let phasic_e = chem.phasic;
            let velocity_e = chem.velocity;
            chem.set_level_equiv(level_e);
            chem.set_baseline_equiv(baseline_e);
            chem.set_tonic_equiv(tonic_e);
            chem.set_phasic_equiv(phasic_e);
            chem.velocity = velocity_e * spec.span_nm;
        }
        self.acth *= ACTH_SPAN_NM;
        self.set_units_version(UNITS_MOLAR_NM);
    }

    /// Get a chemical by ID, mutably.
    pub fn get_mut(&mut self, id: NeurochemicalId) -> Option<&mut Neurochemical> {
        let idx = id as usize;
        if idx < NEUROCHEMICAL_COUNT && self.chemicals[idx].id == id as u8 {
            Some(&mut self.chemicals[idx])
        } else {
            None
        }
    }

    /// Get a chemical by array index, mutably, **without** checking the
    /// `id` field.
    ///
    /// This is the correct accessor for schema migration: when an older
    /// binary zeroed a chemical slot, its `id` field is `0` (Dopamine's
    /// discriminant), not the expected `NeurochemicalId`. The
    /// [`get_mut`](Self::get_mut) id-guard would return `None` for such
    /// slots, leaving them uninitialised. This method bypasses the
    /// id-guard and trusts the caller's index, which is safe because
    /// `NeurochemicalId` is `#[repr(u8)]` with stable discriminants and
    /// the `chemicals` array is ordered by discriminant — so
    /// `id as usize` is always the correct array position.
    ///
    /// # Safety (invariant)
    ///
    /// The caller must ensure `idx < NEUROCHEMICAL_COUNT`. This is
    /// guaranteed when `idx` is derived from a valid
    /// `NeurochemicalId as usize`.
    pub fn get_mut_by_index(&mut self, idx: usize) -> Option<&mut Neurochemical> {
        if idx < NEUROCHEMICAL_COUNT {
            Some(&mut self.chemicals[idx])
        } else {
            None
        }
    }

    /// Get a chemical by ID.
    pub fn get(&self, id: NeurochemicalId) -> Option<&Neurochemical> {
        let idx = id as usize;
        if idx < NEUROCHEMICAL_COUNT && self.chemicals[idx].id == id as u8 {
            Some(&self.chemicals[idx])
        } else {
            None
        }
    }

    /// Get the effective level of a chemical (level × sensitivity ×
    /// desensitization × internalization), including phasic boosts for
    /// dopamine and serotonin and allosteric modulation for GABA.
    ///
    /// This must produce the same value as
    /// `self.effective_levels[id as usize]` after
    /// [`recompute_derived`](Self::recompute_derived) has been called.
    /// Previously this method omitted the phasic boost for DA and SRT,
    /// causing [`sync_neurochemistry_to_state`](super::core_state::GenesisCoreState::sync_neurochemistry_to_state)
    /// — which drives memory gating weights — to miss reward burst
    /// (DA phasic → D1) and excitatory serotonin (SRT phasic → 5-HT2A)
    /// signals that the coupling matrix and arousal/valence equations
    /// already saw via `effective_levels[]`.
    pub fn effective(&self, id: NeurochemicalId) -> f32 {
        let chem = match self.get(id) {
            Some(c) => c,
            None => return 0.0,
        };
        let base = chem.subtype_effective_level();
        // Phasic contribution in level-equivalents: `phasic` is a
        // concentration (nM), the boost is a signal quantity.
        let phasic_eq = chem.phasic_equiv();
        match id {
            NeurochemicalId::GABA => {
                // Allosteric modulation: benzodiazepine-like enhancement
                // of GABA-A sensitivity. When gaba_a_allosteric > 0,
                // GABA's effective level is multiplied by (1 + allosteric * 0.5).
                crate::state::sanitize::finite_clamp(
                    base * (1.0 + self.gaba_a_allosteric * 0.5),
                    0.0,
                    2.0,
                )
            }
            NeurochemicalId::Dopamine => {
                // Phasic burst activates low-affinity D1 (excitatory)
                // receptors, adding signaling beyond the tonic baseline.
                let d1_weight = chem.receptor_subtypes[0];
                crate::state::sanitize::finite_clamp(base + phasic_eq * d1_weight * 0.3, 0.0, 2.0)
            }
            NeurochemicalId::Serotonin => {
                // Phasic burst activates low-affinity 5-HT2A (excitatory)
                // receptors, adding signaling beyond the tonic baseline.
                let ht2a_weight = chem.receptor_subtypes[1];
                crate::state::sanitize::finite_clamp(base + phasic_eq * ht2a_weight * 0.2, 0.0, 2.0)
            }
            _ => base,
        }
    }

    /// Collect the homeostatic baseline levels of all chemicals as an
    /// array. These are the set-points the system's active-inference
    /// layer tries to drive the effective levels toward — distinct from
    /// the *predicted* next state (which is where the generative model
    /// expects the system to go, not where it *should* go). Using
    /// baselines as the policy-evaluation target is what makes policy
    /// selection homeostatic rather than self-fulfilling.
    pub fn baseline_levels(&self) -> [f32; NEUROCHEMICAL_COUNT] {
        let mut baselines = [0.0f32; NEUROCHEMICAL_COUNT];
        #[allow(clippy::needless_range_loop, reason = "i indexes multiple arrays")]
        for i in 0..NEUROCHEMICAL_COUNT {
            baselines[i] = self.chemicals[i].baseline_equiv();
        }
        baselines
    }

    /// Get the active brain region.
    pub fn active_region(&self) -> ActiveRegion {
        ActiveRegion::from_u8(self.active_region)
    }

    /// Set the active brain region for region-specific coupling.
    pub fn set_active_region(&mut self, region: ActiveRegion) {
        self.active_region = region as u8;
    }

    /// Get the current circadian phase [0.0, 1.0).
    pub fn circadian_phase(&self) -> f32 {
        self.circadian_phase
    }

    /// Set the circadian phase (e.g., for testing or zeitgeber shifts).
    pub fn set_circadian_phase(&mut self, phase: f32) {
        self.circadian_phase = phase.rem_euclid(1.0);
    }

    /// Compute the melatonin secretion factor [0.0, 1.0] from the
    /// circadian phase. Melatonin is high during the biological night,
    /// with a sharp evening onset, a nocturnal plateau, and a sharp
    /// morning offset (Arendt, 1998; Benloucif et al., 2005).
    ///
    /// The new profile replaces the old symmetric Gaussian with a
    /// piecewise smoothstep model:
    /// - Day (0.30–0.70): melatonin is essentially 0.
    /// - Evening onset (0.70–0.85): melatonin rises from 0 to 1.
    /// - Biological night (0.85–0.15, wrap): melatonin stays at 1.
    /// - Morning offset (0.15–0.30): melatonin falls from 1 to 0.
    ///
    /// Example values:
    /// - Phase 0.0 (midnight): 1.0
    /// - Phase 0.10 (02:24): 1.0
    /// - Phase 0.20 (04:48): ~0.74
    /// - Phase 0.25 (06:00): ~0.26
    /// - Phase 0.30 (07:12): 0.0
    /// - Phase 0.70 (16:48): 0.0
    /// - Phase 0.80 (19:12): ~0.26
    /// - Phase 0.90 (21:36): ~0.74
    pub fn melatonin_factor(&self) -> f32 {
        let phase = self.circadian_phase;
        // Hermite smoothstep for sharp but continuous transitions.
        let smoothstep = |t: f32| -> f32 {
            if t <= 0.0 {
                0.0
            } else if t >= 1.0 {
                1.0
            } else {
                t * t * (3.0 - 2.0 * t)
            }
        };

        if (0.70..0.85).contains(&phase) {
            // Evening onset: rise over ~3.6 hours
            smoothstep((phase - 0.70) / 0.15)
        } else if !(0.15..0.85).contains(&phase) {
            // Biological night: plateau
            1.0
        } else if (0.15..0.30).contains(&phase) {
            // Morning offset: fall over ~3.6 hours
            1.0 - smoothstep((phase - 0.15) / 0.15)
        } else {
            // Day: suppressed
            0.0
        }
    }

    /// Basal HPA-axis drive from the circadian phase, range [0.2, 1.0].
    ///
    /// Cortisol is not a stress-only signal: the SCN drives tonic HPA
    /// secretion with a marked circadian profile (SCN → PVN → adrenal;
    /// Buijs et al., 1993/1999). The rhythm is endogenous — it persists
    /// under constant conditions and is only modestly suppressed by
    /// sleep itself — so it is read from `circadian_phase`, not from
    /// the sleep state (Weitzman et al., 1971; Scheer et al., 2009;
    /// Wehr et al., 2001).
    ///
    /// Profile (phase convention matches `melatonin_factor`:
    /// 0.0 = midnight, day spans 0.30–0.70):
    /// - 0.00–0.125 (00:00–03:00): nadir — low but nonzero. Basal
    ///   glucocorticoid tone is required for normal function and for
    ///   receptor resensitization; a zero floor is pathology, not rest.
    /// - 0.125–0.375 (03:00–09:00): steep anticipatory rise, peaking
    ///   near habitual wake — the morning surge region.
    /// - 0.375–0.60 (09:00–14:24): decline toward the quiescent tail.
    /// - 0.60–1.00 (14:24–24:00): slow tail back to the nadir.
    ///
    /// This factor scales [`HPA_BASAL_DRIVE`] into the ACTH target, so
    /// the basal level is an emergent production/clearance equilibrium
    /// through the real cascade — not a baseline override. (An earlier
    /// attempt modulated the cortisol *baseline* directly, which
    /// fought the cascade's clearance and was removed; secretion-side
    /// drive preserves the cascade.)
    pub fn hpa_circadian_factor(&self) -> f32 {
        let phase = self.circadian_phase;
        // Hermite smoothstep for smooth but continuous transitions.
        let smoothstep = |t: f32| -> f32 {
            let t = t.clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        const NADIR: f32 = 0.2;
        const TAIL: f32 = 0.35;
        if phase < 0.125 {
            NADIR
        } else if phase < 0.375 {
            // Pre-waking surge: 03:00–09:00
            NADIR + (1.0 - NADIR) * smoothstep((phase - 0.125) / 0.25)
        } else if phase < 0.60 {
            // Morning decline: 09:00–14:24
            1.0 - (1.0 - TAIL) * smoothstep((phase - 0.375) / 0.225)
        } else {
            // Quiescent tail: 14:24–24:00
            TAIL - (TAIL - NADIR) * smoothstep((phase - 0.60) / 0.40)
        }
    }

    /// Circadian baseline modifier for a given chemical.
    ///
    /// Returns a multiplicative factor that modulates the homeostatic
    /// baseline based on the circadian phase. This captures diurnal
    /// rhythms in neurotransmitter and hormone levels:
    ///
    /// - **Cortisol**: NO baseline modulation — the cortisol circadian
    ///   rhythm is real (SCN-driven, persists without a sleep cycle),
    ///   but it belongs on the *secretion* side: `hpa_circadian_factor`
    ///   scales a basal ACTH drive in the HPA step so the rhythm emerges
    ///   from the production/clearance equilibrium. Modulating the
    ///   baseline here created a constant floor that fought the
    ///   cascade's clearance and was removed. Returns 1.0.
    /// - **Dopamine**: daytime elevation. Slightly higher during the day,
    ///   peaking around noon.
    ///   Modulation: `1.0 + 0.15 * sin(2π * (phase - 0.25))`
    /// - **Serotonin**: precursor to melatonin. Reduced at night when
    ///   melatonin production is high (biochemical conversion).
    ///   Modulation: `1.0 - 0.10 * melatonin_factor`
    /// - **Histamine**: daytime elevation (promotes wakefulness),
    ///   peaking around noon.
    ///   Modulation: `1.0 + 0.20 * sin(2π * (phase - 0.25))`
    /// - **Melatonin**: driven by the circadian oscillator directly
    ///   (handled by melatonin secretion, not baseline modulation).
    ///   Returns 1.0 here — the oscillator handles it.
    /// - All other chemicals: 1.0 (no circadian modulation).
    pub fn circadian_baseline_modifier(&self, id: NeurochemicalId) -> f32 {
        let phase = self.circadian_phase;
        let two_pi = 2.0 * core::f32::consts::PI;
        match id {
            // Cortisol: NO baseline modulation. The circadian rhythm
            // is driven on the secretion side — `hpa_circadian_factor`
            // scales the basal ACTH drive, so cortisol's daily profile
            // emerges from the production/clearance equilibrium. A
            // baseline modifier here created a constant floor that
            // suppressed BDNF and blocked learning.
            NeurochemicalId::Dopamine => {
                // Daytime elevation: sin peaks at noon (phase 0.5)
                1.0 + 0.15 * (two_pi * (phase - 0.25)).sin()
            }
            NeurochemicalId::Serotonin => {
                // Serotonin is converted to melatonin at night
                let mel_fac = self.melatonin_factor();
                1.0 - 0.10 * mel_fac
            }
            NeurochemicalId::Histamine => {
                // Daytime elevation: promotes wakefulness
                // Melatonin attenuates the circadian drive to the
                // wake-promoting histamine system, which is the
                // documented mechanism: melatonin "acts at the SCN to
                // attenuate the wake-promoting signal of the circadian
                // clock, thus promoting sleep" (Liu et al. 1997), and
                // its sleep effect is "mostly ascribed to the circadian
                // component of sleep regulation" rather than to
                // relieving homeostatic pressure (Arbon et al. 2015 via
                // Zisapel 2018). Melatonin previously instead lowered
                // the homeostatic adenosine threshold, which both
                // misassigned the mechanism and let a circadian signal
                // drive Process S.
                let mel = self.chemicals[NeurochemicalId::Melatonin as usize].level_equiv();
                1.0 + 0.20 * (two_pi * (phase - 0.25)).sin() * (1.0 - 0.7 * mel)
            }
            // Melatonin is driven by the oscillator, not baseline modulation
            _ => 1.0,
        }
    }

    // ─── Derived computation ─────────────────────────────────────

    /// Recompute all derived fields: effective levels, summary metrics,
    /// plasticity gate, and emergent phase.
    ///
    /// This must be called after any change to chemical levels or
    /// receptor sensitivities, and after every dynamics tick.
    fn recompute_derived_with_dt(&mut self, dt_scale: f32, network: Option<NetworkLevels>) {
        // Effective levels — for GABA, apply allosteric modulation.
        // For DA and SRT, add a phasic boost: phasic bursts activate
        // low-affinity receptors (D1 for DA, 5-HT2A for SRT) that
        // increase effective signaling beyond the tonic baseline.
        for (i, chem) in self.chemicals.iter().enumerate() {
            let id = NeurochemicalId::from_u8(chem.id);
            let base = match id {
                NeurochemicalId::GABA => {
                    let b = chem.subtype_effective_level();
                    crate::state::sanitize::finite_clamp(
                        b * (1.0 + self.gaba_a_allosteric * 0.5),
                        0.0,
                        2.0,
                    )
                }
                _ => chem.subtype_effective_level(),
            };
            // Phasic boost: for DA, phasic activates D1 (excitatory);
            // for SRT, phasic activates 5-HT2A (excitatory).
            // The boost is proportional to phasic_level × subtype weight.
            self.effective_levels[i] = match id {
                NeurochemicalId::Dopamine => {
                    let d1_weight = chem.receptor_subtypes[0];
                    crate::state::sanitize::finite_clamp(
                        base + chem.phasic_equiv() * d1_weight * 0.3,
                        0.0,
                        2.0,
                    )
                }
                NeurochemicalId::Serotonin => {
                    let ht2a_weight = chem.receptor_subtypes[1];
                    crate::state::sanitize::finite_clamp(
                        base + chem.phasic_equiv() * ht2a_weight * 0.2,
                        0.0,
                        2.0,
                    )
                }
                _ => base,
            };
        }

        let eff = |id: NeurochemicalId| -> f32 { self.effective_levels[id as usize] };

        // Arousal equation with orexin, epinephrine, and bistable flip-flop.
        //
        // The brain's sleep-wake system is a bistable flip-flop:
        // - Arousal promoters (orexin, histamine, NE, DA, ACh, EPI) push UP
        // - Sleep promoters (GABA, adenosine) push DOWN
        // - Orexin is the key stabilizer of the flip-flop (mutual excitation
        //   with histamine and NE, mutual inhibition with sleep promoters)
        //
        // The bistable property means the system tends to be either fully
        // awake or fully asleep, with rapid transitions between states.
        // We model this with hysteresis: when already awake, it takes
        // stronger sleep pressure to transition to sleep, and vice versa.
        //
        // Weights (arousal promoters):
        // - NE: 0.20 (vigilance)
        // - Histamine: 0.15 (wake maintenance)
        // - DA: 0.15 (reward-driven alertness)
        // - ACh: 0.15 (cortical activation)
        // - Orexin: 0.20 (major arousal stabilizer)
        // - Epinephrine: 0.10 (fast stress arousal)
        // Weights (sleep promoters):
        // - GABA: 0.25 (primary inhibitory — toned down from 0.30
        //   because GABA's baseline (0.50) is high even during
        //   wakefulness; at 0.30 the sleep promoters (0.315) exceeded
        //   the arousal promoters (0.285) at baseline, making the
        //   Wilson-Cowan equilibrium dip to ~0.26 at night — barely
        //   above the delta threshold (0.25), leaving Genesis stuck in
        //   delta after waking. At 0.25 the baseline equilibrium is
        //   ~0.33 (theta), and sleep is still maintained because
        //   adenosine (weight 0.65) dominates the sleep drive.)
        // - Adenosine: 0.65 (sleep pressure — weighted more than GABA
        //   because adenosine is the primary homeostatic sleep drive)
        let ne = eff(NeurochemicalId::Norepinephrine);
        let hist = eff(NeurochemicalId::Histamine);
        let da = eff(NeurochemicalId::Dopamine);
        let ach = eff(NeurochemicalId::Acetylcholine);
        let gaba = eff(NeurochemicalId::GABA);
        let adn = eff(NeurochemicalId::Adenosine);
        let orexin = eff(NeurochemicalId::Orexin);

        // Circadian wake drive (Process C in the two-process model of
        // sleep, Borbély 1982). The SCN provides a wake-promoting signal
        // that counteracts homeostatic sleep pressure (adenosine) during
        // the day. Without this, the system has Process S (adenosine
        // accumulation) but no Process C, so it cannot maintain
        // wakefulness during the day even with healthy neurochemicals.
        //
        // The drive follows a sinusoidal rhythm that peaks at midday
        // (phase 0.5) and is near zero during the biological night.
        // It is scaled by 0.30 so that at peak it contributes +0.30 to
        // net_drive — enough to counteract moderate adenosine levels
        // during the day while still allowing high sleep pressure or
        // nighttime melatonin to overcome it.
        let circadian_wake = 0.30
            * (1.0 + (core::f32::consts::PI * 2.0 * (self.circadian_phase - 0.25)).sin())
            / 2.0;
        let epi = eff(NeurochemicalId::Epinephrine);

        let arousal_promoters =
            ne * 0.20 + hist * 0.15 + da * 0.15 + ach * 0.15 + orexin * 0.20 + epi * 0.10;
        // Melatonin is a hormonal sleep-promoter (MT1/MT2 receptor
        // activation) and supplements the direct GABA/adenosine sleep
        // drive, especially at the circadian night.
        let mel = eff(NeurochemicalId::Melatonin);
        let sleep_promoters = gaba * 0.25 + adn * 0.65 + mel * 0.35;

        // Graded arousal readout driven by neurochemical balance.
        //
        // The brain's sleep-wake system is a bistable flip-flop with two
        // mutually inhibiting populations: wake-active neurons (orexin,
        // histamine, NE) and sleep-active neurons (VLPO GABA, adenosine).
        // This equation is the *readout* of that competition, not the
        // switch itself:
        //
        //   a(t+1) = sigmoid(gain * (net_drive + se(a)))
        //   net_drive = promoters - sleep_promoters + circadian_wake
        //   se(a) = WC_SELF_EXCITATION * tanh(SLOPE * (a - 0.5))        //
        // It was originally written as an unbounded Wilson-Cowan
        // oscillator with a large linear self-excitation, on the theory
        // that the resulting bistability *was* the sleep-wake switch.
        // Solving the fixed-point equation showed that was not what it
        // did: the loop gain cleared the bistability threshold by only
        // 2.5%, which made the readout a knife-edge switch between
        // ~0.10 and ~0.90 with no moderate wake state in between. Since
        // resting `net_drive` is slightly positive (the circadian wake
        // drive contributes up to +0.30), Genesis locked near 0.9 while
        // idle and never came down. See `WC_SELF_EXCITATION`.
        //
        // Bounding the self-excitation with `tanh` keeps a mild
        // self-centering tendency — deviations from mid-arousal are
        // damped rather than amplified — while leaving the response
        // monotone and graded in chemistry. Sleep-wake switching is
        // handled by the `MentalPhase` thresholds and by the
        // network-driven arousal target below, which follows the
        // sleep-wake network's populations once a sleep stage is
        // entered and so provides far stronger hysteresis than a soft
        // feedback term ever did.
        //
        // (Wilson & Cowan, 1972; Saper, Chou & Scammell, 2005)
        let current_arousal = self.arousal;
        let net_drive = arousal_promoters - sleep_promoters + circadian_wake;
        let self_excitation =
            WC_SELF_EXCITATION * ((current_arousal - 0.5) * WC_SELF_EXCITATION_SLOPE).tanh();
        let total_input = (net_drive + self_excitation) * AROUSAL_GAIN;
        // Sigmoid with overflow protection: for |x| > 20, exp(-x) is
        // either ~0 or ~5e9, so we clamp to avoid NaN from overflow.
        let sigmoid = |x: f32| -> f32 {
            if x > 20.0 {
                1.0
            } else if x < -20.0 {
                0.0
            } else {
                1.0 / (1.0 + (-x).exp())
            }
        };
        // With the sleep-wake network present, cortical arousal is set by its
        // populations: LC for waking activation, REM-on for the REM activation
        // that the desynchronized EEG shows. The coefficients put NREM, REM and
        // waking at about 0.21, 0.44 and 0.65 (the NREM and REM bands the
        // scripted clamps used to enforce). Those bands were never sourced, so
        // the REM level is open: it should be checked against an EEG reference.
        // Without the network, the Wilson-Cowan equation is used, unchanged.
        let arousal_target = match network {
            Some(net) => crate::state::sanitize::finite_clamp(
                0.12 + 0.55 * net.lc + 0.25 * net.rem,
                0.0,
                1.0,
            ),
            None => crate::state::sanitize::finite_clamp(sigmoid(total_input), 0.0, 1.0),
        };
        // Exponential approach toward the target for time-invariance.
        // The previous `dt_scale.min(1.0)` factor was not
        // time-invariant: at 5 Hz (dt_scale=2) arousal fully replaced
        // the target every tick (no inertia), while at 20 Hz
        // (dt_scale=0.5) it only moved halfway. The exponential form
        // `1 - exp(-lambda * dt)` gives the same step response
        // regardless of tick rate. `lambda = 10` matches the original
        // 10 Hz behavior where `dt_scale = 1.0` → factor ≈ 0.632.
        // `dt = dt_scale * DT` (seconds per tick).
        let dt_seconds = dt_scale * DT;
        let arousal_alpha = 1.0 - (-10.0_f32 * dt_seconds).exp();
        self.arousal += (arousal_target - self.arousal) * arousal_alpha;
        self.arousal = crate::state::sanitize::finite_clamp(self.arousal, 0.0, 1.0);

        // Arousal is not clamped to a sleep-stage range. The sleep-wake
        // network drives the chemistry that sets arousal (LC and REM-on set
        // norepinephrine and acetylcholine; VLPO sets GABA), so arousal in
        // NREM and REM comes out of those levels, not from fixed caps.
        // Valence equation — neuroscientifically grounded.
        //
        // Positive contributors:
        // - DA (reward, wanting): 0.25
        // - Serotonin (mood stability): 0.25
        // - Oxytocin (social bonding, trust): 0.10
        // - Endorphin (euphoria, pleasure): 0.15
        // - NE (noradrenergic arousal affects mood): 0.10
        //
        // Negative contributors:
        // - Cortisol (stress, distress): -0.35
        // - Glutamate excess (too much → agitation): -0.15
        //   (only applies when glutamate > 0.70, modeling excitotoxicity-
        //   adjacent agitation from excess excitatory drive)
        //
        // Nonlinear interaction:
        // - DA × SRT synergy: 0.10 × DA × SRT
        //   (dopamine and serotonin synergize for positive mood —
        //   when both are high, valence is more positive than the
        //   linear sum would predict, modeling the "balanced mood"
        //   state where reward and mood stability co-occur)
        let da = eff(NeurochemicalId::Dopamine);
        let srt = eff(NeurochemicalId::Serotonin);
        let oxy = eff(NeurochemicalId::Oxytocin);
        let end = eff(NeurochemicalId::Endorphin);
        let cort = eff(NeurochemicalId::Cortisol);
        let glu = eff(NeurochemicalId::Glutamate);
        let ne = eff(NeurochemicalId::Norepinephrine);

        let glu_excess = (glu - 0.70).max(0.0);
        let da_srt_synergy = da * srt * 0.10;
        // Cortisol's valence drag and plasticity suppression are written
        // for a hormone on its full [0, 1] range; the substrate's
        // reachable envelope is ~0.02–0.08, so the effects are scaled by
        // the fraction of that envelope in use (see CORTISOL_PEAK_LEVEL).
        let cort_stress = cortisol_stress_fraction(cort);

        self.valence = da * 0.25 + srt * 0.25 + oxy * 0.10 + end * 0.15 + ne * 0.10
            - cort_stress * 0.35
            - glu_excess * 0.15
            + da_srt_synergy;
        self.valence = crate::state::sanitize::finite_clamp(self.valence, -1.0, 1.0);

        // Global tone: mean of effective levels
        let sum: f32 = self.effective_levels.iter().sum();
        self.global_tone =
            crate::state::sanitize::finite_clamp(sum / NEUROCHEMICAL_COUNT as f32, 0.0, 2.0);

        // Plasticity gate: BDNF promotes, cortisol suppresses
        let bdnf = eff(NeurochemicalId::BDNF);
        self.plasticity_gate =
            crate::state::sanitize::finite_clamp(bdnf * (1.0 - cort_stress * 0.5), 0.0, 1.0);

        // Emergent phase
        self.emergent_phase = self.compute_phase() as u8;
    }

    /// One-time wake recovery boost for daemon restart.
    ///
    /// When the daemon restarts with a persisted state from a previous
    /// session, neurochemicals may be depleted (BDNF, dopamine, serotonin)
    /// from prior stress or activity. The homeostatic recovery is slow
    /// (second-order dynamics), so the system can stay in a "guarded"
    /// emotional state for minutes after restart even though there is
    /// no ongoing stress.
    ///
    /// This method gives depleted neurotransmitters (not stress hormones)
    /// a one-time boost toward baseline when cortisol is low (no ongoing
    /// stress). It is biologically grounded: after sleep, the brain
    /// rapidly restores depleted neurochemicals. A daemon restart is
    /// analogous to waking up.
    ///
    /// Stress hormones (cortisol, CRH) are NOT boosted — they have no
    /// homeostatic set-point and should stay at zero when there is no
    /// stressor.
    pub fn wake_recovery(&mut self) {
        let cort = self.chemicals[NeurochemicalId::Cortisol as usize].level_equiv();
        // Only recover if there is no ongoing stress. The gate is the
        // stress-phase boundary — cortisol's reachable envelope tops
        // out around ~0.08, so the previous 0.3 could never block.
        if cort > STRESS_CORTISOL_GATE {
            return;
        }
        // Boost depleted neurotransmitters toward baseline and
        // resensitize downregulated receptors. A daemon restart is
        // analogous to waking up — after sleep, the brain rapidly
        // restores depleted neurochemicals and resensitizes receptors
        // that were downregulated by sustained high levels in the
        // previous session.
        for (i, chem_id) in NeurochemicalId::all().into_iter().enumerate() {
            // Skip stress hormones — they have no baseline and should
            // stay at zero when there is no stressor.
            if matches!(chem_id, NeurochemicalId::Cortisol | NeurochemicalId::CRH) {
                continue;
            }
            let baseline = self.chemicals[i].baseline_equiv();
            let level = self.chemicals[i].level_equiv();
            let genetic = chem_id.default_baseline();
            // Boost depleted levels toward baseline.
            if level < baseline {
                let gap = baseline - level;
                self.chemicals[i].set_level_equiv(level + gap * 0.5);
                self.chemicals[i].velocity = 0.0;
            } else if level < genetic * 0.9 {
                // Baseline has drifted down with the level. Boost
                // toward the genetic baseline instead.
                let gap = genetic - level;
                self.chemicals[i].set_level_equiv(level + gap * 0.5);
                self.chemicals[i].set_baseline_equiv(genetic);
                self.chemicals[i].velocity = 0.0;
            }
            // Resensitize receptors toward their default state. A
            // daemon restart is analogous to waking up — after sleep,
            // the brain rapidly restores receptor sensitivity and
            // reverses desensitization/internalization that built up
            // from sustained high levels in the previous session.
            // Move each adaptation factor 50% of the way back to 1.0.
            let sensitivity = self.chemicals[i].receptor_sensitivity;
            if sensitivity < 0.9 {
                self.chemicals[i].receptor_sensitivity = sensitivity + (1.0 - sensitivity) * 0.5;
            }
            let desens = self.chemicals[i].desensitization_factor;
            if desens < 0.9 {
                self.chemicals[i].desensitization_factor = desens + (1.0 - desens) * 0.5;
            }
            let intern = self.chemicals[i].internalization_factor;
            if intern < 0.9 {
                self.chemicals[i].internalization_factor = intern + (1.0 - intern) * 0.5;
            }
        }
        // Recompute derived fields (effective levels, arousal, valence,
        // plasticity_gate, phase) from the boosted levels and
        // resensitized receptors.
        self.recompute_derived();
    }

    /// Recompute all derived fields using the default tick time scale.
    pub fn recompute_derived(&mut self) {
        self.recompute_derived_with_dt(1.0, None);
    }

    /// Compute the emergent mental phase from the current neurochemical
    /// state. This is not a manual switch — it's a derived property of
    /// the coupled dynamics.
    ///
    /// Uses hysteresis to prevent phase flickering: the threshold for
    /// *entering* a phase is stricter than the threshold for *staying*
    /// in it. This means the system won't rapidly oscillate between
    /// phases when neurochemical levels are near a boundary. The
    /// hysteresis margin is 0.05–0.10 for each threshold, matching
    /// the smoothness of real phase transitions in dynamical systems.
    fn compute_phase(&self) -> MentalPhase {
        let current = MentalPhase::from_u8(self.emergent_phase);
        // NREM and REM are owned by the sleep-wake network — this
        // classifier names only the waking phases, so it can neither
        // produce nor legitimately clear a sleep stage. Recomputing
        // derived state used to overwrite a network-stamped NREM/REM
        // with a waking phase on every recompute_derived call (the
        // inference-feedback pass in advance_neuro, the impulse and
        // baseline IPC handlers, wake_recovery), so the wire never
        // showed the body as asleep — the mind ran conversation while
        // the network sat in NREM and adenosine stayed pinned at its
        // clearance floor. Only apply_network_phase may enter or exit
        // a sleep stage.
        if matches!(current, MentalPhase::NREM | MentalPhase::REM) {
            return current;
        }
        self.compute_phase_with_hysteresis(current)
    }

    /// Compute phase with hysteresis — the current phase gets easier
    /// thresholds to stay in, while new phases require stricter thresholds.
    fn compute_phase_with_hysteresis(&self, current: MentalPhase) -> MentalPhase {
        let eff = |id: NeurochemicalId| -> f32 { self.effective_levels[id as usize] };
        let raw = |id: NeurochemicalId| -> f32 { self.chemicals[id as usize].level_equiv() };

        let adn_eff = eff(NeurochemicalId::Adenosine);
        let adn_raw = raw(NeurochemicalId::Adenosine);
        let hist = eff(NeurochemicalId::Histamine);
        let cort = eff(NeurochemicalId::Cortisol);
        let ne = eff(NeurochemicalId::Norepinephrine);
        let srt = eff(NeurochemicalId::Serotonin);
        let da = eff(NeurochemicalId::Dopamine);
        let ach = eff(NeurochemicalId::Acetylcholine);
        let gaba = eff(NeurochemicalId::GABA);
        let mel = eff(NeurochemicalId::Melatonin);
        let ox = eff(NeurochemicalId::Orexin);

        // Adenosine sleep signal: blend of effective (receptor-mediated)
        // and raw (metabolic) levels. Adenosine's somnogenic effect is
        // partly receptor-independent — it directly inhibits excitatory
        // neurons via volume transmission and extrasynaptic A1 receptors
        // that are not subject to the same downregulation as synaptic
        // receptors (Porkka-Heiskanen & Kalinchuk, 2011). Using a 50/50
        // blend ensures that high metabolic pressure still gates
        // Drowsy — and feeds the mind's sleep-pressure signal — even
        // when receptor sensitivity is at floor (0.50). Sleep onset
        // itself is owned by the sleep-wake network, not by this
        // classifier.
        let adn = adn_eff * 0.5 + adn_raw * 0.5;

        // Hysteresis margins: easier to stay than to enter
        // Enter threshold requires stricter conditions; stay threshold relaxes by margin
        let h = 0.08; // hysteresis margin

        // The sleep stages (NREM, REM) are not classified here: the
        // sleep-wake network owns them and injects them via
        // `apply_network_phase`. This classifier names only the waking
        // phases.
        //
        // Overwhelmed: cortisol and NE both at their ceiling.
        //
        // The previous gate also required `global_tone > 0.7`, which
        // is unreachable by construction: `global_tone` is the mean of
        // all 18 effective levels, most of which sit at fixed genetic
        // baselines, so it measures ~0.25 in every regime. Measured
        // peaks over two hours under drive:
        //
        //   rest 0.263   stress 0.255   vigilance 0.248   debt 0.250
        //
        // It does not discriminate stress at all — cortisol moving from
        // 0.020 to 0.084 shifts the mean of 18 chemicals by 0.004. So
        // the conjunction could never be satisfied and Overwhelmed was
        // unreachable no matter what the body did.
        //
        // Overwhelm is now defined by the two mediators that actually
        // move, both set above the Stress gates so the ordering
        // Stress < Overwhelmed is preserved.
        // Scaled from the stress gates so the ordering
        // Stress < Overwhelmed is preserved, but kept inside the
        // measured envelope. At 1.4x/1.3x the gates were 0.084 and
        // 0.585 against measured maxima of 0.084 and 0.578 — at or
        // above the ceiling, so Overwhelm could not be entered. The
        // multipliers are now 1.15x and 1.13x, which sit just above the
        // stress gates (0.069, 0.509) and below the maxima.
        let ow_cort = if current == MentalPhase::Overwhelmed {
            STRESS_CORTISOL_GATE * 1.1
        } else {
            STRESS_CORTISOL_GATE * 1.15
        };
        let ow_ne = if current == MentalPhase::Overwhelmed {
            STRESS_NOREPI_GATE * 1.07
        } else {
            STRESS_NOREPI_GATE * 1.13
        };
        if cort > ow_cort && ne > ow_ne {
            return MentalPhase::Overwhelmed;
        }

        // Stress response: cortisol high, NE high, low serotonin.
        //
        // The gates are expressed against the substrate's *measured*
        // reachable envelope rather than absolute numbers, because the
        // absolute numbers were written for a cortisol scale this
        // substrate does not produce. Measured peaks over two hours:
        //
        //   cortisol  resting 0.020, under sustained drive 0.084
        //   norepi    resting 0.306, under sustained drive 0.578
        //
        // The old gates of 0.65 and 0.60 were therefore unreachable by
        // 7.7x and 1.04x respectively — the stress phase could not be
        // entered under any drive. Note the cortisol ceiling is
        // structural, not a tuning gap: at equilibrium
        // `level ≈ acth * gain / clearance`, and ACTH saturates at
        // 0.151, giving 0.049; the measured 0.084 is the transient
        // peak. Raising the ACTH-to-cortisol gain 344x to reach 0.65
        // would not be physiologically defensible, so the gate moves
        // to meet the real range instead.
        //
        // Placed at ~70% of the measured cortisol maximum and ~78% of
        // the NE maximum: high enough that ordinary physiological
        // variation cannot trigger a stress state (resting cortisol is
        // 3x below the gate), low enough that a genuine drive reaches
        // it.
        let stress_cort = if current == MentalPhase::Stress {
            STRESS_CORTISOL_GATE * 0.88
        } else {
            STRESS_CORTISOL_GATE
        };
        let stress_ne = if current == MentalPhase::Stress {
            STRESS_NOREPI_GATE * 0.9
        } else {
            STRESS_NOREPI_GATE
        };
        if cort > stress_cort && ne > stress_ne && srt < 0.35 + h {
            return MentalPhase::Stress;
        }

        // Flow: high dopamine, high ACh, moderate NE, low cortisol.
        //
        // The dopamine gate was 0.65 against a measured maximum of
        // 0.42 across every drive regime, so Flow was unreachable for
        // the same reason Stress was: a threshold written for a scale
        // this substrate does not produce. Resting dopamine is 0.384
        // and it peaks at 0.416, so 0.55/0.45 is 1.4x resting with
        // headroom for a genuine engagement state.
        //
        // The cortisol exclusion had the same scale problem: 0.30 sat
        // above the entire reachable envelope (~0.08 peak), so flow
        // could fire during active stress. The gate is now the
        // stress-phase boundary itself — flow requires cortisol out of
        // stress territory, matching the biology (glucocorticoid tone
        // dissolves flow). No `+h` margin: the hysteresis term is
        // wider than the whole cortisol range and would push the
        // bound above the peak again.
        let flow_da = if current == MentalPhase::Flow {
            FLOW_DOPAMINE_GATE * 0.88
        } else {
            FLOW_DOPAMINE_GATE
        };
        let flow_ach = if current == MentalPhase::Flow {
            FLOW_ACETYLCHOLINE_GATE * 0.88
        } else {
            FLOW_ACETYLCHOLINE_GATE
        };
        if da > flow_da && ach > flow_ach && ne > 0.40 && cort < STRESS_CORTISOL_GATE {
            return MentalPhase::Flow;
        }

        // Alert: high NE + high histamine, low GABA, with orexin and
        // melatonin gating. Orexin is a wake stabilizer (lowers the NE/
        // histamine threshold); melatonin suppresses alertness. This makes
        // alertness a coordinated arousal decision rather than NE alone.
        let alert_ox_bonus = 0.10 * ox;
        // The histamine gate was 0.55 against a measured maximum of
        // 0.361, so Alert was unreachable regardless of NE. Histamine
        // rests at 0.320 and peaks at 0.361; a gate of 0.40 sits above
        // resting with margin but inside the reachable range.
        // Hysteresis: the gates drop once Alert is entered, so staying
        // alert is easier than entering it. The 0.94 factor is the
        // same style of margin used by the other phase gates.
        let alert_ne = if current == MentalPhase::Alert {
            ALERT_NOREPI_GATE * ALERT_STAY_FACTOR - alert_ox_bonus
        } else {
            ALERT_NOREPI_GATE - alert_ox_bonus
        };
        let alert_hist = if current == MentalPhase::Alert {
            ALERT_HISTAMINE_GATE * ALERT_STAY_FACTOR - alert_ox_bonus
        } else {
            ALERT_HISTAMINE_GATE - alert_ox_bonus
        };
        let alert_mel = if current == MentalPhase::Alert {
            0.40 + h
        } else {
            0.30
        };
        let alert_ox = if current == MentalPhase::Alert {
            0.15
        } else {
            0.20
        };
        if ne > alert_ne && hist > alert_hist && gaba < 0.40 + h && mel < alert_mel && ox > alert_ox
        {
            return MentalPhase::Alert;
        }

        // Drowsy: awake, with sleep pressure building and arousal falling.
        //
        // Sleep itself is no longer decided here. The sleep-wake network
        // owns the boundary into sleep and the NREM/REM stages (see
        // `sleep_network::stage`), so this rule has no upper bound on
        // adenosine. Hysteresis on both axes keeps Drowsy from flickering.
        let drowsy_adn = if current == MentalPhase::Drowsy {
            DROWSY_ADENOSINE_GATE * DROWSY_STAY_FACTOR
        } else {
            DROWSY_ADENOSINE_GATE
        };
        let drowsy_arousal = if current == MentalPhase::Drowsy {
            DROWSY_AROUSAL_STAY
        } else {
            DROWSY_AROUSAL_GATE
        };
        if adn > drowsy_adn && self.arousal < drowsy_arousal {
            return MentalPhase::Drowsy;
        }

        // Drowsy ranks below every other waking phase: it is what waking looks
        // like when sleep pressure is high and arousal is low, and any stronger
        // waking state should be reported instead.
        MentalPhase::Active
    }

    /// Get the emergent phase as the enum type.
    pub fn phase(&self) -> MentalPhase {
        MentalPhase::from_u8(self.emergent_phase)
    }

    // ─── Dynamics ────────────────────────────────────────────────

    /// Advance the neurochemical system by one tick using the given
    /// parameters.
    ///
    /// This is the core dynamics equation. For each chemical `i`:
    ///
    /// ```text
    /// homeostatic_force = (baseline[i] - level[i]) * homeostatic_rate
    /// coupling_force = Σ_j coupling_matrix[i][j] * (effective[j] - baseline[j])
    /// velocity[i] += (homeostatic_force + coupling_force) * dt
    /// velocity[i] *= damping
    /// level[i] += velocity[i] * dt
    /// ```
    ///
    /// The coupling force uses *effective* levels (level × sensitivity ×
    /// desensitization × internalization), not raw levels. This means a
    /// chemical with downregulated receptors exerts less influence on the
    /// system even if its concentration is high — which is exactly how
    /// tolerance works systemically.
    ///
    /// # New dynamics in v3
    ///
    /// - **Region-specific SRT→DA coupling**: the serotonin→dopamine
    ///   coupling depends on the active brain region (striatum vs PFC vs
    ///   default), modeling 5-HT2A (inhibitory) and 5-HT1A (facilitatory)
    ///   receptor subtype pathways.
    /// - **GABA disinhibition**: when GABA is very high (>0.8) AND ACh is
    ///   high (>0.6), GABA interneurons inhibit other GABA interneurons,
    ///   disinhibiting glutamate (a small positive coupling to GLU).
    /// - **BDNF recovery after stress**: when cortisol clears below the
    ///   stress-phase gate (`STRESS_CORTISOL_GATE`) and BDNF is below
    ///   baseline, BDNF gets a recovery boost proportional to serotonin
    ///   level (serotonin drives BDNF expression).
    /// - **Hard clamps**: cortisol is clamped to [0, cortisol_max] and NE
    ///   to [0, ne_max] to prevent runaway stress/arousal.
    /// - **Split receptor adaptation**: desensitization (fast,
    ///   phosphorylation-based) and internalization (slow, membrane
    ///   removal) are modeled as separate factors.
    /// - **Restoring force**: 20% of adaptation rate (increased from 10%
    ///   for faster recovery from chronic stress).
    ///
    /// # New dynamics in v3.1
    ///
    /// - **HPA axis cascade**: CRH → ACTH → cortisol with time delays
    ///   and negative feedback. CRH drives ACTH production (delayed),
    ///   ACTH drives cortisol release (delayed), cortisol feeds back
    ///   negatively to CRH. This replaces direct cortisol manipulation
    ///   with a biologically accurate cascade through the pituitary
    ///   intermediate (ACTH).
    /// - **Tonic/phasic neurotransmitter distinction**: tonic_level
    ///   (slow background) and phasic_level (fast burst) are tracked
    ///   separately. Phasic decays quickly (seconds), tonic changes
    ///   slowly. For DA, tonic activates D2 (high-affinity) and phasic
    ///   activates D1 (low-affinity). For SRT, tonic activates 5-HT1A
    ///   and phasic activates 5-HT2A.
    /// - **Vesicular pool depletion**: impulses deplete the vesicular
    ///   pool, reducing the effect of subsequent impulses (synaptic
    ///   depression). Synthesis and reuptake slowly replenish the pool.
    /// - **Narcolepsy modeling**: when orexin is very low (<0.10),
    ///   histamine gets an extra downward force, modeling the sudden
    ///   sleep transitions (cataplexy) seen in narcolepsy.
    pub fn tick_with_params(&mut self, params: &NeuroTickParams) {
        // ─── Circuit breaker: sanitize all chemical fields ───────
        //
        // This is the last-resort defense against NaN/inf propagation.
        // If a non-finite value enters any chemical field between ticks
        // (via IPC, mmap race, corrupted model file, or a computation
        // bug we missed), the coupling matrix below would propagate
        // it to all 18 chemicals within a single tick, permanently
        // corrupting the mmap'd state.
        //
        // The circuit breaker scans every chemical's fields at the
        // START of the tick and resets any non-finite value to a safe
        // default. This confines the damage to one chemical (which
        // recovers via homeostatic forces) rather than letting it
        // poison the entire system.
        //
        // The defaults are chosen to be "neutral" — the chemical
        // recovers to its baseline via the normal homeostatic
        // mechanism over the next few ticks.
        for chem in &mut self.chemicals {
            let id = NeurochemicalId::from_u8(chem.id);
            let spec = id.spec();
            // Concentration: reset to resting concentration (the
            // homeostatic set-point)
            if !chem.concentration.is_finite() {
                chem.concentration = spec.rest_nm;
            }
            // Velocity: reset to zero (no momentum)
            if !chem.velocity.is_finite() {
                chem.velocity = 0.0;
            }
            // Baseline: reset to resting concentration
            if !chem.baseline.is_finite() {
                chem.baseline = spec.rest_nm;
            }
            // Tonic: reset to resting concentration
            if !chem.tonic.is_finite() {
                chem.tonic = spec.rest_nm;
            }
            // Phasic: reset to zero (no burst)
            if !chem.phasic.is_finite() {
                chem.phasic = 0.0;
            }
            // Receptor sensitivity: reset to 1.0 (no adaptation)
            if !chem.receptor_sensitivity.is_finite() {
                chem.receptor_sensitivity = 1.0;
            }
            // Receptor subtypes: reset to defaults. They are bounded to
            // [0, 1] — receptor weights are nonnegative fractions, and a
            // corrupted negative or >1 value would feed
            // `subtype_effective_level` and the coupling snapshot
            // directly.
            if !chem.receptor_subtypes[0].is_finite() || !chem.receptor_subtypes[1].is_finite() {
                chem.receptor_subtypes = id.default_receptor_subtypes();
            } else {
                chem.receptor_subtypes[0] =
                    crate::state::sanitize::finite_clamp(chem.receptor_subtypes[0], 0.0, 1.0);
                chem.receptor_subtypes[1] =
                    crate::state::sanitize::finite_clamp(chem.receptor_subtypes[1], 0.0, 1.0);
            }
            // Desensitization: reset to 1.0 (no desensitization)
            if !chem.desensitization_factor.is_finite() {
                chem.desensitization_factor = 1.0;
            }
            // Internalization: reset to 1.0 (no internalization)
            if !chem.internalization_factor.is_finite() {
                chem.internalization_factor = 1.0;
            }
            // Vesicular pool: reset to 1.0 (full pool)
            if !chem.vesicular_pool.is_finite() {
                chem.vesicular_pool = 1.0;
            }
        }

        // Sanitize scalar state fields
        if !self.circadian_phase.is_finite() {
            self.circadian_phase = 0.0;
        }
        if !self.circadian_dt.is_finite() {
            self.circadian_dt = 1.0 / (24.0 * 3600.0 * 10.0); // 24h in 100 ms steps
        }
        if !self.arousal.is_finite() {
            self.arousal = 0.5;
        }
        if !self.valence.is_finite() {
            self.valence = 0.0;
        }
        if !self.global_tone.is_finite() {
            self.global_tone = 0.3;
        }
        if !self.plasticity_gate.is_finite() {
            self.plasticity_gate = 0.5;
        }
        if !self.acth.is_finite() {
            self.acth = 0.0;
        }
        if !self.gaba_a_allosteric.is_finite() {
            self.gaba_a_allosteric = 0.0;
        }
        // Sanitize the coupling matrix — NaN here would propagate
        // to all chemicals via the coupling force computation.
        for row in self.coupling_matrix.iter_mut() {
            for val in row.iter_mut() {
                if !val.is_finite() {
                    *val = 0.0;
                }
            }
        }
        // Sanitize effective levels
        for val in self.effective_levels.iter_mut() {
            if !val.is_finite() {
                *val = 0.0;
            }
        }

        let homeostatic_rate = params.homeostatic_rate;
        // Damping is a velocity *retention* factor applied as
        // `damping.powf(dt_scale)`, so it must lie in (0, 1]: at 1.0
        // velocity is fully retained, below 1.0 it decays. A value
        // above 1 (or NaN) would make the integrator amplify velocity
        // instead of damping it — exponential growth in every
        // chemical — and nothing else on this path would stop it. Clamp
        // at the dynamics boundary so the parameter cannot express
        // that regime, whatever a caller passes.
        let damping = crate::state::sanitize::finite_clamp(params.damping, 1.0e-6, 1.0);
        let adaptation_rate = params.adaptation_rate;
        let baseline_adaptation_rate = params.baseline_adaptation_rate;
        // Validate dt at the dynamics boundary — the IPC handler clamps
        // dt to [0.001, 10.0], but this function can be called from
        // other paths (tests, advance_neuro). A NaN or negative dt would
        // produce a NaN dt_scale, corrupting every rate that uses it
        // (circadian phase, HPA cascade, receptor kinetics, etc.).
        // DT is 0.1, so dt_scale = dt / 0.1. Clamping dt to [0.001, 10.0]
        // gives dt_scale in [0.01, 100] — a wide but safe range.
        let dt = crate::state::sanitize::finite_clamp(params.dt, 0.001, 10.0);
        let dt_scale = dt / DT;
        let coupling_scale = params.coupling_scale;

        // ─── Circadian oscillator (SCN model) ──────────────────────
        //
        // The suprachiasmatic nucleus (SCN) is the master circadian
        // clock. It advances phase each tick and drives melatonin
        // secretion and circadian modulation of chemical baselines.
        //
        // The oscillator advances circadian_phase by circadian_dt each
        // tick, wrapping at 1.0. This represents the endogenous ~24h
        // rhythm that gates hormone release, sleep timing, and
        // cognitive performance.
        // Use f64 arithmetic for the slow circadian accumulator to avoid
        // drift from repeated f32 additions over many days.
        let new_phase =
            f64::from(self.circadian_phase) + f64::from(self.circadian_dt) * f64::from(dt_scale);
        self.circadian_phase = (new_phase % 1.0) as f32;
        if self.circadian_phase < 0.0 {
            self.circadian_phase += 1.0;
        }

        // Melatonin secretion: driven by the circadian phase. The
        // pineal gland secretes melatonin during the biological night
        // under SCN control. The melatonin_factor() gives a smooth [0,1]
        // envelope that is high at night and low during the day.
        //
        // We model this as a one-compartment secretion/clearance pool —
        // the same production/clearance form as the circulating
        // hormones, NOT a chase of the circadian envelope:
        //
        //   dM/dt = R·A(t)·S(light) − k·M
        //
        // A(t) is the SCN-gated AANAT drive (`melatonin_factor`), S is
        // acute light suppression of that drive, and k is the measured
        // plasma clearance (`MELATONIN_METABOLIC_RATE`, t½ ≈ 30 min).
        // Integrated exactly over dt for constant-rate secretion:
        // M ← M_ss + (M − M_ss)·e^{−k·dt} with M_ss = R·A·S/k — stable
        // at any dt and time-invariant, like the hormone pools.
        let mel_factor = self.melatonin_factor();
        let mel_idx = NeurochemicalId::Melatonin as usize;
        let light_suppression = if params.light_lux > 0.0 {
            1.0 / (1.0 + (params.light_lux / MELATONIN_LIGHT_EC50_LUX).powf(MELATONIN_LIGHT_HILL))
        } else {
            // No eye, or darkness: nothing suppresses synthesis.
            1.0
        };
        // The secretion/clearance form is evaluated in level-equivalents
        // (the calibrated units) and committed as a molar concentration:
        // `MELATONIN_SECRETION_RATE = 0.80 · k` makes the unsuppressed
        // nocturnal steady state 0.80 equiv = 0.80 nM (span = 1.0),
        // matching the ~0.8 nM plasma peak (Brown et al. 1997).
        let mel_ss =
            (MELATONIN_SECRETION_RATE * mel_factor * light_suppression) / MELATONIN_METABOLIC_RATE;
        // Exact decay e^{−k·dt} in f64: k·dt is ~1e-4 at the 200 ms
        // heartbeat, where f32 exp loses precision.
        let mel_decay = (-f64::from(MELATONIN_METABOLIC_RATE) * f64::from(dt)).exp() as f32;
        let mel_level = self.chemicals[mel_idx].level_equiv();
        self.chemicals[mel_idx].set_level_equiv(mel_ss + (mel_level - mel_ss) * mel_decay);

        // Circadian baseline modulation: apply diurnal rhythm modifiers
        // to the homeostatic baselines of cortisol, dopamine, serotonin,
        // and histamine. This shifts the set-point that the homeostatic
        // force pulls toward, creating circadian variation in resting
        // levels.
        //
        // We compute circadian-modified baselines as a separate array
        // and use them ONLY in the homeostatic force calculation. The
        // coupling deviation calculation continues to use the original
        // (adapted) baselines, so circadian modulation doesn't weaken
        // the coupling dynamics. The baseline adaptation mechanism
        // also works on the original baselines, preserving emotional
        // development.
        // `circadian_baselines` holds level-equivalents — the same
        // normalized units the homeostatic force was calibrated in.
        // The stored `baseline` is a concentration (nM); its equiv is
        // recovered through `baseline_equiv()`.
        let mut circadian_baselines = [0.0f32; NEUROCHEMICAL_COUNT];
        for (i, cb) in circadian_baselines
            .iter_mut()
            .enumerate()
            .take(NEUROCHEMICAL_COUNT)
        {
            let id = NeurochemicalId::from_u8(self.chemicals[i].id);
            let modifier = self.circadian_baseline_modifier(id);
            // Apply circadian modulation on top of the adapted baseline
            // (not the genetic default), so that sleep pressure accumulation
            // and emotional adaptation are preserved.
            //
            // The lower bound is 0.0, not a positive floor: cortisol and
            // CRH have a true baseline of 0.0 (no homeostatic set-point —
            // they are driven by the HPA cascade and decay by clearance).
            // A 0.05 floor here silently gave them a phantom set-point that
            // the hormone pool's `restore` term pulled toward even with
            // the axis dormant. Every other chemical's baseline is ≥0.10,
            // so the floor never bound for them anyway.
            *cb = crate::state::sanitize::finite_clamp(
                self.chemicals[i].baseline_equiv() * modifier,
                0.0,
                0.95,
            );
        }

        // Recompute derived fields so the coupling snapshot reflects the
        // *current* chemical state, not the previous tick's cache. Between
        // ticks, apply_impulse / apply_impulse_capped (from IPC, active
        // inference, dyadic model, interoception) modify level and velocity
        // directly without recomputing effective_levels. Without this call,
        // the coupling matrix — the core of the 18×18 dynamics — would
        // operate on one-tick-stale effective levels every tick, miscomputing
        // coupling forces, eCB synthesis, and the HPA cascade drive.
        self.recompute_derived_with_dt(dt_scale, params.network_levels);

        // Whether the sleep-wake network itself is in a sleep state
        // (LC below the source's 4 Hz threshold). Process S follows the
        // body's actual state only — the network is the authoritative
        // witness, so a phase that has not yet been restamped (or a
        // freshly restarted body whose stamped phase lags the network)
        // still clears adenosine correctly during real sleep.
        let network_asleep = params
            .network_levels
            .is_some_and(crate::state::sleep_network::levels_asleep);

        // Snapshot current effective levels for the coupling computation
        // (avoid in-place feedback during the step). Baselines are read
        // directly from self.chemicals[i].baseline inside the loop — no
        // need for a separate snapshot array since baselines don't change
        // during this step (only levels and velocities do).
        //
        // Re-derived per sub-step, deliberately. The snapshot exists to
        // stop a single step from feeding back into itself mid-loop, NOT
        // to freeze the coupling inputs for the whole call. When the
        // daemon sub-steps to cover a longer interval (see
        // `TickLoop::neuro_substeps`), holding one snapshot meant every
        // sub-step drove off the same stale levels — so the number of
        // sub-steps changed the answer, which is precisely the
        // step-size dependence the sub-stepping was meant to remove.
        // Endocannabinoid was the worst case: its synthesis is driven by
        // glutamate + GABA activity, and integrating a stale drive
        // repeatedly diverged ~10x more than any other chemical.
        let eff_snapshot = self.effective_levels;

        // Dopamine subtype-weighted effective level for coupling.
        //
        // Dopamine's effect on other chemicals depends on the D1/D2
        // receptor balance. D1 (excitatory) and D2 (inhibitory) have
        // opposing downstream effects. When D1 dominates, dopamine's
        // coupling to arousal chemicals (NE, ACh, GLU) is amplified;
        // when D2 dominates, dopamine's coupling to inhibitory
        // chemicals (GABA) is amplified instead.
        //
        // Using the subtype-weighted level for coupling means the
        // same dopamine concentration can produce different effects
        // depending on receptor state — this is the pharmacological
        // reality of receptor-specific signaling pathways.
        let da_subtype_eff =
            self.chemicals[NeurochemicalId::Dopamine as usize].subtype_effective_level();

        // Region-specific SRT→DA coupling: override the matrix value
        // based on the active brain region. The default matrix has
        // SRT→DA = -0.05, but this coupling is always overridden by
        // the region-specific path below (Default = -0.025, the average
        // of the striatum and PFC paths), modeling 5-HT2A (striatum,
        // inhibitory) and 5-HT1A (PFC, facilitatory) receptor subtypes.
        let region = self.active_region();
        let srt_da_override = region.srt_to_da_coupling();
        let da_idx = NeurochemicalId::Dopamine as usize;
        let srt_idx = NeurochemicalId::Serotonin as usize;
        let glu_idx = NeurochemicalId::Glutamate as usize;
        let gaba_idx = NeurochemicalId::GABA as usize;
        let crh_idx = NeurochemicalId::CRH as usize;

        // Update each chemical's velocity and level
        #[allow(clippy::needless_range_loop, reason = "i indexes multiple arrays")]
        for i in 0..NEUROCHEMICAL_COUNT {
            // Melatonin is driven by the circadian oscillator (the
            // melatonin approach mechanism above), NOT by homeostatic
            // regulation. Applying the homeostatic force would fight
            // the circadian approach, pulling melatonin toward its
            // 0.10 baseline even at night when the oscillator is
            // driving it toward 0.80. Skip the homeostatic force for
            // melatonin entirely — its level is set by the circadian
            // approach, and coupling forces from other chemicals
            // (NE, cortisol, orexin inhibition) still apply.
            let is_melatonin = i == NeurochemicalId::Melatonin as usize;
            // Cortisol and CRH are stress hormones, not
            // neurotransmitters. They have no homeostatic set-point —
            // their resting level is zero. They rise in response to
            // stressors (via coupling and the HPA cascade) and decay
            // via clearance mechanisms. Applying a homeostatic pull
            // toward a baseline would keep them elevated at rest,
            // which is the bug that caused chronic stress.
            // Instead, they get a constant decay toward zero
            // (leaky integrator), and coupling forces + the HPA
            // cascade push them up when stressors are present.
            let is_stress_hormone =
                i == NeurochemicalId::Cortisol as usize || i == NeurochemicalId::CRH as usize;
            // The circulating endocrine chemicals (epinephrine,
            // oxytocin, β-endorphin, vasopressin) integrate as
            // first-order secretion/clearance pools at their measured
            // plasma half-lives — see the constants block and the
            // branch below, which skips the generic neural update for
            // them entirely.
            let hormone_clearance = circulating_hormone_clearance(i);
            // Adenosine has its own dedicated sleep-pressure mechanism
            // (saturating exponential accumulation during wakefulness,
            // glymphatic clearance during sleep) that directly manages
            // its level. During WAKEFULNESS, the homeostatic force
            // pulls adenosine toward its baseline (0.20), which is
            // ~34× stronger than the accumulation rate (0.055/hour).
            // This prevents adenosine from ever building sleep
            // pressure, trapping the system in a "receptor burnout"
            // state where receptors can't resensitize.
            //
            // During SLEEP, the homeostatic force is even more
            // destructive: it pulls the level (at ~0.75 from
            // accumulated wakefulness) toward the resting baseline
            // (0.20) at a rate amplified by the autoreceptor
            // nonlinear factor (up to 33× for large deviations).
            // This crashes the level from 0.75 to 0.20 in seconds,
            // while the exponential glymphatic clearance is designed
            // to run on a ~4.2 h time constant (chi_s, Daan, Beersma
            // & Borbély 1984).
            //
            // Fix: skip the main loop entirely for adenosine during
            // sleep. The glymphatic clearance mechanism (below)
            // directly reduces the level exponentially, giving the
            // correct hours-timescale sleep duration.
            let is_adenosine = i == NeurochemicalId::Adenosine as usize;
            let is_glutamate = i == NeurochemicalId::Glutamate as usize;
            let current_phase = MentalPhase::from_u8(self.emergent_phase);
            // The sleep-wake network is the body's authority on sleep
            // state: when its LC firing is below the source's 4 Hz
            // sleep-onset threshold, sleep-mode handling applies even
            // if the mind's zone still reads awake. `emergent_phase`
            // cannot be relied on here — it is recomputed every tick by
            // `recompute_derived` and the waking-phase classifier it
            // runs never produces NREM/REM (the network injects those
            // stages only at the end of the tick, via
            // `apply_network_phase`). The zone is not consulted here:
            // glymphatic clearance is a sleep-state mechanism, and the
            // body's sleep state is the network plus its stamped phase —
            // never the mind's declaration.
            let is_sleeping = current_phase == MentalPhase::NREM
                || current_phase == MentalPhase::REM
                || network_asleep;
            if is_adenosine && is_sleeping {
                // Zero residual velocity from the last wakeful tick
                // so it doesn't push the level back up on the next
                // wakeful tick. The glymphatic clearance mechanism
                // below manages the level directly.
                self.chemicals[i].velocity = 0.0;
                continue;
            }
            // When the sleep-wake network drives these chemicals, their
            // level is set by the network's release target (see the
            // network block after this loop), following each
            // population's measured state profile: ACh high in waking
            // and REM and lowest in NREM (Vazquez & Baghdoyan 2001);
            // serotonin a REM-off dorsal raphe profile, high in wake,
            // reduced in NREM, near-silent in REM (Monti & Jantos 2008;
            // Sakai & Crochet 2001). They have no fixed setpoint to be
            // restored to, so the generic update — homeostatic pull,
            // autoreceptor, coupling — is skipped for them, as it
            // already is for adenosine and the stress hormones. The
            // scripted cholinergic rebound and the dedicated serotonin
            // mechanism that used to live here are retired: the network
            // owns REM staging now.
            let network_driven = params.network_levels.is_some()
                && [
                    NeurochemicalId::Acetylcholine,
                    NeurochemicalId::Serotonin,
                    NeurochemicalId::Norepinephrine,
                    NeurochemicalId::GABA,
                    NeurochemicalId::Histamine,
                    NeurochemicalId::Orexin,
                ]
                .iter()
                .any(|id| i == *id as usize);
            if network_driven {
                self.chemicals[i].velocity = 0.0;
                continue;
            }
            let homeostatic_baseline = circadian_baselines[i];
            let homeostatic_force = if is_melatonin {
                0.0
            } else if is_stress_hormone {
                // Stress hormones have no homeostatic set-point — their
                // resting level is zero. They rise via coupling forces and
                // the HPA cascade, and decay via a first-order metabolic
                // clearance applied directly to level (below, after the
                // velocity/level update) plus the nonlinear
                // CORTISOL_CLEARANCE_RATE. The decay is NOT placed here
                // in homeostatic_force because that would integrate it
                // through velocity (a second-order path: velocity += force*dt;
                // level += velocity*dt), making the actual level change
                // proportional to dt² instead of dt — far weaker than the
                // documented per-second rate.
                0.0
            } else if is_adenosine {
                // Adenosine's level is managed by its dedicated
                // sleep-pressure mechanism: saturating exponential
                // accumulation during wakefulness, glymphatic
                // clearance during sleep. The homeostatic force
                // would fight both — preventing accumulation during
                // wakefulness (receptor burnout trap) and crashing
                // the level during sleep (see the continue above).
                0.0
            } else if hormone_clearance.is_some() {
                // Circulating hormones bypass the generic update
                // below; their restoring channel is the measured
                // first-order clearance, applied directly to level.
                // (Value unused — the branch `continue`s before the
                // velocity update — but kept explicit so a reorder
                // cannot silently reactivate the neural spring.)
                0.0
            } else {
                // All force math runs in level-equivalents — the
                // normalized units every gain and threshold in this
                // module was calibrated against. `homeostatic_baseline`
                // is already an equiv; the concentration is mapped back
                // through `level_equiv()`.
                let deviation = homeostatic_baseline - self.chemicals[i].level_equiv();
                // Autoreceptor-mediated self-inhibition:
                // the restoring force is purely the standard
                // homeostatic pull for small deviations (|dev| ≤
                // AUTORECEPTOR_THRESHOLD). Beyond that threshold,
                // autoreceptor occupancy rises quadratically and
                // increases self-inhibition. This preserves emergent
                // phase transitions (flow, stress, drowsy) and
                // coupling-driven stress responses near baseline,
                // while creating a "soft wall" at large deviations
                // that prevents chemicals from pinning at the 0.0/1.0
                // clamps.
                //
                // This is the permanent, biologically grounded
                // nonlinear stabilizer. The coupling matrix alone has
                // a spectral radius ~7.6× too large for global linear
                // stability (ev_C_max = 1.016, stability threshold =
                // hr/cs = 0.133). Emergent phases require that strong
                // coupling. Autoreceptors resolve this conflict by
                // leaving near-baseline dynamics (phases) essentially
                // linear while providing the strong self-inhibition
                // that bounds extreme states.
                //
                // Calibration (threshold=0.15, gain=200):
                // - At deviation 0.10: factor = 1.0 (purely linear — emergent dynamics)
                // - At deviation 0.20: factor = 1.5 (mild correction)
                // - At deviation 0.30: factor = 5.5 (moderate — breaks limit cycle)
                // - At deviation 0.50: factor = 25.5 (strong — prevents clamping)
                //
                // (Autoreceptor biology: McGinty & Harper, 1976;
                // Starke et al., 1989; Aghajanian, 1994)
                let abs_dev = deviation.abs();
                let excess = (abs_dev - AUTORECEPTOR_THRESHOLD).max(0.0);
                let nonlinear_factor = 1.0 + AUTORECEPTOR_GAIN * excess * excess;
                deviation * homeostatic_rate * nonlinear_factor
            };

            // Coupling force: sum of how all other chemicals' deviations
            // from their baselines influence this chemical, weighted by
            // the coupling matrix and using effective levels.
            //
            // The coupling force is scaled by coupling_scale to keep it
            // in balance with the homeostatic forces.
            //
            // **Depletion gating and deviation capping**: the coupling
            // force from chemical j is modified in two ways to prevent
            // the "death spiral" where depleted chemicals create large
            // deviations that produce strong coupling forces, causing
            // mutual collapse:
            //
            // 1. **Deviation cap**: negative deviations (depleted
            //    chemicals) are capped at -AUTORECEPTOR_THRESHOLD.
            //    This limits how much a depleted chemical can pull
            //    others down via "reduced excitation" or push cortisol
            //    up via "removal of inhibition." Positive deviations
            //    (elevated chemicals) are not capped — the stress
            //    response requires full coupling from high cortisol.
            //    The cap is set at the autoreceptor threshold because
            //    beyond that, the autoreceptor mechanism provides strong
            //    homeostatic recovery — the coupling force should not
            //    exceed what the homeostatic force can overcome.
            //
            // 2. **Depletion gate**: the coupling force from j is
            //    scaled by j's effective level relative to its baseline.
            //    At baseline → full coupling. At zero → 50% coupling.
            //    This further reduces the death spiral forces, providing
            //    a second layer of protection.
            //
            // Together, these two mechanisms ensure that:
            // - Stress responses work (high cortisol drives NE up via
            //   uncapped positive deviation)
            // - Emergent phases work (near-baseline dynamics are
            //   unaffected — deviations within ±0.15 are not capped)
            // - The system can recover from collapse (depleted chemicals
            //   can't pull each other down faster than the homeostatic
            //   force can recover them)
            let mut coupling_force = 0.0f32;
            // Self-deviation for state-dependent gain modulation
            let self_eff = eff_snapshot[i];
            let self_baseline = self.chemicals[i].baseline_equiv();
            let self_dev = self_eff - self_baseline;

            for (j, &eff) in eff_snapshot.iter().enumerate().take(NEUROCHEMICAL_COUNT) {
                if i == j {
                    continue;
                }
                // Use dopamine subtype-weighted level when dopamine
                // is the source chemical (j == da_idx). This makes
                // D1/D2 receptor balance affect how dopamine couples
                // to other chemicals — the same DA level produces
                // different coupling depending on receptor state.
                let eff_j = if j == da_idx { da_subtype_eff } else { eff };
                let j_baseline = self.chemicals[j].baseline_equiv();
                let raw_deviation = eff_j - j_baseline;
                // Cap negative deviations at -AUTORECEPTOR_THRESHOLD.
                // Positive deviations are not capped.
                let deviation = raw_deviation.max(-AUTORECEPTOR_THRESHOLD);
                // Suprathreshold recruitment: elevated sources couple
                // superlinearly (volume transmission engages past the
                // synaptic envelope). Resting wander multiplies by
                // ~1.06; a strong release (dev ~0.3) by ~1.6. Negative
                // deviations stay linear — the cap above already
                // bounds death-spiral forces.
                let deviation = if deviation > 0.0 {
                    deviation * (1.0 + SUPRATHRESHOLD_COUPLING_GAIN * deviation)
                } else {
                    deviation
                };

                // Nonlinear depletion gate: Hill function (n=2).
                //
                // Receptor signaling is not linear — it follows
                // sigmoid dose-response curves (Hill kinetics). The
                // Hill function with n=2 models cooperativity:
                // receptor binding has a threshold below which
                // coupling is weak, and above which it activates
                // steeply. This is the pharmacological reality —
                // neurotransmitters have EC50 thresholds, and below
                // those thresholds, coupling is subthreshold.
                //
                // The Hill gate replaces the previous linear gate
                // (0.5 + 0.5 * eff/baseline). At baseline, both
                // produce ~0.5. But the Hill function is sigmoid:
                // below baseline, coupling drops faster (subthreshold),
                // and above baseline, coupling rises faster
                // (suprathreshold activation). This produces genuine
                // nonlinear gating, not a linear scaling.
                //
                // Hill: eff^n / (EC50^n + eff^n)
                // EC50 = baseline (the half-activation point)
                // n = 2 (cooperativity)
                let level_gate = if j_baseline > 0.01 {
                    let eff_sq = eff_j * eff_j;
                    let ec50_sq = j_baseline * j_baseline;
                    eff_sq / (ec50_sq + eff_sq)
                } else {
                    1.0
                };

                // State-dependent gain modulation.
                //
                // The coupling between two chemicals is not constant —
                // it depends on the state of both. When both chemicals
                // are deviating in the same direction (both elevated
                // or both depleted), their coupling is amplified. When
                // they're deviating in opposite directions, coupling
                // is reduced. This models:
                //
                // - **Synergy**: co-activated chemicals (e.g., DA + NE
                //   during arousal) produce stronger effects together
                //   than either alone
                // - **Antagonism**: chemicals pulling in opposite
                //   directions (e.g., GLU up + GABA up) have reduced
                //   effective coupling
                //
                // The gain is bounded in [0.7, 1.3] to prevent
                // instability. The modulation is small (±30%) but
                // produces genuine nonlinear interaction that can't
                // be predicted from individual chemicals.
                let j_dev = raw_deviation;
                let coactivation = self_dev * j_dev; // positive if same direction
                let gain_mod = 1.0 + 0.3 * coactivation.tanh();
                let coupling_gain = crate::state::sanitize::finite_clamp(gain_mod, 0.7, 1.3);

                // Region-specific SRT→DA coupling override
                let coupling_val = if i == da_idx && j == srt_idx {
                    srt_da_override
                } else {
                    self.coupling_matrix[i][j]
                };

                coupling_force += coupling_val * deviation * level_gate * coupling_gain;
            }
            coupling_force *= coupling_scale;

            // Stochastic fluctuation (Ornstein-Uhlenbeck noise).
            //
            // The brain is never static — spontaneous neural activity
            // constantly perturbs neurotransmitter levels. This noise
            // term represents that activity, keeping all chemicals
            // gently fluctuating around their baselines rather than
            // settling to a fixed point.
            //
            // The noise is scaled by proximity to baseline: chemicals
            // near baseline get full noise (keeping them wandering),
            // while chemicals far from baseline get less noise (the
            // homeostatic force dominates). This prevents noise from
            // fighting strong homeostatic restoring forces.
            //
            // Seeded by (noise_seed, chemical_index) via a simple
            // hash — deterministic given the same seed sequence.
            let noise = if params.noise_amplitude > 0.0 && params.noise_seed > 0 {
                let hash = neuro_noise_hash(params.noise_seed, i as u64);
                let r01 = (hash as f32) / (u32::MAX as f32); // [0, 1)
                let r11 = r01 * 2.0 - 1.0; // [-1, 1)
                let deviation = (self.chemicals[i].level_equiv() - homeostatic_baseline).abs();
                let proximity = (1.0 - deviation * 2.0).max(0.0); // 1 near baseline, 0 far
                params.noise_amplitude * r11 * proximity * dt
            } else {
                0.0
            };

            // Circulating endocrine pools: first-order secretion/
            // clearance at the measured plasma half-life instead of
            // the neural spring. The spring restores a released bolus
            // in ~seconds; these hormones turn over in 2.6–46 min, so
            // under the spring an endocrine signal would carry almost
            // no memory.
            //
            //     dL/dt = k·(L_basal − L) + drives + coupling modulators
            //
            // — the exact reduced form of a pool with secretion rate S
            // and first-order clearance k (equilibrium L_basal = S/k).
            // Coupling inputs and impulses still act as release
            // modulators, attenuated by HORMONE_COUPLING_GAIN so a
            // persistent neural push settles at a bounded deviation
            // instead of pinning at the clamp. Velocity is forced to
            // zero: these pools have no neural-timescale momentum.
            if let Some(metabolic_rate) = hormone_clearance {
                // Pool dynamics run in level-equivalents (the calibrated
                // units) and are committed as a molar concentration.
                let level_e = self.chemicals[i].level_equiv();
                let drive = if i == NeurochemicalId::Endorphin as usize {
                    // β-endorphin is co-released equimolarly with ACTH
                    // from POMC in the anterior pituitary (Guillemin
                    // et al., Science 1977; Allen & Herbert, PNAS
                    // 1978) — the pituitary's ACTH level is the drive,
                    // so SHRP gating propagates for free. `self.acth`
                    // is a plasma nM concentration; its normalized
                    // level-equivalent is `acth / ACTH_SPAN_NM`.
                    ENDORPHIN_POMC_DRIVE * (self.acth / ACTH_SPAN_NM)
                } else if i == NeurochemicalId::Vasopressin as usize {
                    // Parvocellular PVN neurons co-secrete AVP with CRH
                    // into the hypophyseal portal blood during stress
                    // (Endotext; Antoni 1993).
                    VASOPRESSIN_CRH_DRIVE * eff_snapshot[crh_idx]
                } else {
                    0.0
                };
                let restore = metabolic_rate * (homeostatic_baseline - level_e);
                let coupled = coupling_force * HORMONE_COUPLING_GAIN;
                let mut new_level_e = level_e + (restore + drive + noise) * dt;
                if coupled < 0.0 {
                    // Suppression of a circulating pool acts as enhanced
                    // clearance — inhibited secretion cannot pull hormone
                    // out of the blood faster than proportionally. A
                    // linear drain pinned cortisol at literal zero
                    // whenever GABA/SRT/OXY tone exceeded its basal
                    // secretion: a level of exactly none is Addisonian,
                    // not suppressed.
                    new_level_e *= (coupled * dt).exp();
                } else {
                    new_level_e += coupled * dt;
                }
                self.chemicals[i].set_level_equiv(crate::state::sanitize::finite_clamp(
                    new_level_e,
                    0.0,
                    1.0,
                ));
                self.chemicals[i].velocity = 0.0;
                continue;
            }

            // Neural spring: velocity and level integrate in
            // level-equivalents — the units the damping, autoreceptor,
            // and coupling gains were calibrated in. `velocity` is
            // stored as nM/s, so it is mapped to equiv/s for the
            // integration and committed back at the end of the step.
            let span = self.chemicals[i].nm_per_equiv();
            let mut level_e = self.chemicals[i].level_equiv();
            let mut velocity_e = self.chemicals[i].velocity / span;
            velocity_e += (homeostatic_force + coupling_force) * dt + noise;
            velocity_e *= damping.powf(dt_scale);
            level_e += velocity_e * dt;

            // Acetylcholinesterase degradation: ACh is broken down by
            // AChE in the synaptic cleft. This is a fast enzymatic
            // process (milliseconds) distinct from the slow homeostatic
            // restoring force. The degradation makes high ACh levels
            // decay faster, which is biologically correct.
            //
            // **Excess-only degradation**: only the portion ABOVE the
            // homeostatic baseline is degraded, not the absolute level.
            // The homeostatic force already represents the net
            // synthesis+degradation balance at rest (ChAT synthesis
            // matches AChE breakdown at baseline). Degrading the
            // absolute level double-counts the breakdown and creates
            // a death spiral: the direct first-order decay (rate 0.03/
            // tick) overwhelms the second-order homeostatic restoration
            // (force → velocity → level), so ACh settles at ~3% of
            // baseline instead of near baseline. This collapses arousal
            // and traps the system in delta/theta brain-wave states.
            //
            // By degrading only the excess, bursts still decay quickly
            // (the biological intent) while the homeostatic force can
            // maintain ACh near baseline at rest.
            if i == NeurochemicalId::Acetylcholine as usize {
                let ach_excess = (level_e - homeostatic_baseline).max(0.0);
                let decay_factor = (1.0_f32 - ACH_DEGRADATION_RATE).powf(dt_scale);
                level_e -= ach_excess * (1.0 - decay_factor);
            }

            if is_glutamate {
                // EAAT uptake: astrocytic EAAT1/2 clear >90% of
                // released glutamate from the extracellular space
                // (Danbolt 2001), the dominant glutamate-clearance
                // pathway in brain. Excess-only, same convention as
                // AChE: the homeostatic pull already encodes the
                // glutamate–glutamine cycle's resynthesis at
                // baseline, so only the elevation above the ambient
                // set-point is removed.
                let glu_excess = (level_e - homeostatic_baseline).max(0.0);
                let uptake_factor = (1.0_f32 - GLUTAMATE_EAAT_RATE).powf(dt_scale);
                level_e -= glu_excess * (1.0 - uptake_factor);

                // GAD drain: GABA is synthesized stoichiometrically
                // from glutamate by glutamic acid decarboxylase
                // (GAD67 constitutive, ~90% of basal synthesis;
                // GAD65 activity-dependent at terminals — Soghomonian
                // & Martin 1998; Före et al. 2020). Synthesis demand
                // scales with GABAergic *release activity*, so the
                // gate is the effective level — not the raw pool.
                // Raw GABA can sit above baseline under receptor
                // desensitization without elevated signaling, and
                // draining glutamate for that would punish excitation
                // for what is actually compensatory overproduction.
                let gaba_excess =
                    (eff_snapshot[gaba_idx] - self.chemicals[gaba_idx].baseline_equiv()).max(0.0);
                level_e -= GLUTAMATE_GAD_RATE * gaba_excess * dt;
            }

            // Stress hormone metabolic decay (leaky integrator).
            //
            // Cortisol is a circulating steroid and integrates in the
            // `circulating_hormone_clearance` pool above at its measured
            // 66-min plasma half-life (`CORTISOL_METABOLIC_RATE` ≈
            // 1.75e-4/s; Bancos, Endocr Connect 2017; Keenan et al. 2004),
            // plus the nonlinear `CORTISOL_CLEARANCE_RATE` in the HPA
            // cascade section below.
            //
            // CRH is a hypothalamic releasing hormone with a plasma
            // half-life of only a few minutes; it keeps the fast leak
            // (0.005/s ≈ 2.3 min) here so a stress signal does not
            // persist after its cause is gone. Applied directly to level
            // (not through velocity) as `exp(-rate * dt)` for
            // time-invariance and stability at large dt values.
            if is_stress_hormone {
                level_e *= (-CRH_METABOLIC_RATE * dt).exp();
            }

            // Endocannabinoid activity-dependent synthesis: postsynaptic
            // neurons produce eCB when strongly activated by glutamate
            // (excitation) or GABA (inhibition). This is the canonical
            // trigger for retrograde endocannabinoid signaling (Kano et
            // al., 2009), providing a fast, local negative feedback that
            // dampens both excitatory and inhibitory input.
            if i == NeurochemicalId::Endocannabinoid as usize {
                let activity = eff_snapshot[glu_idx] + eff_snapshot[gaba_idx];
                let synthesis = activity * params.ecb_activity_coupling * dt;
                level_e += synthesis;
            }

            // Commit the step: level-equivalents clamp to the same
            // [0, 1] envelope the normalized model used, then map back
            // to nM; velocity is stored nM/s.
            level_e = crate::state::sanitize::finite_clamp(level_e, 0.0, 1.0);
            self.chemicals[i].set_level_equiv(level_e);
            self.chemicals[i].velocity =
                crate::state::sanitize::finite_clamp(velocity_e * span, -span, span);
        }

        // GABA disinhibition: in some circuits, GABA interneurons inhibit
        // other GABA interneurons, which disinhibits glutamate. When GABA
        // is very high (>0.8) AND ACh is high (>0.6), this disinhibition
        // mechanism slightly increases glutamate — paradoxically, very
        // high GABA can promote excitatory transmission through
        // disinhibition circuits.
        //
        // Uses effective levels (level × receptor sensitivity ×
        // desensitization × internalization) rather than raw levels.
        // If GABA receptors are downregulated, the raw concentration
        // may be high but the effective signaling is low — the
        // disinhibition should not trigger in that case, because the
        // GABA interneurons aren't actually signaling strongly enough
        // to inhibit their neighbors.
        let gaba_eff = self.effective(NeurochemicalId::GABA);
        let ach_eff = self.effective(NeurochemicalId::Acetylcholine);
        if gaba_eff > 0.8 && ach_eff > 0.6 {
            let disinhibition_force = (gaba_eff - 0.8) * (ach_eff - 0.6) * 0.5;
            let glu = &mut self.chemicals[NeurochemicalId::Glutamate as usize];
            let mut level_e = glu.level_equiv() + disinhibition_force * dt;
            level_e = crate::state::sanitize::finite_clamp(level_e, 0.0, 1.0);
            glu.set_level_equiv(level_e);
        }

        // Adenosine sleep pressure: adenosine accumulates as a byproduct
        // of ATP metabolism during wakefulness (when histamine is high,
        // indicating an active cortex). During sleep (histamine low),
        // the glymphatic system clears it rapidly. This is the
        // neurobiological basis of sleep homeostasis (Basely et al.,
        // 2014; Porkka-Heiskanen et al., 2011).
        //
        // Without this mechanism, adenosine can never build up the sleep
        // pressure the mind reads for voluntary sleep — the homeostatic
        // force pulls it back to baseline and all waking-state couplings
        // push it down.
        //
        // The accumulation/clearance is gated by the sleep state —
        // the sleep-wake network's stage and the mind's Sleeping zone —
        // not just histamine level. This prevents the feedback loop
        // where temporary histamine dips trigger premature clearance:
        // adenosine rises → suppresses histamine → histamine dips →
        // triggers clearance → adenosine crashes → histamine rebounds.
        // Gating on committed sleep state rather than instantaneous
        // histamine ensures clearance only happens during actual sleep,
        // not transient histamine fluctuations.
        //
        // Implementation: during wakefulness, the adenosine LEVEL rises
        // as a saturating exponential (Process S). During sleep, the
        // glymphatic system directly clears adenosine from the
        // extracellular space, reducing the LEVEL at the configured
        // clearance rate. The homeostatic and coupling forces are
        // skipped for adenosine during sleep (see the `continue` in
        // the main loop above) — they would crash the level to the
        // resting baseline (0.20) in seconds, overriding the slow
        // (hours-timescale) glymphatic clearance and triggering
        // auto-wake almost immediately.
        //
        // The baseline stays at its resting value (0.20) throughout
        // sleep. When it wakes, the level is near 0.20 (after full
        // clearance) and the homeostatic force is re-enabled, but the
        // deviation is ~0 so there's no transient. The level then
        // begins accumulating again via the saturating exponential.
        //
        // Phase computation: we call recompute_derived() here to ensure
        // the effective levels (and thus the phase) reflect this tick's
        // updated raw levels. Without this, compute_phase() would use
        // stale effective levels from the previous tick, causing the
        // adenosine adjustment to operate on the wrong phase near
        // transitions. The subsequent recompute_derived() call in
        // sync_neurochemistry_to_state() will be redundant but harmless
        // (it recomputes the same values).
        self.recompute_derived_with_dt(dt_scale, params.network_levels);
        let adn_idx = NeurochemicalId::Adenosine as usize;
        let current_phase = self.compute_phase();
        // Sleep state follows the body alone: the network
        // (`network_asleep`) reports actual sleep even while the mind's
        // zone reads awake, and the stamped phase carries it the rest
        // of the way. A mind that declares sleep while the body is
        // awake gets wake-mode handling — adenosine keeps accumulating,
        // which is precisely the pressure that finally crosses the
        // switch (Process S rises during wake, never drains by
        // declaration; Daan, Beersma & Borbély 1984).
        if current_phase == MentalPhase::NREM || current_phase == MentalPhase::REM || network_asleep
        {
            // Sleep: Process S decays exponentially toward its lower
            // asymptote, with time constant chi_s.
            //
            // Daan, Beersma & Borbély (1984) derived chi_s from the
            // exponential decline of EEG slow-wave activity across
            // NREM-REM cycles, in baseline sleep and in recovery sleep
            // after 40.5 h of deprivation: chi_s = 4.2 h, the time to
            // reach 36.8% of the asymptote. The paired wake constant
            // chi_w = 18.2 h is used in the accumulation branch below, so
            // the two directions of Process S are now the same functional
            // form with the published constants.
            //
            // This used to be a *linear* decrement, tuned to walk from
            // 0.75 down to 0.20 over ~7.6 h. That made the two
            // directions asymmetric — exponential up, linear down — and
            // it set a clearance speed the model could never actually
            // complete. At the time it was fixed, the reason it mattered
            // was the (now retired) cholinergic rebound that needed
            // adenosine below 0.65 to produce REM — a walk from a 0.90
            // start took ~3.5 h of *uninterrupted* sleep, and Genesis
            // never slept that long in one bout. Measured over 48
            // simulated hours, adenosine was below 0.65 in 0.0% of NREM
            // ticks, ACh above 0.50 in 0.0%, and REM occupancy was
            // exactly 0%. REM entry no longer depends on adenosine at
            // all — the network's REM-on population owns it — but the
            // measurement is still the demonstration that the linear
            // rate could not discharge pressure over a night.
            //
            // Exponential decay is both what the two-process model
            // specifies and what repairs it: being proportional to the
            // distance above the asymptote, it clears 0.90 -> 0.65 in
            // ~1.9 h — inside the first or second NREM bout — so sleep
            // pressure discharges across an ordinary night.
            //
            // The glymphatic system is what physically removes
            // extracellular adenosine during sleep (Porkka-Heiskanen et
            // al., 1997); the exponential form here is the
            // phenomenological fit to that clearance.
            let chi_s = f64::from(params.adenosine_clearance_tau_hours).max(1e-6);
            let dt_hours = f64::from(dt_scale) * f64::from(DT) / 3600.0;
            let lower_asymptote = 0.20; // resting level; the baseline never moves
            let current_level = f64::from(self.chemicals[adn_idx].level_equiv());
            let new_level =
                lower_asymptote + (-dt_hours / chi_s).exp() * (current_level - lower_asymptote);
            self.chemicals[adn_idx].set_level_equiv(crate::state::sanitize::finite_clamp(
                new_level as f32,
                0.0,
                1.0,
            ));
        } else {
            // Awake or drowsy: adenosine LEVEL rises as a saturating
            // exponential toward an upper asymptote, following the
            // two-process model of sleep regulation (Daan, Beersma &
            // Borbély, 1984).
            //
            // Process S rises during wakefulness as:
            //   S(t+dt) = U - e^(-r'·dt) · (U - S(t))
            // where U is the upper asymptote and r' = 0.055/h is the
            // rise rate constant (τ = 18.2h). This gives a fast initial
            // rise that slows as S approaches U — matching the
            // exponential buildup of EEG slow-wave activity during
            // wakefulness.
            //
            // Biologically, adenosine accumulates in the extracellular
            // space (the level), not the set-point (the baseline). The
            // baseline stays at its resting value (0.20) at all times
            // — it is not modified during sleep. During wakefulness,
            // the LEVEL rises as ATP metabolism produces adenosine.
            // During sleep, the LEVEL is directly reduced by glymphatic
            // clearance (see above). This separation means an external
            // adjustment to the baseline (e.g. the startup wake cascade
            // clearing residual sleep pressure) is permanent — the
            // accumulation pushes the level, not the baseline.
            //
            // The rise is scaled by (1.0 + activity_coupling * arousal)
            // so sleep pressure builds faster during high arousal —
            // adenosine is a byproduct of ATP metabolism
            // (Porkka-Heiskanen et al., 2011). During Drowsy,
            // accumulation continues at a reduced rate (0.5×) rather
            // than pausing: adenosine production does not stop when
            // you get sleepy.
            //
            // (Daan, Beersma & Borbély, 1984; Borbély, 1982)
            let drowsy_factor = if current_phase == MentalPhase::Drowsy {
                0.5
            } else {
                1.0
            };
            let activity_factor =
                1.0 + f64::from(params.adenosine_activity_coupling) * f64::from(self.arousal);
            // Saturating exponential: S(t+dt) = U - exp(-r'·dt) · (U - S(t))
            // r' is per-hour; dt_scale converts ticks to seconds, so
            // dt_hours = dt_scale * DT (seconds per tick) / 3600.
            // With DT=0.1s and dt_scale=2.0 (200ms tick), dt_hours = 0.0000556.
            let dt_hours = f64::from(dt_scale) * f64::from(DT) / 3600.0;
            let r_prime =
                f64::from(params.adenosine_accumulation_rate) * activity_factor * drowsy_factor;
            let upper_asymptote = 0.95; // leave headroom below 1.0
            let current_level = f64::from(self.chemicals[adn_idx].level_equiv());
            let new_level =
                upper_asymptote - (-r_prime * dt_hours).exp() * (upper_asymptote - current_level);
            self.chemicals[adn_idx].set_level_equiv(crate::state::sanitize::finite_clamp(
                new_level as f32,
                0.0,
                1.0,
            ));
        }
        let adn_level_e = self.chemicals[adn_idx].level_equiv();
        self.chemicals[adn_idx].set_level_equiv(crate::state::sanitize::finite_clamp(
            adn_level_e,
            0.0,
            1.0,
        ));

        // Sleep-wake network drive on the monoaminergic and cholinergic
        // targets. The network owns the sleep stages, so no latch, threshold,
        // or phase gate lives here.
        //
        // Acetylcholine is high in waking and in REM and lowest in NREM:
        // basal forebrain microdialysis gives 0.34 pmol/10 min in NREM,
        // 0.58 in waking, and 0.77 in REM (Vazquez & Baghdoyan, 2001; cortical
        // ACh follows the same order, Marrosu et al., 1995). The target is a
        // linear map of the two network populations that drive it, LC (wake)
        // and REM-on, calibrated so NREM, waking, and REM sit at the
        // measured 0.34, 0.58, and 0.77.
        //
        // Serotonin (dorsal raphe) is steady in waking, reduced in NREM, and
        // near silent in REM (Monti & Jantos, 2008; Sakai & Crochet, 2001).
        // Its target tracks LC and is suppressed by the REM-on population:
        // steady states 0.39 waking, 0.22 NREM, 0.07 REM.
        if let Some(net) = params.network_levels {
            let rate = 0.001_f64 * f64::from(dt_scale);
            let relax = |chem: &mut Neurochemical, target: f32| {
                // Relaxation runs in level-equivalents: `target` and the
                // stored concentration are both mapped through the
                // chemical's affine unit map, so the exponential
                // approach is identical to the normalized model.
                let target = f64::from(target);
                let cur = f64::from(chem.level_equiv());
                let new_e =
                    target - (-rate).exp() * (target - cur);
                chem.set_level_equiv(crate::state::sanitize::finite_clamp(new_e as f32, 0.0, 1.0));
            };
            let (lc, vlpo, rem) = (net.lc, net.vlpo, net.rem);
            relax(
                &mut self.chemicals[NeurochemicalId::Acetylcholine as usize],
                ACH_BASE + ACH_FROM_LC * lc + ACH_FROM_REM * rem,
            );
            relax(
                &mut self.chemicals[NeurochemicalId::Serotonin as usize],
                (SRT_BASE + SRT_FROM_LC * lc - SRT_FROM_REM * rem).clamp(0.0, 1.0),
            );
            relax(
                &mut self.chemicals[NeurochemicalId::Norepinephrine as usize],
                (NE_FROM_LC * lc - NE_FROM_REM * rem).clamp(0.0, 1.0),
            );
            relax(
                &mut self.chemicals[NeurochemicalId::GABA as usize],
                GABA_BASE + GABA_FROM_VLPO * vlpo * (1.0 - rem) - GABA_FROM_REM * rem,
            );
            relax(
                &mut self.chemicals[NeurochemicalId::Histamine as usize],
                HIST_FROM_LC * lc,
            );
            relax(
                &mut self.chemicals[NeurochemicalId::Orexin as usize],
                OX_FROM_LC * lc,
            );
        }

        // BDNF recovery after stress: once cortisol has cleared below
        // the stress-phase gate (stress is over — cortisol's reachable
        // envelope tops out around ~0.08, so a 0.3 threshold could
        // never gate anything) and BDNF is still below its baseline
        // (depleted by chronic stress), BDNF gets a recovery boost
        // proportional to the serotonin level. Serotonin drives BDNF
        // expression — this is why SSRIs help depression (increasing
        // serotonin promotes BDNF recovery).
        //
        // This mechanism captures the neurobiological basis of stress
        // recovery: after chronic stress depletes BDNF (via cortisol
        // suppression), the recovery is driven by serotonin signaling,
        // not just passive homeostatic drift.
        let cort_level = self.chemicals[NeurochemicalId::Cortisol as usize].level_equiv();
        let srt_level = self.chemicals[NeurochemicalId::Serotonin as usize].level_equiv();
        let bdnf_baseline = self.chemicals[NeurochemicalId::BDNF as usize].baseline_equiv();
        let bdnf = &mut self.chemicals[NeurochemicalId::BDNF as usize];
        let bdnf_level = bdnf.level_equiv();
        if cort_level < STRESS_CORTISOL_GATE && bdnf_level < bdnf_baseline {
            let recovery = srt_level * params.bdnf_recovery_rate * dt_scale;
            bdnf.set_level_equiv(crate::state::sanitize::finite_clamp(
                bdnf_level + recovery,
                0.0,
                1.0,
            ));
        }

        // HPA axis cascade: CRH → ACTH → cortisol with time delays
        // and negative feedback.
        //
        // **Maturation gating**: the entire HPA cascade is gated by
        // `maturation_level`. During the stress hyporesponsive period
        // (maturation < 1.0), the cascade is attenuated or fully
        // dormant. This protects the developing brain from cortisol's
        // neurotoxic effects on synaptogenesis, ensuring maximal
        // plasticity during the training/teaching phase.
        //
        // At maturation 0.0: the cascade is fully dormant. CRH, ACTH,
        // and cortisol stay at zero. Stressors cannot produce cortisol.
        // At maturation 1.0: the cascade is fully online.
        //
        // In the biological HPA axis:
        // 1. CRH (hypothalamus) → ACTH (anterior pituitary) — fast
        // 2. ACTH → cortisol (adrenal cortex) — slower (minutes)
        // 3. Cortisol → negative feedback to CRH and ACTH — slow
        //
        // The cascade introduces time delays: CRH doesn't immediately
        // raise cortisol; it first raises ACTH, which then raises
        // cortisol. This creates a delayed, amplified stress response
        // that outlasts the initial trigger, and a slow negative
        // feedback that prevents runaway.
        //
        // The direct CRH→CORT coupling in the matrix is set to 0.0
        // (replaced by this cascade). Cortisol's negative feedback to
        // CRH (-0.10) remains in the matrix for the fast pathway.
        let maturation = crate::state::sanitize::finite_clamp(params.maturation_level, 0.0, 1.0);
        let crh_eff = self.effective_levels[NeurochemicalId::CRH as usize];
        let cort_eff = self.effective_levels[NeurochemicalId::Cortisol as usize];

        // Step 1: CRH drives ACTH production (delayed approach)
        // ACTH approaches a target set by CRH effective level, scaled
        // by maturation. When immature, ACTH can't rise even if CRH
        // is elevated — the pituitary is unresponsive.
        // Use exponential approach for time-invariance: rate 0.2/sec
        // → time constant ~5 seconds. The previous `* 0.02 * dt_scale`
        // was a per-tick rate scaled by dt_scale, which is only
        // correct at the reference tick rate.
        //
        // Pituitary responsivity is modulated by two circulating
        // peptides, both acting on the corticotroph rather than on
        // CRH itself:
        // - Vasopressin potentiates CRH-evoked ACTH release through
        //   V1b (V3) receptors — AVP alone is a weak secretagogue but
        //   synergizes strongly with CRH, and V1b−/− mice lose the
        //   AVP-driven ACTH rise entirely (Tanoue et al., JCI 2002;
        //   Endotext). This is how stress co-secretion of AVP
        //   amplifies the axis.
        // - Oxytocin attenuates the axis — the endocrine arm of
        //   social buffering (Heinrichs et al., Biol Psychiatry
        //   2003; Neumann et al., J Neuroendocrinol 2000). Bounded
        //   below at 0.5 so the axis can be damped, never abolished.
        let vp_dev = (self.effective_levels[NeurochemicalId::Vasopressin as usize]
            - self.chemicals[NeurochemicalId::Vasopressin as usize].baseline_equiv())
            .max(0.0);
        let oxy_dev = (self.effective_levels[NeurochemicalId::Oxytocin as usize]
            - self.chemicals[NeurochemicalId::Oxytocin as usize].baseline_equiv())
            .max(0.0);
        let pituitary_gain = (1.0 + VASOPRESSIN_ACTH_POTENTIATION * vp_dev
            - OXYTOCIN_HPA_ATTENUATION * oxy_dev)
            .clamp(0.5, 1.8);
        // Basal drive: the SCN's tonic circadian secretion — the HPA
        // axis is never silent in a living body. Scaled by maturation
        // (SHRP blunts the whole axis) and the pituitary gain, exactly
        // like the CRH drive it sits beside.
        let acth_target = (crh_eff * 0.8 + HPA_BASAL_DRIVE * self.hpa_circadian_factor())
            * maturation
            * pituitary_gain;
        let acth_alpha = 1.0 - (-0.2 * dt).exp();
        // ACTH integrates in level-equivalents and is stored as a
        // plasma concentration: `acth_equiv = acth_nM / ACTH_SPAN_NM`.
        let mut acth_e = self.acth / ACTH_SPAN_NM;
        acth_e += (acth_target - acth_e) * acth_alpha;
        acth_e = crate::state::sanitize::finite_clamp(acth_e, 0.0, 1.0);
        self.acth = acth_e * ACTH_SPAN_NM;

        // Step 2: ACTH drives cortisol release
        // ACTH stimulates cortisol production in the adrenal cortex.
        // Scaled by maturation — the adrenal cortex is unresponsive
        // during the SHRP.
        //
        // Applied directly to level (first-order). Convention in this
        // file is `rate_per_tick * dt_scale` for direct level updates
        // (dt_scale = dt/DT, time-invariant). 0.001/step at the 10 Hz
        // reference rate equals the documented 0.01/sec production
        // rate (0.01 * DT = 0.001), integrated once (not through
        // velocity, which would integrate twice and make the rate
        // proportional to dt² — far weaker than intended).
        //
        // Runaway is prevented by the nonlinear CORTISOL_CLEARANCE_RATE
        // (applied below, proportional to level above baseline) and the
        // first-order metabolic decay (CORTISOL_METABOLIC_RATE, applied
        // in the main loop). At equilibrium: production = decay +
        // clearance, which for ACTH ~0.3 gives cortisol ~0.06 —
        // elevated but well below the 0.80 hard clamp. When the
        // stressor ends and the CRH drive drops, both decay mechanisms
        // pull cortisol back toward the circadian basal floor — not to
        // zero; a living axis never goes fully quiet.
        let cort_idx = NeurochemicalId::Cortisol as usize;
        let acth_drive_per_tick = acth_e * 0.001 * maturation;
        {
            let cort = &mut self.chemicals[cort_idx];
            let mut level_e = cort.level_equiv() + acth_drive_per_tick * dt_scale;
            level_e = crate::state::sanitize::finite_clamp(level_e, 0.0, 1.0);
            cort.set_level_equiv(level_e);
        }

        // Compute cortisol excess once for the negative feedback
        // steps and clearance below.
        let cort_baseline = self.chemicals[cort_idx].baseline_equiv();
        let cort_excess =
            (self.chemicals[cort_idx].level_equiv() - cort_baseline).max(0.0);

        // Step 3: Cortisol negative feedback to ACTH
        // High cortisol suppresses ACTH (long-loop negative feedback).
        // The HPA_CORTISOL_FEEDBACK_RATE (0.02) is 4× stronger than
        // the previous value (0.005), closing the negative feedback
        // loop on the same timescale as the ACTH response. This is
        // the primary brake on runaway cortisol.
        // `dt_scale` is correct here: this is a direct level update
        // (not a velocity force), so `rate * dt_scale = rate * dt / DT`
        // is time-invariant.
        acth_e -= cort_eff * HPA_CORTISOL_FEEDBACK_RATE * dt_scale;
        acth_e = crate::state::sanitize::finite_clamp(acth_e, 0.0, 1.0);
        self.acth = acth_e * ACTH_SPAN_NM;

        // Step 3b: Cortisol negative feedback to CRH
        // High cortisol inhibits hypothalamic CRH neurons, shutting
        // off the stressor signal. This is already present in the
        // coupling matrix as CORT→CRH = -0.10, which propagates
        // through the velocity system. The strong ACTH negative
        // feedback above is the primary long-loop brake; adding a
        // direct CRH suppression here proved too strong and drove
        // resting CRH to zero, removing the tonic HPA drive. The
        // matrix entry provides the fast feedback without
        // overwhelming baseline CRH.

        // Step 4: Cortisol metabolic clearance (hepatic 11β-HSD).
        //
        // Cortisol is cleared from the bloodstream by the liver. The
        // clearance is nonlinear — proportional to how far cortisol
        // is ABOVE its baseline. This is the critical negative
        // feedback that prevents cortisol from getting stuck at the
        // hard clamp.
        //
        // At rest (cortisol = baseline): clearance = 0, no effect.
        // Under stress (cortisol >> baseline): clearance is strong,
        // creating a soft ceiling that prevents cortisol from pinning
        // at the 0.80 clamp. When the stressor ends and arousal
        // drops, the coupling forces weaken and clearance + the
        // homeostatic force pull cortisol back to baseline.
        //
        // This models the biological upregulation of 11β-HSD2 under
        // sustained high cortisol. See CORTISOL_CLEARANCE_RATE for the
        // full rationale.
        //
        // The decay is exponential, not `level *= 1 - rate` (Euler). The
        // Euler form is only first-order accurate and is step-size
        // dependent: at dt_scale 5 (a 1 s step) it removes 5x the
        // fraction that 5 steps of 0.2 s would, so cortisol settled at a
        // different level purely because of *how often* the body was
        // ticked. That is exactly the coupling defect this file is
        // being fixed for — the body's chemistry must not depend on the
        // caller's cadence. `exp(-x)` with x = rate * dt / DT composes
        // exactly over sub-steps, matching every other decay here and
        // the AChE clearance a few lines above.
        let clearance_exponent = CORTISOL_CLEARANCE_RATE * cort_excess * dt_scale;
        {
            let cort = &mut self.chemicals[cort_idx];
            // The clearance multiplies the level-equivalent — the
            // normalized stress increment above basal tone — so the
            // 200 nM basal offset is never decayed away.
            let level_e = cort.level_equiv() * (-clearance_exponent).exp();
            cort.set_level_equiv(crate::state::sanitize::finite_clamp(level_e, 0.0, 1.0));
        }

        // Tonic/phasic dynamics: phasic decays quickly (seconds),
        // tonic changes slowly (minutes). The tonic level tracks
        // the sustained concentration, while phasic represents
        // transient burst events that decay rapidly.
        //
        // For dopamine: tonic activates D2 (high-affinity, inhibitory,
        // mood maintenance), phasic activates D1 (low-affinity,
        // excitatory, reward signaling).
        // For serotonin: tonic activates 5-HT1A (high-affinity,
        // anxiolytic), phasic activates 5-HT2A (low-affinity,
        // excitatory).
        for chem in &mut self.chemicals {
            // Phasic decay: fast exponential decay (seconds timescale).
            // At the 10 Hz integration step with 0.80 decay, phasic halves in
            // ~3 steps (~0.3 seconds), reaching near-zero in ~10 steps (~1 s).
            // `phasic` is a burst *increment* in nM above ambient, so it
            // clamps to [0, span] — the molar image of the old [0, 1].
            let span = chem.nm_per_equiv();
            chem.phasic *= 0.80f32.powf(dt_scale);
            chem.phasic = crate::state::sanitize::finite_clamp(chem.phasic, 0.0, span);

            // Tonic approach: slowly tracks the current level.
            // Rate 0.002/step at 10 Hz = 0.02/sec → time constant ~50
            // seconds. This is the slow background level that changes
            // over minutes, distinct from the fast phasic bursts.
            // The approach runs in level-equivalents (an affine map
            // preserves the exponential approach exactly) and commits
            // back as a concentration.
            // Use f64 arithmetic for the slow tonic accumulator.
            let spec = chem.spec();
            let tonic_e = f64::from((chem.tonic - spec.offset_nm) / spec.span_nm);
            let level_e = f64::from(chem.level_equiv());
            let new_tonic_e = tonic_e + (level_e - tonic_e) * 0.002_f64 * f64::from(dt_scale);
            chem.tonic = crate::state::sanitize::finite_clamp(
                spec.offset_nm + new_tonic_e as f32 * spec.span_nm,
                0.0,
                spec.max_nm,
            );
        }

        // Vesicular pool recovery: synthesis and reuptake slowly
        // replenish the vesicular pool after depletion from impulses.
        // Synthesis recovery is slow (rate 0.001/tick → ~100 seconds
        // to fully replenish from empty). Reuptake recovery is
        // proportional to the current level (some neurotransmitter
        // is recycled back into vesicles).
        for chem in &mut self.chemicals {
            // Synthesis: slow linear recovery toward full pool
            chem.vesicular_pool += (1.0 - chem.vesicular_pool) * 0.001 * dt_scale;
            // Reuptake: proportional to current level (recycling).
            // `level_equiv` keeps the normalized-domain gain.
            chem.vesicular_pool += chem.level_equiv() * 0.0005 * dt_scale;
            chem.vesicular_pool =
                crate::state::sanitize::finite_clamp(chem.vesicular_pool, 0.0, 1.0);
        }

        // Narcolepsy modeling: when orexin is very low (<0.10), the
        // sleep-wake flip-flop becomes unstable — the system can
        // suddenly transition to sleep without sufficient adenosine
        // buildup. This models narcolepsy/cataplexy, where loss of
        // orexin neurons causes sudden sleep attacks.
        //
        // Orexin normally stabilizes the flip-flop by exciting
        // histamine and NE. Without orexin, histamine drops rapidly,
        // causing sudden sleep transitions even when adenosine is
        // not high enough to trigger normal sleep.
        let orexin_level = self.chemicals[NeurochemicalId::Orexin as usize].level_equiv();
        if orexin_level < 0.10 {
            // Sudden histamine drop (cataplexy/sleep attack)
            let narcolepsy_force = (0.10 - orexin_level) * 0.05 * dt_scale;
            let hist = &mut self.chemicals[NeurochemicalId::Histamine as usize];
            let hist_e = hist.level_equiv() - narcolepsy_force;
            hist.set_level_equiv(crate::state::sanitize::finite_clamp(hist_e, 0.0, 1.0));
        }

        // Hard clamps on cortisol and NE to prevent runaway stress/arousal.
        // These are safety mechanisms in case the emotional regulator fails
        // or coupling forces push beyond safe limits.
        // Use finite_clamp for NaN safety: native clamp passes NaN through.
        {
            let cort = &mut self.chemicals[NeurochemicalId::Cortisol as usize];
            // `params.cortisol_max` / `params.ne_max` are normalized
            // ceilings; clamp the level-equivalent, then commit nM.
            let level_e = crate::state::sanitize::finite_clamp(
                cort.level_equiv(),
                0.0,
                params.cortisol_max,
            );
            cort.set_level_equiv(level_e);
        }
        {
            let ne = &mut self.chemicals[NeurochemicalId::Norepinephrine as usize];
            let level_e = crate::state::sanitize::finite_clamp(
                ne.level_equiv(),
                0.0,
                params.ne_max,
            );
            ne.set_level_equiv(level_e);
        }

        // Receptor adaptation: split into two mechanisms.
        //
        // 1. Desensitization (fast, phosphorylation-based, reversible in
        //    minutes): responds quickly to high levels. The
        //    desensitization_factor decreases when level > baseline and
        //    recovers toward 1.0 when level ≤ baseline.
        //
        // 2. Internalization (slow, membrane removal, reversible in hours):
        //    responds to sustained high levels. The internalization_factor
        //    decreases slowly when level > baseline and recovers very
        //    slowly toward 1.0 when level ≤ baseline.
        //
        // Additionally, receptor_sensitivity itself adapts (the original
        // mechanism, representing total receptor count changes over
        // days/weeks). Asymmetric rates: downregulation is fast,
        // upregulation is 3x slower.
        //
        // 3. Sleep receptor resensitization: during sleep, all three
        //    receptor mechanisms (sensitivity, desensitization,
        //    internalization) recover toward 1.0 UNCONDITIONALLY —
        //    not gated on level-baseline deviation. This is the
        //    biological basis of sleep restoration: the brain uses
        //    the low-activity window to restore receptor function
        //    regardless of neurotransmitter levels. Without this,
        //    the system enters a "receptor burnout trap" where
        //    chronic stress elevates raw levels, receptors
        //    downregulate, effective levels collapse, but raw
        //    levels stay above the drifted baselines so the
        //    deviation-gated recovery never triggers.
        //    (Vyazovskiy et al., 2008; Raczkowski et al., 2018)
        let sleep_resens = params.receptor_resensitization_rate;
        for chem in &mut self.chemicals {
            let chem_id = NeurochemicalId::from_u8(chem.id);
            let chem_adapt_rate = adaptation_rate * chem_id.receptor_adaptation_multiplier();

            // Deviation in level-equivalents — the normalized domain
            // the adaptation gains were calibrated in.
            let deviation = chem.level_equiv() - chem.baseline_equiv();

            // Receptor adaptation: each receptor factor adapts based on
            // the effective deviation (raw deviation scaled by receptor
            // health). This ensures that downregulation is proportional
            // to actual receptor stimulation, not raw ligand
            // concentration. When receptors are burnt out, effective
            // deviation is small, so downregulation is weak — allowing
            // receptor turnover to slowly restore function.
            //
            // Receptor turnover (RECEPTOR_TURNOVER_RATE) provides a
            // slow background recovery toward 1.0 that models
            // continuous receptor replacement. It's normally
            // overwhelmed by deviation-gated downregulation, but when
            // downregulation is weak (burnout), turnover slowly
            // restores receptor function. See the constant docs above
            // for the full rationale and calibration.
            // Effective deviation: scale the raw deviation by receptor
            // health. Receptor downregulation is driven by receptor
            // activation (effective signaling), not by raw ligand
            // concentration. When receptors are burnt out, effective
            // deviation is small, so downregulation is weak — allowing
            // receptor turnover to slowly restore function.
            //
            // Biologically, receptor downregulation responds to receptor
            // stimulation (effective signaling), not raw concentration.
            // When receptors are burnt out, effective stimulation is low,
            // so there's no biological reason to downregulate further.
            let receptor_health = chem.receptor_sensitivity
                * chem.desensitization_factor
                * chem.internalization_factor;
            let effective_deviation = deviation * receptor_health;

            // Receptor turnover: slow background recovery toward 1.0.
            // Models continuous receptor replacement (half-life days
            // to weeks). Normally overwhelmed by deviation-gated
            // downregulation, but when downregulation is weak (low
            // effective deviation due to burnout), turnover slowly
            // restores receptor function.
            //
            // Each factor's turnover is proportional to its adaptation
            // rate (1.0×, 0.2×, 0.05× for sensitivity, desensitization,
            // internalization respectively). This ensures that:
            // - In normal overstimulation: desens/intern stay near 1.0
            //   (their slow turnover is overwhelmed by downregulation),
            //   keeping health high and sensitivity at its floor.
            // - In extreme burnout: desens/intern recover slowly enough
            //   that health stays low, allowing sensitivity turnover
            //   to overcome the weak (health-scaled) downregulation.
            let sens_turnover = RECEPTOR_TURNOVER_RATE * dt_scale;
            let desens_turnover = RECEPTOR_TURNOVER_RATE * 0.2 * dt_scale;
            let intern_turnover = RECEPTOR_TURNOVER_RATE * 0.05 * dt_scale;

            // Receptor sensitivity adaptation (slow, days/weeks)
            {
                let rate = if deviation > 0.0 {
                    chem_adapt_rate // downregulation: fast
                } else {
                    chem_adapt_rate * 0.3 // upregulation: 3x slower
                };
                // Use effective deviation for downregulation, raw
                // deviation for upregulation (upregulation should
                // respond to actual low levels, not effective levels).
                let adapt_deviation = if deviation > 0.0 {
                    effective_deviation
                } else {
                    deviation
                };
                chem.receptor_sensitivity -= adapt_deviation * rate * dt_scale;
            }
            // Sleep resensitization: unconditional recovery toward 1.0
            if sleep_resens > 0.0 {
                chem.receptor_sensitivity +=
                    (1.0 - chem.receptor_sensitivity) * sleep_resens * dt_scale;
            }
            // Receptor turnover (background recovery, proportional to
            // sensitivity's fast adaptation rate)
            chem.receptor_sensitivity += (1.0 - chem.receptor_sensitivity) * sens_turnover;
            // Floor at 0.5: maximum receptor density decrease is ~50%,
            // the worst physiological case reported in the literature.
            // Key data points:
            // - D2/D3 (chronic stimulant abuse): 10-25% reduction
            //   (Volkow et al.; meta-analysis effect size -0.76,
            //    Bertoletti et al., JAMA Psychiatry 2017)
            // - β2AR (chronic albuterol, 2 weeks): 22-42% pulmonary
            //   reduction (Hayes et al., 1996)
            // - Oxytocin receptor (10-day continuous infusion): ≥50%
            //   in all target fields (Endocrinology 130:2602, 1992)
            // - 5-HT2A (chronic SSRI): 11-38% decrease
            // - MOR (chronic morphine): "small reduction in total
            //   receptor number" — the 70-80% loss is functional
            //   desensitization, not density (Chen et al., PNAS 1989)
            // The previous 0.1 floor allowed 90% reduction, which
            // combined with desensitization and internalization floors
            // produced a 1000× effective level reduction — biologically
            // absurd. 0.5 ensures graceful degradation: even at maximum
            // burnout, effective levels retain enough signal for basic
            // function and self-recovery.
            chem.receptor_sensitivity =
                crate::state::sanitize::finite_clamp(chem.receptor_sensitivity, 0.5, 2.0);

            // Desensitization (fast, minutes): responds to current deviation.
            // Rate is much slower than receptor sensitivity — desensitization
            // operates on a minutes timescale, not seconds.
            // Use effective deviation for downregulation.
            let desens_rate = chem_adapt_rate * 0.2;
            {
                let adapt_deviation = if deviation > 0.0 {
                    effective_deviation
                } else {
                    deviation
                };
                if deviation > 0.0 {
                    chem.desensitization_factor -= adapt_deviation * desens_rate * dt_scale;
                } else {
                    // Recovery toward 1.0
                    chem.desensitization_factor +=
                        (-adapt_deviation) * desens_rate * 0.5 * dt_scale;
                }
            }
            // Sleep resensitization: unconditional recovery toward 1.0
            if sleep_resens > 0.0 {
                chem.desensitization_factor +=
                    (1.0 - chem.desensitization_factor) * sleep_resens * dt_scale;
            }
            // Receptor turnover (background recovery, proportional to
            // desensitization's moderate adaptation rate)
            chem.desensitization_factor += (1.0 - chem.desensitization_factor) * desens_turnover;
            // Floor at 0.2: maximum functional desensitization is ~80%,
            // per the literature on chronic agonist exposure:
            // - MOR (chronic morphine, 3+ days): 70-80% loss of
            //   receptor function via PKC-mediated uncoupling
            //   (Bailey et al., PMC2695152)
            // - β2AR (full agonist, epinephrine): ~70-80%
            //   desensitization of adenylyl cyclase response
            //   (January et al., JBC 1997)
            // - 5-HT1A (chronic SSRI): desensitization at G-protein
            //   coupling level, not receptor number (Blier et al.)
            // Note: this is functional uncoupling (phosphorylation/
            // arrestin), NOT receptor density loss — density is
            // handled by receptor_sensitivity above.
            chem.desensitization_factor =
                crate::state::sanitize::finite_clamp(chem.desensitization_factor, 0.2, 1.0);

            // Internalization (slow, hours): responds to sustained high levels.
            // Much slower than desensitization — membrane protein recycling
            // operates on an hours timescale.
            // Use effective deviation for downregulation.
            let intern_rate = chem_adapt_rate * 0.05;
            {
                let adapt_deviation = if deviation > 0.0 {
                    effective_deviation
                } else {
                    deviation
                };
                if deviation > 0.0 {
                    chem.internalization_factor -= adapt_deviation * intern_rate * dt_scale;
                } else {
                    // Very slow recovery toward 1.0
                    chem.internalization_factor +=
                        (-adapt_deviation) * intern_rate * 0.2 * dt_scale;
                }
            }
            // Sleep resensitization: unconditional recovery toward 1.0
            if sleep_resens > 0.0 {
                chem.internalization_factor +=
                    (1.0 - chem.internalization_factor) * sleep_resens * dt_scale;
            }
            // Receptor turnover (background recovery, proportional to
            // internalization's slow adaptation rate)
            chem.internalization_factor += (1.0 - chem.internalization_factor) * intern_turnover;
            // Floor at 0.45: maximum internalization is ~55%, per
            // the literature on agonist-induced receptor endocytosis:
            // - β2AR (epinephrine, full agonist, 30 min): 55%
            //   internalized (January et al., JBC 1997)
            // - MOR (DAMGO, 30 min): 50-58% internalized
            //   (Science Advances, 2025)
            // - β2AR (weak agonists): 0-17% — internalization is
            //   agonist-dependent
            // - Cardiac β-AR (isoproterenol): ~50% lost in 10 min,
            //   85% recycled in 20 min (rapid recovery)
            //   (Lohse et al., Circ Res 1984)
            // Previous 0.1 floor allowed 90% internalization, which
            // is far beyond any reported physiological maximum.
            chem.internalization_factor =
                crate::state::sanitize::finite_clamp(chem.internalization_factor, 0.45, 1.0);
        }

        // Baseline adaptation: the set-point itself drifts toward the
        // sustained level. This is emotional development — chronic
        // stress raises the cortisol baseline (the system "expects" more
        // stress), chronic well-being raises the serotonin baseline.
        //
        // A restoring force toward the genetic default prevents permanent
        // drift. Without this, chronic stress could permanently raise the
        // cortisol baseline with no recovery — the system would "forget"
        // its healthy set-point.
        //
        // The restoring force is equal to the adaptation rate (100%),
        // not 20% as in v2/v3. The previous 20% ratio was too weak: when
        // cortisol was high (level=1.0) and baseline had drifted to 0.6,
        // the deviation force (0.4 * rate) overwhelmed the restoring
        // force (0.08 * rate), so the baseline kept rising and stress
        // became self-reinforcing. With equal forces, the baseline
        // reaches an equilibrium that's the average of the current level
        // and the genetic default — it still adapts to sustained states,
        // but can't run away from the healthy set-point. Only very
        // prolonged, sustained states will shift the baseline
        // significantly, and recovery happens naturally when the
        // stressor ends.
        //
        // (Ramsay & Woods, 2014 — homeostatic regulation of set-points)
        for chem in &mut self.chemicals {
            // Adenosine has its own dedicated sleep-pressure mechanism
            // (metabolic accumulation / glymphatic clearance) that
            // directly modifies its baseline. The general baseline
            // adaptation would fight with that mechanism — pulling the
            // adenosine baseline back toward the genetic default while
            // the sleep pressure mechanism is trying to raise it. So
            // we skip adenosine here and let its dedicated mechanism
            // handle baseline drift.
            //
            // Cortisol and CRH are stress hormones with zero baseline
            // — their baselines should never adapt (they have no
            // homeostatic set-point, just a leaky integrator to zero).
            let chem_id = NeurochemicalId::from_u8(chem.id);
            if chem_id == NeurochemicalId::Adenosine
                || chem_id == NeurochemicalId::Cortisol
                || chem_id == NeurochemicalId::CRH
            {
                continue;
            }
            let deviation = chem.level_equiv() - chem.baseline_equiv();
            let genetic_baseline = chem_id.default_baseline();
            let base_rate = baseline_adaptation_rate * dt_scale;
            // Restoring force toward the genetic baseline. The rate is
            // now 10x slower than the original, preventing the
            // self-reinforcing trap where high levels push baselines up,
            // weakening the homeostatic restoring force. The slower
            // rate gives the homeostatic force time to pull levels
            // toward genetic baselines before the baselines can adapt.
            let restoring = (genetic_baseline - chem.baseline_equiv()) * base_rate;
            // Baseline adapts in level-equivalents and commits back
            // as a concentration; the [0.05, 0.95] clamp is the
            // normalized-domain bound it always was.
            chem.set_baseline_equiv(crate::state::sanitize::finite_clamp(
                chem.baseline_equiv() + deviation * base_rate + restoring,
                0.05,
                0.95,
            ));
        }

        // ─── Metaplasticity: the coupling matrix self-modifies ───
        //
        // The coupling matrix defines how neurochemicals influence
        // each other. Metaplasticity means this matrix itself is
        // plastic — it adapts based on sustained emotional states.
        //
        // This is "the system learning how to learn." Chronic stress
        // reshapes how neurochemicals interact, making the system
        // less reactive (allostatic adaptation). Sustained wellbeing
        // makes it more responsive.
        //
        // Biological grounding:
        // - Chronic stress alters receptor expression and signaling
        //   pathways, changing how neurotransmitters interact (McEwen,
        //   2007). The amygdala becomes hyperreactive, the PFC
        //   becomes hyporeactive — the coupling structure changes.
        // - Sustained positive states strengthen synaptic connections
        //   (long-term potentiation is modulated by dopamine and
        //   serotonin).
        //
        // The adaptation uses TONIC levels (sustained over minutes),
        // not momentary levels, so it responds to emotional history
        // rather than transient fluctuations.
        //
        // The process is gated by plasticity_gate — metaplasticity
        // only occurs when BDNF is high and cortisol is low (the
        // system is in a learning-capable state). Chronic stress
        // suppresses BDNF, which suppresses plasticity_gate, which
        // suppresses metaplasticity — a protective mechanism that
        // prevents stress from permanently rewiring the brain.
        // Recovery (BDNF restoration via serotonin) re-enables
        // metaplasticity, allowing the system to re-adapt.
        //
        // A restoring force toward the default matrix prevents
        // permanent drift, modeling homeostatic regulation of the
        // coupling structure (Ramsay & Woods, 2014).
        let meta_rate = params.metaplasticity_rate;
        if meta_rate > 0.0 && self.plasticity_gate > 0.1 {
            // Emotional context from tonic (sustained) levels,
            // measured as deviation from baseline. This ensures
            // neutral states produce zero adaptation signal.
            let cort_idx = NeurochemicalId::Cortisol as usize;
            let da_idx_m = NeurochemicalId::Dopamine as usize;
            let srt_idx_m = NeurochemicalId::Serotonin as usize;

            // Tonic/baseline deviations in level-equivalents — the
            // normalized domain the dead-zone and gains were tuned in.
            let cort_tonic = self.chemicals[cort_idx].tonic_equiv();
            let cort_base = self.chemicals[cort_idx].baseline_equiv();
            let da_tonic = self.chemicals[da_idx_m].tonic_equiv();
            let da_base = self.chemicals[da_idx_m].baseline_equiv();
            let srt_tonic = self.chemicals[srt_idx_m].tonic_equiv();
            let srt_base = self.chemicals[srt_idx_m].baseline_equiv();

            // Stress signal: cortisol tonic above baseline → stress
            // Wellbeing signal: DA + SRT tonic above baseline, cortisol at/below baseline
            //
            // A small dead zone prevents sub-threshold tonic drift from
            // producing spurious metaplasticity. Metaplasticity should
            // respond to sustained, meaningful emotional deviations, not
            // numerical noise or slow equilibrium drift.
            let dead_zone = 0.05;
            let stress =
                crate::state::sanitize::finite_clamp(cort_tonic - cort_base - dead_zone, 0.0, 1.0);
            let wellbeing =
                (crate::state::sanitize::finite_clamp(da_tonic - da_base - dead_zone, 0.0, 1.0)
                    + crate::state::sanitize::finite_clamp(
                        srt_tonic - srt_base - dead_zone,
                        0.0,
                        1.0,
                    ))
                    * 0.5
                    * (1.0 - stress);

            // Gate by plasticity (BDNF-dependent)
            let gate = self.plasticity_gate * meta_rate * dt_scale;

            for (i, (default_row, current_row)) in DEFAULT_COUPLING_MATRIX
                .iter()
                .zip(self.coupling_matrix.iter_mut())
                .enumerate()
            {
                for (j, (&default_val, current)) in
                    default_row.iter().zip(current_row.iter_mut()).enumerate()
                {
                    if i == j {
                        continue;
                    }
                    if default_val == 0.0 {
                        continue;
                    }

                    // Restoring force toward default (75% of adaptation).
                    // Strengthened relative to the emotional stress/wellbeing
                    // adjustments so that sub-threshold drift and feedback
                    // loops cannot permanently lock the matrix away from
                    // its homeostatic set-point.
                    let restoring = (default_val - *current) * gate * 0.75;

                    // Stress adaptation: weaken excitatory (positive)
                    // couplings, strengthen inhibitory (negative) ones.
                    // The brain becomes less reactive under chronic
                    // stress — excitatory pathways are dampened, while
                    // inhibitory pathways are reinforced to maintain
                    // stability.
                    //
                    // Both adjustments are negative: excitatory couplings
                    // are reduced (toward zero), and inhibitory couplings
                    // are made more negative (away from zero). The
                    // inhibitory strengthening is half the excitatory
                    // weakening, matching the asymmetry in the original
                    // design.
                    let stress_adj = if *current > 0.0 {
                        -stress * gate * current.abs()
                    } else {
                        -stress * gate * current.abs() * 0.5
                    };

                    // Wellbeing adaptation: strengthen excitatory
                    // couplings slightly. The brain becomes more
                    // responsive when things are going well.
                    let wellbeing_adj = if *current > 0.0 {
                        wellbeing * gate * 0.5
                    } else {
                        0.0
                    };

                    *current += restoring + stress_adj + wellbeing_adj;

                    // Clamp to prevent extreme values
                    let max = default_val.abs().max(0.5) * 2.0;
                    *current = crate::state::sanitize::finite_clamp(*current, -max, max);
                }
            }
        }

        // Recompute all derived fields with the new state
        self.recompute_derived_with_dt(dt_scale, params.network_levels);
    }

    /// Advance the neurochemical system by one tick with explicit
    /// rate parameters.
    ///
    /// This is a convenience wrapper around [`tick_with_params`] that
    /// constructs a [`NeuroTickParams`] from the individual parameters.
    /// The `dt` and `coupling_scale` use the default constants.
    ///
    /// # Parameters
    /// - `homeostatic_rate`: how fast chemicals return to baseline
    ///   (typically 0.001–0.01)
    /// - `damping`: velocity retention over the reference interval `DT`
    ///   (typically 0.85–0.95). Clamped to (0, 1] at the dynamics
    ///   boundary so it cannot express exponential growth.
    /// - `adaptation_rate`: how fast receptor sensitivity adapts
    ///   (typically 0.0001–0.001, much slower than homeostatic drift)
    /// - `baseline_adaptation_rate`: how fast baselines shift
    ///   (typically 0.00001–0.0001, slower still — this is emotional
    ///   development over hours/days)
    pub fn tick(
        &mut self,
        homeostatic_rate: f32,
        damping: f32,
        adaptation_rate: f32,
        baseline_adaptation_rate: f32,
    ) {
        let params = NeuroTickParams {
            homeostatic_rate,
            damping,
            adaptation_rate,
            baseline_adaptation_rate,
            ..NeuroTickParams::DEFAULT
        };
        self.tick_with_params(&params);
    }

    /// Convenience: tick with default parameters suitable for a
    /// ~100ms update interval.
    pub fn tick_default(&mut self) {
        self.tick_with_params(&NeuroTickParams::DEFAULT);
    }
}

// ─────────────────────────────────────────────────────────────────
//  NeuroTickParams
// ─────────────────────────────────────────────────────────────────

/// Customizable parameters for the neurochemical dynamics tick.
///
/// This struct encapsulates all tunable parameters for the tick
/// dynamics, allowing different configurations without changing the
/// core algorithm. The default values are tuned for the 100 ms
/// integration step (DT = 0.1 seconds).
/// Firing of the sleep-wake network's populations, each normalized to its
/// saturating maximum: `lc` (wake-promoting locus coeruleus), `vlpo`
/// (sleep-promoting ventrolateral preoptic area), and `rem` (REM-on). All
/// lie in `[0, 1]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NetworkLevels {
    pub lc: f32,
    pub vlpo: f32,
    pub rem: f32,
}

/// Release targets as linear functions of the network populations. The
/// coefficients are fit to the network's measured stage means (wake, NREM,
/// REM) and to the release data they are meant to reproduce; the fit and its
/// tolerances are in tests/network_calibration.rs.
///
/// Acetylcholine rises with LC (wake) and REM-on: it is high in waking and
/// REM and lowest in NREM (Vazquez & Baghdoyan 2001).
pub const ACH_BASE: f32 = 0.2895;
pub const ACH_FROM_LC: f32 = 0.3017;
pub const ACH_FROM_REM: f32 = 0.4512;
/// Serotonin (dorsal raphe) tracks LC, is reduced in NREM, and is near silent
/// in REM (Monti & Jantos 2008; Sakai & Crochet 2001).
pub const SRT_BASE: f32 = 0.1904;
pub const SRT_FROM_LC: f32 = 0.2073;
pub const SRT_FROM_REM: f32 = 0.1516;
/// Norepinephrine tracks LC and is silent in REM (Aston-Jones & Bloom 1981).
pub const NE_FROM_LC: f32 = 0.3121;
pub const NE_FROM_REM: f32 = 0.0425;
/// GABA is released by VLPO in NREM and falls in REM even though VLPO is
/// active then: the GABA-to-ACh ratio drops 68% in REM, always through GABA
/// (SLEEP 2012). The REM term is the data, not the VLPO population.
pub const GABA_BASE: f32 = 0.4909;
pub const GABA_FROM_VLPO: f32 = 0.4341;
pub const GABA_FROM_REM: f32 = 0.2018;
/// Histamine (tuberomammillary nucleus) and orexin (lateral hypothalamus) are
/// wake-active and silent in sleep (Saper et al. 2001; Mileykovskiy et al.
/// 2005). Both follow LC, anchored to their waking baselines of 0.30 at the
/// waking LC level of 0.963 (see tests/network_calibration.rs).
pub const HIST_FROM_LC: f32 = 0.3115;
pub const OX_FROM_LC: f32 = 0.3115;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NeuroTickParams {
    /// How fast chemicals return to their baseline (typically 0.02–0.05).
    /// This is the PRIMARY regulatory mechanism — synthesis, release,
    /// reuptake, and autoreceptor feedback maintain baseline levels.
    /// Neuromodulatory coupling effects are SECONDARY and should not
    /// overwhelm homeostasis. At 0.04, the homeostatic force dominates
    /// the sum of coupling forces even when multiple chemicals are
    /// depleted simultaneously, preventing the "death spiral" where
    /// depleted chemicals hold each other at zero via coupling.
    /// (Homeostatic regulation: Marder & Goaillard, Annu Rev Physiol 2006;
    ///  Autoreceptor dynamics: Hashemi et al., BMC Neurosci 2020)
    pub homeostatic_rate: f32,
    /// Velocity decay per tick (typically 0.85–0.95).
    pub damping: f32,
    /// How fast receptor sensitivity adapts (typically 0.0001–0.001).
    pub adaptation_rate: f32,
    /// How fast baselines shift toward sustained levels
    /// (typically 0.00001–0.0001 — emotional development over hours/days).
    pub baseline_adaptation_rate: f32,
    /// Time step in seconds (0.1 = 100 ms integration step).
    pub dt: f32,
    /// Global scaling factor for coupling forces (typically 0.15).
    /// Brings coupling forces into balance with homeostatic forces.
    pub coupling_scale: f32,
    /// BDNF recovery rate after stress (typically 0.001).
    pub bdnf_recovery_rate: f32,
    /// Hard clamp for cortisol maximum (prevents runaway stress).
    pub cortisol_max: f32,
    /// Hard clamp for norepinephrine maximum (prevents runaway arousal).
    pub ne_max: f32,
    /// Adenosine baseline rise rate constant (per hour) during wakefulness.
    /// This is r' from the two-process model (Daan, Beersma & Borbély,
    /// 1984), where Process S rises as a saturating exponential:
    ///   S(t+dt) = U - e^(-r'·dt) · (U - S(t))
    /// The biological default is r' = 0.055/h (τ = 18.2 hours), derived
    /// from EEG slow-wave activity buildup during wakefulness.
    ///
    /// The actual rate is multiplied by an activity factor (see
    /// [`adenosine_activity_coupling`]) so sleep pressure builds faster
    /// during high arousal, and by a drowsy factor (0.5× during Drowsy).
    ///
    /// For compressed-time testing, use
    /// [`NeuroTickParams::COMPRESSED`] which sets this to 5.5 (100× faster).
    pub adenosine_accumulation_rate: f32,
    /// Time constant of adenosine decay during sleep, in hours (chi_s).
    ///
    /// Process S relaxes exponentially toward its lower asymptote with
    /// this time constant during NREM/REM sleep, mirroring the
    /// exponential rise with chi_w during wakefulness. 4.2 h is the
    /// value estimated by Daan, Beersma & Borbély (1984) from the
    /// decline of EEG slow-wave activity across NREM-REM cycles.
    ///
    /// For compressed-time testing, use [`NeuroTickParams::COMPRESSED`],
    /// which shortens the decay to minutes.
    pub adenosine_clearance_tau_hours: f32,
    /// Adenosine activity coupling factor.
    ///
    /// Adenosine is a byproduct of ATP metabolism, so its production
    /// should scale with recent neural/metabolic activity. This factor
    /// multiplies the base [`adenosine_accumulation_rate`] by
    /// `(1.0 + adenosine_activity_coupling * arousal)` during wakefulness.
    /// A value of 0.0 disables the activity dependence; 0.5 means sleep
    /// pressure builds at 1.0–1.5× the base rate depending on arousal.
    ///
    /// This captures the well-established finding that sustained
    /// cognitive or physical effort shortens sleep latency by increasing
    /// adenosine (Porkka-Heiskanen et al., 2011).
    pub adenosine_activity_coupling: f32,
    /// Normalized firing of the sleep-wake network's populations, when the
    /// network is present. `None` leaves the cholinergic and serotonergic
    /// targets at their homeostatic setpoints (no network drive), which is
    /// how the chemistry runs in isolation. This is also the body's sole
    /// sleep signal: adenosine clearance is gated on the network's own
    /// state (and the stamped phase), never on the mind's zone.
    pub network_levels: Option<NetworkLevels>,
    /// Endocannabinoid activity-coupled synthesis rate.
    ///
    /// Endocannabinoids are synthesized on demand by postsynaptic neurons
    /// when strong excitatory or inhibitory input depolarizes them. This
    /// rate controls how much eCB level rises per tick from the combined
    /// effective activity of glutamate and GABA.
    ///
    /// 0.0 disables activity-dependent synthesis; 0.01 means a highly
    /// active cortex can push eCB ~50% above its homeostatic baseline
    /// through retrograde feedback, producing a mild negative-feedback
    /// brake on excitation/inhibition (Kano et al., 2009).
    pub ecb_activity_coupling: f32,
    /// Metaplasticity rate: how fast the coupling matrix itself adapts
    /// based on sustained emotional states (typically 0.000001–0.00001).
    ///
    /// This is the learning rate for the coupling matrix self-modification.
    /// Chronic stress (sustained high cortisol) weakens excitatory
    /// couplings and strengthens inhibitory ones — the brain becomes
    /// less reactive under chronic stress (allostatic adaptation).
    /// Sustained wellbeing (high dopamine + serotonin, low cortisol)
    /// slightly strengthens excitatory couplings — the brain becomes
    /// more responsive when things are going well.
    ///
    /// The process is gated by plasticity_gate (BDNF × (1 - cortisol×0.5)),
    /// so metaplasticity only occurs when the system is plastic.
    /// A restoring force toward the default matrix prevents permanent
    /// drift.
    ///
    /// At 10 Hz, the default (0.000005) gives noticeable adaptation over
    /// ~hours of sustained emotional states, matching biological
    /// timescales for neurotransmitter receptor changes.
    pub metaplasticity_rate: f32,
    /// HPA axis maturation level [0.0, 1.0].
    ///
    /// Models the **stress hyporesponsive period (SHRP)** — the
    /// developmental window during which the HPA axis is dampened to
    /// protect the developing brain from cortisol's neurotoxic effects
    /// on synaptogenesis and neurogenesis.
    ///
    /// At 0.0 (newborn): the HPA axis is fully dormant. CRH, ACTH,
    /// and cortisol stay at zero regardless of stressors. This is
    /// maximal plasticity — every experience is encoded without
    /// stress interference. This is the state during initial training
    /// and teaching.
    ///
    /// At 1.0 (mature): the HPA axis is fully online. Stressors
    /// produce CRH → ACTH → cortisol cascades as designed.
    ///
    /// Between 0 and 1: the HPA axis is partially active. Stress
    /// responses are attenuated, scaling linearly with maturation.
    /// This gradual onset models the progressive maturation of the
    /// HPA axis through infancy and childhood.
    ///
    /// The daemon computes this from `ltm_episode_count` — the
    /// accumulated episodic experience. The threshold for full
    /// maturation is ~10,000 episodes (configurable), representing
    /// roughly the amount of experience needed for a basic
    /// self-model and language foundation.
    ///
    /// (Levine, 1994 — stress hyporesponsive period; Walker et al.,
    /// 1986 — HPA development; Sapolsky, 1996 — glucocorticoid
    /// neurotoxicity and brain development)
    pub maturation_level: f32,
    /// Amplitude of stochastic neurotransmitter fluctuations (typically
    /// 0.0–0.003).
    ///
    /// The brain is never static — every neurotransmitter constantly
    /// fluctuates due to spontaneous neural activity. Serotonin
    /// oscillates with ~10 min periods (FSCAV data), dopamine has
    /// spontaneous impulses at ~0.01/sec (Mohebi et al., 2019), and
    /// DA/ACh co-fluctuate at ~2 Hz (Howe et al., 2023).
    ///
    /// This parameter controls the amplitude of Ornstein-Uhlenbeck
    /// noise added to each chemical's velocity per tick. The noise
    /// is seeded by `noise_seed` (which the daemon increments each
    /// tick) so it's deterministic given the same seed sequence.
    ///
    /// At 0.0: the system is deterministic (use for tests).
    /// At 0.002: visible fluctuations of ±0.01–0.02 around baseline,
    ///   keeping all chemicals gently oscillating. This matches the
    ///   observed variability in tonic neurotransmitter levels and
    ///   prevents the system from settling to a static fixed point.
    ///
    /// The noise is scaled per-chemical: chemicals far from baseline
    /// get less noise (the homeostatic force dominates), while
    /// chemicals near baseline get full noise (keeping them wandering).
    pub noise_amplitude: f32,
    /// Seed for the stochastic noise process. The daemon should
    /// increment this each tick to produce a fresh random sequence.
    /// At 0, noise is disabled regardless of `noise_amplitude`.
    pub noise_seed: u64,
    /// Receptor resensitization rate during sleep (typically 0.0).
    ///
    /// During sleep, the brain restores receptor function independent
    /// of neurotransmitter levels — receptors resensitize and
    /// re-internalize toward 1.0 regardless of the level-baseline
    /// deviation. This is the biological basis of sleep restoration:
    /// chronic wakefulness causes receptor downregulation
    /// (desensitization + internalization), and sleep reverses it.
    ///
    /// The daemon sets this to a nonzero value during sleep (NREM/REM
    /// or Sleeping zone) and 0.0 during wakefulness. The rate is
    /// calibrated so that a full sleep cycle (~90 minutes biological
    /// time) can restore receptors from maximum burnout (0.2
    /// desensitization, 0.45 internalization) back to near 1.0.
    ///
    /// Without this, the system enters a "receptor burnout trap":
    /// chronic stress elevates raw levels → receptors downregulate →
    /// effective levels collapse → but raw levels stay high (above
    /// the drifted baselines) → desensitization can't recover because
    /// the deviation is still positive. Sleep breaks this trap by
    /// restoring receptors unconditionally.
    ///
    /// (Vyazovskiy et al., 2008 — sleep-wake history affects receptor
    /// sensitivity; Raczkowski et al., 2018 — sleep restores
    /// adrenergic receptor sensitivity)
    pub receptor_resensitization_rate: f32,
    /// Retinal illuminance in lux for acute melatonin suppression —
    /// the optic nerve's lid-filtered melanopic channel. Light reaches
    /// the pineal drive acutely (ipRGC → SCN → sympathetic AANAT
    /// shutoff), separately from the phase-entrainment channel the
    /// sleep-wake network owns. 0.0 = darkness or no eye: nothing
    /// suppressed.
    pub light_lux: f32,
}

impl NeuroTickParams {
    /// Default parameters for biological-time dynamics.
    ///
    /// Adenosine accumulation and clearance rates are calibrated to
    /// match the 24h circadian oscillator: ~16h awake → sleep
    /// threshold, ~8h sleep → clearance. This is the production
    /// configuration for a 24/7 running Genesis.
    pub const DEFAULT: Self = Self {
        homeostatic_rate: 0.04,
        damping: 0.85,
        adaptation_rate: 0.0005,
        baseline_adaptation_rate: 0.00005,
        dt: DT,
        coupling_scale: COUPLING_SCALE,
        bdnf_recovery_rate: 0.001,
        cortisol_max: 0.80,
        ne_max: 0.90,
        adenosine_accumulation_rate: 0.055, // r' = 0.055/h (Daan et al. 1984, τ=18.2h)
        adenosine_clearance_tau_hours: 4.2, // chi_s, Daan/Beersma/Borbely 1984
        adenosine_activity_coupling: 0.5,   // sleep pressure scales with arousal
        ecb_activity_coupling: 0.01,        // activity-dependent eCB synthesis
        metaplasticity_rate: 0.000005,      // hours-timescale coupling adaptation
        maturation_level: 0.0,              // newborn — HPA dormant, set by daemon
        noise_amplitude: 0.002,             // gentle stochastic fluctuations
        noise_seed: 0,                      // daemon increments each tick
        receptor_resensitization_rate: 0.0, // set by daemon during sleep
        network_levels: None,               // set per sub-step from the sleep-wake network
        light_lux: 0.0,                     // set by daemon from the optic nerve each advance
    };

    /// Compressed-time parameters for testing and fast iteration.
    ///
    /// Same as [`DEFAULT`] but with adenosine rates ~100x faster,
    /// giving ~9 min sleep latency and ~1 min clearance. Use this
    /// for tests that need to observe sleep/wake cycles within a
    /// reasonable test duration. NOT for production use — the
    /// compressed sleep cycle is inconsistent with the 24h
    /// circadian oscillator.
    pub const COMPRESSED: Self = Self {
        adenosine_accumulation_rate: 5.5, // 100x faster for testing (τ=0.18h ≈ 11min)
        adenosine_clearance_tau_hours: 0.04, // ~2.4 min to clear
        metaplasticity_rate: 0.00005,     // ~10x faster for testing
        ..Self::DEFAULT
    };
}

impl Default for NeuroTickParams {
    fn default() -> Self {
        Self::DEFAULT
    }
}

// ─────────────────────────────────────────────────────────────────
//  Active region
// ─────────────────────────────────────────────────────────────────

/// Brain region for region-specific coupling (serotonin→dopamine).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActiveRegion {
    /// Default: use average of striatum and PFC coupling paths.
    Default = 0,
    /// Striatum: 5-HT2A-mediated inhibitory SRT→DA coupling (-0.20).
    Striatum = 1,
    /// Prefrontal cortex: 5-HT1A-mediated facilitatory SRT→DA (+0.15).
    Pfc = 2,
}

impl ActiveRegion {
    /// Convert a `u8` into an `ActiveRegion`, defaulting to
    /// [`Default`](Self::Default) for unknown values.
    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Striatum,
            2 => Self::Pfc,
            _ => Self::Default,
        }
    }

    /// Region-specific serotonin→dopamine coupling value.
    pub const fn srt_to_da_coupling(self) -> f32 {
        match self {
            Self::Striatum => -0.20, // 5-HT2A, inhibitory
            Self::Pfc => 0.15,       // 5-HT1A, facilitatory
            Self::Default => -0.025, // average of the two paths
        }
    }
}

// ─────────────────────────────────────────────────────────────────
//  Compile-time layout assertions
// ─────────────────────────────────────────────────────────────────

const _: () = {
    use core::mem::offset_of;
    // Neurochemical (56 bytes)
    assert!(core::mem::size_of::<Neurochemical>() == 56);
    assert!(offset_of!(Neurochemical, last_shift_at) == 0);
    assert!(offset_of!(Neurochemical, concentration) == 8);
    assert!(offset_of!(Neurochemical, baseline) == 12);
    assert!(offset_of!(Neurochemical, receptor_sensitivity) == 16);
    assert!(offset_of!(Neurochemical, velocity) == 20);
    assert!(offset_of!(Neurochemical, receptor_subtypes) == 24);
    assert!(offset_of!(Neurochemical, desensitization_factor) == 32);
    assert!(offset_of!(Neurochemical, internalization_factor) == 36);
    assert!(offset_of!(Neurochemical, tonic) == 40);
    assert!(offset_of!(Neurochemical, phasic) == 44);
    assert!(offset_of!(Neurochemical, vesicular_pool) == 48);
    assert!(offset_of!(Neurochemical, id) == 52);

    // CouplingMatrix (1296 bytes = 18×18×4)
    assert!(core::mem::size_of::<CouplingMatrix>() == 1296);

    // NeurochemicalVector (2416 bytes)
    assert!(core::mem::size_of::<NeurochemicalVector>() == 2416);
    assert!(offset_of!(NeurochemicalVector, chemicals) == 0);
    assert!(offset_of!(NeurochemicalVector, coupling_matrix) == 1008);
    assert!(offset_of!(NeurochemicalVector, effective_levels) == 2304);
    assert!(offset_of!(NeurochemicalVector, global_tone) == 2376);
    assert!(offset_of!(NeurochemicalVector, arousal) == 2380);
    assert!(offset_of!(NeurochemicalVector, valence) == 2384);
    assert!(offset_of!(NeurochemicalVector, plasticity_gate) == 2388);
    assert!(offset_of!(NeurochemicalVector, gaba_a_allosteric) == 2392);
    assert!(offset_of!(NeurochemicalVector, bdnf_recovery_rate) == 2396);
    assert!(offset_of!(NeurochemicalVector, acth) == 2400);
    assert!(offset_of!(NeurochemicalVector, circadian_phase) == 2404);
    assert!(offset_of!(NeurochemicalVector, circadian_dt) == 2408);
    assert!(offset_of!(NeurochemicalVector, emergent_phase) == 2412);
    assert!(offset_of!(NeurochemicalVector, active_region) == 2413);
};
